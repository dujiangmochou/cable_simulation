# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Preview helical residual templates and measure unloaded and pull/release response."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._residual_response import measure_strain
from cable_sim._residual_shape import resolve_shape, sample_template
from cable_sim.cable_library import CableLibrary, _loaded_frames
from cable_sim.episodes import EpisodeGenerator, _sample

_PROFILE = Path(__file__).resolve().parents[1] / "src/cable_sim/configs/episodes/removal_helical_train.json"


@wp.kernel
def _pull_and_damp(
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    masses: wp.array[float],
    inertia: wp.array[wp.mat33],
    left: int,
    right: int,
    desired_span: wp.vec3,
    fraction: float,
    rate: float,
    force_limit: float,
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    linear = -rate * masses[i] * wp.spatial_top(velocity[i])
    angular = -rate * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocity[i])))
    if i == left or i == right:
        span = wp.transform_get_translation(poses[right]) - wp.transform_get_translation(poses[left])
        pair_velocity = wp.spatial_top(velocity[right]) - wp.spatial_top(velocity[left])
        pull = fraction * (0.2 * (desired_span - span) - 0.01 * pair_velocity)
        pull *= wp.min(1.0, force_limit / wp.max(wp.length(pull), 1e-12))
        if i == left:
            linear -= pull
        else:
            linear += pull
    forces[i] = wp.spatial_vector(linear, angular)


def make_config(generator, args, segments, variation):
    """Create an explicit free-space specimen; leave production presets untouched."""
    config = generator.library.load("usb_cc_60w_pvc_1m_white")
    cable = config.data["cable"]
    cable.update(length_m=args.length, segments=segments)
    cable["reference"]["natural_curvature_per_m"] = [0, 0, 0]
    cable["plasticity"].update(copy.deepcopy(generator.settings["plasticity"]))
    cable["plasticity"].update(mode="bend", initial_plastic_curvature_per_m=[0, 0, 0])
    cable["internal_friction"] = {"curvature_envelope_per_m": 0, "transition_curvature_per_m": 0}
    settings = copy.deepcopy(generator.settings["plastic_history"])
    settings["radius_m"] = {"distribution": "constant", "value": args.radius}
    settings["pitch_m"] = {"distribution": "constant", "value": args.pitch}
    settings["handedness"] = {"distribution": "constant", "value": 1}
    for key in ("radius_ratio", "pitch_ratio", "axis_ratio"):
        settings["local_variation"][key] = {"distribution": "constant", "value": variation}
    cable["plasticity"]["initial_residual_shape"] = sample_template(
        np.random.default_rng(args.seed), args.length, settings, _sample
    )
    config.data["simulation"]["iterations"] = args.iterations
    return config


def coil_fit(points):
    """Report an effective cylinder fit; exact geometric targets apply only to regular coils."""
    points = np.asarray(points)
    x, y = points[:, 0], points[:, 1]
    fit = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)[0]
    angle = np.unwrap(np.arctan2(y - fit[1], x - fit[0]))
    slope = np.linalg.lstsq(np.c_[angle, np.ones(len(angle))], points[:, 2], rcond=None)[0][0]
    return {
        "fitted_radius_m": float(np.sqrt(fit[2] + fit[0] ** 2 + fit[1] ** 2)),
        "fitted_pitch_m": float(2 * np.pi * slope),
    }


def _shape_error(current, target):
    current = current - current.mean(0)
    target = target - target.mean(0)
    u, _, vt = np.linalg.svd(current.T @ target)
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    return float(np.sqrt(np.mean(np.sum((current @ (u @ correction @ vt) - target) ** 2, axis=1))))


def pull_release(config, resolved, args, *, apply_load=True):
    """Apply bounded opposing endpoint forces, release them and continue the same dynamics."""
    (args.output / "response_specimen.json").write_text(
        json.dumps({"config": config.data, "resource_directory": str(config.directory.resolve())}, indent=2) + "\n"
    )
    asset = CableLibrary().create(
        config, initial_points=resolved["points_m"], ground=False, gravity=0, device=args.device, use_graph=True
    )
    start = asset.state.body_q.numpy().copy()
    initial_plastic = asset.state.vbd.cosserat_plastic.numpy().copy()
    left, right = asset.plug_bodies
    span = start[right, :3] - start[left, :3]
    direction = span / np.linalg.norm(span)
    desired = span + 0.02 * direction
    trace, states = [], []
    total = args.load_seconds + args.release_seconds
    stride = max(1, int(round(1 / (60 * args.dt))))
    for step in range(int(np.ceil(total / args.dt))):
        t = (step + 1) * args.dt
        fraction = min(1.0, t / 0.1) if apply_load and t <= args.load_seconds else 0.0
        asset.state.clear_forces()
        wp.launch(
            _pull_and_damp,
            asset.model.body_count,
            inputs=[
                asset.state.body_q,
                asset.state.body_qd,
                asset.model.body_mass,
                asset.model.body_inertia,
                left,
                right,
                wp.vec3(desired),
                fraction,
                args.ambient_drag_rate,
                args.maximum_pair_force,
            ],
            outputs=[asset.state.body_f],
            device=asset.model.device,
        )
        asset.step(args.dt)
        if step % stride == 0 or step + 1 == int(np.ceil(total / args.dt)):
            poses = asset.state.body_q.numpy().copy()
            trace.append(
                [
                    t,
                    _shape_error(poses[asset.rod_bodies, :3], start[asset.rod_bodies, :3]),
                    measure_strain(asset)["elastic_energy_J"],
                    np.linalg.norm(poses[right, :3] - poses[left, :3]),
                ]
            )
            states.append(poses)
    asset.solver.check_cosserat_status()
    trace = np.asarray(trace)
    delta = float(np.max(np.linalg.norm(asset.state.vbd.cosserat_plastic.numpy() - initial_plastic, axis=1)))
    peak = float(trace[:, 1].max())
    final = float(trace[-1, 1])
    result = {
        "segments": config.data["cable"]["segments"],
        "maximum_pair_force_n": args.maximum_pair_force if apply_load else 0.0,
        "endpoint_span_increase_request_m": 0.02,
        "ambient_drag_rate_per_s": args.ambient_drag_rate,
        "load_seconds": args.load_seconds,
        "release_seconds": args.release_seconds,
        "peak_shape_error_m": peak,
        "final_shape_error_m": final,
        "peak_elastic_energy_J": float(trace[:, 2].max()),
        "final_elastic_energy_J": float(trace[-1, 2]),
        "maximum_plastic_angle_change_rad": delta,
        "finite": bool(np.isfinite(trace).all()),
        "elastic_energy_decreased": bool(trace[-1, 2] < 0.8 * trace[:, 2].max()),
        "shape_recovery_passed": bool(peak > 1e-5 and final < 0.8 * peak),
        "plastic_state_unchanged": delta < 1e-6,
        "shape_recovery_criterion": "Final rigid-aligned RMS below 80% of its peak; a finite-time diagnostic, not a constitutive guarantee.",
        "passed": bool(np.isfinite(trace).all() and peak > 1e-5 and final < 0.8 * peak and delta < 1e-6),
        "scope": "Small elastic perturbation under bounded forces; no new plastic loading history is claimed.",
    }
    np.savez_compressed(
        args.output / ("release_trace.npz" if apply_load else "unloaded_trace.npz"),
        trace=trace,
        body_q=np.asarray(states),
        initial_plastic=initial_plastic,
        final_plastic=asset.state.vbd.cosserat_plastic.numpy(),
        trace_columns=np.array(["time_s", "shape_rms_m", "elastic_energy_J", "endpoint_span_m"]),
    )
    return result, trace


def plot_previews(previews, args, trace, unloaded_trace=None):
    """Export geometry previews and measured release traces without a GL viewer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(5 * len(previews), 5))
    for index, (variation, resolved) in enumerate(previews):
        axis = figure.add_subplot(1, len(previews), index + 1, projection="3d")
        points = np.asarray(resolved["points_m"])
        axis.plot(*points.T, color="#197278", linewidth=2.5)
        axis.scatter(*points[[0, -1]].T, color="#c44536", s=30)
        axis.set(title=f"Residual coil; variation {variation:.0%}", xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
        center = (points.max(0) + points.min(0)) / 2
        half = float(np.ptp(points, axis=0).max() / 2) * 1.1
        axis.set_xlim(center[0] - half, center[0] + half)
        axis.set_ylim(center[1] - half, center[1] + half)
        axis.set_zlim(center[2] - half, center[2] + half)
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=23, azim=-55)
    figure.suptitle("Prescribed residual geometry; not a loaded or settled scene")
    figure.tight_layout()
    for suffix in ("png", "svg"):
        figure.savefig(args.output / f"preview.{suffix}", dpi=180)
    plt.close(figure)
    if trace is not None:
        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        axis = axes[0]
        axis.plot(trace[:, 0], 1000 * trace[:, 1])
        if unloaded_trace is not None:
            axis.plot(unloaded_trace[:, 0], 1000 * unloaded_trace[:, 1], color="gray", label="Unloaded control")
        axis.axvline(args.load_seconds, color="gray", linestyle="--", label="Force released")
        axis.set(xlabel="Time [s]", ylabel="Shape RMS error after rigid alignment [mm]")
        axis.legend()
        for axis, column, scale, label in (
            (axes[1], 2, 1e6, "Elastic energy [microjoule]"),
            (axes[2], 3, 1000, "Endpoint span [mm]"),
        ):
            axis.plot(trace[:, 0], scale * trace[:, column])
            axis.axvline(args.load_seconds, color="gray", linestyle="--")
            axis.set(xlabel="Time [s]", ylabel=label)
        figure.tight_layout()
        figure.savefig(args.output / "release.png", dpi=180)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--segments", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--variations", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    parser.add_argument("--length", type=float, default=2.0)
    parser.add_argument("--radius", type=float, default=0.14)
    parser.add_argument("--pitch", type=float, default=0.04)
    parser.add_argument("--dt", type=float, default=1 / 600)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--load-seconds", type=float, default=1.0)
    parser.add_argument("--release-seconds", type=float, default=30.0)
    parser.add_argument("--maximum-pair-force", type=float, default=0.005, help="Endpoint force limit in newtons.")
    parser.add_argument("--ambient-drag-rate", type=float, default=2.0, help="Mass-proportional drag rate in 1/s.")
    parser.add_argument("--skip-dynamics", action="store_true")
    parser.add_argument("--skip-plots", action="store_true", help="Run without the optional matplotlib dependency.")
    parser.add_argument("--output", type=Path, default=Path("runs/residual_shapes"))
    args = parser.parse_args()
    if (
        args.seed < 0
        or args.iterations < 1
        or not args.segments
        or min(args.segments) < 4
        or not args.variations
        or any(not np.isfinite(v) or not 0 <= v <= 0.3 for v in args.variations)
        or any(
            not np.isfinite(v) or v <= 0
            for v in (
                args.length,
                args.radius,
                args.pitch,
                args.dt,
                args.load_seconds,
                args.release_seconds,
                args.maximum_pair_force,
                args.ambient_drag_rate,
            )
        )
    ):
        parser.error("Require positive finite geometry/timing, valid cell counts and variation ratios in [0, 0.3].")
    wp.config.log_level = wp.LOG_WARNING
    generator = EpisodeGenerator(_PROFILE)
    args.output.mkdir(parents=True, exist_ok=True)
    cases, previews = [], []
    response_config, response_shape = None, None
    for variation in args.variations:
        for count in args.segments:
            config = make_config(generator, args, count, variation)
            resolved = resolve_shape(config, _loaded_frames)
            asset = CableLibrary().create(
                config, initial_points=resolved["points_m"], ground=False, gravity=0, device=args.device, use_graph=True
            )
            errors = measure_strain(asset)
            before = asset.state.body_q.numpy().copy()
            for _ in range(120 if not args.skip_dynamics else 0):
                asset.state.clear_forces()
                asset.step(args.dt)
            asset.solver.check_cosserat_status()
            drift = float(np.max(np.linalg.norm(asset.state.body_q.numpy()[:, :3] - before[:, :3], axis=1)))
            cases.append(
                {
                    "variation": variation,
                    "segments": count,
                    **resolved["diagnostics"],
                    **coil_fit(resolved["points_m"]),
                    **errors,
                    "unloaded_maximum_displacement_m": drift,
                    "static_dynamics_run": not args.skip_dynamics,
                    "passed": errors["maximum_elastic_angle_rad"] < 3e-6
                    and errors["maximum_anchor_gap_m"] < 3e-7
                    and drift < 1e-4,
                }
            )
            if count == max(args.segments):
                previews.append((variation, resolved))
                (args.output / f"shape_{variation:.2f}.json").write_text(
                    json.dumps(
                        {
                            "template": config.data["cable"]["plasticity"]["initial_residual_shape"],
                            "resolved": resolved,
                        },
                        indent=2,
                    )
                    + "\n"
                )
            if response_config is None or (
                variation == min(args.variations) and count == sorted(args.segments)[len(args.segments) // 2]
            ):
                response_config, response_shape = config, resolved
    response, trace = (
        ({"status": "not_run"}, None) if args.skip_dynamics else pull_release(response_config, response_shape, args)
    )
    unloaded, unloaded_trace = {"status": "not_run"}, None
    if not args.skip_dynamics:
        control, unloaded_trace = pull_release(response_config, response_shape, args, apply_load=False)
        noise_ratio = control["peak_shape_error_m"] / max(response["peak_shape_error_m"], 1e-12)
        unloaded = {
            "maximum_shape_error_m": control["peak_shape_error_m"],
            "maximum_plastic_angle_change_rad": control["maximum_plastic_angle_change_rad"],
            "noise_to_loaded_peak_ratio": noise_ratio,
            "passed": bool(control["finite"] and control["plastic_state_unchanged"] and noise_ratio < 0.1),
            "criterion": "Same duration and drag, zero applied pull; drift below 10% of the loaded peak and no new plasticity.",
        }
    report = {
        "parameters": {**vars(args), "output": str(args.output)},
        "passed": all(c["passed"] for c in cases)
        and (args.skip_dynamics or (response["passed"] and unloaded["passed"])),
        "device": args.device,
        "dt_s": args.dt,
        "iterations": args.iterations,
        "static_passed": all(c["passed"] for c in cases),
        "cases": cases,
        "pull_release": response,
        "unloaded_control": unloaded,
        "scope": "Uncalibrated effective residual geometry with fixed hardening. Free-space validation disables Dahl friction, gravity and ground contact. No robot task execution.",
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.skip_plots:
        plot_previews(previews, args, trace, unloaded_trace)
    print(json.dumps({"passed": report["passed"], "validation": str(args.output / "validation.json")}))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
