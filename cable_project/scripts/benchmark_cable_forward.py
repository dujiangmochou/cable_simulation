# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare upstream Newton rod and Cosserat forward cost and drop robustness.

Run from the repository root with ``uv run --no-sync python
scripts/benchmark_cable_forward.py``. Use ``--plot-only`` with an optional
matplotlib installation to draw saved results. No gradient arrays or tape are
created. Refinement errors measure numerical convergence, not physical fidelity.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import warp as wp
from benchmark_cable_drop_scalability import DropBatch, _check_contacts, _parser, _scene_args

import newton
from newton.viewer import ViewerNull


def _measure(args, backend, worlds, substeps, iterations, *, reference=False):
    args.backend, args.capture_mode = backend, args.graph_mode
    args.substeps, args.iterations = substeps, iterations
    name = f"{backend}_w{worlds}_s{substeps}_i{iterations}"
    print(f"Running {name}{' [reference]' if reference else ''}", flush=True)
    started = time.perf_counter()
    scene = DropBatch(ViewerNull(), _scene_args(args, worlds))
    if backend == "newton":
        assert type(scene.solver) is newton.solvers.SolverVBD
        assert not hasattr(scene.model.vbd, "cosserat_enabled")
    assert not scene.model.requires_grad
    if backend == "cosserat":
        mask = int(scene.solver.cosserat_stiffness)
        assert mask == scene.args.cosserat_stiffness
        linear_enabled = np.array([bool(mask & bit) for bit in (1, 2, 2)])
        angular_enabled = np.array([bool(mask & bit) for bit in (4, 4, 8)])
        for group, enabled in (("linear", linear_enabled), ("angular", angular_enabled)):
            stiffness = getattr(scene.solver._cosserat, f"{group}_stiffness").numpy()
            damping = getattr(scene.solver._cosserat, f"{group}_damping").numpy()
            assert (stiffness[:, enabled] > 0).all()
            assert (stiffness[:, ~enabled] == 0).all()
            assert (damping[:, ~enabled] == 0).all()
    scene.prepare()
    for _ in range(args.warmup_frames):
        scene.frame()
    wp.synchronize_device(scene.model.device)
    setup_s = time.perf_counter() - started
    elapsed, final_centers, timed_errors = [], [], []
    finite = True
    for _ in range(args.repeats):
        scene.reset_episode()
        wp.synchronize_device(scene.model.device)
        started = time.perf_counter()
        for _ in range(args.frames):
            scene.frame()
        wp.synchronize_device(scene.model.device)
        elapsed.append(time.perf_counter() - started)
        poses = scene.state_0.body_q.numpy()
        velocities = scene.state_0.body_qd.numpy()
        finite &= bool(np.isfinite(poses).all() and np.isfinite(velocities).all())
        final_centers.append(poses[:, :3].copy())
        try:
            scene.check_status()
            _check_contacts(scene)
        except (AssertionError, ValueError, RuntimeError) as error:
            timed_errors.append(str(error))

    scene.reset_episode()
    trajectories, history = [], []
    max_contacts, first_contact = 0, None
    failure = None
    try:
        for frame in range(args.frames + 1):
            if frame:
                scene.frame()
            scene.sim_time = frame * scene.frame_dt
            scene.check_status()
            scene._record()
            history.append(scene.history[-1].copy())
            trajectories.append(scene.state_0.body_q.numpy().copy())
            contacted = _check_contacts(scene) if frame else []
            contacts = int(scene.contacts.rigid_contact_count.numpy()[0]) if frame else 0
            max_contacts = max(max_contacts, contacts)
            if len(contacted) and first_contact is None:
                first_contact = scene.sim_time
    except (AssertionError, ValueError, RuntimeError) as error:
        failure = str(error)

    penetration = max(0.0, -min(row["min_ground_clearance_m"] for row in history)) if history else None
    gap = max(row["max_joint_gap_m"] for row in history) if history else None
    complete = len(history) == args.frames + 1
    accepted = bool(
        finite
        and complete
        and failure is None
        and not timed_errors
        and first_contact is not None
        and penetration <= 0.003
        and gap <= 0.01
    )
    median_s = float(np.median(elapsed))
    physical_s = args.frames * scene.frame_dt
    spread = (
        float(
            max(
                np.linalg.norm(value.astype(np.float64) - final_centers[0].astype(np.float64), axis=1).max()
                for value in final_centers
            )
        )
        if finite
        else None
    )
    trajectory_path = args.output / f"{name}.npz"
    np.savez_compressed(
        trajectory_path,
        times=np.arange(len(trajectories)) * scene.frame_dt,
        poses=np.asarray(trajectories),
        history_keys=list(history[0]) if history else [],
        history=np.asarray([list(row.values()) for row in history]),
    )
    row = {
        "name": name,
        "backend": backend,
        "solver_class": f"{type(scene.solver).__module__}.{type(scene.solver).__name__}",
        "reference": reference,
        "worlds": worlds,
        "segments_per_world": args.segments,
        "substeps": substeps,
        "iterations": iterations,
        "dt_s": scene.sim_dt,
        "elapsed_s": elapsed,
        "elapsed_median_s": median_s,
        "batch_frame_ms": 1000 * median_s / args.frames,
        "per_world_realtime_factor": physical_s / median_s,
        "aggregate_cable_seconds_per_s": worlds * physical_s / median_s,
        "setup_and_warmup_s": setup_s,
        "max_ground_penetration_m": penetration,
        "max_joint_anchor_gap_m": gap,
        "first_contact_s": first_contact,
        "max_contacts_at_frame_boundaries": max_contacts,
        "finite": finite,
        "complete_validation": complete,
        "accepted": accepted,
        "failure": failure,
        "timed_errors": timed_errors,
        "repeat_final_center_spread_m": spread,
        "trajectory_file": trajectory_path.name,
        "final_observables": history[-1] if history else None,
        "gravity_m_s2": scene.model.gravity.numpy()[0].tolist(),
        "plasticity_mode": args.plasticity if backend == "cosserat" else "off",
    }
    if backend == "cosserat":
        measure = scene.solver.rod_plastic_measure.numpy()
        row["material"] = {
            "stiffness_mask": int(scene.solver.cosserat_stiffness),
            "linear_stiffness": scene.solver._cosserat.linear_stiffness.numpy()[0].tolist(),
            "angular_stiffness": scene.solver._cosserat.angular_stiffness.numpy()[0].tolist(),
            "linear_damping": scene.solver._cosserat.linear_damping.numpy()[0].tolist(),
            "angular_damping": scene.solver._cosserat.angular_damping.numpy()[0].tolist(),
            "yield_angles_rad": scene.solver._cosserat.yield_angles.numpy()[0].tolist(),
            "hardening": scene.solver._cosserat.hardening.numpy()[0].tolist(),
        }
        row["plastic_flow"] = {
            "active_joints": int(np.count_nonzero(measure > 1e-8)),
            "accumulated_measure_rad": float(measure.sum()),
            "max_accumulated_joint_measure_rad": float(measure.max()),
            "accumulated_axis_measure_rad": scene.solver.rod_plastic_measure_axes.numpy().sum(axis=0).tolist(),
        }
    penetration_text = "unavailable" if penetration is None else f"{penetration * 1000:.3f} mm"
    gap_text = "unavailable" if gap is None else f"{gap * 1000:.3f} mm"
    print(
        f"  RTF={row['per_world_realtime_factor']:.3f}; penetration={penetration_text}; gap={gap_text}; accepted={accepted}",
        flush=True,
    )
    del scene
    gc.collect()
    return row


def _add_convergence(report, output):
    references = {(row["backend"], row["worlds"]): row for row in report["measurements"] if row["reference"]}
    for row in report["measurements"]:
        current = np.load(output / row["trajectory_file"])
        times = current["times"]
        first_contact = row["first_contact_s"]
        if first_contact is not None and first_contact > 0:
            freefall = times < first_contact
            t = times[freefall, None]
            gravity = np.array(row["gravity_m_s2"])
            velocity = np.array([report["configuration"]["lateral_speed"], 0.0, 0.0])
            drag = report["configuration"]["linear_drag"]
            initial_com = current["poses"][0, :, :3].astype(np.float64).mean(axis=0)
            if drag > 0:
                transient = -np.expm1(-drag * t) / drag
                displacement = velocity * transient + gravity * (t - transient) / drag
            else:
                displacement = velocity * t + 0.5 * gravity * t * t
            actual_com = current["poses"][freefall, :, :3].astype(np.float64).mean(axis=1)
            com_error = np.linalg.norm(actual_com - initial_com - displacement, axis=1)
            row["freefall_com_rmse_m"] = float(np.sqrt(np.mean(com_error**2)))
            row["freefall_com_max_error_m"] = float(com_error.max())
        reference = references.get((row["backend"], row["worlds"]))
        if reference is None or not row["complete_validation"] or not reference["complete_validation"]:
            continue
        target = np.load(output / reference["trajectory_file"])
        center_distance_sq = np.sum((current["poses"][..., :3] - target["poses"][..., :3]) ** 2, axis=-1)
        times = current["times"]
        first_contact = min(row["first_contact_s"] or np.inf, reference["first_contact_s"] or np.inf)
        freefall = times < first_contact
        row["reference_file"] = reference["trajectory_file"]
        row["center_trajectory_rmse_m"] = float(np.sqrt(center_distance_sq.mean()))
        row["freefall_center_rmse_m"] = float(np.sqrt(center_distance_sq[freefall].mean()))
        row["final_center_rmse_m"] = float(np.sqrt(center_distance_sq[-1].mean()))


def _save(report, output):
    _add_convergence(report, output)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    columns = (
        "backend",
        "worlds",
        "substeps",
        "iterations",
        "reference",
        "elapsed_median_s",
        "per_world_realtime_factor",
        "aggregate_cable_seconds_per_s",
        "max_ground_penetration_m",
        "max_joint_anchor_gap_m",
        "accepted",
        "freefall_com_rmse_m",
        "freefall_com_max_error_m",
        "center_trajectory_rmse_m",
        "freefall_center_rmse_m",
        "final_center_rmse_m",
        "repeat_final_center_spread_m",
    )
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["measurements"])


def _plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    colors = {"newton": "#d07022", "cosserat": "#2858bf"}
    names = {
        "newton": "Newton native rod",
        "cosserat": "Our Cosserat (elastic)"
        if report["configuration"].get("plasticity", "off") == "off"
        else "Our Cosserat (plasticity)",
    }
    rows = [row for row in report["measurements"] if not row["reference"] and row["worlds"] == 1]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
    for backend in report["configuration"]["backends"]:
        selected = [row for row in rows if row["backend"] == backend]
        for index, row in enumerate(selected):
            x = row["per_world_realtime_factor"]
            label = names[backend] if index == 0 else None
            marker = "o" if row["accepted"] else "x"
            for ax, metric in zip(
                axes,
                ("max_ground_penetration_m", "max_joint_anchor_gap_m", "freefall_com_rmse_m"),
                strict=True,
            ):
                if row.get(metric) is not None:
                    ax.scatter(x, 1000 * row[metric], color=colors[backend], marker=marker, label=label, s=42)
                    if backend == "newton":
                        ax.annotate(
                            f"{row['substeps']}/{row['iterations']}",
                            (x, 1000 * row[metric]),
                            xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=7,
                        )
    for ax, title in zip(
        axes,
        ("Ground penetration [mm]", "Joint anchor gap [mm]", "Free-fall COM RMSE to analytic solution [mm]"),
        strict=True,
    ):
        ax.set(xlabel="Single-world real-time factor (higher is faster)", ylabel=title, xscale="log")
        lower, upper = ax.get_xlim()
        ax.set_xticks([value for value in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lower <= value <= upper])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.25)
    axes[0].axhline(3, color="#777777", linestyle="--", linewidth=1)
    axes[1].axhline(10, color="#777777", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"{report['configuration']['segments']}-segment cable drop · labels: substeps / iterations · "
        "dots pass bounds, crosses fail"
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"forward_comparison.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = _parser()
    parser.description = __doc__
    parser.set_defaults(output=Path("../runs/newton_native_forward"), world_counts=[1], repeats=3, capture_mode="frame")
    parser.add_argument("--backends", nargs="+", choices=("newton", "cosserat"), default=["newton", "cosserat"])
    parser.add_argument("--substep-counts", nargs="+", type=int, default=[5, 10, 20, 40])
    parser.add_argument("--iteration-counts", nargs="+", type=int, default=[5, 16])
    parser.add_argument("--reference-substeps", type=int, default=80)
    parser.add_argument("--reference-iterations", type=int, default=32)
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    args.graph_mode = args.capture_mode
    if args.plot_only:
        _plot(json.loads((args.output / "results.json").read_text()), args.output)
        return
    if min(*args.world_counts, *args.substep_counts, *args.iteration_counts, args.frames, args.repeats) < 1:
        parser.error("Counts must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("Use a CUDA device for this benchmark.")
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), root / "scripts/benchmark_cable_drop_scalability.py"]
    provenance = json.loads((root / "NEWTON_UPSTREAM.json").read_text())
    report = {
        "completed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "hardware": {"device": str(device), "gpu": device.name, "platform": platform.platform(), "python": sys.version},
        "versions": {"warp": wp.__version__, "newton_upstream": provenance.get("revision", provenance.get("commit"))},
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "protocol": {
            "material": (
                f"Cosserat groups={args.stiffness}, disabled={args.disable_stiffness}; "
                f"plasticity={args.plasticity}; Dahl disabled."
            ),
            "solver": "newton.solvers.SolverVBD is instantiated directly for the newton backend.",
            "shared": "Identical body geometry/mass, rod coefficient slots, collision pipeline, friction, damping and drag.",
            "material_matching": "Identical small-angle joint stiffnesses; large-angle bending constitutive laws differ.",
            "timing": "Synchronized forward wall time, collision/contact/friction/drag included; no gradients or tape.",
            "excluded": "Build, JIT, capture, warmup, reset, validation, D2H, rendering and file IO.",
            "graph": args.graph_mode,
            "acceptance": "Finite complete rollout, contact, penetration <=3 mm and anchor gap <=10 mm.",
            "quality_sampling": "Every 1/60 s frame boundary, not every substep.",
            "reference": "Each backend's own refined run; numerical convergence only, not physical ground truth.",
            "contact_sensitivity": "Post-impact buckling can amplify small differences; trajectory RMSE alone is not a pass criterion.",
            "freefall_analytic": "Center of mass follows dv/dt=g-linear_drag*v before first contact; all segments have identical mass.",
        },
        "measurements": [],
    }
    if args.resume and (args.output / "results.json").exists():
        previous = json.loads((args.output / "results.json").read_text())
        ignored = {
            "resume",
            "plot_only",
            "world_counts",
            "backends",
            "substep_counts",
            "iteration_counts",
            "skip_reference",
        }
        for key, value in report["configuration"].items():
            if key not in ignored and previous["configuration"].get(key) != value:
                parser.error(f"Cannot resume with changed {key}: {value!r}")
        report["measurements"] = previous["measurements"]
        report["initial_source_hashes"] = previous.get("initial_source_hashes", previous["source_hashes"])
        report["continuations"] = [
            *previous.get("continuations", []),
            {"created_at_utc": report["created_at_utc"], "source_hashes": report["source_hashes"]},
        ]
    (args.output / "working_tree.diff").write_text(
        subprocess.run(["git", "diff"], cwd=root, capture_output=True, text=True, check=True).stdout
    )
    for path in sources:
        (args.output / path.name).write_bytes(path.read_bytes())
    completed = {row["name"] for row in report["measurements"]}
    _save(report, args.output)
    with wp.ScopedDevice(device):
        for worlds in args.world_counts:
            settings = [(s, i, False) for s in args.substep_counts for i in args.iteration_counts]
            if not args.skip_reference:
                settings.append((args.reference_substeps, args.reference_iterations, True))
            for substeps, iterations, reference in settings:
                for backend in args.backends:
                    name = f"{backend}_w{worlds}_s{substeps}_i{iterations}"
                    if name in completed:
                        continue
                    report["measurements"].append(
                        _measure(args, backend, worlds, substeps, iterations, reference=reference)
                    )
                    _save(report, args.output)
    report["completed"] = True
    _save(report, args.output)
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
