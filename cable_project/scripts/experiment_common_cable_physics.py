# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Probe stiffness, hysteresis, yield onset and actual cable bend/release.

Run from newton/ with uv run --no-sync python scripts/experiment_common_cable_physics.py.
Plots are optional: add --plots and run uv with --with matplotlib.
All material parameters come from the template catalog. Specimen geometry and
mechanism controls are recorded separately; the shipped catalog is never edited.
"""

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.solvers import SolverVBD

SPECIMENS = {
    "Audio": "audio_trs35_1m_white",
    "USB-C": "usb_cc_60w_pvc_1m_white",
    "XLR": "xlr_mf_1m_black",
    "Cat6": "cat6_utp_1m_blue",
    "HDMI": "hdmi_18gbps_1m_black",
    "Power": "schuko_c13_1m_black",
}
CONTROLS = ("elastic", "friction", "plastic", "full")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def mechanisms(config, mode):
    """Disable selected history mechanisms without changing section stiffness."""
    cable = config.data["cable"]
    if mode in ("elastic", "friction"):
        cable["plasticity"]["mode"] = "off"
        cable["plasticity"]["yield_curvature_per_m"] = [0, 0, 0]
    if mode in ("elastic", "plastic"):
        cable["internal_friction"] = {"curvature_envelope_per_m": 0, "transition_curvature_per_m": 0}


@wp.kernel
def external_load(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    masses: wp.array[float],
    inertia: wp.array[wp.mat33],
    com: wp.array[wp.vec3],
    tip: int,
    mount: wp.vec3,
    tip_force: float,
    drag: float,
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    force = -drag * masses[i] * wp.spatial_top(velocities[i])
    torque = -drag * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocities[i])))
    if i == tip:
        applied = wp.vec3(0.0, 0.0, -tip_force)
        force += applied
        torque += wp.cross(wp.quat_rotate(q, mount - com[i]), applied)
    forces[i] = wp.spatial_vector(force, torque)


def loaded_step(asset, dt, *, tip_force=0.0, drag=0.0, static=False):
    if static:
        asset.state.body_qd.zero_()
    model = asset.model
    wp.launch(
        external_load,
        model.body_count,
        inputs=[
            asset.state.body_q,
            asset.state.body_qd,
            model.body_mass,
            model.body_inertia,
            model.body_com,
            asset.plug_bodies[1],
            wp.vec3(asset.specs[1]["mount"]["position_m"]),
            tip_force,
            drag,
        ],
        outputs=[asset.state.body_f],
        device=model.device,
    )
    asset.step(dt)


def batch_step(asset, dt, count, **kwargs):
    """Capture an even physical-step batch, preserving pose/history at warm-up."""
    if count % 2:
        raise ValueError("Graph batches must contain an even number of steps.")
    checkpoint = asset.model.state()
    checkpoint.assign(asset.state)
    for _ in range(2):
        loaded_step(asset, dt, **kwargs)
    asset.state.assign(checkpoint)
    asset.output.assign(checkpoint)
    asset.pipeline.reset_contact_matching()
    if asset.model.device.is_cuda:
        with wp.ScopedCapture(device=asset.model.device) as capture:
            for _ in range(count):
                loaded_step(asset, dt, **kwargs)

        def advance():
            wp.capture_launch(capture.graph)
    else:

        def advance():
            for _ in range(count):
                loaded_step(asset, dt, **kwargs)

    return advance


def centerline(asset, poses):
    left = poses[0, :3] + rotate(poses[0, 3:], asset.specs[0]["mount"]["position_m"])
    right = poses[1, :3] + rotate(poses[1, 3:], asset.specs[1]["mount"]["position_m"])
    return np.vstack((left, poses[asset.rod_bodies, :3], right))


def material_observation(asset):
    joints = asset.material_joints
    dual = np.r_[asset.lengths[0] / 2, (asset.lengths[:-1] + asset.lengths[1:]) / 2, asset.lengths[-1] / 2]
    rotation = asset.state.vbd.cosserat_rotation.numpy()[joints]
    plastic = asset.state.vbd.cosserat_plastic.numpy()[joints]
    return rotation / dual[:, None], plastic / dual[:, None]


def linear_cantilever_reference(length, segments, ga, ei, force):
    """Solve an independent float64 planar small-deflection joint chain [m]."""
    h = length / segments
    positions = np.r_[0, (np.arange(segments) + 0.5) * h, length]
    matrix = np.zeros((2 * len(positions), 2 * len(positions)))
    for j in range(segments + 1):
        anchor = j * h
        rp, rc = anchor - positions[j], anchor - positions[j + 1]
        dual = h / 2 if j in (0, segments) else h
        shear = np.array([-1, -rp, 1, rc])
        bend = np.array([0, -1, 0, 1])
        local = ga / dual * np.outer(shear, shear) + ei / dual * np.outer(bend, bend)
        index = slice(2 * j, 2 * j + 4)
        matrix[index, index] += local
    f = np.zeros(len(matrix) - 2)
    f[-2] = -force
    displacement = np.linalg.solve(matrix[2:, 2:], f)
    return float(-displacement[-2])


def stiffness_experiment(args, library):
    """Relax equally long horizontal specimens under the same tip-mounted force."""
    result = []
    for label in args.specimens:
        name = SPECIMENS[label]
        config = library.load(name)
        mechanisms(config, "elastic")
        cable = config.data["cable"]
        cable.update(length_m=0.2, segments=args.static_segments)
        cable["strain_relief"]["stiffness_scale"] = 1
        config.data["simulation"]["iterations"] = args.iterations
        asset = library.create(
            config, origin=(0, 0, 0), device=args.device, modes=["kinematic", "dynamic"], ground=False, gravity=0
        )
        reference = asset.model.body_q.numpy().copy()
        advance = batch_step(asset, args.static_dt, 32, tip_force=args.tip_force, static=True)
        checkpoints = []
        for batch in range(args.static_steps // 32):
            advance()
            if (batch + 1) * 32 in (args.static_steps // 2, args.static_steps):
                points = centerline(asset, asset.state.body_q.numpy())
                checkpoints.append({"steps": (batch + 1) * 32, "tip_deflection_m": float(-points[-1, 2])})
        asset.solver.check_cosserat_status()
        np.testing.assert_array_equal(asset.model.body_q.numpy(), reference)
        points = centerline(asset, asset.state.body_q.numpy())
        drift = abs(checkpoints[-1]["tip_deflection_m"] - checkpoints[-2]["tip_deflection_m"]) / max(
            abs(checkpoints[-1]["tip_deflection_m"]), 1e-10
        )
        expected = linear_cantilever_reference(
            0.2,
            args.static_segments,
            cable["section_rigidities"]["shear_axes_N"][1],
            cable["section_rigidities"]["bend_axes_Nm2"][1],
            args.tip_force,
        )
        result.append(
            {
                "label": label,
                "asset_id": name,
                "specimen_config": config.data,
                "tip_deflection_m": float(-points[-1, 2]),
                "centerline_m": points.tolist(),
                "checkpoints": checkpoints,
                "relative_checkpoint_drift": drift,
                "independent_linear_tip_deflection_m": expected,
                "relative_error_to_linear_reference": abs(float(-points[-1, 2]) / expected - 1) if expected else None,
                "static_converged": drift < 0.02,
                "EI_Nm2": cable["section_rigidities"]["bend_axes_Nm2"][1],
            }
        )
        print(f"STIFFNESS {label}: {result[-1]['tip_deflection_m'] * 1000:.3f} mm, drift {drift:.3%}", flush=True)
    report = {
        "question": "At equal length and load, which template bends more?",
        "force_N": args.tip_force,
        "length_m": 0.2,
        "history_mechanisms": "off",
        "gravity": "off",
        "strain_relief_stiffening": "off",
        "protocol": "Static numerical relaxation: zero velocities before each step; dt is a relaxation parameter, not physical elapsed time. The separate float64 joint-chain solve is a small-deflection numerical reference, not a real specimen.",
        "relaxation_dt_s": args.static_dt,
        "cases": result,
    }
    save_json(args.output / "01_stiffness.json", report)
    return report


def probe_model(configs, modes, device, gauge=0.01):
    """Build a prescribed-rotation material coupon per template/control pair."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    for original_config, mode in zip(configs, modes, strict=True):
        config = copy.deepcopy(original_config)
        mechanisms(config, mode)
        cable = config.data["cable"]
        r, p, f = cable["section_rigidities"], cable["plasticity"], cable["internal_friction"]
        body = builder.add_link(mass=0.001, inertia=wp.mat33(np.eye(3) * 1e-6), is_kinematic=True)
        joint = builder.add_joint_rod(
            -1,
            body,
            stretch_stiffness=r["stretch_N"] / gauge,
            shear_stiffness=r["shear_N"] / gauge,
            bend_stiffness=r["bend_Nm2"] / gauge,
            twist_stiffness=r["twist_Nm2"] / gauge,
            custom_attributes={
                "vbd:cosserat_enabled": True,
                "vbd:cosserat_angular_stiffness": wp.vec3(np.r_[r["bend_axes_Nm2"], r["twist_Nm2"]] / gauge),
                "vbd:cosserat_linear_damping": wp.vec3(0),
                "vbd:cosserat_angular_damping": wp.vec3(0),
                "vbd:cosserat_yield_angles": wp.vec3(np.array(p["yield_curvature_per_m"]) * gauge),
                "vbd:cosserat_hardening": wp.vec3(p["hardening"]),
                "vbd:dahl_eps_max": f["curvature_envelope_per_m"] * gauge,
                "vbd:dahl_tau": f["transition_curvature_per_m"] * gauge,
            },
        )
        builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    solver = SolverVBD(
        model,
        iterations=1,
        rigid_compliant_alm=True,
        cosserat_plasticity="bend",
        cosserat_contact_mode="newton",
        collision_pipeline=newton.CollisionPipeline(model),
    )
    return model, solver, model.state(), model.state()


def probe_curve(args, library, peak, *, count=80):
    """Record a load/unload path and interpolate its zero-moment unloading intercept."""
    configs, labels, modes = [], [], []
    for label, name in SPECIMENS.items():
        for mode in CONTROLS:
            configs.append(library.load(name))
            labels.append(label)
            modes.append(mode)
    gauge = 0.01
    model, solver, state, out = probe_model(configs, modes, args.device, gauge)
    path = np.r_[
        np.linspace(0, peak, count + 1),
        np.linspace(peak, 0, count + 1)[1:],
        np.linspace(0, -peak, count + 1)[1:],
        np.linspace(-peak, 0, count + 1)[1:],
    ]
    target = wp.empty(model.body_count, dtype=wp.transform, device=model.device)
    records = []
    k = solver._cosserat.angular_stiffness.numpy()
    moments, plastics = [], []
    for curvature in path:
        poses = np.zeros((model.body_count, 7), dtype=np.float32)
        poses[:, 4], poses[:, 6] = np.sin(curvature * gauge / 2), np.cos(curvature * gauge / 2)
        target.assign(poses)
        solver.step(state, out, None, None, 0.02, kinematic_targets=target)
        state, out = out, state
        rotation = state.vbd.cosserat_rotation.numpy()
        plastic = state.vbd.cosserat_plastic.numpy()
        stress = state.vbd.cosserat_dahl_stress.numpy()
        moments.append((k * (rotation - plastic) + stress)[:, 1])
        plastics.append(plastic[:, 1] / gauge)
    moments, plastics = np.array(moments), np.array(plastics)
    for i, (label, mode, config) in enumerate(zip(labels, modes, configs, strict=True)):
        x, y = path[count : 2 * count + 1], moments[count : 2 * count + 1, i]
        crossings = np.flatnonzero((y[:-1] >= 0) & (y[1:] <= 0))
        if len(crossings):
            j = crossings[0]
            intercept = float(x[j] - y[j] * (x[j + 1] - x[j]) / (y[j + 1] - y[j]))
        else:
            intercept = 0.0 if abs(y[-1]) < 1e-9 else None
        records.append(
            {
                "label": label,
                "mode": mode,
                "asset_id": config.data["id"],
                "peak_curvature_per_m": peak,
                "zero_moment_curvature_per_m": intercept,
                "peak_plastic_curvature_per_m": float(plastics[count, i]),
                "curvature_per_m": path.tolist(),
                "moment_Nm": moments[:, i].tolist(),
                "plastic_curvature_per_m": plastics[:, i].tolist(),
            }
        )
    return records


def constitutive_experiments(args, library):
    gentle = probe_curve(args, library, 20)
    tight = probe_curve(args, library, 100)
    save_json(
        args.output / "02_cycles.json",
        {
            "question": "Do gentle/tight bends recoil differently, and is memory plastic or frictional?",
            "protocol": "Prescribed angular coupons, 10 mm integration length; no gravity, contact, inertia, or viscosity in the measured constitutive moment. Real solver history updates on every loading/unloading step.",
            "cases": gentle + tight,
        },
    )
    sweep = []
    for peak in (10, 30, 45, 55, 60, 70, 85, 100):
        rows = probe_curve(args, library, peak, count=50)
        sweep.extend(
            {
                key: value
                for key, value in row.items()
                if key not in ("curvature_per_m", "moment_Nm", "plastic_curvature_per_m")
            }
            for row in rows
        )
    save_json(
        args.output / "03_yield_sweep.json",
        {
            "question": "Does a bend below the configured yield leave plastic history?",
            "observable": "Plastic curvature stored at peak load and zero constitutive-moment intercept on unloading; not whole-cable residual shape.",
            "cases": sweep,
        },
    )
    print("CYCLES and YIELD: 240 coupon paths complete", flush=True)


def jig_targets(asset, curvature, bend_length):
    """Move an ideal distributed jig, maintaining each cell's exact rest length."""
    length = asset.config.data["cable"]["length_m"]
    s = (asset.rest_s[:-1] + asset.rest_s[1:]) / 2
    angle = curvature * np.clip(s - (length - bend_length) / 2, 0, bend_length)
    points = np.vstack(
        (
            np.zeros(3),
            np.cumsum(asset.lengths[:, None] * np.c_[np.cos(angle), np.zeros(len(angle)), np.sin(angle)], axis=0),
        )
    )
    base = asset.model.body_q.numpy()[asset.rod_bodies[0], 3:]
    frames = np.array([multiply([0, -np.sin(t / 2), 0, np.cos(t / 2)], base) for t in angle])
    poses = asset.state.body_q.numpy().copy()
    poses[asset.rod_bodies, :3], poses[asset.rod_bodies, 3:] = (points[:-1] + points[1:]) / 2, frames
    for end in (0, 1):
        desired = frames[0] if end == 0 else multiply(frames[-1], [0, 1, 0, 0])
        spec = asset.specs[end]
        q = multiply(desired, inverse(spec["mount"]["quaternion_xyzw"]))
        poses[end] = np.r_[points[0 if end == 0 else -1] - rotate(q, spec["mount"]["position_m"]), q]
    return poses


def release_experiment(args, library):
    """Bend a real rod in a distributed jig, remove the jig, retain one plug clamp."""
    result = []
    for mode in args.controls:
        config = library.load("hdmi_18gbps_1m_black")
        mechanisms(config, mode)
        config.data["cable"].update(length_m=0.3, segments=args.release_segments)
        config.data["simulation"]["iterations"] = args.iterations
        asset = library.create(config, origin=(0, 0, 0), device=args.device, ground=False, gravity=0)
        reference = asset.model.body_q.numpy().copy()
        flags = np.full(asset.model.body_count, int(newton.BodyFlags.KINEMATIC), dtype=np.int32)
        asset.model.body_flags.assign(flags)
        asset.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        target = wp.empty(asset.model.body_count, dtype=wp.transform, device=asset.model.device)
        poses, lines, rotations, plastic, times = [], [], [], [], []

        def record(time, asset=asset, poses=poses, lines=lines, rotations=rotations, plastic=plastic, times=times):
            q = asset.state.body_q.numpy()
            curv, p = material_observation(asset)
            poses.append(q)
            lines.append(centerline(asset, q))
            rotations.append(curv)
            plastic.append(p)
            times.append(time)

        record(0)
        # Ideal forming jig prescribes cells only during loading; history evolves
        # through accepted solver steps. No plastic history is assigned by hand.
        for frame in range(1, 61):
            ratio = min(frame / 48, 1)
            fraction = ratio * ratio * (3 - 2 * ratio)
            target.assign(jig_targets(asset, 100 * fraction, 0.025))
            asset.step(1 / 60, targets=target)
            record(frame / 60)
        peak_index = len(poses) - 1
        flags[:] = int(newton.BodyFlags.DYNAMIC)
        flags[0] = int(newton.BodyFlags.KINEMATIC)
        asset.model.body_flags.assign(flags)
        asset.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        asset.pipeline.reset_contact_matching()
        advance = batch_step(asset, 1 / (30 * args.substeps), args.substeps, drag=1.5)
        for frame in range(1, round(args.release_seconds * 30) + 1):
            advance()
            record(1 + frame / 30)
        asset.solver.check_cosserat_status()
        np.testing.assert_array_equal(asset.model.body_q.numpy(), reference)
        poses, lines, rotations, plastic, times = map(np.array, (poses, lines, rotations, plastic, times))
        if not np.isfinite(poses).all():
            raise ValueError("Nonfinite release response.")
        last = asset.state.body_qd.numpy()
        body_mass = asset.model.body_mass.numpy()
        speed = float(np.sqrt(np.mean(np.sum(last[1:, :3] ** 2, axis=1))))
        tip_turn = []
        for q in poses:
            tangent = rotate(q[asset.rod_bodies[-1], 3:], [0, 0, 1])
            tip_turn.append(float(np.arctan2(tangent[2], tangent[0])))
        np.savez_compressed(
            args.output / f"04_release_{mode}.npz",
            poses=poses,
            centerline_m=lines,
            times_s=times,
            curvature_per_m=rotations,
            plastic_curvature_per_m=plastic,
            tip_turn_rad=tip_turn,
        )
        row = {
            "mode": mode,
            "config": config.data,
            "peak_index": peak_index,
            "final_tip_turn_deg": float(np.rad2deg(tip_turn[-1])),
            "peak_tip_turn_deg": float(np.rad2deg(tip_turn[peak_index])),
            "final_max_plastic_curvature_per_m": float(np.linalg.norm(plastic[-1], axis=1).max()),
            "final_rms_speed_m_s": speed,
            "final_translational_kinetic_energy_J": float((body_mass * np.sum(last[:, :3] ** 2, axis=1)).sum() / 2),
        }
        result.append(row)
        print(
            f"RELEASE {mode}: {row['final_tip_turn_deg']:.2f} deg, plastic {row['final_max_plastic_curvature_per_m']:.3f}/m, speed {speed:.4g} m/s",
            flush=True,
        )
    report = {
        "question": "After removing a forming jig, does an actual cable recoil or retain a bend?",
        "loading": "100/m curvature over a centred 25 mm zone, smooth ramp for 0.8 s plus 0.2 s hold; remaining cells straight.",
        "release": "One plug fixed; all rod cells and the other plug become dynamic. No gravity or ground, 1.5/s linear/angular ambient drag; original material damping retained.",
        "cases": result,
    }
    save_json(args.output / "04_release.json", report)
    return report


def plot_results(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(SPECIMENS, ("#666666", "#7B5DB5", "#258976", "#2D6FB8", "#D38E27", "#BD4E48"), strict=True))
    report = json.loads((args.output / "01_stiffness.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for row in report["cases"]:
        p = np.array(row["centerline_m"])
        axes[0].plot(p[:, 0] * 1000, p[:, 2] * 1000, color=colors[row["label"]], label=row["label"])
    axes[0].set(xlabel="Distance (mm)", ylabel="Deflection (mm)", title="Same 0.2 m span; same 0.1 mN tip load")
    axes[0].legend(ncol=2)
    axes[1].bar(
        [r["label"] for r in report["cases"]],
        [r["tip_deflection_m"] * 1000 for r in report["cases"]],
        color=list(colors.values()),
    )
    axes[1].plot(
        [r["label"] for r in report["cases"]],
        [r["independent_linear_tip_deflection_m"] * 1000 for r in report["cases"]],
        "kx",
        ms=9,
        label="independent linear reference",
    )
    axes[1].legend(fontsize=8)
    axes[1].set(ylabel="Tip deflection (mm)", title="Elastic stiffness comparison")
    for ax in axes:
        ax.grid(alpha=0.2)
    if not all(r["static_converged"] for r in report["cases"]):
        fig.suptitle("Static test: NOT CONVERGED at this solver budget", color="#AD3636")
    fig.savefig(args.output / "01_stiffness.png", dpi=180)
    fig.savefig(args.output / "01_stiffness.pdf")
    plt.close(fig)
    cycles = json.loads((args.output / "02_cycles.json").read_text())["cases"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
    styles = {
        "elastic": ("#888888", "--"),
        "friction": ("#258976", "-"),
        "plastic": ("#BD4E48", "-"),
        "full": ("#2D6FB8", "-"),
    }
    for ax, label in zip(axes.flat, SPECIMENS, strict=True):
        for row in cycles:
            if row["label"] == label and row["peak_curvature_per_m"] == 100:
                color, style = styles[row["mode"]]
                ax.plot(
                    row["curvature_per_m"], np.array(row["moment_Nm"]) * 1000, color=color, ls=style, label=row["mode"]
                )
        ax.set(title=label, xlabel="Curvature (1/m)", ylabel="Bending moment (mN m)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Load / unload / reverse bend: actual constitutive solver histories")
    fig.savefig(args.output / "02_cycles.png", dpi=180)
    fig.savefig(args.output / "02_cycles.pdf")
    plt.close(fig)
    sweep = json.loads((args.output / "03_yield_sweep.json").read_text())["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for label in SPECIMENS:
        rows = [r for r in sweep if r["label"] == label and r["mode"] == "full"]
        x = [r["peak_curvature_per_m"] for r in rows]
        axes[0].plot(x, [r["peak_plastic_curvature_per_m"] for r in rows], "o-", color=colors[label], label=label)
        axes[1].plot(x, [r["zero_moment_curvature_per_m"] for r in rows], "o-", color=colors[label], label=label)
    axes[0].set(xlabel="Maximum imposed curvature (1/m)", ylabel="Plastic curvature at peak (1/m)", title="Yield onset")
    axes[1].set(
        xlabel="Maximum imposed curvature (1/m)",
        ylabel="Zero-moment unloading intercept (1/m)",
        title="Plastic set plus frictional memory",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(args.output / "03_yield_sweep.png", dpi=180)
    fig.savefig(args.output / "03_yield_sweep.pdf")
    plt.close(fig)
    release = json.loads((args.output / "04_release.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for ax, row in zip(axes.flat, release["cases"], strict=True):
        with np.load(args.output / f"04_release_{row['mode']}.npz") as data:
            lines = data["centerline_m"]
        for index, label, color in (
            (0, "initial", "#AAAAAA"),
            (row["peak_index"], "held in jig", "#D3AA75"),
            (-1, "released", "#2D6FB8"),
        ):
            ax.plot(lines[index, :, 0] * 1000, lines[index, :, 2] * 1000, color=color, label=label, lw=2)
        ax.set(
            title=f"{row['mode']}: final tip turn {row['final_tip_turn_deg']:.1f} deg", xlabel="x (mm)", ylabel="z (mm)"
        )
        ax.set_aspect("equal")
        ax.set_xlim(-30, 320)
        ax.set_ylim(-80, 240)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Local bend and {args.release_seconds:g} s free release; finite-time shapes, not settled residuals")
    fig.savefig(args.output / "04_release.png", dpi=180)
    fig.savefig(args.output / "04_release.pdf")
    plt.close(fig)


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            root / "src/cable_sim/solvers/vbd" / name
            for name in ("solver_vbd.py", "rod_cosserat.py", "rod_native.py", "rigid_vbd_kernels.py")
        ]
    }


def audit_saved_results(args):
    """Distinguish constitutive checks from finite-budget whole-rod convergence."""
    stiffness_path = args.output / "01_stiffness.json"
    if stiffness_path.exists():
        report = json.loads(stiffness_path.read_text())
        for row in report["cases"]:
            cable = row["specimen_config"]["cable"]
            expected = linear_cantilever_reference(
                cable["length_m"],
                cable["segments"],
                cable["section_rigidities"]["shear_axes_N"][1],
                cable["section_rigidities"]["bend_axes_Nm2"][1],
                report["force_N"],
            )
            row["independent_linear_tip_deflection_m"] = expected
            row["relative_error_to_linear_reference"] = (
                abs(row["tip_deflection_m"] / expected - 1) if expected else None
            )
            row["static_converged"] = row["relative_checkpoint_drift"] < 0.02
        save_json(stiffness_path, report)
    if not (args.output / "02_cycles.json").exists():
        return
    cycles = json.loads((args.output / "02_cycles.json").read_text())["cases"]
    checks = {}
    checks["gentle_bend_creates_no_plastic_history"] = all(
        abs(row["peak_plastic_curvature_per_m"]) < 1e-5 for row in cycles if row["peak_curvature_per_m"] == 20
    )
    checks["disabled_plasticity_stays_zero"] = all(
        abs(row["peak_plastic_curvature_per_m"]) < 1e-5
        for row in cycles
        if row["mode"] in ("elastic", "friction") or row["label"] in ("Audio", "XLR")
    )
    checks["tight_bend_creates_history_in_enabled_templates"] = all(
        row["peak_plastic_curvature_per_m"] > 0.1
        for row in cycles
        if row["mode"] in ("plastic", "full")
        and row["label"] not in ("Audio", "XLR")
        and row["peak_curvature_per_m"] == 100
    )
    checks["elastic_unloading_returns_to_zero_curvature"] = all(
        abs(row["zero_moment_curvature_per_m"]) < 1e-4 for row in cycles if row["mode"] == "elastic"
    )
    checks["friction_only_has_offset_without_plastic_history"] = all(
        row["zero_moment_curvature_per_m"] > 1 and abs(row["peak_plastic_curvature_per_m"]) < 1e-5
        for row in cycles
        if row["mode"] == "friction"
    )
    if not all(checks.values()):
        raise AssertionError(f"Constitutive consistency failed: {checks}")
    summary = {
        "constitutive_consistency": checks,
        "scope": "These are model-consistency checks, not validation of measured real-cable behaviour.",
    }
    if stiffness_path.exists():
        summary["static_test_converged"] = all(row["static_converged"] for row in report["cases"])
        summary["static_max_reference_error"] = max(
            row["relative_error_to_linear_reference"] or 0 for row in report["cases"]
        )
    release_path = args.output / "04_release.json"
    if release_path.exists():
        release = json.loads(release_path.read_text())
        summary["release_observation"] = [
            {key: value for key, value in row.items() if key != "config"} for row in release["cases"]
        ]
        summary["release_settled_below_0p1_mm_per_s"] = all(
            row["final_rms_speed_m_s"] < 1e-4 for row in release["cases"]
        )
    summary["ready_for_quantitative_specimen_claims"] = False
    save_json(args.output / "consistency_checks.json", summary)


def release_video(args):
    """Render recorded centreline samples at their original 30 Hz release cadence."""
    import imageio_ffmpeg  # noqa: PLC0415
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads((args.output / "04_release.json").read_text())
    recordings = []
    for row in report["cases"]:
        with np.load(args.output / f"04_release_{row['mode']}.npz") as data:
            recordings.append({key: data[key].copy() for key in ("times_s", "centerline_m", "tip_turn_rad")})
    indices = [*range(0, 61, 2), *range(61, len(recordings[0]["times_s"]))]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=100, layout="constrained")
    artists, labels = [], []
    titles = {
        "elastic": "Elastic + viscous damping",
        "friction": "Dahl friction; plasticity off",
        "plastic": "Plasticity; Dahl off",
        "full": "Plasticity + Dahl friction",
    }
    for ax, row, recording in zip(axes.flat, report["cases"], recordings, strict=True):
        ax.plot([0, 300], [0, 0], color="#C6C6C6", lw=1, ls="--")
        line = recording["centerline_m"][row["peak_index"]]
        ax.plot(line[:, 0] * 1000, line[:, 2] * 1000, color="#D8BB91", lw=2, alpha=0.7)
        artists.append(ax.plot([], [], color="#2D6FB8", lw=4)[0])
        ax.plot([0], [0], "ks", ms=7)
        ax.set(xlim=(-30, 320), ylim=(-80, 240), xlabel="x (mm)", ylabel="z (mm)", title=titles[row["mode"]])
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
        labels.append(ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=10))
    title = fig.suptitle("", fontsize=16)
    width, height = fig.canvas.get_width_height()
    path = args.output / "bend_release_comparison.mp4"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index in indices:
            time = recordings[0]["times_s"][index]
            phase = "FORMING IN JIG" if time < 0.8 else "HOLD IN JIG" if time <= 1 else "FREE RELEASE: one end fixed"
            title.set_text(
                f"{phase} | t = {time:.2f} s\nRecorded centreline samples; finite-time motion, not settled residual shape"
            )
            for line, text, recording in zip(artists, labels, recordings, strict=True):
                points = recording["centerline_m"][index]
                line.set_data(points[:, 0] * 1000, points[:, 2] * 1000)
                text.set_text(f"Tip turn: {np.rad2deg(recording['tip_turn_rad'][index]):.1f} deg")
            fig.canvas.draw()
            rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            process.stdin.write(rgb.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
        plt.close(fig)
    if code:
        raise RuntimeError(f"Video encoding failed with exit code {code}")
    print(f"Saved recorded-pose video: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=Path(__file__).resolve().parents[1] / "src/cable_sim/configs/cable_templates"
    )
    parser.add_argument("--output", type=Path, default=Path("../runs/common_cable_physics"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("stiffness", "constitutive", "release"),
        default=["stiffness", "constitutive", "release"],
    )
    parser.add_argument("--static-steps", type=int, default=2048)
    parser.add_argument("--specimens", nargs="+", choices=tuple(SPECIMENS), default=list(SPECIMENS))
    parser.add_argument("--tip-force", type=float, default=0.0001)
    parser.add_argument("--static-segments", type=int, default=12)
    parser.add_argument("--static-dt", type=float, default=0.1)
    parser.add_argument("--controls", nargs="+", choices=CONTROLS, default=list(CONTROLS))
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--release-segments", type=int, default=24)
    parser.add_argument("--release-seconds", type=float, default=12)
    parser.add_argument("--substeps", type=int, default=16)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--video", action="store_true", help="Render recorded centrelines; requires matplotlib and imageio-ffmpeg."
    )
    args = parser.parse_args()
    if (
        args.static_steps < 64
        or args.static_steps % 64
        or args.substeps % 2
        or args.substeps < 2
        or args.release_seconds <= 0
        or args.static_dt <= 0
        or args.tip_force < 0
        or args.iterations < 1
    ):
        parser.error(
            "Use --static-steps as a positive multiple of 64, even --substeps >=2 and positive release duration."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        audit_saved_results(args)
        plot_results(args)
        if args.video:
            release_video(args)
        return
    hashes = source_hashes()
    save_json(
        args.output / "protocol.json",
        {
            "expectations_before_running": [
                "Equal-span/load audio and USB should bend more than power/video specimens under current assigned EI.",
                "Gentle curvature 20/m should not create plastic history in templates with yield >=45/m.",
                "Dahl-only can produce hysteresis and a zero-moment offset without plastic history.",
                "Tight curvature 100/m should produce plastic history in enabled templates but not Audio/XLR off presets.",
                "Full-cable release should distinguish elastic recoil, frictional memory and plastic residual bend; final motion must be reported.",
            ],
            "scope": "Qualitative model diagnostics, not a user study or physical specimen validation. Catalog defaults are not retuned to the result.",
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "physics_hashes": hashes,
        },
    )
    library = CableLibrary(args.catalog)
    if "stiffness" in args.experiments:
        stiffness_experiment(args, library)
    if "constitutive" in args.experiments:
        constitutive_experiments(args, library)
    if "release" in args.experiments:
        release_experiment(args, library)
    if hashes != source_hashes():
        raise AssertionError("Physics sources changed during the experiment.")
    audit_saved_results(args)
    if args.plots:
        plot_results(args)
    if args.video:
        release_video(args)


if __name__ == "__main__":
    main()
