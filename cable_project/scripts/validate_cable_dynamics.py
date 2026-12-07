# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure cable settling, unsupported swinging, axial compliance and twist release.

Free-space cases deliberately disable ambient drag to isolate material losses.
The reference geometry is never changed during a run. Comparisons require the
same discretization, substeps, iterations and initial conditions.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable.example_data_cable import initial_path


@wp.kernel
def load(
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    counter: wp.array[int],
    dt: float,
    axial: bool,
    linear_drag: float,
    angular_drag: float,
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    f = -linear_drag * mass[i] * wp.spatial_top(velocity[i])
    torque = -angular_drag * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocity[i])))
    t = float(counter[0] + 1) * dt
    if axial and i == 1 and t < 1.5:
        ramp = wp.clamp(t / 0.5, 0.0, 1.0)
        f += wp.vec3(ramp * ramp * (3.0 - 2.0 * ramp), 0, 0)
    forces[i] = wp.spatial_vector(f, torque)


@wp.kernel
def advance(counter: wp.array[int]):
    counter[0] += 1


def run_case(args, name):
    config = CableAssetConfig.load(args.asset_config)
    c, sim = config.data["cable"], config.data["simulation"]
    c["segments"] = args.segments
    sim.update(substeps=args.substeps, iterations=args.iterations)
    if name == "drop":
        points, _, _ = initial_path(config, "drop")
    else:
        points = np.zeros((args.segments + 1, 3))
        points[:, 0] = np.linspace(0, c["length_m"], len(points))
        points[:, 2] = 0.8
    asset = CableAsset(
        config,
        points,
        modes=["dynamic", "dynamic"] if name == "drop" else ["kinematic", "dynamic"],
        ground=name == "drop",
        gravity=-9.81 if name in ("drop", "swing") else 0,
        device=args.device,
    )
    model = asset.model
    rest = model.body_q.numpy().copy()
    initial = asset.state.body_q.numpy().copy()
    if name == "twist":
        for body, s in [
            *zip(asset.rod_bodies, (asset.rest_s[:-1] + asset.rest_s[1:]) / 2, strict=True),
            (1, c["length_m"]),
        ]:
            angle = 1.2 * s / c["length_m"]
            initial[body, 3:] = multiply([np.sin(angle / 2), 0, 0, np.cos(angle / 2)], initial[body, 3:])
        for state in (asset.state, asset.output):
            state.body_q.assign(initial)
    counter = wp.zeros(1, dtype=int, device=model.device)
    targets = wp.array(rest, dtype=wp.transform, device=model.device)
    dt = 1 / (60 * args.substeps)
    linear_drag, angular_drag = (sim["linear_drag_per_s"], sim["angular_drag_per_s"]) if name == "drop" else (0, 0)

    def substep():
        wp.launch(
            load,
            model.body_count,
            inputs=[
                asset.state.body_q,
                asset.state.body_qd,
                model.body_mass,
                model.body_inertia,
                counter,
                dt,
                name == "axial",
                linear_drag,
                angular_drag,
            ],
            outputs=[asset.state.body_f],
            device=model.device,
        )
        asset.step(dt, targets=targets)
        wp.launch(advance, 1, inputs=[counter], device=model.device)

    graph = None
    if model.device.is_cuda and not args.no_graph:
        checkpoint = model.state()
        checkpoint.assign(asset.state)
        substep()
        for state in (asset.state, asset.output):
            state.assign(checkpoint)
            asset.solver.reset(state, flags=0)
        asset.pipeline.reset_contact_matching()
        counter.zero_()
        with wp.ScopedCapture(device=model.device) as capture:
            substep()
            asset.output.assign(asset.state)
            asset.state, asset.output = asset.output, asset.state
        graph = capture.graph
    viewer, renderer, writer = None, None, None
    if args.videos:
        viewer = newton.viewer.ViewerGL(headless=True, width=1280, height=720)
        viewer.set_model(model)
        viewer.set_camera(pos=wp.vec3(0.95, -1.1, 0.87), pitch=-22, yaw=124)
        viewer.camera.fov = 42
        viewer.camera.look_at((0.2, 0, 0.53 if name != "drop" else 0.08))
        renderer = CableRenderer(viewer, asset, CableSurface(asset))
        writer = VideoWriter(args.output / f"{name}.mp4", 60, executable=args.ffmpeg)
    mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
    dynamic = np.arange(model.body_count) if name == "drop" else np.arange(1, model.body_count)
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    rows, snapshots = [], []
    try:
        for frame in range(round(args.seconds * 60) + 1):
            if frame:
                for _ in range(args.substeps):
                    substep() if graph is None else wp.capture_launch(graph)
                asset.solver.check_cosserat_status()
            q, qd = asset.state.body_q.numpy(), asset.state.body_qd.numpy()
            if not np.isfinite(q).all() or not np.isfinite(qd).all():
                raise ValueError("Nonfinite cable response.")
            local_w = rotate(np.column_stack((-q[:, 3:6], q[:, 6])), qd[:, 3:])
            energy = (mass * np.sum(qd[:, :3] ** 2, axis=1) + np.einsum("bi,bij,bj->b", local_w, inertia, local_w)) / 2
            a = q[parents, :3] + rotate(q[parents, 3:], xp[:, :3])
            b = q[children, :3] + rotate(q[children, 3:], xc[:, :3])
            mounts = [q[i, :3] + rotate(q[i, 3:], asset.specs[i]["mount"]["position_m"]) for i in (0, 1)]
            dq = multiply(q[1, 3:], inverse(rest[1, 3:]))
            rows.append(
                {
                    "time_s": frame / 60,
                    "kinetic_energy_J": float(energy[dynamic].sum()),
                    "rms_speed_m_s": float(np.sqrt(np.mean(np.sum(qd[dynamic, :3] ** 2, axis=1)))),
                    "tip_com_z_m": float((q[1, :3] + rotate(q[1, 3:], com[1]))[2]),
                    "tip_twist_rad": float(2 * np.arctan2(dq[0], dq[3])),
                    "end_span_extension_ratio": float(np.linalg.norm(mounts[1] - mounts[0]) / c["length_m"] - 1),
                    "max_joint_gap_m": float(np.linalg.norm(a - b, axis=1).max()),
                }
            )
            if frame % 60 == 0:
                print(f"{name} t={frame / 60:.1f}s kinetic_energy={rows[-1]['kinetic_energy_J']:.6g} J", flush=True)
            snapshots.append(q)
            if writer:
                viewer.begin_frame(frame / 60)
                viewer.log_state(asset.state)
                renderer.render(q)
                viewer.end_frame()
                image = viewer.get_frame().numpy()
                writer.write(image)
        np.testing.assert_array_equal(model.body_q.numpy(), rest)
    finally:
        if writer:
            writer.close()
            viewer.close()
    tail = [r for r in rows if r["time_s"] >= args.seconds - 1]
    loaded = [r for r in rows if 1 <= r["time_s"] <= 1.4]
    report = {
        "case": name,
        "initial_material_history": "Fresh zero friction moment; twist case starts with deformed poses, not a simulated preload cycle.",
        "config": config.data,
        "settings": vars(args) | {"output": str(args.output)},
        "ambient_drag_per_s": [linear_drag, angular_drag],
        "tail_mean_kinetic_energy_J": float(np.mean([r["kinetic_energy_J"] for r in tail])),
        "tail_rms_speed_m_s": float(np.sqrt(np.mean([r["rms_speed_m_s"] ** 2 for r in tail]))),
        "axial_loaded_mean_extension_ratio": float(np.mean([r["end_span_extension_ratio"] for r in loaded])),
        "max_joint_gap_m": max(r["max_joint_gap_m"] for r in rows),
        "history": rows,
    }
    (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / f"{name}.npz", poses=snapshots, times=[r["time_s"] for r in rows])
    print(name, "tail KE", report["tail_mean_kinetic_energy_J"], "tail speed", report["tail_rms_speed_m_s"], flush=True)
    return {k: v for k, v in report.items() if k not in ("config", "history")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", choices=("drop", "swing", "axial", "twist"), default=["drop", "swing", "axial", "twist"]
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--substeps", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()
    if args.seconds < 2 or min(args.substeps, args.iterations) < 1:
        parser.error("Require >= 2 seconds and positive solver steps/iterations.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.videos and len(args.cases) > 1:
        # Recreating GL windows in one process can reuse stale context-bound
        # resources. Give each scene its own context lifetime and process.
        results = []
        for case in args.cases:
            command = [sys.executable, str(Path(__file__).resolve()), "--cases", case, "--videos"]
            for option in (
                "output",
                "device",
                "segments",
                "substeps",
                "iterations",
                "seconds",
                "ffmpeg",
                "asset_config",
            ):
                value = getattr(args, option)
                if value is not None:
                    command.extend(["--" + option.replace("_", "-"), str(value)])
            if args.no_graph:
                command.append("--no-graph")
            subprocess.run(command, check=True)
            report = json.loads((args.output / f"{case}.json").read_text())
            results.append({k: v for k, v in report.items() if k not in ("config", "history")})
    else:
        results = [run_case(args, case) for case in args.cases]
    (args.output / "summary.json").write_text(json.dumps({"runs": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
