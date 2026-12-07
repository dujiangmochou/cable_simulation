# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run product presets in the existing VBD solver and save raw replay poses."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
from validate_cable_dynamics import advance, load

from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.examples.cable.example_cable_library import coil_points


def run_case(library, asset_id, case, args):
    config = library.load(asset_id)
    sim = config.data["simulation"]
    sim.update(substeps=args.substeps, iterations=args.iterations)
    c = config.data["cable"]
    n = c["segments"]
    length = c["length_m"]
    if args.segments:
        c["segments"] = args.segments
        n = args.segments
    origin = np.array([-length / 2, 0, length + 0.2 if case == "hanging" else 0.4])
    if case == "drop":
        origin[2] = max(0.4, length * 0.3 + 0.2)
    points = np.zeros((n + 1, 3))
    points[:, 0] = np.linspace(-length / 2, length / 2, n + 1)
    points[:, 2] = origin[2]
    if case in ("bend", "drop"):
        angles = np.linspace(-0.8, 0.8, n + 1)
        points = np.column_stack((np.sin(angles), np.zeros(n + 1), -np.cos(angles)))
        points *= length / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points += origin - points[0]
    elif case == "coil":
        points = coil_points(config, center=(0, 0, 0.4))
    asset = library.create(
        config,
        origin=origin,
        initial_points=points,
        initial_twist_rad=1.2 if case == "twist" else 0,
        modes=["dynamic", "dynamic"] if case == "drop" else ["kinematic", "dynamic"],
        gravity=-9.81 if case in ("hanging", "drop") else 0,
        ground=case == "drop",
        device=args.device,
    )
    model = asset.model
    reference = model.body_q.numpy().copy()
    initial = asset.state.body_q.numpy().copy()
    targets = wp.clone(asset.state.body_q)
    counter = wp.zeros(1, dtype=int, device=model.device)
    dt = 1 / (60 * args.substeps)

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
                case == "axial",
                0.0,
                0.0,
            ],
            outputs=[asset.state.body_f],
            device=model.device,
        )
        asset.step(dt, targets=targets)
        wp.launch(advance, 1, inputs=[counter], device=model.device)

    graph = None
    if model.device.is_cuda:
        start = model.state()
        start.assign(asset.state)
        substep()
        for state in (asset.state, asset.output):
            state.assign(start)
        counter.zero_()
        asset.pipeline.reset_contact_matching()
        with wp.ScopedCapture(device=model.device) as capture:
            substep()
            asset.output.assign(asset.state)
            asset.state, asset.output = asset.output, asset.state
        graph = capture.graph
    joints = asset.material_joints
    parent = model.joint_parent.numpy()[joints]
    child = model.joint_child.numpy()[joints]
    xp = model.joint_X_p.numpy()[joints]
    xc = model.joint_X_c.numpy()[joints]
    dual = np.r_[asset.lengths[0] / 2, (asset.lengths[:-1] + asset.lengths[1:]) / 2, asset.lengths[-1] / 2]
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    frames = []
    history = []
    twist_history = []
    plug_samples = [[proxy_samples(proxy) for proxy in spec["collision"]] for spec in asset.specs]
    for frame in range(round(args.seconds * 60) + 1):
        if frame:
            for _ in range(args.substeps):
                substep() if graph is None else wp.capture_launch(graph)
        asset.solver.check_cosserat_status()
        q = asset.state.body_q.numpy()
        v = asset.state.body_qd.numpy()
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise AssertionError(f"Nonfinite {asset_id}/{case}")
        gap = q[child, :3] - q[parent, :3] + rotate(q[child, 3:], xc[:, :3]) - rotate(q[parent, 3:], xp[:, :3])
        local = rotate(np.column_stack((-q[parent, 3:6], q[parent, 6])), gap)
        omega = rotate(np.column_stack((-q[:, 3:6], q[:, 6])), v[:, 3:])
        energy = 0.5 * (mass * np.sum(v[:, :3] ** 2, axis=1) + np.einsum("bi,bij,bj->b", omega, inertia, omega))
        angular = asset.state.vbd.cosserat_rotation.numpy()[joints]
        ground_depth = 0.0
        if case == "drop":
            rod_q = q[asset.rod_bodies]
            tangent = rotate(rod_q[:, 3:], [0, 0, 1])
            clearance = rod_q[:, 2] - np.abs(tangent[:, 2]) * asset.lengths / 2 - asset.radii
            minimum = float(clearance.min())
            for end, groups in enumerate(plug_samples):
                for samples, radii in groups:
                    z = q[end, 2] + rotate(q[end, 3:], samples)[:, 2] - radii
                    minimum = min(minimum, float(z.min()))
            ground_depth = max(0.0, -minimum)
            if frame == 0 and ground_depth > 0.001:
                raise AssertionError("Invalid drop fixture: initial cable intersects ground.")
        history.append(
            {
                "time_s": frame / 60,
                "max_joint_gap_m": float(np.linalg.norm(gap, axis=1).max()),
                "mean_axial_strain": float(local[:, 2].sum() / length),
                "max_abs_axial_strain": float(np.abs(local[:, 2] / dual).max()),
                "tip_z_m": float(q[1, 2]),
                "kinetic_energy_J": float(energy.sum()),
                "angular_strain_norm_rad": float(np.linalg.norm(angular)),
                "frame_ground_penetration_m": ground_depth,
                "clamp_drift_m": float(np.linalg.norm(q[0, :3] - initial[0, :3])) if case != "drop" else 0.0,
            }
        )
        frames.append(q)
        twist_history.append(angular)
    np.testing.assert_array_equal(reference, model.body_q.numpy())
    target = args.output / asset_id
    target.mkdir(parents=True, exist_ok=True)
    report = {
        "asset_id": asset_id,
        "case": case,
        "config": config.data,
        "seconds": args.seconds,
        "evidence": "Qualitative simulated response only; no matched physical specimen experiment.",
        "reference": "Natural straight, unit stretch; initial loaded poses are independent of rest and plastic history.",
        "reference_origin_m": origin.tolist(),
        "runtime_overrides": {"segments": n, "substeps": args.substeps, "iterations": args.iterations},
        "mass_kg": float(mass.sum()),
        "max_joint_gap_m": max(h["max_joint_gap_m"] for h in history),
        "max_frame_ground_penetration_m": max(h["frame_ground_penetration_m"] for h in history),
        "max_mean_axial_strain": max(h["mean_axial_strain"] for h in history),
        "tip_displacement_m": float(np.linalg.norm(frames[-1][1, :3] - initial[1, :3])),
        "rest_unchanged": True,
        "history": history,
    }
    (target / f"{case}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(target / f"{case}.npz", poses=frames, times=np.arange(len(frames)) / 60, angular=twist_history)
    summary = {k: v for k, v in report.items() if k not in ("config", "history")}
    print(asset_id, case, "gap", report["max_joint_gap_m"], "axial", report["max_mean_axial_strain"], flush=True)
    if case == "axial" and report["max_mean_axial_strain"] > 0.01:
        raise AssertionError("Over 1% extension under 1 N.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", nargs="+")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["hanging", "bend", "coil", "twist", "drop", "axial"],
        choices=["hanging", "bend", "coil", "twist", "drop", "axial"],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--substeps", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--segments", type=int)
    args = parser.parse_args()
    if args.seconds < 0.1 or min(args.substeps, args.iterations) < 1:
        parser.error("Require positive duration, substeps and iterations.")
    args.output.mkdir(parents=True, exist_ok=True)
    library = CableLibrary()
    existing = args.output / "summary.json"
    results = json.loads(existing.read_text()) if existing.exists() else []
    for asset_id in args.assets or library.names:
        for case in args.cases:
            result = run_case(library, asset_id, case, args)
            results = [row for row in results if (row["asset_id"], row["case"]) != (asset_id, case)]
            results.append(result)
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
