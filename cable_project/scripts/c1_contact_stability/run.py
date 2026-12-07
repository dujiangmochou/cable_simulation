# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Run reproducible Newton cable contact experiments; see README.md."""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig


class Fixture:
    """A fixed box provides a planar raised fixture for a cable to slide across."""

    def build(self, builder, cfg):
        self.shape = builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0, 0, 0.01)), hx=0.04, hy=0.08, hz=0.01, cfg=cfg
        )


def box_sdf(points):
    """Signed distance to the rigid box [m]."""
    d = np.abs(points - [0, 0, 0.01]) - [0.04, 0.08, 0.01]
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(np.max(d, axis=-1), 0)


def penetration(asset, poses, fixture):
    """Sample each capsule center axis; radii are already included in the gap."""
    q = poses[asset.rod_bodies]
    axes = rotate(q[:, 3:], np.array([0.0, 0.0, 1.0]))
    # Plane is exact for a capsule. Box minimum is a sampled upper bound on gap.
    u = np.linspace(-0.5, 0.5, 33)
    points = q[:, None, :3] + axes[:, None, :] * asset.lengths[:, None, None] * u[None, :, None]
    gap = points[:, :, 2] - asset.radii[:, None]
    if fixture:
        gap = np.minimum(gap, box_sdf(points) - asset.radii[:, None])
    depth = np.maximum(-np.min(gap, axis=1), 0)
    return depth


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run_case(root, case):
    directory = root / case["id"]
    directory.mkdir(parents=True, exist_ok=True)
    cfg = CableAssetConfig.load()
    cfg.data["cable"].update(length_m=0.3, segments=case["segments"])
    cfg.data["simulation"].update(
        iterations=case["iterations"], contact_stiffness_N_m=case["stiffness_N_m"], friction=case["friction"]
    )
    fixture = Fixture() if case["scene"] == "fixture" else None
    z = 0.023 if fixture else 0.014
    nodes = np.column_stack(
        (
            np.linspace(-0.15, 0.15, case["segments"] + 1),
            np.zeros(case["segments"] + 1),
            np.full(case["segments"] + 1, z),
        )
    )
    save_json(
        directory / "config.json",
        {
            "experiment": case,
            "asset": cfg.data,
            "geometry": {
                "ground_z_m": 0,
                "box_center_m": [0, 0, 0.01] if fixture else None,
                "box_half_extents_m": [0.04, 0.08, 0.01] if fixture else None,
                "initial_nodes_m": nodes.tolist(),
            },
            "grasp": {
                "body": "last rod segment center",
                "stiffness_N_m": 120,
                "damping": "2*sqrt(120*total_cable_mass)",
                "force_cap": "12*total_cable_mass*9.81",
            },
        },
    )
    rows, frames = [], []
    started = time.perf_counter()
    failure = None
    reached = False
    release_start = None
    try:
        asset = CableAsset(
            cfg,
            nodes,
            modes=["dynamic", "dynamic"],
            ground=True,
            fixtures=[fixture] if fixture else [],
            device=case["device"],
        )
        body = asset.rod_bodies[-1]
        mass = float(asset.model.body_mass.numpy()[asset.rod_bodies + asset.plug_bodies].sum())
        anchor = asset.state.body_q.numpy()[body, :3].copy()
        previous = wp.empty_like(asset.state.body_q)
        num = round(case["duration_s"] / case["dt_s"])
        for i in range(num):
            t = (i + 1) * case["dt_s"]
            pose = asset.state.body_q.numpy()
            vel = asset.state.body_qd.numpy()
            if (
                release_start is None
                and t > case["load_end_s"]
                and (pose[body, 0] - anchor[0] >= case["required_displacement_m"] or t >= case["pull_end_s"])
            ):
                reached = bool(pose[body, 0] - anchor[0] >= case["required_displacement_m"])
                release_start = t
            if release_start is not None and t - release_start >= case["release_s"]:
                break
            phase = (
                "settle"
                if t <= case["settle_s"]
                else "load"
                if t <= case["load_end_s"]
                else "pull"
                if release_start is None
                else "release"
            )
            if phase == "load" and (i == 0 or i * case["dt_s"] <= case["settle_s"]):
                anchor = pose[body, :3].copy()
            displacement = (
                max(0.0, min(t - case["load_end_s"], case["pull_end_s"] - case["load_end_s"])) * case["speed_m_s"]
            )
            target = anchor + np.array(
                [
                    displacement,
                    0,
                    -case["down_m"] * np.clip((t - case["settle_s"]) / (case["load_end_s"] - case["settle_s"]), 0, 1),
                ]
            )
            force = np.zeros(3)
            if phase in ("load", "pull"):
                force = 120 * (target - pose[body, :3]) - 2 * math.sqrt(120 * mass) * vel[body, :3]
                force *= min(1.0, 12 * mass * 9.81 / max(np.linalg.norm(force), 1e-12))
            asset.state.clear_forces()
            f = asset.state.body_f.numpy()
            f[body, :3] += force
            asset.state.body_f.assign(f)
            # First-step rebaseline uses input pose; later steps use solver history.
            wp.copy(previous, asset.state.body_q if i == 0 else asset.solver.body_q_prev)
            tick = time.perf_counter()
            asset.step(case["dt_s"])
            pose2 = asset.state.body_q.numpy()
            velocity = asset.state.body_qd.numpy()
            elapsed = time.perf_counter() - tick
            if not np.isfinite(pose2).all() or not np.isfinite(velocity).all():
                failure = f"nonfinite state at step {i + 1}"
                break
            asset.solver.check_cosserat_status()
            depth = penetration(asset, pose2, fixture is not None)
            contacting = depth[depth > 0]
            # Forces are reconstructed from the contacts used by this step.
            contacts = asset.contacts
            count = int(contacts.rigid_contact_count.numpy()[0])
            if count > contacts.rigid_contact_max:
                raise RuntimeError("rigid contact buffer overflow")
            b0, b1, _, _, cf, _ = asset.solver.collect_rigid_contact_forces(
                asset.state.body_q, previous, contacts, case["dt_s"]
            )
            bb0, bb1, ff = b0.numpy()[:count], b1.numpy()[:count], cf.numpy()[:count]
            rods = asset.rod_bodies
            mask0, mask1 = np.isin(bb0, rods), np.isin(bb1, rods)
            env = (mask0 & (bb1 < 0)) | (mask1 & (bb0 < 0))
            net = ff[env & mask1].sum(axis=0) - ff[env & mask0].sum(axis=0)
            rows.append(
                {
                    "time_s": t,
                    "phase": phase,
                    "target_displacement_m": displacement,
                    "actual_displacement_m": float(pose2[body, 0] - anchor[0]),
                    "pull_force_x_N": float(force[0]),
                    "grasp_force_norm_N": float(np.linalg.norm(force)),
                    "tracking_error_m": float(np.linalg.norm(target - pose2[body, :3]))
                    if phase in ("load", "pull")
                    else None,
                    "environment_contact_force_x_N": float(net[0]),
                    "environment_contact_force_z_N": float(net[2]),
                    "max_penetration_m": float(depth.max()),
                    "mean_penetration_m": float(contacting.mean()) if len(contacting) else 0.0,
                    "p95_penetration_m": float(np.percentile(contacting, 95)) if len(contacting) else 0.0,
                    "penetrating_segment_count": int(len(contacting)),
                    "rigid_contact_count_all": count,
                    "max_step_position_change_m": float(
                        np.linalg.norm(pose2[asset.rod_bodies, :3] - pose[asset.rod_bodies, :3], axis=1).max()
                    ),
                    "max_speed_m_s": float(np.linalg.norm(velocity[asset.rod_bodies, :3], axis=1).max()),
                    "step_runtime_s": elapsed,
                }
            )
            if i % max(1, num // 80) == 0 or i == num - 1:
                frames.append(pose2[asset.rod_bodies, :3].tolist())
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    with (directory / "history.csv").open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    save_json(directory / "frames.json", {"rod_centers_m": frames})
    result = {
        **case,
        "status": "failed" if failure else "completed" if reached else "target_not_reached",
        "required_displacement_reached": reached,
        "pull_end_actual_displacement_m": next(
            (r["actual_displacement_m"] for r in reversed(rows) if r["phase"] == "pull"), None
        ),
        "pull_end_target_displacement_m": next(
            (r["target_displacement_m"] for r in reversed(rows) if r["phase"] == "pull"), None
        ),
        "failure": failure,
        "nonfinite_detected": bool(failure and "nonfinite" in failure),
        "steps_recorded": len(rows),
        "total_runtime_s": time.perf_counter() - started,
        "max_penetration_m": max((r["max_penetration_m"] for r in rows), default=None),
        "mean_penetration_m": float(np.mean([r["mean_penetration_m"] for r in rows])) if rows else None,
        "max_force_N": max((r["grasp_force_norm_N"] for r in rows), default=None),
        "final_actual_displacement_m": rows[-1]["actual_displacement_m"] if rows else None,
        "mean_step_runtime_s": float(np.mean([r["step_runtime_s"] for r in rows])) if rows else None,
    }
    save_json(directory / "summary.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--output", type=Path, default=Path("results/c1_contact_stability"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plot-python", default=sys.executable)
    parser.add_argument(
        "--max-penetration-m",
        type=float,
        default=None,
        help="Optional user-defined acceptance limit; no default threshold.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = {
        "scene": "plane",
        "segments": 12,
        "iterations": 12,
        "dt_s": 1 / 240,
        "stiffness_N_m": 18000.0,
        "friction": 0.35,
        "duration_s": 6.8,
        "release_s": 0.3,
        "required_displacement_m": 0.02,
        "settle_s": 0.3,
        "load_end_s": 0.5,
        "pull_end_s": 6.5,
        "speed_m_s": 0.01,
        "down_m": 0.001,
        "device": args.device,
        "seed": 0,
    }
    cases = [{**base, "id": "A_plane"}, {**base, "id": "B_fixture", "scene": "fixture"}]
    sweeps = {
        "iterations": [4, 8, 24],
        "dt_s": [1 / 120, 1 / 480],
        "segments": [8, 16],
        "stiffness_N_m": [9000.0, 36000.0],
        "friction": [0.0, 0.7],
    }
    if args.mode == "full":
        for key, values in sweeps.items():
            for index, value in enumerate(values):
                cases.append({**base, "id": f"C_{key}_{index}", key: value, "sweep_parameter": key})
    results = []
    for case in cases:
        result = run_case(args.output, case)
        result["penetration_limit_m"] = args.max_penetration_m
        result["within_limit"] = (
            None
            if args.max_penetration_m is None or result["max_penetration_m"] is None
            else result["max_penetration_m"] <= args.max_penetration_m
        )
        results.append(result)
    keys = sorted({k for item in results for k in item})
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    save_json(args.output / "manifest.json", {"mode": args.mode, "cases": cases, "results": results})
    proc = subprocess.run([args.plot_python, str(Path(__file__).with_name("plot.py")), str(args.output)], check=False)
    if proc.returncode:
        print("Plot generation failed; rerun plot.py with a Python environment containing matplotlib.", file=sys.stderr)
    if proc.returncode or any(r["status"] != "completed" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
