# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check candidate routing waypoints from a recorded pose without physics."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from run_fixed_cable_route_y import ROOT, ApprovedExperiment

from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._routing_geometry import fixture_wrap
from cable_sim.skills import GraspHandle, ZHarnessSkillContext
from cable_sim.skills._routing import _route_waypoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preview", type=Path, default=ROOT / "outputs/fixed_cable_y_peg_initial_1m_01")
    parser.add_argument("--pull-m", type=float, default=0.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not already exist")
    e = ApprovedExperiment(args.preview, args.device)
    saved = np.load(args.run / "final_state.npz")
    for state in (e.asset.state, e.asset.output):
        state.body_q.assign(saved["body_q"])
        state.body_qd.assign(saved["body_qd"])
        state.vbd.cosserat_plastic.assign(saved["cosserat_plastic"])
    e.arms.measure(e.asset.state)
    start = np.asarray(e.arms.tcp(1, e.asset.state))
    plug = e.asset.state.body_q.numpy()[e.asset.plug_bodies[1]]
    point = plug[:3] + rotate(plug[3:], e.grasp_local)
    peg = next(item for item in e.bench.layout.data["fixtures"] if item["id"] == "PEG")
    radius, _ = fixture_wrap(peg)
    center = e.bench.fixture_poses["PEG"][:3]
    angle = math.atan2(point[1] - center[1], point[0] - center[0])
    initial_radius = float(np.linalg.norm(point[:2] - center[:2]))
    initial_height = float(point[2] - e.bench.top)
    context = ZHarnessSkillContext(e)
    handle = GraspHandle("z_harness", float(sum(e.asset.lengths)), 1, "connector", 1, tuple(e.grasp_local))
    rows = []
    for direction, degrees, route_radius, height in (
        ("clockwise", 120, 0.16, initial_height),
        ("clockwise", 90, 0.16, initial_height),
        ("clockwise", 120, 0.19, initial_height),
        ("clockwise", 90, 0.19, initial_height),
        ("clockwise", 120, 0.12, initial_height),
        ("clockwise", 90, 0.12, initial_height),
        ("counterclockwise", 90, initial_radius, initial_height),
        ("clockwise", 90, initial_radius, initial_height),
        ("counterclockwise", 60, initial_radius, initial_height),
        ("clockwise", 60, initial_radius, initial_height),
        ("counterclockwise", 90, initial_radius + 0.02, initial_height),
        ("clockwise", 90, initial_radius + 0.02, initial_height),
    ):
        sign = 1 if direction == "counterclockwise" else -1
        final_angle = angle + sign * math.radians(degrees)
        target = start.copy()
        yaw = sign * math.radians(degrees)
        target[3:] = multiply([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], start[3:])
        offset = rotate(inverse(start[3:]), point - start[:3])
        target[:3] = center + np.array([route_radius * math.cos(final_angle), route_radius * math.sin(final_angle), height]) - rotate(target[3:], offset)
        row = {"direction": direction, "degrees": degrees, "radius_m": route_radius, "height_m": height,
               "target_pose": target.tolist(), "orientation_mode": "follow_peg", "passed": False}
        try:
            waypoints, _ = _route_waypoints(start, point, center, radius + e.asset.config.data["cable"]["radius_m"], target,
                                            direction, 0.005, math.pi / 12, tracking_margin=0.005,
                                            routing_height=float(e.bench.top + height), route_radius=route_radius,
                                            orientation_mode="follow_peg")
            if args.pull_m:
                pull = target.copy()
                pull[:2] += args.pull_m * np.array([math.cos(final_angle), math.sin(final_angle)])
                row["pull_target_pose"] = pull.tolist()
                waypoints.append(pull)
            context.routing_preflight(handle, waypoints)
            row["passed"] = True
        except ValueError as exc:
            row["reason"] = str(exc)
        row["diagnostic"] = getattr(context, "routing_preflight_diagnostic", {})
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("direction", "degrees", "radius_m", "height_m", "passed")}), flush=True)
        args.output.write_text(json.dumps({"physics_steps": 0, "source_recorded_state": str(args.run), "candidates": rows}, indent=2) + "\n")
        if row["passed"]:
            break


if __name__ == "__main__":
    main()
