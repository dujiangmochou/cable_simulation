# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure cable cursor tracking, stop response and motion after release."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable.example_cable_library import Example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Require responsive tracking and quick stopping.")
    parser.add_argument(
        "--assets", nargs="+", default=["cat6_utp_2m_yellow", "usb_cc_60w_pvc_1m_white", "schuko_c13_3m_black"]
    )
    options = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    viewer = newton.viewer.ViewerGL(headless=True)
    results = []
    try:
        for name in options.assets:
            args = Example.create_parser().parse_args(["--viewer", "null", "--asset", name])
            example = Example(viewer, args)
            scene, asset = example.scene, example.items[0][0]
            for part, body in [("plug", 0), ("jacket", asset.rod_bodies[len(asset.rod_bodies) // 2])]:
                example.reset_instances()
                poses = scene.state.body_q.numpy()
                point = poses[body, :3] + rotate(poses[body, 3:], asset.model.body_com.numpy()[body])
                scene.pick(scene.state, wp.vec3(point + np.array([0, 0, 0.5])), wp.vec3(0, 0, -1))
                picked = int(scene.picking.pick_body.numpy()[0])
                assert picked >= 0
                local = scene.picking.pick_state.numpy()["picked_point_local"][0].copy()
                start = scene.picking.pick_state.numpy()["picked_point_world"][0].copy()
                points, speeds, errors = [], [], []
                for frame in range(180):
                    goal = start + np.array([0.20, 0, 0.04]) * min((frame + 1) / 30, 1)
                    if frame < 60:
                        settings = scene.picking.pick_state.numpy()
                        settings["picking_target_world"] = goal
                        scene.picking.pick_state.assign(settings)
                    elif frame == 60:
                        scene.picking.release()
                    example.step()
                    q = scene.state.body_q.numpy()
                    v = scene.state.body_qd.numpy()
                    actual = q[picked, :3] + rotate(q[picked, 3:], local)
                    points.append(actual)
                    errors.append(float(np.linalg.norm(actual - goal)))
                    speeds.append(float(np.linalg.norm(v[:, :3], axis=1).max()))
                points = np.asarray(points)
                item = {
                    "id": name,
                    "part": part,
                    "mass_kg": float(scene.mass.sum()),
                    "tracking_error_at_stop_m": errors[29],
                    "tracking_error_after_hold_m": float(np.mean(errors[50:60])),
                    "overshoot_m": float(np.maximum(points[30:60, 0] - goal[0], 0).max()),
                    "held_speed_at_release_m_s": speeds[59],
                    "max_speed_0_5s_after_release_m_s": speeds[89],
                    "max_speed_1s_after_release_m_s": speeds[119],
                    "picked_travel_after_release_m": float(np.linalg.norm(np.diff(points[60:], axis=0), axis=1).sum()),
                    "config": asset.config.data,
                }
                results.append(item)
                print(json.dumps({k: v for k, v in item.items() if k != "config"}), flush=True)
                if options.check:
                    assert item["tracking_error_after_hold_m"] < 0.04, item
                    assert item["held_speed_at_release_m_s"] < 0.06, item
                    assert item["max_speed_1s_after_release_m_s"] < 0.025, item
    finally:
        viewer.close()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
