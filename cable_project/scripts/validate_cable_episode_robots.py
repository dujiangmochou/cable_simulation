# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify dual-Franka actuation and snapshot replay in initialized episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import EpisodeRecord
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


def validate(path, device, output):
    record = EpisodeRecord.load(path)
    runtime = EpisodeRuntime(record, device=device, initial_state=path.parent / "initial.npz")
    robots = runtime.robots
    if robots is None or len(robots.arms) != 2:
        raise AssertionError("Episode must include the two original Franka fixtures.")
    before = runtime.asset.state.body_q.numpy().copy()
    velocity = runtime.asset.state.body_qd.numpy().copy()
    histories = {key: getattr(runtime.asset.state.vbd, f"cosserat_{key}").numpy().copy() for key in _HISTORY_FIELDS}
    directory = output / record.data["scene"]
    runtime.save_state(directory, "initial")
    index = 1 if robots.wrist_cutter else 0
    goal = robots.arms[index].tcp().copy()
    goal[:3] += [0.01, 0.0, -0.01 if robots.wrist_cutter else 0.02]
    start = robots.arms[index].tcp().copy()
    robots.command_pose(index, goal)
    runtime.advance(0.25, monitor=False)
    current = runtime.asset.state.body_q.numpy()
    errors = [float(np.max(np.abs(current[arm.bodies] - arm.state.body_q.numpy()))) for arm in robots.arms]
    displacement = float(np.linalg.norm(robots.arms[index].tcp()[:3] - start[:3]))
    if max(errors) > 1e-5 or displacement < 0.001 or not np.isfinite(current).all():
        raise AssertionError(f"Robot actuation failed: FK errors {errors}, displacement {displacement}.")
    wrist_error = None
    if robots.wrist_cutter:
        wrist_error = float(np.max(np.abs(current[runtime.tool.bodies] - runtime.tool.poses())))
        if wrist_error > 1e-5:
            raise AssertionError(f"Scissors detached from wrist: {wrist_error}.")
    runtime.save_state(directory, "moved")
    runtime.restore_initial(directory / "initial.npz")
    np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), before)
    np.testing.assert_array_equal(runtime.asset.state.body_qd.numpy(), velocity)
    for key, expected in histories.items():
        np.testing.assert_array_equal(getattr(runtime.asset.state.vbd, f"cosserat_{key}").numpy(), expected)
    return {
        "scene": record.data["scene"],
        "episode": str(path.resolve()),
        "physics_fingerprint": record.physics_fingerprint,
        "pad_counts": [len(a.pads) for a in robots.arms],
        "max_fk_body_pose_error": max(errors),
        "tcp_displacement_m": displacement,
        "wrist_pose_error": wrist_error,
        "initial_poses_velocities_histories_bitwise_equal": True,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", type=Path, required=True, help="Initialized routing episode.json.")
    parser.add_argument("--removal", type=Path, required=True, help="Initialized removal episode.json.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("../runs/random_dual_franka/robot_validation"))
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    results = [validate(path, args.device, args.output) for path in (args.routing, args.removal)]
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"passed": True, "results": results}
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
