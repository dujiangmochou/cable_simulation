# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check physical single-strand pinch and trial pull with two Frankas.

Initialize a straight, dynamic cable at the open jaws, then use joint commands
and contact forces for closure and extraction. This isolates the fingertips
from knot planning. It does not validate acquisition from a table or untying.

uv run --no-sync python scripts/validate_franka_fingertips.py \
    --report ../runs/franka_slender_grasp.json
"""

import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable.example_dual_franka_untie import Example, hand_rotation
from newton.viewer import ViewerNull


def validate(args):
    path = Path(args.report)
    args.report = None
    started = time.perf_counter()
    example = Example(ViewerNull(), args)
    arc = np.r_[0.0, np.cumsum(example.lengths_host)]
    points = np.column_stack((arc - arc[-1] / 2, np.full(len(arc), -0.5), np.full(len(arc), 0.5)))
    rod = newton.Rod(points, radius=example.radius)
    rod.compute_frames()
    rope_poses = np.column_stack(((points[:-1] + points[1:]) / 2, rod.quaternions)).astype(np.float32)

    example.grasp_indices = np.array([args.segments // 2 - 13, args.segments // 2 + 12])
    example.grasp_custom[:] = True
    example.grasp_offsets[:] = 0
    example.grasp_fractions[:] = 0.5
    example.hand_targets = rope_poses[example.grasp_indices, :3].copy()
    example.hand_rotations = np.tile(hand_rotation([1, 0, 0]), (2, 1))
    example.grasp_rotations = example.hand_rotations.copy()
    # Place a straight strand inside nearly closed jaws only at initialization.
    # A positive gap activates the compliant contact before gravity loses it.
    example.opening[:] = 0.0045
    example._solve_ik(200)
    example.robot_state.joint_q.assign(example.joint_command)
    example.robot_state.joint_qd.zero_()
    newton.eval_fk(example.robot_model, example.robot_state.joint_q, example.robot_state.joint_qd, example.robot_state)
    # Center the initial fixture on measured FK tips, retaining any small IK
    # residual instead of starting with one pad penetrating the cable.
    tips = example._tips()
    selected_arc = 0.5 * (arc[example.grasp_indices] + arc[example.grasp_indices + 1])
    fraction = (arc - selected_arc[0]) / (selected_arc[1] - selected_arc[0])
    points = tips[0] + fraction[:, None] * (tips[1] - tips[0])
    rod = newton.Rod(points, radius=example.radius)
    rod.compute_frames()
    rope_poses = np.column_stack(((points[:-1] + points[1:]) / 2, rod.quaternions)).astype(np.float32)
    example.hand_targets = tips.copy()
    robot_clearance = wp.array([np.inf, np.inf], dtype=float)
    example._check_robot(example.robot_state, robot_clearance)
    print(f"Initial fixture robot gaps [all, inter-arm]: {robot_clearance.numpy()} m", flush=True)
    if robot_clearance.numpy()[0] < 0.0001 or robot_clearance.numpy()[1] < 0.01:
        raise ValueError("The initial robot fixture lacks the controller's required clearance.")
    poses = np.vstack((example.robot_state.body_q.numpy(), rope_poses))
    example.state_0.body_q.assign(poses)
    example.state_0.body_qd.zero_()
    example.robot_state.body_f.zero_()
    example.state_0.body_f.zero_()
    example.solver.reset(example.state_0, flags=0)
    example.minimum.fill_(np.inf)
    example.maximum.zero_()
    example.failures.zero_()
    example.proxy_maximum.zero_()
    example.tool_minimum.fill_(np.inf)
    example.robot_gap.fill_(np.inf)
    example.hold_side, example.pull_side = 0, 1
    example.hold_index, example.pull_index = map(int, example.grasp_indices)
    example.pull_direction = np.array([-1.0, 0, 0])
    example.purpose, example.closing_sides = "pull", (0, 1)
    example._set_phase("close_pull", 0.2, opening=args.closed_finger_position)
    example._capture()
    example._check_robot(example.robot_state, example.robot_gap)
    example.history.clear()
    example.actions = []
    example._record()
    saved_poses, saved_times = [example.state_0.body_q.numpy()], [0.0]
    failure = None
    trial_measurement = None
    physics_started = time.perf_counter()
    try:
        for _ in range(args.num_frames):
            example.step()
            saved_poses.append(example.state_0.body_q.numpy())
            saved_times.append(example.sim_time)
            if example.trial_verified:
                break
        if not example.trial_verified:
            raise AssertionError("The single-strand trial did not finish within the frame budget.")
        trial_measurement = example._verify_trial_pull()
        example.test_post_step()
        if example.maximum.numpy()[2] > 0.1 or example.maximum.numpy()[3] > 0.003:
            raise AssertionError("The reaction coupling did not converge during the grasp trial.")
    except (AssertionError, RuntimeError, ValueError) as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "settings": vars(args),
                    "wall_time_s": time.perf_counter() - started,
                    "physics_wall_time_s": time.perf_counter() - physics_started,
                    "simulation_time_s": example.sim_time,
                    "validation_scope": "straight_strand_grasp_trial",
                    "validation_passed": failure is None and example.trial_verified,
                    "failure": failure,
                    "tight_verified": False,
                    "trial_measurement": trial_measurement,
                    "maximum_coupling_residual": example.maximum.numpy()[2:].tolist(),
                    "actions": example.actions,
                    "history": example.history,
                    "scope": f"A dynamic straight cable initialized between nearly closed jaws, with {args.arm_mode} arms and {args.finger_mode} fingers; contact closure and 10 mm trial extraction, without knot acquisition or untying.",
                },
                indent=2,
            )
            + "\n"
        )
        np.savez_compressed(
            path.with_suffix(".npz"),
            poses=saved_poses,
            times=saved_times,
            lengths=example.lengths_host,
            radius=example.radius,
            cable_begin=example.cable_begin,
            robot_base_height=args.base_height,
            table_half_width=example.table_half_width,
            fingertips=args.fingertips,
        )
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    parser = Example.create_parser()
    parser.set_defaults(
        segments=48,
        fingertips="slender",
        support_grip_force=3.0,
        pull_grip_force=1.0,
        friction_anchor_memory=True,
        max_grasp_retries=0,
        stop_after="trial",
        num_frames=100,
        pull_distance=0.03,
        report="../runs/franka_slender_grasp.json",
    )
    arguments = parser.parse_args()
    if arguments.resume:
        parser.error("This validation creates its own initial fixture; --resume is not supported.")
    if arguments.stop_after != "trial":
        parser.error("This validation requires --stop-after trial.")
    if arguments.device:
        wp.set_device(arguments.device)
    validate(arguments)
