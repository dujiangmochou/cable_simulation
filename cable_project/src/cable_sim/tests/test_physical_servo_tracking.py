# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check Cartesian tracking at the actual small control-interval scale."""

import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim._data_cable_geometry import multiply, rotate
from cable_sim.data_cable import _cpu_graphs_available
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._physical_workcell import CartesianServo, set_joints


class TestPhysicalServoTracking(unittest.TestCase):
    def test_endpoint_check_does_not_require_a_direct_tcp_path(self):
        """A reachable endpoint can require a curved path, but must be collision-free."""
        arm = SimpleNamespace(
            q=np.zeros(7),
            preview=np.zeros(7),
            gripper=False,
            ik_q=SimpleNamespace(assign=lambda _q: None),
            model=SimpleNamespace(
                joint_limit_lower=SimpleNamespace(numpy=lambda: np.full(7, -3.0)),
                joint_limit_upper=SimpleNamespace(numpy=lambda: np.full(7, 3.0)),
            ),
        )
        arm.fk = lambda q: setattr(arm, "preview", q.copy())
        arm.tcp = lambda: np.array([arm.preview[0], 4 * arm.preview[0] * (1 - arm.preview[0]), 0, 0, 0, 0, 1])
        arm.solve = lambda _pose, **_kwargs: np.array([1.0, 0, 0, 0, 0, 0, 0])
        servo = CartesianServo([arm], SimpleNamespace())
        servo.clearance = lambda _index: (0.0, None)
        target = np.array([1.0, 0, 0, 0, 0, 0, 1])

        self.assertIsNone(servo.pose_configuration(0, target, continuous_tcp=True))
        self.assertTrue(all(check.get("held_tcp_excursion") for check in servo.last_configuration_checks))
        self.assertIsNotNone(servo.pose_configuration(0, target, endpoint_only=True))
        np.testing.assert_array_equal(arm.q, np.zeros(7))
        np.testing.assert_array_equal(arm.preview, np.zeros(7))

        servo.clearance = lambda _index: (0.001, ("robot", "obstacle"))
        self.assertIsNone(servo.pose_configuration(0, target, endpoint_only=True))
        self.assertTrue(all("endpoint_collision_depth_m" in check for check in servo.last_configuration_checks))
        np.testing.assert_array_equal(arm.q, np.zeros(7))

    def test_free_axis_ignores_twist_but_still_controls_tilt(self):
        """A cable-axis spin may be free while perpendicular wrist tilt remains controlled."""
        arm = FrankaFixture(base=[0, 0, 0], gripper=True, label="free_axis_regression", device="cpu")
        initial, origin = arm.q.copy(), arm.tcp().copy()
        axis = rotate(origin[3:], np.array([0.0, 0.0, 1.0]))
        perpendicular = np.cross(axis, [1.0, 0.0, 0.0])
        perpendicular /= np.linalg.norm(perpendicular)
        commands = []
        for direction in (None, axis, perpendicular):
            goal = origin.copy()
            goal[:3] += [0.01, -0.01, 0.01]
            if direction is not None:
                goal[3:] = multiply(np.r_[direction * np.sin(0.3), np.cos(0.3)], origin[3:])
            set_joints(arm, initial)
            servo = CartesianServo([arm], SimpleNamespace(penetration=lambda **_kwargs: (0.0, None)))
            commands.append(servo.command(0, goal, posture_gain=0, free_rotation_axis=np.array([0.0, 0.0, 1.0])))
        np.testing.assert_allclose(commands[0], commands[1], atol=1e-9)
        self.assertGreater(float(np.linalg.norm(commands[2] - commands[0])), 1e-5)

    def test_position_task_does_not_follow_an_unrequested_orientation(self):
        """Dropping the rotation task must remove it from both residual and Jacobian."""
        arm = FrankaFixture(base=[0, 0, 0], gripper=True, label="position_task_regression", device="cpu")
        initial, target = arm.q.copy(), arm.tcp().copy()
        target[:3] += [0.01, -0.01, 0.01]
        rotated = target.copy()
        rotated[3:] = multiply([1.0, 0.0, 0.0, 0.0], target[3:])
        commands = []
        for goal in (target, rotated):
            set_joints(arm, initial)
            servo = CartesianServo([arm], SimpleNamespace(penetration=lambda **_kwargs: (0.0, None)))
            commands.append(servo.command(0, goal, posture_gain=0, rotation_weight=0.0))
        np.testing.assert_allclose(commands[0], commands[1], atol=1e-10)
        self.assertGreater(float(np.linalg.norm(commands[0] - initial)), 1e-5)

    def test_brake_holds_when_no_checked_candidate_is_safe(self):
        """Keep the actual joints when every braking candidate is obstructed."""
        joints = np.zeros(7)
        arm = SimpleNamespace(
            q=joints.copy(),
            fk=lambda _q: None,
            model=SimpleNamespace(
                joint_limit_lower=SimpleNamespace(numpy=lambda: np.full(7, -1.0)),
                joint_limit_upper=SimpleNamespace(numpy=lambda: np.full(7, 1.0)),
            ),
        )
        servo = CartesianServo([arm], SimpleNamespace(penetration=lambda **_kwargs: (0.00021, ("base", "wrist"))))
        servo.velocity[0][:] = 0.1
        command = servo.brake_command(0)
        np.testing.assert_array_equal(command, joints)

    def test_interval_preview_rejects_an_obstacle_between_safe_endpoints(self):
        """Reject an interior robot collision while restoring the actual start pose."""
        arm = SimpleNamespace(preview=np.zeros(7))
        arm.fk = lambda q: setattr(arm, "preview", q.copy())
        servo = CartesianServo.__new__(CartesianServo)
        servo.arms = [arm]
        servo.clearance = lambda _index: (
            (0.00021, ("base", "wrist")) if 0.0004 < arm.preview[0] < 0.0006 else (0.0, None)
        )
        start, target = np.zeros(7), np.zeros(7)
        target[0] = 0.001
        depth, pair = servo.interval_clearance(0, start, target)
        self.assertGreater(depth, 0.0002)
        self.assertEqual(pair, ("base", "wrist"))
        np.testing.assert_array_equal(arm.preview, start)

    @unittest.skipUnless(_cpu_graphs_available(), "CPU graph support is required")
    def test_graph_preserves_long_ik_solve_and_updated_targets(self):
        """Match all IK iterations when reusing a graph for a different target."""
        arm = FrankaFixture(base=[0, 0, 0], gripper=True, label="ik_graph_regression", device="cpu")
        initial = arm.q.copy()
        origin = arm.tcp()
        for offset in ([0.03, -0.02, 0.02], [-0.02, 0.03, -0.01]):
            target = origin.copy()
            target[:3] += offset
            arm.use_graph = False
            set_joints(arm, initial)
            expected = arm.solve(target, iterations=160)
            arm.use_graph = True
            set_joints(arm, initial)
            actual = arm.solve(target, iterations=160)
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
        self.assertEqual(list(arm.ik_graphs), [160])

    def test_descend_to_a_sliding_head_without_orientation_drift(self):
        """Reach a moving target while retaining joint rate and acceleration bounds."""
        joints = [-0.8018528, -0.01987846, 0.43423872, -2.487711, -1.858875, 1.8027162, 1.5577891, 0.0048, 0.0048]
        arm = FrankaFixture(
            base=[-0.32, 0.27, 1.18],
            base_rotation=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
            initial_joints=joints,
            gripper=True,
            label="tracking_regression",
            device="cpu",
        )
        guard = SimpleNamespace(penetration=lambda **_kwargs: (0, None))
        servo = CartesianServo([arm, arm], guard)
        goal = np.array([0.09073177, -0.08349089, 0.76, 0.99804026, 0.06257512, 0, 0])
        goal[3:] /= np.linalg.norm(goal[3:])
        velocity = np.zeros(7)
        for _ in range(720):
            goal[1] -= 0.0005 * servo.dt
            previous = arm.q.copy()
            command = servo.command(0, goal, opening=0.0048, cartesian_speed=0.008, posture_gain=0)
            next_velocity = (command[:7] - previous[:7]) / servo.dt
            self.assertLessEqual(float(np.max(np.abs(next_velocity))), servo.speed + 1e-6)
            self.assertLessEqual(float(np.max(np.abs(next_velocity - velocity))), servo.acceleration * servo.dt + 1e-6)
            velocity = next_velocity
            set_joints(arm, command)
        actual = arm.tcp()
        self.assertLess(float(np.linalg.norm(actual[:3] - goal[:3])), 0.001)
        angle = 2 * np.arccos(np.clip(abs(actual[3:] @ goal[3:]), 0, 1))
        self.assertLess(float(angle), 0.006)


if __name__ == "__main__":
    unittest.main()
