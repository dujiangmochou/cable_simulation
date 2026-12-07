# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the path and rate invariants required by collision-checked transfers."""

import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim.examples.cable._physical_workcell import CartesianServo
from scripts.run_physical_ten_cable_cut import Controller


class TestPhysicalJointProfile(unittest.TestCase):
    def test_insertion_projects_only_joint_limit_roundoff(self):
        """Accept microradian start roundoff without moving the measured state."""
        initial = np.zeros(7)
        initial[1] = -1 - 2.5e-6
        arm = SimpleNamespace(
            q=initial.copy(),
            probe=initial.copy(),
            gripper=False,
            ik_q=SimpleNamespace(assign=lambda _: None),
            model=SimpleNamespace(
                joint_limit_lower=SimpleNamespace(numpy=lambda: -np.ones(7)),
                joint_limit_upper=SimpleNamespace(numpy=lambda: np.ones(7)),
            ),
        )
        arm.fk = lambda q: setattr(arm, "probe", np.asarray(q).copy())
        arm.tcp = lambda: np.r_[arm.probe[:3], 1, 0, 0, 0]
        guard = SimpleNamespace(penetration=lambda **_: (0.0, None))
        servo = CartesianServo([arm, arm], guard)
        goal = initial.copy()
        goal[1] = -0.9
        plan = servo.insertion_spline(1, [initial, goal])
        self.assertIsNotNone(plan)
        self.assertEqual(plan["curve"](0)[1], -1)
        np.testing.assert_array_equal(arm.q, initial)
        np.testing.assert_array_equal(arm.probe, initial)
        self.assertAlmostEqual(servo.last_insertion_spline_check["command_projection_rad_m"][1], 2.5e-6)
        invalid = initial.copy()
        invalid[1] = -1.001
        self.assertIsNone(servo.insertion_spline(1, [invalid, goal]))
        self.assertEqual(servo.last_insertion_spline_check["reason"], "JOINT_WAYPOINT_OUTSIDE_LIMITS")

    def test_retiming_starts_at_the_first_waypoint_and_restores_preview_state(self):
        """A preview left at the goal must not create a jump in the emitted trajectory."""
        start, goal = np.zeros(7), np.zeros(7)
        goal[0] = 0.2
        arm = SimpleNamespace(q=goal.copy(), probe=goal.copy(), gripper=False)
        arm.fk = lambda q: setattr(arm, "probe", np.asarray(q).copy())
        arm.ik_q = SimpleNamespace(assign=lambda _q: None)
        arm.tcp = lambda: np.r_[arm.probe[:3], 0.0, 0.0, 0.0, 1.0]
        guard = SimpleNamespace(penetration=lambda **_kwargs: (0.0, None))
        controller = Controller.__new__(Controller)
        controller.left, controller.guard, controller.closed = arm, guard, 0.0
        controller.r = SimpleNamespace(robots=SimpleNamespace(arms=[arm, arm]), tool=SimpleNamespace(angle=0.8))
        controller.servo = CartesianServo([arm, arm], guard)
        route = controller.retime_basket_path(
            [start, goal], np.r_[np.zeros(3), 0.0, 0.0, 0.0, 1.0], np.full(3, -1.0), np.ones(3), cartesian_speed=0.039
        )
        self.assertIsNotNone(route)
        q = np.asarray([start, *route[0]])
        velocity = np.diff(q, axis=0) / controller.servo.dt
        acceleration = np.diff(np.vstack((np.zeros(7), velocity, np.zeros(7))), axis=0) / controller.servo.dt
        self.assertLessEqual(float(np.abs(velocity).max()), 0.039 + 1e-6)
        self.assertLessEqual(float(np.abs(acceleration).max()), controller.servo.acceleration + 1e-5)
        np.testing.assert_array_equal(q[-1], goal)
        np.testing.assert_array_equal(arm.q, goal)
        np.testing.assert_array_equal(arm.probe, goal)

    def test_pickup_finishes_rotation_before_entering_the_head_region(self):
        """Keep the intended jaw orientation during the final low descent."""
        original = np.array([0, 0, 0.85, 0, 0, 0, 1.0, 0.012, 0.012])
        arm = SimpleNamespace(q=original.copy(), probe=original.copy(), gripper=True)
        arm.ik_q = SimpleNamespace(assign=lambda _q: None)
        arm.model = SimpleNamespace(
            joint_limit_lower=SimpleNamespace(numpy=lambda: np.full(9, -10.0)),
            joint_limit_upper=SimpleNamespace(numpy=lambda: np.full(9, 10.0)),
        )
        arm.fk = lambda q: setattr(arm, "probe", np.asarray(q).copy())
        arm.tcp = lambda: np.r_[arm.probe[:3], arm.probe[3:7] / np.linalg.norm(arm.probe[3:7])]
        arm.solve = lambda pose, **kwargs: np.r_[pose, kwargs["opening"], kwargs["opening"]]
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        goal = np.array([0, 0, 0.76, 0, 0, np.sqrt(0.5), np.sqrt(0.5)])
        preview = servo.pickup_clearance(0, goal, opening=0.012, closing_angle=0.8)
        self.assertTrue(preview["clear"])
        np.testing.assert_array_equal(arm.q, original)
        np.testing.assert_array_equal(arm.probe, original)
        plan = servo.insertion_spline(0, preview["joint_waypoints"], cartesian_speed=0.008)
        self.assertIsNotNone(plan)
        low_samples = 0
        for q in plan["curve"](np.linspace(0, 1, 501)):
            arm.fk(q)
            pose = arm.tcp()
            if pose[2] < 0.80:
                low_samples += 1
                angle = 2 * np.arccos(np.clip(abs(pose[3:] @ goal[3:]), 0, 1))
                self.assertLess(angle, 0.01)
        self.assertGreater(low_samples, 10)

    def test_interval_collision_holds_before_motion_and_refines_replanning(self):
        arm = SimpleNamespace(q=np.zeros(7), gripper=False, probe=np.zeros(7))

        def fk(q):
            arm.probe = np.asarray(q).copy()

        arm.fk = fk
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (
                (0.001, ("wrist", "housing")) if 0.00001 < arm.probe[0] < 0.00005 else (0, None)
            )
        )
        servo = CartesianServo([arm, arm], guard)
        command = servo.joint_command(0, np.ones(7))
        np.testing.assert_array_equal(command, arm.q)
        self.assertIsNotNone(servo.collision_stop)
        self.assertEqual(servo.joint_segments[0]["elapsed"], 0)
        self.assertEqual(servo.path_resolution[0], 0.002)

    def test_duration_ignores_a_path_to_a_previous_goal(self):
        """Budget the same direct trajectory that joint_command executes."""
        arm = SimpleNamespace(q=np.zeros(7), gripper=False, fk=lambda _q: None)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        servo.paths[0] = [np.full(7, 0.1)]
        goal = np.full(7, 2.0)
        expected = servo.transfer_duration(0, goal)
        for _frame in range(1000):
            arm.q = servo.joint_command(0, goal)
            if servo.joint_arrived(0, goal):
                break
        else:
            self.fail("Transfer did not reach its goal.")
        self.assertAlmostEqual((_frame + 1) * servo.dt, expected, delta=servo.dt)

    def test_follow_checked_segments_with_bounded_rates(self):
        """Stay on each planned segment while limiting joint speed and acceleration."""
        arm = SimpleNamespace(q=np.zeros(7), gripper=False, fk=lambda _q: None)
        guard = SimpleNamespace(penetration=lambda **_kwargs: (0, None))
        servo = CartesianServo([arm, arm], guard)
        middle = np.array([1.2, 0.2, -0.7, 0.04, -0.1, 0.6, 0.3])
        goal = np.array([0.8, -0.5, -0.1, 0.3, 0.4, 0.2, -0.3])
        servo.paths[0] = [middle.copy(), goal.copy()]
        positions = [arm.q.copy()]
        for _ in range(1500):
            command = servo.joint_command(0, goal)
            segment = servo.joint_segments[0]
            direction = segment["goal"] - segment["start"]
            displacement = command - segment["start"]
            ratio = float(displacement @ direction / (direction @ direction))
            np.testing.assert_allclose(displacement, ratio * direction, atol=1e-12)
            arm.q = command
            positions.append(command.copy())
            if servo.joint_arrived(0, goal):
                break
        else:
            self.fail("Transfer did not reach its goal.")
        positions.append(arm.q.copy())
        velocities = np.diff(positions, axis=0) / servo.dt
        accelerations = np.diff(np.vstack((np.zeros(7), velocities)), axis=0) / servo.dt
        self.assertLessEqual(float(np.abs(velocities).max()), servo.speed + 1e-9)
        self.assertLessEqual(float(np.abs(accelerations).max()), servo.acceleration + 1e-8)
        np.testing.assert_allclose(arm.q, goal, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
