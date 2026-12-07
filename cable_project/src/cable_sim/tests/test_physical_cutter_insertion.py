# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check insertion interiors and moving blades before accepting a cut orientation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from cable_sim.examples.cable._physical_workcell import CartesianServo


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value).copy()

    def assign(self, value):
        self.value = np.asarray(value).copy()

    def numpy(self):
        return self.value.copy()


class _CartesianArm:
    """A translational fixture that exposes exact IK for obstacle-query tests."""

    def __init__(self):
        self.q = np.array([-0.2, 0, 0, 0, 0, 0, 0], dtype=float)
        self.ik_q = _Array(self.q[None])
        self.model = SimpleNamespace(joint_limit_lower=_Array([-1] * 7), joint_limit_upper=_Array([1] * 7))
        self.fk(self.q)

    def fk(self, q):
        self.pose = np.r_[q[:3], 0, 0, 0, 1]

    def tcp(self):
        return self.pose.copy()

    def solve(self, pose, **_kwargs):
        return np.r_[pose[:3], 0, 0, 0, 0]


class TestPhysicalCutterInsertion(unittest.TestCase):
    def test_saved_joint_path_avoids_repeating_ik_and_search(self):
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(wraps=arm.solve)
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (
                (0.01, ("arm", "obstacle")) if abs(arm.pose[0]) < 0.05 and arm.pose[1] < 0.1 else (0, None)
            )
        )
        servo = CartesianServo([arm, arm], guard)
        servo._joint_path = Mock(side_effect=AssertionError("Unexpected path search"))
        path = np.tile(arm.q, (4, 1))
        path[1, 1] = 0.2
        path[2, :2] = [0.2, 0.2]
        path[3, 0] = 0.2
        result = servo.pose_configuration(1, np.r_[path[-1, :3], 0, 0, 0, 1], preferred_path=path)
        np.testing.assert_array_equal(result, path[-1])
        np.testing.assert_array_equal(servo.paths[1], path[1:])
        np.testing.assert_array_equal(arm.q, path[0])
        arm.solve.assert_not_called()
        self.assertTrue(servo.last_configuration_checks[0]["saved_path_valid"])

    def test_saved_joint_path_rejects_changed_obstacle(self):
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(wraps=arm.solve)
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (0.01, ("arm", "obstacle")) if abs(arm.pose[0]) < 0.05 else (0, None)
        )
        servo = CartesianServo([arm, arm], guard)
        servo._joint_path = Mock(side_effect=AssertionError("Unexpected path search"))
        path = np.tile(arm.q, (2, 1))
        path[-1, 0] = 0.2
        self.assertIsNone(servo.pose_configuration(1, np.r_[path[-1, :3], 0, 0, 0, 1], preferred_path=path))
        self.assertEqual(servo.last_configuration_checks[0]["collision_pair"], ("arm", "obstacle"))
        np.testing.assert_array_equal(arm.q, path[0])
        arm.solve.assert_not_called()

    def test_saved_joint_path_rejects_a_different_start(self):
        arm = _CartesianArm()
        arm.gripper = False
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        path = np.zeros((2, 7))
        self.assertIsNone(servo.pose_configuration(1, np.array([0, 0, 0, 0, 0, 0, 1]), preferred_path=path))
        self.assertTrue(servo.last_configuration_checks[0]["start_mismatch"])

    def test_saved_joint_path_preserves_the_checked_start_connection(self):
        """Execute the checked connector when the measured start has shifted."""
        arm = _CartesianArm()
        arm.gripper = False
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        path = np.tile(arm.q, (2, 1))
        path[0, 1] = 0.02
        path[-1, 0] = -0.1
        result = servo.pose_configuration(1, np.r_[path[-1, :3], 0, 0, 0, 1], preferred_path=path)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(servo.paths[1], path)

    def test_saved_path_retargets_one_endpoint_without_repeating_search(self):
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(wraps=arm.solve)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        servo._joint_path = Mock(side_effect=AssertionError("Unexpected path search"))
        path = np.tile(arm.q, (2, 1))
        path[-1, 0] = -0.1
        result = servo.pose_configuration(
            1,
            np.array([-0.09, 0, 0, 0, 0, 0, 1]),
            preferred_path=path,
            retarget_path_endpoint=True,
        )
        self.assertIsNotNone(result)
        self.assertEqual(arm.solve.call_count, 1)
        self.assertAlmostEqual(servo.paths[1][-1][0], -0.09)
        self.assertAlmostEqual(path[-1, 0], -0.1)
        self.assertTrue(servo.last_configuration_checks[0]["saved_path_valid"])

    def test_geometric_candidates_still_require_collision_free_paths(self):
        """Reject an accurate endpoint whose path crosses the obstacle."""
        arm = _CartesianArm()
        arm.gripper = False
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (0.01, ("arm", "obstacle")) if abs(arm.pose[0]) < 0.05 else (0, None)
        )
        servo = CartesianServo([arm, arm], guard)
        servo.ik_backend = "frankik"
        target = arm.q.copy()
        target[0] = 0.2
        servo._geometric_candidates[0] = SimpleNamespace(solve=lambda *_args, **_kwargs: [target])
        servo._joint_path = lambda *_args, **_kwargs: None
        original = arm.q.copy()
        result = servo.pose_configuration(0, np.r_[target[:3], 0, 0, 0, 1], prefer_nearby=True)
        self.assertIsNone(result)
        self.assertEqual(servo.last_configuration_checks[0]["collision_pair"], ("arm", "obstacle"))
        np.testing.assert_array_equal(arm.q, original)

    def test_bad_geometric_residual_falls_back_to_numerical_ik(self):
        """Keep numerical fallback when geometric candidates miss the target."""
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(wraps=arm.solve)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        servo.ik_backend = "frankik"
        servo._geometric_candidates[0] = SimpleNamespace(solve=lambda *_args, **_kwargs: [arm.q.copy()])
        result = servo.pose_configuration(0, np.array([-0.1, 0, 0, 0, 0, 0, 1]), prefer_nearby=True)
        self.assertIsNotNone(result)
        self.assertEqual(arm.solve.call_count, 1)
        self.assertGreater(servo.last_configuration_checks[0]["position_error_m"], 0.0015)
        self.assertEqual(servo.last_configuration_checks[1]["ik_backend"], "newton_lm")

    def test_explicit_posture_prior_precedes_geometric_branch_search(self):
        """Reuse a verified branch before exploring different elbow postures."""
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(wraps=arm.solve)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        servo.ik_backend = "frankik"
        candidate_solver = Mock()
        servo._geometric_candidates[0] = candidate_solver
        result = servo.pose_configuration(
            0,
            np.array([-0.1, 0, 0, 0, 0, 0, 1]),
            preferred_configuration=arm.q.copy(),
            prefer_nearby=True,
        )
        self.assertIsNotNone(result)
        candidate_solver.solve.assert_not_called()
        self.assertEqual(arm.solve.call_count, 1)

    def test_failed_posture_prior_still_uses_geometric_branch_coverage(self):
        """Retain the fallback when an old installation's seed misses a pose."""
        arm = _CartesianArm()
        arm.gripper = False
        arm.solve = Mock(return_value=arm.q.copy())
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        servo.ik_backend = "frankik"
        target = arm.q.copy()
        target[0] = -0.1
        candidates = SimpleNamespace(solve=Mock(return_value=[target]))
        servo._geometric_candidates[0] = candidates
        result = servo.pose_configuration(
            0,
            np.r_[target[:3], 0, 0, 0, 1],
            preferred_configuration=arm.q.copy(),
            prefer_nearby=True,
        )
        self.assertIsNotNone(result)
        self.assertEqual(arm.solve.call_count, 1)
        candidates.solve.assert_called_once()
        self.assertEqual(servo.last_configuration_checks[-1]["ik_backend"], "frankik_geometric")

    def test_valid_joint_limit_plateau_avoids_cubic_overshoot(self):
        """Keep the original joint limits and zero endpoint velocities."""
        arm = _CartesianArm()
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        waypoints = np.zeros((5, 7))
        waypoints[:, 0] = [0.8, 0.95, 1.0, 1.0, 1.0]
        plan = servo.insertion_spline(0, waypoints)
        self.assertIsNotNone(plan)
        curve = plan["curve"]
        positions = curve(np.linspace(0, 1, 10001))
        self.assertLessEqual(float(positions[:, 0].max()), 1.0)
        self.assertGreaterEqual(float(positions[:, 0].min()), 0.8)
        np.testing.assert_allclose(curve([0, 1], 1), 0, atol=1e-12)

    def test_gripper_spline_preserves_the_finger_speed_limit(self):
        """A constant wrist pose still needs time for the physical fingers."""
        arm = _CartesianArm()
        arm.gripper = True
        arm.q = np.r_[np.zeros(7), 0.035, 0.035]
        arm.model = SimpleNamespace(joint_limit_lower=_Array([-1] * 9), joint_limit_upper=_Array([1] * 9))
        arm.fk(arm.q)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        waypoints = np.stack((arm.q, arm.q.copy()))
        waypoints[-1, -2:] = 0.001
        plan = servo.insertion_spline(0, waypoints)
        self.assertIsNotNone(plan)
        positions = [arm.q.copy()]
        for _ in range(1000):
            arm.q = servo.insertion_command(0, plan)
            positions.append(arm.q.copy())
            if plan["elapsed"] >= plan["duration"]:
                break
        else:
            self.fail("Finger trajectory did not finish.")
        self.assertLessEqual(float(np.abs(np.diff(positions, axis=0)[:, -2:] / servo.dt).max()), 0.012)
        np.testing.assert_allclose(arm.q[-2:], 0.001, atol=1e-12)

    def test_large_early_finger_motion_does_not_stretch_the_entire_path(self):
        """Allocate time to finger travel independently of later dense waypoints."""
        arm = _CartesianArm()
        arm.gripper = True
        arm.q = np.r_[np.zeros(7), 0.005, 0.005]
        arm.model = SimpleNamespace(joint_limit_lower=_Array([-1] * 9), joint_limit_upper=_Array([1] * 9))
        arm.fk(arm.q)
        servo = CartesianServo([arm, arm], SimpleNamespace(penetration=lambda **_kwargs: (0, None)))
        waypoints = np.repeat(arm.q[None], 22, axis=0)
        waypoints[1:, -2:] = 0.030
        waypoints[2:, 0] = np.linspace(0.004, 0.080, 20)
        plan = servo.insertion_spline(0, waypoints, cartesian_speed=0.008)
        self.assertIsNotNone(plan)
        self.assertLess(plan["duration"], 30)
        derivative = plan["curve"](np.linspace(0, 1, 10001), 1) / plan["duration"]
        self.assertLessEqual(float(np.abs(derivative[:, -2:]).max()), 0.012)
        self.assertLessEqual(float(np.abs(derivative[:, 0]).max()), 0.008)

    def test_spline_execution_limits_speed_and_acceleration(self):
        arm = _CartesianArm()
        arm.q[:] = 0
        arm.fk(arm.q)
        guard = SimpleNamespace(penetration=lambda **_kwargs: (0, None))
        servo = CartesianServo([arm, arm], guard)
        waypoints = np.zeros((5, 7))
        waypoints[:, 0] = [0, 0.014, 0.030, 0.045, 0.065]
        plan = servo.insertion_spline(1, waypoints)
        self.assertIsNotNone(plan)
        positions = [arm.q.copy()]
        for _ in range(2000):
            arm.q = servo.insertion_command(1, plan)
            positions.append(arm.q.copy())
            if plan["elapsed"] >= plan["duration"]:
                break
        else:
            self.fail("Insertion did not finish.")
        positions.append(arm.q.copy())
        velocities = np.diff(positions, axis=0) / servo.dt
        accelerations = np.diff(np.vstack((np.zeros(7), velocities)), axis=0) / servo.dt
        self.assertLessEqual(float(np.abs(velocities).max()), servo.speed)
        self.assertLessEqual(float(np.abs(accelerations).max()), servo.acceleration)
        self.assertLessEqual(float(np.abs(velocities[:, 0]).max()), 0.015)
        np.testing.assert_allclose(arm.q, waypoints[-1], atol=1e-12)

    def test_spline_rejects_an_obstacle_between_its_knots(self):
        arm = _CartesianArm()
        original = arm.q.copy()
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (0.002, ("wrist", "table")) if 0.026 < arm.tcp()[0] < 0.04 else (0, None)
        )
        servo = CartesianServo([arm, arm], guard)
        waypoints = np.zeros((2, 7))
        waypoints[1, 0] = 0.065
        self.assertIsNone(servo.insertion_spline(1, waypoints))
        np.testing.assert_array_equal(arm.q, original)

    def check_path(self, obstacle):
        arm = _CartesianArm()
        original = arm.q.copy()
        original_pose = arm.tcp()
        guard = SimpleNamespace(penetration=lambda **kwargs: obstacle(arm.tcp()[0], kwargs["angle"]))
        servo = CartesianServo([arm, arm], guard)
        result = servo.insertion_clearance(1, np.zeros(7), np.array([0.065, 0, 0, 0, 0, 0, 1]), closing_angle=-0.22)
        np.testing.assert_array_equal(arm.q, original)
        np.testing.assert_array_equal(arm.tcp(), original_pose)
        np.testing.assert_array_equal(arm.ik_q.numpy(), original[None])
        return result

    def test_safe_insertion_restores_the_actual_robot_state(self):
        self.assertTrue(self.check_path(lambda _x, _angle: (0, None))["clear"])

    def test_free_endpoints_do_not_hide_an_insertion_obstacle(self):
        result = self.check_path(lambda x, _angle: (0.002, ("wrist", "table")) if 0.026 < x < 0.04 else (0, None))
        self.assertFalse(result["clear"])
        self.assertEqual(result["collision_pair"], ("wrist", "table"))

    def test_blade_closure_is_checked_between_its_end_angles(self):
        result = self.check_path(lambda _x, angle: (0.002, ("blade", "table")) if 0.25 < angle < 0.35 else (0, None))
        self.assertFalse(result["clear"])
        self.assertEqual(result["collision_pair"], ("blade", "table"))


if __name__ == "__main__":
    unittest.main()
