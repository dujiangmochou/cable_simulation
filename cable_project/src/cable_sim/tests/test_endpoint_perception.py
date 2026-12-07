# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check local sensing and counterexamples to force-only cut triggers."""

import unittest

import numpy as np

from cable_sim.examples.cable._endpoint_perception import PullMonitor, local_cut_observation, project, unproject
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._tangled_workcell import load_scene
from cable_sim.examples.cable.example_dual_franka_endpoint_cut import Example
from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation


class TestEndpointPerception(unittest.TestCase):
    def test_camera_round_trip(self):
        """Recover world points from their pixels and optical depth."""
        camera = {
            "intrinsics_px": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            "world_to_camera": [[1, 0, 0, -0.2], [0, -1, 0, -0.1], [0, 0, -1, 2], [0, 0, 0, 1]],
        }
        points = np.array([[0.1, -0.2, 0.8], [-0.1, 0.05, 1.1]])
        pixels = project(points, camera)
        np.testing.assert_allclose(unproject(pixels, 2 - points[:, 2], camera), points, atol=1e-12)

    def test_sustained_force_with_low_progress(self):
        """Authorize blockage only after a full stable observation window."""
        monitor = PullMonitor(force_threshold=8, window_s=0.4, progress_limit_m=0.003)
        for index in range(25):
            result = monitor.update(index / 60, index * 1e-5, 9, held=True, pulling=True)
            self.assertEqual(result["blocked"], index == 24)

    def test_high_force_while_advancing_is_not_blocked(self):
        """Reject a force-only trigger while extraction is making progress."""
        monitor = PullMonitor(force_threshold=8, window_s=0.4)
        for index in range(120):
            self.assertFalse(monitor.update(index / 60, index / 60 * 0.05, 10, held=True, pulling=True)["blocked"])

    def test_force_spike_does_not_authorize_cut(self):
        """Reject a brief force spike during otherwise low-force holding."""
        monitor = PullMonitor(force_threshold=8, window_s=0.4)
        for index in range(90):
            result = monitor.update(index / 60, 0.1, 12 if 30 <= index < 40 else 1, held=True, pulling=True)
            self.assertFalse(result["blocked"])

    def test_slip_and_passive_holding_clear_stall_history(self):
        """Reject contact loss and a stopped pulling command as blockage evidence."""
        for held, pulling in [(False, True), (True, False)]:
            monitor = PullMonitor()
            for index in range(90):
                self.assertFalse(monitor.update(index / 60, 0, 20, held=held, pulling=pulling)["blocked"])
            self.assertEqual(len(monitor.samples), 0)

    def test_table_without_an_elevated_wire_has_no_cut_site(self):
        """Reject an empty tabletop instead of inventing a hidden cut coordinate."""
        camera = {
            "intrinsics_px": [[100, 0, 40], [0, 100, 40], [0, 0, 1]],
            "world_to_camera": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 2], [0, 0, 0, 1]],
        }
        self.assertIsNone(
            local_cut_observation(
                np.full((80, 80, 3), 230, np.uint8), np.full((80, 80), 1.25), camera, [-0.3, -0.2, 1.05], table_z=0.75
            )
        )

    def test_bounded_grasp_tracking_keeps_the_same_ik_branch(self):
        """Track small pull increments without a discontinuous elbow rotation."""
        rig = load_scene()["rig"]["grasp_arm"]
        demo = Example.__new__(Example)
        demo.left = FrankaFixture(
            base=rig["base_m"], base_rotation=rig["rotation_xyzw"], gripper=True, label="bounded_grasp", device="cpu"
        )
        start = np.array([-0.278, -0.221, 0.75925])
        rotation = _hand_rotation([0.99936, 0.03579, 0])
        demo.left.solve([*start, *rotation], iterations=200)
        demo.grasp_confirmed = True
        direction = np.array([0.04, -0.12, 0.29])
        direction /= np.linalg.norm(direction)
        for distance in np.linspace(0, 0.18, 181):
            previous = demo.left.q.copy()
            goal = np.r_[start + direction * distance, rotation]
            joints = demo._solve_grasp_goal(goal, 0.002)
            self.assertLessEqual(np.max(np.abs(joints[:7] - previous[:7])), 0.035001)
            self.assertLess(np.linalg.norm(demo.left.tcp()[:3] - goal[:3]), 0.005)


if __name__ == "__main__":
    unittest.main()
