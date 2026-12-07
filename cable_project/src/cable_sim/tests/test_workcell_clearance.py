# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that the motion-preview guard detects actual mesh overlaps."""

import unittest

import numpy as np

from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._tangled_workcell import load_scene
from cable_sim.examples.cable._workcell_clearance import WorkcellClearance


class TestWorkcellClearance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = load_scene()["rig"]
        arms = []
        for name, gripper in (("grasp_arm", True), ("scissor_arm", False)):
            cfg = cls.rig[name]
            arms.append(
                FrankaFixture(
                    base=cfg["base_m"], base_rotation=cfg["rotation_xyzw"], gripper=gripper, label=name, device="cpu"
                )
            )
        cls.left, cls.right = arms
        cls.left.solve([-0.28, -0.22, 0.779, 1, 0, 0, 0], iterations=200)
        cls.left.solve([-0.28, -0.22, 0.95, 1, 0, 0, 0], iterations=160)
        cls.right.fk(np.asarray(cls.rig["scissor_ready_joints_rad"]))
        cls.left_poses, cls.right_poses = cls.left._poses.copy(), cls.right._poses.copy()
        cls.guard = WorkcellClearance(cls.left, cls.right, cls.rig)

    def setUp(self):
        self.left._poses = self.left_poses.copy()
        self.right._poses = self.right_poses.copy()

    def test_ready_pose(self):
        """Accept the separated working posture without moving either arm."""
        before = self.left._poses.copy()
        self.assertLessEqual(self.guard.penetration()[0], 0.0002)
        np.testing.assert_array_equal(before, self.left._poses)

    def test_table_overlap(self):
        """Reject a wrist intersecting the table independently of cross-arm contact."""
        self.left._poses[:, 0] += 3
        self.left._poses[6] = [0.1, -0.2, 0.65, 0, 0, 0, 1]
        depth, pair = self.guard.penetration()
        self.assertGreater(depth, 0.001)
        self.assertIn("table", pair)

    def test_cross_arm_overlap(self):
        """Reject coincident links from the two arms."""
        self.left._poses[:, 0] += 3
        self.left._poses[4] = self.right._poses[4]
        depth, pair = self.guard.penetration()
        self.assertGreater(depth, 0.001)
        self.assertTrue(any("grasp_arm" in label for label in pair))
        self.assertTrue(any("scissor_arm" in label for label in pair))

    def test_nonadjacent_self_overlap(self):
        """Retain nonadjacent self contacts omitted by the original guard."""
        self.left._poses[:, 0] += 3
        self.left._poses[4] = self.left._poses[0]
        depth, pair = self.guard.penetration()
        self.assertGreater(depth, 0.001)
        self.assertTrue(all("grasp_arm" in label for label in pair))

    def test_basket_wall_overlap(self):
        """Reject a wrist intersecting the newly added collection basket."""
        self.left._poses[:, 0] += 3
        self.left._poses[6] = [-1.31, -0.20, 0.56, 0, 0, 0, 1]
        basket = CollectionBasket()
        guard = WorkcellClearance(self.left, self.right, self.rig, basket=basket, table_bounds_m=basket.table_bounds)
        depth, pair = guard.penetration()
        self.assertGreater(depth, 0.001)
        self.assertTrue(any("basket/" in label for label in pair))


if __name__ == "__main__":
    unittest.main()
