# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check physical routing robots retain non-adjacent link contacts."""

import unittest

import numpy as np

import newton
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._routing_dynamic import DynamicArms


class TestRoutingRobotCollisionFilters(unittest.TestCase):
    def test_planning_margin_does_not_change_physical_joint_limits(self):
        """Tighten the separate IK model while preserving the physical URDF."""
        arm = FrankaFixture(base=[0, 0, 0], gripper=True, label="physical_robot", device="cpu")
        builder = newton.ModelBuilder()
        builder.add_builder(arm.raw)
        physical = builder.finalize(device="cpu")
        before = physical.joint_limit_upper.numpy()
        raw_before = np.array(arm.raw.joint_limit_upper)
        controller = DynamicArms.__new__(DynamicArms)
        controller.arms = [arm]
        controller.limit_planning_elbow(0, -0.5)
        self.assertAlmostEqual(float(arm.model.joint_limit_upper.numpy()[3]), -0.5)
        np.testing.assert_array_equal(physical.joint_limit_upper.numpy(), before)
        np.testing.assert_array_equal(arm.raw.joint_limit_upper, raw_before)

    def test_non_adjacent_links_are_not_blanket_filtered(self):
        """Enable non-adjacent contacts while preserving URDF joint filters."""
        arm = FrankaFixture(base=[0, 0, 0], gripper=True, label="physical_robot", device="cpu", self_collisions=True)
        raw = arm.raw
        pairs = {tuple(sorted(pair)) for pair in raw.shape_collision_filter_pairs}

        def shapes(suffix):
            body = next(i for i, label in enumerate(raw.body_label) if label.endswith(suffix))
            return [
                i
                for i, owner in enumerate(raw.shape_body)
                if owner == body and raw.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
            ]

        second, third, sixth = shapes("link2"), shapes("link3"), shapes("link6")
        self.assertTrue(second and third and sixth)
        self.assertTrue(all(tuple(sorted((a, b))) not in pairs for a in second for b in sixth))
        self.assertTrue(all(tuple(sorted((a, b))) in pairs for a in second for b in third))


if __name__ == "__main__":
    unittest.main()
