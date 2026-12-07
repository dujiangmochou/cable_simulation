# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check physical collection geometry and measured containment."""

import unittest

import numpy as np

import newton
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket


class TestCollectionBasket(unittest.TestCase):
    def test_static_walls(self):
        """Build solid walls and two physical mounting hooks outside the table."""
        basket = CollectionBasket()
        builder = newton.ModelBuilder()
        basket.build(builder, builder.ShapeConfig(mu=0.65))
        self.assertEqual(builder.shape_count, 11)
        self.assertLess(basket.center[0] + basket.size[0] / 2, basket.table_bounds[0][0])
        self.assertLess(basket.rim, basket.table_bounds[1][2])
        self.assertTrue(all(body == -1 for body in builder.shape_body))
        self.assertTrue(all(flag & newton.ShapeFlags.COLLIDE_SHAPES for flag in builder.shape_flags))
        self.assertTrue(all(mu == 0.65 for mu in builder.shape_material_mu))

    def test_measured_containment(self):
        """Count settled points only when they lie inside the physical basket."""
        basket = CollectionBasket()
        center = np.r_[basket.center, basket.floor + 0.02]
        points = np.array([center, center + np.array([0.02, 0.03, 0.02])])
        self.assertTrue(basket.contains(points))
        for offset in ([0.3, 0, 0], [0, 0.3, 0], [0, 0, -0.03], [0, 0, 0.4]):
            self.assertFalse(basket.contains(np.array([center, center + offset])))

    def test_contact_at_the_authored_inner_wall_is_inside(self):
        """Do not subtract a full wall thickness from a half-thickness panel."""
        basket = CollectionBasket()
        _name, wall_center, wall_half = next(part for part in basket.boxes if part[0] == "basket/left")
        inner_face = wall_center[0] + wall_half[0]
        radius = 0.0018
        point = np.array([inner_face + radius + 0.0001, basket.center[1], basket.floor + radius + 0.0001])
        self.assertTrue(basket.contains(point[None]))
        segment = point[None, None, :] + np.array([[[0, -0.01, 0], [0, 0.01, 0]]])
        self.assertTrue(basket.contains_rods(segment, [radius], capsules=[True]))
        segment[:, :, 0] -= 0.001
        self.assertFalse(basket.contains_rods(segment, [radius], capsules=[True]))


if __name__ == "__main__":
    unittest.main()
