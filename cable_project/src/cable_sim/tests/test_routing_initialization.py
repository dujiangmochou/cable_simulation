# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the routing runner's reuse of the original random cable sampler."""

import copy
import unittest

import numpy as np

from cable_sim.data_cable import CableAssetConfig
from cable_sim.examples.cable._routing_initialization import sample_random_placement, subdivide_placement


class TestRoutingInitialization(unittest.TestCase):
    def test_subdivide_without_changing_accepted_curve(self):
        """Refine rods while preserving every accepted point and total length."""
        config = CableAssetConfig.load()
        config.data["cable"].update(length_m=1.123, segments=96)
        points, metadata = sample_random_placement(config, {}, seed=20261028, board_top_m=0.76635)
        fine, info = subdivide_placement(points, metadata, 192)
        np.testing.assert_array_equal(fine[::2], points)
        np.testing.assert_allclose(fine[1::2], (points[:-1] + points[1:]) / 2, atol=1e-15)
        self.assertAlmostEqual(np.linalg.norm(np.diff(fine, axis=0), axis=1).sum(), 1.123)
        self.assertEqual(info["subdivision_factor"], 2)
        self.assertEqual(info["source_resolved_points_world_m"], metadata["resolved_points_world_m"])
        with self.assertRaises(ValueError):
            subdivide_placement(points, metadata, 150)

    def test_seed_controls_the_actual_shape(self):
        """Reproduce a seed and change the curve when its seed changes."""
        config = CableAssetConfig.load()
        config.data["cable"].update(length_m=1.123, segments=96)
        first, metadata = sample_random_placement(config, {}, seed=20261028, board_top_m=0.76635)
        repeated, _ = sample_random_placement(config, {}, seed=20261028, board_top_m=0.76635)
        changed, _ = sample_random_placement(config, {}, seed=20261029, board_top_m=0.76635)
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.allclose(first, changed))
        self.assertEqual(metadata["sampled_shape"]["kind"], "random_spatial_bights")

    def test_end_heading_rotates_the_sampled_curve_without_deformation(self):
        config = CableAssetConfig.load()
        config.data["cable"].update(length_m=1.0, segments=96)
        plain, _ = sample_random_placement(config, {}, seed=42, board_top_m=0.76635)
        rotated, metadata = sample_random_placement(
            config, {"end_heading_rad": 0.4}, seed=42, board_top_m=0.76635
        )
        np.testing.assert_allclose(rotated[:, 2], plain[:, 2])
        np.testing.assert_allclose(np.linalg.norm(np.diff(rotated, axis=0), axis=1),
                                   np.linalg.norm(np.diff(plain, axis=0), axis=1), atol=1e-12)
        tangent = rotated[-1, :2] - rotated[-2, :2]
        self.assertAlmostEqual(np.arctan2(tangent[1], tangent[0]), 0.4)
        self.assertEqual(metadata["end_heading_rad"], 0.4)

    def test_preserve_length_clearance_curvature_and_material(self):
        """Keep physical parameters and the sampler's bounded, spatial folds."""
        config = CableAssetConfig.load()
        config.data["cable"].update(length_m=1.123, segments=96)
        before = copy.deepcopy(config.data)
        points, metadata = sample_random_placement(config, {}, seed=20261028, board_top_m=0.76635)
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        np.testing.assert_allclose(lengths, 1.123 / 96, atol=1e-12)
        self.assertEqual(before, config.data)
        self.assertAlmostEqual(float(points[:, 2].min()), 0.76635 + 0.040)
        self.assertGreater(float(np.ptp(points[:, 2])), 0.050)
        self.assertLess(metadata["maximum_adjacent_turn_deg"], np.degrees(lengths.max() / 0.045))
        self.assertEqual(metadata["endpoint_policy"], "random_pose_without_straight_leaders")
        tangents = edges / lengths[:, None]
        self.assertLess(float(tangents[0] @ tangents[1]), 0.9999)
        self.assertLess(float(tangents[-1] @ tangents[-2]), 0.9999)


if __name__ == "__main__":
    unittest.main()
