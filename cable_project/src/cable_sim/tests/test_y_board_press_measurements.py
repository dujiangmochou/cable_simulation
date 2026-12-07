# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the prepared Y-board scene's physical measurements."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from _y_board_press_scene import DirectDownRunner, curve_tail_on_table, frame_from_tangent, xiaolong_channel_span


class TestYBoardPressMeasurements(unittest.TestCase):
    def setUp(self):
        self.runner = DirectDownRunner.__new__(DirectDownRunner)
        self.runner.asset = SimpleNamespace(
            rod_bodies=list(range(5)),
            lengths=np.full(5, 0.01),
            config=SimpleNamespace(
                data={"cable": {"section_rigidities": {"shear_N": 1, "stretch_N": 1, "bend_Nm2": 1}}}
            ),
        )
        self.runner.fixture = np.array([0, 0, 0, 0, 0, 0, 1])
        self.runner.args = SimpleNamespace(entry_height_m=0.02)
        self.runner.uncompressed_slot_parameters = {"half_span": 0.005, "half_width": 0.001, "z_range": (0.003, 0.016)}
        self.runner.slot_parameters = self.runner.uncompressed_slot_parameters
        self.runner.main_connector = True
        q = frame_from_tangent([0, 1, 0])
        self.poses = np.array([[0, y, 0.01, *q] for y in (-0.02, -0.01, 0, 0.01, 0.02)])

    def test_channel_requires_crossing_between_grasps(self):
        """Ignore a slot crossing in the cable outside the held material range."""
        self.runner.grasps = [(0.0, 3, 0.0), (0.01, 4, 0.0)]
        self.assertFalse(self.runner.channel_metrics(self.poses)["in_straight_slot"])
        self.runner.grasps = [(0.0, 0, 0.0), (0.04, 4, 0.0)]
        self.assertTrue(self.runner.channel_metrics(self.poses)["in_straight_slot"])
        # The full endpoint cells cross both channel boundaries, but the
        # portion actually between these grasps stops inside those planes.
        self.runner.grasps = [(0.016, 2, -0.004), (0.024, 2, 0.004)]
        self.assertFalse(self.runner.channel_metrics(self.poses)["in_straight_slot"])

    def test_slack_uses_measured_arc_length(self):
        """Compute slack from current geometry rather than reference arclength."""
        self.runner.grasps = [(0.0, 0, 0.0), (0.05, 4, 0.0)]
        shape = self.runner.shape_metrics(self.poses)
        self.assertAlmostEqual(shape["slack_ratio"], (shape["actual_arc_m"] - shape["chord_m"]) / shape["chord_m"])
        self.assertLess(shape["slack_ratio"], 1e-5)

    def test_curved_tail_keeps_local_section_and_cell_lengths(self):
        """Keep the prepared grasp region unchanged while placing the tail on the table."""
        y = np.linspace(0.95, -0.05, 171)
        nodes = np.column_stack((np.zeros_like(y), y, np.full_like(y, 0.01)))
        lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        curved = curve_tail_on_table(
            nodes, lengths, self.runner.fixture, SimpleNamespace(table_size=np.ones(2)), radius_m=0.16, handedness=1
        )
        np.testing.assert_allclose(np.linalg.norm(np.diff(curved, axis=0), axis=1), lengths, atol=1e-10)
        np.testing.assert_allclose(curved[y < 0.24], nodes[y < 0.24])
        self.assertLess(np.abs(curved[:, :2]).max(), 0.49)

    def test_clip_span_checks_actual_jacket_clearance(self):
        """Reject a centerline through the clip wall even if it crosses both planes."""
        centers = np.array([[0, -0.0025, 0.01], [0, 0.0025, 0.01]])
        tangents = np.array([[0, 1, 0], [0, 1, 0]])
        lengths = np.array([0.005, 0.005])
        radii = np.array([0.0018, 0.0018])
        span = xiaolong_channel_span(centers, tangents, lengths, radii, overlap_tolerance_m=0.0)
        self.assertIsNotNone(span)
        self.assertGreater(span["minimum_jacket_clearance_m"], 0)
        centers[:, 2] = 0.00775
        self.assertIsNone(xiaolong_channel_span(centers, tangents, lengths, radii, overlap_tolerance_m=0.0))
        tolerated = xiaolong_channel_span(centers, tangents, lengths, radii, overlap_tolerance_m=0.0001)
        self.assertLess(tolerated["minimum_jacket_clearance_m"], 0)
        centers[:, 2] = 0.01
        centers[:, 0] = 0.0035
        self.assertIsNone(xiaolong_channel_span(centers, tangents, lengths, radii, overlap_tolerance_m=0.0001))


if __name__ == "__main__":
    unittest.main()
