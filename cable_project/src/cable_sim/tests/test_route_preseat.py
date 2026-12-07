# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Geometric route and insertion-budget regression tests."""

import math
import unittest

import numpy as np

from cable_sim.skills._routing import _route_waypoints
from cable_sim.skills._routing_preseat import _preseat_candidates, _tangent_path


class TestRoutePreseat(unittest.TestCase):
    def setUp(self):
        self.geometry = {
            "fixed_point_m": [0.12, 0.04, 0.02],
            "center_m": [0.0, 0.0, 0.0],
            "y_pre_m": [-0.18, 0.06, 0.028],
            "y_axis_world": [-1.0, 0.0, 0.0],
            "available_material_length_m": 0.8,
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.002,
            "peg_contact_height_m": 0.025,
            "peg_top_m": 0.06,
            "y_press_height_m": 0.006,
        }

    def test_tangencies_and_contact_radius(self):
        """Place tangent points on the cable-centerline contact cylinder."""
        a, b, center = np.array([0.12, 0.04, 0.02]), np.array([-0.15, 0.06, 0.028]), np.zeros(3)
        for direction in ("clockwise", "counterclockwise"):
            path = _tangent_path(a, b, center, 0.017, direction, 0.025)
            first, last = path["entry_tangent_m"], path["exit_tangent_m"]
            self.assertAlmostEqual(np.dot((first - a)[:2], first[:2]), 0, places=10)
            self.assertAlmostEqual(np.dot((b - last)[:2], last[:2]), 0, places=10)
            np.testing.assert_allclose(np.linalg.norm(path["arc_m"][:, :2], axis=1), 0.017, atol=1e-12)
            self.assertAlmostEqual(path["length_m"], np.linalg.norm(a - first) + 0.017 * path["sweep_rad"]
                                   + np.linalg.norm(b - last), places=12)

    def test_budget_rejects_short_material_and_preserves_side(self):
        """Reject insufficient rest length without replacing the requested direction."""
        candidates = _preseat_candidates(self.geometry, direction="clockwise", minimum_sweep_rad=0.0)
        self.assertTrue(any(row["feasible"] for row in candidates))
        self.assertTrue(all(row["direction"] == "clockwise" for row in candidates))
        short = _preseat_candidates({**self.geometry, "available_material_length_m": 0.20},
                                    direction="clockwise", minimum_sweep_rad=0.0)
        self.assertTrue(short)
        self.assertFalse(any(row["feasible"] for row in short))

    def test_full_turn_adds_real_contact_arc_and_robot_waypoints(self):
        """Budget and sample the additional full revolution instead of shortening it."""
        a, b, center = np.array([0.12, 0.04, 0.02]), np.array([-0.15, 0.06, 0.028]), np.zeros(3)
        short = _tangent_path(a, b, center, 0.017, "clockwise", 0.025)
        full = _tangent_path(a, b, center, 0.017, "clockwise", 0.025, minimum_sweep_rad=2 * math.pi)
        self.assertGreaterEqual(full["sweep_rad"], 2 * math.pi)
        self.assertAlmostEqual(full["length_m"] - short["length_m"], 2 * math.pi * 0.017)
        start = np.array([0.1, 0, 0.025, 0, 0, 0, 1.0])
        path, sweep = _route_waypoints(start, start[:3], center, 0.017, start, "clockwise", 0.005,
                                       math.pi / 12, route_radius=0.1, minimum_sweep=2 * math.pi)
        self.assertAlmostEqual(sweep, -2 * math.pi)
        self.assertGreaterEqual(len(path), 25)

    def test_larger_offset_consumes_slack(self):
        """Account for the additional material consumed by a more distant grasp."""
        rows = _preseat_candidates(self.geometry, direction="clockwise", d_values_m=(0.04, 0.08),
                                   minimum_sweep_rad=0.0)
        self.assertAlmostEqual(rows[0]["slack_pre_m"] - rows[1]["slack_pre_m"], 0.04)
        self.assertGreater(rows[0]["delta_L_press_m"], 0.06)

    def test_finite_peg_height_and_overhead_budget(self):
        """Reject a contact arc above the finite peg and include vertical press travel."""
        with self.assertRaisesRegex(ValueError, "PEG_CONTACT_HEIGHT_OUTSIDE_STEM"):
            _preseat_candidates({**self.geometry, "peg_contact_height_m": 0.07})
        rows = _preseat_candidates(self.geometry, direction="clockwise", minimum_sweep_rad=0.0)
        flat = _preseat_candidates({**self.geometry, "y_press_height_m": self.geometry["y_pre_m"][2]},
                                   direction="clockwise", minimum_sweep_rad=0.0)
        self.assertGreater(rows[0]["delta_L_press_m"], flat[0]["delta_L_press_m"])


if __name__ == "__main__":
    unittest.main()
