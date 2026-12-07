# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep live cutter retries at the same authorized material connection."""

import unittest

from scripts.run_physical_ten_cable_cut import Controller


class TestPhysicalCutPlanning(unittest.TestCase):
    def test_retry_another_orientation_before_advancing_the_connection(self):
        for reason, contact in (
            ({"check": {"collision_depth_m": 0.001, "collision_pair": ["left", "right"]}}, True),
            ({"reason": "The connection moved during insertion."}, False),
        ):
            with self.subTest(reason=reason):
                controller = Controller.__new__(Controller)
                controller.cut_s, controller.cut_feed, controller.cut_roll = 0.4, 0.065, 0.2
                controller.cut_candidate_index = 0
                controller.cut_candidates = [0.4, 0.42]
                controller.selections = [{"cut_attempts": [{}]}]
                phases = []
                controller.transition = phases.append
                controller.retry_cut_contact(reason)
                self.assertEqual(controller.cut_candidate_index, 0)
                self.assertEqual(controller.cut_s, 0.4)
                self.assertEqual(phases, ["settle_cutter_retry"])
                self.assertIn((0.4, 0.065, 0.2), controller.rejected_cut_poses)
                self.assertEqual(bool(controller.cut_contact_conflicts), contact)


if __name__ == "__main__":
    unittest.main()
