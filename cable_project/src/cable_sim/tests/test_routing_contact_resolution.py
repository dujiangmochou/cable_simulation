# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep distributed jacket compression consistent under rod subdivision."""

import unittest

from cable_sim.examples.cable._routing_contact import fixture_stiffness_for_resolution


class TestRoutingContactResolution(unittest.TestCase):
    def test_subdivision_preserves_stiffness_per_length(self):
        """Preserve reference guide compliance after halving rod length."""
        length = 1.123 / 96
        first, pair = fixture_stiffness_for_resolution(1000, 1000, length, length)
        second, fine_pair = fixture_stiffness_for_resolution(1000, 1000, length / 2, length)
        self.assertAlmostEqual(first, 1000)
        self.assertAlmostEqual(second, 0)
        self.assertAlmostEqual((1000 + second) / 2, fine_pair)
        self.assertAlmostEqual(pair / length, fine_pair / (length / 2))
        with self.assertRaises(ValueError):
            fixture_stiffness_for_resolution(1000, 1000, length / 3, length)


if __name__ == "__main__":
    unittest.main()
