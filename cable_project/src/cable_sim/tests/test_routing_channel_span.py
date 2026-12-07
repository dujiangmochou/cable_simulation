# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check continuous passage rather than phase-dependent rod samples."""

import unittest

import numpy as np

from cable_sim._routing_geometry import rod_channel_span


class TestRoutingChannelSpan(unittest.TestCase):
    def test_crossing_does_not_depend_on_sampling_phase(self):
        length = 1.123 / 96
        directions = np.tile([0, 1, 0], (3, 1))
        for phase in np.linspace(0, length / 4, 31):
            centers = np.c_[np.zeros(3), np.arange(-1, 2) * length + phase, np.full(3, 0.014)]
            self.assertIsNotNone(rod_channel_span(centers, directions, np.full(3, length)))
        centers = np.c_[np.zeros(3), np.arange(-1, 2) * length + 0.002, np.full(3, 0.014)]
        old_samples = np.concatenate([centers + directions * length * f for f in (-0.5, -0.25, 0, 0.25, 0.5)])
        negative = (old_samples[:, 1] > -0.0064) & (old_samples[:, 1] < -0.004)
        self.assertFalse(negative.any(), "Regression fixture must expose the former missed crossing")
        self.assertIsNotNone(rod_channel_span(centers, directions, np.full(3, length)))

    def test_separate_pieces_do_not_form_one_passage(self):
        centers = [[0, -0.008, 0.014], [0, 0.008, 0.014]]
        self.assertIsNone(rod_channel_span(centers, [[0, 1, 0]] * 2, [0.004, 0.004]))

    def test_lateral_and_vertical_departures_are_rejected(self):
        for center in ([0.002, 0, 0.014], [0, 0, 0.019]):
            self.assertIsNone(rod_channel_span([center], [[0, 1, 0]], [0.02]))

    def test_wall_crossing_is_not_a_nominal_channel_span(self):
        """Reject a centerline inside the wall despite an outer-bounds span."""
        center = [[-0.0025, 0, 0.0071]]
        tangent = [[0, 1, 0]]
        options = {"half_span": 0.0045, "z_range": (0, 0.01415)}
        self.assertIsNotNone(rod_channel_span(center, tangent, [0.02], half_width=0.015, **options))
        self.assertIsNone(rod_channel_span(center, tangent, [0.02], half_width=0.0015, **options))


if __name__ == "__main__":
    unittest.main()
