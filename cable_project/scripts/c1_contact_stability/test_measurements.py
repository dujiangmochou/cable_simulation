# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Check the geometric penetration measurements against known shapes."""

import unittest
from types import SimpleNamespace

import numpy as np
from run import box_sdf, penetration


class TestMeasurements(unittest.TestCase):
    def test_plane_uses_capsule_radius_and_orientation(self):
        """Measure the lowest capsule surface rather than its centerline."""
        asset = SimpleNamespace(rod_bodies=[0], lengths=np.array([0.02]), radii=np.array([0.002]))
        horizontal = np.array([[0, 0, 0.001, 0, 2**-0.5, 0, 2**-0.5]])
        self.assertAlmostEqual(penetration(asset, horizontal, False)[0], 0.001)
        vertical = np.array([[0, 0, 0.011, 0, 0, 0, 1]])
        self.assertAlmostEqual(penetration(asset, vertical, False)[0], 0.001)

    def test_box_signed_distance_and_capsule_gap(self):
        """Recover the box surface and detect a known capsule overlap."""
        np.testing.assert_allclose(box_sdf(np.array([[0, 0, 0.02], [0, 0, 0.01]])), [0, -0.01], atol=1e-12)
        asset = SimpleNamespace(rod_bodies=[0], lengths=np.array([0.02]), radii=np.array([0.002]))
        pose = np.array([[0, 0, 0.021, 0, 2**-0.5, 0, 2**-0.5]])
        self.assertAlmostEqual(penetration(asset, pose, True)[0], 0.001)


if __name__ == "__main__":
    unittest.main()
