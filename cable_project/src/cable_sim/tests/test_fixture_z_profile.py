# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check transfer of Z-harness contact parameters to the local pull experiment."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from cable_sim._fixture_z_profile import apply_profile, load_profile


class TestFixtureZProfile(unittest.TestCase):
    def setUp(self):
        """Read the existing scene and make independent material buffers."""
        self.config, self.digest = load_profile(Path(__file__).parents[1] / "configs/routing/z_harness.json")

    def asset(self, length):
        """Make jacket, core, Y and robot-pad slots with distinct identities."""
        return SimpleNamespace(
            lengths=[length],
            rod_shapes=[0],
            model=SimpleNamespace(
                shape_material_ke=wp.array([18000.0, 18000.0, 18000.0, 18000.0], dtype=float, device="cpu")
            ),
        )

    def test_reference_preserves_core_and_robot(self):
        """Apply the soft jacket and Y pair without softening core or robot pads."""
        reference = self.config["y_contact_resolution"]["reference_segment_length_m"]
        a = self.asset(reference)
        before = json.dumps(self.config, sort_keys=True)
        result = apply_profile(a, self.config, [2])
        np.testing.assert_allclose(a.model.shape_material_ke.numpy(), [1000, 18000, 1000, 18000])
        self.assertEqual(result["core"], self.config["cable_contact_core"])
        self.assertEqual(json.dumps(self.config, sort_keys=True), before)
        self.assertEqual(len(self.digest), 64)

    def test_fine_resolution_has_positive_pair(self):
        """Keep a finite 500 N/m contact pair when Y's mixing contribution is zero."""
        a = self.asset(self.config["y_contact_resolution"]["reference_segment_length_m"] / 2)
        result = apply_profile(a, self.config, [2])
        self.assertEqual(result["fixture_coefficient_N_m"], 0)
        self.assertEqual(result["jacket_fixture_pair_stiffness_N_m"], 500)
        np.testing.assert_allclose(a.model.shape_material_ke.numpy(), [1000, 18000, 0, 18000])

    def test_reject_unrepresentable_resolution(self):
        """Reject a negative surface coefficient rather than silently changing the law."""
        a = self.asset(self.config["y_contact_resolution"]["reference_segment_length_m"] / 4)
        with self.assertRaises(ValueError):
            apply_profile(a, self.config, [2])


if __name__ == "__main__":
    unittest.main()
