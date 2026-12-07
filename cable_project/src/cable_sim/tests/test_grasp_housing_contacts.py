# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Distinguish housing loads from contact with other cable material."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from fixed_cable_route_y_controller import FixedEndContext  # noqa: E402
from run_harness_typec_grasp import RandomHarnessGraspContext  # noqa: E402


class TestGraspHousingContacts(unittest.TestCase):
    def test_housing_and_non_target_loads_are_distinct(self):
        spec = {
            "dimensions_m": {"housing": [0.01, 0.006, 0.02]},
            "collision": [{"shape": "box", "center_m": [0, 0, -0.01], "half_extents_m": [0.005, 0.003, 0.01]}],
        }
        asset = SimpleNamespace(specs=[None, spec], plug_shapes=[[], [4]], rod_bodies=[11], plug_bodies=[12, 13])
        experiment = SimpleNamespace(
            grasp_only=True,
            asset=asset,
            arms=SimpleNamespace(arms=[None, SimpleNamespace(pads=[1, 2])]),
            shape_body_cpu=np.array([-1, 1, 2, -1, 13, 11]),
            contact_snapshot=lambda: (np.array([1, 2, 1]), np.array([4, 4, 5]), np.array([1.0, 2.0, 3.0])),
        )
        context = RandomHarnessGraspContext(experiment)
        with patch.object(FixedEndContext, "measure", return_value={}):
            result = context.measure(None, None)
        self.assertEqual(result["housing_pad_loads_N"], [1.0, 2.0])
        self.assertEqual(result["non_housing_material_pad_loads_N"], [3.0, 0.0])
        spec["collision"][0]["center_m"] = [0, 0, 0]
        with patch.object(FixedEndContext, "measure", return_value={}):
            self.assertIsNone(context.measure(None, None)["housing_pad_loads_N"])


if __name__ == "__main__":
    unittest.main()
