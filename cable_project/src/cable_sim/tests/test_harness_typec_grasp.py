# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the random harness connector grasp entry point."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from run_harness_typec_grasp import RandomHarnessGraspContext, random_scene  # noqa: E402


class TestHarnessTypeCGrasp(unittest.TestCase):
    def setUp(self):
        self.experiment = SimpleNamespace(
            asset=SimpleNamespace(
                lengths=[0.4, 0.6],
                specs=[{"type": "usb_c"}, {"type": "usb_c", "dimensions_m": {"housing": [0.011, 0.006, 0.018]}}],
            ),
            grasp_local=[0, 0, -0.009],
        )
        self.context = RandomHarnessGraspContext(self.experiment)
        self.goal = {"cable_id": "z_harness", "material_s_m": 1.0, "arm": 1, "mode": "connector", "end": 1}

    def test_random_start_is_loose(self):
        """Select an ungrasped start while retaining the sampled scene geometry."""
        source = {"seed": 3, "initialization": {"kind": "random_spatial_bights", "length_m": 1.123}}
        result = random_scene(copy.deepcopy(source), 17)
        self.assertEqual(result["seed"], 17)
        self.assertEqual(result["initialization"]["length_m"], 1.123)
        self.assertEqual(result["initialization"]["start_policy"], "settle_then_grasp")
        self.assertFalse(result["pregrasp_start"])
        with self.assertRaisesRegex(ValueError, "RANDOM_SPATIAL_BIGHTS_REQUIRED"):
            random_scene({"initialization": {"kind": "fixed"}}, 17)

    def test_grasp_identity_and_product_are_checked(self):
        """Reject incorrect cable identities, coordinates, products and grasp points."""
        self.assertEqual(self.context.grasp_goal(self.goal).end, 1)
        for key, value in (("cable_id", "other"), ("material_s_m", 0.4), ("local_point_m", [0, 0, -0.002])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.context.grasp_goal({**self.goal, key: value})
        self.experiment.grasp_local = [0, 0, -0.02]
        with self.assertRaisesRegex(ValueError, "GRASP_POINT_OUTSIDE_HOUSING"):
            self.context.grasp_goal({**self.goal, "local_point_m": self.experiment.grasp_local})
        self.experiment.asset.specs[0]["type"] = "usb_a"
        with self.assertRaisesRegex(ValueError, "TYPE_C_TO_TYPE_C_REQUIRED"):
            self.context.grasp_goal(self.goal)


if __name__ == "__main__":
    unittest.main()
