# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the fixture-free table uses one physical and visual tabletop."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

import newton
from cable_sim.routing import RoutingBench, RoutingLayout

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from _harness_scene import GraspTable, plug_rod_contact_mask  # noqa: E402


class TestGraspTable(unittest.TestCase):
    def test_plug_rod_contacts_exclude_table_and_rod_self_contacts(self):
        # Connector/rod pairs can appear in either contact order.  A table
        # body is -1 and arm body 30 is unrelated to cable self-intersection.
        body0 = np.array([1, 10, 10, 1, 1, 30, 2])
        body1 = np.array([10, 2, 11, -1, 2, 10, 30])
        mask = plug_rod_contact_mask(body0, body1, [1, 2], [10, 11])
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False, False])

    def test_no_fixture_or_board_shapes(self):
        data = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())["layout"]
        table = GraspTable(RoutingLayout(data))
        routing = RoutingBench(RoutingLayout(data))
        self.assertTrue(routing.fixture_poses)
        self.assertFalse(table.fixture_poses)
        self.assertFalse(table.visuals)
        self.assertEqual([box[0] for box in table.boxes], ["tabletop"])
        self.assertEqual(table.top, data["table"]["height_m"])
        builder = newton.ModelBuilder()
        table.build(builder, builder.default_shape_cfg)
        self.assertEqual(builder.shape_label, ["bench/tabletop"])
        self.assertEqual(set(table.shapes), {"tabletop"})


if __name__ == "__main__":
    unittest.main()
