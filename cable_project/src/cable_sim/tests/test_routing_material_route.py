# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify that peg passage belongs to the material between both channels."""

import json
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import rotate
from cable_sim.routing import RoutingBench, RoutingLayout
from scripts.audit_z_harness_run import material_route


class TestRoutingMaterialRoute(unittest.TestCase):
    def setUp(self):
        layout_path = Path(__file__).parents[1] / "configs/routing/z_harness.json"
        layout = json.loads(layout_path.read_text())["layout"]
        self.fixture_poses = RoutingBench(RoutingLayout(layout)).fixture_poses
        offset = np.array([0, 0, 0.012])
        self.y1 = self.fixture_poses["Y1"][:3] + offset
        self.y2 = self.fixture_poses["Y2"][:3] + offset
        self.peg = self.fixture_poses["PEG"][:3] + offset
        self.first_axis = rotate(self.fixture_poses["Y1"][3:], [0, 1, 0])
        self.last_axis = rotate(self.fixture_poses["Y2"][3:], [0, 1, 0])

    def evaluate(self, path):
        points = np.asarray(path)
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        poses = []
        for first, last, tangent in zip(points[:-1], points[1:], delta / lengths[:, None], strict=True):
            axis = np.cross([0, 0, 1], tangent)
            q = wp.quat_from_axis_angle(wp.vec3(axis / np.linalg.norm(axis)), float(np.arccos(tangent[2])))
            poses.append(np.r_[(first + last) / 2, np.array(q)])
        return material_route(np.asarray(poses), np.arange(len(poses)), lengths, self.fixture_poses)

    def test_same_material_branch_wraps_the_peg(self):
        """Accept a continuous path through Y1, left and below the peg, and Y2."""
        path = [self.y1 + self.first_axis * 0.03, self.y1 - self.first_axis * 0.03]
        path += [self.peg + offset for offset in ([0.025, 0.065, 0], [-0.045, 0.018, 0], [-0.045, -0.055, 0])]
        path += [self.y2 + self.last_axis * 0.03, self.y2 - self.last_axis * 0.03]
        result = self.evaluate(path)
        self.assertTrue(result["peg_on_same_material_branch"], result)

    def test_unrelated_free_coil_does_not_count_as_peg_routing(self):
        """Reject a peg loop that occurs before the cable reaches Y1."""
        path = [self.peg + offset for offset in ([0.025, 0.065, 0], [-0.045, 0.018, 0], [-0.045, -0.055, 0])]
        path += [self.y1 + self.first_axis * 0.03, self.y1 - self.first_axis * 0.03]
        path += [self.y2 + self.last_axis * 0.03, self.y2 - self.last_axis * 0.03]
        result = self.evaluate(path)
        self.assertTrue(all(result["channels"].values()), result)
        self.assertFalse(result["peg_on_same_material_branch"], result)

    def test_reversed_channel_order_is_rejected(self):
        """Reject material that reaches Y2 before Y1."""
        result = self.evaluate(
            [
                self.y2 - self.last_axis * 0.03,
                self.y2 + self.last_axis * 0.03,
                self.y1 - self.first_axis * 0.03,
                self.y1 + self.first_axis * 0.03,
            ]
        )
        self.assertTrue(all(result["channels"].values()), result)
        self.assertFalse(result["peg_on_same_material_branch"], result)


if __name__ == "__main__":
    unittest.main()
