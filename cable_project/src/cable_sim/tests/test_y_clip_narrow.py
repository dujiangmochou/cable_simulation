# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the authorized slot change preserves the physical mounting base."""

import json
import unittest
from pathlib import Path

import numpy as np

from cable_sim._routing_geometry import Y_CLIP_ROOTS, cad_mesh, fixture_asset, mesh_clearance
from cable_sim.routing import RoutingBench, RoutingLayout


class TestNarrowYClip(unittest.TestCase):
    def test_preserve_height_and_rigid_upright_geometry(self):
        """Preserve y/z coordinates and wall shape while translating the uprights."""
        original = cad_mesh("Y-Clip-v1")
        narrow = cad_mesh("Y-Clip-v1-slot3p3")
        a, b = np.asarray(original.vertices), np.asarray(narrow.vertices)
        np.testing.assert_array_equal(original.indices, narrow.indices)
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
        upper = a[:, 2] > 0.00400001
        np.testing.assert_allclose(b[upper, 0] - a[upper, 0], -np.sign(a[upper, 0]) * 0.00185, atol=1e-9)
        self.assertAlmostEqual(float(np.ptp(b[:, 2])), 0.018745427951216698)

    def test_preserve_base_and_hole_material_occupancy(self):
        """Keep the base solid and both bores unchanged below the 4 mm top plane."""
        a = np.asarray(cad_mesh("Y-Clip-v1").vertices)
        b = np.asarray(cad_mesh("Y-Clip-v1-slot3p3").vertices)
        fixed = (a[:, 2] < 0.00399) | ((a[:, 2] <= 0.00400001) & (np.abs(a[:, 0]) > 0.0077))
        np.testing.assert_array_equal(a[fixed], b[fixed])
        grid = np.array(
            [
                [x, y, z]
                for x in np.linspace(-0.014, 0.014, 57)
                for y in np.linspace(-0.004, 0.004, 17)
                for z in (0.001, 0.0039)
            ]
        )
        old = mesh_clearance("Y-Clip-v1", grid)
        new = mesh_clearance("Y-Clip-v1-slot3p3", grid)
        away_from_boundary = (abs(old) > 1e-6) & (abs(new) > 1e-6)
        np.testing.assert_array_equal(np.sign(old[away_from_boundary]), np.sign(new[away_from_boundary]))
        for name in ("Y-Clip-v1", "Y-Clip-v1-slot3p3"):
            holes = mesh_clearance(name, [[-0.01, 0, 0.002], [0.01, 0, 0.002]])
            self.assertTrue(np.all(holes > 0.002))

    def test_real_collision_surface_has_3p3_mm_throat(self):
        """Measure the narrowed mesh itself rather than a changed success label."""
        center = mesh_clearance("Y-Clip-v1-slot3p3", [[0, 0, 0.009]])[0]
        self.assertAlmostEqual(float(center), 0.00165, places=7)
        self.assertLess(mesh_clearance("Y-Clip-v1-slot3p3", [[0.002, 0, 0.009]])[0], 0)
        self.assertGreater(mesh_clearance("Y-Clip-v1", [[0.002, 0, 0.009]])[0], 0)

    def test_preserve_both_fixture_world_mounts(self):
        """Keep Y1/Y2 and all other bench poses at their accepted world positions."""
        project = Path(__file__).resolve().parents[3]
        original = json.loads((project / "scripts/y_clip_v1_ctoc10x_z_harness.json").read_text())
        narrow = json.loads((project / "scripts/y_clip_v1_slot3p3_z_harness.json").read_text())
        a, b = RoutingBench(RoutingLayout(original["layout"])), RoutingBench(RoutingLayout(narrow["layout"]))
        for name in a.fixture_poses:
            np.testing.assert_array_equal(a.fixture_poses[name], b.fixture_poses[name])
        self.assertEqual(
            fixture_asset(next(x for x in narrow["layout"]["fixtures"] if x["id"] == "Y1")), "Y-Clip-v1-slot3p3"
        )
        manifest = json.loads((Y_CLIP_ROOTS["Y-Clip-v1-slot3p3"] / "manifest.json").read_text())
        self.assertEqual(manifest["base_thickness_m"], 0.004)
        self.assertEqual(manifest["mount_holes_m"], [[-0.01, 0], [0.01, 0]])


if __name__ == "__main__":
    unittest.main()
