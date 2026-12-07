# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify source dimensions, real mounting holes and open routing corridors."""

import hashlib
import json
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np

import newton
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._routing_geometry import (
    ASSET_ROOT,
    STEP_CLIP_ROOT,
    cad_mesh,
    fixture_asset,
    fixture_clearance,
    fixture_guide,
    fixture_spec,
    mesh_clearance,
)
from cable_sim.cable_library import CableLibrary
from cable_sim.routing import RoutingBench, RoutingLayout


class TestRouting(unittest.TestCase):
    def setUp(self):
        """Load the offline sources and bundled assembly."""
        self.layout = RoutingLayout.load()
        self.bench = RoutingBench(self.layout)
        self.manifest = json.loads((ASSET_ROOT / "manifest.json").read_text())

    def test_official_source_and_si_conversion(self):
        """Verify all twelve raw sources and the centimeter-to-meter conversion."""
        self.assertEqual(len(self.manifest["assets"]), 12)
        for name, record in self.manifest["assets"].items():
            raw = (ASSET_ROOT / "original" / f"{name}.stl").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record["sha256"])
            mesh = cad_mesh(name)
            np.testing.assert_allclose(
                np.ptp(mesh.vertices, axis=0), np.ptp(record["raw_bounds"], axis=0) * 0.01, atol=2e-8
            )
            self.assertTrue(record["watertight"])
        self.assertTrue(self.manifest["assembly"]["upper_files_identical"])

    def test_nine_segments_and_coplanarity(self):
        """Use one original CAD segment per cell of the default 3 x 3 board."""
        parts = [x for x in self.bench.visuals if x[0].startswith("M") and "/alignment" not in x[0]]
        self.assertEqual(len(parts), 9)
        self.assertEqual(self.bench.tile_mode, "segment")
        np.testing.assert_allclose(self.bench.size, [0.6002, 0.4802], atol=1e-9)
        for _, name, pose, _, _ in parts:
            vertices = cad_mesh(name).vertices
            self.assertAlmostEqual(float(vertices[:, 2].max() + pose[2]), self.bench.top, places=7)
            self.assertEqual(len(self.manifest["assets"][name]["mount_holes_m"]), 304)

    def test_all_mounting_interfaces_land_on_real_holes(self):
        """Check every default screw position against the original hole array."""
        for item in self.layout.data["fixtures"]:
            if fixture_asset(item) == "STEP-Clip" or fixture_spec(item):
                self.assertNotIn("hole", item)
                self.assertIn("local_xy_m", item)
                continue
            pose = self.bench.fixture_poses[item["id"]]
            holes = np.array([self.bench.hole_position(item["module"], [x, y]) for y in range(15) for x in range(20)])
            if item["type"] == "u":
                local = np.array([[-0.015, 0, 0], [0.015, 0, 0]])
            else:
                name = {"peg": "round_peg", "c": "C-Clip", "y": "Y-Clip", "base": "base_connector"}[item["type"]]
                local = np.c_[
                    self.manifest["assets"][name]["mount_holes_m"],
                    np.zeros(len(self.manifest["assets"][name]["mount_holes_m"])),
                ]
            world = pose[:3] + rotate(pose[3:], local)
            distances = np.linalg.norm(world[:, None, :2] - holes[None, :, :2], axis=2).min(1)
            self.assertLess(float(distances.max()), 2e-6, item["id"])

    def test_five_fixtures_rest_above_board_and_support_has_no_old_adapter(self):
        """Keep fixture feet on the board and omit the incompatible old adapter."""
        self.assertEqual({item["type"] for item in self.layout.data["fixtures"]}, {"peg", "c", "u", "y", "base"})
        for item in self.layout.data["fixtures"]:
            parts = [v for v in self.bench.visuals if v[0] == item["id"] or v[0].startswith(item["id"] + "/")]
            for label, name, pose, _, _ in parts:
                vertices = rotate(pose[3:], cad_mesh(name).vertices) + pose[:3]
                self.assertGreaterEqual(float(vertices[:, 2].min()), self.bench.top - 1e-8, label)
            foot = next(v for v in parts if v[0] == item["id"] + "/adapter") if item["type"] == "u" else parts[0]
            self.assertAlmostEqual(float(foot[2][2]), self.bench.top, places=7)
            if item["type"] == "base":
                self.assertEqual({v[1] for v in parts}, {"clip_support_v1"})

    def test_perforated_visuals_use_one_continuous_contact_board(self):
        """Keep visual bores while replacing their collision with a flat prism."""
        builder = newton.ModelBuilder()
        self.bench.build(builder, builder.ShapeConfig())
        parts = [part for part in self.bench.visuals if part[1].startswith("board_segment")]
        self.assertEqual(len(parts), 9)
        self.assertEqual(sum(name.startswith("M") for name in self.bench.shapes), 0)
        shape = self.bench.shapes["board_surface"]
        self.assertEqual(builder.shape_type[shape], newton.GeoType.MESH)
        mesh = builder.shape_source[shape]
        self.assertEqual(len(mesh.indices), 36)
        np.testing.assert_allclose(np.ptp(mesh.vertices, axis=0), [*self.bench.size, 0.00635])
        self.assertAlmostEqual(float(builder.shape_transform[shape][2]) + 0.003175, self.bench.top, places=7)
        self.assertIn("P00", self.bench.shapes)
        self.assertIn("START", self.bench.shapes)
        self.assertNotIn("START/wire_adapter", self.bench.shapes)

    def test_explicit_cad_collision_remains_available(self):
        """Allow a deliberate mesh-contact comparison without changing visuals."""
        self.layout.data["board"]["collision"] = "mesh"
        bench = RoutingBench(self.layout)
        builder = newton.ModelBuilder()
        bench.build(builder, builder.ShapeConfig())
        self.assertNotIn("board_surface", bench.shapes)
        self.assertEqual(sum(name.startswith("M") for name in bench.shapes), 9)

    def test_layout_roundtrip_add_remove_rotate(self):
        """Persist fixture changes, color, contact and table-height settings."""
        data = self.layout.data
        new = dict(data["fixtures"][0], id="EXTRA", module=[1, 1], hole=[7, 7], yaw_deg=90)
        new.pop("local_xy_m")
        new.pop("asset")
        data["fixtures"].append(new)
        data["table"]["height_m"] = 0.85
        data["fixtures"] = [x for x in data["fixtures"] if x["id"] != "START"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.json"
            self.layout.save(path)
            loaded = RoutingLayout.load(path)
            self.assertEqual(loaded.data, self.layout.data)
            bench = RoutingBench(loaded)
            pose = bench.fixture_poses["EXTRA"]
            np.testing.assert_allclose(rotate(pose[3:], [1, 0, 0]), [0, 1, 0], atol=1e-7)
            self.assertAlmostEqual(pose[2], 0.85635)

    def test_invalid_layout_is_rejected(self):
        """Reject duplicate IDs, missing route fixtures and invalid hole indices."""
        for field, value in (("id", "C01"), ("hole", [40, 0]), ("module", [3, 0]), ("yaw_deg", np.nan)):
            data = RoutingLayout.load().data
            data["fixtures"][0][field] = value
            with self.assertRaises(ValueError):
                RoutingLayout(data)

    def test_plug_hold_is_optional_boolean_and_persists(self):
        """Default to free plugs and preserve an explicit hold across layout saves."""
        self.assertIs(self.layout.data["cable"]["hold_plugs"], False)
        self.layout.data["cable"].pop("hold_plugs")
        self.layout.validate()
        for invalid in ("false", 0, None):
            self.layout.data["cable"]["hold_plugs"] = invalid
            with self.assertRaisesRegex(ValueError, "hold_plugs must be a boolean"):
                self.layout.validate()
        self.layout.data["cable"]["hold_plugs"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.json"
            self.layout.save(path)
            self.assertIs(RoutingLayout.load(path).data["cable"]["hold_plugs"], True)

    def test_jacket_corridors_and_separate_wide_u(self):
        """Use the supplied clip's measured size and retain the wide U variant."""
        library = CableLibrary()
        for identity in self.layout.data["cable"]["presets"]:
            result = self.bench.compatibility(library.load(identity))
            fits = library.load(identity).data["cable"]["radius_m"] < 0.0038355
            self.assertEqual(result["c"]["axial_passage"], fits, identity)
            self.assertTrue(result["u"]["axial_passage"] and result["y"]["axial_passage"], identity)
            self.assertEqual(result["c"]["asset"], "clip_Xiaolong_v1")
            self.assertAlmostEqual(result["c"]["channel_diameter_m"], 0.007971, places=6)
        original = cad_mesh("U-Clip").vertices
        np.testing.assert_allclose(cad_mesh("U-Clip-wide").vertices, original * 1.5, atol=1e-8)
        # A solid hull would fill these corridors; a fake empty mesh would also
        # miss the nearby real wall witnesses.
        self.assertLess(mesh_clearance("C-Clip", [[0, 0.005, 0.011]])[0], 0)
        self.assertLess(mesh_clearance("U-Clip-wide", [[0.011, 0, 0.02]])[0], 0)
        self.assertLess(mesh_clearance("Y-Clip", [[0.002, 0, 0.010]])[0], 0)

    def test_loaded_route_clearance_and_product_length(self):
        """Check the discretized default goal against every fixed fixture mesh."""
        config = CableLibrary().load("schuko_c13_2m_black")
        before = json.dumps(config.data, sort_keys=True)
        original_segments = config.data["cable"]["segments"]
        config.data["cable"]["segments"] = 256
        points = self.bench.route_points(config)
        dense = np.concatenate([a + (b - a) * np.linspace(0, 1, 9)[:, None] for a, b in pairwise(points)])
        for label, name, pose, _, _ in self.bench.visuals:
            if label.startswith(("M", "reference/")):
                continue
            local = rotate(inverse(pose[3:]), dense - pose[:3])
            gap = mesh_clearance(name, local) - config.data["cable"]["radius_m"]
            self.assertGreater(float(gap.min()), 0.00015 if name == "STEP-Clip" else 0.0005, label)
        self.assertGreater(np.linalg.norm(np.diff(points, axis=0), axis=1).sum(), 1.98)
        config.data["cable"]["segments"] = original_segments
        self.assertEqual(json.dumps(config.data, sort_keys=True), before)

    def test_short_product_is_not_silently_stretched(self):
        """Reject a one-meter product for the full route without altering it."""
        config = CableLibrary().load("usb_ac_usb2_1m_white")
        before = json.dumps(config.data, sort_keys=True)
        with self.assertRaisesRegex(ValueError, "Route needs"):
            self.bench.route_points(config)
        self.assertEqual(json.dumps(config.data, sort_keys=True), before)

    def test_step_clip_preserves_source_shape_and_open_throat(self):
        """Keep the CAD at full size with distinct wall and passage witnesses."""
        manifest = json.loads((STEP_CLIP_ROOT / "manifest.json").read_text())
        source = (STEP_CLIP_ROOT / manifest["source_file"]).read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), manifest["source_sha256"])
        mesh = cad_mesh("STEP-Clip")
        triangles = mesh.indices.reshape(-1, 3)
        edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, 2)
        np.testing.assert_allclose(np.ptp(mesh.vertices, axis=0), [0.0247, 0.0198, 0.0132254], atol=1e-7)
        self.assertEqual(float(mesh.vertices[:, 2].min()), 0)
        item = {"type": "c", "asset": "STEP-Clip"}
        center, axis = fixture_guide(item)
        np.testing.assert_allclose(center, [0, 0, 0.0058])
        self.assertEqual(axis, 1)
        self.assertAlmostEqual(fixture_clearance(item), 0.0038, places=6)
        self.assertLess(mesh_clearance("STEP-Clip", [[0.0042, 0, 0.0058]])[0], 0)
        throat = mesh_clearance("STEP-Clip", [[0, 0, 0.0096276]])[0]
        self.assertAlmostEqual(float(throat), 0.0012236, places=6)

    def test_step_clip_rejects_fake_hole_mount_and_oversized_jacket(self):
        """Reject missing mounting geometry and prevent invalid target loading."""
        item = next(f for f in self.layout.data["fixtures"] if f["type"] == "c")
        item["asset"] = "STEP-Clip"
        item.pop("local_xy_m")
        item["hole"] = [5, 5]
        with self.assertRaisesRegex(ValueError, "no mounting holes"):
            self.layout.validate()
        cable = CableLibrary().load("schuko_c13_3m_black")
        cable.data["cable"]["radius_m"] = 0.00425
        with self.assertRaisesRegex(ValueError, "does not fit fixture"):
            self.bench.route_points(cable)

    def test_mixed_c_variants_check_tightest_mesh(self):
        """Check replacements even when a legacy C appears first in the layout."""
        item = next(f for f in self.layout.data["fixtures"] if f["type"] == "c")
        item["asset"] = "C-Clip"
        cable = CableLibrary().load("schuko_c13_3m_black")
        cable.data["cable"]["radius_m"] = 0.00425
        result = RoutingBench(self.layout).compatibility(cable)
        self.assertEqual(result["c"]["asset"], "clip_Xiaolong_v1")
        self.assertFalse(result["c"]["axial_passage"])


if __name__ == "__main__":
    unittest.main()
