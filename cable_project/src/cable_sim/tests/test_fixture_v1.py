# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the supplied STL set, collision meshes and replacement datums."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

import newton
from cable_sim._routing_geometry import (
    FIXTURE_V1_ROOT,
    cad_mesh,
    fixture_clearance,
    fixture_wrap,
    mesh_clearance,
)
from cable_sim.routing import RoutingBench, RoutingLayout


class TestFixtureV1(unittest.TestCase):
    def test_full_source_triangles_and_si_transform(self):
        """Keep every binary STL triangle through the recorded rigid SI transform."""
        manifest = json.loads((FIXTURE_V1_ROOT / "manifest.json").read_text())
        dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        for name, spec in manifest["assets"].items():
            raw = (FIXTURE_V1_ROOT / spec["source_file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), spec["source_sha256"])
            count = int.from_bytes(raw[80:84], "little")
            triangles = np.frombuffer(raw, dtype=dtype, count=count, offset=84)["vertices"]
            expected = (triangles - spec["source_origin_mm"]) @ np.array(spec["source_to_mounted_rotation"]).T
            expected *= manifest["scale_to_m"]
            mesh = cad_mesh(name)
            actual = mesh.vertices[mesh.indices.reshape(-1, 3)]
            np.testing.assert_allclose(actual, expected, atol=4e-9)
            self.assertEqual(count, spec["triangle_count"])
            self.assertAlmostEqual(float(mesh.vertices[:, 2].min()), 0)
            faces = mesh.indices.reshape(-1, 3)
            edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
            self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))

    def test_new_channel_and_peg_have_real_walls(self):
        """Distinguish the clear clip axis and peg exterior from solid material."""
        item = {"type": "c", "asset": "clip_Xiaolong_v1"}
        self.assertAlmostEqual(fixture_clearance(item), 0.00398551, places=7)
        self.assertLess(mesh_clearance(item["asset"], [[0.0045, 0, 0.010]])[0], 0)
        item = {"type": "peg", "asset": "round_clip_v1"}
        self.assertEqual(fixture_wrap(item), (0.015, 0.025))
        distances = mesh_clearance(item["asset"], [[0.014, 0, 0.025], [0.020, 0, 0.025]])
        self.assertLess(distances[0], 0)
        self.assertGreater(distances[1], 0.0049)

    def test_default_scenes_share_visual_and_collision_meshes(self):
        """Use the replacements in both default benches without the old support adapter."""
        for filename in ("demo.json", "compact_dual_arm.json"):
            path = Path(__file__).parents[1] / "configs/routing" / filename
            bench = RoutingBench(RoutingLayout.load(path))
            self.assertIn(str(FIXTURE_V1_ROOT / "manifest.json"), bench.source_manifests)
            builder = newton.ModelBuilder()
            bench.build(builder, builder.ShapeConfig())
            expected = {"c": "clip_Xiaolong_v1", "peg": "round_clip_v1", "base": "clip_support_v1"}
            for item in bench.layout.data["fixtures"]:
                if item["type"] not in expected:
                    continue
                name = expected[item["type"]]
                self.assertEqual(item["asset"], name)
                shape = bench.shapes[item["id"]]
                self.assertIs(builder.shape_source[shape], cad_mesh(name))
                visual = next(v for v in bench.visuals if v[0] == item["id"])
                self.assertEqual(visual[1], name)
                np.testing.assert_allclose(np.array(builder.shape_transform[shape]), visual[2], atol=1e-7)
                self.assertNotIn(item["id"] + "/wire_adapter", bench.shapes)


if __name__ == "__main__":
    unittest.main()
