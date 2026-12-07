# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the supplied Y geometry, mounting datum and target-channel gate."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim._routing_geometry import Y_CLIP_V1_ROOT, cad_mesh, fixture_asset, mesh_clearance, rod_channel_span
from cable_sim.routing import RoutingBench, RoutingLayout


class TestUserYClip(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((Y_CLIP_V1_ROOT / "manifest.json").read_text())

    def test_original_triangles_and_rigid_conversion(self):
        import trimesh

        source = Y_CLIP_V1_ROOT / "Y_clip_v1.STL"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), self.spec["source_sha256"])
        raw = trimesh.load(source, force="mesh")
        rotation = np.asarray(self.spec["source_to_mounted_rotation"])
        np.testing.assert_array_equal(rotation.T @ rotation, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(rotation), 1)
        expected = ((raw.vertices - self.spec["source_origin_mm"]) @ rotation.T * 0.001).astype(np.float32)
        mesh = cad_mesh("Y-Clip-v1")
        np.testing.assert_array_equal(mesh.vertices, expected)
        np.testing.assert_array_equal(mesh.indices.reshape(-1, 3), raw.faces)
        self.assertAlmostEqual(float(mesh.vertices[:, 2].max()), 0.018745428, places=8)

    def test_real_base_and_throat(self):
        distances = mesh_clearance("Y-Clip-v1", np.array([[0, 0, 0.002], [0, 0, 0.010], [0.004, 0, 0.010]]))
        self.assertLess(distances[0], 0)
        self.assertAlmostEqual(distances[1], 0.0035, places=7)
        self.assertLess(distances[2], 0)

    def test_gate_excludes_flare_and_wrong_material_position(self):
        gate = self.spec["slot_centerline_predicate"]

        def inside(x, z):
            return rod_channel_span(np.array([[x, 0, z]]), np.array([[0, 1, 0]]), [0.020], **gate)

        self.assertIsNotNone(inside(0, 0.008))
        self.assertIsNone(inside(0, 0.016))
        self.assertIsNone(inside(0, 0.003))
        self.assertIsNone(inside(0.003, 0.008))

    def test_mounting_holes_and_runtime_collision_include_complete_base(self):
        config = json.loads((Path(__file__).parents[1] / "configs/routing/z_harness.json").read_text())
        item = next(item for item in config["layout"]["fixtures"] if item["id"] == "Y1")
        item.update(asset="Y-Clip-v1", hole=[5, 5], yaw_deg=90)
        item.pop("local_xy_m")
        bench = RoutingBench(RoutingLayout(config["layout"]))
        pose = bench.fixture_poses["Y1"]
        world = pose[:3] + rotate(pose[3:], np.array([[-0.01, 0, 0], [0.01, 0, 0]]))
        np.testing.assert_allclose(
            world, [bench.hole_position([0, 0], [5, 5]), bench.hole_position([0, 0], [5, 7])], atol=1e-8
        )
        builder = newton.ModelBuilder()
        bench.build(builder, builder.ShapeConfig())
        model = builder.finalize(device="cpu")
        shape = bench.shapes["Y1"]
        np.testing.assert_array_equal(model.shape_source[shape].indices, cad_mesh("Y-Clip-v1").indices)
        self.assertTrue(int(model.shape_flags.numpy()[shape]) & int(newton.ShapeFlags.COLLIDE_SHAPES))
        self.assertEqual(fixture_asset({"type": "y"}), "Y-Clip")


if __name__ == "__main__":
    unittest.main()
