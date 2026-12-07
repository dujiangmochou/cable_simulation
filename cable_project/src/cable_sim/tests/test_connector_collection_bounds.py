# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Use physical support surfaces rather than rotated local bounding corners."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from cable_sim._connector_bounds import ConnectorBounds
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.examples.cable._physical_workcell import collection_containment


class TestConnectorCollectionBounds(unittest.TestCase):
    def test_rotated_round_connector_inside_and_outside_the_wall(self):
        """Accept the actual curved surface and still reject a real wall crossing."""
        for method in ("add_shape_cylinder", "add_shape_capsule"):
            with self.subTest(shape=method):
                builder = newton.ModelBuilder()
                body = builder.add_body(
                    xform=wp.transform((0.09, 0, 0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), np.pi / 4))
                )
                shape = getattr(builder, method)(body, radius=0.01, half_height=0.02)
                model = builder.finalize(device="cpu")
                state = model.state()
                runtime = SimpleNamespace(
                    asset=SimpleNamespace(model=model, state=state),
                    views=[SimpleNamespace(plug_bodies=[body, body], plug_shapes=[[shape], [shape]])],
                    controllers=[SimpleNamespace(topology=SimpleNamespace(length=1.0))],
                )
                cell = SimpleNamespace(body=body, shape=shape, radius=0.001, lo=0.0, hi=1.0, length=1.0)
                basket = CollectionBasket()
                basket.center, basket.size, basket.wall = np.zeros(2), np.full(2, 0.202), 0.0
                basket.floor, basket.rim = -1.0, 1.0
                self.assertTrue(collection_containment(runtime, basket, 0, [cell])["inside"])
                poses = state.body_q.numpy()
                poses[body, 0] = 0.092
                state.body_q.assign(poses)
                self.assertFalse(collection_containment(runtime, basket, 0, [cell])["inside"])

    def test_convex_support_matches_transformed_mesh_vertices(self):
        """Bound the actual convex mesh with its model-owned transform."""
        builder = newton.ModelBuilder()
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7)
        translation = np.array([0.1, -0.2, 0.3])
        body = builder.add_body(xform=wp.transform(translation, rotation))
        vertices = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], dtype=np.float32)
        mesh = newton.Mesh(vertices, [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
        shape = builder.add_shape_convex_hull(body, mesh=mesh)
        model = builder.finalize(device="cpu")
        expected = translation + rotate(np.asarray(rotation), vertices)
        measured = ConnectorBounds(model, [shape]).measure(model.state().body_q.numpy())[shape]
        np.testing.assert_allclose(measured, [expected.min(0), expected.max(0)], atol=1e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
