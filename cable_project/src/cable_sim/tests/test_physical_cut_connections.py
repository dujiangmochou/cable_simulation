# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check live pile exits, the single fallback, and scratch collision queries."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._physical_workcell import MaterialClearance, contact_between, pile_exit_connections
from cable_sim.scissors import ScissorTool


class TestPhysicalCutConnections(unittest.TestCase):
    def test_finite_table_does_not_support_a_freely_hanging_tail(self):
        for x in (0.0, 2.0):
            with self.subTest(connector_x=x):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                cfg = builder.ShapeConfig(gap=0.001)
                builder.add_shape_box(
                    -1, xform=wp.transform((0, 0, 0.70)), hx=0.75, hy=0.5, hz=0.05, cfg=cfg, label="table/mat"
                )
                rod = builder.add_body(xform=wp.transform((0, 0, 1.0)))
                builder.add_shape_cylinder(rod, radius=0.003, half_height=0.01, cfg=cfg)
                plug = builder.add_body(xform=wp.transform((x, 0, 0.76)))
                builder.add_shape_box(plug, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)
                other = builder.add_body(xform=wp.transform((x + 0.018, 0, 0.76)))
                builder.add_shape_box(other, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)
                model = builder.finalize(device="cpu")
                state = model.state()
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                asset = SimpleNamespace(model=model, state=state, contacts=contacts)
                self.assertFalse(contact_between(asset, [rod], other_shape_prefix="table/"))
                self.assertEqual(contact_between(asset, [rod, plug], other_shape_prefix="table/"), x == 0)
                self.assertTrue(contact_between(asset, [rod, plug], other_bodies=[other]))

    def test_material_exit_from_either_end(self):
        cells = [SimpleNamespace(body=i, lo=i * 0.04, hi=(i + 1) * 0.04, length=0.04, radius=0.003) for i in range(6)]
        poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (7, 1))
        other = SimpleNamespace(body=6, lo=0, hi=0.04, length=0.04, radius=0.003)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                poses[:6, 2] = np.linspace(1.0, 0.75, 6)[::-1] if reverse else np.linspace(1.0, 0.75, 6)
                poses[6, :3] = poses[0 if reverse else 5, :3] + [0.005, 0, 0]
                result = pile_exit_connections(
                    cells, poses, [(0, c) for c in cells] + [(1, other)], 0.24 if reverse else 0
                )
                np.testing.assert_allclose(result, [0.04, 0.08] if reverse else [0.20, 0.16])

    def test_nonlocal_contact_defines_exit_before_table(self):
        cells = [SimpleNamespace(body=i, lo=i * 0.04, hi=(i + 1) * 0.04, length=0.04, radius=0.003) for i in range(6)]
        other = SimpleNamespace(body=6, lo=0, hi=0.04, length=0.04, radius=0.003)
        poses = np.tile([0.0, 0, 1.0, 0, 0, 0, 1], (7, 1))
        poses[:6, 0] = np.arange(6) * 0.05
        poses[6, :3] = poses[3, :3] + [0.005, 0, 0]
        result = pile_exit_connections(cells, poses, [(0, c) for c in cells] + [(1, other)], 0)
        np.testing.assert_allclose(result, [0.12, 0.08])
        poses[6, 0] += 1
        self.assertEqual(pile_exit_connections(cells, poses, [(1, other)], 0), [])

    def test_tool_probe_uses_collision_surfaces_without_moving_material(self):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        tool = ScissorTool(angle=0.8)
        cfg = builder.ShapeConfig(gap=0)
        tool.build(builder, cfg)
        body = builder.add_body(xform=wp.transform((-0.07, 0, 0)))
        shape = builder.add_shape_cylinder(body, radius=0.003, half_height=0.02, cfg=cfg)
        model = builder.finalize(device="cpu")
        state = model.state()
        cell = SimpleNamespace(body=body, shape=shape, lo=0, hi=0.04, radius=0.003)
        controller = SimpleNamespace(
            topology=SimpleNamespace(cells=[cell], length=0.04), _armed={tool: set()}, _closing={tool: False}
        )
        runtime = SimpleNamespace(
            asset=SimpleNamespace(model=model, state=state),
            time=0.0,
            tool=tool,
            controllers=[controller],
            views=[SimpleNamespace(plug_bodies=[])],
        )
        before = state.body_q.numpy().copy()
        guard = MaterialClearance(runtime)
        depth, pair = guard.penetration(tool_pose=np.array([0, 0, 0, 0, 0, 0, 1.0]))
        self.assertGreater(depth, 0.001)
        self.assertIsNotNone(pair)
        self.assertEqual(guard.penetration(tool_pose=np.array([1, 0, 0, 0, 0, 0, 1.0]))[0], 0)
        np.testing.assert_array_equal(state.body_q.numpy(), before)


if __name__ == "__main__":
    unittest.main()
