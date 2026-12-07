# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reject positive-gap collision candidates as evidence of a friction grasp."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._physical_workcell import (
    arm_wire_contacts,
    contact_grasp_references,
    contact_grasp_slips,
    pad_contacts,
)
from cable_sim.skills import GraspHandle
from cable_sim.skills._context import EpisodeSkillContext


def _pinch_reference_fixture():
    poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (3, 1))
    poses[0, 1], poses[1, 1], poses[2, 2] = -0.005, 0.005, 0.02
    rows = {
        "shape0": np.array([0, 1]),
        "shape1": np.array([2, 2]),
        "point0": np.zeros((2, 3)),
        "point1": np.array([[0, -0.005, -0.02], [0, 0.005, -0.02]]),
        "normal": np.array([[0, 1.0, 0], [0, -1.0, 0]]),
        "lambda": np.array([[0, 10.0, 0], [0, -10.0, 0]]),
    }
    asset = SimpleNamespace(model=SimpleNamespace(shape_body=SimpleNamespace(numpy=lambda: np.arange(3))))
    return asset, poses, rows


class TestPhysicalPadContacts(unittest.TestCase):
    def test_rj45_head_load_uses_shape_identity(self):
        """Retain head witnesses outside its mesh while rejecting latch and wire."""

        def array(value):
            return SimpleNamespace(numpy=lambda: np.asarray(value))

        spec = {
            "type": "rj45",
            "dimensions_m": {"housing": [0.016, 0.013, 0.025], "metal": [0.0117, 0.0082, 0.018]},
            "collision": [
                {"shape": "box", "center_m": [0, 0, -0.0125], "half_extents_m": [0.008, 0.0065, 0.0125]},
                {
                    "shape": "convex",
                    "center_m": [0, 0, 0],
                    "vertices_m": [[-0.00585, -0.0041, -0.043], [0.00585, 0.0041, -0.025]],
                },
                {"shape": "box", "center_m": [0, 0.008, -0.03], "half_extents_m": [0.003, 0.001, 0.008]},
            ],
        }
        c = object.__new__(EpisodeSkillContext)
        c._observation = {"time_s": 0}
        c._poses = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        c._velocities = np.zeros((1, 6))
        c.grasps, c.baseline_z = {}, {}
        contacts = SimpleNamespace(
            rigid_contact_count=array([2]),
            rigid_contact_shape0=array([0, 1]),
            rigid_contact_shape1=array([3, 3]),
            rigid_contact_normal=array([[0, 1, 0], [0, -1, 0]]),
            rigid_contact_point0=array(np.zeros((2, 3))),
            rigid_contact_point1=array([[-0.00735, 0.0041, -0.043], [0.00585, -0.0041, -0.043]]),
        )
        c.runtime = SimpleNamespace(
            time=0,
            record=SimpleNamespace(data={"removal_installation": {"version": 1}}),
            views=[SimpleNamespace(specs=[spec], plug_bodies=[0], plug_shapes=[[2, 3, 4]])],
            robots=SimpleNamespace(arms=[SimpleNamespace(pads=[0, 1])]),
            controllers=[SimpleNamespace(topology=SimpleNamespace(cells=[SimpleNamespace(body=0)]))],
            asset=SimpleNamespace(
                contacts=contacts,
                model=SimpleNamespace(shape_body=array([1, 2, 0, 0, 0, 0])),
                solver=SimpleNamespace(body_body_contact_lambda=array([[0, 10, 0], [0, -10, 0]])),
            ),
        )
        c._wire = lambda _handle: 0
        c._resolve = lambda _handle: (0, {"fragment_id": "f", "interval_m": [0, 1], "body_ids": [0]}, [])
        c._free = lambda *_args: False
        c._component_bodies = lambda *_args: [0]
        handle = GraspHandle("wire", 0, 0, "connector", 0, (0, 0, -0.04192))
        observation = {"time_s": 0, "tcp": [[0, 0, 0, 0, 0, 0, 1]]}
        with patch("cable_sim.skills._context.pad_contacts", return_value=(2, np.array([0.0005, 0.0005]))):
            head = c.measure(handle, observation)
            self.assertTrue(head["grasp_valid"])
            self.assertEqual(head["unintended_material_pad_loads_N"], [0, 0])
            contacts.rigid_contact_shape1 = array([4, 3])
            latch = c.measure(handle, observation)
            self.assertFalse(latch["grasp_valid"])
            self.assertEqual(latch["incidental_connector_pad_loads_N"], [10, 0])
            self.assertEqual(latch["unintended_material_pad_loads_N"], [0, 0])
            contacts.rigid_contact_shape1 = array([5, 3])
            wire = c.measure(handle, observation)
            self.assertFalse(wire["grasp_valid"])
            self.assertEqual(wire["unintended_material_pad_loads_N"], [10, 0])
            contacts.rigid_contact_count = array([3])
            contacts.rigid_contact_shape0 = array([0, 1, 0])
            contacts.rigid_contact_shape1 = array([3, 3, 4])
            contacts.rigid_contact_normal = array([[0, 1, 0], [0, -1, 0], [0, 1, 0]])
            c.runtime.asset.solver.body_body_contact_lambda = array([[0, 10, 0], [0, -10, 0], [0, 0.2, 0]])
            light_latch = c.measure(handle, observation)
            self.assertTrue(light_latch["grasp_valid"])
            self.assertAlmostEqual(light_latch["incidental_connector_pad_loads_N"][0], 0.2)
            self.assertEqual(light_latch["unintended_material_pad_loads_N"], [0, 0])
            c.runtime.asset.solver.body_body_contact_lambda = array([[0, 10, 0], [0, -10, 0], [0, 6, 0]])
            self.assertFalse(c.measure(handle, observation)["grasp_valid"])
            contacts.rigid_contact_shape1 = array([3, 3, 5])
            c.runtime.asset.solver.body_body_contact_lambda = array([[0, 10, 0], [0, -10, 0], [0, 0.2, 0]])
            self.assertFalse(c.measure(handle, observation)["grasp_valid"])
            contacts.rigid_contact_count = array([2])
            contacts.rigid_contact_shape0 = array([0, 1])
            contacts.rigid_contact_shape1 = array([3, 3])
            contacts.rigid_contact_normal = array([[0, 1, 0], [0, -1, 0]])
            c.runtime.asset.solver.body_body_contact_lambda = array([[0, 10, 0], [0, -10, 0]])
            c.contact_grasps = {handle: [{"pad_shape": pad, "material_body": 0} for pad in (0, 1)]}
            with patch("cable_sim.skills._context.contact_grasp_slips", return_value=[0.0082, 0.007]):
                rolling = c.measure(handle, observation)
                self.assertTrue(rolling["grasp_valid"])
                self.assertEqual(rolling["contact_slip_limit_m"], 0.01)
                self.assertEqual(rolling["relative_slip_m"], 0.0082)
                c.runtime.asset.solver.body_body_contact_lambda = array([[0, 0.04, 0], [0, -0.04, 0]])
                self.assertFalse(c.measure(handle, observation)["grasp_valid"])
            c.runtime.asset.solver.body_body_contact_lambda = array([[0, 10, 0], [0, -10, 0]])
            with patch("cable_sim.skills._context.contact_grasp_slips", return_value=[0.0101, 0.007]):
                self.assertFalse(c.measure(handle, observation)["grasp_valid"])

    def test_rj45_grasp_goal_rejects_the_rear_housing(self):
        c = object.__new__(EpisodeSkillContext)
        spec = {"type": "rj45", "dimensions_m": {"housing": [0.016, 0.013, 0.025], "metal": [0.0117, 0.0082, 0.018]}}
        c.runtime = SimpleNamespace(
            record=SimpleNamespace(data={"removal_installation": {"version": 1}}),
            views=[SimpleNamespace(specs=[spec])],
            robots=SimpleNamespace(arms=[SimpleNamespace(gripper=True)]),
        )
        c._resolve = lambda _handle: None
        c._wire = lambda _handle: 0
        goal = {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0}
        with self.assertRaisesRegex(ValueError, "RJ45_GRASP_REQUIRES_HARD_HEAD"):
            c.grasp_goal({**goal, "local_point_m": [0, 0, -0.01875]})
        handle = c.grasp_goal({**goal, "local_point_m": [0, 0, -0.034]})
        np.testing.assert_allclose(c.connector_grasp_region(handle)[0], [0, 0, -0.034])

    def test_connector_closure_checks_its_own_nearby_wire(self):
        """A connector grasp must not also pinch the first cable cell."""
        cell = SimpleNamespace(body=0, lo=0.0, hi=0.015, length=0.015, radius=0.002)
        c = object.__new__(EpisodeSkillContext)
        c.runtime = SimpleNamespace(
            controllers=[SimpleNamespace(topology=SimpleNamespace(cells=[cell]))],
            record=SimpleNamespace(data={"wires": [{"id": "wire"}]}),
        )
        c._resolve = lambda _handle: (0, None, [cell])
        c._poses = np.array([[0, 0.02, 0, 0, 0, 0, 1.0]])
        plan = {"pose": [0, 0, 0, 0, 0, 0, 1], "open_m": 0.02, "closed_m": 0.001}
        result = c.grasp_clearance(GraspHandle("wire", 0, 0, "connector", 0), plan)
        self.assertFalse(result["clear"])
        self.assertEqual(result["nonlocal_strands"][0]["interval_m"], [0.0, 0.015])

    def test_pinch_rotation_does_not_move_the_original_contact_points(self):
        """Distinguish jaw-axis rotation from tangential material slip."""
        asset, poses, rows = _pinch_reference_fixture()
        references = contact_grasp_references(asset, [0, 1], [2], poses=poses, rows=rows)
        initial_center = poses[2, :3].copy()
        rotation = np.array([0, np.sin(0.3), 0, np.cos(0.3)])
        poses[2, :3] = rotate(rotation, initial_center)
        poses[2, 3:] = rotation
        self.assertGreater(np.linalg.norm(poses[2, :3] - initial_center), 0.008)
        np.testing.assert_allclose(contact_grasp_slips(poses, references), 0, atol=1e-9)
        poses[2, 0] += 0.009
        self.assertGreater(min(contact_grasp_slips(poses, references)), 0.008)

    def test_unloaded_pad_cannot_supply_a_grasp_reference(self):
        asset, poses, rows = _pinch_reference_fixture()
        rows["lambda"][1] = 0
        self.assertEqual(contact_grasp_references(asset, [0, 1], [2], poses=poses, rows=rows), [])

    def test_bottom_contacts_are_not_an_opposed_finger_grasp(self):
        """Require inward jaw normals rather than two downward pushes."""
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        pads = []
        for sign in (-1, 1):
            body = builder.add_body(xform=wp.transform((0, sign * 0.0098, 0.0138)))
            pads.append(builder.add_shape_box(body, hx=0.01, hy=0.005, hz=0.01))
        body = builder.add_body()
        target = builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.004)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model)
        asset = SimpleNamespace(model=model, state=model.state(), contacts=pipeline.contacts())
        pipeline.collide(asset.state, asset.contacts)
        self.assertEqual(pad_contacts(asset, pads, [target])[0], 2)
        self.assertEqual(pad_contacts(asset, pads, [target], jaw_axis=np.array([0, 1, 0]))[0], 0)

    def test_arm_observation_preserves_live_contact_rows(self):
        """Measure compression without replacing solver contacts or matching state."""
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        pad_body = builder.add_body()
        pad = builder.add_shape_box(pad_body, hx=0.01, hy=0.005, hz=0.01)
        wire_body = builder.add_body(xform=wp.transform((0, 0.0098, 0)))
        target = builder.add_shape_box(wire_body, hx=0.004, hy=0.005, hz=0.004)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model)
        asset = SimpleNamespace(model=model, state=model.state(), pipeline=pipeline, contacts=pipeline.contacts())
        runtime = SimpleNamespace(
            asset=asset,
            robots=SimpleNamespace(arms=[SimpleNamespace(bodies=[pad_body], pads=[pad])]),
            controllers=[SimpleNamespace(topology=SimpleNamespace(cells=[SimpleNamespace(body=wire_body)]))],
            views=[SimpleNamespace(plug_bodies=[])],
        )
        before = asset.contacts.rigid_contact_count.numpy().copy()
        with patch.object(pipeline, "collide", side_effect=AssertionError("Live query advanced")):
            result = arm_wire_contacts(runtime)
        self.assertGreater(result["pad_depth_m"], 0.0001)
        self.assertLess(result["pad_depth_m"], 0.0003)
        np.testing.assert_array_equal(asset.contacts.rigid_contact_count.numpy(), before)
        self.assertIsNot(runtime._contact_observation.contacts, asset.contacts)
        with patch.object(pipeline, "collide", side_effect=AssertionError("Live query advanced")):
            intended = arm_wire_contacts(runtime, grasp_shapes=[target])
        self.assertGreater(intended["pad_depth_m"], 0.0001)
        self.assertEqual(intended["other_pad_depth_m"], 0)

    def test_require_compression_on_both_pads(self):
        """Distinguish nearby pads from two actually compressed contact surfaces."""
        for gap, expected in ((0.0003, 0), (-0.0002, 2)):
            with self.subTest(surface_gap_m=gap):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                cfg = builder.ShapeConfig(gap=0.001)
                pads = []
                for sign in (-1, 1):
                    body = builder.add_link(xform=wp.transform((0, sign * (0.01 + gap), 0)), is_kinematic=True)
                    pads.append(builder.add_shape_box(body, hx=0.01, hy=0.005, hz=0.01, cfg=cfg))
                body = builder.add_body()
                target = builder.add_shape_box(body, hx=0.004, hy=0.005, hz=0.004, cfg=cfg)
                model = builder.finalize(device="cpu")
                state = model.state()
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
                count, depths = pad_contacts(
                    SimpleNamespace(model=model, state=state, contacts=contacts), pads, [target]
                )
                self.assertEqual(count, expected)
                np.testing.assert_allclose(depths, -gap, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
