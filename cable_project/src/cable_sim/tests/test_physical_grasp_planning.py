# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the selected jaw direction and scratch gripper clearance queries."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._physical_workcell import MaterialClearance
from cable_sim.scissors import ScissorTool
from scripts.run_physical_ten_cable_cut import Controller


class TestPhysicalGraspPlanning(unittest.TestCase):
    def test_try_distinct_checked_pull_directions(self):
        """Use a reachable direction instead of repeating a blocked basket vector."""
        controller = Controller.__new__(Controller)
        pose = np.array([0, 0, 0.87, 0, 0, 0, 1.0])
        controller.left = SimpleNamespace(q=np.zeros(9), tcp=pose.copy)
        controller.closed = 0.002
        controller.direction = np.array([-1.0, 0, 0])
        controller.pull_direction_changes = 0
        controller.point = lambda: np.array([0.001, 0, 0.87])
        controller.r = SimpleNamespace(time=1.0)
        controller.selections, controller.failure = [{}], None
        targets = []

        def configuration(_index, target, **kwargs):
            targets.append(target.copy())
            self.assertTrue(kwargs["continuous_tcp"])
            return np.zeros(9) if target[1] > 0 else None

        plan = {"duration": 2.0}
        controller.servo = SimpleNamespace(
            pose_configuration=configuration, insertion_spline=lambda *_args, **_kwargs: plan
        )
        self.assertTrue(controller.alternative_pull())
        self.assertEqual(len(targets), 3)
        self.assertGreater(controller.direction[1], 0)
        self.assertGreater(controller.direction[2], 0)
        self.assertEqual(controller.phase, "move_pull_reposition")
        self.assertIs(controller.pull_reposition_plan, plan)

    def test_track_a_sliding_head_after_safe_alignment(self):
        """Follow measured head motion without changing the material state."""
        controller = Controller.__new__(Controller)
        pose = np.array([0.1, 0.1, 0.82, 0, 0, 0, 1.0])
        controller.left = SimpleNamespace(q=np.r_[np.zeros(7), 0.01, 0.01], tcp=pose.copy)
        controller.pregrasp_opening = 0.01
        controller.goal = np.array([0.1, 0.1, 0.76, 0, 0, 0, 1.0])
        controller.rotation = controller.goal[3:].copy()
        controller.pickup_target_point = np.array([0.1, 0.1, 0.752])
        controller.pad_half_extents = np.array([0.00875, 0.0076, 0.00925])
        controller.basket = SimpleNamespace(table_bounds=(None, np.array([1, 1, 0.75])))
        calls = []
        controller.servo = SimpleNamespace(command=lambda _index, target, **kwargs: calls.append((target, kwargs)))
        point = controller.pickup_target_point + np.array([0.004, -0.005, -0.001])
        self.assertFalse(controller.tracking_pickup_command(point)[1])
        np.testing.assert_allclose(calls[-1][0][:3], [0.104, 0.095, 0.760])
        self.assertEqual(calls[-1][1]["cartesian_speed"], 0.008)
        np.testing.assert_array_equal(controller.pickup_target_point, [0.1, 0.1, 0.752])
        controller.pickup_tracking = False
        controller.left.q[-2:] = 0.02
        self.assertIsNone(controller.tracking_pickup_command(point))
        self.assertEqual(len(calls), 1)

    def test_verify_collection_requires_continuous_physical_rest(self):
        """Wait for a retained, resting basket before declaring completion."""
        controller = Controller.__new__(Controller)
        controller.phase, controller.stable, controller.failure = "verify_collection", 0.0, None
        velocity = np.zeros((2, 6))
        controller.left = SimpleNamespace(q=np.r_[np.zeros(7), 0.025, 0.025])
        controller.r = SimpleNamespace(
            time=10.0,
            views=[SimpleNamespace(rod_bodies=[0], plug_bodies=[1])],
            asset=SimpleNamespace(state=SimpleNamespace(body_qd=SimpleNamespace(numpy=lambda: velocity))),
            robots=SimpleNamespace(commands=[None]),
        )
        controller.basket = None
        with patch(
            "scripts.run_physical_ten_cable_cut.collection_inventory", return_value={"all_target_material_inside": True}
        ):
            for _ in range(120):
                controller.update()
            self.assertEqual(controller.phase, "verify_collection")
            velocity[0, 0] = 0.1
            controller.update()
            self.assertEqual(controller.stable, 0.0)
            velocity[0, 0] = 0.0
            for _ in range(181):
                controller.update()
            self.assertEqual(controller.phase, "complete")

    def test_contact_starts_closure_without_claiming_a_grasp(self):
        """Close on a reached head, then require the existing two-pad hold check."""
        controller = Controller.__new__(Controller)
        controller.left = SimpleNamespace(q=np.full(9, 0.008), tcp=lambda: np.array([0, 0, 0.8, 0, 0, 0, 1.0]))
        controller.r = SimpleNamespace(time=1.0)
        controller.phase = "descend"
        controller.selections = [{}]
        controller.vertical_capture_fraction = lambda _point, _height: 1.0
        controller.grip_width = lambda: 0.005
        controller.logs = []
        controller.failure = None
        point = np.array([0.003, 0, 0.8])
        self.assertFalse(controller.close_on_reached_head(point, 0, {}))
        self.assertFalse(controller.close_on_reached_head(point + np.array([0.02, 0, 0]), 1, {}))
        self.assertTrue(controller.close_on_reached_head(point, 1, {"pad_depth_m": 0.0002}))
        self.assertEqual(controller.phase, "close_gripper")
        self.assertEqual(controller.closed, 0.005)
        self.assertNotEqual(controller.phase, "pull")

    def test_retarget_backtracks_the_executed_joint_branch(self):
        """Clear a moving tip with an upward robot path, restoring preview FK."""
        from scipy.interpolate import CubicSpline

        waypoints = np.zeros((2, 9))
        waypoints[:, 2] = [0.9, 0.76]
        waypoints[:, -2:] = 0.005
        curve = CubicSpline([0, 1], waypoints, bc_type="clamped")
        original = curve(0.7)
        arm = SimpleNamespace(q=original.copy(), preview=original.copy())
        arm.fk = lambda q: setattr(arm, "preview", np.asarray(q).copy())
        arm.tcp = lambda: np.r_[arm.preview[:3], 0, 0, 0, 1.0]
        controller = Controller.__new__(Controller)
        controller.left = arm
        controller.r = SimpleNamespace(tool=SimpleNamespace(angle=0.8))
        controller.guard = SimpleNamespace(penetration=lambda **_kwargs: (0, None))
        controller.goal = arm.tcp()
        controller.goal[2] += 0.008
        controller.pregrasp_opening = 0.005
        controller.pickup_plan = {"curve": curve, "elapsed": 0.7, "duration": 1.0}
        target = controller.pickup_retraction_configuration()
        self.assertIsNotNone(target)
        self.assertGreaterEqual(target[2], original[2] + 0.008)
        np.testing.assert_array_equal(arm.q, original)
        np.testing.assert_array_equal(arm.preview, original)

    def test_flat_bare_tip_needs_vertical_pad_overlap(self):
        """A three-millimeter lift leaves only a grazing cable contact."""
        controller = Controller.__new__(Controller)
        controller.body, controller.wire, controller.grasp_s = None, 0, 0.008
        radius = 0.0019385
        controller.r = SimpleNamespace(
            views=[SimpleNamespace(radius_at=lambda s: np.full_like(s, radius, dtype=float))]
        )
        point = np.array([0, 0, 0.75 + radius])
        self.assertGreater(controller.vertical_capture_fraction(point, 0.760), 0.75)
        self.assertLess(controller.vertical_capture_fraction(point, 0.763), 0.05)

    def test_two_compressive_contacts_survive_grasp_point_drift(self):
        """A rolling plug stays held while both actual pads remain compressed."""
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        cfg = builder.ShapeConfig(gap=0.001)
        pads = []
        for sign in (-1, 1):
            body = builder.add_link(xform=wp.transform((0, sign * 0.0098, 0.8)), is_kinematic=True)
            pads.append(builder.add_shape_box(body, hx=0.02, hy=0.005, hz=0.01, cfg=cfg))
        body = builder.add_body(xform=wp.transform((0, 0, 0.8)))
        target = builder.add_shape_box(body, hx=0.02, hy=0.005, hz=0.004, cfg=cfg)
        model = builder.finalize(device="cpu")
        state = model.state()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        controller = Controller.__new__(Controller)
        tcp = np.array([0, 0, 0.8, 0, 0, 0, 1.0])
        controller.left = SimpleNamespace(pads=pads, q=np.full(9, 0.005), tcp=tcp.copy)
        controller.right = SimpleNamespace(tcp=tcp.copy)
        controller.r = SimpleNamespace(
            time=1.0,
            asset=SimpleNamespace(model=model, state=state, contacts=contacts),
            tool=SimpleNamespace(angle=0.8),
            robots=SimpleNamespace(commands=[np.zeros(9), np.zeros(7)]),
        )
        controller.servo = SimpleNamespace(
            command=lambda *_args, **_kwargs: np.full(9, 0.005), last_errors=[0, 0], collision_stop=None
        )
        controller.phase, controller.entered, controller.stable = "pull", 0.9, 0.14
        controller.failure, controller.basket_debug = None, None
        controller.grasp_shapes = [target]
        controller.grip_offset = np.zeros(3)
        controller.pull_origin = np.array([-0.01, 0, 0.8])
        controller.direction = np.array([1.0, 0, 0])
        controller.goal, controller.rotation = tcp.copy(), tcp[3:].copy()
        controller.progress, controller.logs = [], []
        controller.closed, controller.opening, controller.pregrasp_opening = 0.005, 0.005, 0.01
        controller.desired_angle = 0.8
        controller.point = lambda: np.array([0.013, 0, 0.8])
        controller.tension = lambda: 0.0
        controller.active_material_bodies = lambda: []
        controller.fragment_is_free = lambda: False
        controller.update()
        self.assertEqual(controller.phase, "pull")
        self.assertEqual(controller.logs[-1]["pads"], 2)
        self.assertGreater(controller.logs[-1]["grasp_tracking_error_m"], 0.012)
        self.assertIsNone(controller.failure)
        controller.selections = [{}]
        controller.r.time += 1 / 60
        controller.observed_arm_contact = {"other_pad_depth_m": 0.0004, "link_depth_m": 0}
        controller.update()
        self.assertEqual(controller.phase, "plan_pull_reposition")
        self.assertIn("actual_arm_contact", controller.selections[-1]["robot_pull_obstructions"][-1])

    def test_use_planned_jaw_direction_for_pregrasp_width(self):
        """Measure housing width in the desired hand frame before moving."""
        controller = Controller.__new__(Controller)
        pose = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        controller.body, controller.wire, controller.end = 0, 0, 0
        controller.r = SimpleNamespace(
            asset=SimpleNamespace(state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: pose))),
            views=[SimpleNamespace(specs=[{"dimensions_m": {"housing": [0.03, 0.01, 0.02]}}])],
        )
        controller.left = SimpleNamespace(tcp=lambda: pose[0])
        rotation = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), np.pi / 2))
        self.assertAlmostEqual(controller.grip_width(), 0.005 - 0.0003, places=6)
        self.assertAlmostEqual(controller.grip_width(rotation), 0.015 - 0.0003, places=6)

    def test_pregrasp_clears_housing_about_an_offset_grasp_point(self):
        """Clear both ends when a tilted jaw crosses an off-center housing point."""
        controller = Controller.__new__(Controller)
        pose = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        controller.body, controller.wire, controller.end = 0, 0, 0
        controller.r = SimpleNamespace(
            asset=SimpleNamespace(state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: pose))),
            views=[SimpleNamespace(specs=[{"dimensions_m": {"housing": [0.008, 0.006, 0.024]}}])],
        )
        controller.grasp_local = np.array([0, 0, -0.006])
        rotation = np.asarray(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2))
        width = controller.pregrasp_width(rotation, margin=0.003)
        self.assertGreater(width, 0.018)
        self.assertAlmostEqual(width, 0.012 + 0.006 + 0.003, places=6)
        controller.r.views[0].specs[0]["collision"] = [
            {"shape": "box", "center_m": [0, 0, 0.010], "half_extents_m": [0.002, 0.002, 0.005]}
        ]
        self.assertAlmostEqual(controller.pregrasp_width(rotation, margin=0.003), 0.024, places=6)

    def test_probe_prospective_fingers_without_editing_material(self):
        """Evaluate approach overlap only in scratch collision state."""
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        tool = ScissorTool(mount_pose=(0, 0, -20, 0, 0, 0, 1))
        cfg = builder.ShapeConfig(gap=0.001)
        tool.build(builder, cfg)
        robot = builder.add_link(xform=wp.transform((0.05, 0, 0)), is_kinematic=True)
        builder.add_shape_box(robot, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)
        cable = builder.add_link()
        shape = builder.add_shape_cylinder(cable, radius=0.003, half_height=0.01, cfg=cfg)
        model = builder.finalize(device="cpu")
        state = model.state()
        cell = SimpleNamespace(body=cable, shape=shape, lo=0, hi=0.02, radius=0.003)
        arm = SimpleNamespace(bodies=[robot], _poses=state.body_q.numpy()[[robot]], pads=[])
        runtime = SimpleNamespace(
            asset=SimpleNamespace(model=model, state=state),
            time=0.0,
            tool=tool,
            robots=SimpleNamespace(arms=[arm]),
            views=[SimpleNamespace(plug_bodies=[])],
            controllers=[
                SimpleNamespace(
                    topology=SimpleNamespace(cells=[cell], length=0.02), _armed={tool: set()}, _closing={tool: False}
                )
            ],
        )
        before = state.body_q.numpy().copy()
        probe = MaterialClearance(runtime)
        self.assertEqual(probe.penetration(arm_index=0)[0], 0)
        arm._poses = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
        self.assertGreater(probe.penetration(arm_index=0)[0], 0.001)
        np.testing.assert_array_equal(state.body_q.numpy(), before)


if __name__ == "__main__":
    unittest.main()
