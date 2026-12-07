# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise stalled execution and material recovery at state boundaries."""

import unittest
from types import SimpleNamespace as Namespace
from unittest.mock import patch

import numpy as np

from cable_sim._data_cable_geometry import multiply, rotate
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from scripts.run_physical_ten_cable_cut import (
    Controller,
    _contact_motion_bound,
    _downward_exit_orientation,
    _set_control_iterations,
    _slow_single_joint_posture,
)


class TestPhysicalStateRecovery(unittest.TestCase):
    def test_exit_guidance_allows_yaw_without_tilting_the_material(self):
        """Harmless spin about a downward cable axis must not force a wrist reversal."""
        for yaw in (0.0, 1.8, -2.8):
            quaternion = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])
            guided = _downward_exit_orientation(quaternion, np.array([0.0, 0.0, -1.0]))
            np.testing.assert_allclose(guided, quaternion, atol=1e-7)

    def test_exit_guidance_aligns_bent_and_upward_material_axes(self):
        """Use the measured material tangent even if it differs from the plug frame."""
        quaternion = multiply([0.0, np.sin(0.4), 0.0, np.cos(0.4)], [0.0, 0.0, 1.0, 0.0])
        for direction in ([0.0, 0.0, 1.0], [0.8, 0.6, 0.0], [0.0, 0.0, -1.0]):
            local_exit = np.asarray(direction)
            guided = _downward_exit_orientation(quaternion, local_exit)
            np.testing.assert_allclose(rotate(guided, local_exit), [0.0, 0.0, -1.0], atol=1e-6)

    def test_only_slow_clamped_single_joint_postures_use_adaptive_base_steps(self):
        """Keep fine steps for multi-joint, fast, or unclamped recovery profiles."""
        from scipy.interpolate import CubicSpline

        points = np.zeros((2, 9))
        points[1, 1] = 0.2
        curve = CubicSpline([0, 1], points, bc_type="clamped")
        self.assertTrue(_slow_single_joint_posture({"curve": curve, "duration": 8}))
        self.assertFalse(_slow_single_joint_posture({"curve": curve, "duration": 0.5}))
        self.assertFalse(_slow_single_joint_posture({"curve": CubicSpline([0, 1], points), "duration": 8}))
        points[1, 2] = 0.1
        self.assertFalse(
            _slow_single_joint_posture({"curve": CubicSpline([0, 1], points, bc_type="clamped"), "duration": 8})
        )

    def test_contact_budget_uses_center_of_mass_point_velocities(self):
        """A common rigid twist cancels at coincident witnesses despite COM offsets."""
        poses = np.array([[-0.05, 0, 0, 0, 0, 0, 1], [0.05, 0, 0, 0, 0, 0, 1]])
        com = np.array([[0.01, 0, 0], [-0.02, 0, 0]])
        velocities = np.zeros((2, 6))
        velocities[:, 5] = 1
        velocities[:, :3] = np.cross(velocities[:, 3:], poses[:, :3] + com)
        arguments = (
            com,
            np.array([0]),
            np.array([1]),
            np.array([[0.05, 0, 0]]),
            np.array([[-0.05, 0, 0]]),
            np.array([0.1, 0.1]),
        )
        self.assertAlmostEqual(_contact_motion_bound(poses, velocities, *arguments), 0.04)
        velocities[:, :3] += [0.4, -0.2, 0.1]
        self.assertAlmostEqual(_contact_motion_bound(poses, velocities, *arguments), 0.04)

    def test_contact_budget_treats_negative_body_as_static(self):
        """Static contacts must not read the last body's moving state."""
        poses = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        velocities = np.array([[0.5, 0, 0, 0, 0, 0]])
        bound = _contact_motion_bound(
            poses,
            velocities,
            np.zeros((1, 3)),
            np.array([0]),
            np.array([-1]),
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.array([0.05]),
        )
        self.assertAlmostEqual(bound, 0.5)

    def test_rotating_material_requests_finer_contact_steps(self):
        """A rotating surface can move quickly even with a stationary center of mass."""
        poses = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        velocities = np.array([[0, 0, 0, 0, 0, 10.0]])
        bound = _contact_motion_bound(
            poses,
            velocities,
            np.zeros((1, 3)),
            np.array([0]),
            np.array([-1]),
            np.array([[0.05, 0, 0]]),
            np.zeros((1, 3)),
            np.array([0.05]),
        )
        self.assertGreater(bound / (60 * 24), 0.00018)

    def test_precision_change_invalidates_only_the_launch_cache(self):
        """Use the requested solve count without changing physical state or stale graphs."""
        positions = np.array([[0.0, 0.0, 0.8]])
        asset = Namespace(solver=Namespace(iterations=12), _step_graphs={"old": object()}, positions=positions.copy())
        controller = Namespace(r=Namespace(asset=asset), phase="pull", recovering_empty_gripper=False)
        self.assertEqual(_set_control_iterations(controller, 48), 48)
        self.assertEqual(asset._step_graphs, {})
        np.testing.assert_array_equal(asset.positions, positions)
        asset._step_graphs["current"] = object()
        _set_control_iterations(controller, 48)
        self.assertIn("current", asset._step_graphs)
        for phase in ("approach", "release_failed_grasp", "verify_collection", "stopped"):
            controller.phase = phase
            self.assertEqual(_set_control_iterations(controller, 48), 48)
            self.assertIn("current", asset._step_graphs)
        self.assertEqual(_set_control_iterations(controller, 12), 12)
        self.assertEqual(asset._step_graphs, {})

    def test_launch_geometry_change_discards_graphs_without_changing_the_physical_budget(self):
        """A cached graph must not silently keep the previous block geometry after tuning or rebuild."""
        poses = np.array([[0.0, 0.0, 0.8]])
        solver = Namespace(iterations=48, rigid_body_block_dim=256)
        asset = Namespace(solver=solver, _step_graphs={"old": object()}, poses=poses.copy())
        controller = Namespace(r=Namespace(asset=asset))
        self.assertEqual(_set_control_iterations(controller, 48, block_dim=32), 48)
        self.assertEqual(solver.rigid_body_block_dim, 32)
        self.assertEqual(asset._step_graphs, {})
        np.testing.assert_array_equal(asset.poses, poses)
        asset._step_graphs["current"] = object()
        _set_control_iterations(controller, 48, block_dim=32)
        self.assertIn("current", asset._step_graphs)
        asset.solver = Namespace(iterations=48, rigid_body_block_dim=256)
        _set_control_iterations(controller, 48, block_dim=32)
        self.assertEqual(asset.solver.rigid_body_block_dim, 32)
        self.assertEqual(asset._step_graphs, {})

    def controller(self, phase, *, time=1.0):
        """Construct only the observations needed by the exercised state."""
        controller = Controller.__new__(Controller)
        pose = np.array([0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0])
        joints = np.r_[np.zeros(7), 0.01, 0.01]
        controller.left = Namespace(q=joints.copy(), tcp=pose.copy, pads=[0, 1])
        controller.right = Namespace(q=np.zeros(7), tcp=pose.copy)
        controller.r = Namespace(
            time=time,
            tool=Namespace(angle=0.8),
            robots=Namespace(commands=[joints.copy(), np.zeros(7)], arms=[controller.left, controller.right]),
        )
        controller.servo = Namespace(
            velocity=[np.zeros(7), np.zeros(7)],
            brake_command=lambda index: controller.r.robots.arms[index].q.copy(),
            joint_command=lambda index, *_args, **_kwargs: controller.r.robots.arms[index].q.copy(),
            joint_arrived=lambda *_args: False,
            pose_configuration=lambda *_args, **_kwargs: None,
            transfer_duration=lambda *_args: 1.0,
            command=lambda *_args, **_kwargs: joints.copy(),
            last_errors=[0.0, 0.0],
            collision_stop=None,
            paths=[[], []],
            joint_segments=[None, None],
        )
        controller.phase, controller.entered = phase, 0.0
        controller.failure, controller.basket_debug = None, None
        controller.goal, controller.rotation = pose.copy(), pose[3:].copy()
        controller.closed = controller.opening = 0.01
        controller.pregrasp_opening = 0.02
        controller.desired_angle, controller.stable = 0.8, 0.0
        controller.selections, controller.logs = [{}], []
        controller.point = lambda: np.array([0.2, 0.0, 0.9])
        controller.contacts = lambda: (2, [0.0002, 0.0002])
        controller.tension = lambda: 1.1
        controller.slip_seconds = 0.0
        controller.recovering_empty_gripper = False
        controller.cut_authorized = False
        controller.pull_origin = controller.grasp_start_point = np.array([0.0, 0.0, 0.9])
        controller.direction = np.array([1.0, 0.0, 0.0])
        controller.progress = []
        controller.pull_replans, controller.pull_direction_changes = 0, 4
        controller.cut_sites = lambda: [0.1]
        controller.release_arm_support = lambda: False
        controller.orient_basket_payload = lambda: False
        controller.prepare_wrist_workspace = lambda: False
        return controller

    def test_workspace_exhaustion_does_not_authorize_a_cut(self):
        """Release after exhausted robot paths despite displacement and a cut site."""
        controller = self.controller("plan_pull_reposition")
        controller.update()
        self.assertEqual(controller.phase, "release_failed_grasp")
        self.assertFalse(controller.cut_authorized)
        self.assertNotIn("pull_stop", controller.selections[-1])

    def test_unintended_contact_requests_a_new_pull_path(self):
        """Reposition rather than cut when a robot touches unrelated material."""
        controller = self.controller("pull")
        controller.fragment_is_free = lambda: False
        controller.active_material_bodies = lambda: []
        controller.r.asset = object()
        controller.observed_arm_contact = {"other_pad_depth_m": 0.0004}
        with patch("scripts.run_physical_ten_cable_cut.contact_between", return_value=True):
            controller.update()
        self.assertEqual(controller.phase, "plan_pull_reposition")
        self.assertFalse(controller.cut_authorized)

    def test_predicted_robot_collision_replans_before_a_stall_window(self):
        """React to a blocked robot command before creeping along the contact boundary."""
        controller = self.controller("pull")
        controller.fragment_is_free = lambda: False
        controller.active_material_bodies = lambda: []
        controller.r.asset = object()
        controller.servo.collision_stop = {"depth_m": 0.00021, "pair": ["base", "wrist"]}
        with patch("scripts.run_physical_ten_cable_cut.contact_between", return_value=True):
            controller.update()
        self.assertEqual(controller.phase, "plan_pull_reposition")
        self.assertFalse(controller.cut_authorized)

    def test_cutter_preparation_rejects_missing_material_stop(self):
        """Refuse an arbitrary transition into cutting without physical evidence."""
        controller = self.controller("settle_pull")
        controller.fragment_is_free = lambda: False
        controller.update()
        self.assertEqual(controller.phase, "release_failed_grasp")

    def test_sustained_material_resistance_still_authorizes_cutting(self):
        """Retain cutting after a stalled force window with no robot obstruction."""
        controller = self.controller("pull")
        controller.tension = lambda: 5.0
        controller.progress = [(float(t), 0.199, 5.0) for t in np.linspace(0.5, 0.98, 29)]
        controller.fragment_is_free = lambda: False
        controller.active_material_bodies = lambda: []
        controller.r.asset = object()
        with patch("scripts.run_physical_ten_cable_cut.contact_between", return_value=True):
            controller.update()
        self.assertEqual(controller.phase, "settle_pull")
        self.assertTrue(controller.cut_authorized)
        self.assertEqual(controller.selections[-1]["pull_stop"]["reason"], "material_resistance")

    def test_held_fingers_keep_feedback_while_braking(self):
        """Continue physical finger closure when the arm brakes under load."""
        controller = self.controller("plan_basket", time=0.2)
        controller.contacts = lambda: (2, [0.0002, 0.0002])
        controller.update()
        self.assertLess(controller.r.robots.commands[0][-1], controller.left.q[-1])

    def test_failed_held_transfer_does_not_fall_back_to_empty_hand_joint_search(self):
        """A blocked bounded route must not become an unconstrained forward detour."""
        controller = self.controller("plan_basket")
        controller.payload_front_prepared = True
        controller.plan_basket_transfer = lambda: False
        with patch.object(controller.servo, "pose_configuration") as empty_hand_search:
            controller.update()
        empty_hand_search.assert_not_called()
        self.assertEqual(controller.phase, "stopped")
        self.assertIn("corridor", controller.failure)

    def test_unreachable_payload_correction_tries_checked_wrist_recovery(self):
        """Recover a draped payload rather than repeating an unavailable XY route."""
        controller = self.controller("plan_basket")
        controller.payload_front_prepared = True
        controller.plan_basket_transfer = lambda: False
        controller.basket_orientation_budget = 4

        def turn():
            controller.transition("orient_above_basket")
            return True

        controller.orient_basket_payload = turn
        controller.update()
        self.assertEqual(controller.phase, "orient_above_basket")
        self.assertIsNone(controller.failure)
        self.assertLessEqual(controller.opening, 0.01)
        self.assertEqual(controller.basket_adjustments, 0)
        self.assertGreater(controller.payload_settle_delay, 1)

    def test_payload_recovery_has_finite_posture_and_wrist_attempts(self):
        """Stop retrying once both checked recovery budgets have been exhausted."""
        controller = self.controller("plan_basket")
        controller.payload_reconfigurations, controller.basket_orientations = 2, 3
        with (
            patch.object(controller, "release_arm_support") as posture,
            patch.object(controller, "orient_basket_payload") as wrist,
        ):
            self.assertFalse(controller.recover_basket_payload())
        posture.assert_not_called()
        wrist.assert_not_called()

    def test_payload_exit_uses_the_terminal_material_frame_at_each_end(self):
        """Measure the inward cable tangent even when the connector points elsewhere."""
        controller = self.controller("plan_basket")
        root = np.sqrt(0.5)
        poses = np.array([[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, root, 0, root], [0, 0, 0, root, 0, 0, root]])
        controller.r.asset = Namespace(state=Namespace(body_q=Namespace(numpy=lambda: poses)))
        controller.fragment = lambda: [Namespace(body=1), Namespace(body=2)]
        controller.body, controller.end = 0, 0
        np.testing.assert_allclose(controller.payload_exit_direction(), [1, 0, 0], atol=1e-7)
        controller.end = 1
        np.testing.assert_allclose(controller.payload_exit_direction(), [0, 1, 0], atol=1e-7)

    def test_wrist_recovery_turns_the_bent_cable_axis_toward_gravity(self):
        """Use the material direction to choose the rotation plane, independently of the housing."""
        controller = self.controller("plan_basket")
        controller.payload_floor, controller.payload_clearance_height = 0.8, 1.6
        origin = controller.left.tcp()
        origin[2] = 1.7
        controller.left.tcp = origin.copy
        controller.payload_exit_direction = lambda: np.array([1.0, 0, 0])
        targets = []

        def preview(_arm, _joints, target, **_kwargs):
            targets.append(target.copy())
            return {"clear": False}

        controller.servo.insertion_clearance = preview
        self.assertFalse(Controller.orient_basket_payload(controller))
        self.assertTrue(targets)
        rotated = rotate(targets[0][3:], [1.0, 0, 0])
        self.assertLess(rotated[2], -0.4)

    def test_material_exit_recovery_precedes_whole_arm_posture_motion(self):
        """Prefer a measured exit correction before moving the arm beneath a draped cable."""
        controller = self.controller("plan_basket")
        with (
            patch.object(controller, "release_arm_support", return_value=True) as posture,
            patch.object(controller, "orient_basket_payload", return_value=True) as wrist,
        ):
            self.assertTrue(controller.recover_basket_payload())
        wrist.assert_called_once_with()
        posture.assert_not_called()

    def test_upward_material_exit_still_generates_checked_turn_candidates(self):
        """Do not confuse an upside-down cable direction with an already aligned one."""
        controller = self.controller("plan_basket")
        controller.payload_floor, controller.payload_clearance_height = 0.8, 1.6
        origin = controller.left.tcp()
        origin[2] = 1.7
        controller.left.tcp = origin.copy
        controller.payload_exit_direction = lambda: np.array([0.0, 0, 1])
        with patch.object(
            controller.servo, "insertion_clearance", create=True, return_value={"clear": False}
        ) as preview:
            self.assertFalse(Controller.orient_basket_payload(controller))
        self.assertGreater(preview.call_count, 0)

    def test_recovery_settling_is_not_bypassed_by_a_clearance_lift(self):
        """Let an unhooked payload settle before any competing correction path."""
        controller = self.controller("settle_above_basket", time=2.2)
        controller.basket = CollectionBasket()
        controller.payload_settle_delay = 2.5
        controller.payload_front_prepared = True
        controller.drop_hold_q = controller.left.q.copy()
        controller.basket_adjustments, controller.basket_lifts = 0, 0
        poses = np.array([[0.0, 0, 1.5, 0, 0, 0, 1]])
        controller.r.asset = Namespace(
            state=Namespace(
                body_q=Namespace(numpy=lambda: poses),
                body_qd=Namespace(numpy=lambda: np.zeros((1, 6))),
            )
        )
        controller.fragment_bodies = [0]
        controller.fragment = lambda: [Namespace(body=0, length=0.1)]
        controller.basket_release_projection = lambda: {
            "inside_footprint": False,
            "inside_freefall_projection": False,
            "bbox_xy": [[0.0, 0.0], [0.0, 0.0]],
            "maximum_planar_speed_m_s": 0.0,
        }
        controller.update()
        self.assertEqual(controller.phase, "settle_above_basket")
        self.assertEqual(controller.basket_lifts, 0)

    def test_blocked_wrist_can_prepare_a_checked_workspace_without_releasing(self):
        """Use a checked intermediate pose before stopping on exhausted local geometry."""
        controller = self.controller("plan_basket")
        controller.payload_front_prepared = True
        controller.plan_basket_transfer = lambda: False
        controller.basket_move_budget = 4

        def prepare():
            controller.wrist_workspace_pending = True
            controller.transition("move_above_basket")
            return True

        controller.prepare_wrist_workspace = prepare
        controller.update()
        self.assertEqual(controller.phase, "move_above_basket")
        self.assertIsNone(controller.failure)
        self.assertLessEqual(controller.opening, 0.01)

    def test_workspace_preparation_has_a_finite_lift_budget(self):
        """Reject more preparation moves once their independent budget is consumed."""
        controller = self.controller("plan_basket")
        controller.basket_lifts = 3
        with patch.object(controller, "plan_basket_transfer") as planner:
            self.assertFalse(Controller.prepare_wrist_workspace(controller))
        planner.assert_not_called()

    def test_wrist_search_does_not_solve_ik_when_its_start_already_violates_height(self):
        """All curves include the initial pose, so workspace preparation must come first."""
        controller = self.controller("plan_basket")
        controller.payload_floor = 1.2
        controller.basket_deposit_started = True
        controller.payload_exit_direction = lambda: np.array([1.0, 0.0, 0.0])
        with patch.object(controller.servo, "insertion_clearance", create=True) as preview:
            self.assertFalse(Controller.orient_basket_payload(controller))
        preview.assert_not_called()

    def test_posture_search_does_not_query_contacts_below_its_start_height_bound(self):
        """Reject the same impossible starting sample before testing redundant joint seeds."""
        controller = self.controller("plan_basket")
        controller.payload_floor = 1.2
        controller.basket_deposit_started = True
        controller.material_probe = Namespace(penetration=lambda **_kwargs: (0.0, None))
        with patch.object(controller.material_probe, "penetration") as query:
            self.assertFalse(Controller.release_arm_support(controller))
        query.assert_not_called()

    def test_workspace_move_returns_to_wrist_planning_before_deposit(self):
        """Do not mistake an intermediate preparation pose for an arrived basket payload."""
        controller = self.controller("move_above_basket")
        controller.wrist_workspace_pending = True
        controller.basket_cartesian_plan = {
            "commands": np.array([controller.left.q.copy()]),
            "index": 0,
            "duration": 1 / 60,
        }
        controller.servo.clearance_limit = 0.00018
        controller.servo.interval_clearance = lambda *_args: (0.0, None)
        controller.update()
        self.assertEqual(controller.phase, "plan_basket")
        self.assertTrue(controller.wrist_workspace_pending)

    def test_lateral_transfer_waits_for_payload_clearance(self):
        """A reachable basket goal must not bypass the material-clearance stage."""
        controller = self.controller("plan_basket")
        controller.payload_front_prepared = False
        with (
            patch.object(controller, "plan_front_payload_route", return_value=False),
            patch.object(controller, "plan_basket_transfer") as lateral,
        ):
            controller.update()
        lateral.assert_not_called()
        self.assertEqual(controller.phase, "stopped")

    def clearance_controller(self):
        controller = self.controller("settle_front_payload")
        controller.basket = CollectionBasket()
        controller.wire = 0
        controller.payload_front_prepared = False
        controller.drop_hold_q = controller.left.q.copy()
        cell = Namespace(body=0, lo=0.1, hi=0.2, length=0.1, radius=0.003)
        controller.fragment = lambda: [cell]
        controller.r.record = Namespace(data={"generator_config": {"table_height_m": 0.75}})
        controller.r.controllers = [Namespace(topology=Namespace(length=1.0))]
        controller.r.views = [Namespace(plug_shapes=[[4], []])]
        poses = np.array([[0.0, -0.30, 0.80, 0, 0, 0, 1]])
        controller.r.asset = Namespace(state=Namespace(body_q=Namespace(numpy=poses.copy)))
        return controller, cell, poses

    def test_material_must_clear_the_table_before_sideways_transfer(self):
        """A high TCP does not establish clearance of a rod endpoint at the edge."""
        controller, _cell, poses = self.clearance_controller()
        with patch("scripts.run_physical_ten_cable_cut._connector_support_bounds", return_value={}):
            controller.update()
            self.assertFalse(controller.payload_front_prepared)
            self.assertEqual(controller.phase, "settle_front_payload")
            poses[0, 2] = 0.90
            for _ in range(16):
                controller.r.time += 1 / 60
                controller.update()
        self.assertTrue(controller.payload_front_prepared)
        self.assertEqual(controller.phase, "plan_basket")

    def test_connector_below_the_edge_blocks_clearance_despite_clear_rods(self):
        """Include the hanging connector envelope in the material-clearance test."""
        controller, cell, poses = self.clearance_controller()
        poses[0, 2] = 0.90
        cell.lo = 0.0
        cell.hi = 0.1
        envelope = {4: np.array([[0, -0.3, 0.70], [0.01, -0.29, 0.81]])}
        with patch("scripts.run_physical_ten_cable_cut._connector_support_bounds", return_value=envelope):
            controller.update()
        self.assertFalse(controller.payload_front_prepared)
        self.assertEqual(controller.phase, "settle_front_payload")

    def test_held_transfer_checks_each_command_before_advancing(self):
        """Keep a preplanned payload command from crossing a newly blocked interval."""
        controller = self.controller("move_above_basket", time=0.1)
        controller.basket_cartesian_plan = {
            "commands": controller.left.q[None].copy(),
            "index": 0,
            "elapsed": 0.0,
            "duration": 1 / 60,
        }
        controller.servo.clearance_limit = 0.00018
        controller.servo.interval_clearance = lambda *_args: (0.00019, ("wrist", "base"))
        controller.update()
        self.assertEqual(controller.phase, "stopped")
        self.assertEqual(controller.basket_cartesian_plan["index"], 0)
        np.testing.assert_array_equal(controller.r.robots.commands[0], controller.left.q)

    def test_basket_lowering_requires_a_checked_path_and_keeps_the_pads_closed(self):
        """Lay down the suspended payload through a checked, slow robot path."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        targets = []

        def preview(_arm, _joints, target, **_kwargs):
            targets.append(target.copy())
            return {"clear": True, "joint_waypoints": [[0.0], [1.0]]}

        controller.servo.insertion_clearance = preview
        controller.payload_insertion_plan = lambda _waypoints, **kwargs: {
            "duration": 2.0,
            "elapsed": 0.0,
            "speed": kwargs["cartesian_speed"],
        }
        self.assertTrue(controller.plan_basket_lowering())
        self.assertEqual(controller.phase, "lower_into_basket")
        np.testing.assert_allclose(targets[0][:2], controller.basket.center)
        self.assertAlmostEqual(targets[0][2], controller.basket.rim + 0.115)
        self.assertEqual(controller.basket_lowering_plan["speed"], 0.04)
        self.assertEqual(controller.opening, 0.01)
        self.assertLess(controller.basket_lowering_plan["duration"], controller.basket_lowering_budget)

    def test_lowering_preserves_a_successfully_corrected_footprint(self):
        """Do not undo a successful correction by immediately targeting the fixed center."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        origin = controller.left.tcp()
        origin[:3] = [-1.23, 0.05, 1.56]
        controller.left.tcp = origin.copy
        controller.payload_reconfigurations = 1
        controller.basket_debug = {"inside_footprint": True, "inside_freefall_projection": True}
        plan = {"commands": controller.left.q[None].copy(), "index": 0, "duration": 3.0, "elapsed": 0.0}
        with (
            patch.object(controller, "checked_lowering_samples", return_value=plan) as planner,
            patch.object(controller.servo, "insertion_clearance", create=True) as insertion,
        ):
            self.assertTrue(controller.plan_basket_lowering())
        np.testing.assert_array_equal(planner.call_args.kwargs["target_xy"], origin[:2])
        self.assertEqual(planner.call_args.kwargs["xy_tolerance"], 0.10)
        self.assertTrue(planner.call_args.kwargs["guide_exit"])
        self.assertTrue(planner.call_args.kwargs["free_exit_twist"])
        insertion.assert_not_called()
        self.assertEqual(controller.phase, "lower_into_basket")
        self.assertEqual(controller.opening, 0.01)

    def test_basket_release_waits_for_open_fingers_before_withdrawal(self):
        """Keep an incompletely opened hand at its pose rather than dragging the cable."""
        controller = self.controller("release_into_basket", time=2.0)
        controller.drop_hold_q = controller.left.q.copy()
        with patch.object(controller, "plan_basket_withdrawal") as withdraw:
            controller.update()
        withdraw.assert_not_called()
        self.assertEqual(controller.phase, "release_into_basket")
        np.testing.assert_allclose(controller.r.robots.commands[0][-2:], 0.0102)

    def test_ready_projection_releases_directly_without_lowering(self):
        """A stable complete landing projection authorizes opening at the current height."""
        controller = self.controller("settle_above_basket")
        controller.basket, controller.basket_adjustments = CollectionBasket(), 0
        controller.drop_hold_q = controller.left.q.copy()
        controller.stable = 0.15
        controller.basket_release_projection = lambda: {
            "inside_footprint": True,
            "inside_freefall_projection": True,
            "bbox_xy": [[-1.1, -0.2], [-1.0, -0.1]],
            "maximum_surface_height_m": 1.9,
            "maximum_planar_speed_m_s": 0.01,
        }
        with patch.object(controller, "plan_basket_lowering") as lower:
            controller.update()
        lower.assert_not_called()
        self.assertEqual(controller.phase, "release_into_basket")
        self.assertGreater(controller.release_speed_limit, 5.0)

    def projection_controller(self, *, endpoint=False, velocity=0.0):
        controller = self.controller("settle_above_basket")
        controller.basket, controller.basket_adjustments, controller.wire = CollectionBasket(), 0, 0
        poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (3, 1))
        poses[:, :2] = controller.basket.center
        poses[:, 2] = 1.2
        velocities = np.zeros((3, 6))
        velocities[0, 0] = velocity
        controller.r.asset = Namespace(
            state=Namespace(body_q=Namespace(numpy=lambda: poses), body_qd=Namespace(numpy=lambda: velocities)),
            model=Namespace(body_com=Namespace(numpy=lambda: np.zeros((3, 3)))),
        )
        controller.r.controllers = [Namespace(topology=Namespace(length=1.0))]
        controller.r.views = [Namespace(plug_shapes=[[10], []], plug_bodies=[1, 2])]
        controller.fragment = lambda: [Namespace(body=0, lo=0.0 if endpoint else 0.2, hi=0.4, length=0.2, radius=0.01)]
        return controller

    def test_projection_checks_velocity_in_addition_to_current_footprint(self):
        """A moving cable can fit above the basket while its predicted landing misses."""
        stationary = self.projection_controller().basket_release_projection()
        self.assertTrue(stationary["inside_footprint"])
        self.assertTrue(stationary["inside_freefall_projection"])
        controller = self.projection_controller(velocity=2.0)
        placement = controller.basket_release_projection()
        self.assertTrue(placement["inside_footprint"])
        self.assertFalse(placement["inside_freefall_projection"])
        self.assertEqual(placement["maximum_planar_speed_m_s"], 2.0)

    def test_projection_includes_the_real_connector_envelope(self):
        """Do not release when only rod centerlines fit but an attached plug extends outside."""
        controller = self.projection_controller(endpoint=True)
        center = controller.basket.center
        right = center[0] + controller.basket.size[0] / 2
        bounds = {10: np.array([[right - 0.02, center[1], 1.19], [right + 0.01, center[1] + 0.01, 1.21]])}
        with patch("scripts.run_physical_ten_cable_cut._connector_support_bounds", return_value=bounds):
            placement = controller.basket_release_projection()
        self.assertFalse(placement["inside_footprint"])
        self.assertFalse(placement["inside_freefall_projection"])

    def test_arm_supported_release_withdraws_before_recording_collection(self):
        """Two plugs in the basket must not count as complete material containment."""
        controller = self.controller("release_into_basket", time=2.0)
        controller.left.q[-2:] = 0.035
        controller.drop_hold_q = controller.left.q.copy()
        controller.basket, controller.wire, controller.collected = object(), 0, []
        controller.fragment = lambda: []
        controller.basket_withdrawal_budget = 18.0

        def withdraw():
            controller.transition("withdraw_basket_hand")
            return True

        with (
            patch("scripts.run_physical_ten_cable_cut.collection_containment", return_value={"inside": False}),
            patch.object(controller, "plan_basket_withdrawal", side_effect=withdraw) as planner,
        ):
            controller.update()
        planner.assert_called_once()
        self.assertEqual(controller.collected, [])
        self.assertEqual(controller.phase, "withdraw_basket_hand")

    def test_open_hand_withdrawal_preserves_opening_and_stops_before_overdue_motion(self):
        """Do not reuse the previous grip compression or advance an expired withdrawal."""
        controller = self.controller("withdraw_basket_hand")
        controller.left.q[-2:] = 0.035
        controller.closed = 0.001
        controller.servo.clearance_limit = 0.00018
        controller.servo.interval_clearance = lambda *_args: (0.0, None)
        controller.basket_withdrawal_budget = 2.0
        controller.basket_withdrawal_plan = {
            "commands": np.stack((controller.left.q.copy(), controller.left.q.copy())),
            "index": 0,
            "duration": 2 / 60,
            "elapsed": 0.0,
        }
        controller.update()
        np.testing.assert_array_equal(controller.r.robots.commands[0][-2:], [0.035, 0.035])
        controller.r.time = 3.0
        controller.update()
        self.assertEqual(controller.phase, "stopped")
        self.assertEqual(controller.basket_withdrawal_plan["index"], 1)

    def test_withdrawal_checks_actual_whole_material_before_collection(self):
        """Record the measured outcome after withdrawal, including an unsuccessful one."""
        for inside in (False, True):
            with self.subTest(inside=inside):
                controller = self.controller("settle_basket_release", time=4.0)
                controller.drop_hold_q = controller.left.q.copy()
                controller.basket, controller.wire, controller.collected = object(), 0, []
                controller.fragment_bodies, controller.collected_bodies, controller.attempted = [2], set(), set()
                controller.fragment = lambda: []
                controller.r.asset = Namespace(state=Namespace(body_qd=Namespace(numpy=lambda: np.zeros((3, 6)))))
                with (
                    patch("scripts.run_physical_ten_cable_cut.collection_containment", return_value={"inside": inside}),
                    patch.object(controller, "plan_basket_withdrawal", return_value=False),
                ):
                    controller.update()
                self.assertEqual(controller.collected[-1]["inside"], inside)
                self.assertEqual(controller.collected_bodies, {2} if inside else set())
                self.assertEqual(controller.phase, "select" if inside else "stopped")

    def test_saved_failed_release_recovers_before_selecting_another_head(self):
        """Continue from an old failed-release checkpoint without changing its physical state."""
        controller = self.controller("select")
        controller.collected, controller.fragment_bodies = [{"inside": False, "body_ids": [2]}], [2]
        original = controller.left.q.copy()
        with patch.object(controller, "select") as select:
            controller.update()
        select.assert_not_called()
        self.assertEqual(controller.phase, "release_into_basket")
        np.testing.assert_array_equal(controller.left.q, original)

    def test_missing_basket_lowering_path_stops_without_releasing(self):
        """Do not fall back to a high drop when the lower robot path is blocked."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        controller.servo.insertion_clearance = lambda *_args, **_kwargs: {"clear": False}
        controller.checked_lowering_samples = lambda *_args, **_kwargs: None
        self.assertFalse(controller.plan_basket_lowering())
        self.assertEqual(controller.phase, "stopped")
        self.assertEqual(controller.opening, 0.01)

    def test_basket_lowering_can_use_a_checked_adapting_wrist_path(self):
        """Use checked descent samples when the fixed-pose IK branch is unavailable."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        controller.servo.insertion_clearance = lambda *_args, **_kwargs: {"clear": False}
        plan = {"commands": np.array([controller.left.q.copy()]), "index": 0, "duration": 1 / 60, "elapsed": 0}
        controller.checked_lowering_samples = lambda *_args, **_kwargs: plan
        self.assertTrue(controller.plan_basket_lowering())
        self.assertIs(controller.basket_lowering_plan, plan)
        self.assertEqual(controller.phase, "lower_into_basket")
        self.assertEqual(controller.opening, 0.01)

    def test_lowering_can_relax_orientation_only_after_the_pose_path_fails(self):
        """Retain the checked descent and closed pads when a pose constraint blocks it."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        controller.servo.insertion_clearance = lambda *_args, **_kwargs: {"clear": False}
        plan = {"commands": controller.left.q[None].copy(), "index": 0, "duration": 1 / 60, "elapsed": 0}
        with patch.object(controller, "checked_lowering_samples", side_effect=[None, plan]) as planner:
            self.assertTrue(controller.plan_basket_lowering())
        self.assertEqual([call.kwargs["rotation_weight"] for call in planner.call_args_list], [0.08, 0.001])
        self.assertEqual([call.kwargs["guide_exit"] for call in planner.call_args_list], [False, True])
        self.assertIs(controller.basket_lowering_plan, plan)
        self.assertEqual(controller.phase, "lower_into_basket")
        self.assertEqual(controller.opening, 0.01)

    def test_guided_lowering_rejects_an_upward_exit(self):
        """Keep a corrected descent downward even after the tail can reach the floor."""
        controller = self.controller("settle_above_basket")
        controller.basket = CollectionBasket()
        controller.servo.dt = 1 / 60
        controller.guard = Namespace()
        controller.grasp_s = 1.0
        controller.fragment = lambda: [Namespace(lo=0.0, hi=1.0)]
        controller.payload_exit_direction = lambda: np.array([0.0, 0.0, -1.0])
        controller.left.model = Namespace(
            joint_limit_lower=Namespace(numpy=lambda: np.full(9, -3.0)),
            joint_limit_upper=Namespace(numpy=lambda: np.full(9, 3.0)),
        )
        controller.left.ik_q = Namespace(assign=lambda _value: None)
        controller.left.fk = lambda _value: None
        initial = controller.left.q.copy()
        command = initial.copy()
        command[0] = 1.0
        for height, free_twist in ((1.8, False), (0.86, True)):
            with self.subTest(height=height, free_twist=free_twist):
                controller.left.tcp = lambda height=height: np.array(
                    [-1.03, -0.125, height, 1.0, 0.0, 0.0, 0.0]
                    if controller.left.q[0] > 0.5
                    else [-1.03, -0.125, height + 0.1, 0.0, 0.0, 0.0, 1.0]
                )
                with patch("scripts.run_physical_ten_cable_cut.CartesianServo") as planner:
                    planner.return_value.command.return_value = command
                    self.assertIsNone(
                        controller.checked_lowering_samples(
                            controller.left.tcp(), rotation_weight=0.001, guide_exit=True, free_exit_twist=free_twist
                        )
                    )
                    planner.return_value.command.assert_called_once()
                np.testing.assert_array_equal(controller.left.q, initial)

    def test_basket_lowering_recovers_after_grasp_contact_is_lost(self):
        """Stop the downward spline after sustained loss of the real pad contacts."""
        controller = self.controller("lower_into_basket")
        controller.contacts = lambda: (0, [0.0, 0.0])
        controller.slip_seconds = 0.15
        with patch.object(controller, "recover_empty_gripper") as recover:
            controller.update()
        recover.assert_called_once_with()
        self.assertIn("contact lost", controller.failure)

    def test_failed_pickup_path_expires_when_the_obstacle_moves(self):
        """Avoid the blocked approach while allowing a new direction or cleared obstacle."""
        controller = self.controller("descend")
        controller.wire, controller.body, controller.grasp_s = 0, 3, 0.0
        controller.grasp_shapes = [3]
        poses = np.tile([0.0, 0, 0.8, 0, 0, 0, 1], (4, 1))
        controller.r.asset = Namespace(
            state=Namespace(body_q=Namespace(numpy=lambda: poses)),
            model=Namespace(shape_body=Namespace(numpy=lambda: np.arange(4))),
        )
        point = np.array([0.0, 0, 0.8])
        target = np.r_[point + np.array([0, 0, 0.009]), 0, 0, 0, 1.0]
        controller.goal, controller.pickup_target_point = target.copy(), point.copy()
        controller.remember_pickup_failure(point, {"pair": [0, 2]})
        self.assertTrue(controller.pickup_path_blocked(point, target, controller.pregrasp_opening))
        alternate = target.copy()
        alternate[3:] = [0, 0, np.sin(np.pi / 8), np.cos(np.pi / 8)]
        self.assertFalse(controller.pickup_path_blocked(point, alternate, controller.pregrasp_opening))
        poses[2, 0] += 0.02
        self.assertFalse(controller.pickup_path_blocked(point, target, controller.pregrasp_opening))

    def test_collision_blocked_retreat_has_a_deadline(self):
        """Stop a frozen retreat instead of consuming an unbounded run budget."""
        controller = self.controller("retreat_failed_grasp", time=120.0)
        controller.retreat_joint_goal = controller.left.q.copy()
        controller.servo.collision_stop = {"depth_m": 0.0003, "pair": ["arm", "obstacle"]}
        controller.update()
        self.assertEqual(controller.phase, "stopped")
        self.assertIsNotNone(controller.failure)

    def test_withdrawal_deadline_survives_state_reentry(self):
        """Keep the withdrawal deadline across braking and replanning cycles."""
        controller = self.controller("settle_free_fragment", time=1.0)
        controller.transition("withdraw_cutter")
        controller.r.time = 2.0
        controller.transition("settle_free_fragment")
        controller.r.time = 120.0
        controller.update()
        self.assertEqual(controller.phase, "stopped")

    def test_uncollected_head_above_basket_remains_a_candidate(self):
        """Select a hanging head whose projection is inside but height is outside."""
        controller = self.controller("select", time=10.0)
        controller.basket = CollectionBasket()
        controller.collected, controller.attempted, controller.attempt_points = [], set(), {}
        poses = np.array([[-0.9, -0.2, 1.1, 0, 0, 0, 1], [-0.9, -0.2, 1.2, 0, 0, 0, 1]])
        cell = Namespace(lo=0.0, hi=1.0, body=2)
        top = Namespace(cells=[cell], fragments=[[cell]], length=1.0)
        view = Namespace(
            plug_bodies=[0, 1], plug_shapes=[[10], [11]], specs=[{"dimensions_m": {"housing": [0.02, 0.02, 0.03]}}] * 2
        )
        controller.r.asset = Namespace(state=Namespace(body_q=Namespace(numpy=lambda: poses)))
        controller.r.views, controller.r.controllers = [view], [Namespace(topology=top)]
        controller.r.section = lambda _i, s: (np.array([-0.9, -0.2, 0.8 + 0.1 * s]), np.array([0, 0, 1.0]))
        controller.grip_width = lambda *_args: 0.005
        controller.pregrasp_width = lambda *_args, **_kwargs: 0.01
        controller.servo.pose_configuration = lambda *_args, **_kwargs: controller.left.q.copy()
        inventory = {
            "wires": [{"wire": 0, "fragments": [{"inside": False, "body_ids": [2]}], "fully_collected": False}],
            "fully_collected_count": 0,
            "collected_length_m": 0.0,
            "total_length_m": 1.0,
            "all_target_material_inside": False,
        }
        with patch("scripts.run_physical_ten_cable_cut.collection_inventory", return_value=inventory):
            self.assertTrue(controller.select())
        self.assertEqual(controller.phase, "approach")
        self.assertGreater(controller.selections[-1]["initial_grasp_point_m"][2], controller.basket.rim + 0.025)
        self.assertAlmostEqual(controller.grasp_local[2], -0.015)


if __name__ == "__main__":
    unittest.main()
