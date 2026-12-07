# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Routing geometry, action lifecycle and measured verification contracts."""

import math
import unittest
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cable_sim.skills import GraspHandle, RouteCable, SkillOutcome, SkillStatus
from cable_sim.skills._context import EpisodeSkillContext
from cable_sim.skills._harness import ZHarnessSkillContext
from cable_sim.skills._harness_route_guard import HarnessRouteGuard
from cable_sim.skills._routing import (
    _distance_to_segment,
    _plan_simple_peg_route,
    _preflight_poses,
    _route_waypoints,
    _wrapped_length,
)


class _Context:
    def __init__(self):
        self.time = 0.0
        self.tcp = np.array([0.1, 0, 0.1, 0, 0, 0, 1.0])
        self.valid = True
        self.verified = False
        self.preflight = []
        self.blocked = False

    def observe(self):
        return {"time_s": self.time, "tcp": [self.tcp.tolist()], "joint_q": [[0] * 9], "arm_speed_m_s": [0.0]}

    def hold_command(self):
        return {"joint_targets": [[0] * 9]}

    def measure(self, handle, observation):
        return {
            "grasp_valid": self.valid,
            "point_m": self.tcp[:3].tolist(),
            "relative_point_m": [0, 0, 0],
            "material_speed_m_s": 0.0,
        }

    def routing_geometry(self, handle, fixture_id):
        return {"center_m": [0, 0, 0], "peg_radius_m": 0.015, "cable_radius_m": 0.003}

    def routing_preflight(self, handle, waypoints):
        self.preflight = waypoints

    def routing_feedback(self, handle, fixture_id, observation, direction, min_sweep):
        return {"passed": self.verified, "cable_configuration": [[0, 1]]}

    def resolve_motion(self, goal):
        return np.asarray(goal["target_pose"])

    def move(self, command, arm, target, dt, **kwargs):
        if not self.blocked:
            self.tcp = np.asarray(target).copy()
        return {"arrived": not self.blocked, "blocked": self.blocked}


class TestRouteCable(unittest.TestCase):
    def test_route_plan_checks_winding_angle(self):
        anchor = np.array([-0.18252839, -0.18085608, 0.0])
        center = np.array([-0.02581657, -0.00454983, 0.0])
        previous_target = np.array([0.12418343, 0.01545017, 0.0])
        ccw = _plan_simple_peg_route(anchor, previous_target, center, 0.018, "counterclockwise")
        self.assertFalse(ccw["passed"])
        cw = _plan_simple_peg_route(anchor, previous_target, center, 0.018, "clockwise")
        self.assertTrue(cw["passed"])
        radial = anchor[:2] - center[:2]
        start_angle = math.atan2(radial[1], radial[0])
        for degrees, expected in ((199, False), (200, True), (210, True), (330, True), (331, False)):
            angle = start_angle + math.radians(degrees)
            target = center + 0.08 * np.array([math.cos(angle), math.sin(angle), 0])
            plan = _plan_simple_peg_route(anchor, target, center, 0.018, "counterclockwise")
            self.assertEqual(plan["passed"], expected)
            self.assertAlmostEqual(plan["sweep_rad"], math.radians(degrees))
            self.assertAlmostEqual(
                plan["sweep_rad"],
                plan["incoming_sweep_rad"] + plan["contact_sweep_rad"] + plan["outgoing_sweep_rad"],
            )

    def test_plan_rejects_complete_winding_over_a_full_turn(self):
        plan = _plan_simple_peg_route(
            np.array([-0.11308996, -0.161557, 0]),
            np.array([-0.02563934, -0.08143448, 0]),
            np.array([-0.01179719, 0.00668733, 0]),
            0.016743,
            "counterclockwise",
        )
        self.assertFalse(plan["passed"])
        self.assertGreater(plan["sweep_rad"], 2 * math.pi)

    def test_infeasible_simple_route_is_rejected_before_motion(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [-0.02581657, -0.00454983, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [-0.18252839, -0.18085608, 0],
            "cable_length_m": 1.0,
        }
        initial = c.tcp.copy()
        goal = self.goal()
        radial = np.array([-0.18252839 + 0.02581657, -0.18085608 + 0.00454983])
        angle = math.atan2(radial[1], radial[0]) - math.radians(199)
        target_xy = np.array([-0.02581657, -0.00454983]) + 0.08 * np.array([math.cos(angle), math.sin(angle)])
        goal.update(
            direction="clockwise",
            target_pose=[*target_xy, 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.001,
            contact_guided=True,
            simple_route_required=True,
            route_radius_m=0.07,
            max_pull_radius_m=0.23,
        )
        action = RouteCable().start(c, goal)
        self.assertEqual(action.pending[2], "ROUTE_PLANNED_WRAP_OUT_OF_RANGE")
        self.assertEqual(c.preflight, [])
        np.testing.assert_array_equal(c.tcp, initial)

    def test_unreachable_target_is_rejected_before_route_motion(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [0.1, 0, 0],
            "cable_length_m": 1.0,
        }
        checked = []

        def reject_target(handle, target):
            checked.append(np.asarray(target).copy())
            raise ValueError("ROUTE_IK_OR_COLLISION_BLOCKED")

        c.routing_target_preflight = reject_target
        initial = c.tcp.copy()
        angle = math.radians(250)
        goal = self.goal()
        goal.update(
            direction="counterclockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.001,
            contact_guided=True,
            simple_route_required=True,
            route_radius_m=0.07,
            max_pull_radius_m=0.23,
        )
        action = RouteCable().start(c, goal)
        self.assertEqual(action.pending[2], "ROUTE_IK_OR_COLLISION_BLOCKED")
        self.assertEqual(len(checked), 1)
        self.assertEqual(c.preflight, [])
        np.testing.assert_array_equal(c.tcp, initial)

    def test_contact_guided_requires_contact_before_guiding(self):
        """The guided route must pull until contact before following the exit arc."""
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [0.1, 0, 0.1],
            "cable_length_m": 0.5,
        }
        contact = {"present": False}
        c.routing_feedback = lambda *_: {"passed": c.verified, "peg_contact": contact["present"]}
        angle = -(math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.15,
        )
        action = RouteCable().start(c, goal)
        for _ in range(40):
            result = self.step(c, action)
            if result.phase_id == "PULL":
                break
        self.assertEqual(result.phase_id, "PULL")
        contact["present"] = True
        for _ in range(80):
            result = self.step(c, action)
            if result.phase_id == "VERIFY":
                break
        self.assertEqual(result.phase_id, "VERIFY")
        c.verified = True
        self.assertEqual(self.step(c, action, 4).outcome, SkillOutcome.ROUTED)

    def test_wrapped_length_distinguishes_directions(self):
        anchor = np.array([0.1, 0, 0])
        end = np.array([0, 0.1, 0])
        ccw, ccw_angle = _wrapped_length(anchor, end, np.zeros(3), 0.01, "counterclockwise")
        cw, cw_angle = _wrapped_length(anchor, end, np.zeros(3), 0.01, "clockwise")
        self.assertGreater(ccw_angle, cw_angle)
        self.assertGreater(ccw, cw)

    def test_contact_guided_can_lower_while_pulling(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [0.1, 0, 0.1],
            "cable_length_m": 0.5,
        }
        angle = -(math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.15,
            pull_tcp_height_m=0.05,
        )
        action = RouteCable().start(c, goal)
        self.assertTrue(action.active)
        heights = [pose[2] for pose in action.waypoints[action.pull_index:]]
        self.assertGreater(len(heights), 1)
        self.assertAlmostEqual(heights[-1], 0.05)
        self.assertTrue(np.all(np.diff(heights) <= 0))

    def test_contact_guided_fails_when_pull_never_establishes_contact(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [0.1, 0, 0.1],
            "cable_length_m": 0.5,
        }
        c.routing_feedback = lambda *_: {"passed": False, "peg_contact": False}
        angle = -(math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.12,
        )
        action = RouteCable().start(c, goal)
        for _ in range(80):
            result = self.step(c, action)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "PEG_CONTACT_NOT_ESTABLISHED")

    def test_contact_guided_skips_pull_when_outer_arc_has_contact(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [0.1, 0, 0.1],
            "cable_length_m": 0.5,
        }
        c.routing_feedback = lambda *_: {"passed": c.verified, "peg_contact": True}
        angle = -(math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.12,
        )
        action = RouteCable().start(c, goal)
        phases = []
        for _ in range(80):
            result = self.step(c, action)
            phases.append(result.phase_id)
            if result.phase_id == "VERIFY":
                break
        self.assertIn("GUIDE", phases)
        self.assertNotIn("PULL", phases)

    def test_straightening_requires_measured_straight_cable(self):
        c = _Context()
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": [-0.1, 0, 0.1],
            "held_cable_point_m": [0.1, 0, 0.1],
            "cable_length_m": 0.5,
        }
        c.routing_feedback = lambda *_: {
            "passed": False,
            "peg_contact": False,
            "cable_configuration": [[[-0.1, 0, 0.1], [-0.1, 0.2, 0.1]], [[-0.1, 0.2, 0.1], [0.1, 0.2, 0.1]]],
        }
        angle = math.pi - (math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            straighten_first=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.12,
        )
        action = RouteCable().start(c, goal)
        for _ in range(20):
            result = self.step(c, action)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "CABLE_NOT_STRAIGHT")

    def test_turn_after_straightening_preserves_anchor_distance(self):
        c = _Context()
        c.tcp[:3] = [0.1, 0.1, 0.1]
        anchor = np.array([0.1, 0, 0.1])
        c.routing_geometry = lambda *_: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "fixed_point_m": anchor.tolist(),
            "held_cable_point_m": c.tcp[:3].tolist(),
            "cable_length_m": 0.5,
        }
        c.routing_feedback = lambda *_: {
            "passed": False,
            "peg_contact": False,
            "cable_configuration": [[anchor.tolist(), c.tcp[:3].tolist()]],
        }
        angle = -(math.acos(0.018 / 0.1) + math.acos(0.018 / 0.12) + 0.6)
        goal = self.goal()
        goal.update(
            direction="clockwise",
            target_pose=[0.12 * math.cos(angle), 0.12 * math.sin(angle), 0.1, 0, 0, 0, 1],
            min_sweep_rad=0.5,
            contact_guided=True,
            straighten_first=True,
            route_radius_m=0.1,
            max_pull_radius_m=0.12,
        )
        action = RouteCable().start(c, goal)
        for _ in range(20):
            result = self.step(c, action)
            if result.phase_id == "MOVE":
                break
        self.assertEqual(result.phase_id, "MOVE")
        self.assertGreater(len(c.preflight), 1)
        radii = [np.linalg.norm(p[:2] - anchor[:2]) for p in c.preflight]
        np.testing.assert_allclose(radii, radii[0], atol=1e-8)

    def goal(self):
        return {
            "handle": GraspHandle("cable", 1.0, 0, "connector", 1),
            "fixture_id": "peg",
            "direction": "counterclockwise",
            "target_pose": [0, 0.1, 0.1, 0, 0, 0, 1],
            "max_angle_rad": math.pi / 4,
            "timeout_s": 20,
        }

    def step(self, c, action, n=1):
        for _ in range(n):
            c.time += 0.1
            result = action.tick(c, c.observe(), 0.1)
        return result

    def test_path_direction_and_chord_clearance(self):
        """Keep all straight interpolation segments outside the expanded peg."""
        start = np.array([0.1, 0, 0.1, 0, 0, 0, 1])
        target = np.array([0, 0.1, 0.1, 0, 0, 0, 1])
        for direction, expected in (("counterclockwise", math.pi / 2), ("clockwise", -3 * math.pi / 2)):
            path, sweep = _route_waypoints(start, start[:3], np.zeros(3), 0.018, target, direction, 0.005, math.pi / 4)
            self.assertAlmostEqual(sweep, expected)
            points = [start[:2], *(p[:2] for p in path)]
            self.assertTrue(all(_distance_to_segment(np.zeros(2), a, b) >= 0.023 - 1e-9 for a, b in pairwise(points)))
        path, _ = _route_waypoints(
            start,
            start[:3],
            np.zeros(3),
            0.018,
            target,
            "counterclockwise",
            0.005,
            math.pi / 4,
            tracking_margin=0.005,
        )
        points = [start[:2], *(p[:2] for p in path)]
        self.assertTrue(all(_distance_to_segment(np.zeros(2), a, b) >= 0.028 - 1e-9 for a, b in pairwise(points)))

    def test_approach_can_move_outward_to_allow_tracking_margin(self):
        """Allow a safe endpoint inside the wider planned arc radius."""
        start = np.array([0.025, 0, 0.1, 0, 0, 0, 1])
        target = np.array([0, 0.1, 0.1, 0, 0, 0, 1])
        path, _ = _route_waypoints(
            start,
            start[:3],
            np.zeros(3),
            0.018,
            target,
            "counterclockwise",
            0.005,
            math.pi / 4,
            tracking_margin=0.005,
        )
        self.assertGreater(np.linalg.norm(path[0][:2]), np.linalg.norm(start[:2]))
        self.assertGreaterEqual(_distance_to_segment(np.zeros(2), start[:2], path[0][:2]), 0.023)

    def test_peg_heading_rotates_grasp_and_subdivides_preflight(self):
        """Rotate a held local point around the peg and check short IK segments."""
        start = np.array([0.1, 0, 0.1, 0, 0, 0, 1])
        offset = np.array([0.0, 0.01, 0.0])
        point = start[:3] + offset
        start_angle = math.atan2(point[1], point[0])
        # The target's rotated local offset puts the grasp point on +Y.
        angle = math.pi / 2 - start_angle
        q = np.array([0, 0, math.sin(angle / 2), math.cos(angle / 2)])
        from cable_sim._data_cable_geometry import rotate  # noqa: PLC0415

        target = np.r_[np.array([0, 0.1, 0.1]) - rotate(q, offset), q]
        path, sweep = _route_waypoints(
            start,
            point,
            np.zeros(3),
            0.018,
            target,
            "counterclockwise",
            0.005,
            math.pi / 4,
            tracking_margin=0.005,
            orientation_mode="follow_peg",
        )
        self.assertAlmostEqual(sweep, angle)
        grasp_points = [point, *(pose[:3] + rotate(pose[3:], offset) for pose in path)]
        self.assertTrue(
            all(_distance_to_segment(np.zeros(2), a[:2], b[:2]) >= 0.023 - 1e-9 for a, b in pairwise(grasp_points))
        )
        dense = _preflight_poses(start, path)
        for a, b in pairwise([start, *dense]):
            self.assertLessEqual(np.linalg.norm(a[:3] - b[:3]), 0.008 + 1e-8)
            self.assertLessEqual(2 * np.arccos(np.clip(abs(a[3:] @ b[3:]), 0, 1)), 0.08 + 1e-8)
        np.testing.assert_allclose(dense[-1], target)

    def test_peg_heading_rejects_incompatible_final_orientation(self):
        """Reject a final pose that cannot match the requested heading mode."""
        start = np.array([0.1, 0, 0.1, 0, 0, 0, 1])
        target = np.array([0, 0.1, 0.1, 0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "ROUTE_TARGET_ORIENTATION_MISMATCH"):
            _route_waypoints(
                start,
                start[:3],
                np.zeros(3),
                0.018,
                target,
                "counterclockwise",
                0.005,
                math.pi / 4,
                orientation_mode="follow_peg",
            )

    def test_wide_arc_then_pull_toward_exit(self):
        """Keep a requested wide arc before pulling to the final pose."""
        start = np.array([0.1, 0, 0.1, 0, 0, 0, 1])
        target = np.array([0, 0.2, 0.05, 0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
        path, _ = _route_waypoints(
            start,
            start[:3],
            np.zeros(3),
            0.018,
            target,
            "counterclockwise",
            0.005,
            math.pi / 4,
            route_radius=0.075,
            routing_height=0.12,
            orientation_mode="interpolate",
        )
        for pose in path[:-1]:
            self.assertAlmostEqual(np.linalg.norm(pose[:2]), 0.075)
            self.assertAlmostEqual(pose[2], 0.12)
        np.testing.assert_allclose(path[-1], target)
        with self.assertRaisesRegex(ValueError, "ROUTE_RADIUS_INSIDE_CLEARANCE"):
            _route_waypoints(
                start,
                start[:3],
                np.zeros(3),
                0.018,
                target,
                "counterclockwise",
                0.005,
                math.pi / 4,
                route_radius=0.01,
                orientation_mode="interpolate",
            )

    def test_action_requires_measured_route_and_preserves_grasp(self):
        """Do not treat reaching the final waypoint as routed material."""
        c = _Context()
        action = RouteCable().start(c, self.goal())
        for _ in range(80):
            result = self.step(c, action)
            if result.phase_id == "VERIFY":
                break
        self.assertEqual(result.phase_id, "VERIFY")
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertTrue(c.preflight)
        c.verified = True
        result = self.step(c, action, 4)
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertEqual(result.outcome, SkillOutcome.ROUTED)
        self.assertEqual(result.handle, self.goal()["handle"])
        self.assertTrue(result.metrics["verification"]["passed"])

    def test_slip_and_blocked_motion_fail(self):
        """Stop on sustained grasp loss or a blocked child movement."""
        for slip in (True, False):
            c = _Context()
            action = RouteCable().start(c, self.goal())
            c.valid, c.blocked = not slip, not slip
            result = self.step(c, action, 10)
            self.assertEqual(result.status, SkillStatus.FAILED)
            self.assertIn("SLIP" if slip else "PATH_BLOCKED", result.reason)

    def test_configured_slip_limit_still_checks_contact_and_drift(self):
        """Allow the configured drift while rejecting larger drift and lost contact."""
        for drift, contact, expected in (
            (0.010, True, SkillStatus.RUNNING),
            (0.016, True, SkillStatus.FAILED),
            (0.001, False, SkillStatus.FAILED),
        ):
            c = _Context()
            relative = [0.0, 0.0, 0.0]
            c.measure = lambda *_, context=c, offset=relative: {
                "grasp_valid": context.valid,
                "point_m": context.tcp[:3].tolist(),
                "relative_point_m": offset,
                "material_speed_m_s": 0.0,
            }
            goal = self.goal()
            goal["slip_limit_m"] = 0.015
            action = RouteCable().start(c, goal)
            relative[0] = drift
            c.valid = contact
            result = self.step(c, action, 6)
            self.assertEqual(result.status, expected)
            self.assertGreaterEqual(result.metrics["peak_relative_slip_m"], drift)

    def test_invalid_endpoint_is_rejected_before_motion(self):
        """Reject goals inside the expanded peg before issuing motion."""
        c = _Context()
        goal = self.goal()
        goal["target_pose"] = [0.01, 0, 0.1, 0, 0, 0, 1]
        action = RouteCable().start(c, goal)
        self.assertEqual(action.pending[2], "ROUTE_ENDPOINT_INSIDE_CLEARANCE")
        self.assertFalse(c.preflight)

    def test_unreachable_preflight_stops_before_motion(self):
        """Reject a path when the context cannot find collision-free IK."""
        c = _Context()

        def reject(_handle, _waypoints):
            raise ValueError("ROUTE_IK_OR_COLLISION_BLOCKED")

        c.routing_preflight = reject
        action = RouteCable().start(c, self.goal())
        result = self.step(c, action, 4)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "ROUTE_IK_OR_COLLISION_BLOCKED")
        np.testing.assert_allclose(c.tcp, [0.1, 0, 0.1, 0, 0, 0, 1])

    def test_outer_route_then_pull_is_verified(self):
        """Execute the pull after the outer route and verify the resulting material."""
        c = _Context()
        goal = self.goal()
        goal.update(route_radius_m=0.07, pull_target_pose=[-0.08, 0.1, 0.1, 0, 0, 0, 1])
        action = RouteCable().start(c, goal)
        phases = []
        for _ in range(100):
            result = self.step(c, action)
            phases.append(result.phase_id)
            if result.phase_id == "VERIFY":
                break
        self.assertIn("PULL", phases)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        np.testing.assert_allclose(c.tcp[:3], [-0.08, 0.1, 0.1])
        c.verified = True
        self.assertEqual(self.step(c, action, 4).outcome, SkillOutcome.ROUTED)

    def test_pull_through_peg_is_rejected(self):
        """Reject a pull that would cross the expanded fixture."""
        c = _Context()
        goal = self.goal()
        goal["pull_target_pose"] = [0, -0.1, 0.1, 0, 0, 0, 1]
        action = RouteCable().start(c, goal)
        self.assertEqual(action.pending[2], "PULL_SEGMENT_INTERSECTS_PEG")
        self.assertFalse(c.preflight)

    def test_final_pose_must_remain_in_tolerance(self):
        """Do not accept a route when the measured TCP drifts from its target."""
        c = _Context()
        action = RouteCable().start(c, self.goal())
        for _ in range(80):
            result = self.step(c, action)
            if result.phase_id == "VERIFY":
                break
        c.verified = True
        c.tcp[0] += 0.01
        result = self.step(c, action, 5)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertFalse(result.metrics["verification"]["target_pose_reached"])

    def test_required_contact_is_measured_at_verification(self):
        """Require loaded peg contact when the goal requests it."""
        c = _Context()
        c.verified = True
        contact = {"present": False}
        c.routing_feedback = lambda *_: {"passed": True, "peg_contact": contact["present"]}
        goal = self.goal()
        goal["require_peg_contact"] = True
        action = RouteCable().start(c, goal)
        for _ in range(80):
            result = self.step(c, action)
            if result.phase_id == "VERIFY":
                break
        result = self.step(c, action, 4)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertFalse(result.metrics["verification"]["required_contact_present"])
        contact["present"] = True
        self.assertEqual(self.step(c, action, 4).outcome, SkillOutcome.ROUTED)

    def test_preseat_requires_measured_y_and_local_budget(self):
        """Require measured handoff readiness in addition to a routed peg."""
        c = _Context()
        c.verified = True
        c.routing_feedback = lambda *_: {"passed": True, "peg_contact": True}
        c.routing_preseat_peg_feedback = lambda *_: {"passed": True, "peg_contact": True}
        c.routing_preseat_safety = lambda *_: {"passed": True}
        c.routing_peg_contact_regions = lambda *_: {"base_edge_load_N": 0.0, "edge_max_tangential_speed_m_s": 0.0}
        ready = {"passed": False}
        c.routing_preseat_feedback = lambda *_: ready.copy()
        goal = self.goal()
        goal.update(y_fixture_id="Y1", require_peg_contact=True)

        def install_plan(action, _context):
            action.preseat_plan = {"y_fixture_id": "Y1"}

        with patch.object(RouteCable, "_plan_y_preseat", install_plan):
            action = RouteCable().start(c, goal)
        for _ in range(80):
            result = self.step(c, action)
            if result.phase_id == "VERIFY":
                break
        result = self.step(c, action, 4)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        ready["passed"] = True
        self.assertEqual(self.step(c, action, 4).outcome, SkillOutcome.READY_FOR_SEAT)

    def test_route_can_defer_y_alignment_to_helper(self):
        """A routed peg may hand off for helper adjustment without claiming seat readiness."""
        c = _Context()
        c.verified = True
        c.routing_preseat_peg_feedback = lambda *_: {"passed": True, "peg_contact": True}
        c.routing_preseat_safety = lambda *_: {"passed": True}
        c.routing_peg_contact_regions = lambda *_: {"base_edge_load_N": 0.0, "edge_max_tangential_speed_m_s": 0.0}
        c.routing_preseat_feedback = lambda *_: {"passed": False}
        goal = self.goal()
        goal.update(y_fixture_id="Y1", require_peg_contact=True, allow_helper_adjustment=True)

        def install_plan(action, _context):
            action.preseat_plan = {"y_fixture_id": "Y1"}

        with patch.object(RouteCable, "_plan_y_preseat", install_plan):
            action = RouteCable().start(c, goal)
        for _ in range(80):
            result = self.step(c, action)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertEqual(result.outcome, SkillOutcome.ROUTED)
        self.assertFalse(result.metrics["preseat_verification"]["passed"])

    def test_preseat_aborts_when_anchor_or_strain_is_unsafe(self):
        """Stop a pre-seat route when its live safety check fails."""
        c = _Context()
        c.routing_preseat_safety = lambda *_: {"passed": False}
        c.routing_peg_contact_regions = lambda *_: {"base_edge_load_N": 0.0, "edge_max_tangential_speed_m_s": 0.0}
        c.routing_feedback = lambda *_: {"passed": False, "peg_contact": False}
        c.routing_preseat_peg_feedback = lambda *_: {"passed": False, "peg_contact": False}
        goal = self.goal()
        goal.update(y_fixture_id="Y1", require_peg_contact=True)

        def install_plan(action, _context):
            action.preseat_plan = {"y_fixture_id": "Y1"}

        with patch.object(RouteCable, "_plan_y_preseat", install_plan):
            action = RouteCable().start(c, goal)
        result = self.step(c, action, 8)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "PRESEAT_SAFETY_LIMIT")

    def test_preseat_detects_loaded_base_edge_sticking(self):
        """Reject sustained edge loading without tangential sliding during movement."""
        c = _Context()
        c.routing_preseat_safety = lambda *_: {"passed": True}
        c.routing_preseat_peg_feedback = lambda *_: {"passed": False, "peg_contact": True}
        c.routing_peg_contact_regions = lambda *_: {"base_edge_load_N": 1.0, "edge_max_tangential_speed_m_s": 0.0}
        observe = c.observe
        c.observe = lambda: {**observe(), "arm_speed_m_s": [0.01]}
        goal = self.goal()
        goal.update(y_fixture_id="Y1", require_peg_contact=True)

        def install_plan(action, _context):
            action.preseat_plan = {"y_fixture_id": "Y1"}

        with patch.object(RouteCable, "_plan_y_preseat", install_plan):
            action = RouteCable().start(c, goal)
        result = self.step(c, action, 12)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "PEG_BASE_EDGE_SNAGGED")

    def test_preseat_can_report_edge_sticking_without_stopping(self):
        """Surface a suspected edge snag without interrupting the commanded route."""
        c = _Context()
        c.routing_preseat_safety = lambda *_: {"passed": True}
        c.routing_preseat_feedback = lambda *_: {"passed": False}
        c.routing_preseat_peg_feedback = lambda *_: {"passed": False, "peg_contact": True}
        c.routing_peg_contact_regions = lambda *_: {"base_edge_load_N": 1.0, "edge_max_tangential_speed_m_s": 0.0}
        observe = c.observe
        c.observe = lambda: {**observe(), "arm_speed_m_s": [0.01]}
        goal = self.goal()
        goal.update(y_fixture_id="Y1", require_peg_contact=True, edge_warning_only=True)

        def install_plan(action, _context):
            action.preseat_plan = {"y_fixture_id": "Y1"}

        with patch.object(RouteCable, "_plan_y_preseat", install_plan):
            action = RouteCable().start(c, goal)
        result = self.step(c, action, 12)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertTrue(result.metrics["base_edge_unresolved"])

    def test_harness_winding_allows_base_height(self):
        """Count winding below the old height window when inside the peg range."""
        angles = np.linspace(0, -1.5 * math.pi, 17)
        points = np.c_[0.018 * np.cos(angles), 0.018 * np.sin(angles), np.full(len(angles), 0.006)]
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        tangents = delta / lengths[:, None]
        axis = np.cross(np.tile([0, 0, 1], (len(tangents), 1)), tangents)
        quat = np.c_[axis, 1 + tangents[:, 2]]
        quat /= np.linalg.norm(quat, axis=1)[:, None]
        poses = np.c_[(points[:-1] + points[1:]) / 2, quat]
        c = ZHarnessSkillContext.__new__(ZHarnessSkillContext)
        c.experiment = SimpleNamespace(asset=SimpleNamespace(
            state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: poses)),
            rod_bodies=list(range(len(poses))), lengths=lengths,
        ))
        c.routing_geometry = lambda *_: {"center_m": [0, 0, 0], "peg_radius_m": 0.015,
                                         "cable_radius_m": 0.003, "wrap_height_m": 0.025}
        h = GraspHandle("cable", 1.0, 0, "connector", 1)
        self.assertFalse(c.routing_feedback(h, "peg", {}, "clockwise", math.pi)["passed"])
        self.assertTrue(c.routing_feedback(h, "peg", {}, "clockwise", math.pi,
                                           height_range_m=(0, 0.06))["passed"])

    def test_failed_material_verification_has_bounded_timeout(self):
        """Stop when the cable does not satisfy the route condition after motion."""
        c = _Context()
        goal = self.goal()
        goal["verify_timeout_s"] = 0.5
        action = RouteCable().start(c, goal)
        for _ in range(100):
            result = self.step(c, action)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "ROUTE_VERIFICATION_FAILED")

    def test_cancel_cleans_up_without_releasing(self):
        """Cancel the child and preserve the holding command."""
        c = _Context()
        action = RouteCable().start(c, self.goal())
        action.cancel(c, "CANCELLED_BY_TEST")
        result = self.step(c, action, 8)
        self.assertEqual(result.status, SkillStatus.CANCELLED)
        self.assertEqual(result.handle, self.goal()["handle"])

    def test_material_verification_checks_direction_and_continuity(self):
        """Reject reversed winding and a broken cable branch."""
        angles = np.linspace(0, math.pi, 9)
        points = np.c_[0.018 * np.cos(angles), 0.018 * np.sin(angles), np.full(9, 0.025)]
        segments = np.stack((points[:-1], points[1:]), axis=1)
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        c.runtime = SimpleNamespace(cell_segments=lambda _index: segments)
        c._wire = lambda _handle: 0
        c.routing_geometry = lambda *_args: {
            "center_m": [0, 0, 0],
            "peg_radius_m": 0.015,
            "cable_radius_m": 0.003,
            "wrap_height_m": 0.025,
        }
        handle = self.goal()["handle"]

        def check(direction):
            return c.routing_feedback(handle, "peg", {}, direction, math.pi / 2)

        self.assertTrue(check("counterclockwise")["passed"])
        self.assertFalse(check("clockwise")["passed"])
        segments[3, 1, 0] += 0.01
        self.assertFalse(check("counterclockwise")["passed"])

    def test_preflight_requires_matching_collision_guard(self):
        """Refuse a guard that does not cover the live routing bench."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        c.runtime = SimpleNamespace(bench=object())
        c.guard = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "ROUTING_COLLISION_GUARD_REQUIRED"):
            c.routing_preflight(self.goal()["handle"], [])

    def test_harness_move_retains_closed_finger_targets(self):
        """Keep the commanded grasp while seeding the servo from measured joints."""
        c = ZHarnessSkillContext.__new__(ZHarnessSkillContext)
        arms = SimpleNamespace(
            measure=lambda _state: None,
            measured_q=SimpleNamespace(numpy=lambda: np.r_[np.zeros(16), [0.006, 0.006]]),
            coordinates=np.arange(18),
            arms=[object(), object()],
            tcp=lambda *_: np.array([0, 0, 1, 0, 0, 0, 1]),
            targets=[np.zeros(9), np.r_[np.zeros(7), [0.0007, 0.0007]]],
        )
        arms.command = lambda *_args, **_kwargs: None
        c.experiment = SimpleNamespace(arms=arms, asset=SimpleNamespace(state=object()))
        c._skill_owner = RouteCable()
        c._skill_owner.waypoint_tolerance = 0.01
        c._skill_owner.target = np.array([0, 0, 1, 0, 0, 0, 1])
        c.routing_servo = SimpleNamespace(interval_clearance=lambda *_args: (0.0, None), clearance_limit=0.00018)
        command = {"joint_targets": [[0] * 9, [0] * 7 + [0.0007, 0.0007]]}
        c.hold_command = lambda: command
        c._set_targets = lambda _command: None
        with patch("cable_sim.examples.cable._physical_workcell.set_joints"):
            c.move(command, 1, np.array([0, 0, 1, 0, 0, 0, 1]), 1 / 60)
        self.assertEqual(command["joint_targets"][1][-2:], [0.0007, 0.0007])
        waypoint = np.array([0, 0.007, 1, 0, 0, 0, 1])
        c._skill_owner.target = np.array([0, 0.01, 1, 0, 0, 0, 1])
        with patch("cable_sim.examples.cable._physical_workcell.set_joints"):
            intermediate = c.move(command, 1, waypoint, 1 / 60)
            c._skill_owner.target = waypoint
            final = c.move(command, 1, waypoint, 1 / 60)
        self.assertTrue(intermediate["arrived"])
        self.assertFalse(final["arrived"])
        c._observation = {"gripper_material_force_N": [[0, 0, 0], [1, 2, 3]]}
        c.experiment.config = {}
        command["load_compensation_N"] = [[0.5, 0, 0], [0, 0, 0]]
        with patch("cable_sim.examples.cable._physical_workcell.set_joints"):
            c.move(command, 1, waypoint, 1 / 60)
        np.testing.assert_allclose(command["load_compensation_N"], [[0.5, 0, 0], [0.16, 0.32, 0.48]])

    def test_harness_guard_includes_fixture_and_excludes_held_material(self):
        """Check robot-fixture contact while leaving cable contact to dynamics."""

        class Array:
            def __init__(self, value):
                self.value = np.asarray(value)

            def numpy(self):
                return self.value.copy()

            def assign(self, value):
                self.value = np.asarray(value).copy()

        state = SimpleNamespace(body_q=Array([[0, 0, 0, 0, 0, 0, 1]] * 3))
        arm0 = SimpleNamespace(bodies=[0], _poses=np.array([[0, 0, 0, 0, 0, 0, 1]]))
        arm1 = SimpleNamespace(bodies=[1], _poses=np.array([[0, 0, 0, 0, 0, 0, 1]]))
        c = HarnessRouteGuard.__new__(HarnessRouteGuard)
        c.experiment = SimpleNamespace(asset=SimpleNamespace(state=state), arms=SimpleNamespace(arms=[arm0, arm1]))
        c.model = SimpleNamespace(shape_label=["arm", "peg", "cable"], bvh_build_shapes=lambda _state: None)
        c.state = SimpleNamespace(body_q=Array(state.body_q.numpy()))
        c.pipeline = SimpleNamespace(collide=lambda *_args: None)
        c.shape_body = np.array([0, -1, 2])
        c.owners = np.array([0, 1, -2])
        c.contacts = SimpleNamespace(
            rigid_contact_count=Array([2]),
            rigid_contact_max=10,
            rigid_contact_shape0=Array([0, 0]),
            rigid_contact_shape1=Array([1, 2]),
            rigid_contact_point0=Array([[0, 0, 0], [0, 0, 0]]),
            rigid_contact_point1=Array([[-0.001, 0, 0], [-0.02, 0, 0]]),
            rigid_contact_normal=Array([[1, 0, 0], [1, 0, 0]]),
            rigid_contact_margin0=Array([0.0, 0.0]),
            rigid_contact_margin1=Array([0.0, 0.0]),
        )
        depth, pair = c.penetration()
        self.assertAlmostEqual(depth, 0.001)
        self.assertEqual(pair, ("arm", "peg"))
        c.preview_pair_tolerances = {frozenset(("arm", "peg")): 0.0011}
        self.assertEqual(c.penetration(), (0.0, None))
        c.model.shape_label.append("other_fixture")
        c.shape_body = np.array([0, -1, 2, -1])
        c.contacts.rigid_contact_count = Array([3])
        c.contacts.rigid_contact_shape0 = Array([0, 0, 0])
        c.contacts.rigid_contact_shape1 = Array([1, 2, 3])
        c.contacts.rigid_contact_point0 = Array([[0, 0, 0]] * 3)
        c.contacts.rigid_contact_point1 = Array([[-0.001, 0, 0], [-0.02, 0, 0], [-0.0005, 0, 0]])
        c.contacts.rigid_contact_normal = Array([[1, 0, 0]] * 3)
        c.contacts.rigid_contact_margin0 = Array([0.0] * 3)
        c.contacts.rigid_contact_margin1 = Array([0.0] * 3)
        depth, pair = c.penetration()
        self.assertAlmostEqual(depth, 0.0005)
        self.assertEqual(pair, ("arm", "other_fixture"))


if __name__ == "__main__":
    unittest.main()
