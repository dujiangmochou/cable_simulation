# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise permission boundaries, retained channels and material identity."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cable_sim._episode_runtime import TaskMonitor
from cable_sim.skills import (
    CableSkill,
    CutCable,
    GraspCable,
    GraspHandle,
    MoveTo,
    PullCable,
    ReleaseCable,
    SkillOutcome,
    SkillStatus,
)
from cable_sim.skills._context import EpisodeSkillContext
from cable_sim.skills._harness import ZHarnessSkillContext


class _ClockContext:
    time = 0.0

    def hold_command(self):
        return {"joint_targets": [[0.1] * 9, [0.2] * 7], "blade_angle_rad": 0.8}

    def observe(self):
        return {"time_s": self.time, "tcp": [[0, 0, 1, 0, 0, 0, 1]] * 2, "arm_speed_m_s": [0, 0]}

    def resolve_motion(self, goal):
        return goal["target_pose"]

    def move(self, cmd, arm, target, dt, **kwargs):
        cmd["joint_targets"][arm] = [0.11] * 9
        return {"arrived": False, "blocked": False}

    def measure(self, handle, observation):
        return {"point_m": [0, 0, 1], "grasp_valid": True, "free": True, "pile_lift_m": 0.0}


class TestCableSkills(unittest.TestCase):
    def _obstructed_grasp(self):
        c = _ClockContext()
        feedback = {"point_m": [0, 0, 1], "pad_count": 0, "unintended_material_pad_loads_N": [1.0, 0]}
        c.measure = lambda *_args: feedback
        c.grasp_goal = lambda _goal: GraspHandle("wire", 0.1, 0)
        c.grasp_plan = lambda _handle: {
            "pose": np.array([0, 0, 1, 0, 0, 0, 1.0]),
            "point_m": np.array([0, 0, 1.0]),
            "open_m": 0.035,
            "closed_m": 0.002,
            "clearance_m": 0.035,
            "minimum_tcp_z": 0.0,
        }
        return c, feedback, GraspCable().start(c, {})

    def test_grasp_stops_sustained_contact_with_other_material(self):
        """Stop an obstructed pickup before continuing to press until timeout."""
        c, _feedback, action = self._obstructed_grasp()
        for frame in range(13):
            c.time = frame / 60
            action.tick(c, c.observe(), 1 / 60)
            if action.pending is not None:
                break
        self.assertIsNotNone(action.pending)
        self.assertEqual(action.pending[2], "UNINTENDED_MATERIAL_CONTACT")

    def test_empty_grasp_cleanup_waits_for_other_material_to_unload(self):
        """Require all material to clear the open pads before ending cleanup."""
        c, feedback, action = self._obstructed_grasp()
        observe = c.observe
        c.observe = lambda: {**observe(), "openings_m": [0.035, None]}
        c.move = lambda *_args, **_kwargs: {"arrived": True, "blocked": False}
        action.fail(c, "UNINTENDED_MATERIAL_CONTACT")
        for frame in range(1, 13):
            c.time = frame / 60
            action.tick(c, c.observe(), 1 / 60)
        self.assertIsNone(action.terminal)
        feedback["unintended_material_pad_loads_N"] = [0, 0]
        for frame in range(13, 26):
            c.time = frame / 60
            action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(action.terminal[0], SkillStatus.FAILED)
        self.assertEqual(action.terminal[2], "UNINTENDED_MATERIAL_CONTACT")

    def test_release_resolves_joint_retreat_for_the_held_arm(self):
        """Pass the handle's arm when resolving a basket retreat target."""
        c = _ClockContext()
        c.release_region = lambda *_args, **_kwargs: np.array([[-1, -1, 0], [1, 1, 2]])
        c.inside = lambda *_args: True
        c.resolve_motion = Mock(return_value={"arm_joint_target": [0.1] * 7})
        action = ReleaseCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0.1, "arm": 1},
                "retreat_arm_joint_target": [0.1] * 7,
                "retreat_joint_path": [[0.1] * 7 + [0.035, 0.035]],
            },
        )
        c.resolve_motion.assert_called_once_with({"arm": 1, "arm_joint_target": [0.1] * 7})
        self.assertEqual(action.retreat_joints, {"joint_target": [0.1] * 7 + [0.035, 0.035]})

    def test_grip_contamination_is_not_reported_as_slip(self):
        """Preserve the measured reason when a held-material guard fails."""

        class Probe(CableSkill):
            def _start(self, c):
                self.handle = GraspHandle("wire", 0.1, 0)

            def _tick(self, c, o, dt, cmd):
                self.held(c, o, dt)

        c = _ClockContext()
        c.measure = lambda *_: {"grasp_valid": False, "grasp_invalid_reason": "UNINTENDED_MATERIAL_GRIP"}
        action = Probe().start(c, {})
        for frame in range(12):
            c.time = frame / 60
            action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(action.pending[2], "UNINTENDED_MATERIAL_GRIP")

    def test_pull_finishes_partial_displacement_within_servo_resolution(self):
        """Avoid endless submillimetre replans without claiming separation."""
        c = _ClockContext()
        point = np.zeros(3)
        c.observe = lambda: {"time_s": c.time, "tcp": [[0, 0, 0.9, 1, 0, 0, 0]] * 2}
        c.measure = lambda *_: {
            "free": False,
            "grasp_valid": True,
            "relative_point_m": [0, 0, 0],
            "point_m": point.tolist(),
            "pile_lift_m": 0,
        }
        c.load = lambda *_: 0
        action = PullCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0},
                "direction": [0, 0, 1],
                "distance_m": 0.08,
            },
        )
        point[2] = 0.0795
        c.time = 1 / 60
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.outcome, SkillOutcome.EXPOSED)
        self.assertAlmostEqual(result.metrics["extracted_m"], 0.0795)
        self.assertNotEqual(result.outcome, SkillOutcome.FREE)

    def test_coarse_cut_alignment_uses_checked_insertion_refinement(self):
        """Avoid unchecked local IK correction near the recorded self contact."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(
            record=SimpleNamespace(data={"task": {"cut_budget": 4}, "removal_installation": {"version": 1}})
        )
        c.measure = lambda *_: {"free": False, "grasp_valid": True}
        c.cut_site = lambda *_: 0.0625
        c.connection_severed = lambda *_: False
        c.cut_witness = lambda *_, **__: {"position_error_m": 0.005, "orientation_error_rad": 0.02}
        c.prepare_cut_insertion = lambda *_: {"duration": 1.0, "elapsed": 0.0}
        c.move = lambda *_args, **_kwargs: self.fail("Coarse alignment must follow a checked joint path")
        action = CutCable().start(c, {"handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0}})
        action.phase = "ALIGN_CUT"
        action.insertion = {"duration": 1.0, "elapsed": 1.0}
        c.time = 1 / 60
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(action.phase, "INSERT_CUT")
        self.assertEqual(action.insertion_replans, 1)
        self.assertEqual(len(action.insertion_history), 2)
        self.assertNotIn("cut_request", result.command)

    def test_fixed_cut_prior_stops_after_one_failed_candidate(self):
        """Formal execution must not expand a fixed recipe into trial motions."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
        c.measure = lambda *_: {"free": False, "grasp_valid": True}
        c.cut_site = lambda *_: 0.0625
        c.connection_severed = lambda *_: False
        c.last_cut_plan = {}
        calls = []

        def plan_cut(*args, **kwargs):
            calls.append((args, kwargs))
            return None

        c.plan_cut = plan_cut
        prior = {"cable_id": "wire", "material_s_m": 0.0625}
        action = CutCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0},
                "planning_priors_by_cable": {"wire": prior},
            },
        )
        action.phase = "PLAN_CUT"
        c.time = 1 / 60
        action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["prior"], prior)
        self.assertEqual(action.phase, "CLEANUP")
        self.assertEqual(action.roll_index, 1)

    def test_closing_blades_keep_nonlocal_cells_in_collision_preview(self):
        """The selected cable's far end is an obstacle, like every other cable."""
        cells = [
            SimpleNamespace(body=10, lo=0.0, hi=0.0625),
            SimpleNamespace(body=11, lo=0.0625, hi=0.125),
            SimpleNamespace(body=12, lo=0.125, hi=0.1875),
        ]
        for depth in (0.0, 0.005):
            with self.subTest(nonlocal_penetration_m=depth):
                c = EpisodeSkillContext.__new__(EpisodeSkillContext)
                c.runtime = SimpleNamespace(
                    controllers=[SimpleNamespace(topology=SimpleNamespace(cells=cells))],
                    views=[SimpleNamespace(radius_at=lambda _: [0.003])],
                    tool=SimpleNamespace(blade_shapes=(104, 105)),
                )
                c._wire = lambda _: 0
                c.cut_pose = lambda *_: [0, 0, 1, 0, 0, 0, 1]
                c.servo = SimpleNamespace(clearance_limit=0.00018)
                queries = []

                def penetration(_queries=queries, _depth=depth, **kwargs):
                    _queries.append(kwargs)
                    return _depth, ("wire_003/far_end", "blade")

                c.material_probe = SimpleNamespace(penetration=penetration)
                preview = c.cut_blade_material_sweep(None, 0.0625)
                self.assertEqual(preview["clear"], depth == 0)
                self.assertTrue(queries)
                for query in queries:
                    self.assertEqual(set(query["ignored_material_bodies"]), {10, 11})
                    self.assertNotIn(12, query["ignored_material_bodies"])
                    self.assertEqual(query["moving_shapes"], (104, 105))
                self.assertGreater(queries[0]["tool_angle"], queries[-1]["tool_angle"])

    def test_precontact_drift_opens_before_bounded_realignment(self):
        """Retry alignment with open blades, without relaxing the cut witness."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
        c.observe = lambda: {
            "time_s": c.time,
            "tcp": [[0, 0, 1, 0, 0, 0, 1]] * 2,
            "blade_angle_rad": 0.32,
            "arm_speed_m_s": [0, 0],
        }
        c.measure = lambda *_: {"free": False, "grasp_valid": True, "relative_point_m": [0, 0, 0]}
        c.cut_site = lambda *_: 0.0625
        c.connection_severed = lambda *_: False
        c.check_cut_permission = lambda *_: None
        c.cut_pose = lambda *_: [0, 0, 1, 0, 0, 0, 1]
        c.cut_witness = lambda *_, **__: {
            "valid": False,
            "position_error_m": 0.0025,
            "orientation_error_rad": 0.028,
            "contact_angle_rad": 0.098,
        }
        action = CutCable().start(
            c, {"handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0}, "track_during_closure": True}
        )
        for frame in range(1, 4):
            action.phase = "CLOSE_VERIFY"
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
            self.assertNotIn("cut_request", result.command)
            self.assertEqual(result.command["blade_angle_rad"], 0.8)
            self.assertEqual(action.phase, "ALIGN_CUT" if frame < 3 else "RETRACT")

    def test_closure_tracking_keeps_live_guard_and_commit_witness(self):
        """Track a moving cut frame without bypassing blockage or the witness."""
        for blocked in (False, True):
            c = _ClockContext()
            c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
            c.measure = lambda *_: {"free": False, "grasp_valid": True, "relative_point_m": [0, 0, 0]}
            c.cut_site = lambda *_: 0.0625
            c.connection_severed = lambda *_: False
            c.check_cut_permission = lambda *_: None
            c.cut_pose = lambda *_: [0, 0, 1, 0, 0, 0, 1]
            c.cut_witness = lambda *_, **__: {"valid": False, "position_error_m": 0.001, "orientation_error_rad": 0.01}
            moves = []

            def move(*args, _moves=moves, _blocked=blocked, **kwargs):
                _moves.append((args, kwargs))
                return {"blocked": _blocked}

            c.move = move
            action = CutCable().start(
                c, {"handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0}, "track_during_closure": True}
            )
            action.phase = "CLOSE_VERIFY"
            c.time = 1 / 60
            result = action.tick(c, c.observe(), 1 / 60)
            self.assertEqual(len(moves), 1)
            self.assertNotIn("cut_request", result.command)
            if blocked:
                self.assertEqual(action.phase, "RETRACT")
                self.assertEqual(result.command["blade_angle_rad"], 0.8)

    def test_stationary_tcp_is_not_rejected_for_rotating_link_com_motion(self):
        """Use velocity at the tool, while retaining the moving COM diagnostic."""
        poses = np.tile([0, 0, 1, 0, 0, 0, 1.0], (2, 1))
        velocities = np.tile([-0.1, 0, 0, 0, 1.0, 0], (2, 1))

        def array(values):
            return SimpleNamespace(numpy=lambda: values)

        arms = [
            SimpleNamespace(bodies=[i], link=0, offset=np.array([0, 0, 0.1]), gripper=False, q=np.zeros(7))
            for i in range(2)
        ]
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        c._step_count = 0
        c.runtime = SimpleNamespace(
            time=0.0,
            asset=SimpleNamespace(
                state=SimpleNamespace(body_q=array(poses), body_qd=array(velocities)),
                model=SimpleNamespace(body_com=array(np.zeros((2, 3)))),
            ),
            robots=SimpleNamespace(arms=arms, measure=lambda *_: None, tcp_actual=lambda *_: poses[0]),
            tool=None,
            monitor=SimpleNamespace(cut_count=0),
        )
        observation = c.observe()
        np.testing.assert_allclose(observation["arm_speed_m_s"], [0, 0], atol=1e-9)
        np.testing.assert_allclose(observation["arm_link_com_speed_m_s"], [0.1, 0.1])

    def test_cut_preparation_checks_the_section_without_ignoring_local_motion(self):
        """Distant vibration cannot mask a still or moving planned cut section."""
        for section_speed, expected in ((0.002, "PLAN_CUT"), (0.02, "PREPARE")):
            with self.subTest(section_speed=section_speed):
                c = _ClockContext()
                c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
                c.measure = lambda *_: {
                    "free": False,
                    "grasp_valid": True,
                    "relative_point_m": [0, 0, 0],
                    "material_speed_m_s": 0.03,
                }
                c.cut_site = lambda *_: 0.0625
                c.connection_severed = lambda *_: False
                c.check_cut_permission = lambda *_: None
                c.cut_preparation_speed = lambda *_, speed=section_speed: speed
                action = CutCable().start(
                    c,
                    {"handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0}},
                )
                for frame in range(1, 13):
                    c.time = frame / 60
                    result = action.tick(c, c.observe(), 1 / 60)
                    self.assertNotIn("cut_request", result.command)
                    if action.phase == "PLAN_CUT":
                        break
                self.assertEqual(action.phase, expected)

    def test_cut_replans_a_moved_section_without_closing(self):
        """Bound live insertion retries and retain every checked withdrawal leg."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
        c.observe = lambda: {"time_s": c.time, "tcp": [[0, 0, 0.9, 1, 0, 0, 0]] * 2, "arm_speed_m_s": [0, 0]}
        c.measure = lambda *_: {
            "free": False,
            "grasp_valid": True,
            "relative_point_m": [0, 0, 0],
            "point_m": [0, 0, 0.9],
            "material_speed_m_s": 0.001,
        }
        c.cut_site = lambda *_: 0.0625
        c.connection_severed = lambda *_: False
        c.follow_cut_insertion = lambda *_: {"blocked": False, "plan_complete": True}
        c.cut_witness = lambda *_args, **_kwargs: {"position_error_m": 0.012, "orientation_error_rad": 0.09}
        c.prepare_cut_insertion = lambda *_: {"duration": 1.0, "elapsed": 0.0}
        action = CutCable().start(
            c, {"handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0}}
        )
        action.phase, action.insertion = "INSERT_CUT", {"duration": 1.0, "elapsed": 1.0}
        original = action.insertion
        for frame in range(1, 4):
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
            self.assertNotIn("cut_request", result.command)
        self.assertEqual(action.insertion_replans, 2)
        self.assertEqual(len(action.insertion_history), 3)
        self.assertIs(action.insertion_history[0], original)
        self.assertEqual(action.phase, "RETRACT")
        self.assertEqual(action.pending[2], "CUT_INSERTION_TARGET_MOVED")

    def test_cut_uses_feedback_to_capture_a_nearby_section(self):
        """Allow bounded live alignment while retaining the final cut witness."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(
            record=SimpleNamespace(data={"task": {"cut_budget": 4}, "removal_installation": {"enabled": True}})
        )
        c.observe = lambda: {
            "time_s": c.time,
            "tcp": [[0, 0, 0.9, 1, 0, 0, 0]] * 2,
            "arm_speed_m_s": [0, 0],
            "blade_angle_rad": 0.8,
        }
        c.measure = lambda *_: {
            "free": False,
            "grasp_valid": True,
            "relative_point_m": [0, 0, 0],
            "point_m": [0, 0, 0.9],
            "material_speed_m_s": 0.001,
        }
        c.cut_site = lambda *_: 0.125
        c.connection_severed = lambda *_: False
        c.follow_cut_insertion = lambda *_: {"blocked": False, "plan_complete": True}
        c.cut_witness = lambda *_args, **_kwargs: {
            "valid": False,
            "position_error_m": 0.005,
            "orientation_error_rad": 0.003,
        }
        c.cut_pose = lambda *_: [0, 0, 0.9, 1, 0, 0, 0]
        c.move = Mock(return_value={"blocked": False, "arrived": False})
        c.prepare_cut_insertion = Mock(side_effect=AssertionError("Unexpected reinsertion"))
        action = CutCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0},
                "alignment_capture_distance_m": 0.008,
            },
        )
        action.phase, action.insertion = "INSERT_CUT", {"duration": 1.0, "elapsed": 1.0}
        for frame in range(1, 4):
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
            self.assertNotIn("cut_request", result.command)
            self.assertEqual(result.command["blade_angle_rad"], 0.8)
        self.assertEqual(action.phase, "ALIGN_CUT")
        self.assertEqual(c.move.call_count, 2)
        c.prepare_cut_insertion.assert_not_called()

    def test_cut_replays_presentation_waypoints_before_planning(self):
        """Replay the successful physical preparation without restarting the action."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
        c.observe = lambda: {"time_s": c.time, "tcp": [[0, 0, 0.9, 1, 0, 0, 0]] * 2, "arm_speed_m_s": [0, 0]}
        c.measure = lambda *_: {
            "free": False,
            "grasp_valid": True,
            "relative_point_m": [0, 0, 0],
            "point_m": [0, 0, 0.9],
            "material_speed_m_s": 0,
        }
        c.cut_site = lambda *_: 0.125
        c.reachable = lambda *_: True
        c.connection_severed = lambda *_: False
        c.check_cut_permission = lambda *_: None
        c.load = lambda *_: 0
        c.move = Mock(return_value={"position_error_m": 0, "orientation_error_rad": 0, "blocked": False})
        action = CutCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0},
                "presentation_waypoints_m": [[0, -0.28, 0.94]],
                "presentation_position_m": [0, -0.18, 1.08],
            },
        )
        for frame in range(1, 200):
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
            self.assertNotIn("cut_request", result.command)
            if action.phase == "PLAN_CUT":
                break
        self.assertEqual(action.phase, "PLAN_CUT")
        targets = [call.args[2][:3].tolist() for call in c.move.call_args_list]
        self.assertEqual(targets[0], [0, -0.28, 0.94])
        self.assertEqual(targets[-1], [0, -0.18, 1.08])
        self.assertEqual(action.presentation_index, 1)
        self.assertEqual(len(action.metrics["presentation_waypoint_history"]), 1)

    def test_cut_presentation_stops_at_load_before_planning(self):
        """Hold the actual pose at the load cap without issuing a cut request."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 4}}))
        c.observe = lambda: {"time_s": c.time, "tcp": [[0, 0, 0.9, 1, 0, 0, 0]] * 2, "arm_speed_m_s": [0, 0]}
        c.measure = lambda *_: {
            "free": False,
            "grasp_valid": True,
            "relative_point_m": [0, 0, 0],
            "point_m": [0, 0, 0.9],
            "material_speed_m_s": 0.001,
        }
        c.cut_site = lambda *_: 0.0625
        c.reachable = lambda *_: True
        c.connection_severed = lambda *_: False
        c.check_cut_permission = lambda *_: None
        c.load = lambda *_: 3.1
        c.move = lambda *_args, **_kwargs: self.fail("Load-limited preparation must hold")
        action = CutCable().start(
            c,
            {
                "handle": {"cable_id": "wire", "material_s_m": 0, "arm": 0, "mode": "connector", "end": 0},
                "material_s_m": 0.0625,
                "presentation_position_m": [0, -0.3, 0.95],
            },
        )
        c.time = 1 / 60
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertTrue(action.presentation_complete)
        self.assertNotIn("cut_request", result.command)
        self.assertIn("LOAD_LIMIT", result.metrics["presentation_stop_reason"])

    def test_repeated_cancel_cannot_extend_cleanup_deadline(self):
        """Bound cleanup even when the caller repeats cancellation every tick."""
        c = _ClockContext()
        c.observe = lambda: {"time_s": c.time, "arm_speed_m_s": [0.1, 0.1]}
        action = MoveTo().start(c, {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]})
        for frame in range(140):
            c.time = frame / 60
            action.cancel(c, "first" if frame == 0 else "repeated")
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "CLEANUP_FAILED:first")

    def test_repeated_tick_does_not_manufacture_stability(self):
        """Require advancing simulation observations for a stable arrival gate."""
        c = _ClockContext()
        c.move = lambda *_args, **_kwargs: {"arrived": True, "blocked": False}
        action = MoveTo().start(c, {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]})
        for _ in range(30):
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertEqual(action.stable, 0.0)
        for frame in range(1, 12):
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.DONE)

    def test_context_rejects_competing_actions_and_allows_terminal_handoff(self):
        """Give a context one root action while allowing a completed handoff."""
        c = _ClockContext()
        goal = {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]}
        action = MoveTo().start(c, goal)
        with self.assertRaisesRegex(RuntimeError, "ACTION_ALREADY_RUNNING"):
            action.start(c, goal)
        with self.assertRaisesRegex(RuntimeError, "CONTEXT_ACTION_RUNNING"):
            MoveTo().start(c, goal)
        action.cancel(c, "handoff")
        for frame in range(12):
            c.time = frame / 60
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.CANCELLED)
        next_action = MoveTo().start(c, goal)
        action.cancel(c, "too late")
        self.assertEqual(action.tick(c, c.observe(), 1 / 60).reason, "handoff")
        self.assertTrue(next_action.active)

    def test_restart_clears_per_run_cleanup_state(self):
        """Discard a previous run's withdrawal target before reusing an action."""
        c = _ClockContext()
        goal = {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]}
        action = MoveTo().start(c, goal)
        previous_id = action.instance_id
        action.cleanup_target = [5, 5, 5]
        action.finish(SkillStatus.DONE, SkillOutcome.REACHED)
        action.start(c, goal)
        self.assertNotEqual(action.instance_id, previous_id)
        self.assertFalse(hasattr(action, "cleanup_target"))

    def test_release_cancel_is_idempotent_through_physical_cleanup_phases(self):
        """Finish opening and withdrawal despite repeated cancellation requests."""
        c = _ClockContext()
        c.release_region = lambda *_args, **_kwargs: [[-1, -1, 0], [1, 1, 2]]
        c.inside = c.supported = lambda *_: True
        c.unregister_grasp = lambda *_: None
        c.open_gripper = lambda *_: None
        c.move = lambda *_args, **_kwargs: {"arrived": True, "blocked": False}
        c.measure = lambda *_: {"pad_count": 0, "material_speed_m_s": 0.0}
        observe = c.observe
        c.observe = lambda: {**observe(), "openings_m": [0.035, None]}
        action = ReleaseCable().start(c, {"handle": GraspHandle("wire", 0.1, 0)})
        action.cancel(c, "release_cancel")
        for frame in range(40):
            c.time = frame / 60
            action.cancel(c, "repeated")
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.CANCELLED)
        self.assertEqual(result.reason, "release_cancel")
        self.assertEqual(action.release_cleanup_started, 0.0)
        phase = action.release_cleanup_phase
        action.cancel(c, "after_terminal")
        self.assertEqual(action.release_cleanup_phase, phase)

    def test_terminal_tick_retains_material_output_without_replaying_events(self):
        """Latch the terminal decision while yielding current handoff targets."""

        class Event(CableSkill):
            def _tick(self, c, o, dt, cmd):
                self.handle = GraspHandle("wire", 0.1, 0)
                self.metrics["descendants"] = ["wire/left", "wire/right"]
                cmd["cut_request"] = {"material_s_m": 0.2}
                self.finish(SkillStatus.DONE, SkillOutcome.CUT)

        c = _ClockContext()
        action = Event().start(c, {})
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertIn("cut_request", result.command)
        result.metrics.clear()
        action.cancel(c, "after_terminal")
        c.time += 1 / 60
        c.hold_command = lambda: {"joint_targets": [[0.3] * 9, [0.4] * 7], "blade_angle_rad": 0.8}
        repeated = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(repeated.metrics["descendants"], ["wire/left", "wire/right"])
        self.assertEqual(repeated.handle, GraspHandle("wire", 0.1, 0))
        self.assertEqual(repeated.status, SkillStatus.DONE)
        self.assertEqual(repeated.command, c.hold_command())

    def test_child_cleanup_failure_cannot_be_reported_as_cancelled(self):
        """Propagate failed receiver cleanup through the regrasp parent."""
        from cable_sim.skills import RegraspCable  # noqa: PLC0415

        class Receiver(CableSkill):
            def _cleanup(self, c, o, dt, cmd):
                self.finish(SkillStatus.FAILED, reason="WITHDRAWAL_BLOCKED")

        c = _ClockContext()
        parent = RegraspCable()
        with patch.object(RegraspCable, "_start"):
            parent.start(c, {})
        parent.child = parent._start_child(Receiver(), c, {})
        parent.cancel(c, "operator")
        result = parent.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "CHILD_CLEANUP_FAILED:WITHDRAWAL_BLOCKED")

    def test_parent_hold_budget_starts_after_child_withdrawal(self):
        """Allow bounded child withdrawal before timing the parent's final hold."""
        from cable_sim.skills import PlaceCable, RegraspCable  # noqa: PLC0415

        class Withdrawal(CableSkill):
            def _cleanup(self, c, o, dt, cmd):
                if c.time - self.entered >= 2.5:
                    self.finish(*self.pending)

        for cls in (PlaceCable, RegraspCable):
            with self.subTest(action=cls.__name__):
                c = _ClockContext()
                with patch.object(cls, "_start"):
                    parent = cls().start(c, {})
                parent.child = parent._start_child(Withdrawal(), c, {})
                parent.cancel(c, "operator")
                for frame in range(180):
                    c.time = frame / 60
                    result = parent.tick(c, c.observe(), 1 / 60)
                self.assertEqual(result.status, SkillStatus.CANCELLED)
                self.assertEqual(result.reason, "operator")

    def test_z_planning_exception_restores_all_drive_channels(self):
        """Restore legacy planning writes when a local phase raises an error."""

        class Buffer:
            def __init__(self, value):
                self.value = np.asarray(value).copy()

            def numpy(self):
                return self.value.copy()

            def assign(self, value):
                self.value = np.asarray(value).copy()

        arms = SimpleNamespace(
            targets=[np.ones(9), np.ones(9) * 2],
            target_array=Buffer(np.r_[np.ones(9), np.ones(9) * 2]),
            cartesian_forces=Buffer([[1, 2, 3], [4, 5, 6]]),
            load_compensation=Buffer([[2, 3, 4], [5, 6, 7]]),
            main_finger_bias_command=Buffer([3.0]),
        )
        c = ZHarnessSkillContext.__new__(ZHarnessSkillContext)
        c.experiment = SimpleNamespace(time=0.0, arms=arms)
        c._applied_time = None
        before = c.hold_command()

        def broken_plan():
            arms.targets[1][:] = 0
            arms.load_compensation.assign(np.zeros((2, 3)))
            raise RuntimeError("IK_FAILED")

        with self.assertRaisesRegex(RuntimeError, "IK_FAILED"):
            c.local_command(SimpleNamespace(command=broken_plan), c.hold_command())
        self.assertEqual(c.hold_command(), before)
        invalid = copy.deepcopy(before)
        invalid["load_compensation_N"] = [[float("nan")] * 3] * 2
        with self.assertRaisesRegex(ValueError, "INVALID_ROBOT_COMMAND"):
            c.apply(invalid, 1 / 60)
        self.assertEqual(c.hold_command(), before)
        c.apply(before, 1 / 60)
        with self.assertRaisesRegex(RuntimeError, "DUPLICATE_CONTROL_INTERVAL"):
            c.apply(before, 1 / 60)

    def test_drop_requires_whole_projection_and_gripper_clearance(self):
        """Allow a drop above the rim while rejecting an outside tail or low hand."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        region = [[-0.2, -0.3, 0.3], [0.2, 0.3, 0.75]]
        c.runtime = SimpleNamespace(
            record=SimpleNamespace(data={"task": {"collection_bounds_m": region}}),
            views=[SimpleNamespace()],
        )
        c.basket = SimpleNamespace(rim=0.7)
        c._poses, c._velocities = np.zeros((1, 7)), np.zeros((1, 6))
        c._resolve = lambda _: (0, {"plug_ends": [], "body_ids": [0]}, [SimpleNamespace(radius=0.002)])
        o = {"tcp": [[0, 0, 1.4, 0, 0, 0, 1]]}
        handle = GraspHandle("wire", 0, 0)
        axes = np.array([[[-0.05, 0, 0.9], [0.05, 0, 1.4]]])
        with patch("cable_sim.skills._context.cell_axes", return_value=axes):
            self.assertTrue(c.drop_ready(handle, {}, o)["ready"])
            axes[0, 1, 0] = 0.4
            self.assertFalse(c.drop_ready(handle, {}, o)["ready"])
            axes[0, 1, 0] = 0.05
            o["tcp"][0][2] = 0.74
            self.assertFalse(c.drop_ready(handle, {}, o)["ready"])

    def test_drop_includes_connector_envelope(self):
        """Reject an overhanging connector even when every rod projects inside."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        region = [[-0.2, -0.3, 0.3], [0.2, 0.3, 0.75]]
        c.runtime = SimpleNamespace(
            record=SimpleNamespace(data={"task": {"collection_bounds_m": region}}),
            asset=SimpleNamespace(model=object()),
            views=[SimpleNamespace(plug_shapes=[[5], []], plug_bodies=[1, 2])],
        )
        c.basket = SimpleNamespace(rim=0.7)
        c._poses, c._velocities = np.zeros((3, 7)), np.zeros((3, 6))
        c._resolve = lambda _: (0, {"plug_ends": [0], "body_ids": [0]}, [SimpleNamespace(radius=0.002)])
        bounds = {5: (np.array([0.19, 0, 1.3]), np.array([0.22, 0.01, 1.4]))}
        with (
            patch("cable_sim.skills._context.cell_axes", return_value=np.array([[[0, 0, 0.9], [0, 0, 1.4]]])),
            patch("cable_sim.skills._context.ConnectorBounds") as shapes,
        ):
            shapes.return_value.measure.return_value = bounds
            gate = c.drop_ready(GraspHandle("wire", 0, 0), {}, {"tcp": [[0, 0, 1.4, 0, 0, 0, 1]]})
            self.assertFalse(gate["ready"])



    def test_joint_arrival_waits_for_the_rate_profile(self):
        """A near-goal moving arm must finish its trajectory before handoff."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        arm = SimpleNamespace(
            q=np.zeros(9), gripper=True, ik_q=SimpleNamespace(assign=lambda _: None), fk=lambda _: None
        )
        c.runtime = SimpleNamespace(robots=SimpleNamespace(arms=[arm], commands=[np.zeros(9)]))
        profile = {"elapsed": 0.5, "duration": 1.0}
        c.servo = SimpleNamespace(
            joint_segments=[profile], joint_command=lambda *_, **__: np.zeros(9), collision_stop=None
        )
        cmd = {"joint_targets": [[0.0] * 9], "finger_bias_N": [0.0]}
        self.assertFalse(c.move(cmd, 0, {"joint_target": np.zeros(9)}, 1 / 60)["arrived"])
        profile["elapsed"] = 1.0
        self.assertTrue(c.move(cmd, 0, {"joint_target": np.zeros(9)}, 1 / 60)["arrived"])

    def test_arm_joint_target_retains_loaded_fingers_without_requiring_their_arrival(self):
        """Move seven arm joints while retaining asymmetric loaded finger targets."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        commanded = np.r_[np.zeros(7), 0.0005, 0.0007]
        measured = np.r_[np.zeros(7), 0.003, 0.003]

        def limits(values):
            return SimpleNamespace(numpy=lambda: np.asarray(values))

        arm = SimpleNamespace(
            q=measured.copy(),
            gripper=True,
            ik_q=SimpleNamespace(assign=lambda _: None),
            fk=lambda _: None,
            model=SimpleNamespace(
                joint_limit_lower=limits([-3] * 7 + [0, 0]), joint_limit_upper=limits([3] * 7 + [0.04, 0.04])
            ),
        )
        c.runtime = SimpleNamespace(robots=SimpleNamespace(arms=[arm], commands=[commanded.copy()]))

        def joint_command(index, goal, *, opening):
            np.testing.assert_array_equal(opening, commanded[7:])
            return goal.copy()

        c.servo = SimpleNamespace(
            joint_segments=[{"elapsed": 1.0, "duration": 1.0}],
            joint_command=joint_command,
            collision_stop=None,
        )
        target = c.resolve_motion({"arm": 0, "arm_joint_target": [0.0] * 7})
        cmd = {"joint_targets": [commanded.tolist()], "finger_bias_N": [12.0], "blade_angle_rad": 0.8}
        result = c.move(cmd, 0, target, 1 / 60)
        self.assertTrue(result["arrived"])
        self.assertGreater(result["finger_error_m"], 0.002)
        np.testing.assert_array_equal(cmd["joint_targets"][0][7:], commanded[7:])
        self.assertEqual(cmd["finger_bias_N"], [12.0])
        self.assertEqual(cmd["blade_angle_rad"], 0.8)
        c.servo.joint_command = lambda _, goal, **__: goal.copy()
        legacy = c.resolve_motion({"arm": 0, "joint_target": commanded.tolist()})
        self.assertFalse(c.move(cmd, 0, legacy, 1 / 60)["arrived"])
        with self.assertRaisesRegex(ValueError, "AMBIGUOUS_MOTION_TARGET"):
            c.resolve_motion({"arm": 0, "arm_joint_target": [0.0] * 7, "joint_target": commanded.tolist()})
        with self.assertRaisesRegex(ValueError, "INVALID_ARM_JOINT_TARGET"):
            c.resolve_motion({"arm": 0, "arm_joint_target": [4.0] * 7})

    def test_cut_contact_front_preserves_original_alignment_tolerances(self):
        """Commit at the existing next-interval contact gate, never after misalignment."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        pose = np.array([0, 0, 1, 0, 0, 0, 1.0])
        c.runtime = SimpleNamespace(
            tool=SimpleNamespace(mount_pose=pose.copy()),
            views=[SimpleNamespace(radius_at=lambda _: np.array([0.002]))],
        )
        c._wire = lambda _: 0
        c.cut_pose = lambda *_: pose.copy()
        contact_angle = 2 * np.arcsin(0.0022 / 0.065)
        observation = {"blade_angle_rad": contact_angle + 0.5 * 0.7 / 60}
        self.assertTrue(c.cut_witness(None, 0.1, observation)["valid"])
        observation["blade_angle_rad"] = contact_angle + 2 * 0.7 / 60
        self.assertFalse(c.cut_witness(None, 0.1, observation)["valid"])
        observation["blade_angle_rad"] = contact_angle
        c.runtime.tool.mount_pose[0] = 0.0021
        self.assertFalse(c.cut_witness(None, 0.1, observation)["valid"])

    def test_invalid_force_command_leaves_all_actuator_channels_unchanged(self):
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        commands = [[0.0] * 9, [0.0] * 7]
        robots = SimpleNamespace(
            arms=[SimpleNamespace(q=np.zeros(9)), SimpleNamespace(q=np.zeros(7))],
            commands=copy.deepcopy(commands),
            finger_bias=np.zeros(2),
        )
        c.runtime = SimpleNamespace(time=0.0, robots=robots, tool=None)
        c._applied_time = None
        with self.assertRaisesRegex(ValueError, "INVALID_FINGER_BIAS"):
            c.apply({"joint_targets": [[0.2] * 9, [0.3] * 7], "finger_bias_N": [16, 0]}, 1 / 60)
        self.assertEqual(robots.commands, commands)
        self.assertIsNone(c._applied_time)

    def test_committed_cut_retracts_after_consuming_last_budget(self):
        """Do not reauthorize an already committed cut against an empty budget."""
        c = _ClockContext()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"task": {"cut_budget": 1}}))
        c.measure = lambda *_: {"point_m": [0, 0, 1], "grasp_valid": True, "free": False, "pile_lift_m": 0}
        c.cut_site = lambda *_: 0.5
        c.cut_pose = lambda *_: np.array([0, 0, 1, 0, 0, 0, 1])
        c.connection_severed = lambda *_: True

        def reject_new_cut(*_):
            raise ValueError("CUT_BUDGET_EXHAUSTED")

        c.check_cut_permission = reject_new_cut
        action = CutCable().start(c, {"handle": {"cable_id": "wire", "material_s_m": 0.1, "arm": 0}})
        action.phase = "CLOSE_VERIFY"
        c.measure = lambda *_: {"point_m": [0, 0, 1], "grasp_valid": True, "free": True, "pile_lift_m": 0}
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.phase_id, "RETRACT")
        self.assertTrue(action.committed)
        self.assertEqual(action.result_outcome, SkillOutcome.CUT)
        self.assertNotIn("cut_request", result.command)

    def test_restored_grasp_gets_a_live_slip_reference(self):
        """A handle from a compatible checkpoint must still detect later drift."""

        class Probe(CableSkill):
            def _start(self, c):
                self.handle = GraspHandle("wire", 0.1, 0)

            def _tick(self, c, o, dt, cmd):
                self.held(c, o, dt)

        c = _ClockContext()
        c.measure = lambda *_: {"grasp_valid": True, "relative_point_m": [c.time * 0.06, 0, 0]}
        action = Probe().start(c, {})
        action.tick(c, c.observe(), 1 / 60)
        for frame in range(1, 20):
            c.time = frame / 60
            action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(action.pending[2], "SLIP")

    def context(self, *, budget=1, count=0):
        """Create an authority fixture with stable original material identity."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        cells = [SimpleNamespace(lo=i / 4, hi=(i + 1) / 4, body=i) for i in range(4)]
        topology = SimpleNamespace(length=1.0, cuts=[], cells=cells)
        r = SimpleNamespace(
            time=0.0,
            record=SimpleNamespace(
                data={
                    "scene": "removal",
                    "wires": [{"id": "original"}],
                    "task": {
                        "target_ids": ["original"],
                        "cut_budget": budget,
                        "allowed_cut_intervals_fraction": [[0.2, 0.8]],
                    },
                }
            ),
            monitor=SimpleNamespace(cut_count=count),
            controllers=[SimpleNamespace(topology=topology)],
        )
        r.fragments = lambda _: [
            {
                "cable_id": "original",
                "fragment_id": "original/full",
                "interval_m": [0.0, 1.0],
                "body_ids": [0, 1, 2, 3],
                "plug_ends": [0, 1],
            }
        ]
        r.monitor = TaskMonitor(r.record)
        r.monitor.cut_count = count
        c.runtime = r
        return c

    def test_cut_permissions_are_checked_before_any_topology_change(self):
        """Reject Core, exhausted budgets, wrong identities and invalid regions."""
        handle = GraspHandle("original", 0.1, 0)
        for budget, count, site, reason in (
            (0, 0, 0.5, "CUT_FORBIDDEN_CORE"),
            (1, 1, 0.5, "CUT_BUDGET_EXHAUSTED"),
            (1, 0, 0.1, "CUT_OUTSIDE_ALLOWED_INTERVAL"),
        ):
            with self.subTest(reason=reason):
                c = self.context(budget=budget, count=count)
                before = copy.deepcopy(c.runtime.controllers[0].topology.cuts)
                with self.assertRaisesRegex(ValueError, reason):
                    c.check_cut_permission(handle, site)
                self.assertEqual(c.runtime.controllers[0].topology.cuts, before)
                self.assertEqual(c.runtime.monitor.cut_count, count)
        c = self.context()
        with self.assertRaisesRegex(ValueError, "TASK_RULES_MISMATCH"):
            c.check_cut_permission(handle, 0.5, {"cut_budget": 100})
        with self.assertRaisesRegex(ValueError, "UNKNOWN_CABLE_ID"):
            c.check_cut_permission(GraspHandle("other", 0.1, 0), 0.5)

    def test_handle_resolves_descendants_after_body_number_reuse(self):
        """Resolve original arclength after a split instead of storing a body ID."""
        c = self.context()
        handle = GraspHandle("original", 0.6, 0)
        self.assertEqual(c._resolve(handle)[1]["fragment_id"], "original/full")
        c.runtime.controllers[0].topology.cuts = [0.5]
        c.runtime.fragments = lambda _: [
            {"fragment_id": "original/left", "interval_m": [0.0, 0.5], "body_ids": [9, 1], "plug_ends": [0]},
            {"fragment_id": "original/right", "interval_m": [0.5, 1.0], "body_ids": [2, 3], "plug_ends": [1]},
        ]
        self.assertEqual(c._resolve(handle)[1]["fragment_id"], "original/right")
        with self.assertRaisesRegex(ValueError, "AMBIGUOUS_CUT_FACE"):
            c._resolve(GraspHandle("original", 0.5, 0))

    def test_tick_retains_unused_arm_and_tool_targets(self):
        """Preserve support and cutter channels when commanding one arm."""
        c = _ClockContext()
        goal = {"arm": 0, "target_pose": [0, 0, 1.01, 0, 0, 0, 1]}
        action = MoveTo().start(c, goal)
        goal["target_pose"][2] = 50
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(action.target[2], 1.01)
        self.assertEqual(result.command["joint_targets"][1], [0.2] * 7)
        self.assertEqual(result.command["blade_angle_rad"], 0.8)
        self.assertEqual(c.time, 0.0)

    def test_cancel_runs_cleanup_before_cancelled(self):
        """Keep a cancellation running until its bounded hold has settled."""
        c = _ClockContext()
        action = MoveTo().start(c, {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]})
        action.cancel(c, "test")
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        for _ in range(12):
            c.time += 1 / 60
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.CANCELLED)
        self.assertEqual(result.reason, "test")

    def test_done_free_does_not_mean_episode_success(self):
        """Return immediate FREE for an already movable held component."""
        c = _ClockContext()
        action = PullCable().start(c, {"handle": GraspHandle("original", 0.1, 0), "direction": [0, 0, 1]})
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertEqual(result.outcome, SkillOutcome.FREE)
        self.assertNotIn("episode_success", result.metrics)

    def test_permission_failure_cannot_run_cut_prepare(self):
        """Terminate a zero-budget cut without issuing blade or arm motion."""
        c = self.context(budget=0)
        c.cut_site = lambda handle, goal: c.check_cut_permission(handle, goal["material_s_m"])
        c.hold_command = _ClockContext().hold_command
        c.observe = lambda: {"time_s": c.time, "arm_speed_m_s": [0, 0]}
        action = CutCable().start(c, {"handle": GraspHandle("original", 0.1, 0), "material_s_m": 0.5})
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "CUT_FORBIDDEN_CORE")
        self.assertEqual(result.command, c.hold_command())

    def test_stale_observation_does_not_issue_command(self):
        """Reject feedback from an earlier physical interval."""
        c = _ClockContext()
        action = MoveTo().start(c, {"arm": 0, "target_pose": [0, 0, 1, 0, 0, 0, 1]})
        observation = c.observe()
        c.time = 0.1
        with self.assertRaisesRegex(ValueError, "STALE_OBSERVATION"):
            action.tick(c, observation, 1 / 60)

    def test_free_material_without_contact_is_not_a_successful_pull(self):
        """Hold during missing-contact grace, then report SLIP instead of FREE."""
        c = _ClockContext()
        original = c.measure
        c.measure = lambda handle, observation: {**original(handle, observation), "grasp_valid": False}
        action = PullCable().start(c, {"handle": GraspHandle("original", 0.1, 0), "direction": [0, 0, 1]})
        result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.RUNNING)
        self.assertIsNone(result.outcome)
        for _ in range(24):
            c.time += 1 / 60
            result = action.tick(c, c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "SLIP")

    def test_handle_is_hashable_after_json_roundtrip(self):
        """Retain a stable material identity when local coordinates are JSON lists."""
        handle = GraspHandle("original", 0.0, 0, "connector", 0, [0.0, 0.0, -0.009])
        self.assertEqual({handle: "held"}[handle], "held")



if __name__ == "__main__":
    unittest.main()
