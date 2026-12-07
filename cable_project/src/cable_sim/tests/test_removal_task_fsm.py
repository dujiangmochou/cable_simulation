# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check scheduling decisions separately from the recorded physical rollouts."""

import copy
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cable_sim.skills import (
    CableSkill,
    GraspHandle,
    RemovalTaskConfig,
    RemovalTaskFSM,
    RemovalTaskState,
    SkillExecutor,
    SkillOutcome,
    SkillResult,
    SkillStatus,
)
from cable_sim.skills._task import _candidate_rank, _grasp_candidates, _RemovalMonitor


class TestRemovalCandidatePlanning(unittest.TestCase):
    def context(self):
        """Build two separated targets with observable expensive plan calls."""
        spec = {"dimensions_m": {"housing": [0.01, 0.01, 0.02]}}
        runtime = SimpleNamespace(
            record=SimpleNamespace(data={"wires": [{"id": name} for name in ("a", "b")], "task": {"constraints": []}}),
            controllers=[
                SimpleNamespace(topology=SimpleNamespace(length=1, cells=[SimpleNamespace(lo=0, hi=1)]))
                for _ in range(2)
            ],
            views=[SimpleNamespace(specs=[spec, spec]) for _ in range(2)],
            section=lambda i, s: (np.array([10.0 + i, s, 0]), None),
        )
        c = SimpleNamespace(
            runtime=runtime,
            grasp_goal=lambda _goal: None,
            observe=lambda: {},
            measure=lambda *_args: {"point_m": [0.0, 0, 1]},
            grasp_plan=Mock(return_value={"pose": [0, 0, 1, 0, 0, 0, 1]}),
            grasp_clearance=lambda _h, _p: {"clear": True},
        )
        destinations = [
            {"cable_id": name, "collected": False, "interval_m": [0, 1], "plug_ends": [0, 1]} for name in ("a", "b")
        ]
        return c, destinations

    def test_stop_after_first_eligible_preferred_grasp(self):
        """Avoid planning lower-ranked or temporarily excluded candidates."""
        c, destinations = self.context()
        candidates = _grasp_candidates(c, destinations, preferred_endpoints=[("b", 1), ("a", 0)], first_only=True)
        self.assertEqual((candidates[0]["handle"]["cable_id"], candidates[0]["handle"]["end"]), ("b", 1))
        self.assertEqual(c.grasp_plan.call_count, 1)
        c.grasp_plan.reset_mock()
        candidates = _grasp_candidates(
            c,
            destinations,
            preferred_endpoints=[("b", 1), ("a", 0)],
            accept=lambda h, _p: h.cable_id != "b",
            first_only=True,
        )
        self.assertEqual((candidates[0]["handle"]["cable_id"], candidates[0]["handle"]["end"]), ("a", 0))
        self.assertEqual(c.grasp_plan.call_count, 1)

    def test_reject_a_known_obstructed_closing_sweep(self):
        """Exclude a grasp whose pad sweep would pinch another strand."""
        c, destinations = self.context()
        c.grasp_geometry = Mock(return_value={"pose": [0, 0, 1, 0, 0, 0, 1]})
        c.grasp_clearance = lambda h, _p: {"clear": h.cable_id != "a"}
        audit = []
        candidates = _grasp_candidates(c, destinations, audit=audit)
        self.assertTrue(candidates)
        self.assertTrue(all(option["handle"]["cable_id"] == "b" for option in candidates))
        self.assertTrue(all(call.args[0].cable_id == "b" for call in c.grasp_plan.call_args_list))
        self.assertTrue(any(row.get("reason") == "CLOSING_SWEEP_MATERIAL" for row in audit))

    def test_consider_connector_front_when_housing_sweep_is_obstructed(self):
        """Reach an existing connector front beyond an obstructed rear housing."""
        c, destinations = self.context()
        for view in c.runtime.views:
            for spec in view.specs:
                spec["dimensions_m"]["metal"] = [0.008, 0.003, 0.006]
        c.grasp_geometry = Mock(return_value={"pose": [0, 0, 1, 0, 0, 0, 1]})
        c.grasp_clearance = lambda handle, _plan: {"clear": handle.local_point_m[2] < -0.02}
        candidates = _grasp_candidates(c, destinations, first_only=True)
        self.assertEqual(len(candidates), 1)
        handle = GraspHandle(**candidates[0]["handle"])
        self.assertEqual((handle.cable_id, handle.material_s_m, handle.end), ("a", 0.0, 0))
        self.assertLess(handle.local_point_m[2], -0.02)
        self.assertGreater(handle.local_point_m[2], -0.026)
        c.grasp_plan.assert_called_once_with(handle)


class _Context:
    def __init__(self, *, budget=0):
        self.time = 0.0
        self.commands = self.advances = 0
        self.events = []
        self.measurement = {
            "point_m": [0, 0, 1],
            "grasp_valid": True,
            "free": False,
            "pad_count": 2,
            "component_id": "wire/current",
        }
        self.runtime = SimpleNamespace(
            record=SimpleNamespace(
                data={
                    "scene": "removal",
                    "task": {
                        "target_ids": ["wire"],
                        "cut_budget": budget,
                        "allowed_cut_intervals_fraction": [[0.1, 0.9]],
                        "required_removed_fraction": 1.0,
                        "hold_seconds": 3.0,
                    },
                    "wires": [{"id": "wire"}],
                }
            ),
            controllers=[SimpleNamespace(topology=SimpleNamespace(length=0.5))],
            events=self.events,
            monitor=SimpleNamespace(cut_count=0),
        )

    def hold_command(self):
        return {"joint_targets": [[0.1] * 9, [0.2] * 7], "finger_bias_N": [10, 0], "blade_angle_rad": 0.8}

    def observe(self):
        return {
            "time_s": self.time,
            "step_count": self.advances,
            "arm_speed_m_s": [0, 0],
            "blade_angle_rad": 0.8,
            "openings_m": [0.035, None],
            "tcp": [[0, 0, 1, 0, 0, 0, 1]] * 2,
        }

    def measure(self, *_):
        return copy.deepcopy(self.measurement)

    def tool_clear(self, *_):
        return True

    def apply(self, *_):
        self.commands += 1

    def advance(self, dt):
        self.advances += 1
        self.time += dt


class _Monitor:
    def __init__(self, _):
        self.hold = 0
        self.result = {"ready_for_verify": False, "destinations": [], "success": False}

    def update(self, **_):
        return self.result


class _Finish(CableSkill):
    def _tick(self, c, o, dt, cmd):
        cmd["finger_bias_N"][0] = 12
        self.finish(SkillStatus.DONE, SkillOutcome.EXPOSED)


class TestRemovalTaskFSM(unittest.TestCase):
    def test_cut_face_keeps_original_connector_removal_priority(self):
        """Do not rank the RJ45 long cut face as the already collected end 0."""
        ranks = {("rj", 0): 0, ("ac", 0): 1, ("rj", 1): 2}
        long_rj = {"handle": asdict(GraspHandle("rj", 0.065, 0)), "plug_ends": [1]}
        short_ac = {"handle": asdict(GraspHandle("ac", 0, 0, "connector", 0)), "plug_ends": [0]}
        self.assertEqual(_candidate_rank(long_rj, ranks), 2)
        self.assertLess(_candidate_rank(short_ac, ranks), _candidate_rank(long_rj, ranks))

    def _fsm(self, budget=0):
        c = _Context(budget=budget)
        with patch("cable_sim.skills._task._RemovalMonitor", _Monitor):
            fsm = RemovalTaskFSM(c)
        fsm.blackboard["handle"] = asdict(GraspHandle("wire", 0, 0, "connector", 0))
        return c, fsm

    def _result(self, fsm, status, outcome, *, skill="PullCable", reason="", metrics=None):
        c = fsm.context
        fsm.executor.result = SkillResult(
            status, outcome, reason, c.hold_command(), "END", metrics or {}, GraspHandle(**fsm.blackboard["handle"])
        )
        entry = {"skill": skill, "instance_id": "test", "goal": {"material_s_m": 0.2}, **asdict(fsm.executor.result)}
        fsm._handle_terminal(entry, c.observe())

    def test_exposed_continues_pull_and_blocked_is_not_success(self):
        """Keep EXPOSED in PULL and send Core BLOCKED to finite recovery."""
        for outcome, state in (
            (SkillOutcome.EXPOSED, RemovalTaskState.PULL),
            (SkillOutcome.BLOCKED, RemovalTaskState.RECOVER),
            (SkillOutcome.WORKSPACE_LIMIT, RemovalTaskState.RECOVER),
            (SkillOutcome.FREE, RemovalTaskState.PLACE),
        ):
            with self.subTest(outcome=outcome):
                _, fsm = self._fsm()
                fsm.state = RemovalTaskState.PULL
                self._result(fsm, SkillStatus.DONE, outcome, reason="LOAD_WITHOUT_MATERIAL_PROGRESS")
                self.assertEqual(fsm.state, state)
                self.assertFalse(fsm.terminal)

    def test_failed_free_cannot_schedule_place(self):
        """Require DONE as well as FREE before entering PLACE."""
        _, fsm = self._fsm()
        fsm.state = RemovalTaskState.PULL
        self._result(fsm, SkillStatus.FAILED, SkillOutcome.FREE, reason="SLIP")
        self.assertEqual(fsm.state, RemovalTaskState.RECOVER)

    def test_free_long_component_requests_supported_balanced_grasp(self):
        """Keep endpoint-held long material out of an unreachable full lift."""
        c, fsm = self._fsm()
        fsm.config.transport_grasp_span_limit_m = 0.6
        c.measurement.update(free=True, component_interval_m=[0.0625, 1.0])
        fsm.blackboard["handle"] = asdict(GraspHandle("wire", 1.0, 0, "connector", 1))
        fsm.state = RemovalTaskState.PULL
        self._result(fsm, SkillStatus.DONE, SkillOutcome.FREE)
        self.assertEqual(fsm.state, RemovalTaskState.RECOVER)
        self.assertEqual(fsm.reason, "FREE_COMPONENT_NEEDS_BALANCED_GRASP")
        fsm.blackboard["handle"] = asdict(GraspHandle("wire", 0.53125, 0))
        self.assertFalse(fsm._needs_balanced_grasp(c.measurement))

    def test_balanced_regrasp_keeps_single_arm_and_original_material_coordinate(self):
        """Schedule the existing supported action, retaining the donor identity."""
        c, fsm = self._fsm()
        fsm.config.transport_grasp_span_limit_m = 0.6
        c.measurement.update(free=True, component_interval_m=[0.0625, 1.0])
        c.supported = lambda *_: True
        fsm.monitor.result["destinations"] = [{"fragment_id": "wire/current"}]
        fsm._transition(RemovalTaskState.RECOVER, "FREE_COMPONENT_NEEDS_BALANCED_GRASP")
        receiving = asdict(GraspHandle("wire", 0.53125, 0))
        with (
            patch("cable_sim.skills._task._grasp_candidates", return_value=[{"handle": receiving}]) as candidates,
            patch.object(fsm, "_start") as start,
        ):
            fsm._recover(c.observe())
        self.assertTrue(candidates.call_args.kwargs["balanced"])
        goal = start.call_args.args[1]
        self.assertEqual(goal["receiving_arm"], 0)
        self.assertEqual(goal["material_s_m"], 0.53125)
        self.assertEqual(goal["handle"], fsm.blackboard["handle"])
        self.assertEqual(fsm.blackboard["attempts"]["wire"]["replans"], 0)

    def test_unbalanced_free_payload_is_not_opened_without_support(self):
        """Lower through MoveTo before considering release or regrasp."""
        c, fsm = self._fsm()
        fsm.config.transport_grasp_span_limit_m = 0.6
        c.measurement.update(free=True, component_interval_m=[0.0, 1.0])
        c.supported = lambda *_: False
        c.reachable = lambda *_: True
        fsm._transition(RemovalTaskState.RECOVER, "FREE_COMPONENT_NEEDS_BALANCED_GRASP")
        with patch.object(fsm, "_start") as start:
            fsm._recover(c.observe())
        self.assertEqual(type(start.call_args.args[0]).__name__, "MoveTo")
        self.assertEqual(fsm.recovery_role, "support_lower")
        self.assertEqual(fsm.blackboard["attempts"]["wire"]["regrasps"], 0)

    def test_supported_release_does_not_retry_the_same_settled_endpoint(self):
        """Retain a blocked grasp exclusion after gravity settles its endpoint."""
        c, fsm = self._fsm()
        handle = GraspHandle(**fsm.blackboard["handle"])
        key = str(("wire", 0.0, (0.0, 0.0, -0.009)))
        fsm.blackboard["temporary_failures"][key] = {
            "point_m": [0, 0, 1.15],
            "cut_count": 0,
            "reason": "ESTIMATED_LOAD_LIMIT",
        }
        c.measurement.update(point_m=[0, 0, 0.752], pad_count=0, grasp_valid=False)
        c.unregister_grasp = Mock()
        fsm.state, fsm.recovery_role = RemovalTaskState.RECOVER, "release"
        self._result(fsm, SkillStatus.DONE, SkillOutcome.RELEASED, skill="ReleaseCable")
        option = {"handle": asdict(handle), "point_m": [0, 0, 0.752], "interval_m": [0, 0.5]}
        with patch("cable_sim.skills._task._grasp_candidates", return_value=[option]):
            fsm.tick(c.observe(), 1 / 60)
        self.assertEqual(fsm.state, RemovalTaskState.SELECT)
        self.assertEqual(fsm.blackboard["temporary_failures"][key]["point_m"], [0, 0, 0.752])
        self.assertEqual(fsm.blackboard["temporary_failures"][key]["reason"], "ESTIMATED_LOAD_LIMIT")
        c.unregister_grasp.assert_called_once_with(handle)

    def test_cancel_reason_text_cannot_change_cancelled_status(self):
        """Interpret cancellation by status even if its request mentions cleanup."""
        _, fsm = self._fsm()
        fsm.state = RemovalTaskState.PULL
        fsm.cancel("USER_CLEANUP_REQUEST")
        self._result(fsm, SkillStatus.CANCELLED, None, reason="USER_CLEANUP_REQUEST")
        self.assertEqual(fsm.state, RemovalTaskState.STOPPED)
        self.assertEqual(fsm.reason, "USER_CLEANUP_REQUEST")

    def test_failed_regrasp_resolves_returned_holding_point(self):
        """Read the new material handle even when later regrasp cleanup fails."""
        c, fsm = self._fsm()
        fsm.state = RemovalTaskState.RECOVER
        updated = GraspHandle("wire", 0.1, 0)
        fsm.executor.result = SkillResult(
            SkillStatus.FAILED, None, "RECEIVER_SLIP", c.hold_command(), "CLEANUP", handle=updated
        )
        fsm._handle_terminal({"skill": "RegraspCable", "goal": {}, **asdict(fsm.executor.result)}, c.observe())
        self.assertEqual(fsm.blackboard["handle"], asdict(updated))
        self.assertEqual(fsm.state, RemovalTaskState.RECOVER)

    def test_placed_result_rechecks_actual_gripper_contact(self):
        """Recover a still-contacting payload before choosing another target."""
        _, fsm = self._fsm()
        fsm.state = RemovalTaskState.PLACE
        self._result(fsm, SkillStatus.DONE, SkillOutcome.PLACED, skill="PlaceCable")
        self.assertEqual(fsm.state, RemovalTaskState.RECOVER)
        self.assertEqual(fsm.reason, "PLACED_BUT_ROBOT_CONTACT_REMAINS")

    def test_core_never_queries_cut_site(self):
        """Reject a Core cut before consulting any optional goal."""
        c, fsm = self._fsm()
        c.cut_site = lambda *_: self.fail("Core must not select a cut")
        self.assertIsNone(fsm._cut_goal())
        fsm.state = RemovalTaskState.CUT
        fsm.tick(c.observe(), 1 / 60)
        self.assertEqual(fsm.state, RemovalTaskState.ERROR)
        self.assertIsNone(fsm.executor.action)

    def test_explicit_cut_policy_preserves_unlisted_whole_wire(self):
        """Recover a blocked unlisted wire without inventing an interior cut."""
        c, fsm = self._fsm(budget=4)
        fsm.config.cut_sites_only = True
        c._wire = lambda *_: 0
        c._resolve = lambda *_: (0, {"interval_m": [0.0, 0.5]}, [])
        c.cut_site = Mock(return_value=0.2)
        c.check_cut_permission = lambda *_: None
        self.assertIsNone(fsm._cut_goal())
        c.cut_site.assert_not_called()

    def test_explicit_cut_policy_does_not_fall_back_from_a_rejected_prior(self):
        """Require a new explicit prior when a planned material site is rejected."""
        c, fsm = self._fsm(budget=4)
        fsm.config.cut_sites_only = True
        fsm.config.cut_sites_m = {"wire": 0.375}
        c._wire = lambda *_: 0
        c._resolve = lambda *_: (0, {"interval_m": [0.0, 0.5]}, [])
        c.cut_site = Mock(side_effect=ValueError("CUT_ALREADY_COMMITTED"))
        c.check_cut_permission = lambda *_: None
        self.assertIsNone(fsm._cut_goal())
        self.assertEqual(c.cut_site.call_count, 1)

    def test_task_config_cannot_override_authoritative_permissions(self):
        """Reject injected task rules and identities in scheduling options."""
        for options in ({"task_rules": {"cut_budget": 100}}, {"cut_budget": 100}, {"handle": {}}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "CANNOT_OVERRIDE"):
                RemovalTaskConfig(cut=options)

    def test_live_permission_failure_prevents_cut(self):
        """Honor the context permission failure despite an Extended label."""
        c, fsm = self._fsm(budget=1)
        c._wire = lambda *_: 0
        c._resolve = lambda *_: (0, {"interval_m": [0.0, 0.5]}, [])
        c.cut_site = lambda *_: 0.2

        def reject(*_):
            raise ValueError("CUT_BUDGET_EXHAUSTED")

        c.check_cut_permission = reject
        self.assertIsNone(fsm._cut_goal())

    def test_material_prior_is_checked_against_live_permissions(self):
        """Reject a reference cut when the live budget or component forbids it."""
        c, fsm = self._fsm(budget=1)
        fsm.config.cut_sites_m = {"wire": 0.375}
        c._wire = lambda *_: 0
        c._resolve = lambda *_: (0, {"interval_m": [0.0, 0.5]}, [])
        seen = []

        def site(_handle, goal):
            seen.append(goal)
            return goal.get("material_s_m", 0.2)

        def reject(*_):
            raise ValueError("CUT_BUDGET_EXHAUSTED")

        c.cut_site, c.check_cut_permission = site, reject
        self.assertIsNone(fsm._cut_goal())
        self.assertEqual(seen[0]["material_s_m"], 0.375)
        self.assertTrue(fsm.blackboard["cut_rejections"])

    def test_terminal_consumed_once_after_physical_interval(self):
        """Latch the terminal until its complete command has advanced physics."""
        c = _Context()
        executor = SkillExecutor(c)
        executor.start(_Finish(), {})
        result = executor.tick(c.observe(), 1 / 60)
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertIsNone(executor.consume())
        with self.assertRaisesRegex(RuntimeError, "NOT_CONSUMED"):
            executor.start(_Finish(), {})
        c.apply(result.command, 1 / 60)
        c.advance(1 / 60)
        self.assertIsNotNone(executor.consume())
        self.assertIsNone(executor.consume())
        self.assertEqual(len(executor.history), 1)
        self.assertEqual(c.commands, c.advances)
        self.assertIsNone(c._skill_owner)

    def test_cleanup_retains_original_root_and_one_command_per_cycle(self):
        """Continue ticking CLEANUP before allowing another root action."""
        c = _Context()
        executor = SkillExecutor(c)
        executor.start(_Finish(), {})
        instance = executor.action.instance_id
        executor.cancel("cancel")
        for _ in range(5):
            self.assertIsNone(executor.consume())
            result = executor.tick(c.observe(), 1 / 60)
            self.assertEqual(result.status, SkillStatus.RUNNING)
            self.assertEqual(result.phase_id, "CLEANUP")
            self.assertEqual(executor.action.instance_id, instance)
            with self.assertRaises(RuntimeError):
                executor.start(_Finish(), {})
            c.apply(result.command, 1 / 60)
            c.advance(1 / 60)
        self.assertEqual(c.commands, 5)
        self.assertEqual(c.advances, 5)

    def test_committed_cancel_preserves_events_and_budget(self):
        """Stop after committed cut cleanup without resubmitting or refunding."""
        c, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.CUT
        event = {"cable_id": "wire", "material_s_m": 0.2, "time_s": 0.0}
        c.events.append(event)
        c.runtime.monitor.cut_count = 1
        fsm.cancel("cancel_after_cut")
        self._result(
            fsm, SkillStatus.CANCELLED, None, skill="CutCable", metrics={"committed": True}, reason="cancel_after_cut"
        )
        self.assertEqual(fsm.state, RemovalTaskState.STOPPED)
        self.assertEqual(c.events, [event])
        self.assertEqual(c.runtime.monitor.cut_count, 1)
        self.assertEqual(fsm.blackboard["handle"]["cable_id"], "wire")
        self.assertTrue(fsm.blackboard["last_result"]["committed"])

    def test_committed_failed_cut_rechecks_material_before_transport(self):
        """Return a safely retracted committed cut to PULL rather than PLACE."""
        c, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.CUT
        c.events.append({"cable_id": "wire", "material_s_m": 0.2})
        self._result(fsm, SkillStatus.FAILED, None, skill="CutCable", metrics={"committed": True}, reason="SLIP")
        self.assertEqual(fsm.state, RemovalTaskState.PULL)

    def test_committed_cut_resets_the_pre_cut_recovery_deadline(self):
        """Give the changed material graph a fresh bounded extraction attempt."""
        c, fsm = self._fsm(budget=4)
        fsm.state = RemovalTaskState.CUT
        fsm.recovery_started = -100
        c.events.append({"cable_id": "wire", "material_s_m": 0.2})
        self._result(fsm, SkillStatus.DONE, SkillOutcome.CUT, skill="CutCable", metrics={"committed": True})
        self.assertEqual(fsm.state, RemovalTaskState.PULL)
        self.assertIsNone(fsm.recovery_started)

    def test_failed_fixed_cut_recipe_stops_after_safe_cleanup(self):
        """Do not turn a fixed trajectory failure into repeated pull/cut trials."""
        c, fsm = self._fsm(budget=4)
        fsm.state = RemovalTaskState.CUT
        result = SkillResult(
            SkillStatus.FAILED,
            None,
            "CUT_UNREACHABLE",
            c.hold_command(),
            "END",
            {},
            GraspHandle(**fsm.blackboard["handle"]),
        )
        fsm.executor.result = result
        entry = {
            "skill": "CutCable",
            "instance_id": "fixed",
            "goal": {"material_s_m": 0.2, "planning_prior": {"cable_id": "wire"}},
            **asdict(result),
        }
        fsm._handle_terminal(entry, c.observe())
        self.assertEqual(fsm.state, RemovalTaskState.STOPPED)
        self.assertEqual(fsm.reason, "FIXED_CUT_PLAN_FAILED:CUT_UNREACHABLE")

    def test_cut_cleanup_failure_stops_regular_scheduling(self):
        """Treat an unretracted committed cutter as a runtime error."""
        c, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.CUT
        c.events.append({"cable_id": "wire", "material_s_m": 0.2})
        self._result(
            fsm, SkillStatus.FAILED, None, skill="CutCable", metrics={"committed": True}, reason="CUT_RETRACTION_FAILED"
        )
        self.assertEqual(fsm.state, RemovalTaskState.ERROR)

    def test_committed_metric_requires_authoritative_event(self):
        """Reject a claimed cut commit without the runtime's matching event."""
        _, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.CUT
        self._result(fsm, SkillStatus.DONE, SkillOutcome.CUT, skill="CutCable", metrics={"committed": True})
        self.assertEqual(fsm.state, RemovalTaskState.ERROR)
        self.assertEqual(fsm.reason, "CUT_COMMIT_EVENT_MISSING")

    def test_already_free_cut_still_rechecks_pull(self):
        """Route ALREADY_FREE through PULL before any transport is requested."""
        _, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.CUT
        self._result(fsm, SkillStatus.DONE, SkillOutcome.ALREADY_FREE, skill="CutCable")
        self.assertEqual(fsm.state, RemovalTaskState.PULL)

    def test_cut_interval_resolves_against_current_descendant(self):
        """Restrict the cut search to the live material descendant's interior."""
        c, fsm = self._fsm(budget=2)
        c._wire = lambda *_: 0
        c._resolve = lambda *_: (0, {"interval_m": [0.0, 0.12]}, [])
        c.check_cut_permission = lambda *_: None
        intervals = []

        def site(_handle, goal):
            intervals.append(goal["interval_m"])
            return 0.1

        c.cut_site = site
        goal = fsm._cut_goal()
        self.assertIsNotNone(goal)
        self.assertGreaterEqual(intervals[0][0], 0.05)
        self.assertLess(intervals[0][1], 0.12)

    def test_expired_cancel_grace_is_error_with_unfinished_root(self):
        """Report incomplete cleanup instead of labelling a hard stop cancelled."""
        c, fsm = self._fsm()
        fsm.executor.start(_Finish(), {})
        fsm.cancel("external")
        c.time = fsm.config.cleanup_seconds + 0.1
        command = fsm.tick(c.observe(), 1 / 60)
        self.assertEqual(fsm.state, RemovalTaskState.ERROR)
        self.assertTrue(fsm.executor.action.active)
        self.assertEqual(command, c.hold_command())
        self.assertIn("cleanup_incomplete", fsm.reason)

    def test_done_without_material_progress_does_not_reset_stall_counter(self):
        """Count repeated normal action completion without measured progress."""
        _, fsm = self._fsm()
        fsm.state = RemovalTaskState.PULL
        for _ in range(3):
            self._result(fsm, SkillStatus.DONE, SkillOutcome.EXPOSED)
        self.assertEqual(fsm.blackboard["no_progress"], 3)

    def test_real_pull_progress_ends_previous_recovery_window(self):
        """Start a new recovery deadline only after actual material progress."""
        c, fsm = self._fsm()
        fsm.state = RemovalTaskState.PULL
        fsm.recovery_started = 0
        fsm.progress_origins["wire:0.000000000"] = [0, 0, 0.99]
        c.time = 30
        self._result(fsm, SkillStatus.DONE, SkillOutcome.EXPOSED)
        self.assertIsNone(fsm.recovery_started)
        c.time = 31
        self._result(fsm, SkillStatus.DONE, SkillOutcome.BLOCKED, reason="LOAD_WITHOUT_MATERIAL_PROGRESS")
        self.assertEqual(fsm.recovery_started, 31)
        self.assertEqual(fsm.blackboard["recovery_cause"], "LOAD_WITHOUT_MATERIAL_PROGRESS")

    def test_empty_candidates_stop_without_success(self):
        """Bound candidate refreshes and preserve the entire original target set."""
        c, fsm = self._fsm()
        original = copy.deepcopy(fsm.blackboard["original_targets"])
        with patch("cable_sim.skills._task._grasp_candidates", return_value=[]):
            for frame in range(40):
                c.time = frame / 60
                fsm.tick(c.observe(), 1 / 60)
                if fsm.terminal:
                    break
        self.assertEqual(fsm.state, RemovalTaskState.STOPPED)
        self.assertEqual(fsm.reason, "NO_GRASPABLE_TARGET")
        self.assertEqual(fsm.blackboard["original_targets"], original)

    def test_topology_change_reconsiders_failed_material_candidate(self):
        """Reassess the same material point after a new authoritative cut."""
        c, fsm = self._fsm(budget=1)
        fsm.state = RemovalTaskState.GRASP
        self._result(fsm, SkillStatus.FAILED, None, skill="GraspCable", reason="GRASP_NOT_ESTABLISHED")
        fsm.state = RemovalTaskState.SELECT
        h = GraspHandle("wire", 0.0, 0, "connector", 0)
        option = {"handle": asdict(h), "point_m": [0, 0, 1], "interval_m": [0, 0.1]}
        with patch("cable_sim.skills._task._grasp_candidates", return_value=[option]):
            fsm.tick(c.observe(), 1 / 60)
            self.assertEqual(fsm.state, RemovalTaskState.SELECT)
            c.runtime.monitor.cut_count = 1
            for frame in range(1, 21):
                c.time = frame / 60
                fsm.tick(c.observe(), 1 / 60)
                if fsm.state == RemovalTaskState.GRASP:
                    break
        self.assertEqual(fsm.state, RemovalTaskState.GRASP)

    def test_repeated_observation_cannot_accumulate_final_hold(self):
        """Reject repeated FSM ticks at an unadvanced physical time."""
        c, fsm = self._fsm()
        fsm.blackboard["pause_requested"] = True
        fsm.tick(c.observe(), 1 / 60)
        with self.assertRaisesRegex(ValueError, "ADVANCING_OBSERVATION"):
            fsm.tick(c.observe(), 1 / 60)

    def test_skipped_control_intervals_cannot_count_as_continuous_hold(self):
        """Require every 60 Hz observation rather than accepting a time jump."""
        c, fsm = self._fsm()
        fsm.blackboard["pause_requested"] = True
        fsm.tick(c.observe(), 1 / 60)
        c.time = 0.1
        with self.assertRaisesRegex(ValueError, "TASK_CONTROL_INTERVAL_SKIPPED"):
            fsm.tick(c.observe(), 1 / 60)

    def test_monitor_requires_full_task_hold_and_no_robot_support(self):
        """Reset the original three-second hold when robot support reappears."""
        c = _Context()
        c.runtime.monitor.result = {
            "fragments": [{"fragment_id": "frag", "collected": True}],
            "removed_fraction": 1.0,
            "failure": False,
            "success": False,
        }
        c.runtime.monitor.update = lambda *_: None
        c.runtime.fragments = lambda _: [
            {"fragment_id": "frag", "cable_id": "wire", "body_ids": [0], "plug_ends": [0, 1], "interval_m": [0.0, 0.5]}
        ]
        c.runtime.robots = SimpleNamespace(arms=[SimpleNamespace(bodies=[1])])
        c._component_bodies = lambda *_: [0]
        c._contacts = lambda: (np.array([], dtype=int), np.array([], dtype=int), np.array([0, 1]))
        monitor = _RemovalMonitor(c)
        c.time = 0.5
        self.assertFalse(monitor.update(verify=True)["success"])
        c.time = 2.9
        self.assertFalse(monitor.update(verify=True)["success"])
        c._contacts = lambda: (np.array([0]), np.array([1]), np.array([0, 1]))
        c.time = 3.0
        self.assertFalse(monitor.update(verify=True)["success"])
        self.assertEqual(monitor.hold, 0)
        c._contacts = lambda: (np.array([], dtype=int), np.array([], dtype=int), np.array([0, 1]))
        c.time = 6.0
        self.assertTrue(monitor.update(verify=True)["success"])
        original_observe = c.observe
        c.observe = lambda: {**original_observe(), "openings_m": [0.001, None]}
        c.time = 6.1
        self.assertFalse(monitor.update(verify=True)["success"])
        self.assertEqual(monitor.hold, 0)


if __name__ == "__main__":
    unittest.main()
