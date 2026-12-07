# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise adversarial observation/control boundaries, not physical success."""

import copy
import unittest
from dataclasses import replace

import numpy as np

from cable_sim.pull_seat import (
    DualArmPull,
    PixelObservationFrontend,
    PullSeatConfig,
    PullSeatContext,
    Seat,
    SimWrenchProxy,
    WrenchCalibration,
    WrenchObservation,
    WrenchSource,
    contact_force_on_hand,
    franka_wrench,
    summarize_trials,
)
from cable_sim.skills import GripperOperation, MoveTo, SkillOutcome, SkillStatus


def calibration():
    return WrenchCalibration("test", WrenchSource.MOCK, (0, 0, 0), 0.01, 0.0, 0.2, 0.6, 0.8, 0.03,
                             "Synthetic interface units only; not a hardware calibration")


class Robot:
    def __init__(self):
        self.time = 0.0
        self.tcp = np.array([[0, -0.04, 0.02, 0, 0, 0, 1], [0, 0.04, 0.02, 0, 0, 0, 1]], dtype=float)
        self.command = {"joint_targets": [[0.0] * 7 + [0.003] * 2 for _ in range(2)],
                        "finger_bias_N": [7.0], "load_compensation_N": [[1, 2, 3], [4, 5, 6]],
                        "cartesian_forces_N": [[1, 0, 0], [0, 0, 1]], "blade_angle_rad": None}
        self.moves = {}

    def observe(self):
        return {"time_s": self.time, "tcp": self.tcp.tolist(), "arm_speed_m_s": [0, 0],
                "openings_m": [q[-1] for q in self.command["joint_targets"]],
                "routing": {"Y1": {"retained": True}}, "rod_tension_N": 999}

    def hold_command(self):
        return copy.deepcopy(self.command)

    def move(self, command, arm, target, dt, **kwargs):
        self.moves[arm] = np.asarray(target).copy()
        command["joint_targets"][arm][:3] = np.asarray(target)[:3].tolist()
        return {"arrived": True, "blocked": False}

    def step(self, command, dt=0.02):
        self.command = copy.deepcopy(command)
        for arm, target in self.moves.items():
            self.tcp[arm] = target
        self.moves.clear()
        self.time += dt


def vision(robot):
    return {"source": "replay", "captured_at_s": robot.time, "valid": True, "frame": "world",
            "calibration_version": "pixels-v1", "episode_id": "e", "target_id": "segment", "fixture_id": "Y1",
            "fixture_pose": [0, 0, 0, 0, 0, 0, 1], "straightness": 1.0, "confidence": 1.0,
            "depth_observable": True, "retained": True,
            "line_points_m": [[0, -0.014, 0], [0, 0.014, 0]],
            "grasps": [{"valid": True, "candidate": True, "relative_slip_m": 0, "confidence": 1.0}] * 2,
            "marker_points_m": [robot.tcp[0, :3].tolist(), robot.tcp[1, :3].tolist(), [0, 0.02, 0]]}


def goal(robot):
    pressed = robot.tcp.copy()
    pressed[:, 2] -= 0.004
    exit_pose = pressed[0].copy()
    exit_pose[0] += 0.04
    next_pose = pressed[1].copy()
    next_pose[1] += 0.02
    return {"episode_id": "e", "target_id": "segment", "fixture_id": "Y1", "visual_calibration_version": "pixels-v1",
            "tension_direction_world": [0, -1, 0], "press_direction_world": [0, 0, -1],
            "grasp_poses": robot.tcp.tolist(), "grasp_verify_poses": robot.tcp.tolist(),
            "align_poses": robot.tcp.tolist(), "main_already_holding": True,
            "seat_waypoints": [pressed.tolist()], "helper_exit_pose": exit_pose.tolist(),
            "next_main_pose": next_pose.tolist(), "channel_axis_world": [0, 1, 0], "allow_axial_slide": True}


class PullSeatTests(unittest.TestCase):
    def setUp(self):
        self.robot = Robot()
        self.v = None
        self.force = [0, -0.4, 0]
        self.valid = True
        self.config = replace(PullSeatConfig(), stable_s=0.06, observation_timeout_s=0.1)
        self.c = PullSeatContext(self.robot, feedback_mode="vision_torque", comparison_mode="pull_gate_only",
                                vision_provider=lambda o: copy.deepcopy(self.v or vision(self.robot)),
                                wrench_provider=lambda o: [WrenchObservation(
                                    WrenchSource.MOCK, self.valid, self.robot.time, "world", "test", tuple(self.force),
                                    near_singular=False)] * 2,
                                calibration=calibration(), config=self.config)

    def tick(self, action):
        result = action.tick(self.c, self.c.observe(), 0.02)
        self.robot.step(result.command)
        return result

    def ready(self):
        action = DualArmPull().start(self.c, goal(self.robot))
        for _ in range(60):
            result = self.tick(action)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.outcome, SkillOutcome.READY_FOR_SEAT, result.reason)
        return action

    def test_pull_holds_existing_main_and_other_channels(self):
        """Keep main grip and compensation when emitting READY_FOR_SEAT."""
        self.ready()
        self.assertLess(self.robot.command["joint_targets"][1][-1], 0.015)
        self.assertEqual(self.robot.command["finger_bias_N"], [7.0])
        self.assertEqual(self.robot.command["load_compensation_N"], [[1, 2, 3], [4, 5, 6]])
        self.assertIsNotNone(self.c.ready)

    def test_no_truth_or_force_access_in_vision_only(self):
        """Make force provider and privileged fields inaccessible to vision-only control."""
        def forbidden(_):
            raise AssertionError("force accessed")
        c = PullSeatContext(self.robot, feedback_mode="vision_only", comparison_mode="pull_gate_only",
                            vision_provider=lambda o: vision(self.robot), wrench_provider=forbidden)
        observation = c.observe()
        self.assertNotIn("wrenches", observation)
        self.assertNotIn("routing", observation)
        self.assertNotIn("rod_tension_N", observation)

    def test_ready_rejects_reset_target_and_expiration(self):
        """Reject stale or differently targeted handoff tokens before motion."""
        for change in ("episode_id", "target_id", "fixture_id", "age"):
            self.setUp()
            self.ready()
            g = goal(self.robot)
            if change == "age":
                self.robot.time += 1
            else:
                g[change] = "changed"
            action = Seat().start(self.c, g)
            self.assertIsNotNone(action.pending)
            self.assertEqual(action.pending[2], "READY_FOR_SEAT_INVALID")
            self.assertIsNone(self.c.ready)

    def test_unavailable_wrench_stops_then_fails(self):
        """Hold all targets during missing force and fail after the fixed grace."""
        action = DualArmPull().start(self.c, goal(self.robot))
        self.valid = False
        for _ in range(30):
            result = self.tick(action)
            self.assertFalse(self.robot.moves)
            if result.status == SkillStatus.FAILED:
                break
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertIn("OBSERVATION_UNAVAILABLE", result.reason)

    def test_same_exposure_cannot_satisfy_dwell(self):
        """Refuse stable-window credit for repeated camera exposures."""
        action = DualArmPull().start(self.c, goal(self.robot))
        self.v = vision(self.robot)
        for _ in range(4):
            self.tick(action)
        self.assertEqual(action.stable, 0)
        self.assertIsNone(self.c.ready)

    def test_overload_unloads_with_cumulative_limit(self):
        """Reduce separation on overload without resetting the correction budget."""
        self.ready()
        action = DualArmPull().start(self.c, goal(self.robot))
        action.phase = "TENSION"
        action.correction_m = self.config.max_correction_path_m - 0.00001
        self.force = [0, -1, 0]
        self.tick(action)
        self.tick(action)
        self.assertEqual(action.pending[2], "CUMULATIVE_CORRECTION_LIMIT")

    def test_seat_releases_helper_before_probe(self):
        """Verify no effective proof pull is claimed with stationary material."""
        self.ready()
        seat = Seat().start(self.c, goal(self.robot))
        phases = []
        for _ in range(700):
            result = self.tick(seat)
            phases.append(result.phase_id)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertIn("RELEASE_HELPER", phases)
        self.assertIn("WITHDRAW_HELPER", phases)
        self.assertIn("PROBE", phases)
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "PROBE_SLACK_OR_NO_TRANSMISSION")
        self.assertGreater(self.robot.command["joint_targets"][0][-1], 0.025)
        self.assertLess(self.robot.command["joint_targets"][1][-1], 0.015)

    def test_seat_needs_transmission_and_retention(self):
        """Require observed local motion and retention after removing support."""
        self.ready()
        seat = Seat().start(self.c, goal(self.robot))
        for _ in range(700):
            self.v = vision(self.robot)
            if hasattr(seat, "probe_start_tcp"):
                dy = self.robot.tcp[1, 1] - seat.probe_start_tcp[1]
                self.v["marker_points_m"][2][1] += dy
            result = self.tick(seat)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.outcome, SkillOutcome.SEATED, result.reason)
        self.assertEqual(result.metrics["audit_seated"], "unknown")

    def test_out_of_channel_is_failure(self):
        """Reject geometric escape even with normal force estimates."""
        self.ready()
        seat = Seat().start(self.c, goal(self.robot))
        for _ in range(600):
            self.v = vision(self.robot)
            if seat.phase == "PROBE":
                self.v["retained"] = False
            result = self.tick(seat)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.reason, "CABLE_LEFT_CHANNEL")

    def test_press_and_tension_are_independent(self):
        """Pause on press resistance without interpreting it as axial pretension."""
        self.c.comparison_mode = type(self.c.comparison_mode)("full_feedback")
        self.ready()
        seat = Seat().start(self.c, goal(self.robot))
        self.tick(seat)
        self.force = [0, -0.4, -1.2]
        result = self.tick(seat)
        self.assertTrue(result.metrics["press_paused"])
        self.assertAlmostEqual(result.metrics["T_hat_N"], 0.4)
        self.assertEqual(seat.offset, 0)

    def test_cancel_clears_handoff_and_keeps_grips(self):
        """Cancel through bounded cleanup without dropping a held cable."""
        self.ready()
        seat = Seat().start(self.c, goal(self.robot))
        seat.cancel(self.c, "operator")
        for _ in range(20):
            result = self.tick(seat)
            if result.status != SkillStatus.RUNNING:
                break
        self.assertEqual(result.status, SkillStatus.CANCELLED)
        self.assertIsNone(self.c.ready)
        self.assertTrue(all(q[-1] < 0.015 for q in result.command["joint_targets"]))

    def test_group_move_preserves_both_grippers(self):
        """Move both arms through the established MoveTo command contract."""
        target = self.robot.tcp.copy()
        target[:, 2] += 0.002
        action = MoveTo().start(self.c, {"arms": [0, 1], "target_poses": target.tolist()})
        for _ in range(50):
            result = self.tick(action)
            if result.status == SkillStatus.DONE:
                break
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertEqual([q[-1] for q in result.command["joint_targets"]], [0.003, 0.003])

    def test_gripper_completion_does_not_claim_grasp(self):
        """Return only actuator arrival for a gripper operation."""
        action = GripperOperation().start(self.c, {"arm": 0, "operation": "open"})
        for _ in range(20):
            result = self.tick(action)
            if result.status == SkillStatus.DONE:
                break
        self.assertEqual(result.outcome, SkillOutcome.REACHED)
        self.assertEqual(result.command["joint_targets"][1][-1], 0.003)


class SensorTests(unittest.TestCase):
    def test_franka_semantics_and_singular_zero(self):
        """Rotate official external estimates and invalidate singular zero signals."""
        options = {"captured_at_s": 1, "rotation_world_from_base": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                   "calibration_version": "real", "load_verified": True, "near_singular": False,
                   "clock_verified": True}
        w = franka_wrench({"O_F_ext_hat_K": [1, 0, 0, 0, 0, 0]}, **options)
        self.assertTrue(w.valid)
        self.assertEqual(w.force_N, (0, 1, 0))
        self.assertFalse(franka_wrench({"tau_J": [10] * 7}, **options).valid)
        self.assertTrue(franka_wrench({"O_F_ext_hat_K": [0] * 6}, **options).valid)
        options["near_singular"] = True
        self.assertFalse(franka_wrench({"O_F_ext_hat_K": [0] * 6}, **options).valid)

    def test_force_projection_ignores_transverse_load(self):
        """Project signed axial resistance independently of transverse loading."""
        w = WrenchObservation(WrenchSource.MOCK, True, 0, "world", "test", (20, -0.4, 0), near_singular=False)
        self.assertAlmostEqual(calibration().project(w, [0, -1, 0]), 0.4)
        with self.assertRaises(ValueError):
            replace(calibration(), noise_std_N=0.2)

    def test_contact_proxy_delay_sign_and_internal_cancellation(self):
        """Use physical hand-boundary forces with explicit sign and sample delay."""
        force = contact_force_on_hand([0, 0, 2], [1, 2, 3], [[1, 0, 0], [0, 2, 0], [0, 99, 0]],
                                      [10, -1, 11, 11], [10, 11])
        np.testing.assert_allclose(force, [1, 0, 0])
        proxy = SimWrenchProxy(calibration_version="sim", bias_N=[0, 0, 0], noise_std_N=0,
                              filter_tau_s=0, delay_s=0.02)
        self.assertFalse(proxy.sample([0, 0.4, 0], 0).valid)
        w = proxy.sample([0, 0.6, 0], 0.02)
        self.assertEqual(w.captured_at_s, 0)
        self.assertEqual(w.force_N, (0, -0.4, 0))

    def test_pixel_frontend_reads_depth_instead_of_projection_only(self):
        """Distinguish matching image silhouettes at different channel depths."""
        camera = {"intrinsics_px": [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
                  "world_to_camera": np.eye(4).tolist()}
        frontend = PixelObservationFrontend(camera=camera, calibration_version="p", rgb_lower=[200, 50, 0],
                                            rgb_upper=[255, 150, 80], roi_world_m=[[-1, -1, 0.5], [1, 1, 2]],
                                            fixture_pose=[0, 0, 1, 0, 0, 0, 1],
                                            region_fixture_m=[[-0.02, -0.2, -0.02], [0.02, 0.2, 0.02]])
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[15:50, 31:34] = [230, 100, 30]
        kw = dict(source="replay", episode_id="e", target_id="s", fixture_id="Y",
                  tcp=[[0, 0, 1, 0, 0, 0, 1]] * 2, openings_m=[0.003] * 2)
        v = frontend.observe(rgb, np.ones((64, 64)), captured_at_s=0, **kw)
        self.assertTrue(v["valid"])
        self.assertTrue(v["retained"])
        v = frontend.observe(rgb, np.full((64, 64), 1.1), captured_at_s=1, **kw)
        self.assertFalse(v["retained"])
        v = frontend.observe(rgb, np.full((64, 64), np.nan), captured_at_s=2, **kw)
        self.assertFalse(v["valid"])

    def test_audit_counts_unknowns_failures_and_false_declarations(self):
        """Keep every unique start in denominators and report audit uncertainty."""
        rows = [{"trial_id": str(i), "feedback_mode": "vision_torque", "comparison_mode": "pull_gate_only",
                 "pull_ready": i > 0, "declared_seated": i > 0, "audit_seated": a}
                for i, a in enumerate([False, True, False, "unknown"])]
        result = summarize_trials(rows)
        self.assertEqual(result["N_started"], 4)
        self.assertEqual(result["N_seated_after_verify"], 1)
        self.assertEqual(result["N_false_declarations"], 1)
        self.assertEqual(result["audit_coverage"], 0.75)
        self.assertIsNone(result["success_rate"])
        self.assertEqual(result["success_rate_bounds"], [0.25, 0.5])
        with self.assertRaises(ValueError):
            summarize_trials(rows + [rows[0]])
        self.assertIsNone(summarize_trials([])["conditional_success_rate"])


if __name__ == "__main__":
    unittest.main()
