# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded observation-driven skills; only the existing runner submits control."""

import copy
import math
from dataclasses import dataclass

import numpy as np

from cable_sim.skills import CableSkill, SkillOutcome, SkillStatus

from ._pull_seat_observation import ComparisonMode, FeedbackMode


def _poses(value, *, count=2):
    value = np.asarray(value, dtype=float)
    if (value.shape != (count, 7) or not np.isfinite(value).all()
            or not np.allclose(np.linalg.norm(value[:, 3:], axis=1), 1, atol=1e-5)):
        raise ValueError("INVALID_PLANNED_POSES")
    return value.copy()


def _unit(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or not np.isclose(np.linalg.norm(value), 1):
        raise ValueError("INVALID_WORLD_DIRECTION")
    return value


@dataclass(frozen=True)
class PullSeatConfig:
    """Experimental fixed motion/observation budgets in SI units.

    Force thresholds are supplied separately by empirical WrenchCalibration.
    These conservative software limits are not a hardware calibration.
    """

    speed_m_s: float = 0.008
    correction_speed_m_s: float = 0.002
    max_separation_increase_m: float = 0.012
    max_correction_path_m: float = 0.018
    max_motion_path_m: float = 0.5
    max_seat_path_m: float = 0.05
    max_observation_age_s: float = 0.12
    max_sync_error_s: float = 0.04
    observation_timeout_s: float = 0.6
    timeout_s: float = 25.0
    stable_s: float = 0.25
    ready_lifetime_s: float = 0.5
    straightness_min: float = 0.985
    arrival_tolerance_m: float = 0.001
    probe_distance_m: float = 0.006
    probe_transmission_min_m: float = 0.002
    helper_clearance_m: float = 0.025
    slip_limit_m: float = 0.004
    confidence_min: float = 0.7
    open_m: float = 0.035
    closed_m: float = 0.003

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in self.__dict__.values()):
            raise ValueError("INVALID_PULL_SEAT_LIMIT")
        if (not 0 < self.straightness_min <= 1 or not 0 < self.confidence_min <= 1
                or self.probe_distance_m <= self.probe_transmission_min_m
                or self.closed_m >= self.open_m or self.max_sync_error_s > self.max_observation_age_s):
            raise ValueError("INCONSISTENT_PULL_SEAT_LIMITS")


class PullSeatContext:
    """Experimental opt-in adapter over an existing command/Move context.

    The runner supplies vision and wrench providers, then calls observe,
    skill.tick, base.apply and base.advance exactly once per interval. This
    adapter exposes no material/contact truth and never applies or steps.
    The vision_only branch does not invoke the wrench provider.
    """

    supported_skills = frozenset({"DualArmPull", "Seat", "MoveTo", "GripperOperation"})

    def __init__(self, base, *, feedback_mode, comparison_mode, vision_provider, wrench_provider=None,
                 calibration=None, config=None):
        self.base = base
        self.feedback_mode, self.comparison_mode = FeedbackMode(feedback_mode), ComparisonMode(comparison_mode)
        self.vision_provider, self.wrench_provider = vision_provider, wrench_provider
        self.calibration, self.config = calibration, config or PullSeatConfig()
        self.ready = None
        if self.feedback_mode == FeedbackMode.VISION_TORQUE and (calibration is None or wrench_provider is None):
            raise ValueError("VISION_TORQUE_REQUIRES_CALIBRATION_AND_PROVIDER")
        if calibration is not None and self.config.speed_m_s * calibration.delay_s > self.config.arrival_tolerance_m:
            raise ValueError("FILTER_DELAY_EXCEEDS_MOTION_MARGIN")

    @property
    def time(self):
        return self.base.time

    def hold_command(self):
        return copy.deepcopy(self.base.hold_command())

    def observe(self):
        raw = self.base.observe()
        row = {k: copy.deepcopy(raw[k]) for k in ("time_s", "tcp", "openings_m", "arm_speed_m_s")}
        row["vision"] = self.vision_provider(row)
        row["feedback_mode"] = self.feedback_mode.value
        if self.feedback_mode == FeedbackMode.VISION_TORQUE:
            row["wrenches"] = self.wrench_provider(row)
        self._current = row
        return row

    def resolve_motion(self, goal):
        if goal.get("frame", "world") != "world":
            raise ValueError("PULL_SEAT_REQUIRES_WORLD_POSE")
        return _poses([goal["target_pose"]], count=1)[0]

    def move(self, command, arm, target, dt, *, speed=None):
        speed = self.config.speed_m_s if speed is None else min(speed, self.config.speed_m_s)
        actual = np.asarray(self._current["tcp"][arm], dtype=float)
        target = _poses([target], count=1)[0]
        delta = target[:3] - actual[:3]
        guide = actual.copy()
        guide[:3] += delta * min(1, speed * dt / max(np.linalg.norm(delta), 1e-12))
        # Orientation targets are interpolated so a short translation does not
        # hide an unbounded rotation in the legacy Z context's Move.
        from cable_sim._data_cable_geometry import slerp  # noqa: PLC0415

        angle = 2 * np.arccos(np.clip(abs(actual[3:] @ target[3:]), 0, 1))
        guide[3:] = slerp(actual[3:], target[3:], min(1, 0.2 * dt / max(angle, 1e-12)))
        result = self.base.move(command, arm, guide, dt, speed=speed)
        result["arrived"] = (np.linalg.norm(delta) <= self.config.arrival_tolerance_m and angle < 0.06)
        return result

    def gripper(self, command, arm, *, close):
        """Set only the two Franka finger targets; report no grasp success."""
        joints = command["joint_targets"][arm]
        if len(joints) != 9:
            raise ValueError("PARALLEL_FRANKA_GRIPPER_REQUIRED")
        joints[7:] = [self.config.closed_m if close else self.config.open_m] * 2
        # Preserve all other arm and compensation channels. Opening clears only
        # the corresponding existing closing-bias channel if it exists.
        if not close:
            bias = command.get("finger_bias_N", [])
            if len(bias) == 2:
                bias[arm] = 0.0
            elif len(bias) == 1 and arm == 1:
                bias[0] = 0.0


class _ObservedSkill(CableSkill):
    def _start(self, c):
        self.cfg = c.config
        self.mode, self.comparison = c.feedback_mode, c.comparison_mode
        self.identity = tuple(self.goal[k] for k in ("episode_id", "target_id", "fixture_id"))
        if any(not isinstance(k, str) or not k for k in self.identity):
            raise ValueError("INVALID_TARGET_IDENTITY")
        self.main = int(self.goal.get("main_arm", 1))
        self.helper = 1 - self.main
        self.force_arm = int(self.goal.get("force_arm", self.helper))
        if self.main not in (0, 1) or self.force_arm not in (0, 1):
            raise ValueError("INVALID_ARM")
        self.tension_direction = _unit(self.goal["tension_direction_world"])
        self.press_direction = _unit(self.goal["press_direction_world"])
        self.timeout = min(self.timeout, self.cfg.timeout_s)
        self.missing_since, self.last_capture = None, None
        self.path_m, self.correction_m = 0.0, 0.0
        self.previous_tcp = None
        self.window_entered = False
        self.metrics.update(feedback_mode=self.mode.value, comparison_mode=self.comparison.value)

    def _feedback(self, c, o):
        if c.feedback_mode != self.mode or c.comparison_mode != self.comparison:
            self.fail(c, "FEEDBACK_MODE_CHANGED")
            return False
        c._current = o
        tcp = _poses(o["tcp"])
        if self.previous_tcp is not None:
            self.path_m += float(np.linalg.norm(tcp[:, :3] - self.previous_tcp[:, :3], axis=1).sum())
        self.previous_tcp = tcp
        self.metrics.update(path_m=self.path_m, correction_path_m=self.correction_m)
        if self.path_m > self.cfg.max_motion_path_m:
            self.fail(c, "TOTAL_MOTION_LIMIT")
            return False
        v = o["vision"]
        identity = tuple(v[k] for k in ("episode_id", "target_id", "fixture_id"))
        if identity != self.identity:
            c.ready = None
            self.fail(c, "EPISODE_OR_TARGET_CHANGED")
            return False
        if (v.get("calibration_version") != self.goal["visual_calibration_version"]
                or v.get("frame") != "world"):
            c.ready = None
            self.fail(c, "VISUAL_FRAME_OR_CALIBRATION_CHANGED")
            return False
        stamp = v["captured_at_s"]
        fresh = (np.isfinite(stamp) and 0 <= c.time - stamp <= self.cfg.max_observation_age_s)
        usable = (v["valid"] and fresh and v.get("source") in ("real_camera", "render", "replay")
                  and v.get("confidence", 0) >= self.cfg.confidence_min
                  and v.get("depth_observable", False))
        self.tension = self.press = None
        if self.mode == FeedbackMode.VISION_TORQUE:
            try:
                w = o["wrenches"][self.force_arm]
                age = c.time - w.captured_at_s
                if not np.isfinite(age) or not 0 <= age <= self.cfg.max_observation_age_s:
                    raise ValueError("WRENCH_STALE")
                if abs(stamp - w.captured_at_s) > self.cfg.max_sync_error_s:
                    raise ValueError("VISION_WRENCH_UNSYNCHRONIZED")
                # Robot pose/directions are world-referenced and must also be
                # time-aligned. No estimate from a different posture is reused.
                if age > self.cfg.max_sync_error_s:
                    raise ValueError("POSE_WRENCH_UNSYNCHRONIZED")
                self.tension = c.calibration.project(w, self.tension_direction)
                self.press = c.calibration.project(w, self.press_direction)
                self.metrics.update(T_hat_N=self.tension, F_press_hat_N=self.press,
                                    wrench_source=w.source.value, force_arm=self.force_arm)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                usable = False
                self.metrics["observation_issue"] = str(exc)
        if not usable:
            self.stable = 0.0
            self.window_entered = False
            self.metrics.setdefault("observation_issue", "VISION_INVALID_OR_STALE")
            self.missing_since = c.time if self.missing_since is None else self.missing_since
            if c.time - self.missing_since >= self.cfg.observation_timeout_s:
                c.ready = None
                self.fail(c, "OBSERVATION_UNAVAILABLE:" + self.metrics["observation_issue"])
            return False
        self.missing_since = None
        # Re-reading one exposure cannot build a stable window.
        self.sample_dt = (0.0 if self.last_capture is None else
                          max(0.0, min(self.feedback_dt, stamp - self.last_capture)))
        if self.last_capture is not None and stamp < self.last_capture:
            self.fail(c, "CAMERA_TIME_REVERSED")
            return False
        self.last_capture = stamp
        self.metrics.pop("observation_issue", None)
        return True

    def _held(self, o, arm):
        g = o["vision"]["grasps"][arm]
        slip = g.get("relative_slip_m")
        return (g["valid"] and g.get("confidence", 0) >= self.cfg.confidence_min
                and slip is not None and np.isfinite(slip) and slip < self.cfg.slip_limit_m
                and o["openings_m"][arm] < 0.015)

    def _stable(self, condition):
        self.stable = self.stable + self.sample_dt if condition else 0.0
        return self.stable >= self.cfg.stable_s

    def _move(self, c, o, cmd, targets, dt, arms=(0, 1)):
        errors = [c.move(cmd, a, targets[a], dt, speed=self.cfg.speed_m_s) for a in arms]
        if any(e["blocked"] for e in errors):
            self.fail(c, "MOVE_BLOCKED")
            return False
        return all(e["arrived"] for e in errors)

    def _correction(self, c, sign):
        amount = self.cfg.correction_speed_m_s * self.sample_dt
        if self.correction_m + amount > self.cfg.max_correction_path_m:
            self.fail(c, "CUMULATIVE_CORRECTION_LIMIT")
            return 0.0
        self.correction_m += amount
        return sign * amount

    def _cleanup(self, c, o, dt, cmd):
        c.ready = None
        super()._cleanup(c, o, dt, cmd)


class DualArmPull(_ObservedSkill):
    """Experimental vision/torque Pull; finish while retaining both grasps."""

    def _start(self, c):
        super()._start(c)
        c.ready = None
        self.grasp_poses = _poses(self.goal["grasp_poses"])
        self.verify_poses = _poses(self.goal["grasp_verify_poses"])
        self.targets = _poses(self.goal["align_poses"])
        self.initial_separation = np.linalg.norm(self.targets[1, :3] - self.targets[0, :3])
        self.separation_delta = 0.0
        self.closing = set()
        self.main_already_holding = bool(self.goal.get("main_already_holding", False))
        self.transition(c, "ACQUIRE")

    def _tick(self, c, o, dt, cmd):
        if not self._feedback(c, o):
            return
        v = o["vision"]
        if self.main_already_holding and not self._held(o, self.main):
            self.fail(c, "EXISTING_MAIN_GRASP_LOST")
            return
        if self.phase == "ACQUIRE":
            for arm in (0, 1):
                if self._held(o, arm):
                    continue
                candidate = v["grasps"][arm].get("candidate", False)
                if candidate:
                    self.closing.add(arm)
                    continue
                if arm not in self.closing:
                    c.gripper(cmd, arm, close=False)
                    reached = self._move(c, o, cmd, self.grasp_poses, dt, (arm,))
                    if reached:
                        self.closing.add(arm)
                if arm in self.closing:
                    c.gripper(cmd, arm, close=True)
            if all(self._held(o, arm) or v["grasps"][arm].get("candidate", False) for arm in (0, 1)):
                self.transition(c, "VERIFY_GRASPS")
        elif self.phase == "VERIFY_GRASPS":
            # A small upper-level lift supplies visual cable/TCP co-motion
            # evidence; gripper closure alone never establishes a valid grasp.
            moving = tuple(a for a in (0, 1) if not (a == self.main and self.main_already_holding))
            reached = self._move(c, o, cmd, self.verify_poses, dt, moving)
            if self._stable(reached and all(self._held(o, a) for a in (0, 1))):
                self.transition(c, "ALIGN")
        else:
            if not all(self._held(o, a) for a in (0, 1)):
                self.fail(c, "GRASP_LOST")
                return
            if self.phase == "ALIGN":
                if self._move(c, o, cmd, self.targets, dt):
                    self.transition(c, "TENSION")
            elif self.phase == "TENSION":
                straight = v["straightness"] >= self.cfg.straightness_min
                window = True
                step = 0.0
                if self.mode == FeedbackMode.VISION_TORQUE:
                    cal = c.calibration
                    # Enter the inner band; stay within the outer window. An
                    # excursion clears dwell before any bounded unloading.
                    margin = 0 if self.window_entered else cal.hysteresis_N
                    window = cal.tension_low_N + margin <= self.tension <= cal.tension_high_N - margin
                    self.window_entered = window
                    if self.tension > cal.tension_high_N:
                        step = self._correction(c, -1)
                    elif self.tension < cal.tension_low_N:
                        step = self._correction(c, 1)
                elif not straight:
                    step = self._correction(c, 1)
                if self.phase == "CLEANUP":
                    return
                if step:
                    new = self.separation_delta + step
                    if abs(new) > self.cfg.max_separation_increase_m:
                        self.fail(c, "SEPARATION_LIMIT")
                        return
                    self.separation_delta = new
                    # The projected resistance direction belongs to force_arm.
                    self.targets[self.force_arm, :3] += step * self.tension_direction / 2
                    self.targets[1 - self.force_arm, :3] -= step * self.tension_direction / 2
                self.metrics["separation_delta_m"] = self.separation_delta
                reached = self._move(c, o, cmd, self.targets, dt)
                if self._stable(straight and window and reached):
                    c.ready = {"identity": self.identity, "time_s": c.time,
                               "last_capture_s": self.last_capture, "instance_id": self.instance_id,
                               "feedback_mode": self.mode.value, "comparison_mode": self.comparison.value,
                               "visual_calibration_version": v["calibration_version"],
                               "force_calibration_version": None if c.calibration is None else c.calibration.version,
                               "main_arm": self.main, "force_arm": self.force_arm,
                               "fixture_pose": copy.deepcopy(v["fixture_pose"])}
                    self.finish(SkillStatus.DONE, SkillOutcome.READY_FOR_SEAT)


class Seat(_ObservedSkill):
    """Experimental bounded press, helper withdrawal and observed proof pull."""

    def _start(self, c):
        super()._start(c)
        ready = c.ready
        if (ready is None or tuple(ready["identity"]) != self.identity
                or not 0 <= c.time - ready["time_s"] <= self.cfg.ready_lifetime_s
                or c.time - ready["last_capture_s"] > self.cfg.max_observation_age_s
                or ready["feedback_mode"] != self.mode.value or ready["comparison_mode"] != self.comparison.value
                or ready["visual_calibration_version"] != self.goal["visual_calibration_version"]
                or ready["main_arm"] != self.main or ready["force_arm"] != self.force_arm
                or ready["force_calibration_version"] != (None if c.calibration is None else c.calibration.version)):
            c.ready = None
            raise ValueError("READY_FOR_SEAT_INVALID")
        self.ready = copy.deepcopy(ready)
        c.ready = None  # Single use, including cancellation and failed starts.
        self.waypoints = [_poses(p) for p in self.goal["seat_waypoints"]]
        if not self.waypoints:
            raise ValueError("SEAT_TRAJECTORY_EMPTY")
        self.exit_pose = _poses([self.goal["helper_exit_pose"]], count=1)[0]
        self.next_pose = _poses([self.goal["next_main_pose"]], count=1)[0]
        self.waypoint = 0
        self.offset = 0.0
        self.seat_origin = None
        self.seat_path = 0.0
        self.previous_seat_tcp = None
        self.transition(c, "ENTRY")

    def _retained(self, o):
        v = o["vision"]
        return bool(v["retained"] and v["depth_observable"])

    def _tick(self, c, o, dt, cmd):
        if not self._feedback(c, o):
            return
        if not self._held(o, self.main):
            self.fail(c, "MAIN_GRASP_LOST")
            return
        if not np.allclose(o["vision"]["fixture_pose"], self.ready["fixture_pose"], atol=1e-5):
            self.fail(c, "FIXTURE_POSE_CHANGED")
            return
        if self.phase in ("ENTRY", "PRESS") and not self._held(o, self.helper):
            self.fail(c, "HELPER_GRASP_LOST")
            return
        if self.phase == "ENTRY":
            self.seat_origin = _poses(o["tcp"])
            route = [self.seat_origin, *self.waypoints]
            path = sum(np.linalg.norm(b[:, :3] - a[:, :3], axis=1).sum()
                       for a, b in zip(route[:-1], route[1:], strict=True))
            if path > self.cfg.max_seat_path_m:
                self.fail(c, "SEAT_PLANNED_TRAVEL_LIMIT")
                return
            self.transition(c, "PRESS")
        elif self.phase == "PRESS":
            tcp = _poses(o["tcp"])
            if self.previous_seat_tcp is not None:
                self.seat_path += float(np.linalg.norm(tcp[:, :3] - self.previous_seat_tcp[:, :3], axis=1).sum())
            self.previous_seat_tcp = tcp
            if self.seat_path > self.cfg.max_seat_path_m:
                self.fail(c, "SEAT_ACTUAL_TRAVEL_LIMIT")
                return
            targets = self.waypoints[self.waypoint].copy()
            if self.mode == FeedbackMode.VISION_TORQUE and self.comparison == ComparisonMode.FULL_FEEDBACK:
                if self.press > c.calibration.press_limit_N:
                    self.stable = 0
                    self.metrics["press_paused"] = True
                    if c.time - self.entered > self.cfg.observation_timeout_s:
                        self.fail(c, "PRESS_RESISTANCE_OR_NO_PROGRESS")
                    return
                self.metrics["press_paused"] = False
                step = 0.0
                if self.tension > c.calibration.tension_high_N:
                    step = self._correction(c, -1)
                elif self.tension < c.calibration.tension_low_N:
                    step = self._correction(c, 1)
                if self.phase == "CLEANUP":
                    return
                self.offset += step
                if abs(self.offset) > self.cfg.max_separation_increase_m:
                    self.fail(c, "SEAT_SEPARATION_LIMIT")
                    return
                targets[self.force_arm, :3] += self.offset * self.tension_direction / 2
                targets[1 - self.force_arm, :3] -= self.offset * self.tension_direction / 2
            reached = self._move(c, o, cmd, targets, dt)
            if reached:
                self.waypoint += 1
                if self.waypoint == len(self.waypoints):
                    self.transition(c, "RELEASE_HELPER")
        elif self.phase == "RELEASE_HELPER":
            c.gripper(cmd, self.helper, close=False)
            if o["openings_m"][self.helper] > 0.025:
                self.transition(c, "WITHDRAW_HELPER")
        elif self.phase == "WITHDRAW_HELPER":
            targets = _poses(o["tcp"])
            targets[self.helper] = self.exit_pose
            reached = self._move(c, o, cmd, targets, dt, (self.helper,))
            if reached:
                line = np.asarray(o["vision"]["line_points_m"])
                clearance = np.min(np.linalg.norm(line - np.asarray(o["tcp"][self.helper])[:3], axis=1))
                if clearance < self.cfg.helper_clearance_m:
                    self.fail(c, "HELPER_SUPPORT_NOT_CLEARED")
                    return
                witness = o["vision"]["marker_points_m"]
                if len(witness) < 3 or witness[2] is None:
                    self.fail(c, "NO_LOCAL_PROBE_WITNESS")
                    return
                self.probe_start_tcp = np.asarray(o["tcp"][self.main])
                delta = self.next_pose[:3] - self.probe_start_tcp[:3]
                length = np.linalg.norm(delta)
                if length < self.cfg.probe_distance_m:
                    self.fail(c, "NO_EFFECTIVE_NEXT_MOVE_PREFIX")
                    return
                self.probe_direction = delta / length
                self.probe_pose = self.probe_start_tcp.copy()
                self.probe_pose[:3] += self.cfg.probe_distance_m * self.probe_direction
                self.probe_witness = np.asarray(witness[2])
                if not self._retained(o):
                    self.fail(c, "NOT_IN_CHANNEL_AFTER_RELEASE")
                    return
                self.transition(c, "PROBE")
        elif self.phase in ("PROBE", "VERIFY_HOLD"):
            line = np.asarray(o["vision"]["line_points_m"])
            clearance = np.min(np.linalg.norm(line - np.asarray(o["tcp"][self.helper])[:3], axis=1))
            if o["openings_m"][self.helper] < 0.025 or clearance < self.cfg.helper_clearance_m:
                self.fail(c, "HELPER_SUPPORT_REAPPEARED")
                return
            if not self._retained(o):
                self.fail(c, "CABLE_LEFT_CHANNEL")
                return
            markers = o["vision"]["marker_points_m"]
            if len(markers) < 3 or markers[2] is None:
                self.fail(c, "PROBE_WITNESS_LOST")
                return
            tcp_delta = np.asarray(o["tcp"][self.main])[:3] - self.probe_start_tcp[:3]
            witness_delta = np.asarray(markers[2]) - self.probe_witness
            transmitted = float(witness_delta @ self.probe_direction)
            axial = float(witness_delta @ _unit(self.goal["channel_axis_world"]))
            transverse = float(np.linalg.norm(witness_delta - axial * _unit(self.goal["channel_axis_world"])))
            self.metrics.update(probe_tcp_m=float(tcp_delta @ self.probe_direction),
                                probe_transmitted_m=transmitted, channel_axial_motion_m=axial,
                                channel_transverse_motion_m=transverse)
            if not self.goal.get("allow_axial_slide", False) and abs(axial) > self.cfg.probe_transmission_min_m:
                self.fail(c, "AXIAL_SLIDE_FORBIDDEN")
                return
            targets = _poses(o["tcp"])
            targets[self.main] = self.probe_pose
            reached = self._move(c, o, cmd, targets, dt, (self.main,))
            evidence = (reached and tcp_delta @ self.probe_direction >= self.cfg.probe_distance_m * 0.8
                        and transmitted >= self.cfg.probe_transmission_min_m
                        and o["vision"]["straightness"] >= self.cfg.straightness_min)
            if self.phase == "PROBE" and reached:
                if not evidence:
                    self.fail(c, "PROBE_SLACK_OR_NO_TRANSMISSION")
                    return
                self.transition(c, "VERIFY_HOLD")
            elif self.phase == "VERIFY_HOLD" and self._stable(evidence):
                self.metrics.update(declared_seated=True, audit_seated="unknown",
                                    continuation_pose=self.next_pose.tolist())
                self.finish(SkillStatus.DONE, SkillOutcome.SEATED)
