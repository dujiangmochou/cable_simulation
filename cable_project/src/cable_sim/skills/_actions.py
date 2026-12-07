# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Feedback actions for contact grasps and original material coordinates."""

from dataclasses import asdict, dataclass

import numpy as np

from ._core import CableSkill, GraspHandle, SkillOutcome, SkillStatus


def _handle(value):
    return value if isinstance(value, GraspHandle) else GraspHandle(**value)


def _positive(goal, name, default):
    value = float(goal.get(name, default))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("INVALID_" + name.upper())
    return value


@dataclass
class _ReverseCurve:
    """Retain the exact reverse insertion curve in controller checkpoints."""

    curve: object

    def __call__(self, parameter):
        return self.curve(1 - parameter)


class MoveTo(CableSkill):
    """Move to a world/fixture pose [m, xyzw] or joint target [rad, m].

    ``arm_joint_target`` supplies seven arm angles [rad] and retains both
    finger position and force targets. Its arrival gate checks the arm only.
    ``joint_target`` retains the existing full-joint arrival requirement.
    """

    def _start(self, c):
        if "arms" in self.goal:
            self.arms = tuple(self.goal["arms"])
            poses = self.goal["target_poses"]
            if (not self.arms or len(set(self.arms)) != len(self.arms)
                    or any(a not in (0, 1) for a in self.arms) or len(poses) != len(self.arms)):
                raise ValueError("INVALID_MOTION_GROUP")
            self.targets = [c.resolve_motion({"arm": a, "target_pose": p,
                                             "frame": self.goal.get("frame", "world")})
                            for a, p in zip(self.arms, poses, strict=True)]
            self.phase = "MOVE"
            return
        self.arm = int(self.goal["arm"])
        self.target = c.resolve_motion(self.goal)
        self.phase = "MOVE"

    def _tick(self, c, o, dt, cmd):
        if hasattr(self, "arms"):
            errors = [c.move(cmd, arm, target, dt, speed=self.goal.get("speed_m_s", 0.035))
                      for arm, target in zip(self.arms, self.targets, strict=True)]
            self.metrics["arms"] = errors
            if any(e["blocked"] for e in errors):
                self.fail(c, "PATH_BLOCKED")
            elif self.dwell(all(e["arrived"] for e in errors), dt):
                self.finish(SkillStatus.DONE, SkillOutcome.REACHED)
            return
        error = c.move(cmd, self.arm, self.target, dt, speed=self.goal.get("speed_m_s", 0.035))
        self.metrics.update(error)
        if error["blocked"]:
            self.fail(c, "PATH_BLOCKED")
        elif self.dwell(error["arrived"], dt):
            self.finish(SkillStatus.DONE, SkillOutcome.REACHED)


class GripperOperation(CableSkill):
    """Open or close one parallel gripper through an opt-in context adapter.

    Goal keys: arm, operation (open/close). DONE means the observed opening
    reached its target; it makes no claim about cable grasp or support.
    """

    def _start(self, c):
        self.arm = int(self.goal["arm"])
        self.close = self.goal["operation"] == "close"
        if self.arm not in (0, 1) or self.goal["operation"] not in ("open", "close"):
            raise ValueError("INVALID_GRIPPER_OPERATION")
        if not hasattr(c, "gripper"):
            raise ValueError("GRIPPER_ADAPTER_REQUIRED")
        self.phase = "GRIPPER"

    def _tick(self, c, o, dt, cmd):
        c.gripper(cmd, self.arm, close=self.close)
        width = o["openings_m"][self.arm]
        reached = width is not None and (width < 0.015 if self.close else width > 0.025)
        if self.dwell(reached, dt):
            self.finish(SkillStatus.DONE, SkillOutcome.REACHED)


class GraspCable(CableSkill):
    """Approach, close and lift a connector or an exposed bare material point.

    Goal keys: cable_id, material_s_m [m], arm, mode, optional end and
    local_point_m [m]. No attachment or weld is created.
    """

    def _start(self, c):
        self.reference = None
        self.lift_origin = None
        self.handle = c.grasp_goal(self.goal)
        self.arm = self.handle.arm
        self.plan = c.grasp_plan(self.handle)
        self.metrics["grasp_tcp_offset_in_connector_m"] = self.plan.get("tcp_offset_in_connector_m", [0, 0, 0])
        self.closed = self.plan["closed_m"]
        self.finger_bias = 0.0
        self.unintended_material_time = 0.0
        self.approach_joint_target = None
        if hasattr(c, "servo") and c.runtime.record.data.get("removal_installation"):
            approach = np.asarray(self.plan["pose"]).copy()
            approach[2] += self.plan["clearance_m"]
            current = np.asarray(c.observe()["tcp"][self.arm])
            if np.linalg.norm(approach[:3] - current[:3]) > 0.10:
                q = c.servo.pose_configuration(
                    self.arm,
                    approach,
                    opening=self.plan["open_m"],
                    minimum_tcp_z=min(self.plan["minimum_tcp_z"], current[2] - 0.001),
                    search_redundancy=True,
                    prefer_nearby=True,
                )
                if q is None:
                    raise ValueError("GRASP_APPROACH_UNREACHABLE")
                self.approach_joint_target = q.tolist()
        self.phase = "APPROACH"

    def _tick(self, c, o, dt, cmd):
        m = c.measure(self.handle, o)
        self.metrics.update(m)
        other_contact = any(load > 0.03 for load in m.get("unintended_material_pad_loads_N", []))
        self.unintended_material_time = (
            getattr(self, "unintended_material_time", 0.0) + self.feedback_dt if other_contact else 0.0
        )
        self.metrics["unintended_material_contact_seconds"] = self.unintended_material_time
        if self.unintended_material_time > 0.15:
            self.fail(c, "UNINTENDED_MATERIAL_CONTACT")
            return
        point = np.asarray(m["point_m"])
        target = np.asarray(self.plan["pose"]).copy()
        target[:3] += point - self.plan["point_m"]
        if self.phase == "APPROACH":
            target[2] += self.plan["clearance_m"]
            if getattr(self, "approach_joint_target", None) is not None:
                target = {"joint_target": self.approach_joint_target}
            error = c.move(
                cmd, self.arm, target, dt, opening=self.plan["open_m"], minimum_tcp_z=self.plan["minimum_tcp_z"]
            )
            self.metrics.update(error)
            if error["blocked"]:
                self.fail(c, "APPROACH_BLOCKED")
            elif error["arrived"]:
                self.transition(c, "ALIGN_CLOSE")
        elif self.phase == "ALIGN_CLOSE":
            error = c.move(
                cmd, self.arm, target, dt, opening=self.plan["open_m"], minimum_tcp_z=self.plan["minimum_tcp_z"]
            )
            self.metrics.update(error)
            if error["blocked"]:
                self.fail(c, "GRASP_PATH_BLOCKED")
            elif error["arrived"]:
                self.transition(c, "CLOSE")
            elif hasattr(c, "grasp_capture"):
                capture = c.grasp_capture(self.handle, o)
                self.metrics.update(capture)
                if capture["ready_to_close"] and error["orientation_error_rad"] < 0.06:
                    # Hold the actual contact-compatible height while closing,
                    # rather than continuing to push a table-supported head.
                    self.plan["pose"] = np.asarray(o["tcp"][self.arm]).copy()
                    self.plan["point_m"] = point.copy()
                    self.metrics["closure_started_on_finite_pad_coverage"] = True
                    self.transition(c, "CLOSE")
        elif self.phase == "CLOSE":
            depths = [x for x in m["pad_depths_m"] if x is not None]
            if len(depths) < 2 or min(depths) < 0.00035:
                self.closed = max(0.0005, self.closed - 0.0001)
                if self.closed <= 0.0005:
                    self.finger_bias = min(15.0, self.finger_bias + 0.25)
            elif max(depths) > 0.0008:
                self.closed = min(self.plan["open_m"], self.closed + 0.00005)
            self.metrics["finger_target_m"] = self.closed
            cmd["finger_bias_N"][self.arm] = self.finger_bias
            self.metrics["finger_bias_N"] = self.finger_bias
            error = c.move(
                cmd, self.arm, target, dt, opening=self.closed, speed=0.01, minimum_tcp_z=self.plan["minimum_tcp_z"]
            )
            self.metrics.update(error)
            if error["blocked"]:
                self.fail(c, "GRASP_CLOSING_BLOCKED")
                return
            if self.dwell(m["grasp_valid"] and min(m["pad_loads_N"]) > 0.3, dt, seconds=0.12):
                self.reference = np.asarray(m["relative_point_m"])
                self.lift_origin = point.copy()
                self.lift_target = np.asarray(o["tcp"][self.arm]).copy()
                self.lift_target[2] += float(self.goal.get("lift_m", 0.015))
                self.transition(c, "LIFT_VERIFY")
            elif c.time - self.entered > 3:
                self.fail(c, "GRASP_NOT_ESTABLISHED")
        elif self.phase == "LIFT_VERIFY":
            error = c.move(
                cmd,
                self.arm,
                self.lift_target,
                dt,
                opening=self.closed,
                speed=0.015,
                minimum_tcp_z=self.plan["minimum_tcp_z"],
            )
            self.metrics.update(error)
            if error["blocked"]:
                self.fail(c, "GRASP_LIFT_BLOCKED")
                return
            drift = float(np.linalg.norm(np.asarray(m["relative_point_m"]) - self.reference))
            rise = float(point[2] - self.lift_origin[2])
            self.metrics.update(relative_slip_m=drift, lift_m=rise)
            if drift > 0.008:
                self.fail(c, "SLIP")
            elif self.dwell(m["grasp_valid"] and rise >= 0.008 and drift < 0.005, dt):
                c.register_grasp(self.handle, m)
                self.finish(SkillStatus.DONE, SkillOutcome.GRASPED)

    def _cleanup(self, c, o, dt, cmd):
        # A confirmed held payload stays closed. An unconfirmed pickup opens
        # before withdrawing along the approach direction.
        if getattr(self, "reference", None) is None and self.handle is not None:
            target = np.asarray(o["tcp"][self.handle.arm]).copy()
            if not hasattr(self, "cleanup_target"):
                self.cleanup_target = target.copy()
                self.cleanup_target[2] += 0.015
                self.cleanup_rebased = False
            opening = float(o["openings_m"][self.handle.arm])
            error = c.move(
                cmd,
                self.handle.arm,
                self.cleanup_target,
                dt,
                opening=0.035,
                rebase_to_measurement=not getattr(self, "cleanup_rebased", False),
            )
            self.cleanup_rebased = True
            self.metrics["cleanup_motion"] = error
            feedback = c.measure(self.handle, o)
            clear = (
                opening > 0.025
                and error["arrived"]
                and feedback["pad_count"] == 0
                and all(load <= 0.03 for load in feedback.get("unintended_material_pad_loads_N", []))
            )
            if self.dwell(clear and max(o["arm_speed_m_s"]) < 0.015, dt):
                self.finish(*self.pending)
            elif c.time - self.entered > 5.0:
                self.finish(SkillStatus.FAILED, reason="GRASP_CLEANUP_FAILED:" + self.pending[2])
            return
        super()._cleanup(c, o, dt, cmd)


class PullCable(CableSkill):
    """Pull short segments using actual material displacement and load [N].

    Goal keys: handle, direction or target_m, distance_m, speed_m_s,
    load_limit_N. FREE is a local transportability result, not episode success.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        m = c.measure(self.handle, c.observe())
        self.origin = np.asarray(m["point_m"])
        direction = np.asarray(
            self.goal.get("direction", np.asarray(self.goal.get("target_m", self.origin)) - self.origin), dtype=float
        )
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
            raise ValueError("INVALID_PULL_DIRECTION")
        self.direction = direction / np.linalg.norm(direction)
        self.distance = _positive(self.goal, "distance_m", 0.10)
        self.distance_tolerance = min(0.001, 0.1 * self.distance)
        self.speed = _positive(self.goal, "speed_m_s", 0.025)
        self.limit = _positive(self.goal, "load_limit_N", 3.0)
        self.history = []
        self.replans = 0
        self.target = np.asarray(c.observe()["tcp"][self.handle.arm]).copy()
        self.phase = "PLAN_SEGMENT"

    def _tick(self, c, o, dt, cmd):
        m = self.held(c, o, dt)
        if m is None:
            return
        if m["free"]:
            self.finish(SkillStatus.DONE, SkillOutcome.FREE)
            return
        progress = float((np.asarray(m["point_m"]) - self.origin) @ self.direction)
        load = c.load(self.handle, self.direction, o)
        tolerance = getattr(self, "distance_tolerance", min(0.001, 0.1 * self.distance))
        self.metrics.update(
            extracted_m=progress,
            opposing_load_N=load,
            replans=self.replans,
            requested_distance_m=self.distance,
            distance_tolerance_m=tolerance,
        )
        self.history.append((c.time, progress))
        self.history = [x for x in self.history if x[0] >= c.time - 0.8]
        if m["pile_lift_m"] > float(self.goal.get("pile_lift_limit_m", 0.04)):
            self.finish(SkillStatus.DONE, SkillOutcome.BLOCKED, "PILE_LIFT_LIMIT")
        elif progress >= self.distance - tolerance:
            self.finish(SkillStatus.DONE, SkillOutcome.EXPOSED)
        elif self.phase == "PLAN_SEGMENT":
            self.target = np.asarray(o["tcp"][self.handle.arm]).copy()
            self.target[:3] += self.direction * min(0.015, self.distance - progress)
            if not c.reachable(self.handle.arm, self.target):
                self.finish(SkillStatus.DONE, SkillOutcome.WORKSPACE_LIMIT, "ARM_REACH_LIMIT")
            else:
                self.transition(c, "EXECUTE_SEGMENT")
        else:
            if load < self.limit:
                error = c.move(cmd, self.handle.arm, self.target, dt, speed=self.speed)
                self.metrics.update(error)
                if error["blocked"]:
                    self.finish(SkillStatus.DONE, SkillOutcome.WORKSPACE_LIMIT, "ROBOT_PATH_BLOCKED")
                elif error["arrived"]:
                    self.transition(c, "PLAN_SEGMENT")
            stalled = (
                len(self.history) > 1
                and self.history[-1][0] - self.history[0][0] >= 0.75
                and progress - self.history[0][1] < 0.002
            )
            if stalled and load >= self.limit:
                if self.replans < min(2, int(self.goal.get("max_replans", 1))):
                    # A bounded local vertical adjustment keeps the chosen wire
                    # and pull direction. Selection and cutting belong upstream.
                    self.replans += 1
                    self.target[:3] += [0, 0, 0.008]
                    self.history.clear()
                    if not c.reachable(self.handle.arm, self.target):
                        self.finish(SkillStatus.DONE, SkillOutcome.WORKSPACE_LIMIT, "LOCAL_REPLAN_UNREACHABLE")
                else:
                    self.finish(SkillStatus.DONE, SkillOutcome.BLOCKED, "LOAD_WITHOUT_MATERIAL_PROGRESS")


class RegraspCable(CableSkill):
    """Establish the receiving contact grasp before opening the donor.

    Single-arm regrasp requires measured support contact before release. Goal:
    handle, material_s_m, receiving_arm, optional mode/end/local_point_m.
    """

    def _start(self, c):
        self.old = _handle(self.goal["handle"])
        self.handle = self.old
        new_goal = {**asdict(self.old), **{k: v for k, v in self.goal.items() if k in asdict(self.old)}}
        new_goal["arm"] = int(self.goal["receiving_arm"])
        new_goal["timeout_s"] = self.timeout
        self.new = c.grasp_goal(new_goal)
        old_segment = c.measure(self.old, c.observe())["component_id"]
        if c.measure(self.new, c.observe())["component_id"] != old_segment:
            raise ValueError("REGRASP_DIFFERENT_COMPONENT")
        if self.new.arm == self.old.arm:
            self.phase = "VERIFY_SUPPORT"
        else:
            self.child = self._start_child(GraspCable(), c, new_goal)
            self.phase = "RECEIVER_GRASP"
        self.new_goal = new_goal

    def _tick(self, c, o, dt, cmd):
        if self.phase == "VERIFY_SUPPORT":
            supported = c.supported(self.old, o)
            self.metrics["support_feedback"] = getattr(c, "last_support_feedback", None)
            if self.dwell(supported, dt, seconds=0.1):
                self.transition(c, "SUPPORTED_RELEASE")
            elif c.time - self.entered > 0.5:
                self.fail(c, "SUPPORT_REQUIRED")
        elif self.phase == "SUPPORTED_RELEASE":
            supported = c.supported(self.old, o)
            self.metrics["support_feedback"] = getattr(c, "last_support_feedback", None)
            if not supported:
                self.fail(c, "SUPPORT_LOST")
                return
            c.open_gripper(cmd, self.old.arm, 0.035, dt)
            if o["openings_m"][self.old.arm] > 0.025:
                c.unregister_grasp(self.old)
                self.child = self._start_child(GraspCable(), c, self.new_goal)
                self.transition(c, "RECEIVER_GRASP")
        elif self.phase == "RECEIVER_GRASP":
            if self.new.arm != self.old.arm and not c.measure(self.old, o)["grasp_valid"]:
                self.fail(c, "DONOR_SLIP")
                return
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            self.metrics.update(receiver=result.metrics)
            if result.status == SkillStatus.DONE:
                self.handle = result.handle
                self.transition(c, "DONOR_RELEASE")
            elif result.status != SkillStatus.RUNNING:
                self.fail(c, "RECEIVER_" + result.reason)
        else:
            if not c.measure(self.new, o)["grasp_valid"]:
                self.fail(c, "RECEIVER_SLIP")
                return
            if self.old.arm != self.new.arm:
                c.open_gripper(cmd, self.old.arm, 0.035, dt)
            if self.old.arm == self.new.arm or o["openings_m"][self.old.arm] > 0.025:
                if self.old != self.new:
                    c.unregister_grasp(self.old)
                self.finish(SkillStatus.DONE, SkillOutcome.REGRASPED)

    def cancel(self, c, reason):
        if not self.active or self.terminal is not None or self.pending is not None:
            return
        if hasattr(self, "child") and self.child.active:
            self.child.cancel(c, reason)
        super().cancel(c, reason)

    def _cleanup(self, c, o, dt, cmd):
        if hasattr(self, "child") and self.child.active:
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            if result.status == SkillStatus.RUNNING:
                return
            if result.status == SkillStatus.FAILED:
                self.finish(SkillStatus.FAILED, reason="CHILD_CLEANUP_FAILED:" + result.reason)
                return
            self.transition(c, "CLEANUP")
        super()._cleanup(c, o, dt, cmd)


class CutCable(CableSkill):
    """Permission-gated single connection cut followed by open-blade withdrawal.

    Only existing material connections in the task's allowed interval are
    supported. Goal keys: handle, material_s_m or interval_m, task_rules.
    ``task_rules`` must agree with the runtime, which owns the cut budget.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        task = c.runtime.record.data["task"]
        if task["cut_budget"] <= 0:
            raise ValueError("CUT_FORBIDDEN_CORE")
        if self.goal.get("cutter_arm", 1) != 1:
            raise ValueError("UNSUPPORTED_GOAL:CUTTER_ARM")
        self.home = np.asarray(c.observe()["tcp"][1]).copy()
        if "retreat_pose" in self.goal:
            self.home = c.resolve_motion({"arm": 1, "target_pose": self.goal["retreat_pose"]})
        self.committed = False
        self.attempts = 0
        self.approached = False
        if c.measure(self.handle, c.observe())["free"]:
            self.site = None
            self.result_outcome = SkillOutcome.ALREADY_FREE
            self.phase = "RETRACT"
            return
        self.site = c.cut_site(self.handle, self.goal)
        self._configure_presentation(c)
        self.result_outcome = SkillOutcome.CUT
        self.phase = "PREPARE"
        self.cut_witness = None
        self.roll_index = 0

    def _configure_presentation(self, c):
        """Resolve a physical presentation goal without applying any command."""
        self.presentation_target = None
        self.presentation_targets = []
        self.presentation_index = 0
        self.presentation_stage_started = c.time
        if "presentation_position_m" in self.goal:
            position = np.asarray(self.goal["presentation_position_m"], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("INVALID_CUT_PRESENTATION_POSITION")
            self.presentation_target = np.asarray(c.observe()["tcp"][self.handle.arm]).copy()
            if np.linalg.norm(position - self.presentation_target[:3]) > 0.6:
                raise ValueError("CUT_PRESENTATION_DISTANCE_LIMIT")
            self.presentation_target[:3] = position
            if "presentation_orientation_xyzw" in self.goal:
                orientation = np.asarray(self.goal["presentation_orientation_xyzw"], dtype=float)
                if (
                    orientation.shape != (4,)
                    or not np.isfinite(orientation).all()
                    or abs(np.linalg.norm(orientation) - 1.0) > 1e-4
                ):
                    raise ValueError("INVALID_CUT_PRESENTATION_ORIENTATION")
                self.presentation_target[3:] = orientation / np.linalg.norm(orientation)
            if not c.reachable(self.handle.arm, self.presentation_target):
                raise ValueError("CUT_PRESENTATION_UNREACHABLE")
            previous = np.asarray(c.observe()["tcp"][self.handle.arm])[:3]
            for point in [*self.goal.get("presentation_waypoints_m", []), position]:
                waypoint = np.asarray(point, dtype=float)
                if waypoint.shape != (3,) or not np.isfinite(waypoint).all():
                    raise ValueError("INVALID_CUT_PRESENTATION_WAYPOINT")
                target = self.presentation_target.copy()
                target[:3] = waypoint
                if np.linalg.norm(waypoint - previous) > 0.6:
                    raise ValueError("CUT_PRESENTATION_DISTANCE_LIMIT")
                if not np.array_equal(waypoint, position) and not c.reachable(self.handle.arm, target):
                    raise ValueError("CUT_PRESENTATION_UNREACHABLE")
                self.presentation_targets.append(target)
                previous = waypoint
            self.presentation_target = self.presentation_targets[0]
            self.presentation_origin = np.asarray(c.measure(self.handle, c.observe())["point_m"])
            self.presentation_complete = False

    def _tick(self, c, o, dt, cmd):
        m = self.held(c, o, dt)
        if m is None:
            return
        if self.site is not None:
            self.committed = c.connection_severed(self.handle, self.site)
        self.metrics.update(cut_material_s_m=self.site, committed=self.committed, attempts=self.attempts)
        if self.phase != "RETRACT" and not self.committed and m["free"]:
            self.result_outcome = SkillOutcome.ALREADY_FREE
            self.transition(c, "RETRACT")
        if self.phase == "PREPARE":
            c.check_cut_permission(self.handle, self.site, self.goal.get("task_rules"))
            cmd["blade_angle_rad"] = 0.8
            if getattr(self, "presentation_target", None) is not None and not self.presentation_complete:
                direction = self.presentation_target[:3] - np.asarray(o["tcp"][self.handle.arm])[:3]
                load = c.load(self.handle, direction, o) if np.linalg.norm(direction) > 1e-6 else 0.0
                self.metrics.update(
                    presentation_target_m=self.presentation_target[:3].tolist(), presentation_opposing_load_N=load
                )
                if load >= _positive(self.goal, "presentation_load_limit_N", 3.0):
                    self.presentation_complete = True
                    self.metrics["presentation_stop_reason"] = "ESTIMATED_LOAD_LIMIT_REPLAN_AT_ACTUAL_POSE"
                    self.stable = 0.0
                    return
                error = c.move(
                    cmd,
                    self.handle.arm,
                    self.presentation_target,
                    dt,
                    speed=_positive(self.goal, "presentation_speed_m_s", 0.035),
                )
                self.metrics["presentation_motion"] = error
                positioned = (
                    error["position_error_m"] <= _positive(self.goal, "presentation_tolerance_m", 0.005)
                    and error["orientation_error_rad"] < 0.035
                )
                if error["blocked"]:
                    self.fail(c, "CUT_PRESENTATION_PATH_BLOCKED")
                elif self.dwell(positioned and o["arm_speed_m_s"][self.handle.arm] < 0.005, dt):
                    self.presentation_complete = True
                    self.metrics["presentation_stop_reason"] = "WITHIN_PRESENTATION_TOLERANCE_REPLAN_AT_ACTUAL_POSE"
                    self.stable = 0.0
                elif c.time - getattr(self, "presentation_stage_started", self.entered) > _positive(
                    self.goal, "presentation_timeout_s", 25
                ):
                    self.fail(c, "CUT_PRESENTATION_TIMEOUT")
                return
            section_speed = (
                c.cut_preparation_speed(self.handle, self.site)
                if hasattr(c, "cut_preparation_speed")
                else m["material_speed_m_s"]
            )
            self.metrics["cut_section_speed_m_s"] = section_speed
            if self.dwell(max(o["arm_speed_m_s"]) < 0.005 and section_speed < 0.01, dt):
                if getattr(self, "presentation_index", 0) + 1 < len(getattr(self, "presentation_targets", [])):
                    self.metrics.setdefault("presentation_waypoint_history", []).append(
                        {"position_m": self.presentation_target[:3].tolist(), "completed_time_s": c.time}
                    )
                    self.presentation_index += 1
                    self.presentation_target = self.presentation_targets[self.presentation_index]
                    self.presentation_complete = False
                    self.presentation_stage_started = c.time
                    self.stable = 0.0
                else:
                    self.transition(c, "PLAN_CUT")
        elif self.phase == "PLAN_CUT":
            # One bounded existing IK/path preview per tick. Do not run the
            # removal controller or select another wire inside a cut action.
            prior = self.goal.get("planning_prior") or self.goal.get("planning_priors_by_cable", {}).get(
                self.handle.cable_id
            )
            plan = c.plan_cut(self.handle, self.site, self.roll_index, **({"prior": prior} if prior else {}))
            self.roll_index += 1
            self.metrics["cut_planning"] = c.last_cut_plan
            if plan is not None:
                self.approach, self.approach_joints, self.return_path = plan
                self.return_cursor = 0
                witness = c.cut_witness(self.handle, self.site, o, dt=dt)
                if witness["position_error_m"] < 0.004 and witness["orientation_error_rad"] < 0.04:
                    self.approached = True
                    if "retreat_pose" not in self.goal:
                        self.return_path = [self.approach_joints]
                    self.transition(c, "ALIGN_CUT")
                else:
                    self.transition(c, "APPROACH")
            elif self.roll_index >= (1 if prior else 24):
                self.fail(
                    c,
                    "CUT_PATH_SEARCH_TIMEOUT"
                    if c.last_cut_plan.get("planning_failure_category") == "path_search_timeout"
                    else "CUT_UNREACHABLE",
                )
        elif self.phase == "APPROACH":
            self.approached = True
            cmd["blade_angle_rad"] = 0.8
            target = (
                c.cut_pose(self.handle, self.site)
                if getattr(self, "at_mouth", False)
                else {"joint_target": self.approach_joints}
            )
            err = (
                c.move_cut_approach(cmd, target, dt)
                if hasattr(c, "move_cut_approach")
                else c.move(cmd, 1, target, dt, speed=0.02)
            )
            self.metrics.update(err)
            if err["blocked"]:
                self.result_outcome = None
                self.pending = (SkillStatus.FAILED, None, "CUT_PATH_BLOCKED")
                self.transition(c, "RETRACT")
            elif self.dwell(err["arrived"] and o["arm_speed_m_s"][1] < 0.005, dt):
                if not getattr(self, "at_mouth", False):
                    self.at_mouth = True
                    self.insertion = c.prepare_cut_insertion(self.handle, self.site)
                    self.metrics["live_insertion_preflight"] = getattr(c, "last_cut_insertion", None)
                    if self.insertion is None:
                        self.pending = (SkillStatus.FAILED, None, "CUT_INSERTION_PREFLIGHT_FAILED")
                        self.transition(c, "RETRACT")
                    else:
                        self.insertion_history = [self.insertion]
                        self.transition(c, "INSERT_CUT")
                else:
                    self.transition(c, "ALIGN_CUT")
        elif self.phase == "INSERT_CUT":
            cmd["blade_angle_rad"] = 0.8
            err = c.follow_cut_insertion(cmd, self.insertion, dt)
            self.metrics.update(err)
            witness = c.cut_witness(self.handle, self.site, o, dt=dt)
            self.metrics["blade_witness"] = witness
            tight_alignment = bool(c.runtime.record.data.get("removal_installation"))
            if err["blocked"]:
                self.pending = (SkillStatus.FAILED, None, "CUT_INSERTION_BLOCKED")
                self.transition(c, "RETRACT")
            elif (
                err["plan_complete"]
                and witness["position_error_m"] < (self._alignment_capture_distance() if tight_alignment else 0.006)
                and witness["orientation_error_rad"] < (0.02 if tight_alignment else 0.06)
            ):
                self.transition(c, "ALIGN_CUT")
            elif err["plan_complete"]:
                self._refine_insertion(c)
        elif self.phase == "ALIGN_CUT":
            cmd["blade_angle_rad"] = 0.8
            witness = c.cut_witness(self.handle, self.site, o, dt=dt)
            if c.runtime.record.data.get("removal_installation") and (
                witness["position_error_m"] >= max(0.002, self._alignment_capture_distance())
                or witness["orientation_error_rad"] >= 0.025
            ):
                self._refine_insertion(c)
                return
            err = c.move(cmd, 1, c.cut_pose(self.handle, self.site), dt, speed=0.005)
            self.metrics.update(err, blade_witness=witness)
            aligned = witness["position_error_m"] < 0.0015 and witness["orientation_error_rad"] < 0.02
            opened = not self.goal.get("track_during_closure", False) or o["blade_angle_rad"] >= 0.79
            if self.dwell(aligned and opened and o["arm_speed_m_s"][1] < 0.005, dt, seconds=0.2):
                if c.runtime.record.data.get("removal_installation") and hasattr(c, "cut_blade_material_sweep"):
                    preview = c.cut_blade_material_sweep(self.handle, self.site)
                    self.metrics["live_closure_preflight"] = preview
                self.cut_hold = list(cmd["joint_targets"][1])
                self.transition(c, "CLOSE_VERIFY")
            elif err["blocked"] or c.time - self.entered > 6.0:
                self.pending = (SkillStatus.FAILED, None, "CUT_ALIGNMENT_NOT_STABLE")
                self.transition(c, "RETRACT")
        elif self.phase == "CLOSE_VERIFY":
            cmd["blade_angle_rad"] = -0.22
            if self.goal.get("track_during_closure", False) and not self.committed:
                error = c.move(
                    cmd,
                    1,
                    c.cut_pose(self.handle, self.site),
                    dt,
                    speed=_positive(self.goal, "closure_tracking_speed_m_s", 0.01),
                )
                self.metrics["closure_tracking"] = error
                if error["blocked"]:
                    cmd["blade_angle_rad"] = 0.8
                    self.pending = (SkillStatus.FAILED, None, "CUT_CLOSURE_TRACKING_BLOCKED")
                    self.transition(c, "RETRACT")
                    return
            elif hasattr(self, "cut_hold"):
                cmd["joint_targets"][1] = list(self.cut_hold)
            self.committed = c.connection_severed(self.handle, self.site)
            if not self.committed:
                c.check_cut_permission(self.handle, self.site, self.goal.get("task_rules"))
                witness = c.cut_witness(self.handle, self.site, o, dt=dt)
                self.metrics["blade_witness"] = witness
                if witness["valid"]:
                    cmd["cut_request"] = {
                        "handle": asdict(self.handle),
                        "material_s_m": self.site,
                        "rules": self.goal.get("task_rules"),
                    }
                    self.cut_witness = witness
                elif witness["position_error_m"] >= 0.002 or witness["orientation_error_rad"] >= 0.035:
                    cmd["blade_angle_rad"] = 0.8
                    retries = getattr(self, "closure_realignments", 0)
                    if (
                        self.goal.get("track_during_closure", False)
                        and retries < 2
                        and o["blade_angle_rad"] > witness["contact_angle_rad"] + 0.02
                    ):
                        self.closure_realignments = retries + 1
                        self.metrics["closure_realignments"] = self.closure_realignments
                        self.metrics["closure_realign_reason"] = "PRECONTACT_DRIFT_OPEN_AND_REALIGN"
                        self.transition(c, "ALIGN_CUT")
                    else:
                        self.pending = (SkillStatus.FAILED, None, "CUT_ALIGNMENT_LOST")
                        self.transition(c, "RETRACT")
            if self.committed:
                cmd["blade_angle_rad"] = 0.8
                self.transition(c, "RETRACT")
            elif c.time - self.entered > 3:
                self.attempts += 1
                self.pending = (SkillStatus.FAILED, None, "CUT_NOT_VERIFIED")
                self.transition(c, "RETRACT")
        elif self.phase == "RETRACT":
            self._retract(c, o, dt, cmd)

    def _alignment_capture_distance(self):
        """Bound entry to feedback alignment without changing cut permission."""
        distance = _positive(self.goal, "alignment_capture_distance_m", 0.0015)
        if distance > 0.01:
            raise ValueError("CUT_ALIGNMENT_CAPTURE_EXCEEDS_10_MM")
        return distance

    def _refine_insertion(self, c):
        replans = getattr(self, "insertion_replans", 0)
        if replans >= 2:
            self.pending = (SkillStatus.FAILED, None, "CUT_INSERTION_TARGET_MOVED")
            self.transition(c, "RETRACT")
            return
        updated = c.prepare_cut_insertion(self.handle, self.site)
        self.metrics["live_insertion_preflight"] = getattr(c, "last_cut_insertion", None)
        if updated is None:
            self.pending = (SkillStatus.FAILED, None, "CUT_INSERTION_TARGET_REPLAN_FAILED")
            self.transition(c, "RETRACT")
            return
        if not hasattr(self, "insertion_history"):
            self.insertion_history = [self.insertion] if hasattr(self, "insertion") else []
        self.insertion_history.append(updated)
        self.insertion = updated
        self.insertion_replans = replans + 1
        self.metrics["insertion_replans"] = self.insertion_replans
        self.transition(c, "INSERT_CUT")

    def _retract(self, c, o, dt, cmd):
        if self.site is not None:
            self.committed = c.connection_severed(self.handle, self.site)
            if self.committed:
                self.result_outcome = SkillOutcome.CUT
            self.metrics["committed"] = self.committed
        cmd["blade_angle_rad"] = 0.8
        if c.time - self.entered > _positive(self.goal, "retraction_timeout_s", 15):
            self.finish(SkillStatus.FAILED, reason="CUT_RETRACTION_FAILED")
            return
        if o["blade_angle_rad"] < 0.79:
            return
        if self.approached and not getattr(self, "back_at_mouth", False):
            if getattr(self, "insertion", None) is not None:
                history = getattr(self, "insertion_history", [self.insertion])
                if not hasattr(self, "withdrawal"):
                    if not hasattr(self, "withdrawal_cursor"):
                        self.withdrawal_cursor = len(history) - 1
                    curve = history[self.withdrawal_cursor]["curve"]
                    self.withdrawal = {
                        "curve": _ReverseCurve(curve),
                        "duration": history[self.withdrawal_cursor]["duration"],
                        "elapsed": 0.0,
                    }
                err = c.follow_cut_insertion(cmd, self.withdrawal, dt)
                if not err["plan_complete"]:
                    return
                if getattr(self, "withdrawal_cursor", 0) > 0:
                    self.withdrawal_cursor -= 1
                    del self.withdrawal
                    return
                err = c.move(cmd, 1, {"joint_target": self.approach_joints}, dt)
            else:
                err = c.move(cmd, 1, self.approach, dt, speed=0.025)
            if err["arrived"]:
                self.back_at_mouth = True
            return
        elif self.approached:
            if "retreat_pose" in self.goal and not getattr(self, "return_replanned", False):
                q = c.plan_tool_return(self.home)
                if q is None:
                    self.finish(SkillStatus.FAILED, reason="CUT_RETRACTION_UNREACHABLE")
                    return
                self.return_path, self.return_cursor = [q], 0
                self.return_replanned = True
            err = c.move(cmd, 1, {"joint_target": self.return_path[self.return_cursor]}, dt)
            if err["arrived"] and self.return_cursor < len(self.return_path) - 1:
                self.return_cursor += 1
                return
        else:
            err = c.move(cmd, 1, self.home, dt, speed=0.025)
        retracted = not self.approached or (
            getattr(self, "back_at_mouth", False) and self.return_cursor == len(self.return_path) - 1
        )
        if retracted and err["arrived"] and c.tool_clear(self.handle, o):
            self.metrics.update(updated_material=c.measure(self.handle, o), descendants=c.descendants(self.handle))
            if self.committed:
                self.metrics["cut_faces"] = c.cut_faces(self.handle, self.site)
            if self.pending:
                self.finish(*self.pending)
            else:
                self.finish(SkillStatus.DONE, self.result_outcome)

    def _cleanup(self, c, o, dt, cmd):
        if getattr(self, "approached", False):
            self._retract(c, o, dt, cmd)
        else:
            # A permission rejection does not move either arm or the cutter.
            self.finish(*self.pending)


class TransportCable(CableSkill):
    """Carry a free held component through checked robot goals.

    Goal keys: handle, target_pose or target_m [m], optional waypoints [m, xyzw],
    or basket_id=collection for the supported installation's checked route.
    A target region alone resolves to a clearance pose above its center.
    release_mode=drop accepts the whole component's projection above the basket.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        if self.goal.get("release_mode", "inside") not in ("inside", "drop"):
            raise ValueError("UNSUPPORTED_GOAL:RELEASE_MODE")
        if not c.measure(self.handle, c.observe())["free"]:
            raise ValueError("MATERIAL_NOT_FREE")
        if self.goal.get("release_mode") == "drop":
            self.metrics["drop_gate"] = c.drop_ready(self.handle, self.goal, c.observe())
        mode = self.goal.get("orientation_mode", "downward_exit" if "basket_id" in self.goal else "fixed")
        if self.goal.get("short_component_fixed_orientation") and "basket_id" in self.goal:
            _, fragment, _ = c._resolve(self.handle)
            if fragment["interval_m"][1] - fragment["interval_m"][0] <= 0.15:
                mode = "fixed"
                self.goal["orientation_mode"] = mode
        if mode not in ("fixed", "downward_exit"):
            raise ValueError("UNSUPPORTED_GOAL:TRANSPORT_ORIENTATION")
        self.local_exit = c.payload_exit_local(self.handle) if mode == "downward_exit" else None
        self.metrics["orientation_mode"] = mode
        try:
            self.targets = c.transport_targets(self.handle, self.goal, local_exit=self.local_exit)
        finally:
            self.metrics["path_preflight"] = getattr(c, "last_transport_plan", [])
        self.cursor = 0
        self.phase = "TRANSPORT"

    def _tick(self, c, o, dt, cmd):
        m = self.held(c, o, dt)
        if m is None:
            return
        if not m["free"]:
            self.fail(c, "EXTRA_MATERIAL_TRACTION")
            return
        load = c.load(self.handle, [0, 0, 1], o)
        if load > float(self.goal.get("load_limit_N", 5.0)):
            self.fail(c, "TRANSPORT_LOAD_LIMIT")
            return
        target = self.targets[self.cursor].copy()
        joint_target = isinstance(target, dict)
        if joint_target and getattr(self, "joint_cursor", None) != self.cursor:
            c.servo.paths[self.handle.arm] = [np.asarray(q) for q in target["path"]]
            c.servo.joint_segments[self.handle.arm] = None
            c.servo.minimum_heights[self.handle.arm] = target.get("minimum_tcp_z_m")
            self.joint_cursor = self.cursor
        if self.local_exit is not None and not joint_target:
            # Reuse the successful removal controller's downward material-exit
            # guidance. Twist about that axis stays free for the redundant arm.
            from cable_sim._data_cable_geometry import rotate  # noqa: PLC0415

            rotation = np.asarray(o["tcp"][self.handle.arm])[3:]
            direction = rotate(rotation, self.local_exit)
            direction /= np.linalg.norm(direction)
            target[3:] = c.guide_payload(rotation, self.local_exit)
            self.metrics["payload_exit_z"] = float(direction[2])
        err = c.move(
            cmd,
            self.handle.arm,
            {"arm_joint_target": target["arm_joint_target"]} if joint_target else target,
            dt,
            speed=self.goal.get("speed_m_s", 0.035),
            orientation_free=self.goal.get("orientation_free", False),
            orientation_tolerance_rad=(
                self.goal.get("waypoint_orientation_tolerance_rad", 0.06)
                if self.cursor < len(self.targets) - 1
                else 0.06
            ),
            free_rotation_axis=self.local_exit,
            posture_gain=0.2 if self.local_exit is not None or "basket_id" in self.goal else 0.0,
        )
        self.metrics.update(err, waypoint=self.cursor, opposing_load_N=load)
        if err["blocked"]:
            self.fail(c, "TRANSPORT_PATH_BLOCKED")
        elif err["arrived"]:
            if self.cursor < len(self.targets) - 1:
                self.cursor += 1
            elif self.goal.get("release_mode") == "drop":
                gate = c.drop_ready(self.handle, self.goal, o)
                self.metrics["drop_gate"] = gate
                if self.dwell(gate["ready"], dt, seconds=0.2):
                    self.finish(SkillStatus.DONE, SkillOutcome.TRANSPORTED)
            elif ("release_region_m" not in self.goal and "basket_id" not in self.goal) or c.inside(
                self.handle, c.release_region(self.goal, before_open=True), o
            ):
                self.finish(SkillStatus.DONE, SkillOutcome.TRANSPORTED)


class ReleaseCable(CableSkill):
    """Open, withdraw and verify physical release in the requested region [m].

    release_mode=drop permits opening above the supported basket after checking
    the full material projection. Final support and containment remain required.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        if self.goal.get("release_mode", "inside") not in ("inside", "drop"):
            raise ValueError("UNSUPPORTED_GOAL:RELEASE_MODE")
        if self.goal.get("release_mode") == "drop" and not hasattr(c, "drop_ready"):
            raise ValueError("UNSUPPORTED_GOAL:DROP_CONTEXT")
        c.measure(self.handle, c.observe())
        self.region = c.release_region(self.goal)
        ready = (
            c.drop_ready(self.handle, self.goal, c.observe())["ready"]
            if self.goal.get("release_mode") == "drop"
            else c.inside(self.handle, c.release_region(self.goal, before_open=True), c.observe())
        )
        if not ready:
            raise ValueError("RELEASE_OUTSIDE_REGION")
        self.retreat = np.asarray(self.goal.get("retreat_pose", c.observe()["tcp"][self.handle.arm])).copy()
        if "retreat_pose" not in self.goal:
            if self.goal.get("release_mode") == "drop":
                self.retreat[0] += 0.08
            else:
                self.retreat[2] += 0.055
        self.retreat_joints = None
        if "retreat_arm_joint_target" in self.goal:
            arm_target = c.resolve_motion(
                {"arm": self.handle.arm, "arm_joint_target": self.goal["retreat_arm_joint_target"]}
            )
            self.retreat_joints = {"joint_target": [*arm_target["arm_joint_target"], 0.035, 0.035]}
        self.phase = "OPEN"

    def _tick(self, c, o, dt, cmd):
        m = c.measure(self.handle, o)
        self.metrics.update(m)
        c.open_gripper(cmd, self.handle.arm, 0.035, dt)
        if self.phase == "OPEN":
            if o["openings_m"][self.handle.arm] > 0.025 and m["pad_count"] == 0:
                c.unregister_grasp(self.handle)
                self.transition(c, "WITHDRAW")
        elif self.phase == "WITHDRAW":
            if self.retreat_joints is not None and not getattr(self, "retreat_path_loaded", False):
                c.servo.paths[self.handle.arm] = [np.asarray(q) for q in self.goal["retreat_joint_path"]]
                c.servo.joint_segments[self.handle.arm] = None
                c.servo.minimum_heights[self.handle.arm] = None
                self.retreat_path_loaded = True
            err = c.move(
                cmd,
                self.handle.arm,
                self.retreat_joints if self.retreat_joints is not None else self.retreat,
                dt,
                opening=0.035,
                orientation_free="retreat_pose" not in self.goal,
            )
            if err["blocked"]:
                self.fail(c, "RELEASE_RETREAT_BLOCKED")
            elif err["arrived"]:
                self.transition(c, "VERIFY_RELEASE")
        else:
            good = m["pad_count"] == 0 and c.inside(self.handle, self.region, o) and c.supported(self.handle, o)
            if self.dwell(good and m["material_speed_m_s"] < 0.05, dt, seconds=0.3):
                self.finish(SkillStatus.DONE, SkillOutcome.RELEASED)

    def cancel(self, c, reason):
        if not self.active or self.terminal is not None or self.pending is not None:
            return
        self.release_cleanup_phase = self.phase
        self.release_cleanup_started = c.time
        super().cancel(c, reason)

    def _cleanup(self, c, o, dt, cmd):
        if not hasattr(self, "retreat"):
            return super()._cleanup(c, o, dt, cmd)
        started = getattr(self, "release_cleanup_started", self.entered)
        pending = self.pending
        self.phase = getattr(self, "release_cleanup_phase", "OPEN")
        self._tick(c, o, dt, cmd)
        self.release_cleanup_phase = self.phase
        if self.terminal is not None:
            self.finish(*pending)
        elif self.phase == "CLEANUP":
            self.finish(SkillStatus.FAILED, reason="RELEASE_CLEANUP_FAILED:" + self.pending[2])
        elif c.time - started > 7.0:
            self.finish(SkillStatus.FAILED, reason="RELEASE_CLEANUP_TIMEOUT")
        else:
            self.phase = "CLEANUP"
            self.metrics["cleanup_phase"] = self.release_cleanup_phase


class PlaceCable(CableSkill):
    """Compose transport, release and current-component retention verification.

    basket_id=collection defaults to a gravity drop above the rim. Material
    already inside the basket can be released directly without lifting it again.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        self.region = c.release_region(self.goal)
        at_target = c.inside(self.handle, self.region, c.observe())
        if self.goal.get("basket_id") == "collection":
            self.goal.setdefault("release_mode", "inside" if at_target else "drop")
        if not any(k in self.goal for k in ("target_pose", "target_m", "waypoints")) and at_target:
            self.phase = "VERIFY_AT_TARGET"
        else:
            self.child = self._start_child(TransportCable(), c, self.goal)
            self.phase = "TRANSPORT"

    def _tick(self, c, o, dt, cmd):
        if self.phase == "VERIFY_AT_TARGET":
            m = self.held(c, o, dt)
            if m is None:
                return
            if not c.inside(self.handle, self.region, o):
                self.child = self._start_child(TransportCable(), c, self.goal)
                self.transition(c, "TRANSPORT")
            elif self.dwell(True, dt):
                self.metrics["transport_already_at_target"] = True
                self.child = self._start_child(ReleaseCable(), c, self.goal)
                self.transition(c, "RELEASE")
        elif self.phase != "CHECK_COMPONENT":
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            self.metrics = {"child_phase": result.phase_id, **result.metrics}
            if result.status == SkillStatus.DONE:
                if self.phase == "TRANSPORT":
                    last = self.child.targets[-1]
                    if isinstance(last, dict) and "start_joint_q" in last:
                        reverse = list(reversed([last["start_joint_q"], *last["path"]]))
                        reverse = [[*q[:7], 0.035, 0.035] for q in reverse]
                        self.goal["retreat_arm_joint_target"] = reverse[-1][:7]
                        self.goal["retreat_joint_path"] = reverse
                    self.child = self._start_child(ReleaseCable(), c, self.goal)
                    self.transition(c, "RELEASE")
                else:
                    self.transition(c, "CHECK_COMPONENT")
            elif result.status != SkillStatus.RUNNING:
                self.fail(c, result.reason)
        else:
            m = c.measure(self.handle, o)
            good = (
                c.inside(self.handle, self.region, o) and c.supported(self.handle, o) and m["material_speed_m_s"] < 0.05
            )
            self.metrics.update(component_inside=good, component_id=m["component_id"])
            if self.dwell(good, dt, seconds=0.5):
                self.finish(SkillStatus.DONE, SkillOutcome.PLACED)

    def cancel(self, c, reason):
        if not self.active or self.terminal is not None or self.pending is not None:
            return
        if hasattr(self, "child") and self.child.active:
            self.child.cancel(c, reason)
        super().cancel(c, reason)

    def _cleanup(self, c, o, dt, cmd):
        if hasattr(self, "child") and self.child.active:
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            if result.status == SkillStatus.RUNNING:
                return
            if result.status == SkillStatus.FAILED:
                self.finish(SkillStatus.FAILED, reason="CHILD_CLEANUP_FAILED:" + result.reason)
                return
            self.transition(c, "CLEANUP")
        super()._cleanup(c, o, dt, cmd)
