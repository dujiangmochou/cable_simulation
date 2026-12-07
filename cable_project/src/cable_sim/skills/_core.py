# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Nonblocking action contracts. All time is supplied by the physical runtime."""

import copy
import math
import uuid
from dataclasses import dataclass, field
from enum import Enum


class SkillStatus(str, Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SkillOutcome(str, Enum):
    REACHED = "REACHED"
    GRASPED = "GRASPED"
    FREE = "FREE"
    EXPOSED = "EXPOSED"
    BLOCKED = "BLOCKED"
    WORKSPACE_LIMIT = "WORKSPACE_LIMIT"
    REGRASPED = "REGRASPED"
    CUT = "CUT"
    ALREADY_FREE = "ALREADY_FREE"
    TRANSPORTED = "TRANSPORTED"
    RELEASED = "RELEASED"
    PLACED = "PLACED"
    ROUTED = "ROUTED"
    SEATED = "SEATED"
    READY_FOR_SEAT = "READY_FOR_SEAT"
    INSERTED = "INSERTED"


@dataclass(frozen=True)
class GraspHandle:
    """Material identity only; never creates a physical constraint.

    Args:
        cable_id: Original episode cable identity, retained after cutting.
        material_s_m: Original rest arclength [m]. Interior cut faces are ambiguous
            and are rejected as grasp coordinates.
        arm: Holding arm index.
        mode: ``connector`` or ``bare``.
        end: Original connector index, required for connector grasps.
        local_point_m: Connector-local contact point [m].
    """

    cable_id: str
    material_s_m: float
    arm: int
    mode: str = "bare"
    end: int | None = None
    local_point_m: tuple = (0.0, 0.0, -0.009)

    def __post_init__(self):
        object.__setattr__(self, "local_point_m", tuple(self.local_point_m))
        if not self.cable_id or not math.isfinite(self.material_s_m) or self.material_s_m < 0:
            raise ValueError("INVALID_MATERIAL_IDENTITY")
        if self.mode not in ("bare", "connector") or self.arm not in (0, 1):
            raise ValueError("UNSUPPORTED_GOAL")
        if self.mode == "connector" and self.end not in (0, 1):
            raise ValueError("INVALID_CONNECTOR_END")
        if len(self.local_point_m) != 3 or not all(math.isfinite(x) for x in self.local_point_m):
            raise ValueError("INVALID_LOCAL_POINT")


@dataclass
class SkillResult:
    """One control interval's complete command and measured decision.

    DONE denotes completion of this action, independently of TaskMonitor.
    ``command`` contains every robot channel, including retained targets.
    """

    status: SkillStatus
    outcome: SkillOutcome | None
    reason: str
    command: dict
    phase_id: str
    metrics: dict = field(default_factory=dict)
    handle: GraspHandle | None = None


class CableSkill:
    """Experimental base for simulation-time start/tick/cancel actions.

    Goals are copied at start. A context owns feedback, planning and the sole
    command application boundary; actions never step physics or reset a scene.
    """

    def start(self, context, goal: dict) -> "CableSkill":
        """Fix a goal against the current state without advancing simulation."""
        if getattr(self, "active", False):
            raise RuntimeError("ACTION_ALREADY_RUNNING")
        parent = getattr(self, "_parent", None)
        owner = getattr(context, "_skill_owner", None)
        root = parent._root if parent is not None else self
        if owner is not None and owner.active and owner is not root:
            raise RuntimeError("CONTEXT_ACTION_RUNNING")
        self.__dict__.clear()
        self._root, self._context = root, context
        if parent is not None:
            self._parent = parent
        else:
            context._skill_owner = self
        self.goal = copy.deepcopy(goal)
        self.instance_id = str(uuid.uuid4())
        self.started = context.time
        self.entered = context.time
        self.phase = "START"
        self.active = True
        self.terminal = None
        self.pending = None
        self.handle = None
        self.metrics = {}
        self.stable = 0.0
        self.slip_time = 0.0
        self.held_reference = None
        self.timeout = 30.0
        self._last_tick_time = context.time
        self._last_result = None
        self.feedback_dt = 0.0
        try:
            if not isinstance(self.goal, dict):
                raise ValueError("INVALID_GOAL")
            self.timeout = float(self.goal.get("timeout_s", 30.0))
            supported = getattr(context, "supported_skills", None)
            if supported is not None and type(self).__name__ not in supported:
                raise ValueError("UNSUPPORTED_GOAL:SCENE_ACTION_PAIR")
            if not math.isfinite(self.timeout) or self.timeout <= 0:
                raise ValueError("INVALID_TIMEOUT")
            self._start(context)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self.pending = (SkillStatus.FAILED, None, str(exc))
            self.phase = "CLEANUP"
            self.entered = context.time
        return self

    def _start(self, context):
        pass

    def _start_child(self, action, context, goal):
        action._parent = self
        return action.start(context, goal)

    def transition(self, context, phase):
        self.phase, self.entered, self.stable = phase, context.time, 0.0

    def cancel(self, context, reason: str) -> None:
        """Request bounded physical cleanup; subsequent tick performs it."""
        if self.active and self.terminal is None and self.pending is None:
            self.pending = (SkillStatus.CANCELLED, None, str(reason))
            self.transition(context, "CLEANUP")

    def finish(self, status, outcome=None, reason=""):
        self.terminal = status, outcome, reason
        self.active = False

    def fail(self, context, reason):
        if hasattr(self, "child") and self.child.active:
            self.child.cancel(context, reason)
        self.pending = (SkillStatus.FAILED, None, reason)
        self.transition(context, "CLEANUP")

    def tick(self, context, observation: dict, control_dt: float) -> SkillResult:
        """Return commands and a decision from this interval's truth feedback."""
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("INVALID_CONTROL_DT")
        if context is not self._context:
            raise ValueError("ACTION_CONTEXT_MISMATCH")
        if not math.isfinite(observation["time_s"]) or abs(observation["time_s"] - context.time) > 1e-7:
            raise ValueError("STALE_OBSERVATION")
        if context.time < self._last_tick_time:
            raise ValueError("SIMULATION_TIME_REVERSED")
        command = context.hold_command()
        if self.terminal is not None and self._last_result is not None:
            result = copy.deepcopy(self._last_result)
            # An old action must never replay an event or overwrite a later
            # action's retained actuator targets during handoff.
            result.command = command
            return result
        if self._last_result is not None and context.time == self._last_tick_time:
            return copy.deepcopy(self._last_result)
        self.feedback_dt = min(control_dt, context.time - self._last_tick_time)
        self._last_tick_time = context.time
        if self.terminal is None:
            if context.time - self.started >= self.timeout and self.phase != "CLEANUP":
                self.fail(context, "TIMEOUT")
            try:
                if self.phase == "CLEANUP":
                    self._cleanup(context, observation, control_dt, command)
                else:
                    self._tick(context, observation, control_dt, command)
            except (ValueError, KeyError, IndexError, RuntimeError, TypeError) as exc:
                if self.phase == "CLEANUP":
                    self.finish(SkillStatus.FAILED, reason="CLEANUP_EXCEPTION:" + str(exc))
                else:
                    self.fail(context, str(exc))
                command = context.hold_command()
        status, outcome, reason = self.terminal or (SkillStatus.RUNNING, None, "")
        result = SkillResult(status, outcome, reason, command, self.phase, copy.deepcopy(self.metrics), self.handle)
        self._last_result = copy.deepcopy(result)
        return result

    def _cleanup(self, context, observation, dt, command):
        # Holding actuator targets decelerates a loaded arm without dropping it.
        speed = max(observation["arm_speed_m_s"])
        if speed < 0.015:
            self.stable += self.feedback_dt
        else:
            self.stable = 0.0
        if self.stable >= 0.15:
            self.finish(*self.pending)
        elif context.time - self.entered > 2.0:
            self.finish(SkillStatus.FAILED, reason="CLEANUP_FAILED:" + self.pending[2])

    def _tick(self, context, observation, dt, command):
        raise NotImplementedError

    def held(self, context, observation, dt, *, slip_limit_m=0.008):
        measured = context.measure(self.handle, observation)
        relative = measured.get("relative_point_m")
        if relative is not None:
            if self.held_reference is None and measured["grasp_valid"]:
                self.held_reference = tuple(relative)
            if self.held_reference is not None:
                drift = math.dist(relative, self.held_reference)
                measured["relative_slip_m"] = max(drift, measured.get("relative_slip_m") or 0.0)
                measured["grasp_valid"] = measured["grasp_valid"] and drift < slip_limit_m
        self.metrics.update(measured)
        self.slip_time = self.slip_time + self.feedback_dt if not measured["grasp_valid"] else 0.0
        if self.slip_time > 0.15:
            self.fail(context, measured.get("grasp_invalid_reason") or "SLIP")
            return None
        if not measured["grasp_valid"]:
            return None
        return measured

    def dwell(self, condition, dt, *, seconds=0.15):
        self.stable = self.stable + self.feedback_dt if condition else 0.0
        return self.stable >= seconds
