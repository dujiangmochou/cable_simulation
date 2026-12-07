# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental removal scheduling; physics remains exclusively runner-owned."""

import copy
import time
from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np

from cable_sim._episode_geometry import _segment_distances

from ._actions import CutCable, GraspCable, MoveTo, PlaceCable, PullCable, RegraspCable, ReleaseCable
from ._core import GraspHandle, SkillOutcome, SkillStatus


def _candidate_key(handle):
    return str(
        (handle.cable_id, round(float(handle.material_s_m), 9), tuple(round(float(x), 6) for x in handle.local_point_m))
    )


class RemovalTaskState(str, Enum):
    SELECT = "SELECT"
    GRASP = "GRASP"
    PULL = "PULL"
    CUT = "CUT"
    PLACE = "PLACE"
    RECOVER = "RECOVER"
    VERIFY = "VERIFY"
    SUCCESS = "SUCCESS"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


@dataclass
class RemovalTaskConfig:
    """Experimental scheduling limits, independent of authoritative episode rules.

    Durations are simulation seconds. Action dictionaries accept existing skill
    goal options; material identities and task permissions are assigned by FSM.
    """

    max_pulls: int = 12
    max_replans: int = 2
    max_regrasps: int = 2
    max_cuts: int = 2
    max_grasps: int = 6
    max_places: int = 3
    max_recoveries: int = 5
    max_no_progress: int = 10
    max_candidate_updates: int = 3
    candidate_update_seconds: float = 0.25
    recovery_seconds: float = 25.0
    cleanup_seconds: float = 18.0
    progress_threshold_m: float = 0.002
    transport_grasp_span_limit_m: float | None = None
    """Optional maximum original-material distance from a holding point to an end."""
    pull: dict = field(
        default_factory=lambda: {
            "direction": [0, -0.8, 0.6],
            "distance_m": 0.08,
            "speed_m_s": 0.025,
            "load_limit_N": 3,
            "timeout_s": 18,
        }
    )
    replan_directions: list = field(default_factory=lambda: [[0.4, -0.6, 0.7], [0, 0, 1]])
    grasp: dict = field(default_factory=lambda: {"timeout_s": 30})
    cut: dict = field(default_factory=lambda: {"timeout_s": 45})
    cut_sites_m: dict = field(default_factory=dict)
    """Optional original-material cut priors [m], still checked against live rules."""
    cut_sites_only: bool = False
    """Restrict scheduled cuts to explicit cut_sites_m entries when enabled."""
    preferred_endpoints: list = field(default_factory=list)
    """Optional ordered [cable_id, original connector end] planning priors."""
    place: dict = field(
        default_factory=lambda: {
            "basket_id": "collection",
            "release_mode": "inside",
            "speed_m_s": 0.08,
            "timeout_s": 85,
        }
    )

    def __post_init__(self):
        if type(self.cut_sites_only) is not bool:
            raise ValueError("INVALID_EXPLICIT_CUT_POLICY")
        for name, value in asdict(self).items():
            if name.startswith("max_") and (type(value) is not int or value < 0):
                raise ValueError("INVALID_TASK_LIMIT:" + name)
            if name.endswith("seconds") or name == "progress_threshold_m":
                if not np.isfinite(value) or value <= 0:
                    raise ValueError("INVALID_TASK_LIMIT:" + name)
        if self.cleanup_seconds < 18:
            raise ValueError("CLEANUP_GRACE_TOO_SHORT")
        if self.transport_grasp_span_limit_m is not None and (
            not np.isfinite(self.transport_grasp_span_limit_m) or self.transport_grasp_span_limit_m <= 0
        ):
            raise ValueError("INVALID_TRANSPORT_GRASP_SPAN")
        for options in (self.pull, self.grasp, self.cut, self.place):
            if not isinstance(options, dict) or set(options) & {
                "handle",
                "task_rules",
                "cable_id",
                "arm",
                "mode",
                "end",
                "local_point_m",
                "cut_budget",
                "target_ids",
                "allowed_cut_intervals_fraction",
            }:
                raise ValueError("TASK_OPTIONS_CANNOT_OVERRIDE_IDENTITY_OR_RULES")
        for direction in [self.pull.get("direction", [0, 0, 1]), *self.replan_directions]:
            d = np.asarray(direction, dtype=float)
            if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-8:
                raise ValueError("INVALID_TASK_PULL_DIRECTION")
        for cable, site in self.cut_sites_m.items():
            if not isinstance(cable, str) or not np.isfinite(site) or site <= 0:
                raise ValueError("INVALID_TASK_CUT_PRIOR")
        for cable, end in self.preferred_endpoints:
            if not isinstance(cable, str) or type(end) is not int or end not in (0, 1):
                raise ValueError("INVALID_TASK_ENDPOINT_PRIOR")


class SkillExecutor:
    """Experimental single-root owner with deferred, exactly-once consumption.

    A terminal result remains owned until its command's physical interval has
    advanced. This also prevents an incoming action overwriting that command.
    """

    def __init__(self, context):
        self.context = context
        self.action = None
        self.result = None
        self.terminal_time = None
        self.cancel_sent = False
        self.history = []

    def start(self, action, goal):
        """Start one existing skill with sole ownership of this context."""
        if self.action is not None:
            raise RuntimeError("EXECUTOR_ROOT_NOT_CONSUMED")
        self.action = action.start(self.context, goal)
        self.result = None
        self.terminal_time = None
        self.cancel_sent = False

    def cancel(self, reason):
        """Send at most one cleanup request to the current instance."""
        if self.action is not None and self.terminal_time is None and not self.cancel_sent:
            self.action.cancel(self.context, reason)
            self.cancel_sent = True

    def tick(self, observation, dt):
        """Read one result without applying its command or advancing physics."""
        if self.action is None:
            return None
        if self.terminal_time is not None:
            raise RuntimeError("TERMINAL_COMMAND_ALREADY_RETURNED")
        self.result = self.action.tick(self.context, observation, dt)
        if self.result.status != SkillStatus.RUNNING:
            self.terminal_time = self.context.time
        return self.result

    def consume(self):
        """Release a terminal root only after its physical command interval."""
        if self.terminal_time is None or self.context.time <= self.terminal_time:
            return None
        entry = {
            "skill": type(self.action).__name__,
            "instance_id": self.action.instance_id,
            "goal": copy.deepcopy(self.action.goal),
            "elapsed_s": self.context.time - self.action.started,
            **asdict(self.result),
        }
        self.history.append(entry)
        if getattr(self.context, "_skill_owner", None) is self.action:
            self.context._skill_owner = None
        self.action = None
        self.terminal_time = None
        return entry


class _RemovalMonitor:
    """Add release/robot-support gating to unchanged TaskMonitor geometry.

    The original monitor reads every original target cell and connector, handles
    explicitly allowed fixed remnants, and enforces cutting rules. Its hold is
    not used: this independent monitor times the stronger released condition.
    """

    def __init__(self, context):
        self.context = context
        self.hold = 0.0
        self.last_time = context.time
        self.result = {}

    def update(self, *, verify):
        c, r = self.context, self.context.runtime
        r.monitor.update(r, 0.0)
        geometry = copy.deepcopy(r.monitor.result)
        task = r.record.data["task"]
        fragments = {d["fragment_id"]: d for d in geometry["fragments"]}
        destinations, bodies = [], []
        for i, wire in enumerate(r.record.data["wires"]):
            if wire["id"] not in task["target_ids"]:
                continue
            for fragment in r.fragments(i):
                destinations.append({**fragment, **fragments[fragment["fragment_id"]]})
                bodies.extend(c._component_bodies(i, fragment))
        first, second, shape_body = c._contacts()
        robot_bodies = [b for arm in r.robots.arms for b in arm.bodies]
        if getattr(r, "tool", None) is not None:
            robot_bodies.extend(r.tool.bodies)
        robot_contact = bool(
            np.any(
                (np.isin(shape_body[first], bodies) & np.isin(shape_body[second], robot_bodies))
                | (np.isin(shape_body[second], bodies) & np.isin(shape_body[first], robot_bodies))
            )
        )
        # Registered handles alone are not evidence of contact. Actual contacts
        # with every robot link gate release, including unregistered support.
        released = not robot_contact
        observation = c.observe()
        grippers_open = all(x is None or x > 0.025 for x in observation["openings_m"])
        contained = bool(destinations) and all(d["collected"] for d in destinations)
        satisfied = (
            contained
            and released
            and grippers_open
            and not geometry["failure"]
            and geometry["removed_fraction"] >= task["required_removed_fraction"] - 1e-9
        )
        elapsed = max(0.0, c.time - self.last_time)
        self.last_time = c.time
        self.hold = self.hold + elapsed if verify and satisfied else 0.0
        self.result = {
            **geometry,
            "success": bool(verify and satisfied and self.hold >= task["hold_seconds"]),
            "hold_seconds": self.hold,
            "required_hold_seconds": task["hold_seconds"],
            "all_material_contained": contained,
            "released_without_robot_support": released,
            "grippers_open": grippers_open,
            "ready_for_verify": satisfied,
            "destinations": destinations,
        }
        return self.result


def _grasp_candidates(
    c, destinations, *, audit=None, balanced=False, preferred_endpoints=(), accept=None, first_only=False
):
    """Use the physical runner's GT endpoint/inset geometry and skill preflight."""
    r = c.runtime
    all_cells = [(i, cell) for i, controller in enumerate(r.controllers) for cell in controller.topology.cells]
    segments = np.array([[r.section(i, cell.lo)[0], r.section(i, cell.hi)[0]] for i, cell in all_cells])
    options, requests = [], []
    for fragment in destinations:
        if fragment["collected"]:
            continue
        i = next(i for i, w in enumerate(r.record.data["wires"]) if w["id"] == fragment["cable_id"])
        view, top = r.views[i], r.controllers[i].topology
        endpoints = []
        fixed = {
            x["end"]
            for x in r.record.data["task"].get("constraints", [])
            if x.get("type") == "fixed_endpoint" and x["cable_id"] == fragment["cable_id"]
        }
        for end in fragment["plug_ends"]:
            if end in fixed:
                continue
            length = view.specs[end]["dimensions_m"]["housing"][2]
            # Prefer the existing action's balanced default housing point.
            if view.specs[end].get("type") == "rj45" and r.record.data.get("removal_installation"):
                head_length = view.specs[end]["dimensions_m"]["metal"][2]
                axial_points = [-length - 0.94 * head_length]
            else:
                axial_points = [-min(0.009, length / 2), -length / 2, -0.75 * length, -0.25 * length]
                front_length = view.specs[end]["dimensions_m"].get("metal", [0, 0, 0])[2]
                axial_points.extend(
                    -length - fraction * front_length for fraction in (0.5, 0.8, 0.2) if front_length > 0
                )
            for axial in dict.fromkeys(axial_points):
                local = (0.0, 0.0, axial)
                endpoints.append(
                    GraspHandle(fragment["cable_id"], 0.0 if end == 0 else top.length, 0, "connector", end, local)
                )
        lo, hi = fragment["interval_m"]
        if hi - lo >= 0.014:
            for end, face in ((0, lo), (1, hi)):
                if face < 1e-7 or face > top.length - 1e-7:
                    continue
                for inset in sorted({min(x, 0.4 * (hi - lo)) for x in (0.002, 0.005, 0.008, 0.012)}):
                    endpoints.append(GraspHandle(fragment["cable_id"], face + (inset if end == 0 else -inset), 0))
        if balanced:
            endpoints = [
                GraspHandle(fragment["cable_id"], lo + fraction * (hi - lo), 0) for fraction in (0.5, 0.4, 0.6)
            ]
        requests.extend((i, fragment, handle) for handle in endpoints)
    ranks = {tuple(pair): rank for rank, pair in enumerate(preferred_endpoints)}
    if ranks:
        requests.sort(
            key=lambda item: _candidate_rank({"handle": asdict(item[2]), "plug_ends": item[1]["plug_ends"]}, ranks)
        )
    for i, fragment, handle in requests:
        diagnostic = {"handle": asdict(handle)}
        sweep = None
        try:
            c.grasp_goal(asdict(handle))
            point = np.asarray(c.measure(handle, c.observe())["point_m"])
            if accept is not None and not accept(handle, point):
                if audit is not None:
                    audit.append({**diagnostic, "accepted": False, "reason": "INELIGIBLE"})
                continue
            other = segments[
                [j != i or abs((cell.lo + cell.hi) / 2 - handle.material_s_m) > 0.05 for j, cell in all_cells]
            ]
            clearance = float(_segment_distances(np.array([[point, point]]), other).min()) if len(other) else 1.0
            covered = np.any(
                (np.linalg.norm(other[:, :, :2] - point[:2], axis=2) < 0.012) & (other[:, :, 2] > point[2] + 0.012)
            )
            if clearance <= 0.006 or covered:
                if audit is not None:
                    audit.append(
                        {
                            **diagnostic,
                            "accepted": False,
                            "reason": "COVERED" if covered else "MATERIAL_CLEARANCE",
                            "clearance_m": clearance,
                        }
                    )
                continue
            if hasattr(c, "grasp_geometry") and hasattr(c, "grasp_clearance"):
                sweep = c.grasp_clearance(handle, c.grasp_geometry(handle))
                if not sweep["clear"]:
                    if audit is not None:
                        audit.append(
                            {
                                **diagnostic,
                                "accepted": False,
                                "reason": "CLOSING_SWEEP_MATERIAL",
                                "closing_sweep": sweep,
                            }
                        )
                    continue
            plan = c.grasp_plan(handle)
            if hasattr(c, "grasp_clearance"):
                sweep = c.grasp_clearance(handle, plan)
                if not sweep["clear"]:
                    if audit is not None:
                        audit.append(
                            {
                                **diagnostic,
                                "accepted": False,
                                "reason": "CLOSING_SWEEP_MATERIAL",
                                "closing_sweep": sweep,
                            }
                        )
                    continue
        except (ValueError, KeyError, IndexError) as exc:
            if audit is not None:
                audit.append({**diagnostic, "accepted": False, "reason": str(exc)})
            continue
        if audit is not None:
            audit.append(
                {**diagnostic, "accepted": True, "plan": plan, "clearance_m": clearance, "closing_sweep": sweep}
            )
        options.append(
            {
                "handle": asdict(handle),
                "point_m": point.tolist(),
                "clearance_m": clearance,
                "interval_m": fragment["interval_m"],
                "plug_ends": list(fragment["plug_ends"]),
                "closing_sweep": sweep,
            }
        )
        if first_only:
            break
    return options


def _candidate_rank(candidate, ranks):
    """Rank a cut face by its retained original plugs, not its local face end."""
    handle = candidate["handle"]
    ends = [handle["end"]] if handle["mode"] == "connector" else candidate.get("plug_ends", [])
    return min((ranks.get((handle["cable_id"], end), len(ranks)) for end in ends), default=len(ranks))


class RemovalTaskFSM:
    """Experimental bounded task policy over the existing Episode GT actions.

    Call tick once per advancing 1/60 s observation, apply its complete command,
    then advance physics once. No method here applies commands or steps physics.
    """

    def __init__(self, context, *, config=None):
        self.context = context
        self.config = config or RemovalTaskConfig()
        r = context.runtime
        if r.record.data["scene"] != "removal":
            raise ValueError("REMOVAL_EPISODE_REQUIRED")
        self.rules = copy.deepcopy(r.record.data["task"])
        if not self.rules["target_ids"] or len(set(self.rules["target_ids"])) != len(self.rules["target_ids"]):
            raise ValueError("INVALID_TASK_TARGETS")
        self.executor = SkillExecutor(context)
        self.monitor = _RemovalMonitor(context)
        self.state = RemovalTaskState.SELECT
        self.reason = ""
        self.transitions = []
        self.failures = []
        self.started = context.time
        self.last_tick = None
        self.recovery_started = None
        self.recovery_role = None
        self.pull_direction = self.config.pull.get("direction", [0, 0, 1])
        self.progress_origins = {}
        self.progress_best = {}
        self.collected_best = 0.0
        self.blackboard = {
            "rules": self.rules,
            "original_targets": [],
            "candidate": None,
            "handle": None,
            "resolved_component": None,
            "root": None,
            "last_result": None,
            "cut_rejections": [],
            "attempts": {},
            "temporary_failures": {},
            "no_progress": 0,
            "candidate_updates": 0,
            "next_candidate_time": context.time,
            "pause_requested": False,
            "cancel_requested": None,
            "cancel_time_s": None,
            "final_hold_seconds": 0.0,
            "reason": "",
            "recovery_cause": "",
        }
        for cable_id in self.rules["target_ids"]:
            i = next(i for i, w in enumerate(r.record.data["wires"]) if w["id"] == cable_id)
            self.blackboard["original_targets"].append(
                {"cable_id": cable_id, "interval_m": [0.0, r.controllers[i].topology.length], "connector_ends": [0, 1]}
            )
            self.blackboard["attempts"][cable_id] = dict.fromkeys(
                ("pulls", "replans", "regrasps", "cuts", "grasps", "places", "recoveries"), 0
            )

    @property
    def terminal(self):
        """Whether normal task scheduling has ended."""
        return self.state in (RemovalTaskState.SUCCESS, RemovalTaskState.STOPPED, RemovalTaskState.ERROR)

    def cancel(self, reason="TASK_CANCEL_REQUEST"):
        """Request cancellation once, retaining the active root through cleanup."""
        if not self.terminal and self.blackboard["cancel_requested"] is None:
            self.blackboard["cancel_requested"] = reason
            self.blackboard["cancel_time_s"] = self.context.time
            self.executor.cancel(reason)

    def _transition(self, state, reason):
        b, c = self.blackboard, self.context
        self.transitions.append(
            {
                "sim_time_s": c.time,
                "step_count": c.observe()["step_count"],
                "old_state": self.state,
                "new_state": state,
                "reason": reason,
                "root": copy.deepcopy(b["root"]),
                "result": copy.deepcopy(b["last_result"]),
                "material_identity": b["handle"],
                "resolved_component": b["resolved_component"],
                "actual_progress": copy.deepcopy(self.progress_best),
                "collected_length_m": self.collected_best,
                "attempts": copy.deepcopy(b["attempts"]),
                "no_progress": b["no_progress"],
                "authoritative_events": copy.deepcopy(c.runtime.events),
            }
        )
        if self.state == RemovalTaskState.SELECT and state == RemovalTaskState.GRASP:
            self.transitions[-1]["candidate_selection"] = copy.deepcopy(b.get("candidate_selection"))
        self.state, self.reason = state, reason
        b["reason"] = reason
        if state == RemovalTaskState.RECOVER and self.recovery_started is None:
            self.recovery_started = c.time
            b["recovery_cause"] = reason

    def _start(self, action, goal):
        self.executor.start(action, goal)
        self.blackboard["root"] = {
            "skill_id": type(action).__name__,
            "instance_id": action.instance_id,
            "goal": copy.deepcopy(goal),
        }
        self._transition(self.state, "START_" + type(action).__name__)

    def _attempt(self, name):
        b = self.blackboard
        cable_id = b["handle"]["cable_id"]
        attempts = b["attempts"][cable_id]
        limit = getattr(self.config, "max_" + name)
        if attempts[name] >= limit:
            return False
        attempts[name] += 1
        return True

    def _measurement(self, o):
        if self.blackboard["handle"] is None:
            return None
        handle = GraspHandle(**self.blackboard["handle"])
        m = self.context.measure(handle, o)
        self.blackboard["resolved_component"] = m
        return m

    def _progress(self, m):
        progress = False
        if m is not None:
            h = self.blackboard["handle"]
            key = f"{h['cable_id']}:{h['material_s_m']:.9f}"
            origin = self.progress_origins.setdefault(key, m["point_m"])
            distance = float(np.linalg.norm(np.asarray(m["point_m"]) - origin))
            if distance > self.progress_best.get(key, 0.0) + self.config.progress_threshold_m:
                self.progress_best[key] = distance
                progress = True
        collected = sum(
            d["interval_m"][1] - d["interval_m"][0]
            for d in self.monitor.result["destinations"]
            if d["collected"] and not d.get("allowed_fixed_remnant")
        )
        if collected > self.collected_best + self.config.progress_threshold_m:
            self.collected_best, progress = collected, True
        return progress

    def _cut_goal(self):
        c, b = self.context, self.blackboard
        handle = GraspHandle(**b["handle"])
        if self.rules["cut_budget"] <= 0:
            return None
        if b["attempts"][handle.cable_id]["cuts"] >= self.config.max_cuts:
            return None
        if self.config.cut_sites_only and handle.cable_id not in self.config.cut_sites_m:
            return None
        length = c.runtime.controllers[c._wire(handle)].topology.length
        intervals = self.rules["allowed_cut_intervals_fraction"]
        choices = (
            [copy.deepcopy(self.config.cut)]
            if any(k in self.config.cut for k in ("interval_m", "material_s_m"))
            else [{**self.config.cut, "interval_m": [lo * length, hi * length]} for lo, hi in intervals]
        )
        if handle.cable_id in self.config.cut_sites_m:
            prior = {**self.config.cut, "material_s_m": self.config.cut_sites_m[handle.cable_id]}
            choices = [prior] if self.config.cut_sites_only else [prior, *choices]
        for goal in choices:
            try:
                if "interval_m" in goal and "material_s_m" not in goal:
                    _, fragment, _ = c._resolve(handle)
                    lo, hi = fragment["interval_m"]
                    goal["interval_m"] = [max(lo + 1e-8, goal["interval_m"][0]), min(hi - 1e-8, goal["interval_m"][1])]
                    if goal["interval_m"][0] >= goal["interval_m"][1]:
                        continue
                site = c.cut_site(handle, goal)
                c.check_cut_permission(handle, site)
                return {**goal, "handle": asdict(handle), "material_s_m": site}
            except ValueError as exc:
                b["cut_rejections"].append({"time_s": c.time, "goal": copy.deepcopy(goal), "reason": str(exc)})
                continue
        return None

    def _handle_terminal(self, entry, o):
        b = self.blackboard
        result = self.executor.result
        b["last_result"] = entry
        # A regrasp may have changed the holding point before later failure or
        # cancellation. Resolve its returned material identity in every status.
        if result.handle is not None:
            b["handle"] = asdict(result.handle)
        m = self._measurement(o)
        progressed = self._progress(m)
        b["no_progress"] = 0 if progressed else b["no_progress"] + 1
        if progressed and self.state != RemovalTaskState.RECOVER:
            self.recovery_started = None
        if result.status in (SkillStatus.FAILED, SkillStatus.CANCELLED):
            self.failures.append({"task_state": self.state, **entry})
        if result.status == SkillStatus.FAILED or result.outcome in (
            SkillOutcome.BLOCKED,
            SkillOutcome.WORKSPACE_LIMIT,
        ):
            h = GraspHandle(**b["handle"])
            b["temporary_failures"][_candidate_key(h)] = {
                "point_m": m["point_m"],
                "time_s": self.context.time,
                "reason": result.reason,
                "cut_count": self.context.runtime.monitor.cut_count,
            }
        # CutCable alone owns commit/retraction. Check both its metric and the
        # authoritative event even for FAILED/CANCELLED post-commit outcomes.
        if entry["skill"] == "CutCable":
            site = result.metrics.get("cut_material_s_m", entry["goal"].get("material_s_m"))
            events = [
                e
                for e in self.context.runtime.events
                if e["cable_id"] == b["handle"]["cable_id"]
                and site is not None
                and abs(e["material_s_m"] - site) < 1e-8
            ]
            committed = bool(result.metrics.get("committed") or events)
            b["last_result"]["authoritative_events"] = events
            b["last_result"]["committed"] = committed
            if result.metrics.get("committed") and not events:
                self._transition(RemovalTaskState.ERROR, "CUT_COMMIT_EVENT_MISSING")
                return
            if not self.context.tool_clear(GraspHandle(**b["handle"]), o) or o["blade_angle_rad"] < 0.79:
                self._transition(RemovalTaskState.ERROR, "CUT_CLEANUP_INCOMPLETE")
                return
            if result.reason.startswith(("CUT_RETRACTION_", "CLEANUP_")):
                self._transition(RemovalTaskState.ERROR, "CUT_CLEANUP_INCOMPLETE:" + result.reason)
                return
            if result.reason == "CUT_FORBIDDEN_CORE":
                self._transition(RemovalTaskState.ERROR, "SCHEDULER_CUT_FORBIDDEN_CORE")
                return
            if result.outcome == SkillOutcome.CUT and not events:
                self._transition(RemovalTaskState.ERROR, "CUT_EVENT_MISSING")
                return
            if committed and not b["cancel_requested"]:
                # A verified topology change starts a new extraction attempt.
                # Do not carry an expired pre-cut recovery deadline into it.
                self.recovery_started = None
                b["no_progress"] = 0
                self._transition(
                    RemovalTaskState.PULL if m["grasp_valid"] else RemovalTaskState.RECOVER, "COMMITTED_CUT_REPARSED"
                )
                return
            prior = entry["goal"].get("planning_prior") or entry["goal"].get("planning_priors_by_cable", {}).get(
                b["handle"]["cable_id"]
            )
            if prior and result.status == SkillStatus.FAILED and not b["cancel_requested"]:
                self._transition(RemovalTaskState.STOPPED, "FIXED_CUT_PLAN_FAILED:" + result.reason)
                return
        if result.status == SkillStatus.FAILED and result.reason.startswith(
            ("CLEANUP_", "GRASP_CLEANUP_", "RELEASE_CLEANUP_", "CHILD_CLEANUP_", "RECEIVER_GRASP_CLEANUP_")
        ):
            self._transition(RemovalTaskState.ERROR, "cleanup_incomplete:" + result.reason)
            return
        if b["cancel_requested"]:
            self._transition(RemovalTaskState.STOPPED, b["cancel_requested"])
            return
        if result.status != SkillStatus.DONE:
            self._transition(RemovalTaskState.RECOVER, result.reason)
            return
        if self.state == RemovalTaskState.GRASP:
            if result.outcome != SkillOutcome.GRASPED or result.handle is None:
                self._transition(RemovalTaskState.ERROR, "UNEXPECTED_GRASP_RESULT")
            else:
                b["handle"] = asdict(result.handle)
                self._transition(RemovalTaskState.PULL, "GRASPED")
        elif self.state == RemovalTaskState.PULL:
            if result.outcome == SkillOutcome.FREE:
                if self._needs_balanced_grasp(m):
                    self._transition(RemovalTaskState.RECOVER, "FREE_COMPONENT_NEEDS_BALANCED_GRASP")
                else:
                    self._transition(RemovalTaskState.PLACE, "FREE")
            elif result.outcome == SkillOutcome.EXPOSED:
                self._transition(RemovalTaskState.PULL, "REQUESTED_DISPLACEMENT_ONLY")
            elif result.outcome == SkillOutcome.BLOCKED:
                goal = self._cut_goal()
                self._transition(RemovalTaskState.CUT if goal else RemovalTaskState.RECOVER, result.reason or "BLOCKED")
            elif result.outcome == SkillOutcome.WORKSPACE_LIMIT:
                self._transition(RemovalTaskState.RECOVER, result.reason or "WORKSPACE_LIMIT")
            else:
                self._transition(RemovalTaskState.RECOVER, "UNEXPECTED_PULL_RESULT")
        elif self.state == RemovalTaskState.CUT:
            self._transition(
                RemovalTaskState.PULL if result.outcome == SkillOutcome.ALREADY_FREE else RemovalTaskState.RECOVER,
                "RECHECK_TRANSPORTABILITY",
            )
        elif self.state == RemovalTaskState.PLACE:
            if result.outcome == SkillOutcome.PLACED:
                if m["pad_count"] != 0:
                    self._transition(RemovalTaskState.RECOVER, "PLACED_BUT_ROBOT_CONTACT_REMAINS")
                else:
                    self.recovery_started = None
                    self._transition(RemovalTaskState.SELECT, "PLACED_RECHECK_ALL_TARGETS")
            else:
                self._transition(RemovalTaskState.RECOVER, "UNEXPECTED_PLACE_RESULT")
        elif self.state == RemovalTaskState.RECOVER:
            role, self.recovery_role = self.recovery_role, None
            if role == "regrasp" and result.outcome == SkillOutcome.REGRASPED:
                b["handle"] = asdict(result.handle)
                self._transition(
                    RemovalTaskState.PLACE
                    if m["free"] and not self._needs_balanced_grasp(m)
                    else RemovalTaskState.PULL,
                    "SUPPORTED_REGRASPED",
                )
            elif role == "release":
                if m["pad_count"] == 0 and o["openings_m"][b["handle"]["arm"]] > 0.025:
                    released = GraspHandle(**b["handle"])
                    previous = b["temporary_failures"].setdefault(_candidate_key(released), {})
                    # Gravity settling after our release does not make the
                    # exhausted grasp strategy eligible again on its own.
                    previous.update(
                        point_m=copy.deepcopy(m["point_m"]),
                        time_s=self.context.time,
                        cut_count=self.context.runtime.monitor.cut_count,
                        reason=previous.get("reason", b.get("recovery_cause")),
                        observation="supported_release_completed",
                    )
                    self.context.unregister_grasp(released)
                    b["handle"] = None
                    self.recovery_started = None
                    self._transition(RemovalTaskState.SELECT, "SUPPORTED_RELEASE_AND_WITHDRAWAL")
                else:
                    self._transition(RemovalTaskState.ERROR, "OLD_TARGET_STILL_HELD")
            elif role == "empty_retreat":
                if m["pad_count"] != 0:
                    self._transition(RemovalTaskState.STOPPED, "RETREAT_CONTACT_REMAINS")
                else:
                    self.context.unregister_grasp(GraspHandle(**b["handle"]))
                    b["handle"] = None
                    self.recovery_started = None
                    self._transition(RemovalTaskState.SELECT, "LOST_GRASP_WITHDRAWN")

    def _needs_balanced_grasp(self, measurement):
        limit = self.config.transport_grasp_span_limit_m
        if limit is None or not measurement["free"]:
            return False
        lo, hi = measurement["component_interval_m"]
        coordinate = self.blackboard["handle"]["material_s_m"]
        return max(coordinate - lo, hi - coordinate) > limit + 1e-6

    def _recover(self, o):
        b, c = self.blackboard, self.context
        m = self._measurement(o)
        if m is None:
            self._transition(RemovalTaskState.SELECT, "NO_HELD_IDENTITY")
            return
        if c.time - self.recovery_started >= self.config.recovery_seconds:
            self._transition(RemovalTaskState.STOPPED, "RECOVERY_TIME_LIMIT:" + b["recovery_cause"])
            return
        if self.reason.startswith(("UNSUPPORTED_GOAL", "TASK_RULES_", "INVALID_", "ARM_HAS_NO_GRIPPER")):
            self._transition(RemovalTaskState.STOPPED, "INCOMPATIBLE_TASK:" + self.reason)
            return
        if not self._attempt("recoveries"):
            self._transition(RemovalTaskState.STOPPED, "RECOVERY_LIMIT:" + b["recovery_cause"])
            return
        h = GraspHandle(**b["handle"])
        if m["grasp_valid"]:
            attempts = b["attempts"][h.cable_id]
            balance = self._needs_balanced_grasp(m)
            if not balance and attempts["replans"] < min(self.config.max_replans, len(self.config.replan_directions)):
                direction = self.config.replan_directions[attempts["replans"]]
                target = np.asarray(o["tcp"][h.arm]).copy()
                target[:3] += 0.015 * np.asarray(direction) / np.linalg.norm(direction)
                attempts["replans"] += 1
                if c.reachable(h.arm, target):
                    self.pull_direction = direction
                    self._transition(RemovalTaskState.PULL, "BOUNDED_PULL_REPLAN")
                    return
            if c.supported(h, o) and self._attempt("regrasps"):
                # Same-arm support release is guarded inside RegraspCable.
                destinations = self.monitor.result["destinations"]
                if balance:
                    destinations = [d for d in destinations if d["fragment_id"] == m["component_id"]]
                candidates = _grasp_candidates(c, destinations, balanced=balance)
                same = [
                    x
                    for x in candidates
                    if x["handle"]["cable_id"] == h.cable_id
                    and c.measure(GraspHandle(**x["handle"]), o)["component_id"] == m["component_id"]
                    and abs(x["handle"]["material_s_m"] - h.material_s_m) > 0.01
                ]
                if same:
                    self.recovery_role = "regrasp"
                    self._start(
                        RegraspCable(),
                        {
                            **same[0]["handle"],
                            "handle": asdict(h),
                            "receiving_arm": h.arm,
                            "timeout_s": max(30, self.config.grasp.get("timeout_s", 30)) if balance else 20,
                        },
                    )
                    return
            if not c.supported(h, o):
                # Establish support by a checked small lowering motion, never by
                # opening an unsupported payload. Failure is explicit and finite.
                target = np.asarray(o["tcp"][h.arm]).copy()
                target[2] -= 0.015
                if c.reachable(h.arm, target):
                    self.recovery_role = "support_lower"
                    self._start(
                        MoveTo(), {"arm": h.arm, "target_pose": target.tolist(), "timeout_s": 5, "speed_m_s": 0.015}
                    )
                    return
                self._transition(RemovalTaskState.STOPPED, "SUPPORT_REQUIRED_NO_FEASIBLE_MOTION")
                return
            i, fragment, _cells = c._resolve(h)
            axes = np.asarray(c.runtime.cell_segments(i))[
                [cell.body in fragment["body_ids"] for cell in c.runtime.controllers[i].topology.cells]
            ]
            points = axes.reshape(-1, 3)
            # ReleaseCable still checks actual containment and support. This
            # recovery region covers the current supported material, not success.
            points = np.vstack([points, c.runtime.asset.state.body_q.numpy()[c._component_bodies(i, fragment), :3]])
            region = [(points.min(0) - 0.08).tolist(), (points.max(0) + 0.08).tolist()]
            self.recovery_role = "release"
            self._start(ReleaseCable(), {"handle": asdict(h), "region_m": region, "timeout_s": 12})
        elif m["pad_count"] == 0:
            key = _candidate_key(h)
            b["temporary_failures"][key] = {
                "point_m": m["point_m"],
                "time_s": c.time,
                "cut_count": c.runtime.monitor.cut_count,
            }
            target = np.asarray(o["tcp"][h.arm]).copy()
            target[2] += 0.025
            self.recovery_role = "empty_retreat"
            self._start(MoveTo(), {"arm": h.arm, "target_pose": target.tolist(), "timeout_s": 5})
        else:
            if c.supported(h, o) and c.inside(h, c.release_region({}), o):
                self.recovery_role = "release"
                self._start(ReleaseCable(), {"handle": asdict(h), "timeout_s": 12})
            else:
                self._transition(RemovalTaskState.STOPPED, "UNCONFIRMED_GRASP_REQUIRES_SUPPORT")

    def tick(self, observation, control_dt):
        """Return one command; consume previous terminal only after advancement."""
        c, b = self.context, self.blackboard
        if abs(control_dt - 1 / 60) > 1e-10:
            raise ValueError("TASK_REQUIRES_60_HZ")
        if observation["time_s"] != c.time or (self.last_tick is not None and c.time <= self.last_tick):
            raise ValueError("TASK_REQUIRES_ADVANCING_OBSERVATION")
        if self.last_tick is not None and abs(c.time - self.last_tick - control_dt) > 1e-7:
            raise ValueError("TASK_CONTROL_INTERVAL_SKIPPED")
        if c.runtime.record.data["task"] != self.rules:
            raise RuntimeError("TASK_RULES_CHANGED_DURING_EXECUTION")
        self.last_tick = c.time
        self.monitor.update(verify=self.state == RemovalTaskState.VERIFY and self.executor.action is None)
        b["final_hold_seconds"] = self.monitor.hold
        entry = self.executor.consume()
        if entry is not None:
            self._handle_terminal(entry, observation)
        if self.terminal:
            return c.hold_command()
        if b["cancel_requested"]:
            self.executor.cancel(b["cancel_requested"])
            if self.executor.action is None:
                self._transition(RemovalTaskState.STOPPED, b["cancel_requested"])
                return c.hold_command()
            if c.time - b["cancel_time_s"] >= self.config.cleanup_seconds:
                self._transition(RemovalTaskState.ERROR, "cleanup_incomplete:TASK_CANCEL_GRACE_EXHAUSTED")
                return c.hold_command()
        if self.executor.action is not None:
            return self.executor.tick(observation, control_dt).command
        if b["pause_requested"]:
            return c.hold_command()
        if b["no_progress"] >= self.config.max_no_progress:
            self._transition(RemovalTaskState.STOPPED, "TASK_NO_PROGRESS_LIMIT")
            return c.hold_command()
        if self.state == RemovalTaskState.SELECT:
            if self.monitor.result["ready_for_verify"]:
                self._transition(RemovalTaskState.VERIFY, "ALL_ORIGINAL_MATERIAL_RELEASED_IN_REGION")
            elif c.time >= b["next_candidate_time"]:

                def eligible(handle, point):
                    previous = b["temporary_failures"].get(_candidate_key(handle))
                    unchanged_failure = (
                        previous
                        and previous.get("cut_count") == c.runtime.monitor.cut_count
                        and np.linalg.norm(np.asarray(point) - previous["point_m"]) < 0.03
                    )
                    return not unchanged_failure and b["attempts"][handle.cable_id]["grasps"] < self.config.max_grasps

                candidate_audit = []
                selection_started = time.perf_counter()
                options = _grasp_candidates(
                    c,
                    self.monitor.result["destinations"],
                    audit=candidate_audit,
                    preferred_endpoints=self.config.preferred_endpoints,
                    accept=eligible,
                    first_only=True,
                )
                b["candidate_selection"] = {
                    "wall_seconds": time.perf_counter() - selection_started,
                    "policy": "first_eligible_preferred_collision_checked_grasp",
                    "candidates": candidate_audit,
                }
                usable = [option for option in options if eligible(GraspHandle(**option["handle"]), option["point_m"])]
                if usable:
                    ranks = {tuple(pair): rank for rank, pair in enumerate(self.config.preferred_endpoints)}
                    usable.sort(key=lambda x: _candidate_rank(x, ranks))
                    candidate = usable[0]
                    b["candidate"], b["handle"] = candidate, candidate["handle"]
                    b["candidate_updates"] = 0
                    self.pull_direction = self.config.pull.get("direction", [0, 0, 1])
                    self._measurement(observation)
                    self._progress(b["resolved_component"])
                    self._transition(RemovalTaskState.GRASP, "REACHABLE_GT_ENDPOINT")
                else:
                    b["candidate_updates"] += 1
                    b["next_candidate_time"] = c.time + self.config.candidate_update_seconds
                    if b["candidate_updates"] >= self.config.max_candidate_updates:
                        self._transition(RemovalTaskState.STOPPED, "NO_GRASPABLE_TARGET")
        elif self.state == RemovalTaskState.VERIFY:
            if not self.monitor.result["ready_for_verify"]:
                self._transition(RemovalTaskState.SELECT, "FINAL_HOLD_CONDITION_LOST")
            elif self.monitor.result["success"]:
                self._transition(RemovalTaskState.SUCCESS, "ALL_ORIGINAL_TARGETS_HELD_RELEASED")
        elif self.state == RemovalTaskState.GRASP:
            if self._attempt("grasps"):
                self._start(GraspCable(), {**self.config.grasp, **b["handle"]})
            else:
                self._transition(RemovalTaskState.STOPPED, "GRASP_LIMIT")
        elif self.state == RemovalTaskState.PULL:
            if self._attempt("pulls"):
                self._measurement(observation)
                self._start(PullCable(), {**self.config.pull, "direction": self.pull_direction, "handle": b["handle"]})
            else:
                self._transition(RemovalTaskState.STOPPED, "PULL_LIMIT")
        elif self.state == RemovalTaskState.CUT:
            if self.rules["cut_budget"] <= 0:
                self._transition(RemovalTaskState.ERROR, "SCHEDULER_CUT_FORBIDDEN_CORE")
            else:
                goal = self._cut_goal()
                if goal and self._attempt("cuts"):
                    self._start(CutCable(), goal)
                else:
                    self._transition(RemovalTaskState.RECOVER, "NO_AUTHORIZED_CUT_SITE_OR_BUDGET")
        elif self.state == RemovalTaskState.PLACE:
            if self._attempt("places"):
                self._start(PlaceCable(), {**self.config.place, "handle": b["handle"]})
            else:
                self._transition(RemovalTaskState.STOPPED, "PLACE_LIMIT")
        elif self.state == RemovalTaskState.RECOVER:
            self._recover(observation)
        return self.executor.tick(observation, control_dt).command if self.executor.action else c.hold_command()

    def report(self):
        """Return measured task outcome and original-material provenance."""
        return {
            "state": self.state,
            "reason": self.reason,
            "task_monitor": self.monitor.result,
            "blackboard": self.blackboard,
            "results": self.executor.history,
            "failures": self.failures,
            "config": asdict(self.config),
            "elapsed_s": self.context.time - self.started,
            "permissions": self.rules,
            "authoritative_cut_count": self.context.runtime.monitor.cut_count,
        }
