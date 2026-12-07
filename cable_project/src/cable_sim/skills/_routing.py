# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Local, feedback-controlled routing around one cylindrical fixture."""

import math
from itertools import pairwise

import numpy as np

from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp

from ._actions import MoveTo, _handle, _positive
from ._core import CableSkill, SkillOutcome, SkillStatus
from ._routing_preseat import _preseat_candidates


def _distance_to_segment(center, a, b):
    delta = b - a
    fraction = np.clip(np.dot(center - a, delta) / max(np.dot(delta, delta), 1e-20), 0, 1)
    return float(np.linalg.norm(a + fraction * delta - center))


def _preflight_poses(start, waypoints):
    """Subdivide Cartesian segments before the held-payload IK check."""
    previous = np.asarray(start, dtype=float)
    samples = []
    for waypoint in waypoints:
        target = np.asarray(waypoint, dtype=float)
        distance = np.linalg.norm(target[:3] - previous[:3])
        angle = 2 * np.arccos(np.clip(abs(previous[3:] @ target[3:]), 0, 1))
        count = max(1, math.ceil(distance / 0.008), math.ceil(angle / 0.08))
        for alpha in np.linspace(0, 1, count + 1)[1:]:
            samples.append(
                np.r_[previous[:3] * (1 - alpha) + target[:3] * alpha, slerp(previous[3:], target[3:], alpha)]
            )
        previous = target
    return samples


def _wrapped_length(anchor, end, center, radius, direction):
    """Planar tangent-and-arc length and directed sweep for one peg."""
    a = np.asarray(anchor, dtype=float)[:2] - center[:2]
    b = np.asarray(end, dtype=float)[:2] - center[:2]
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    if min(ra, rb) <= radius:
        raise ValueError("ROUTE_ENDPOINT_INSIDE_PEG")
    sign = 1 if direction == "counterclockwise" else -1
    start = math.atan2(a[1], a[0]) + sign * math.acos(radius / ra)
    finish = math.atan2(b[1], b[0]) - sign * math.acos(radius / rb)
    sweep = (sign * (finish - start)) % (2 * math.pi)
    return math.sqrt(ra * ra - radius * radius) + radius * sweep + math.sqrt(rb * rb - radius * radius), sweep


def _plan_simple_peg_route(anchor, end, center, radius, direction):
    """Check the predicted winding of the fixed-end-to-target tangent path."""
    length, contact_sweep = _wrapped_length(anchor, end, center, radius, direction)
    anchor_distance = float(np.linalg.norm(np.asarray(anchor, dtype=float)[:2] - center[:2]))
    end_distance = float(np.linalg.norm(np.asarray(end, dtype=float)[:2] - center[:2]))
    incoming_sweep = math.acos(radius / anchor_distance)
    outgoing_sweep = math.acos(radius / end_distance)
    sweep = incoming_sweep + contact_sweep + outgoing_sweep
    return {
        "passed": bool(math.radians(200) - 1e-9 <= sweep <= math.radians(330) + 1e-9),
        "sweep_rad": sweep,
        "contact_sweep_rad": contact_sweep,
        "incoming_sweep_rad": incoming_sweep,
        "outgoing_sweep_rad": outgoing_sweep,
        "length_m": length,
    }


def _route_waypoints(
    start,
    point,
    center,
    radius,
    target,
    direction,
    clearance,
    max_angle,
    *,
    tracking_margin=0.0,
    orientation_mode="fixed",
    routing_height=None,
    route_radius=None,
    minimum_sweep=0.0,
):
    """Plan a grasp-point arc while retaining its offset in the TCP frame."""
    offset = rotate(inverse(start[3:]), point - start[:3])
    end = target[:3] + rotate(target[3:], offset)
    start_radial, end_radial = point[:2] - center[:2], end[:2] - center[:2]
    safe_radius = radius + clearance
    if min(np.linalg.norm(start_radial), np.linalg.norm(end_radial)) < safe_radius:
        raise ValueError("ROUTE_ENDPOINT_INSIDE_CLEARANCE")
    start_angle, end_angle = math.atan2(start_radial[1], start_radial[0]), math.atan2(end_radial[1], end_radial[0])
    if not math.isfinite(minimum_sweep) or not 0 <= minimum_sweep <= 2 * math.pi:
        raise ValueError("INVALID_ROBOT_MIN_SWEEP")
    sign = 1 if direction == "counterclockwise" else -1
    sweep = (sign * (end_angle - start_angle)) % (2 * math.pi)
    if sweep < minimum_sweep:
        sweep += 2 * math.pi * math.ceil((minimum_sweep - sweep) / (2 * math.pi))
    if sweep < 1e-6:
        raise ValueError("AMBIGUOUS_ROUTE_SWEEP")
    if orientation_mode == "follow_peg":
        yaw = sign * sweep
        final_rotation = multiply([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], start[3:])
        if abs(float(np.dot(final_rotation, target[3:]))) < math.cos(0.06 / 2):
            raise ValueError("ROUTE_TARGET_ORIENTATION_MISMATCH")
    elif orientation_mode not in ("fixed", "interpolate"):
        raise ValueError("INVALID_ROUTING_ORIENTATION_MODE")
    count = max(1, math.ceil(sweep / max_angle))
    # A polygon's chords must also clear the expanded peg.
    path_radius = (safe_radius + tracking_margin) / math.cos(sweep / count / 2) + 1e-6
    if route_radius is not None:
        if not math.isfinite(route_radius) or route_radius < path_radius:
            raise ValueError("ROUTE_RADIUS_INSIDE_CLEARANCE")
        path_radius = route_radius
    if routing_height is not None and not math.isfinite(routing_height):
        raise ValueError("INVALID_ROUTING_HEIGHT")
    points = []
    for angle in np.linspace(start_angle, start_angle + sign * sweep, count + 1):
        alpha = abs(angle - start_angle) / sweep
        yaw = angle - start_angle if orientation_mode == "follow_peg" else 0.0
        rotation = (
            slerp(start[3:], target[3:], alpha)
            if orientation_mode == "interpolate"
            else multiply([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], start[3:])
        )
        grasp = np.r_[
            center[:2] + path_radius * np.array([math.cos(angle), math.sin(angle)]),
            routing_height if routing_height is not None else point[2] + alpha * (end[2] - point[2]),
        ]
        points.append(np.r_[grasp - rotate(rotation, offset), rotation])
    points.append(target.copy())
    chain = [point[:2]] + [(p[:3] + rotate(p[3:], offset))[:2] for p in points]
    if any(_distance_to_segment(center[:2], a, b) < safe_radius - 1e-9 for a, b in pairwise(chain)):
        raise ValueError("ROUTE_SEGMENT_INTERSECTS_PEG")
    return points, sign * sweep


class RouteCable(CableSkill):
    """Experimental routing action for a held end and one vertical cylindrical peg.

    Goal keys: ``handle`` (a connector-end :class:`GraspHandle`), ``fixture_id``,
    ``direction`` (``clockwise`` or ``counterclockwise``), and ``target_pose``
    (world TCP pose [m, xyzw]). Optional keys include ``clearance_m``,
    ``speed_m_s``, ``max_angle_rad``, ``min_sweep_rad``, ``settle_s`` and
    ``timeout_s``. Direction is viewed from above, with material ordered from
    the opposite cable end toward the held end. The caller chooses the peg and
    goal; this action does not choose task order or release the grasp.

    The context must provide routing geometry, collision-aware preflight and
    live material feedback. Success requires measured material geometry, not
    merely completion of the commanded TCP path. This experimental API and its
    supported contexts may change without a deprecation period.

    ``target_pose`` ends the outer arc. Optional ``pull_target_pose`` adds a
    second, straight held-end motion to tension the cable against the peg.
    ``contact_guided=True`` instead uses fixed-end geometry to plan a wide
    approach and incremental pull, then guides the loaded cable to target.
    This mode requires fixed-point, cable-length and peg-contact feedback.
    ``simple_route_required=True`` checks for 200-330 degrees of total
    tangent-path winding before motion, including both straight segments.
    Final feedback remains required.

    ``y_fixture_id`` requests a layout-based fixed-end route to a Y pre-seat
    state. The context must provide installed fixture dimensions, unstrained
    material coordinates, safety feedback and physical pre-seat feedback. If
    ``direction`` is omitted, both directions are checked. The optional
    ``preseat_offsets_m`` [m], ``helper_offset_m`` [m],
    ``margin_manipulation_m`` [m], ``local_margin_m`` [m], and
    ``press_horizontal_m`` [m] configure the length budget. The existing
    ``min_sweep_rad`` also specifies the minimum contact arc, and
    ``robot_min_sweep_rad`` optionally requires an extra TCP revolution. A
    feasible geometric plan is not itself proof of physical contact, routing,
    helper reachability or successful insertion.
    """

    def _start(self, c):
        self.handle = _handle(self.goal["handle"])
        if self.handle.mode != "connector" or self.handle.end not in (0, 1):
            raise ValueError("ROUTING_REQUIRES_CONNECTOR_END")
        self.preseat_plan = None
        if "y_fixture_id" in self.goal:
            self._plan_y_preseat(c)
        self.direction = self.goal["direction"]
        if self.direction not in ("clockwise", "counterclockwise"):
            raise ValueError("INVALID_ROUTING_DIRECTION")
        self.fixture_id = self.goal["fixture_id"]
        clearance = _positive(self.goal, "clearance_m", 0.005)
        tracking_margin = _positive(self.goal, "tracking_margin_m", 0.005)
        self.speed = _positive(self.goal, "speed_m_s", 0.02)
        self.waypoint_tolerance = _positive(self.goal, "waypoint_tolerance_m", 0.01)
        max_angle = _positive(self.goal, "max_angle_rad", math.pi / 12)
        self.min_sweep = _positive(self.goal, "min_sweep_rad", math.pi / 2)
        self.settle = _positive(self.goal, "settle_s", 0.25)
        self.verify_timeout = _positive(self.goal, "verify_timeout_s", 5.0)
        self.slip_limit = _positive(self.goal, "slip_limit_m", 0.008)
        self.require_peg_contact = self.goal.get("require_peg_contact", False)
        if not isinstance(self.require_peg_contact, bool):
            raise ValueError("INVALID_REQUIRE_PEG_CONTACT")
        if not isinstance(self.goal.get("simple_route_required", False), bool):
            raise ValueError("INVALID_ROUTE_PLANNING_OPTION")
        self.max_material_speed = (
            _positive(self.goal, "max_material_speed_m_s", 0.0) if "max_material_speed_m_s" in self.goal else None
        )
        if not 0.01 <= max_angle <= math.pi / 2 or self.min_sweep > 2 * math.pi:
            raise ValueError("INVALID_ROUTE_CONSTRAINT")
        if not all(hasattr(c, name) for name in ("routing_geometry", "routing_preflight", "routing_feedback")):
            raise ValueError("ROUTING_CONTEXT_REQUIRED")
        observation = c.observe()
        measured = c.measure(self.handle, observation)
        if not measured["grasp_valid"]:
            raise ValueError("VERIFIED_GRASP_REQUIRED")
        if measured.get("relative_point_m") is not None:
            self.held_reference = tuple(measured["relative_point_m"])
        geometry = c.routing_geometry(self.handle, self.fixture_id)
        start = np.asarray(observation["tcp"][self.handle.arm], dtype=float)
        target = np.asarray(c.resolve_motion({"arm": self.handle.arm, "target_pose": self.goal["target_pose"]}))
        if (
            start.shape != (7,)
            or target.shape != (7,)
            or not np.isfinite(start).all()
            or not np.isfinite(target).all()
            or abs(np.linalg.norm(target[3:]) - 1) > 1e-4
        ):
            raise ValueError("INVALID_ROUTING_POSE")
        orientation_mode = self.goal.get("orientation_mode", "fixed")
        routing_height = self.goal.get("routing_height_m")
        if routing_height is not None:
            routing_height = float(routing_height)
        if orientation_mode == "fixed" and abs(float(np.dot(start[3:], target[3:]))) < 1 - 1e-5:
            raise ValueError("ROUTING_ORIENTATION_CHANGE_UNSUPPORTED")
        point = np.asarray(measured["point_m"], dtype=float)
        center = np.asarray(geometry["center_m"], dtype=float)
        peg_radius = float(geometry["peg_radius_m"])
        cable_radius = float(geometry["cable_radius_m"])
        radius = peg_radius + cable_radius
        if (
            center.shape != (3,)
            or point.shape != (3,)
            or not np.isfinite(center).all()
            or not np.isfinite(point).all()
            or not math.isfinite(peg_radius)
            or not math.isfinite(cable_radius)
            or peg_radius <= 0
            or cable_radius <= 0
        ):
            raise ValueError("INVALID_PEG_GEOMETRY")
        route_radius = _positive(self.goal, "route_radius_m", 0.0) if "route_radius_m" in self.goal else None
        self.contact_guided = self.goal.get("contact_guided", False)
        if not isinstance(self.contact_guided, bool):
            raise ValueError("INVALID_CONTACT_GUIDED")
        if self.contact_guided:
            straighten = self.goal.get("straighten_first", False)
            straightness = float(self.goal.get("min_straightness", 0.95))
            if not isinstance(straighten, bool) or not math.isfinite(straightness) or not 0 < straightness <= 1:
                raise ValueError("INVALID_STRAIGHTEN_CONSTRAINT")
            self.min_straightness = straightness
            self.require_peg_contact = True
            self._start_contact_guided(c, start, point, target, center, radius, clearance, tracking_margin, max_angle)
            return
        self.waypoints, sweep = _route_waypoints(
            start,
            point,
            center,
            radius,
            target,
            self.direction,
            clearance,
            max_angle,
            tracking_margin=tracking_margin,
            orientation_mode=orientation_mode,
            routing_height=routing_height,
            route_radius=route_radius,
            minimum_sweep=self.goal.get("robot_min_sweep_rad", 0.0),
        )
        if (sweep if self.direction == "counterclockwise" else -sweep) < self.min_sweep:
            raise ValueError("ROUTE_SWEEP_BELOW_MINIMUM")
        self.pull_index = None
        if "pull_target_pose" in self.goal:
            pull = np.asarray(c.resolve_motion({"arm": self.handle.arm, "target_pose": self.goal["pull_target_pose"]}))
            if pull.shape != (7,) or not np.isfinite(pull).all() or abs(np.linalg.norm(pull[3:]) - 1) > 1e-4:
                raise ValueError("INVALID_PULL_POSE")
            offset = rotate(inverse(start[3:]), point - start[:3])
            a = target[:3] + rotate(target[3:], offset)
            b = pull[:3] + rotate(pull[3:], offset)
            if _distance_to_segment(center[:2], a[:2], b[:2]) < radius + clearance:
                raise ValueError("PULL_SEGMENT_INTERSECTS_PEG")
            self.pull_index = len(self.waypoints)
            self.waypoints.append(pull)
            target = pull
        c.routing_preflight(self.handle, self.waypoints)
        self.geometry = geometry
        self.target = target
        self.safe_radius = radius + clearance
        self.index = 0
        self.metrics.update(
            planned_sweep_rad=sweep,
            waypoint_count=len(self.waypoints),
            completed_waypoints=0,
            fixture_id=self.fixture_id,
            slip_limit_m=self.slip_limit,
            peak_relative_slip_m=0.0,
            verification={"passed": False},
        )
        self._start_move(c)

    def _plan_y_preseat(self, c):
        """Select a budgeted material path and independently preflight TCP poses."""
        if not all(hasattr(c, name) for name in
                   ("routing_preseat_geometry", "routing_preseat_feedback", "routing_preseat_safety",
                    "routing_preseat_peg_feedback", "routing_peg_contact_regions")):
            raise ValueError("PRESEAT_FEEDBACK_REQUIRED")
        observation = c.observe()
        measured = c.measure(self.handle, observation)
        if not measured["grasp_valid"]:
            raise ValueError("VERIFIED_GRASP_REQUIRED")
        geometry = c.routing_preseat_geometry(
            self.handle, self.goal["fixture_id"], self.goal["y_fixture_id"],
            clearance_m=float(self.goal.get("y_pre_clearance_m", 0.006)),
        )
        candidates = _preseat_candidates(
            geometry, direction=self.goal.get("direction"),
            d_values_m=tuple(self.goal.get("preseat_offsets_m", (0.04, 0.06, 0.08))),
            helper_offset_m=float(self.goal.get("helper_offset_m", 0.06)),
            margin_manipulation_m=float(self.goal.get("margin_manipulation_m", 0.02)),
            local_margin_m=float(self.goal.get("local_margin_m", 0.01)),
            press_horizontal_m=float(self.goal.get("press_horizontal_m", 0.03)),
            minimum_sweep_rad=float(self.goal.get("min_sweep_rad", math.pi / 2)),
        )
        self.metrics["preseat_candidates"] = candidates
        self.metrics["preseat_rejections"] = []
        candidates = [row for row in candidates if row["feasible"]]
        if not candidates:
            raise ValueError("PRESEAT_INSUFFICIENT_LENGTH_OR_GEOMETRY")
        start = np.asarray(observation["tcp"][self.handle.arm], dtype=float)
        point = np.asarray(measured["point_m"], dtype=float)
        endpoint_local = np.asarray(geometry["held_endpoint_local_m"], dtype=float)
        center = np.asarray(geometry["center_m"], dtype=float)
        radius = float(geometry["peg_radius_m"] + geometry["cable_radius_m"])
        clearance = _positive(self.goal, "clearance_m", 0.005)
        tracking = _positive(self.goal, "tracking_margin_m", 0.005)
        max_angle = _positive(self.goal, "max_angle_rad", math.pi / 12)
        tool_lift = float(self.goal.get("route_tool_lift_m", 0.0))
        if not math.isfinite(tool_lift) or tool_lift < 0:
            raise ValueError("INVALID_ROUTE_TOOL_LIFT")
        level_with_top = self.goal.get("route_tool_level_with_peg_top", False)
        if not isinstance(level_with_top, bool):
            raise ValueError("INVALID_ROUTE_TOOL_HEIGHT")
        for candidate in sorted(candidates, key=lambda row: -row["slack_pre_m"]):
            endpoint = np.asarray(candidate["held_cable_endpoint_m"])
            radial = endpoint[:2] - center[:2]
            if np.linalg.norm(radial) <= radius + clearance:
                continue
            unit = radial / np.linalg.norm(radial)
            pull = start.copy()
            pull[:3] = endpoint - rotate(pull[3:], endpoint_local)
            for route_radius in self.goal.get("route_radii_m", (0.12, 0.16, 0.20)):
                target = start.copy()
                arc_endpoint = np.r_[center[:2] + float(route_radius) * unit,
                                     geometry["peg_contact_height_m"] + tool_lift]
                target[:3] = arc_endpoint - rotate(target[3:], endpoint_local)
                if level_with_top:
                    target[2] = geometry["peg_top_m"]
                try:
                    waypoints, sweep = _route_waypoints(
                        start, point, center, radius, target, candidate["direction"], clearance, max_angle,
                        tracking_margin=tracking, route_radius=float(route_radius),
                        minimum_sweep=float(self.goal.get("robot_min_sweep_rad", 0.0)),
                        routing_height=float(target[2] + rotate(target[3:],
                                             rotate(inverse(start[3:]), point - start[:3]))[2]),
                    )
                    if abs(sweep) < float(self.goal.get("min_sweep_rad", math.pi / 2)):
                        self.metrics["preseat_rejections"].append({"d_m": candidate["d_m"],
                                                                  "route_radius_m": float(route_radius),
                                                                  "reason": "ROBOT_SWEEP_TOO_SHORT"})
                        continue
                    grasp_offset = rotate(inverse(start[3:]), point - start[:3])
                    a = target[:3] + rotate(target[3:], grasp_offset)
                    b = pull[:3] + rotate(pull[3:], grasp_offset)
                    if _distance_to_segment(center[:2], a[:2], b[:2]) < radius + clearance:
                        self.metrics["preseat_rejections"].append({"d_m": candidate["d_m"],
                                                                  "route_radius_m": float(route_radius),
                                                                  "reason": "PULL_CROSSES_PEG"})
                        continue
                    c.routing_preflight(self.handle, [*waypoints, pull])
                except ValueError as exc:
                    self.metrics["preseat_rejections"].append({"d_m": candidate["d_m"],
                                                              "route_radius_m": float(route_radius),
                                                              "reason": str(exc),
                                                              "preflight": getattr(c, "routing_preflight_diagnostic", None)})
                    continue
                self.preseat_plan = {**candidate, "y_fixture_id": self.goal["y_fixture_id"],
                                     "fixture_id": self.goal["fixture_id"],
                                     "peg_height_range_m": geometry["peg_height_range_m"],
                                     "peg_base_top_local_m": geometry["peg_base_top_local_m"],
                                     "peg_base_bounds_local_m": geometry["peg_base_bounds_local_m"],
                                     "edge_load_threshold_N": _positive(self.goal, "edge_load_threshold_N", 0.1),
                                     "edge_stick_speed_m_s": _positive(self.goal, "edge_stick_speed_m_s", 0.001),
                                     "edge_motion_speed_m_s": _positive(self.goal, "edge_motion_speed_m_s", 0.002),
                                     "edge_stick_duration_s": _positive(self.goal, "edge_stick_duration_s", 0.5),
                                     "max_fixture_penetration_m": _positive(self.goal, "max_fixture_penetration_m", 0.001),
                                     "route_radius_m": float(route_radius),
                                     "tcp_waypoints_m": [x.tolist() for x in [*waypoints, pull]]}
                self.metrics["preseat_plan"] = self.preseat_plan
                self.goal.update(direction=candidate["direction"], target_pose=target.tolist(),
                                 pull_target_pose=pull.tolist(), route_radius_m=float(route_radius),
                                 routing_height_m=float(target[2] + rotate(target[3:], grasp_offset)[2]),
                                 orientation_mode="fixed", require_peg_contact=True)
                return
        raise ValueError("PRESEAT_IK_OR_COLLISION_BLOCKED")

    def _start_contact_guided(self, c, start, point, target, center, radius, clearance, tracking_margin, max_angle):
        geometry = c.routing_geometry(self.handle, self.fixture_id)
        anchor = np.asarray(geometry.get("fixed_point_m"), dtype=float)
        length = float(geometry.get("cable_length_m", 0.0))
        if anchor.shape != (3,) or not np.isfinite(anchor).all() or not math.isfinite(length) or length <= 0:
            raise ValueError("FIXED_CABLE_GEOMETRY_REQUIRED")
        if self.goal.get("orientation_mode", "fixed") != "fixed":
            raise ValueError("CONTACT_GUIDED_REQUIRES_FIXED_ORIENTATION")
        route_radius = _positive(self.goal, "route_radius_m", 0.3)
        max_pull = _positive(self.goal, "max_pull_radius_m", route_radius + 0.1)
        pull_step = _positive(self.goal, "pull_step_m", 0.01)
        tolerance = _positive(self.goal, "length_tolerance_m", 0.02)
        if max_pull <= route_radius or pull_step > 0.05:
            raise ValueError("INVALID_PULL_RANGE")
        offset = rotate(inverse(start[3:]), point - start[:3])
        end = target[:3] + rotate(target[3:], offset)
        ideal_length, wrap = _wrapped_length(anchor, end, center, radius, self.direction)
        if self.goal.get("simple_route_required", False):
            plan = _plan_simple_peg_route(anchor, end, center, radius, self.direction)
            self.metrics["simple_route_plan"] = plan
            if not plan["passed"]:
                raise ValueError("ROUTE_PLANNED_WRAP_OUT_OF_RANGE")
            if hasattr(c, "routing_target_preflight"):
                c.routing_target_preflight(self.handle, target)
        if ideal_length > length + tolerance:
            raise ValueError("ROUTE_CABLE_LENGTH_INFEASIBLE")
        if wrap < self.min_sweep:
            raise ValueError("ROUTE_TARGET_WRAP_INSUFFICIENT")
        if self.goal.get("straighten_first", False) and not getattr(self, "straighten_done", False):
            held_end = np.asarray(geometry.get("held_cable_point_m"), dtype=float)
            margin = _positive(self.goal, "straighten_margin_m", 0.005)
            if held_end.shape != (3,) or not np.isfinite(held_end).all() or margin >= length:
                raise ValueError("CABLE_STRAIGHTEN_GEOMETRY_REQUIRED")
            heading = self.goal.get("straighten_heading_rad")
            if heading is None:
                direction = point - anchor
                direction[2] = 0.0
            else:
                heading = float(heading)
                if not math.isfinite(heading):
                    raise ValueError("INVALID_STRAIGHTEN_HEADING")
                direction = np.array([math.cos(heading), math.sin(heading), 0.0])
            if np.linalg.norm(direction) < 1e-6:
                raise ValueError("CABLE_STRAIGHTEN_DIRECTION_REQUIRED")
            direction /= np.linalg.norm(direction)
            desired_held_end = anchor + direction * (length - margin)
            desired_grasp = desired_held_end + (point - held_end)
            desired_grasp[2] = point[2]
            straight_target = np.r_[start[:3] + desired_grasp - point, start[3:]]
            if heading is None:
                if _distance_to_segment(center[:2], point[:2], desired_grasp[:2]) < radius + clearance:
                    raise ValueError("STRAIGHTEN_PATH_INTERSECTS_PEG")
                path = [straight_target]
            else:
                path, _ = _route_waypoints(
                    start,
                    point,
                    center,
                    radius,
                    straight_target,
                    self.direction,
                    clearance,
                    max_angle,
                    tracking_margin=tracking_margin,
                    route_radius=route_radius,
                    routing_height=point[2],
                )
            c.routing_preflight(self.handle, path)
            self.geometry, self.target, self.safe_radius = geometry, target, radius + clearance
            self.waypoints, self.index, self.pull_index = path, 0, None
            self.guiding, self.straightening = False, True
            self.route_target = target.copy()
            self.straighten_parameters = (center.copy(), radius, clearance, tracking_margin, max_angle)
            self.metrics.update(
                fixture_id=self.fixture_id,
                slip_limit_m=self.slip_limit,
                peak_relative_slip_m=0.0,
                verification={"passed": False},
                straighten_target_pose=straight_target.tolist(),
                waypoint_count=len(path),
                completed_waypoints=0,
            )
            self._start_move(c)
            return
        self.straightening = False
        anchor_angle = math.atan2(anchor[1] - center[1], anchor[0] - center[0])
        approach_angle = anchor_angle + math.pi
        height = float(self.goal.get("routing_height_m", point[2]))
        if getattr(self, "straighten_done", False):
            # Turn around the anchor, keeping the measured anchor-to-grasp
            # distance, instead of moving inward and recreating slack.
            radial = point[:2] - anchor[:2]
            taut_radius = float(np.linalg.norm(radial))
            start_angle = math.atan2(radial[1], radial[0])
            end_angle = math.atan2(center[1] - anchor[1], center[0] - anchor[0])
            sign = 1 if self.direction == "counterclockwise" else -1
            sweep = (sign * (end_angle - start_angle)) % (2 * math.pi)
            count = max(1, math.ceil(sweep / max_angle))
            path = []
            for angle in np.linspace(start_angle, start_angle + sign * sweep, count + 1)[1:]:
                grasp = np.r_[anchor[:2] + taut_radius * np.array([math.cos(angle), math.sin(angle)]), height]
                path.append(np.r_[grasp - rotate(start[3:], offset), start[3:]])
            chain = [point[:2], *(p[:2] + rotate(p[3:], offset)[:2] for p in path)]
            if any(
                _distance_to_segment(center[:2], a, b) < max(radius + clearance, route_radius)
                for a, b in pairwise(chain)
            ):
                raise ValueError("ROUTE_SEGMENT_INTERSECTS_PEG")
            c.routing_preflight(self.handle, path)
            self.geometry, self.target, self.safe_radius = geometry, target, radius + clearance
            self.waypoints, self.index, self.pull_index, self.guiding = path, 0, len(path), False
            self.contact_lost_time = 0.0
            self.guide_max_angle, self.guide_clearance, self.guide_margin = max_angle, clearance, tracking_margin
            self.metrics.update(
                planned_sweep_rad=sign * sweep,
                waypoint_count=len(path),
                completed_waypoints=0,
                estimated_wrapped_length_m=ideal_length,
                estimated_target_wrap_rad=wrap,
                cable_length_m=length,
            )
            self._start_move(c)
            return
        approach_point = np.r_[
            center[:2] + route_radius * np.array([math.cos(approach_angle), math.sin(approach_angle)]), height
        ]
        approach = np.r_[approach_point - rotate(start[3:], offset), start[3:]]
        path, sweep = _route_waypoints(
            start,
            point,
            center,
            radius,
            approach,
            self.direction,
            clearance,
            max_angle,
            tracking_margin=tracking_margin,
            route_radius=route_radius,
            routing_height=height,
        )
        self.pull_index = len(path)
        count = math.ceil((max_pull - route_radius) / pull_step)
        unit = np.array([math.cos(approach_angle), math.sin(approach_angle)])
        pull_height = self.goal.get("pull_tcp_height_m")
        if pull_height is not None:
            pull_height = float(pull_height)
            if not math.isfinite(pull_height):
                raise ValueError("INVALID_PULL_HEIGHT")
        for r in np.linspace(route_radius, max_pull, count + 1)[1:]:
            p = approach.copy()
            p[:2] += (r - route_radius) * unit
            if pull_height is not None:
                p[2] += (pull_height - approach[2]) * (r - route_radius) / (max_pull - route_radius)
            path.append(p)
        c.routing_preflight(self.handle, path)
        self.geometry, self.target, self.safe_radius = geometry, target, radius + clearance
        self.waypoints, self.index = path, 0
        self.guiding = False
        self.contact_lost_time = 0.0
        self.guide_max_angle, self.guide_clearance, self.guide_margin = max_angle, clearance, tracking_margin
        self.metrics.update(
            planned_sweep_rad=sweep,
            waypoint_count=len(path),
            completed_waypoints=0,
            fixture_id=self.fixture_id,
            slip_limit_m=self.slip_limit,
            peak_relative_slip_m=0.0,
            verification={"passed": False},
            estimated_wrapped_length_m=ideal_length,
            estimated_target_wrap_rad=wrap,
            cable_length_m=length,
        )
        self._start_move(c)

    def _begin_contact_guide(self, c, o, measured):
        start = np.asarray(o["tcp"][self.handle.arm], dtype=float)
        point = np.asarray(measured["point_m"], dtype=float)
        center = np.asarray(self.geometry["center_m"], dtype=float)
        radius = float(self.geometry["peg_radius_m"] + self.geometry["cable_radius_m"])
        path, sweep = _route_waypoints(
            start,
            point,
            center,
            radius,
            self.target,
            self.direction,
            self.guide_clearance,
            self.guide_max_angle,
            tracking_margin=self.guide_margin,
            route_radius=float(np.linalg.norm(point[:2] - center[:2])),
            routing_height=float(point[2]),
        )
        c.routing_preflight(self.handle, path)
        completed_approach = self.index
        self.waypoints, self.index, self.guiding = path, 0, True
        self.metrics.update(
            guide_sweep_rad=sweep,
            guide_waypoint_count=len(path),
            approach_waypoints_completed=completed_approach,
            waypoint_count=len(path),
            completed_waypoints=0,
        )
        self._start_move(c)

    def _start_move(self, c):
        self.child = self._start_child(
            MoveTo(),
            c,
            {
                "arm": self.handle.arm,
                "target_pose": self.waypoints[self.index].tolist(),
                "speed_m_s": self.speed,
                "timeout_s": self.timeout,
            },
        )
        self.phase = (
            "STRAIGHTEN"
            if self.contact_guided and getattr(self, "straightening", False) and self.index == len(self.waypoints) - 1
            else "POSITION"
            if self.contact_guided and getattr(self, "straightening", False)
            else "GUIDE"
            if self.contact_guided and self.guiding
            else ("PULL" if self.pull_index is not None and self.index >= self.pull_index else "MOVE")
        )

    def _tick(self, c, o, dt, cmd):
        measured = self.held(c, o, dt, slip_limit_m=self.slip_limit)
        self.metrics["peak_relative_slip_m"] = max(
            self.metrics.get("peak_relative_slip_m", 0.0), self.metrics.get("relative_slip_m") or 0.0
        )
        if measured is None:
            return
        if (
            np.linalg.norm(np.asarray(measured["point_m"])[:2] - np.asarray(self.geometry["center_m"])[:2])
            < self.safe_radius
        ):
            self.fail(c, "GRASP_POINT_CLEARANCE_LOST")
            return
        if self.max_material_speed is not None:
            speed = measured.get("material_speed_m_s")
            if speed is None or not math.isfinite(speed):
                self.fail(c, "MATERIAL_SPEED_UNAVAILABLE")
                return
            if speed > self.max_material_speed:
                self.fail(c, "MATERIAL_SPEED_LIMIT")
                return
        feedback = (c.routing_preseat_peg_feedback(self.handle, self.fixture_id, o, self.direction, self.min_sweep,
                                                   self.preseat_plan) if self.preseat_plan is not None else
                    c.routing_feedback(self.handle, self.fixture_id, o, self.direction, self.min_sweep))
        if self.preseat_plan is not None:
            safety = c.routing_preseat_safety(self.handle, self.preseat_plan, o)
            self.metrics["preseat_safety"] = safety
            if not safety.get("passed", False):
                self.fail(c, "PRESEAT_SAFETY_LIMIT")
                return
            regions = c.routing_peg_contact_regions(self.fixture_id, self.preseat_plan)
            self.metrics["peg_contact_regions"] = regions
            arm_speed = o.get("arm_speed_m_s", [0.0] * (self.handle.arm + 1))[self.handle.arm]
            edge_sticking = (regions["base_edge_load_N"] > self.preseat_plan.get("edge_load_threshold_N", 0.1) and
                             regions["edge_max_tangential_speed_m_s"] < self.preseat_plan.get("edge_stick_speed_m_s", 0.001) and
                             arm_speed > self.preseat_plan.get("edge_motion_speed_m_s", 0.002))
            self.base_edge_stick_s = getattr(self, "base_edge_stick_s", 0.0) + dt if edge_sticking else 0.0
            self.metrics["base_edge_stick_s"] = self.base_edge_stick_s
            edge_suspected = self.base_edge_stick_s > self.preseat_plan.get("edge_stick_duration_s", 0.5)
            self.metrics["base_edge_suspected"] = edge_suspected
            if edge_suspected:
                self.base_edge_unresolved = True
            elif (regions["base_edge_load_N"] <= self.preseat_plan.get("edge_load_threshold_N", 0.1) or
                  regions["edge_max_tangential_speed_m_s"] >= self.preseat_plan.get("edge_stick_speed_m_s", 0.001)):
                self.base_edge_unresolved = False
            self.metrics["base_edge_unresolved"] = getattr(self, "base_edge_unresolved", False)
            if edge_suspected and not self.goal.get("edge_warning_only", False):
                self.fail(c, "PEG_BASE_EDGE_SNAGGED")
                return
            self.preseat_contact_seen = getattr(self, "preseat_contact_seen", False) or feedback.get("peg_contact", False)
            if self.phase == "PULL" and self.preseat_contact_seen:
                self.preseat_contact_lost = (0.0 if feedback.get("peg_contact", False)
                                             else getattr(self, "preseat_contact_lost", 0.0) + dt)
                if self.preseat_contact_lost > 0.5:
                    self.fail(c, "PEG_CONTACT_LOST_DURING_HANDOFF")
                    return
        self.metrics.update(
            verification=feedback,
            elapsed_s=c.time - self.started,
            final_cable_configuration=feedback.get("cable_configuration"),
            final_robot_configuration=o.get("joint_q"),
        )
        if feedback.get("failure_reason"):
            self.fail(c, feedback["failure_reason"])
            return
        if self.contact_guided and feedback.get("peg_contact") is None:
            self.fail(c, "PEG_CONTACT_FEEDBACK_REQUIRED")
            return
        if self.contact_guided and self.phase == "GUIDE":
            self.contact_lost_time = 0.0 if feedback["peg_contact"] else self.contact_lost_time + dt
            if self.contact_lost_time > 0.5:
                self.fail(c, "PEG_CONTACT_LOST")
                return
        if self.phase in ("POSITION", "STRAIGHTEN", "MOVE", "PULL", "GUIDE"):
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            self.metrics["motion"] = result.metrics
            if result.status == SkillStatus.DONE:
                if self.phase == "STRAIGHTEN":
                    segments = np.asarray(feedback.get("cable_configuration"), dtype=float)
                    if segments.ndim != 3 or segments.shape[1:] != (2, 3):
                        self.fail(c, "CABLE_CENTERLINE_REQUIRED")
                        return
                    arc_length = float(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum())
                    straightness = float(np.linalg.norm(segments[-1, 1] - segments[0, 0]) / max(arc_length, 1e-12))
                    self.metrics["straightness"] = straightness
                    if straightness < self.min_straightness:
                        self.fail(c, "CABLE_NOT_STRAIGHT")
                        return
                    self.straighten_done = True
                    try:
                        if feedback["peg_contact"]:
                            self.straightening = False
                            self.guide_max_angle = self.straighten_parameters[-1]
                            self.guide_clearance = self.straighten_parameters[2]
                            self.guide_margin = self.straighten_parameters[3]
                            self._begin_contact_guide(c, o, measured)
                        else:
                            self._start_contact_guided(
                                c,
                                np.asarray(o["tcp"][self.handle.arm]),
                                np.asarray(measured["point_m"]),
                                self.route_target,
                                *self.straighten_parameters,
                            )
                    except ValueError as exc:
                        self.fail(c, str(exc))
                    return
                self.index += 1
                self.metrics["completed_waypoints"] = self.index
                contact_ready = self.phase == "PULL" or (self.phase == "MOVE" and self.index == self.pull_index)
                if self.contact_guided and contact_ready and feedback["peg_contact"]:
                    try:
                        self._begin_contact_guide(c, o, measured)
                    except ValueError as exc:
                        self.fail(c, str(exc))
                elif self.contact_guided and self.phase == "PULL" and self.index == len(self.waypoints):
                    self.fail(c, "PEG_CONTACT_NOT_ESTABLISHED")
                elif self.contact_guided and self.phase == "MOVE" and self.index == len(self.waypoints):
                    self.fail(c, "PEG_CONTACT_NOT_ESTABLISHED")
                elif self.index == len(self.waypoints):
                    self.transition(c, "VERIFY")
                else:
                    self._start_move(c)
            elif result.status != SkillStatus.RUNNING:
                self.fail(c, "MOVE_" + result.reason)
        else:
            tcp = np.asarray(o["tcp"][self.handle.arm])
            target_error = float(np.linalg.norm(tcp[:3] - self.target[:3]))
            angle_error = float(2 * np.arccos(np.clip(abs(tcp[3:] @ self.target[3:]), 0, 1)))
            self.metrics["target_error_m"] = target_error
            self.metrics["target_orientation_error_rad"] = angle_error
            contact_ok = not self.require_peg_contact or feedback.get("peg_contact", False)
            stable = feedback["passed"] and contact_ok and target_error < 0.002 and angle_error < 0.06
            if self.preseat_plan is not None:
                preseat = c.routing_preseat_feedback(self.handle, self.preseat_plan, o)
                self.metrics["preseat_verification"] = preseat
                helper_adjustment = self.goal.get("allow_helper_adjustment", False)
                stable = stable and (helper_adjustment or preseat.get("passed", False))
                stable = stable and not getattr(self, "base_edge_unresolved", False)
            self.metrics["verification"]["target_pose_reached"] = target_error < 0.002 and angle_error < 0.06
            self.metrics["verification"]["required_contact_present"] = contact_ok
            if self.dwell(stable, dt, seconds=self.settle):
                ready = self.preseat_plan and not self.goal.get("allow_helper_adjustment", False)
                self.finish(SkillStatus.DONE, SkillOutcome.READY_FOR_SEAT if ready else SkillOutcome.ROUTED)
            elif c.time - self.entered >= self.verify_timeout:
                self.fail(c, "ROUTE_VERIFICATION_FAILED")

    def _cleanup(self, c, o, dt, cmd):
        self.metrics["elapsed_s"] = c.time - self.started
        self.metrics["final_robot_configuration"] = o.get("joint_q")
        if hasattr(self, "geometry"):
            try:
                feedback = (c.routing_preseat_peg_feedback(self.handle, self.fixture_id, o, self.direction,
                                                          self.min_sweep, self.preseat_plan)
                            if self.preseat_plan is not None else
                            c.routing_feedback(self.handle, self.fixture_id, o, self.direction, self.min_sweep))
                self.metrics["verification"] = feedback
                self.metrics["final_cable_configuration"] = feedback.get("cable_configuration")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                self.metrics["final_observation_error"] = str(exc)
        if hasattr(self, "child") and self.child.active:
            if self.child.pending is None:
                self.child.cancel(c, self.pending[2])
            result = self.child.tick(c, o, dt)
            cmd.update(result.command)
            if result.status == SkillStatus.RUNNING:
                return
            if result.status == SkillStatus.FAILED:
                self.finish(SkillStatus.FAILED, reason="CHILD_CLEANUP_FAILED:" + result.reason)
                return
        super()._cleanup(c, o, dt, cmd)
