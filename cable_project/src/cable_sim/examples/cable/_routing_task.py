# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measured-state physical manipulation after the accepted random deposition."""

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim.examples.cable._routing_supervisor import RoutingSupervisor

_SOCKET_SERVO_STATES = frozenset(
    ("socket_pre_align", "socket_align", "socket_insert", "socket_final_align", "socket_final_insert", "socket_hold")
)


def _smooth(value):
    value = np.clip(value, 0, 1)
    return value**3 * (10 + value * (-15 + 6 * value))


def _hand_rotation(tangent, *, follow_slope=False):
    x = np.asarray(tangent, dtype=float).copy()
    if not follow_slope:
        x[2] = 0
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    z -= x * (z @ x)
    if np.linalg.norm(z) < 0.1:
        z = np.array([1.0, 0.0, 0.0]) - x * x[0]
    z /= np.linalg.norm(z)
    return np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))


def _plug_rotation(incoming):
    z = np.asarray(incoming, dtype=float).copy()
    z[2] = 0
    z /= np.linalg.norm(z)
    y = np.array([0.0, 0.0, 1.0])
    return np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((np.cross(y, z), y, z)))))


def rotation_error(target, actual):
    """Return the shortest world-space orientation error vector [rad]."""
    q = multiply(target, inverse(actual))
    if q[3] < 0:
        q = -q
    n = np.linalg.norm(q[:3])
    return q[:3] * (2 * np.arctan2(n, q[3]) / max(n, 1e-12))


def _upstream_feed_offset(offset, force, dt):
    return min(0.025, offset + np.clip(0.001 * (np.linalg.norm(force) - 2.0), 0, 0.002) * dt)


def _routing_load_compensation(previous, forces, active, config):
    desired = np.zeros((2, 3))
    for i, (enabled, arm_name) in enumerate(zip(active, ("helper", "main"), strict=True)):
        if enabled:
            desired[i] = config.get(f"{arm_name}_load_compensation_gain", 0.8) * np.asarray(forces[i])
            magnitude = np.linalg.norm(desired[i])
            maximum = config.get(f"{arm_name}_load_compensation_max_N", 15.0)
            if magnitude > maximum:
                desired[i] *= maximum / magnitude
    return 0.8 * previous + 0.2 * desired


def _regrasp_rotation_path(arm, start, goal, *, opening=0.035, all_paths=False):
    """Select a rotation arc using only the separate, reversible IK model."""
    delta = multiply(goal[3:], inverse(start[3:]))
    length = np.linalg.norm(delta[:3])
    if length < 1e-8:
        if all_paths:
            return [(np.array([0.0, 0.0, 1.0]), 0.0)], [0.0]
        return np.array([0.0, 0.0, 1.0]), 0.0, [0.0, 0.0]
    seed = arm.q.copy()
    lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
    paths, scores = [], []
    try:
        for sign in (1.0, -1.0):
            q = delta * sign
            axis = q[:3] / length
            angle = 2 * np.arctan2(length, q[3])
            arm.q = seed.copy()
            arm.ik_q.assign(arm.q[None])
            arm.fk(arm.q)
            worst = 0.0
            for u in np.linspace(0.0, 1.0, 17):
                rotation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(axis), float(angle * u))), start[3:])
                target = np.r_[start[:3] * (1 - u) + goal[:3] * u, rotation]
                arm.solve(target, opening=opening, iterations=32)
                arm.q = np.clip(arm.q, lower, upper)
                arm.ik_q.assign(arm.q[None])
                arm.fk(arm.q)
                actual = arm.tcp()
                score = np.linalg.norm(actual[:3] - target[:3]) + 0.02 * np.linalg.norm(
                    rotation_error(target[3:], actual[3:])
                )
                worst = max(worst, float(score))
            paths.append((axis, float(angle)))
            scores.append(worst)
    finally:
        arm.q = seed.copy()
        arm.ik_q.assign(arm.q[None])
        arm.fk(arm.q)
    if all_paths:
        return paths, scores
    chosen = int(np.argmin(scores))
    if scores[chosen] > 0.004:
        raise RuntimeError(f"Neither socket regrasp rotation arc is IK-feasible: {scores}")
    return *paths[chosen], scores


def _board_regrasp_path(e, start, plug, point):
    """Choose a symmetric grasp whose subsequent socket approach is reachable."""
    arm = e.arms.arms[1]
    seed = arm.q.copy()
    lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
    tangent = rotate(plug[3:], [0, 0, 1])
    hands = [_hand_rotation(tangent), _hand_rotation(-tangent)]
    plans, scores, margins, labels = [], [], [], []
    try:
        for hand_index, hand in enumerate(hands):
            goal = np.r_[point, hand]
            arm.q = seed.copy()
            arm.ik_q.assign(seed[None])
            arm.fk(seed)
            arcs, arc_scores = _regrasp_rotation_path(arm, start, goal, all_paths=True)
            grasp = point.copy()
            grasp[2] -= e.config.get("socket_regrasp_clearance_m", 0.035)
            relative = np.r_[rotate(inverse(hand), plug[:3] - grasp), multiply(inverse(hand), plug[3:])]
            aligned_rotation = multiply(e.plug_rotation, inverse(relative[3:]))
            aligned_plug = e.socket.pose[:3] + rotate(
                e.plug_rotation, [0, 0, e.socket.mating["seat_origin_z_m"] + 0.018]
            )
            aligned = np.r_[aligned_plug - rotate(aligned_rotation, relative[:3]), aligned_rotation]
            for arc_index, ((axis, angle), arc_score) in enumerate(zip(arcs, arc_scores, strict=True)):
                labels.append((hand_index, arc_index))
                if arc_score > 0.004:
                    plans.append(None)
                    scores.append(None)
                    margins.append(None)
                    continue
                arm.q = seed.copy()
                arm.ik_q.assign(seed[None])
                arm.fk(seed)
                worst = arc_score
                targets = [
                    (goal, (axis, angle)),
                    (np.r_[grasp, hand], None),
                    (np.r_[grasp + np.array([0, 0, e.config.get("socket_board_lift_m", 0.020)]), hand], None),
                    (aligned, None),
                ]
                for target, arc in targets:
                    origin = arm.tcp().copy()
                    for u in np.linspace(0.0, 1.0, 17):
                        rotation = slerp(origin[3:], target[3:], u)
                        if arc is not None:
                            rotation = multiply(
                                np.array(wp.quat_from_axis_angle(wp.vec3(arc[0]), float(arc[1] * u))), start[3:]
                            )
                        pose = np.r_[origin[:3] * (1 - u) + target[:3] * u, rotation]
                        arm.solve(pose, opening=0.035, iterations=32)
                        arm.q = np.clip(arm.q, lower, upper)
                        arm.ik_q.assign(arm.q[None])
                        arm.fk(arm.q)
                        actual = arm.tcp()
                        score = np.linalg.norm(actual[:3] - pose[:3]) + 0.02 * np.linalg.norm(
                            rotation_error(pose[3:], actual[3:])
                        )
                        worst = max(worst, float(score))
                plans.append((hand, axis, angle, arc_scores))
                scores.append(worst)
                margins.append(
                    float(np.min(np.minimum(arm.q[:7] - lower[:7], upper[:7] - arm.q[:7]) / (upper[:7] - lower[:7])))
                )
    finally:
        arm.q = seed.copy()
        arm.ik_q.assign(seed[None])
        arm.fk(seed)
    feasible = [i for i, score in enumerate(scores) if score is not None and score <= 0.004]
    if not feasible:
        raise RuntimeError(f"Neither board grasp has an IK-feasible socket approach: {scores}")
    chosen = max(feasible, key=lambda i: (margins[i], -scores[i]))
    return *plans[chosen], {
        "candidate_scores_m": scores,
        "socket_joint_limit_margins": margins,
        "selected": chosen,
        "selected_hand": labels[chosen][0],
        "selected_arc": labels[chosen][1],
    }


