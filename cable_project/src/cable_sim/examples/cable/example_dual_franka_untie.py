# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Untie an overhand using two Frankas, with optional pretensioning.

Cartesian IK supplies arm joint targets, never rope poses or attachments.
Arms and fingers may use joint dynamics or prescribed motion. Prescribing both
uses one-way contact coupling with the dynamic cable.
The finger pads and optional slender extensions collide with the Cosserat rope;
Featherstone receives their reactions in the same substep. Robot gravity is
ideally compensated. Robot/table and robot/robot collision forces are omitted.
Separate geometry queries reject overlap with the table or the other robot; they do
not supply collision forces or continuous certification for the full arms.
The ground-truth hold/pull planner follows BRUCE (Grannen et al., CoRL 2020):
https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf
This example evaluates forward manipulation, not policy gradients.

Run: python -m cable_sim.examples dual_franka_untie --viewer null --report runs/franka_untie.json
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.ik as ik
import newton.utils
from cable_sim.examples.cable._config import (
    add_gradient_mode,
    add_material_modes,
    material_attributes,
    resolve_material_modes,
)
from cable_sim.examples.cable._franka_coupling import FrankaCableCoupling, _targets
from cable_sim.examples.cable.example_cosserat_untie import capsule_edges, diagram_crossings, knot_points
from cable_sim.examples.cable.example_dual_franka_rope_bending import LOWER_Q
from cable_sim.solvers import SolverFeatherstone, SolverVBD

OPEN_FINGER_POSITION = 0.016
OPEN_SLENDER_POSITION = 0.006
OPEN_ENDPOINT_POSITION = 0.04
GRASP_FLOOR_MARGIN = 0.003


def fingertip_geometry(kind="stock"):
    """Return TCP Z [m] and contact boxes relative to the TCP.

    The slender attachment is a simulation design, not a published gripper CAD.
    Its terminal pad is 6 x 3 x 12 mm, with its center 30 mm ahead of the stock
    pad center. The shaft and original backing pad remain physical obstacles.
    Each box specifies (local center, half-extents); the first is the pinch pad.
    """
    stock = ((0.0, 0.00758, 0.0), (0.00875, 0.0076, 0.00925))
    if kind == "stock":
        return 0.04525, (stock,)
    if kind != "slender":
        raise ValueError(f"Unknown fingertip geometry: {kind}")
    return 0.07525, (
        ((0.0, 0.0015, 0.0), (0.003, 0.0015, 0.006)),
        ((0.0, 0.0015, -0.016625), (0.003, 0.0015, 0.010625)),
        ((0.0, 0.00758, -0.03), stock[1]),
    )


def add_fingertip_extensions(builder, kind):
    """Attach visible collision boxes to the existing prismatic finger bodies.

    Return primary pad shape indices, followed by shaft/backing indices.
    Attachment mass and inertia are added to the imported URDF finger inertia.
    """
    fingers = [i for i, label in enumerate(builder.body_label) if "finger" in label]
    backing = [
        i
        for body in fingers
        for i in builder.body_shapes[body]
        if builder.shape_type[i] == newton.GeoType.BOX and abs(builder.shape_transform[i][2] - 0.04525) < 1e-5
    ]
    if len(backing) != 4:
        raise ValueError("Expected four URDF rubber finger pads.")
    if kind == "stock":
        return backing, []
    tcp, boxes = fingertip_geometry(kind)
    pads, shafts = [], []
    cfg = builder.ShapeConfig(density=1200, ke=4000, kd=0.1, mu=1.2, gap=0.0005)
    for body in fingers:
        locked = builder.body_lock_inertia[body]
        builder.body_lock_inertia[body] = False
        try:
            for part, (center, scale) in enumerate(boxes[:2]):
                index = builder.add_shape_box(
                    body,
                    xform=wp.transform(wp.vec3(center[0], center[1], tcp + center[2])),
                    hx=scale[0],
                    hy=scale[1],
                    hz=scale[2],
                    cfg=cfg,
                    color=(0.16, 0.18, 0.2) if part == 0 else (0.65, 0.65, 0.68),
                    label=f"{builder.body_label[body]}_{'pad' if part == 0 else 'shaft'}",
                )
                (pads if part == 0 else shafts).append(index)
        finally:
            builder.body_lock_inertia[body] = locked
    # URDF self-collision filters cover only shapes present during import.
    # Match the scene's disabled self-collision setting for the new attachments.
    for shape in pads + shafts:
        side = fingers.index(builder.shape_body[shape]) // 2
        for other in range(builder.shape_count):
            body = builder.shape_body[other]
            if body >= 0 and body // 9 == side and shape != other:
                builder.add_shape_collision_filter_pair(shape, other)
    return pads, shafts + backing


def stock_grasp_options(
    starts,
    ends,
    lengths,
    segment,
    radius,
    table,
    *,
    opening=None,
    closed_position=0.0025,
    axes=None,
    fingertips="stock",
):
    """Find isolated pad grasps; robot reach is checked separately.

    The pad dimensions and local inset come from the stock FR3 rubber tips.
    Both the open pose and the hypothetical closed pose must be clear of
    unrelated material. This is a geometric preflight, not grasp validation.
    """
    samples = starts[:, None, :] + (ends - starts)[:, None, :] * np.linspace(0, 1, 65)[None, :, None]
    tangent = ends[segment] - starts[segment]
    adjacent = np.abs(np.arange(len(lengths)) - segment) <= 1
    _, boxes = fingertip_geometry(fingertips)
    if opening is None:
        opening = OPEN_SLENDER_POSITION if fingertips == "slender" else OPEN_FINGER_POSITION
    center, half_extents = boxes[0]
    scale = np.asarray(half_extents)
    inset = center[1]
    options = []
    directions = np.vstack((-np.eye(3), np.eye(3))) if axes is None else np.asarray(axes, dtype=float)
    seen = set()
    for axis in directions:
        x = tangent - np.dot(axis, tangent) * axis
        for fallback in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
            if np.linalg.norm(x) < 0.001:
                x = fallback - np.dot(axis, fallback) * axis
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        for yaw in np.linspace(-np.pi / 2, np.pi / 2, 12, endpoint=False):
            xx, yy = np.cos(yaw) * x + np.sin(yaw) * y, -np.sin(yaw) * x + np.cos(yaw) * y
            rotation = np.column_stack((xx, yy, axis))
            for fraction in (0.1, 0.25, 0.5, 0.75, 0.9):
                point = starts[segment] + fraction * tangent
                for offset in (0.0, 0.003, 0.006, 0.009):
                    target = point - offset * axis
                    extent = np.abs(rotation[2]) @ scale
                    target[2] = max(
                        target[2], table + GRASP_FLOOR_MARGIN + extent + (opening + inset) * abs(yy[2]) + 1e-6
                    )
                    key = (*np.round(target, 8), *np.round(rotation.ravel(), 8))
                    if key in seen:
                        continue
                    seen.add(key)
                    gaps = []
                    floor = np.inf
                    for jaw_position in (closed_position, opening):
                        for sign in (-1, 1):
                            center = target + sign * (jaw_position + inset) * yy
                            floor = min(floor, center[2] - np.abs(rotation[2]) @ scale - table)
                            d = np.abs((samples - center) @ rotation) - scale
                            sdf = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)
                            gaps.append(sdf.min(axis=-1) - radius - lengths / 128)
                    if floor < GRASP_FLOOR_MARGIN or max(gaps[0][segment], gaps[1][segment]) > 0.0003:
                        continue
                    clearance = min(np.minimum(gaps[0], gaps[1])[~adjacent].min(), gaps[2].min(), gaps[3].min())
                    for local, half_extents in boxes[1:]:
                        half = np.asarray(half_extents)
                        for jaw_position in (closed_position, opening):
                            for sign in (-1, 1):
                                center = target + sign * (jaw_position + local[1]) * yy + local[2] * axis
                                floor = min(floor, center[2] - np.abs(rotation[2]) @ half - table)
                                d = np.abs((samples - center) @ rotation) - half
                                sdf = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)
                                gap = sdf.min(axis=-1) - radius - lengths / 128
                                clearance = min(
                                    clearance, gap[~adjacent].min() if jaw_position == closed_position else gap.min()
                                )
                    if floor < GRASP_FLOOR_MARGIN:
                        continue
                    if clearance > 0.002:
                        options.append((float(clearance), fraction, target - point, rotation, axis.copy()))
    return sorted(options, key=lambda item: (-np.linalg.norm(item[2]), item[0]), reverse=True)


def franka_knot_points(segments):
    """Keep the overhand core but give two real hands room at the free tails."""
    t = np.linspace(-2.6, 2.6, 4097)
    core = 0.45 * np.column_stack(
        (0.09 * (np.sin(t) + 2 * np.sin(2 * t)), 0.09 * (np.cos(t) - 2 * np.cos(2 * t)), -0.035 * np.sin(3 * t))
    )
    ends = np.array(
        [[0.18, core[:, 1].min() - 0.015, core[:, 2].min()], [-0.18, core[:, 1].min() - 0.015, core[:, 2].min()]]
    )
    curve = np.vstack((ends[:1], core, ends[1:]))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, arc[-1], segments + 1), arc, curve[:, k]) for k in range(3)])


def hand_rotation(tangent):
    """Align X with the projected strand and Z downward; use X for vertical strands."""
    axis = np.asarray(tangent, dtype=float).copy()
    axis[2] = 0
    length = float(np.linalg.norm(axis))
    axis = axis / length if length > 1e-8 else np.array([1.0, 0.0, 0.0])
    matrix = np.column_stack((axis, np.cross([0, 0, -1], axis), [0, 0, -1]))
    return np.array(wp.quat_from_matrix(wp.mat33(matrix)), dtype=np.float32)


def smooth(value):
    """Quintic interpolation with zero endpoint velocity and acceleration."""
    u = float(np.clip(value, 0, 1))
    return u**3 * (10 + u * (-15 + 6 * u))


def centerline_edges(starts, ends):
    """Join shared anchors inside overlapping capsules for diagram checks.

    With anchor separation below the radius, each averaged node lies inside
    both capsules. This avoids treating elastic joint gaps as open rope ends.
    Collision certification still uses the actual capsule surfaces.
    """
    nodes = np.vstack((starts[:1], 0.5 * (ends[:-1] + starts[1:]), ends[-1:]))
    return nodes[:-1], nodes[1:]


def projection_clearance(starts, ends):
    """Minimum XY edge separation, including parallel projected overlaps."""
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    if diagram_crossings(starts, ends):
        return 0.0
    i, j = np.triu_indices(len(starts), k=2)
    a, b = starts[:, :2], ends[:, :2]

    def distance(point, start, end):
        edge = end - start
        squared = np.sum(edge**2, axis=1)
        fraction = np.sum((point - start) * edge, axis=1) / np.maximum(squared, 1e-30)
        witness = start + np.clip(fraction, 0, 1)[:, None] * edge
        return np.linalg.norm(point - witness, axis=1)

    return float(
        np.min(
            np.minimum.reduce(
                (
                    distance(a[i], a[j], b[j]),
                    distance(b[i], a[j], b[j]),
                    distance(a[j], a[i], b[i]),
                    distance(b[j], a[i], b[i]),
                )
            )
        )
    )


def knot_crossings(starts, ends):
    """Remove isolated diagram curls before choosing the knotted core.

    Adjacent occurrences of the same crossing along the material curve form
    a Reidemeister-I curl. This reduction is only for planning and measuring
    the core; the final success check still requires no projected crossings.
    """
    crossings = diagram_crossings(starts, ends)
    events = []
    for index, crossing in enumerate(crossings):
        for branch in ("under", "over"):
            edge = crossing[branch]
            direction = ends[edge, :2] - starts[edge, :2]
            fraction = np.dot(np.asarray(crossing["xy"]) - starts[edge, :2], direction) / max(
                float(np.dot(direction, direction)), 1e-30
            )
            events.append((edge + fraction, index))
    labels = [index for _, index in sorted(events)]
    remaining = set(labels)
    while True:
        curl = next((a for a, b in pairwise(labels) if a == b), None)
        if curl is None:
            break
        remaining.remove(curl)
        labels = [index for index in labels if index != curl]
    return [crossing for i, crossing in enumerate(crossings) if i in remaining]


def segment_tip_distances(starts, ends, indices, tips):
    """Distance to the selected material segment, including its endpoints."""
    a, b = starts[indices], ends[indices]
    direction = b - a
    fraction = np.sum((tips - a) * direction, axis=1) / np.maximum(np.sum(direction**2, axis=1), 1e-30)
    return np.linalg.norm(a + np.clip(fraction, 0, 1)[:, None] * direction - tips, axis=1)


@wp.kernel
def _limited_commands(
    desired: wp.array[float],
    actual: wp.array[float],
    stiffness: wp.array[float],
    closing_force: wp.array[float],
    output: wp.array[float],
):
    i = wp.tid()
    target = desired[i]
    if i % 9 >= 7:
        target = wp.max(target, actual[i] - closing_force[i // 9] / stiffness[i])
    output[i] = target


@wp.kernel
def _advance_arm_counter(counter: wp.array[int]):
    counter[0] += 1


@wp.kernel
def _sample_arm_frame(
    start: wp.array[float],
    velocity: wp.array[float],
    goal: wp.array[float],
    actual: wp.array[float],
    actual_velocity: wp.array[float],
    lower: wp.array[float],
    upper: wp.array[float],
    dt: float,
    duration: float,
    counter: wp.array[int],
    q: wp.array[float],
    qd: wp.array[float],
    acceleration: wp.array[float],
):
    i = wp.tid()
    u = wp.min(float(counter[0]) * dt / duration, 1.0)
    if i % 9 < 7:
        # Cubic Hermite interpolation with measured initial velocity and
        # secant final velocity. The next frame starts with this velocity.
        delta = goal[i] - start[i]
        tangent = duration * velocity[i]
        value = start[i] + (u * u * (2.0 - u)) * delta + u * (1.0 - u) * (1.0 - u) * tangent
        speed = ((4.0 * u - 3.0 * u * u) * delta + (1.0 - 4.0 * u + 3.0 * u * u) * tangent) / duration
        accel = ((4.0 - 6.0 * u) * delta + (-4.0 + 6.0 * u) * tangent) / (duration * duration)
        clipped = wp.clamp(value, lower[i], upper[i])
        q[i] = clipped
        qd[i] = speed if clipped == value else 0.0
        acceleration[i] = accel if clipped == value else 0.0
    else:
        q[i] = actual[i]
        qd[i] = actual_velocity[i]
        acceleration[i] = 0.0


@wp.kernel
def _sample_finger_frame(
    start: wp.array[float],
    goal: wp.array[float],
    duration: float,
    dt: float,
    counter: wp.array[int],
    q: wp.array[float],
    qd: wp.array[float],
):
    i = wp.tid()
    if i % 9 >= 7:
        u = wp.min(float(counter[0]) * dt / duration, 1.0)
        delta = goal[i] - start[i]
        q[i] = start[i] + u * u * (3.0 - 2.0 * u) * delta
        qd[i] = 6.0 * u * (1.0 - u) * delta / duration


@wp.kernel
def _finger_mount_force(
    poses: wp.array[wp.transform],
    acceleration_twist: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    joint_child: wp.array[int],
    force: wp.array[float],
):
    i = wp.tid()
    value = float(0.0)
    if i % 9 >= 7:
        body = joint_child[i]
        axis = wp.quat_rotate(wp.transform_get_rotation(poses[body]), wp.vec3(0, 1, 0))
        # FK with prescribed qdd in place of qd yields J_COM * qdd [m/s^2].
        # Featherstone supplies velocity bias forces, but zeros kinematic qdd.
        # This is the remaining -M_fa*qdd_arm force on each prismatic finger.
        value = -mass[body] * wp.dot(axis, wp.spatial_top(acceleration_twist[body]))
    force[i] = value


@wp.func
def _axis_gap(a: wp.transform, b: wp.transform, la: float, lb: float, radius: float):
    a0 = wp.transform_point(a, wp.vec3(0, 0, -la / 2.0))
    a1 = wp.transform_point(a, wp.vec3(0, 0, la / 2.0))
    b0 = wp.transform_point(b, wp.vec3(0, 0, -lb / 2.0))
    b1 = wp.transform_point(b, wp.vec3(0, 0, lb / 2.0))
    closest = wp.closest_point_edge_edge(a0, a1, b0, b1, 1e-12)
    return wp.length(wp.lerp(a0, a1, closest[0]) - wp.lerp(b0, b1, closest[1])) - 2.0 * radius


@wp.func
def _interpolate(a: wp.transform, b: wp.transform, u: float):
    return wp.transform(
        wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), u),
        wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), u),
    )


@wp.func
def _rotation_angle(a: wp.quat, b: wp.quat):
    relative = wp.quat_inverse(wp.normalize(a)) * wp.normalize(b)
    vector = wp.vec3(relative[0], relative[1], relative[2])
    return 2.0 * wp.atan2(wp.length(vector), wp.abs(relative[3]))


@wp.kernel
def _swept_check(
    previous: wp.array[wp.transform],
    current: wp.array[wp.transform],
    lengths: wp.array[float],
    pairs: wp.array[wp.vec2i],
    begin: int,
    radius: float,
    gaps: wp.array[float],
    minimum: wp.array[float],
    failures: wp.array[int],
):
    k = wp.tid()
    i, j = pairs[k][0], pairs[k][1]
    a, b = previous[begin + i], previous[begin + j]
    c, d = current[begin + i], current[begin + j]
    gap = _axis_gap(c, d, lengths[i], lengths[j], radius)
    gaps[k] = gap
    wp.atomic_min(minimum, 0, gap)
    # Relative translation cancels common rigid motion. The angular terms
    # bound every axis point during shortest-arc quaternion interpolation.
    da = wp.transform_get_translation(c) - wp.transform_get_translation(a)
    db = wp.transform_get_translation(d) - wp.transform_get_translation(b)
    qa, qc = wp.normalize(wp.transform_get_rotation(a)), wp.normalize(wp.transform_get_rotation(c))
    qb, qd = wp.normalize(wp.transform_get_rotation(b)), wp.normalize(wp.transform_get_rotation(d))
    angle_a = _rotation_angle(qa, qc)
    angle_b = _rotation_angle(qb, qd)
    bound = wp.length(da - db) + 0.5 * (lengths[i] * angle_a + lengths[j] * angle_b)
    fraction = float(0.0)
    for _ in range(128):
        if fraction >= 1.0:
            break
        g = _axis_gap(_interpolate(a, c, fraction), _interpolate(b, d, fraction), lengths[i], lengths[j], radius)
        if g <= 1e-7:
            break
        if bound <= 1e-12:
            fraction = 1.0
        else:
            fraction = wp.min(1.0, fraction + 0.8 * (g - 1e-7) / bound)
    if fraction < 1.0 or gap <= 0:
        wp.atomic_add(failures, 0, 1)


@wp.kernel
def _diagnostics(
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    reactions: wp.array[wp.spatial_vector],
    residual: wp.array[wp.spatial_vector],
    begin: int,
    maximum: wp.array[float],
    mismatch: wp.array[int],
):
    i = wp.tid()
    if i < lengths.shape[0] - 1:
        p = wp.transform_point(poses[begin + i], wp.vec3(0, 0, lengths[i] / 2.0))
        c = wp.transform_point(poses[begin + i + 1], wp.vec3(0, 0, -lengths[i + 1] / 2.0))
        wp.atomic_max(maximum, 0, wp.length(p - c))
    if i < begin:
        wp.atomic_max(maximum, 1, wp.length(wp.spatial_top(reactions[i])))
        wp.atomic_max(maximum, 2, wp.length(wp.spatial_top(residual[i])))
        wp.atomic_max(maximum, 3, wp.length(wp.spatial_bottom(residual[i])))
        for component in range(6):
            if residual[i][component] != 0.0:
                wp.atomic_max(mismatch, 0, 1)


@wp.kernel
def _proxy_check(
    robot: wp.array[wp.transform], cable: wp.array[wp.transform], tool_radius: float, maximum: wp.array[float]
):
    i = wp.tid()
    p, q = robot[i], cable[i]
    angle = _rotation_angle(wp.transform_get_rotation(p), wp.transform_get_rotation(q))
    bound = wp.length(wp.transform_get_translation(p) - wp.transform_get_translation(q)) + tool_radius * angle
    wp.atomic_max(maximum, 0, bound)


@wp.kernel
def _tool_clearances(
    robot: wp.array[wp.transform],
    cable: wp.array[wp.transform],
    fingers: wp.array[int],
    offsets: wp.array[wp.transform],
    scales: wp.array[wp.vec3],
    lengths: wp.array[float],
    begin: int,
    radius: float,
    table: float,
    minimum: wp.array[float],
):
    i, pad = wp.tid()
    pose = cable[begin + i]
    p = wp.transform_point(pose, wp.vec3(0, 0, -lengths[i] / 2.0))
    q = wp.transform_point(pose, wp.vec3(0, 0, lengths[i] / 2.0))
    if pad == 0:
        wp.atomic_min(minimum, 1, wp.min(p[2], q[2]) - radius - table)
    obstacle = robot[fingers[pad]] * offsets[pad]
    center = wp.transform_get_translation(obstacle)
    if i == 0:
        rotation = wp.transform_get_rotation(obstacle)
        vertical_extent = float(0.0)
        for axis in range(3):
            vector = wp.vec3(0.0)
            vector[axis] = 1.0
            vertical_extent += scales[pad][axis] * wp.abs(wp.quat_rotate(rotation, vector)[2])
        wp.atomic_min(minimum, 3, center[2] - vertical_extent - table)
    gap = wp.length(wp.transform_get_translation(pose) - center) - 0.5 * lengths[i] - radius - wp.length(scales[pad])
    if gap < 0.005:
        inverse = wp.transform_inverse(obstacle)
        p, q = wp.transform_point(inverse, p), wp.transform_point(inverse, q)
        gap = float(1e10)
        for sample in range(65):
            point = wp.lerp(p, q, float(sample) / 64.0)
            d = wp.abs(point) - scales[pad]
            sdf = wp.length(wp.max(d, wp.vec3(0.0))) + wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0)
            gap = wp.min(gap, sdf - radius)
        # Signed box distance is 1-Lipschitz; subtract the largest distance
        # from an axis point to its nearest sample for a conservative bound.
        gap -= lengths[i] / 128.0
    wp.atomic_min(minimum, 0, gap)


@wp.func
def _box_axis(rotation: wp.quat, axis: int):
    vector = wp.vec3(1.0, 0.0, 0.0)
    if axis == 1:
        vector = wp.vec3(0.0, 1.0, 0.0)
    elif axis == 2:
        vector = wp.vec3(0.0, 0.0, 1.0)
    return wp.quat_rotate(rotation, vector)


@wp.kernel(enable_backward=False)
def _pad_pair_clearance(
    robot: wp.array[wp.transform],
    fingers: wp.array[int],
    offsets: wp.array[wp.transform],
    scales: wp.array[wp.vec3],
    minimum: wp.array[float],
):
    pair = wp.tid()
    half = offsets.shape[0] // 2
    i, j = pair // half, half + pair % half
    a, b = robot[fingers[i]] * offsets[i], robot[fingers[j]] * offsets[j]
    qa, qb = wp.transform_get_rotation(a), wp.transform_get_rotation(b)
    delta = wp.transform_get_translation(b) - wp.transform_get_translation(a)
    separation = float(-1e20)
    # Fifteen separating axes give an exact OBB overlap test. A positive
    # projection gap is a lower bound on actual pad separation.
    for axis in range(15):
        direction = wp.vec3(0.0)
        if axis < 3:
            direction = _box_axis(qa, axis)
        elif axis < 6:
            direction = _box_axis(qb, axis - 3)
        else:
            direction = wp.cross(_box_axis(qa, (axis - 6) // 3), _box_axis(qb, (axis - 6) % 3))
        length = wp.length(direction)
        if length > 1e-6:
            direction = direction / length
            extent = float(0.0)
            for k in range(3):
                extent += scales[i][k] * wp.abs(wp.dot(direction, _box_axis(qa, k)))
                extent += scales[j][k] * wp.abs(wp.dot(direction, _box_axis(qb, k)))
            separation = wp.max(separation, wp.abs(wp.dot(delta, direction)) - extent)
    wp.atomic_min(minimum, 2, separation)


@wp.kernel(enable_backward=False)
def _robot_contact_gap(
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin_a: wp.array[float],
    margin_b: wp.array[float],
    shape_body: wp.array[int],
    poses: wp.array[wp.transform],
    minimum: wp.array[float],
):
    i = wp.tid()
    if i < count[0]:
        a, b = shape_body[shape_a[i]], shape_body[shape_b[i]]
        p, q = wp.vec3(point_a[i]), wp.vec3(point_b[i])
        if a >= 0:
            p = wp.transform_point(poses[a], p)
        if b >= 0:
            q = wp.transform_point(poses[b], q)
        gap = wp.dot(q - p, normal[i]) - margin_a[i] - margin_b[i]
        wp.atomic_min(minimum, 0, gap)
        if minimum.shape[0] > 1 and a >= 0 and b >= 0:
            wp.atomic_min(minimum, 1, gap)


class Example:
    def __init__(self, viewer, args):
        resolve_material_modes(args)
        self.viewer, self.args = viewer, args
        checkpoint_geometry = {}
        if args.resume:
            with np.load(args.resume) as checkpoint:
                checkpoint_geometry = json.loads(str(checkpoint["metadata"]))
        saved_mode = checkpoint_geometry.get("arm_mode", "dynamic")
        if args.finger_mode is None:
            args.finger_mode = checkpoint_geometry.get("finger_mode", "dynamic")
        if args.arm_mode is None:
            args.arm_mode = "kinematic" if args.finger_mode == "kinematic" else saved_mode
        if args.finger_mode == "kinematic" and args.arm_mode != "kinematic":
            raise ValueError("Prescribed fingers require --arm-mode kinematic.")
        if args.coupling_iterations is None:
            args.coupling_iterations = (
                checkpoint_geometry.get("coupling_iterations", 4) if args.arm_mode == saved_mode else 4
            )
        if args.segments < 48 or min(args.substeps, args.iterations) < 1 or args.coupling_iterations < 2:
            raise ValueError(
                "Require at least 48 segments, positive solver counts, and at least two coupling iterations."
            )
        if args.base_height is None:
            args.base_height = checkpoint_geometry.get("robot_base_height", -0.1) if args.resume else 0.05
        if args.pull_end is None:
            args.pull_end = checkpoint_geometry.get("pull_end", "last")
        if args.refine_support is None:
            args.refine_support = checkpoint_geometry.get("refine_support", False)
        saved_pretension = checkpoint_geometry.get("pretension", True)
        if args.pretension is None:
            args.pretension = saved_pretension
        if args.resume and args.pretension != saved_pretension:
            raise ValueError(
                "Checkpoint pretension mode differs; start a fresh rollout to change the initial condition."
            )
        if not args.pretension and args.stop_after == "pretension":
            raise ValueError("--no-pretension cannot be combined with --stop-after pretension.")
        saved_fingertips = checkpoint_geometry.get("fingertips", "stock")
        if args.fingertips is None:
            args.fingertips = saved_fingertips
        if args.resume and args.fingertips != saved_fingertips:
            raise ValueError("Checkpoint fingertip geometry differs; start a fresh rollout to change hardware.")
        for name in ("support_grip_force", "pull_grip_force"):
            if getattr(args, name) is None:
                setattr(args, name, checkpoint_geometry.get(name, args.grip_force))
        if min(args.grip_force, args.support_grip_force, args.pull_grip_force) <= 0:
            raise ValueError("Finger closing force settings must be positive.")
        if not np.isfinite([args.grip_force, args.support_grip_force, args.pull_grip_force]).all():
            raise ValueError("Finger closing force settings must be finite.")
        if args.max_grasp_retries < 0:
            raise ValueError("Grasp retry count must be nonnegative.")
        if not 0.005 <= args.trial_pull_distance <= args.pull_distance:
            raise ValueError("Trial pull must be at least 5 mm and no longer than the full pull.")
        self.tip_z, self.tip_boxes = fingertip_geometry(args.fingertips)
        self.grasp_opening = OPEN_SLENDER_POSITION if args.fingertips == "slender" else OPEN_FINGER_POSITION
        self.grip_forces = wp.array([args.grip_force] * 2, dtype=float)
        self.table_half_width = checkpoint_geometry.get("table_half_width", 0.52) if args.resume else 0.58
        self.fps, self.sim_time = 30, 0.0
        self.frame_dt = 1.0 / self.fps
        self.dt = self.frame_dt / args.substeps
        self.radius, self.table_top = 0.003, 0.32
        self.history, self.actions, self.pose_samples, self.sample_times = [], [], [], []
        self.phase, self.phase_start, self.phase_duration = "settle", 0.0, 0.5
        self.grasp_indices = np.array([args.segments - 3, 2])
        self.grasp_custom = np.zeros(2, dtype=bool)
        self.grasp_fractions = np.full(2, 0.5)
        self.grasp_offsets = np.zeros((2, 3))
        self.grasp_axes = np.tile([0.0, 0.0, -1.0], (2, 1))
        self.grasp_rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
        self.opening = np.full(2, OPEN_FINGER_POSITION)
        self.pull_count = 0
        self.grasp_retries = 0
        self.rejected_grasps = []
        self.cinched, self.prepared, self.spread_count = False, False, 0
        self.spread_attempts = 0
        self.tight_verified, self.done = False, False
        self.loose_verified = False
        self.initial_knot_measurements = None
        self.trial_verified = False
        self.free_frames, self.replayed_frames = 0, 0
        self.free_graph = None
        self.ik_graph = None
        self._build()
        self.robot_collision = newton.CollisionPipeline(self.robot_model)
        self.robot_contacts = self.robot_collision.contacts()
        self.robot_gap = wp.array([np.inf], dtype=float)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(1.25, -2.3, 1.45), pitch=-28, yaw=128)
        self.hand_from = self.hand_targets.copy()
        self.hand_to = self.hand_targets.copy()
        self.open_from, self.open_to = self.opening.copy(), self.opening.copy()
        self.phase_rotations = self.hand_rotations.copy()
        self.rotation_from = self.hand_rotations.copy()
        self.approach_waits = 0
        self.approach_q_from = self.joint_command.numpy()
        self.approach_q_to = self.approach_q_from.copy()
        self.graph = None
        if self.model.device.is_cuda and not args.no_graph:
            with wp.ScopedCapture() as capture:
                self.ik_solver.step(self.ik_q, self.ik_q, iterations=16)
            self.ik_graph = capture.graph
        if args.resume:
            self._load_checkpoint(Path(args.resume))
            if self.trial_verified and args.stop_after != "trial":
                self.prepared = False
            if self.phase == "release" and self.purpose == "pull" and abs(self.sim_time - self.phase_start) < 1e-8:
                self._finish_pull()
            elif self.phase == "release_to_tail" and abs(self.sim_time - self.phase_start) < 1e-8:
                self._finish_pull()
            elif self.phase == "tight_hold" and not self.cinched:
                target = self.hand_targets.copy()
                target[:, 0] = [-args.tighten_span / 2, args.tighten_span / 2]
                self._set_phase("cinch", 2.0, target)
            elif self.phase == "approach_loosen":
                poses, starts, ends = self._geometry()
                self._plan_loosen(self._pull_crossing(starts, ends), poses)
            elif self.phase.startswith("travel_"):
                self.phase_start = self.sim_time
                if self.purpose == "pull" and self.grasp_custom[self.pull_side]:
                    waits = self.approach_waits
                    self._approach_extraction(refresh_material=False)
                    self.approach_waits = waits
                elif self.purpose in {"spread", "handover"}:
                    self._approach_ends(self.closing_sides, purpose=self.purpose)
                elif self.purpose == "support":
                    self._approach_support()
                elif self.purpose in {"tighten", "spread"}:
                    for side in self.closing_sides:
                        self.open_to[side] = OPEN_ENDPOINT_POSITION
                    self._plan_joint_approach()
                else:
                    self._plan_joint_approach()
            elif self.phase.startswith("approach_"):
                poses, _, _ = self._geometry()
                for side in self.closing_sides:
                    self.hand_to[side] = self._grasp_target(poses, side)
                    if self.purpose in {"tighten", "spread"}:
                        self.open_to[side] = OPEN_ENDPOINT_POSITION
        self._capture()
        self._check_robot(self.robot_state, self.robot_gap)
        if self.robot_gap.numpy()[0] < -1e-5:
            raise ValueError("Initial Franka collision geometry intersects the other robot or the table.")
        self.started = time.perf_counter()
        self._record()

    def _build(self):
        args = self.args
        points = knot_points(args.segments) * 0.45 if args.legacy_geometry else franka_knot_points(args.segments)
        points[:, :2] += [0, -0.45]
        points[:, 2] += self.table_top + self.radius + 0.006 - points[:, 2].min()
        self.lengths_host = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.rest_length = float(self.lengths_host.sum())
        frames = newton.Rod(points, radius=self.radius)
        frames.compute_frames()
        rope_poses = np.column_stack(((points[:-1] + points[1:]) / 2, frames.quaternions)).astype(np.float32)
        robot = newton.ModelBuilder(gravity=(0, 0, 0))
        asset = newton.utils.download_asset("franka_emika_panda")
        for side, x in enumerate((-0.65, 0.65)):
            arm = newton.ModelBuilder(gravity=(0, 0, 0))
            arm.add_urdf(
                asset / "urdf/fr3_franka_hand.urdf",
                xform=wp.transform(
                    wp.vec3(x, -0.45, args.base_height), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), side * np.pi)
                ),
                floating=False,
                collapse_fixed_joints=True,
                enable_self_collisions=False,
            )
            arm.joint_q[:] = LOWER_Q
            for joint in range(arm.joint_count):
                arm.set_joint_mimic(joint, None)
            for dof in range(9):
                arm.joint_armature[dof] = 0.1
                arm.joint_target_ke[dof] = 900 if dof < 7 else 3000
                arm.joint_target_kd[dof] = 25 if dof < 7 else 20
                arm.joint_limit_ke[dof], arm.joint_limit_kd[dof] = 1000, 10
            robot.add_builder(arm, label_prefix=("left", "right")[side])
        primary_pads, accessory_shapes = add_fingertip_extensions(robot, args.fingertips)
        if args.arm_mode == "kinematic":
            for body, label in enumerate(robot.body_label):
                if args.finger_mode == "kinematic" or "finger" not in label:
                    robot.body_flags[body] = newton.BodyFlags.KINEMATIC
        table = robot.ShapeConfig(density=0, is_visible=False)
        robot.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0, -0.45, self.table_top - 0.02)),
            hx=self.table_half_width,
            hy=0.4,
            hz=0.02,
            cfg=table,
        )
        self.robot_model = robot.finalize()
        self.robot_state = self.robot_model.state()
        self.robot_control = self.robot_model.control()
        self.joint_command = wp.zeros(self.robot_model.joint_coord_count, dtype=float)
        if args.arm_mode == "kinematic":
            self.arm_frame_start = wp.zeros_like(self.joint_command)
            self.arm_frame_velocity = wp.zeros_like(self.joint_command)
            self.arm_frame_goal = wp.zeros_like(self.joint_command)
            self.arm_acceleration = wp.zeros_like(self.joint_command)
            self.arm_counter = wp.zeros(1, dtype=int)
            self.robot_prescribed = self.robot_model.state(requires_grad=self.robot_model.device.is_cuda)
            self.arm_accel_state = self.robot_model.state()
        newton.eval_fk(self.robot_model, self.robot_model.joint_q, self.robot_model.joint_qd, self.robot_state)
        robot_poses = self.robot_state.body_q.numpy()
        self.robot_count = robot.body_count
        self.fingers = np.array([i for i, label in enumerate(robot.body_label) if "finger" in label]).reshape(2, 2)
        self.hand_links = [robot.joint_parent[robot.joint_child.index(int(side[0]))] for side in self.fingers]
        self.positions, self.rotations, objectives = [], [], []
        for side, link in enumerate(self.hand_links):
            tip = np.mean(
                [
                    wp.transform_point(wp.transform(*robot_poses[b]), wp.vec3(0, 0, self.tip_z))
                    for b in self.fingers[side]
                ],
                axis=0,
            )
            parent = wp.transform(*robot_poses[link])
            offset = wp.transform_point(wp.transform_inverse(parent), wp.vec3(tip))
            rotation_offset = wp.quat_inverse(wp.transform_get_rotation(parent)) * wp.quat(
                *robot_poses[self.fingers[side, 0], 3:]
            )
            pos = ik.IKObjectivePosition(
                link_index=link, link_offset=offset, target_positions=wp.array([tip], dtype=wp.vec3)
            )
            rot = ik.IKObjectiveRotation(
                link_index=link,
                link_offset_rotation=rotation_offset,
                target_rotations=wp.array([robot_poses[self.fingers[side, 0], 3:]], dtype=wp.vec4),
            )
            self.positions.append(pos)
            self.rotations.append(rot)
            objectives.extend((pos, rot))
        objectives.append(
            ik.IKObjectiveJointLimit(
                joint_limit_lower=self.robot_model.joint_limit_lower,
                joint_limit_upper=self.robot_model.joint_limit_upper,
                weight=10,
            )
        )
        self.ik_solver = ik.IKSolver(
            self.robot_model,
            n_problems=1,
            objectives=objectives,
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.ik_q = wp.clone(self.robot_model.joint_q.reshape((1, 18)))
        self.hand_targets = rope_poses[self.grasp_indices, :3].copy()
        self.hand_targets[:, 2] += 0.07
        tangents = [points[i + 1] - points[i] for i in self.grasp_indices]
        for side, tangent in enumerate(tangents):
            if (side == 0 and tangent[0] < 0) or (side == 1 and tangent[0] > 0):
                tangents[side] = -tangent
        self.hand_rotations = np.stack([hand_rotation(tangent) for tangent in tangents])
        self._solve_ik(100)
        self.robot_state.joint_q.assign(self.robot_control.joint_target_q)
        newton.eval_fk(self.robot_model, self.robot_state.joint_q, self.robot_state.joint_qd, self.robot_state)
        robot_poses = self.robot_state.body_q.numpy()
        self.robot_solver = SolverFeatherstone(self.robot_model)
        builder = newton.ModelBuilder()
        SolverVBD.register_custom_attributes(builder)
        for i, pose in enumerate(robot_poses):
            builder.add_link(
                xform=wp.transform(*pose), com=robot.body_com[i], is_kinematic=True, label=robot.body_label[i]
            )
        pad_cfg = builder.ShapeConfig(density=0, ke=4000, kd=0.1, mu=args.gripper_friction, gap=0.0005)
        self.pad_shapes = []
        pad_offsets, pad_scales = [], []
        contact_shapes = primary_pads + accessory_shapes
        contact_set = set(contact_shapes)
        self.contact_begin = len(contact_shapes)
        self.accessory_sides = [int(robot.shape_body[i] in self.fingers[1]) for i in accessory_shapes]
        contact_bodies, contact_offsets, contact_scales = [], [], []
        shape_order = contact_shapes + [i for i in range(robot.shape_count) if i not in contact_set]
        for i in shape_order:
            body = robot.shape_body[i]
            visible = bool(robot.shape_flags[i] & int(newton.ShapeFlags.VISIBLE))
            pad = i in primary_pads
            contact = i in contact_set
            if not visible and not contact:
                continue
            cfg = pad_cfg.copy()
            cfg.has_shape_collision, cfg.has_particle_collision, cfg.is_visible = contact, False, visible
            if contact and not pad:
                cfg.mu = 0.25
            index = builder.add_shape(
                body=body,
                type=robot.shape_type[i],
                xform=robot.shape_transform[i],
                scale=robot.shape_scale[i],
                src=robot.shape_source[i],
                color=robot.shape_color[i],
                cfg=cfg,
                label=robot.shape_label[i],
            )
            if pad:
                self.pad_shapes.append(index)
                pad_offsets.append(robot.shape_transform[i])
                pad_scales.append(robot.shape_scale[i])
            if contact:
                contact_bodies.append(body)
                contact_offsets.append(robot.shape_transform[i])
                contact_scales.append(robot.shape_scale[i])
        if len(self.pad_shapes) != 4:
            raise ValueError("Expected four URDF rubber finger pads.")
        self.cable_begin = builder.body_count
        cfg = builder.ShapeConfig(density=800, ke=4000, kd=0.1, mu=args.friction, gap=0.00015)
        z, joints = 0.0, []
        for i, length in enumerate(self.lengths_host):
            body = builder.add_link(xform=wp.transform(wp.vec3(0, 0, z + length / 2)), label=f"rope_{i}")
            builder.add_shape_capsule(
                body,
                radius=self.radius,
                half_height=float(length / 2),
                cfg=cfg,
                color=(0.15 + 0.65 * i / args.segments, 0.45, 0.85 - 0.6 * i / args.segments),
            )
            if i:
                joints.append(
                    builder.add_joint_rod(
                        body - 1,
                        body,
                        parent_xform=wp.transform(wp.vec3(0, 0, self.lengths_host[i - 1] / 2)),
                        child_xform=wp.transform(wp.vec3(0, 0, -length / 2)),
                        stretch_stiffness=args.stretch_stiffness,
                        shear_stiffness=args.shear_stiffness,
                        bend_stiffness=0.00004,
                        twist_stiffness=0.00002,
                        stretch_damping=2,
                        shear_damping=1,
                        bend_damping=0.0003,
                        twist_damping=0.00015,
                        custom_attributes=material_attributes(args),
                    )
                )
            z += length
        builder.add_articulation(joints)
        table_cfg = cfg.copy()
        table_cfg.mu, table_cfg.is_visible = 0.2, False
        builder.add_ground_plane(height=self.table_top, cfg=table_cfg)
        visual = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0, -0.45, self.table_top - 0.02)),
            hx=self.table_half_width,
            hy=0.4,
            hz=0.02,
            cfg=visual,
            color=(0.5, 0.4, 0.3),
        )
        for x in (-self.table_half_width + 0.03, self.table_half_width - 0.03):
            for y in (-0.79, -0.11):
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(x, y, 0.09)),
                    hx=0.015,
                    hy=0.015,
                    hz=0.19,
                    cfg=visual,
                    color=(0.3, 0.3, 0.32),
                )
        builder.add_ground_plane(height=-0.1, cfg=visual)
        if args.base_height > -0.1:
            for x in (-0.65, 0.65):
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(x, -0.45, (args.base_height - 0.1) / 2)),
                    hx=0.09,
                    hy=0.09,
                    hz=(args.base_height + 0.1) / 2,
                    cfg=visual,
                    color=(0.35, 0.35, 0.38),
                )
        builder.color()
        self.model = builder.finalize()
        self.sdf_samples, self.sdf_smoothing = 16, 0.0001
        self.solver = SolverVBD(
            self.model,
            iterations=args.iterations,
            rigid_compliant_alm=True,
            cosserat_self_contact=True,
            cosserat_static_friction=True,
            cosserat_friction_anchor_memory=args.friction_anchor_memory,
            cosserat_sdf_samples=self.sdf_samples,
            cosserat_sdf_smoothing=self.sdf_smoothing,
            cosserat_gradient_mode=args.gradient_mode,
            cosserat_plasticity=args.plasticity,
            cosserat_stiffness=args.cosserat_stiffness,
            rigid_body_contact_buffer_size=args.contact_capacity,
        )
        self.state_0 = self.model.state()
        self.solver.reset(self.state_0, flags=0)
        initial = self.state_0.body_q.numpy()
        initial[self.cable_begin :] = rope_poses
        self.state_0.body_q.assign(initial)
        self.coupling = FrankaCableCoupling(
            self.robot_model,
            self.model,
            self.robot_solver,
            self.solver,
            iterations=args.coupling_iterations,
            relaxation=0.02,
            relaxation_bounds=(0.000001, 1.0),
        )
        self.lengths = wp.array(self.lengths_host, dtype=float)
        self.pairs = wp.array(np.column_stack(np.triu_indices(args.segments, k=2)), dtype=wp.vec2i)
        self.gaps = wp.empty(self.pairs.size, dtype=float)
        self.minimum = wp.array([np.inf], dtype=float)
        self.failures = wp.zeros(1, dtype=int)
        self.maximum = wp.zeros(4, dtype=float)
        self.frame_mismatch = wp.zeros(1, dtype=int)
        self.proxy_maximum = wp.zeros(1, dtype=float)
        self.tool_minimum = wp.array([np.inf] * 4, dtype=float)
        self.finger_indices = wp.array(self.fingers.flatten(), dtype=int)
        self.pad_offsets = wp.array(pad_offsets, dtype=wp.transform)
        self.pad_scales = wp.array(pad_scales, dtype=wp.vec3)
        order = sorted(range(len(contact_bodies)), key=lambda i: int(contact_bodies[i] in self.fingers[1]))
        self.contact_bodies = wp.array([contact_bodies[i] for i in order], dtype=int)
        self.contact_offsets = wp.array([contact_offsets[i] for i in order], dtype=wp.transform)
        self.contact_scales = wp.array([contact_scales[i] for i in order], dtype=wp.vec3)
        self.tool_radius = max(
            np.linalg.norm(np.asarray(offset)[:3]) + np.linalg.norm(scale)
            for offset, scale in zip(contact_offsets, contact_scales, strict=True)
        )
        self.previous = wp.clone(self.state_0.body_q)
        self.wrenches = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)
        self.residual = wp.zeros_like(self.wrenches)
        self.targets = wp.clone(self.state_0.body_q)

    def _solve_ik(self, iterations=16):
        for side in range(2):
            self.positions[side].set_target_position(0, wp.vec3(self.hand_targets[side]))
            self.rotations[side].set_target_rotation(0, wp.vec4(self.hand_rotations[side]))
        if self.ik_graph is None:
            self.ik_solver.step(self.ik_q, self.ik_q, iterations=iterations)
        else:
            wp.capture_launch(self.ik_graph)
        q = self.ik_q.numpy().reshape(-1)
        q = np.clip(q, self.robot_model.joint_limit_lower.numpy(), self.robot_model.joint_limit_upper.numpy())
        q[[7, 8, 16, 17]] = np.repeat(self.opening, 2)
        if iterations == 16:
            previous = self.joint_command.numpy()
            maximum = self.args.joint_command_speed * self.frame_dt
            mask = np.arange(18) % 9 < 7
            q[mask] = previous[mask] + np.clip(q[mask] - previous[mask], -maximum, maximum)
        self.ik_q.assign(q.reshape(1, -1))
        self.robot_control.joint_target_q.assign(q)
        self.joint_command.assign(q)

    def _copy_state(self, destination, source):
        for dst, src in zip(self.coupling.arrays(*destination), self.coupling.arrays(*source), strict=True):
            wp.copy(dst, src)
        wp.copy(destination[1].vbd.cosserat_friction_partners, source[1].vbd.cosserat_friction_partners)
        wp.copy(destination[1].body_f, source[1].body_f)
        wp.copy(destination[0].body_q, source[0].body_q)
        wp.copy(destination[0].body_qd, source[0].body_qd)

    def _begin_arm_frame(self):
        if self.args.arm_mode == "kinematic":
            wp.copy(self.arm_frame_start, self.robot_state.joint_q)
            wp.copy(self.arm_frame_velocity, self.robot_state.joint_qd)
            wp.copy(self.arm_frame_goal, self.joint_command)
            if self.args.finger_mode == "kinematic":
                self.arm_frame_goal.assign(self._kinematic_finger_goals())
            self.arm_counter.zero_()

    def _kinematic_finger_goals(self):
        """Stop prescribed closure at contact, preserving asymmetric jaw positions."""
        goal = self.joint_command.numpy()
        actual = self.robot_state.joint_q.numpy()
        robot = self.robot_state.body_q.numpy()
        _, starts, ends = self._geometry()
        # Match the conservative, smoothed capsule/box clearance used by VBD.
        samples, temperature = self.sdf_samples, self.sdf_smoothing
        points = starts[:, None] + (ends - starts)[:, None] * np.linspace(0, 1, samples + 1)[None, :, None]
        margins = self.model.shape_margin.numpy()
        rope_shapes = np.flatnonzero(self.model.shape_body.numpy() >= self.cable_begin)
        rope_margin = margins[rope_shapes]
        offsets, scales = self.pad_offsets.numpy(), self.pad_scales.numpy()
        forces = np.linalg.norm(self.wrenches.numpy()[self.fingers.flatten(), :3], axis=1)
        limits = np.repeat(self.grip_forces.numpy(), 2)
        for pad, body in enumerate(self.fingers.flatten()):
            if goal[body] >= actual[body]:
                continue
            pose = wp.transform(*robot[body]) * wp.transform(*offsets[pad])
            center = np.asarray(wp.transform_get_translation(pose))
            rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose))).reshape(3, 3)
            distance = np.abs((points - center) @ rotation) - scales[pad]
            values = np.linalg.norm(np.maximum(distance, 0), axis=-1) + np.minimum(distance.max(axis=-1), 0)
            minimum = values.min(axis=1)
            if temperature > 0:
                minimum -= temperature * np.log(np.exp(-(values - minimum[:, None]) / temperature).sum(axis=1))
            gap = (
                minimum - self.radius - rope_margin - margins[self.pad_shapes[pad]] - self.lengths_host / (2 * samples)
            )
            closing = 0.4 * max(0.0, float(gap.min()) - 0.00005)
            if forces[pad] >= limits[pad]:
                closing = 0.0
            goal[body] = max(goal[body], actual[body] - closing)
        return goal

    def _prescribe_arm(self):
        # Advance once outside the coupling iterations and keep interpolation
        # inputs read-only. A replay restores the counter along with the state.
        wp.launch(_advance_arm_counter, 1, inputs=[self.arm_counter])
        wp.launch(
            _sample_arm_frame,
            self.robot_model.joint_coord_count,
            inputs=[
                self.arm_frame_start,
                self.arm_frame_velocity,
                self.arm_frame_goal,
                self.robot_state.joint_q,
                self.robot_state.joint_qd,
                self.robot_model.joint_limit_lower,
                self.robot_model.joint_limit_upper,
                self.dt,
                self.frame_dt,
                self.arm_counter,
            ],
            outputs=[self.robot_prescribed.joint_q, self.robot_prescribed.joint_qd, self.arm_acceleration],
        )
        if self.args.finger_mode == "kinematic":
            wp.launch(
                _sample_finger_frame,
                self.robot_model.joint_coord_count,
                inputs=[self.arm_frame_start, self.arm_frame_goal, self.frame_dt, self.dt, self.arm_counter],
                outputs=[self.robot_prescribed.joint_q, self.robot_prescribed.joint_qd],
            )
            newton.eval_fk(
                self.robot_model,
                self.robot_prescribed.joint_q,
                self.robot_prescribed.joint_qd,
                self.robot_prescribed,
            )
            return self.robot_prescribed
        wp.copy(self.robot_prescribed.body_f, self.robot_state.body_f)
        newton.eval_fk(self.robot_model, self.robot_prescribed.joint_q, self.arm_acceleration, self.arm_accel_state)
        wp.launch(
            _finger_mount_force,
            self.robot_model.joint_dof_count,
            inputs=[
                self.arm_accel_state.body_q,
                self.arm_accel_state.body_qd,
                self.robot_model.body_mass,
                self.robot_model.joint_child,
            ],
            outputs=[self.robot_control.joint_f],
        )
        return self.robot_prescribed

    def _substep(self):
        robot_input = self._prescribe_arm() if self.args.arm_mode == "kinematic" else self.robot_state
        wp.launch(
            _limited_commands,
            self.robot_model.joint_coord_count,
            inputs=[
                self.joint_command,
                self.robot_state.joint_q,
                self.robot_model.joint_target_ke,
                self.grip_forces,
            ],
            outputs=[self.robot_control.joint_target_q],
        )
        wp.copy(self.previous, self.state_0.body_q)
        if self.args.finger_mode == "kinematic":
            # A prescribed robot has no unknown reaction-dependent motion.
            # Apply its current poses once, retaining actual contact wrenches.
            robot, cable = robot_input, self.model.state()
            targets, reactions, residual = self.targets, self.wrenches, self.residual
            reactions.zero_()
            residual.zero_()
            wp.launch(
                _targets,
                self.model.body_count,
                inputs=[robot.body_q, self.state_0.body_q],
                outputs=[targets],
            )
            self.solver.step(
                self.state_0,
                cable,
                None,
                None,
                self.dt,
                kinematic_targets=targets,
                cosserat_contact_wrenches=reactions,
            )
            wp.copy(robot.body_f, reactions, count=self.robot_count)
        else:
            robot, cable, reactions, targets, residual = self.coupling.step(
                robot_input, self.state_0, self.robot_control, self.dt
            )
        if self.args.finger_mode != "kinematic":
            wp.copy(self.wrenches, reactions)
            wp.copy(self.targets, targets)
            wp.copy(self.residual, residual)
        wp.launch(
            _swept_check,
            self.pairs.size,
            inputs=[self.previous, cable.body_q, self.lengths, self.pairs, self.cable_begin, self.radius],
            outputs=[self.gaps, self.minimum, self.failures],
        )
        wp.launch(
            _diagnostics,
            max(self.args.segments, self.robot_count),
            inputs=[cable.body_q, self.lengths, self.wrenches, self.residual, self.cable_begin],
            outputs=[self.maximum, self.frame_mismatch],
        )
        wp.launch(
            _proxy_check,
            self.robot_count,
            inputs=[robot.body_q, cable.body_q, self.tool_radius],
            outputs=[self.proxy_maximum],
        )
        wp.launch(
            _tool_clearances,
            (self.args.segments, self.contact_begin),
            inputs=[
                robot.body_q,
                cable.body_q,
                self.contact_bodies,
                self.contact_offsets,
                self.contact_scales,
                self.lengths,
                self.cable_begin,
                self.radius,
                self.table_top,
            ],
            outputs=[self.tool_minimum],
        )
        wp.launch(
            _pad_pair_clearance,
            (self.contact_begin // 2) ** 2,
            inputs=[robot.body_q, self.contact_bodies, self.contact_offsets, self.contact_scales],
            outputs=[self.tool_minimum],
        )
        self._copy_state((self.robot_state, self.state_0), (robot, cable))

    def _capture(self):
        self._update_grip_forces()
        self._begin_arm_frame()
        saved = self.coupling.snapshot(self.robot_state, self.state_0)
        wp.copy(self.wrenches, self.robot_state.body_f, count=self.robot_count)
        self._begin_arm_frame()
        metric_arrays = (*self._metric_arrays(), self.wrenches, self.targets, self.residual)
        metrics = [wp.clone(array) for array in metric_arrays]
        self._substep()
        self._copy_state((self.robot_state, self.state_0), saved)
        for destination, source in zip(metric_arrays, metrics, strict=True):
            wp.copy(destination, source)
        if self.model.device.is_cuda and not self.args.no_graph:
            with wp.ScopedCapture() as capture:
                self._substep()
            self.graph = capture.graph
            if self.args.finger_mode != "kinematic" and not self.args.no_free_graph and self.coupling.iterations > 1:
                iterations = self.coupling.iterations
                self.coupling.iterations = 1
                try:
                    with wp.ScopedCapture() as free_capture:
                        self._substep()
                    self.free_graph = free_capture.graph
                finally:
                    self.coupling.iterations = iterations
        for destination, source in zip(metric_arrays, metrics, strict=True):
            wp.copy(destination, source)
        wp.copy(self.previous, self.state_0.body_q)
        wp.launch(
            _swept_check,
            self.pairs.size,
            inputs=[self.previous, self.state_0.body_q, self.lengths, self.pairs, self.cable_begin, self.radius],
            outputs=[self.gaps, self.minimum, self.failures],
        )
        wp.launch(
            _tool_clearances,
            (self.args.segments, self.contact_begin),
            inputs=[
                self.robot_state.body_q,
                self.state_0.body_q,
                self.contact_bodies,
                self.contact_offsets,
                self.contact_scales,
                self.lengths,
                self.cable_begin,
                self.radius,
                self.table_top,
            ],
            outputs=[self.tool_minimum],
        )
        wp.launch(
            _pad_pair_clearance,
            (self.contact_begin // 2) ** 2,
            inputs=[self.robot_state.body_q, self.contact_bodies, self.contact_offsets, self.contact_scales],
            outputs=[self.tool_minimum],
        )

    def _metric_arrays(self):
        arrays = (
            self.minimum,
            self.maximum,
            self.failures,
            self.proxy_maximum,
            self.tool_minimum,
            self.frame_mismatch,
            self.robot_gap,
        )
        return (*arrays, self.arm_counter) if self.args.arm_mode == "kinematic" else arrays

    def _check_robot(self, state, minimum):
        self.robot_collision.collide(state, self.robot_contacts)
        contacts = self.robot_contacts
        wp.launch(
            _robot_contact_gap,
            contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                self.robot_model.shape_body,
                state.body_q,
            ],
            outputs=[minimum],
        )

    def _advance_physics(self):
        self._update_grip_forces()
        self._begin_arm_frame()
        free_phase = self.phase in {"settle", "release", "retreat"} or (
            self.phase.startswith(("travel_", "approach_")) and len(self.closing_sides) == 2
        )
        trial = self.free_graph is not None and free_phase and not np.any(self.robot_state.body_f.numpy())
        if trial:
            saved = self.coupling.snapshot(self.robot_state, self.state_0)
            metrics = [wp.clone(array) for array in self._metric_arrays()]
            self.frame_mismatch.zero_()
            for _ in range(self.args.substeps):
                wp.capture_launch(self.free_graph)
            valid = not self.frame_mismatch.numpy()[0] and np.isfinite(self.state_0.body_q.numpy()).all()
            try:
                self.solver.check_cosserat_status()
            except (RuntimeError, ValueError):
                valid = False
            if valid:
                # Zero componentwise residual at every substep is an exact
                # reaction fixed point. Repeating the same deterministic trial
                # cannot change either subsystem or its friction histories.
                self.free_frames += 1
                return
            self._copy_state((self.robot_state, self.state_0), saved)
            for destination, source in zip(self._metric_arrays(), metrics, strict=True):
                wp.copy(destination, source)
            self.replayed_frames += 1
        for _ in range(self.args.substeps):
            if self.graph is None:
                self._substep()
            else:
                wp.capture_launch(self.graph)

    def _update_grip_forces(self):
        """Update persistent graph inputs as the hands change manipulation roles."""
        forces = np.full(2, self.args.grip_force, dtype=np.float32)
        if hasattr(self, "hold_side"):
            forces[self.hold_side] = self.args.support_grip_force
            if self.phase in {
                "close_pull",
                "trial_pull",
                "trial_hold",
                "pull",
                "release_retry",
                "retreat_retry",
                "release_support",
                "retreat_support",
                "travel_support",
                "approach_support",
                "close_support",
            }:
                forces[self.pull_side] = self.args.pull_grip_force
            else:
                forces[self.pull_side] = self.args.support_grip_force
        self.grip_forces.assign(forces)

    def _geometry(self):
        poses = self.state_0.body_q.numpy()[self.cable_begin :]
        starts, ends = capsule_edges(poses, self.lengths_host)
        return poses, starts, ends

    def _tips(self, poses=None):
        if poses is None:
            poses = self.robot_state.body_q.numpy()
        return np.array(
            [
                [
                    wp.transform_point(wp.transform(*poses[b]), wp.vec3(0, 0, getattr(self, "tip_z", 0.04525)))
                    for b in row
                ]
                for row in self.fingers
            ]
        ).mean(axis=1)

    def _set_phase(self, phase, duration, positions=None, opening=None, rotations=None):
        self.phase, self.phase_start, self.phase_duration = phase, self.sim_time, float(duration)
        self.hand_from, self.open_from = self.hand_targets.copy(), self.opening.copy()
        self.hand_to = self.hand_targets.copy() if positions is None else np.asarray(positions).copy()
        self.open_to = self.opening.copy() if opening is None else np.broadcast_to(opening, (2,)).copy()
        self.rotation_from = self.hand_rotations.copy()
        self.phase_rotations = self.hand_rotations.copy() if rotations is None else np.asarray(rotations).copy()
        self.actions.append(
            {
                "time_s": self.sim_time,
                "phase": phase,
                "segments": self.grasp_indices.tolist(),
                "target_positions": self.hand_to.tolist(),
            }
        )
        print(f"t={self.sim_time:.2f}s phase={phase} grasps={self.grasp_indices.tolist()}", flush=True)

    def _approach(self, purpose, sides=(0, 1), *, preserve_grasp=False):
        poses, starts, ends = self._geometry()
        if purpose != "pull" and not preserve_grasp:
            self.grasp_custom[:] = False
            self.grasp_axes[:] = [0.0, 0.0, -1.0]
        if purpose in {"tighten", "spread"} and not preserve_grasp:
            self.grasp_indices = np.array(sorted(self.grasp_indices, key=lambda i: poses[i, 0]))
        positions, rotations, opening = self.hand_targets.copy(), self.hand_rotations.copy(), self.opening.copy()
        for side in sides:
            segment = self.grasp_indices[side]
            positions[side] = self._grasp_target(poses, side)
            tangent = ends[segment] - starts[segment]
            axis = np.asarray(wp.quat_rotate(wp.quat(*self.hand_rotations[side]), wp.vec3(1, 0, 0)))
            if np.dot(tangent[:2], axis[:2]) < 0:
                tangent = -tangent
            rotations[side] = self.grasp_rotations[side] if self.grasp_custom[side] else hand_rotation(tangent)
            opening[side] = (
                OPEN_ENDPOINT_POSITION
                if purpose in {"tighten", "spread"} and not preserve_grasp
                else getattr(self, "grasp_opening", OPEN_FINGER_POSITION)
            )
        self.purpose = purpose
        self.closing_sides = tuple(sides)
        self.approach_waits = 0
        # Change wrist posture outside the rope, then approach along the finger
        # axis. A joint interpolation directly to the grasp can sweep an open
        # pad through another strand even when its final pose is separated.
        for side in sides:
            positions[side] -= 0.06 * self.grasp_axes[side]
            positions[side, 2] = max(self.table_top + 0.07, positions[side, 2])
        self._set_phase("travel_" + purpose, 2.0, positions, opening, rotations)
        self._plan_joint_approach()

    def _grasp_target(self, poses, side):
        if self.grasp_custom[side]:
            segment = self.grasp_indices[side]
            pose = wp.transform(*poses[segment])
            local_z = (self.grasp_fractions[side] - 0.5) * self.lengths_host[segment]
            return np.asarray(wp.transform_point(pose, wp.vec3(0, 0, local_z))) + self.grasp_offsets[side]
        point = poses[self.grasp_indices[side], :3].copy()
        # Approach a floor-supported strand at the pad bottom; above the floor,
        # center the strand in the pads so a loaded pull cannot peel it out.
        offset = max(
            0.001,
            self.table_top
            + fingertip_geometry(getattr(self.args, "fingertips", "stock"))[1][0][1][2]
            + GRASP_FLOOR_MARGIN
            - point[2],
        )
        point[2] += offset
        return point

    def _plan_joint_approach(self):
        # A distant grasp can trap warm-started Cartesian IK in a local minimum.
        # Check both the current posture and a neutral seed before moving; only
        # free hands follow the resulting joint path. A loaded hand stays under
        # Cartesian control throughout the other hand's approach.
        command = self.joint_command.numpy()
        approach_start = command.copy()
        actual = self.robot_state.joint_q.numpy()
        for side in self.closing_sides:
            indices = slice(9 * side, 9 * side + 9)
            approach_start[indices] = actual[indices]
        positions, rotations, opening = self.hand_targets.copy(), self.hand_rotations.copy(), self.opening.copy()
        self.hand_targets, self.hand_rotations, self.opening = (
            self.hand_to.copy(),
            self.phase_rotations.copy(),
            self.open_to.copy(),
        )
        goal, errors = command.copy(), np.full(2, np.inf)
        selected_rotation = self.hand_rotations.copy()
        best_cost = np.inf
        try:
            # An end can fold back alongside its incoming strand. Aligned,
            # open fingers then hit that strand even with a reachable TCP.
            # Prefer alignment, then try oblique end grasps. Check the whole
            # descent against the actual rope before accepting any posture.
            yaw_options = [np.zeros(2)]
            if self.purpose in {"tighten", "spread"} and not any(
                self.grasp_custom[side] for side in self.closing_sides
            ):
                for side in self.closing_sides:
                    for angle in (np.pi / 4, -np.pi / 4):
                        yaw = np.zeros(2)
                        yaw[side] = angle
                        yaw_options.append(yaw)
                if len(self.closing_sides) == 2:
                    yaw_options.extend((np.full(2, np.pi / 4), np.full(2, -np.pi / 4)))
            for yaw in yaw_options:
                for mask in range(1 << len(self.closing_sides)):
                    self.hand_rotations = self.phase_rotations.copy()
                    for bit, side in enumerate(self.closing_sides):
                        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw[side])) * wp.quat(
                            *self.hand_rotations[side]
                        )
                        # A local-Z half turn preserves the approach axis and
                        # the parallel-jaw grip line, including oblique poses.
                        if mask & (1 << bit):
                            rotation = rotation * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), np.pi)
                        self.hand_rotations[side] = np.asarray(rotation)
                    for neutral, elbow in (
                        (False, None),
                        (True, None),
                        (True, -0.75),
                        (True, 0.75),
                        (True, -1.5),
                        (True, 1.5),
                    ):
                        seed = command.copy()
                        if neutral:
                            for side in self.closing_sides:
                                seed[9 * side : 9 * side + 9] = LOWER_Q
                                if elbow is not None:
                                    seed[9 * side + 2] = elbow
                        self.ik_q.assign(seed.reshape(1, -1))
                        for side in range(2):
                            self.positions[side].set_target_position(0, wp.vec3(self.hand_targets[side]))
                            self.rotations[side].set_target_rotation(0, wp.vec4(self.hand_rotations[side]))
                        self.ik_solver.step(self.ik_q, self.ik_q, iterations=100)
                        q = np.clip(
                            self.ik_q.numpy().ravel(),
                            self.robot_model.joint_limit_lower.numpy(),
                            self.robot_model.joint_limit_upper.numpy(),
                        )
                        state = self.robot_model.state()
                        newton.eval_fk(self.robot_model, wp.array(q, dtype=float), self.robot_model.joint_qd, state)
                        error = np.linalg.norm(self._tips(state.body_q.numpy()) - self.hand_targets, axis=1)
                        errors = np.minimum(errors, error)
                        if max(error[list(self.closing_sides)]) > 0.002:
                            continue
                        candidate = command.copy()
                        for side in self.closing_sides:
                            candidate[9 * side : 9 * side + 7] = q[9 * side : 9 * side + 7]
                            candidate[9 * side + 7 : 9 * side + 9] = self.open_to[side]
                        cost = max(
                            np.max(np.abs(candidate[9 * side : 9 * side + 7] - approach_start[9 * side : 9 * side + 7]))
                            for side in self.closing_sides
                        )
                        if (
                            cost < best_cost
                            and self._robot_path_clear(approach_start, candidate)
                            and self._descent_path_clear(candidate)
                        ):
                            goal, best_cost = candidate, cost
                            selected_rotation = self.hand_rotations.copy()
                if np.isfinite(best_cost):
                    break
            if not np.isfinite(best_cost):
                detail = getattr(self, "descent_rejection", None)
                raise AssertionError(f"No separated, reachable IK approach: TCP errors {errors} m; {detail}.")
            self.approach_q_from, self.approach_q_to = approach_start, goal
            self.phase_rotations = selected_rotation
            # Quintic interpolation has peak derivative 1.875. Give the joint
            # move enough time for the configured rate without clipping it.
            self.phase_duration = float(max(self.phase_duration, 1.875 * best_cost / self.args.joint_command_speed))
        finally:
            self.hand_targets, self.hand_rotations, self.opening = positions, rotations, opening
            self.ik_q.assign(command.reshape(1, -1))
            for side in range(2):
                self.positions[side].set_target_position(0, wp.vec3(self.hand_targets[side]))
                self.rotations[side].set_target_rotation(0, wp.vec4(self.hand_rotations[side]))

    def _descent_path_clear(self, start):
        """Check the whole straight approach while holding the other robot fixed.

        A collision-free hover does not imply a collision-free grasp. The
        redundant arm posture chosen outside the rope must also permit approach.
        These sampled FK checks do not move either physical subsystem.
        """
        poses, _, _ = self._geometry()
        high, low = self.hand_targets.copy(), self.hand_targets.copy()
        for side in self.closing_sides:
            low[side] = self._grasp_target(poses, side)
        state = self.robot_model.state()
        actual = self.robot_state.joint_q.numpy()
        minimum = wp.array([np.inf, np.inf], dtype=float)
        saved = self.ik_q.numpy()
        robot_margin = 0.005 if self.args.finger_mode == "kinematic" else 0.01
        self.ik_q.assign(start.reshape(1, -1))
        self.descent_rejection = None
        try:
            for fraction in np.linspace(0, 1, 9):
                target = high + fraction * (low - high)
                for side in range(2):
                    self.positions[side].set_target_position(0, wp.vec3(target[side]))
                self.ik_solver.step(self.ik_q, self.ik_q, iterations=50)
                candidate = np.clip(
                    self.ik_q.numpy().ravel(),
                    self.robot_model.joint_limit_lower.numpy(),
                    self.robot_model.joint_limit_upper.numpy(),
                )
                q = actual.copy()
                for side in self.closing_sides:
                    q[9 * side : 9 * side + 7] = candidate[9 * side : 9 * side + 7]
                    q[9 * side + 7 : 9 * side + 9] = self.open_to[side]
                newton.eval_fk(self.robot_model, wp.array(q, dtype=float), self.robot_model.joint_qd, state)
                error = np.linalg.norm(self._tips(state.body_q.numpy()) - target, axis=1)
                if max(error[list(self.closing_sides)]) > 0.002:
                    self.descent_rejection = f"descent {fraction:.3f}: TCP errors {error} m"
                    return False
                self._check_robot(state, minimum)
                # The strand can settle a few millimeters during the hover.
                # Retain room for refreshing the grasp before descent.
                clearance = minimum.numpy()
                if clearance[0] < 0.0001 or clearance[1] < robot_margin:
                    self.descent_rejection = f"descent {fraction:.3f}: robot gaps {clearance} m"
                    return False
                if not self._open_pads_clear(state):
                    self.descent_rejection = f"descent {fraction:.3f}: open pad/rope gap {self.open_pad_gap:.6f} m"
                    return False
            return True
        finally:
            self.ik_q.assign(saved)
            for side in range(2):
                self.positions[side].set_target_position(0, wp.vec3(high[side]))

    def _open_pads_clear(self, state):
        """Keep free fingers clear of every strand during a planned descent."""
        bodies = getattr(self, "contact_bodies", self.finger_indices)
        offsets = getattr(self, "contact_offsets", self.pad_offsets)
        scales = getattr(self, "contact_scales", self.pad_scales)
        half = bodies.size // 2
        pads = [half * side + finger for side in self.closing_sides for finger in range(half)]
        minimum = wp.array([np.inf] * 4, dtype=float)
        wp.launch(
            _tool_clearances,
            (self.args.segments, len(pads)),
            inputs=[
                state.body_q,
                self.state_0.body_q,
                wp.array(bodies.numpy()[pads], dtype=int),
                wp.array(offsets.numpy()[pads], dtype=wp.transform),
                wp.array(scales.numpy()[pads], dtype=wp.vec3),
                self.lengths,
                self.cable_begin,
                self.radius,
                self.table_top,
            ],
            outputs=[minimum],
        )
        # Leave space for contact sampling inflation and PD tracking error.
        # The loaded other hand is deliberately excluded from this check.
        self.open_pad_gap = float(minimum.numpy()[0])
        return self.open_pad_gap > 0.002

    def _robot_path_clear(self, start, end):
        """Reject robot collisions and free-finger rope sweeps before a joint move."""
        state = self.robot_model.state()
        actual = self.robot_state.joint_q.numpy()
        minimum = wp.array([np.inf], dtype=float)
        for fraction in np.linspace(0, 1, 17):
            q = actual.copy()
            for side in self.closing_sides:
                indices = slice(9 * side, 9 * side + 9)
                q[indices] = (1 - fraction) * start[indices] + fraction * end[indices]
            newton.eval_fk(self.robot_model, wp.array(q, dtype=float), self.robot_model.joint_qd, state)
            self._check_robot(state, minimum)
            if minimum.numpy()[0] < 0.002:
                return False
            if not self._open_pads_clear(state):
                return False
        return True

    def _closed_grasp_clear(self):
        """Recheck hypothetical closure after settling during the approach."""
        _, starts, ends = self._geometry()
        samples = starts[:, None, :] + (ends - starts)[:, None, :] * np.linspace(0, 1, 65)[None, :, None]
        q = self.robot_state.joint_q.numpy()
        for side in self.closing_sides:
            q[9 * side + 7 : 9 * side + 9] = self.args.closed_finger_position
        state = self.robot_model.state()
        newton.eval_fk(self.robot_model, wp.array(q, dtype=float), self.robot_model.joint_qd, state)
        poses = state.body_q.numpy()
        offsets = getattr(self, "contact_offsets", self.pad_offsets).numpy()
        scales = getattr(self, "contact_scales", self.pad_scales).numpy()
        bodies = getattr(self, "contact_bodies", self.finger_indices).numpy()
        half = len(bodies) // 2
        for side in self.closing_sides:
            selected = int(self.grasp_indices[side])
            unrelated = np.abs(np.arange(self.args.segments) - selected) > 1
            for finger in range(half):
                pad = half * side + finger
                body = bodies[pad]
                pose = wp.transform_multiply(wp.transform(*poses[body]), wp.transform(*offsets[pad]))
                center = np.asarray(wp.transform_get_translation(pose))
                rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose))).reshape(3, 3)
                d = np.abs((samples - center) @ rotation) - scales[pad]
                sdf = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)
                gaps = sdf.min(axis=-1) - self.radius - self.lengths_host / 128
                floor = center[2] - np.abs(rotation[2]) @ scales[pad] - self.table_top
                if floor < 0.0001 or (finger < 2 and gaps[selected] > 0.0003) or gaps[unrelated].min() <= 0.002:
                    return False
        return True

    def _plan_loosen(self, crossing, poses):
        # First lift the overpass while holding a free-end standing section.
        # A dense underpass cannot be reached from above before this lift.
        direction = 1 if self.args.pull_end == "first" else -1
        self.pull_index = int(np.clip(crossing["under"] + 3 * direction, 1, self.args.segments - 2))
        self.pull_direction = poses[self.pull_index, :3] - np.r_[crossing["xy"], poses[self.pull_index, 2]]
        self.pull_direction[2] = 0
        self.pull_direction /= max(float(np.linalg.norm(self.pull_direction)), 1e-12)
        if not getattr(self.args, "pretension", True):
            self._approach_loose_support(crossing, poses)
            return
        direction = 1 if crossing["over"] > crossing["under"] else -1
        self.hold_index = crossing["over"]
        while 1 < self.hold_index < self.args.segments - 2:
            if np.linalg.norm(poses[self.hold_index, :2] - poses[self.pull_index, :2]) >= 0.18:
                break
            self.hold_index += direction
        # A pull can point toward the opposite workspace without changing
        # which arm can reach its initial grasp. Assign arms by grasp location.
        self.hold_side = int(poses[self.hold_index, 0] >= poses[self.pull_index, 0])
        self.pull_side = 1 - self.hold_side
        self.grasp_indices[self.hold_side] = self.hold_index
        self.grasp_indices[self.pull_side] = 2 if self.pull_side else self.args.segments - 3
        self._approach("loosen")

    def _approach_loose_support(self, crossing, poses):
        """Lift an isolated nearby overpass while leaving the other end free."""
        _, starts, ends = self._geometry()
        direction = 1 if crossing["over"] > crossing["under"] else -1
        depth = fingertip_geometry(self.args.fingertips)[1][0][1][2]
        errors = []
        for offset_index in range(8):
            segment = crossing["over"] + direction * offset_index
            if not 1 <= segment < self.args.segments - 1:
                break
            options = stock_grasp_options(
                starts,
                ends,
                self.lengths_host,
                segment,
                self.radius,
                self.table_top,
                closed_position=self.args.closed_finger_position,
                fingertips=self.args.fingertips,
                axes=[[0.0, 0.0, -1.0]],
            )
            # A nearby upper strand may already be high enough for a seated
            # grasp. Do not lift the knot from a distal pad-corner pinch.
            options = [option for option in options if np.linalg.norm(option[2]) <= depth - self.radius]
            for _, fraction, offset, rotation, axis in options[:3]:
                self.hold_index = segment
                self.hold_side = int(poses[segment, 0] >= poses[self.pull_index, 0])
                self.pull_side = 1 - self.hold_side
                self.grasp_indices[self.hold_side] = segment
                self.grasp_indices[self.pull_side] = 2 if self.pull_side else self.args.segments - 3
                self.grasp_custom[:] = False
                self.grasp_custom[self.hold_side] = True
                self.grasp_fractions[self.hold_side] = fraction
                self.grasp_offsets[self.hold_side], self.grasp_axes[self.hold_side] = offset, axis
                self.grasp_rotations[self.hold_side] = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.ravel())))
                try:
                    self._approach("loosen", (self.hold_side,), preserve_grasp=True)
                    return
                except AssertionError as error:
                    errors.append(str(error))
        raise AssertionError(f"No seated nearby loose-knot support grasp passed robot/path preflight: {errors}")

    def _begin_lift(self, poses):
        lo, hi = sorted((self.hold_index, self.pull_index))
        arc = float(self.lengths_host[lo + 1 : hi].sum() + 0.5 * (self.lengths_host[lo] + self.lengths_host[hi]))
        direction = self.hand_targets[self.hold_side, :2] - poses[self.pull_index, :2]
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        # A small lift leaves the knot on the floor. Bring the standing grip
        # inward and above its available material arc to lift the core, leaving
        # room for side grasps without stretching that arc to command the lift.
        # A nearly central, high target can exceed the standing arm's reach.
        # Moving support outward reduces the required height for the same
        # working clearance above the core. Keep the available arc unchanged
        # and accept a target only after checking the whole robot path.
        # Material length is an upper bound, not a required lift height. Loose
        # knots can have long intervening arcs whose near-taut targets exceed
        # the workspace. Search shorter lifts after the original candidates.
        errors = []
        for height_limit in (np.inf, 0.30, 0.20, 0.10):
            for offset in (0.08, 0.12, 0.16, 0.20):
                if offset >= 0.95 * arc:
                    continue
                height = np.sqrt((0.95 * arc) ** 2 - offset**2)
                if np.isfinite(height_limit) and height <= height_limit:
                    continue
                target = self.hand_targets.copy()
                target[self.hold_side, :2] = poses[self.pull_index, :2] + offset * direction
                target[self.hold_side, 2] = self.table_top + 0.10 + min(height, height_limit)
                if self._pull_path_clear(target):
                    self.lift_held_sides = tuple(getattr(self, "closing_sides", (0, 1)))
                    self._set_phase("lift_hold", 2.0, target)
                    return
                errors.append(self.pull_rejection)
        raise AssertionError(f"The core lift has no reachable, separated robot path: {errors}.")

    def _approach_extraction(self, *, refresh_material=True):
        poses, starts, ends = self._geometry()
        if len(knot_crossings(*centerline_edges(starts, ends))) < 3:
            # Match the post-pull policy: fewer than three core crossings
            # triggers endpoint straightening, not another core extraction.
            # The usual final validation still requires no crossings at all.
            self._release_to_tail()
            return
        # Lifting and releasing an end changes the projected crossing location.
        # Refresh the material target after those actions; the pre-lift index
        # can now lie on a crowded overpass rather than the intended pull leg.
        crossing = self._pull_crossing(starts, ends)
        material_direction = 1 if self.args.pull_end == "first" else -1
        if refresh_material:
            self.grasp_retries = 0
            self.rejected_grasps = []
            self.pull_index = int(np.clip(crossing["under"] + 3 * material_direction, 1, self.args.segments - 2))
        self.grasp_indices[self.pull_side] = self.pull_index
        direction = poses[self.pull_index, :2] - crossing["xy"]
        # BRUCE includes lift in its extraction direction. Keep that component
        # configurable: lifting against a distant standing grip can compact
        # this knot rather than hold its overpass fixed.
        self.pull_direction = np.r_[direction, self.args.pull_lift]
        self.pull_direction /= max(float(np.linalg.norm(self.pull_direction)), 1e-12)
        side = self.pull_side
        errors = []
        diagonals = np.asarray(
            [[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) >= 2],
            dtype=float,
        )
        diagonals /= np.linalg.norm(diagonals, axis=1)[:, None]
        for axes in (None, diagonals):
            # Cardinal approaches can miss a diagonal opening between twisted
            # branches. Search oblique approaches only when simpler grasps
            # fail isolation or robot reach, with the same clearance checks.
            options = stock_grasp_options(
                starts,
                ends,
                self.lengths_host,
                self.pull_index,
                self.radius,
                self.table_top,
                closed_position=self.args.closed_finger_position,
                fingertips=getattr(self.args, "fingertips", "stock"),
                axes=axes,
            )
            # A distal-corner grasp can carry force at rest and peel out during
            # extraction. Keep the full cross-section within the pad's extent.
            depth = fingertip_geometry(getattr(self.args, "fingertips", "stock"))[1][0][1][2]
            options = [option for option in options if np.linalg.norm(option[2]) <= depth - self.radius]
            for _, fraction, offset, rotation, axis in options[:8]:
                if any(
                    abs(fraction - rejected["fraction"]) < 0.11
                    and np.linalg.norm(offset - rejected["offset"]) < 0.0031
                    and np.dot(axis, rejected["axis"]) > 0.95
                    for rejected in getattr(self, "rejected_grasps", [])
                ):
                    continue
                self.grasp_custom[side] = True
                self.grasp_fractions[side], self.grasp_offsets[side], self.grasp_axes[side] = fraction, offset, axis
                self.grasp_rotations[side] = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.ravel())))
                try:
                    self._approach("pull", (side,))
                    return
                except AssertionError as error:
                    errors.append(str(error))
        if not errors:
            raise AssertionError("No fully seated, isolated fingertip extraction grasp exists in the sampled poses.")
        raise AssertionError(f"Isolated fingertip grasp options failed robot/path preflight: {errors}")

    def _approach_ends(self, sides=(0, 1), *, purpose="spread"):
        poses, starts, ends = self._geometry()
        # A released tip can lie against the core while its outgoing tail
        # remains accessible. Search inward over at most one third of the
        # material length, capped at twenty capsules. A projected crossing
        # alone cannot decide grasp accessibility. Closed-pad isolation is
        # required here and actual
        # single-strand contacts are checked before spreading.
        tail_count = min(20, self.args.segments // 3)
        tails = (range(tail_count), range(self.args.segments - 1, self.args.segments - 1 - tail_count, -1))
        end_order = np.argsort(poses[[0, self.args.segments - 1], 0])
        options = {}
        for side in sides:
            tail = tails[end_order[side]]
            for segment in tail:
                choices = stock_grasp_options(
                    starts,
                    ends,
                    self.lengths_host,
                    segment,
                    self.radius,
                    self.table_top,
                    closed_position=self.args.closed_finger_position,
                    fingertips=getattr(self.args, "fingertips", "stock"),
                    axes=[[0, 0, -1]],
                )
                if choices:
                    options.setdefault(side, []).extend((segment, choice) for choice in choices[:2])
                    if len(options[side]) >= 6:
                        break
            if side not in options:
                raise AssertionError("No isolated downward fingertip grasp exists on both free tails.")
        errors = []
        # Isolation alone does not imply reachable descent. Retain candidates
        # at several material locations so an obstructed tip does not hide a
        # reachable grasp slightly farther along the same tail. Limit the
        # two-hand combinations instead of forming their Cartesian product.
        pairs = [(0, 0)]
        for choice in range(1, max(len(options[side]) for side in sides)):
            pairs.extend(((choice, 0), (0, choice), (choice, choice)))
        tried = set()
        for pair in pairs:
            selection = tuple(min(pair[side], len(options[side]) - 1) for side in sides)
            if selection in tried:
                continue
            tried.add(selection)
            for side in sides:
                segment, option = options[side][min(pair[side], len(options[side]) - 1)]
                _, fraction, offset, rotation, axis = option
                self.grasp_indices[side] = segment
                self.grasp_custom[side] = True
                self.grasp_fractions[side], self.grasp_offsets[side], self.grasp_axes[side] = fraction, offset, axis
                self.grasp_rotations[side] = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.ravel())))
            try:
                self._approach(purpose, sides, preserve_grasp=True)
                return
            except AssertionError as error:
                errors.append(str(error))
        raise AssertionError(f"Isolated end-grasp candidates failed robot/path preflight: {errors}")

    def _release_to_tail(self):
        # Retain standing-section support until the extraction hand has
        # actually secured its free tail. Dropping both grips here creates
        # additional folds before endpoint straightening can begin.
        opening = self.opening.copy()
        opening[self.pull_side] = OPEN_ENDPOINT_POSITION
        self._set_phase("release_to_tail", 0.6, opening=opening)

    def _finish_pull(self):
        """Retain the pulled strand while moving a distant support onto its overpass."""
        if getattr(self.args, "refine_support", False) and self.pull_count < self.args.max_pulls:
            _, starts, ends = self._geometry()
            direction = int(np.sign(self.hold_index - self.pull_index))
            overpasses = [
                c["over"]
                for c in knot_crossings(*centerline_edges(starts, ends))
                if 2 <= direction * (c["over"] - self.pull_index) < abs(self.hold_index - self.pull_index) - 1
            ]
            if overpasses and abs(self.hold_index - self.pull_index) >= 6:
                self._verify_extraction_grasp()
                self.support_start_index = min(overpasses, key=lambda i: abs(i - self.pull_index))
                self.support_limit_index = self.hold_index
                opening = self.opening.copy()
                opening[self.hold_side] = OPEN_ENDPOINT_POSITION
                self._set_phase("release_support", 0.6, opening=opening)
                return
        self._release_to_tail()

    def _stop_loaded_pull(self):
        """Stop extraction before a jam stretches apart the capsule anchors."""
        row = self.history[-1]
        if row["max_joint_gap_m"] <= 0.7 * self.radius and max(row["gripper_tension_N"]) <= 0.8:
            return False
        self.actions.append(
            {
                "time_s": self.sim_time,
                "event": "pull_stopped_for_load",
                "anchor_gap_m": row["max_joint_gap_m"],
                "tension_N": row["gripper_tension_N"],
            }
        )
        self._finish_pull()
        return True

    def _approach_support(self):
        """Search near the actual overpass, including opposed wrist approaches."""
        _, starts, ends = self._geometry()
        side = self.hold_side
        direction = int(np.sign(self.support_limit_index - self.support_start_index))
        errors = []
        depth = fingertip_geometry(self.args.fingertips)[1][0][1][2]
        for segment in range(self.support_start_index, self.support_limit_index - direction, direction):
            for axes in ([-self.grasp_axes[self.pull_side]], None):
                options = stock_grasp_options(
                    starts,
                    ends,
                    self.lengths_host,
                    segment,
                    self.radius,
                    self.table_top,
                    closed_position=self.args.closed_finger_position,
                    fingertips=self.args.fingertips,
                    axes=axes,
                )
                options = [option for option in options if np.linalg.norm(option[2]) <= depth - self.radius]
                for _, fraction, offset, rotation, axis in options[:3]:
                    self.grasp_indices[side] = segment
                    self.grasp_custom[side] = True
                    self.grasp_fractions[side], self.grasp_offsets[side], self.grasp_axes[side] = fraction, offset, axis
                    self.grasp_rotations[side] = np.asarray(wp.quat_from_matrix(wp.mat33(*rotation.ravel())))
                    try:
                        self._approach("support", (side,), preserve_grasp=True)
                        self.hold_index = segment
                        return
                    except AssertionError as error:
                        errors.append(str(error))
        raise AssertionError(f"No closer isolated overpass support is reachable: {errors}")

    def _pull_crossing(self, starts, ends):
        continuous = centerline_edges(starts, ends)
        crossings = knot_crossings(*continuous)
        # Very local projected curls leave too little intervening rope for two
        # finger pads and an extraction stroke. Hold the nonlocal upper branch
        # on its standing section, rather than pinching the packed crossing.
        material_direction = 1 if self.args.pull_end == "first" else -1
        candidates = [
            c
            for c in crossings
            if abs(c["under"] - c["over"]) >= 4 and abs(c["under"] + 3 * material_direction - c["over"]) >= 3
        ]
        if not candidates:
            raise AssertionError("No crossing offers enough material separation for the gripper pads.")
        return min(candidates, key=lambda c: c["under"]) if self.args.pull_end == "first" else candidates[0]

    def _begin_pull(self):
        self.trial_verified = False
        try:
            self._verify_extraction_grasp()
        except AssertionError as error:
            if self._retry_grasp(str(error)):
                return
            raise
        target = self.hand_targets.copy()
        arc = self._grasp_arc_length()
        difference = target[self.pull_side] - target[self.hold_side]
        projection = float(np.dot(difference, self.pull_direction))
        remaining = (0.9 * arc) ** 2 - float(np.dot(difference, difference))
        maximum = max(0.0, -projection + np.sqrt(max(0.0, projection**2 + remaining)))
        if maximum < 0.005:
            raise AssertionError("The selected strands have no available arc length for an extraction pull.")
        distance = min(self.args.pull_distance, maximum)
        while distance >= 0.005:
            candidate = target.copy()
            candidate[self.pull_side] += distance * self.pull_direction
            if self._pull_path_clear(candidate):
                target = candidate
                break
            distance *= 0.7
        else:
            raise AssertionError(
                f"No reachable, separated extraction target offers a 5 mm pull: {self.pull_rejection}."
            )
        self.full_pull_target = target.copy()
        self.trial_start_tips = self._tips()
        self.trial_start_material = self._selected_material_points()
        self.trial_distance = min(self.args.trial_pull_distance, distance)
        trial_target = self.hand_targets.copy()
        trial_target[self.pull_side] += self.trial_distance * self.pull_direction
        self._set_phase("trial_pull", 0.7, trial_target)

    def _selected_material_points(self):
        _, starts, ends = self._geometry()
        indices = self.grasp_indices
        return starts[indices] + self.grasp_fractions[:, None] * (ends[indices] - starts[indices])

    def _grasp_arc_length(self):
        """Rest material length between the chosen fractional grasp locations."""
        offsets = np.r_[0.0, np.cumsum(self.lengths_host)]
        locations = offsets[self.grasp_indices] + self.lengths_host[self.grasp_indices] * self.grasp_fractions
        return float(abs(locations[0] - locations[1]))

    def _verify_trial_pull(self):
        """Require actual robot travel and material following before the full stroke."""
        self._verify_extraction_grasp()
        side = self.pull_side
        tcp_motion = self._tips()[side] - self.trial_start_tips[side]
        material_motion = self._selected_material_points()[side] - self.trial_start_material[side]
        travel = float(np.dot(tcp_motion, self.pull_direction))
        following = float(np.dot(material_motion, self.pull_direction))
        slip = float(np.linalg.norm(material_motion - tcp_motion))
        if travel < 0.7 * self.trial_distance or following < 0.5 * travel or slip > max(0.003, 0.3 * travel):
            raise AssertionError(
                f"Trial pull failed: TCP travel {travel:.6f} m, material following {following:.6f} m, slip {slip:.6f} m."
            )
        return {"travel_m": travel, "material_travel_m": following, "slip_m": slip}

    def _retry_grasp(self, reason):
        """Release and retreat the extraction hand while retaining standing support."""
        if self.grasp_retries >= self.args.max_grasp_retries:
            return False
        contacts = self._finger_contact_segments(inner_only=True)[self.hold_side]
        selected = int(self.grasp_indices[self.hold_side])
        if any(not segments or any(abs(i - selected) > 1 for i in segments) for segments in contacts):
            return False
        self.grasp_retries += 1
        self.rejected_grasps.append(
            {
                "fraction": float(self.grasp_fractions[self.pull_side]),
                "offset": self.grasp_offsets[self.pull_side].tolist(),
                "axis": self.grasp_axes[self.pull_side].tolist(),
            }
        )
        self.actions.append(
            {"time_s": self.sim_time, "event": "grasp_retry", "attempt": self.grasp_retries, "reason": reason}
        )
        print(f"t={self.sim_time:.2f}s release/regrasp: {reason}", flush=True)
        opening = self.opening.copy()
        opening[self.pull_side] = getattr(self, "grasp_opening", OPEN_ENDPOINT_POSITION)
        self._set_phase("release_retry", 0.6, opening=opening)
        return True

    def _finger_contact_segments(self, *, inner_only=False):
        """Read active contacts, optionally restricted to opposing pinch faces."""
        begin = getattr(self, "contact_begin", 4)
        rows = self.args.segments + begin + 1
        partners = self.state_0.vbd.cosserat_friction_partners.numpy().reshape(rows, -1)[begin:-1]
        normal = self.state_0.vbd.cosserat_friction_normal.numpy().reshape(rows, -1, 3)[begin:-1]
        active = np.linalg.norm(normal, axis=2) > 0.05
        alignments = None
        if inner_only:
            poses = self.state_0.body_q.numpy()
            tips = self._tips(poses)
            offsets = self.pad_offsets.numpy()
            alignments = []
            for side in range(2):
                for finger, body in enumerate(self.fingers[side]):
                    pose = wp.transform(*poses[body])
                    center = np.asarray(wp.transform_point(pose, wp.vec3(offsets[2 * side + finger, :3])))
                    inner = tips[side] - center
                    inner /= np.linalg.norm(inner)
                    local = np.asarray(wp.transform_vector(wp.transform_inverse(pose), wp.vec3(inner)))
                    # Pair normals point from the capsule toward the lower-
                    # indexed pad. Side/corner contact is not an opposing pinch.
                    alignment = -np.sum(normal * local, axis=2) / np.maximum(np.linalg.norm(normal, axis=2), 1e-8)
                    alignments.append(alignment > 0.5)
        return [
            [
                np.flatnonzero(
                    np.any(
                        (partners == 2 * side + finger)
                        & active
                        & (alignments[2 * side + finger] if inner_only else True),
                        axis=1,
                    )
                ).tolist()
                for finger in range(2)
            ]
            for side in range(2)
        ]

    def _verify_extraction_grasp(self, *, sides=(0, 1)):
        contacts = self._finger_contact_segments(inner_only=True)
        for side in sides:
            selected = int(self.grasp_indices[side])
            for segments in contacts[side]:
                if not segments or any(abs(segment - selected) > 1 for segment in segments):
                    raise AssertionError(
                        f"Extraction needs a single-strand grasp: arm {side}, selected segment {selected}, "
                        f"active material segments per finger {contacts[side]}."
                    )
        accessories = self._accessory_contact_segments()
        for side in sides:
            segments = accessories[side]
            if any(abs(segment - int(self.grasp_indices[side])) > 1 for segment in segments):
                raise AssertionError(
                    f"Finger shaft/backing contacts an unrelated strand: arm {side}, segments {segments}."
                )

    def _accessory_contact_segments(self):
        begin = getattr(self, "contact_begin", 4)
        if begin == 4:
            return [[], []]
        rows = self.args.segments + begin + 1
        partners = self.state_0.vbd.cosserat_friction_partners.numpy().reshape(rows, -1)[begin:-1]
        normal = self.state_0.vbd.cosserat_friction_normal.numpy().reshape(rows, -1, 3)[begin:-1]
        active = np.linalg.norm(normal, axis=2) > 0.05
        return [
            np.flatnonzero(
                np.any(
                    active
                    & np.isin(partners, [4 + i for i, owner in enumerate(self.accessory_sides) if owner == side]),
                    axis=1,
                )
            ).tolist()
            for side in range(2)
        ]

    def _pull_pose_clear(self, target):
        """Check extraction reach without moving either physical subsystem."""
        return self._pull_path_clear(target, samples=1)

    def _pull_path_clear(self, target, *, samples=17):
        """Reject collisions along extraction, including paths with a clear endpoint."""
        saved = self.ik_q.numpy()
        state = self.robot_model.state()
        minimum = wp.array([np.inf, np.inf], dtype=float)
        self.pull_rejection = None
        robot_margin = 0.005 if self.args.finger_mode == "kinematic" else 0.01
        try:
            fractions = (1.0,) if samples == 1 else np.linspace(0, 1, samples)
            for fraction in fractions:
                point = self.hand_targets + fraction * (target - self.hand_targets)
                for side in range(2):
                    self.positions[side].set_target_position(0, wp.vec3(point[side]))
                    self.rotations[side].set_target_rotation(0, wp.vec4(self.hand_rotations[side]))
                self.ik_solver.step(self.ik_q, self.ik_q, iterations=100 if samples == 1 else 50)
                q = self.ik_q.numpy().reshape(-1)
                q = np.clip(q, self.robot_model.joint_limit_lower.numpy(), self.robot_model.joint_limit_upper.numpy())
                q[[7, 8, 16, 17]] = self.robot_state.joint_q.numpy()[[7, 8, 16, 17]]
                newton.eval_fk(self.robot_model, wp.array(q, dtype=float), self.robot_model.joint_qd, state)
                error = np.linalg.norm(self._tips(state.body_q.numpy()) - point, axis=1)
                if np.max(error) > 0.002:
                    self.pull_rejection = f"path {fraction:.3f}: TCP errors {error} m"
                    return False
                self._check_robot(state, minimum)
                clearance = minimum.numpy()
                if clearance[0] <= 0.0001 or (samples > 1 and clearance[1] < robot_margin):
                    self.pull_rejection = f"path {fraction:.3f}: robot gaps {clearance} m"
                    return False
            return True
        finally:
            self.ik_q.assign(saved)
            for side in range(2):
                self.positions[side].set_target_position(0, wp.vec3(self.hand_targets[side]))
                self.rotations[side].set_target_rotation(0, wp.vec4(self.hand_rotations[side]))

    def _next_phase(self):
        poses, starts, ends = self._geometry()
        continuous_starts, continuous_ends = centerline_edges(starts, ends)
        phase = self.phase
        if phase == "settle":
            if self.args.pretension:
                self._approach("tighten")
            else:
                self._verify_loose()
                self._plan_loosen(self._pull_crossing(starts, ends), poses)
        elif phase.startswith(("travel_", "approach_")):
            error = np.linalg.norm(self._tips() - self.hand_targets, axis=1)
            if max(error[list(self.closing_sides)]) > 0.002:
                if self.approach_waits >= 4:
                    raise AssertionError(f"IK/PD did not reach the grasp target: TCP errors {error} m.")
                self.approach_waits += 1
                self._set_phase(phase, 0.5)
                self.approach_q_from = self.joint_command.numpy()
                return
            target, opening = self.hand_targets.copy(), self.opening.copy()
            if phase.startswith("travel_") and not self._descent_path_clear(self.robot_state.joint_q.numpy()):
                if self.approach_waits >= 2:
                    raise AssertionError(f"The updated grasp no longer permits descent: {self.descent_rejection}.")
                # Settling can put a second strand under the selected open
                # fingers. Replan above the rope before attempting descent.
                self.approach_waits += 1
                if self.purpose == "pull" and self.grasp_custom[self.pull_side]:
                    waits = self.approach_waits
                    self._approach_extraction(refresh_material=False)
                    self.approach_waits = waits
                    return
                if self.purpose == "support":
                    waits = self.approach_waits
                    self._approach_support()
                    self.approach_waits = waits
                    return
                if self.purpose in {"spread", "handover"}:
                    waits = self.approach_waits
                    self._approach_ends(self.closing_sides, purpose=self.purpose)
                    self.approach_waits = waits
                    return
                for side in self.closing_sides:
                    target[side] = self._grasp_target(poses, side)
                    target[side] -= 0.06 * self.grasp_axes[side]
                    target[side, 2] = max(self.table_top + 0.07, target[side, 2])
                self._set_phase(phase, 2.0, target, opening)
                self._plan_joint_approach()
                return
            if phase in {"approach_pull", "approach_support"} and not self._closed_grasp_clear():
                if self.approach_waits >= 2:
                    raise AssertionError("Settling repeatedly invalidated the isolated grasp before closure.")
                waits = self.approach_waits + 1
                if phase == "approach_pull":
                    self._approach_extraction(refresh_material=False)
                else:
                    self._approach_support()
                self.approach_waits = waits
                return
            for side in self.closing_sides:
                if phase.startswith("travel_") or not self.grasp_custom[side]:
                    target[side] = self._grasp_target(poses, side)
                if not phase.startswith("travel_"):
                    opening[side] = self.args.closed_finger_position
            if phase.startswith("travel_"):
                self._set_phase("approach_" + self.purpose, 1.0, target, opening)
            else:
                self._set_phase("close_" + self.purpose, 1.2, target, opening)
        elif phase == "close_tighten":
            target = self.hand_targets.copy()
            span = min(self.args.tighten_span, 0.72)
            target[:, 0] = [-span / 2, span / 2]
            target[:, 1] = -0.5
            target[:, 2] = self.table_top + 0.05
            self._set_phase("tighten", 3.0, target)
        elif phase == "tighten":
            target = self.hand_targets.copy()
            target[:, 0] = [-self.args.tighten_span / 2, self.args.tighten_span / 2]
            self._set_phase("cinch", 2.0, target)
        elif phase == "cinch":
            self.cinched = True
            self._set_phase("tight_hold", 0.7)
        elif phase == "tight_hold":
            self._verify_tight()
            if self.args.stop_after == "pretension":
                self.prepared = True
                return
            target = self.hand_targets.copy()
            target[:, 0] += [0.08, -0.08]
            self._set_phase("unload", 1.2, target)
        elif phase == "pull":
            self._finish_pull()
        elif phase == "release_support":
            target = self.hand_targets.copy()
            target[self.hold_side] -= 0.065 * self.grasp_axes[self.hold_side]
            self._set_phase("retreat_support", 0.7, target)
        elif phase == "retreat_support":
            self._approach_support()
        elif phase == "close_support":
            self._begin_pull()
        elif phase in ("unload", "spread"):
            self._set_phase("release", 0.6, opening=OPEN_ENDPOINT_POSITION)
        elif phase == "release":
            target = self.hand_targets.copy()
            target[:, 2] += 0.065
            self._set_phase("retreat", 0.7, target)
        elif phase == "retreat":
            crossings = knot_crossings(continuous_starts, continuous_ends)
            actual_crossings = diagram_crossings(continuous_starts, continuous_ends)
            ends_spread = np.linalg.norm(ends[-1] - starts[0]) >= 0.75 * self.rest_length
            if not actual_crossings and self.purpose == "spread" and ends_spread:
                self._set_phase("final_hold", 0.7)
            elif self.purpose == "pull" or len(crossings) < 3 or self.pull_count >= self.args.max_pulls:
                # BRUCE alternates extraction with endpoint straightening.
                # A past spread cannot substitute for the final spread after
                # a later pull, even when the current diagram is uncrossed.
                if self.spread_attempts >= 2:
                    raise AssertionError(
                        "The knot remained after the planned hold/pull and endpoint-spreading attempts."
                    )
                # Inward end grasps can pinch both sides of a folded tail and
                # keep its curl closed. Use the terminal capsules for spreading.
                self._approach_ends()
            else:
                try:
                    crossing = self._pull_crossing(starts, ends)
                except AssertionError:
                    if self.spread_attempts >= 2:
                        raise
                    self._approach_ends()
                else:
                    self._plan_loosen(crossing, poses)
        elif phase == "close_loosen":
            self._begin_lift(poses)
        elif phase == "lift_hold":
            opening = self.opening.copy()
            opening[self.pull_side] = OPEN_ENDPOINT_POSITION
            self._set_phase("release_pull", 0.6, opening=opening)
        elif phase == "release_pull":
            target = self.hand_targets.copy()
            target[self.pull_side, 2] += 0.065
            self._set_phase("retreat_pull", 0.7, target)
        elif phase == "retreat_pull":
            self.grasp_indices[self.pull_side] = self.pull_index
            self._approach_extraction()
        elif phase == "close_pull":
            self._begin_pull()
        elif phase == "trial_pull":
            self._set_phase("trial_hold", 0.3)
        elif phase == "trial_hold":
            try:
                trial = self._verify_trial_pull()
            except AssertionError as error:
                if self._retry_grasp(str(error)):
                    return
                raise
            self.trial_verified = True
            self.actions.append({"time_s": self.sim_time, "event": "trial_pull_passed", **trial})
            if self.args.stop_after == "trial":
                self.prepared = True
                if self.args.report:
                    self._save_checkpoint(Path(self.args.report).with_suffix(".trial_hold.checkpoint.npz"))
                return
            self.pull_count += 1
            self.spread_attempts = 0
            self._set_phase("pull", 2.0, self.full_pull_target)
        elif phase == "release_retry":
            target = self.hand_targets.copy()
            target[self.pull_side] -= 0.06 * self.grasp_axes[self.pull_side]
            target[self.pull_side, 2] += 0.02
            self._set_phase("retreat_retry", 0.7, target)
        elif phase == "retreat_retry":
            self._approach_extraction(refresh_material=False)
        elif phase == "release_to_tail":
            target = self.hand_targets.copy()
            target[self.pull_side] -= 0.06 * self.grasp_axes[self.pull_side]
            target[self.pull_side, 2] += 0.05
            self._set_phase("retreat_to_tail", 0.7, target)
        elif phase == "retreat_to_tail":
            self._approach_ends((self.pull_side,), purpose="handover")
        elif phase == "close_handover":
            self._verify_extraction_grasp()
            opening = self.opening.copy()
            opening[self.hold_side] = OPEN_ENDPOINT_POSITION
            self._set_phase("release_other", 0.6, opening=opening)
        elif phase == "release_other":
            target = self.hand_targets.copy()
            target[self.hold_side] -= 0.065 * self.grasp_axes[self.hold_side]
            self._set_phase("retreat_other", 0.7, target)
        elif phase == "retreat_other":
            self._approach_ends((self.hold_side,))
        elif phase == "close_spread":
            self._verify_extraction_grasp()
            self.spread_count += 1
            self.spread_attempts += 1
            target = self.hand_targets.copy()
            span = min(self.args.tighten_span - 0.02, 0.95 * self._grasp_arc_length())
            target[:, 0] = [-span / 2, span / 2]
            target[:, 1] = -0.45
            target[:, 2] = self.table_top + 0.05
            self._set_phase("spread", 3.0, target)
        elif phase == "final_hold":
            self.done = True
        else:
            raise RuntimeError(f"Unknown phase {phase}")
        if self.args.report:
            self._save_checkpoint(Path(self.args.report).with_suffix(f".{phase}.checkpoint.npz"))

    def _verify_loose(self):
        """Require the authored three-crossing knot to survive passive settling.

        This checks this example's known initial diagram, not arbitrary knot
        topology. Substep collision and anchor checks certify its physical path.
        No pretension, compact-core or loaded-finger criterion is imposed.
        """
        self.test_post_step()
        _, starts, ends = self._geometry()
        crossings = knot_crossings(*centerline_edges(starts, ends))
        row = self.history[-1]
        if len(crossings) != 3:
            raise AssertionError(f"The loose initial knot lost its three-crossing diagram during settling: {crossings}")
        if row["min_clearance_m"] <= 0 or row["minimum_substep_clearance_m"] <= 0:
            raise AssertionError("The loose initial knot has intersecting nonadjacent capsules.")
        self.initial_knot_measurements = {
            "time_s": self.sim_time,
            "knot_crossings": crossings,
            "core_span_m": row["core_span_m"],
            "min_clearance_m": row["min_clearance_m"],
            "maximum_substep_anchor_gap_m": row["maximum_substep_anchor_gap_m"],
        }
        self.loose_verified = True
        self.actions.append({"time_s": self.sim_time, "event": "loose_knot_verified", **self.initial_knot_measurements})

    def _verify_tight(self):
        recent = [r for r in self.history if r["phase"] == "tight_hold" and r["time_s"] >= self.sim_time - 0.5]
        if not recent:
            raise AssertionError("No loaded-knot measurements.")
        row = recent[-1]
        self.tight_verified = all(
            r["loadbearing_rope_pairs"] >= 2
            and r["knot_crossings"] >= 3
            and r["core_span_m"] < 0.045
            and min(np.asarray(r["finger_forces_N"]).flatten()) > 0.02
            and min(r["gripper_tension_N"]) > 0.01
            and max(r["selected_segment_distance_m"]) < 0.012
            for r in recent
        )
        if not self.tight_verified:
            raise AssertionError(f"Pretension did not produce a held, contacting overhand: {row}")

    def _record(self):
        poses, starts, ends = self._geometry()
        crossings = diagram_crossings(starts, ends)
        continuous_starts, continuous_ends = centerline_edges(starts, ends)
        continuous_crossings = diagram_crossings(continuous_starts, continuous_ends)
        finger_wrenches = self.wrenches.numpy()[self.fingers]
        forces = np.linalg.norm(finger_wrenches[:, :, :3], axis=2)
        net = finger_wrenches[:, :, :3].sum(axis=1)
        tips = self._tips()
        gaps = self.gaps.numpy()
        active_gaps = gaps[gaps < 0.0003]
        offset = active_gaps - 0.0003
        rope_forces = 4000 * (2 * offset * np.log(active_gaps / 0.0003) + offset**2 / active_gaps)
        essential = knot_crossings(continuous_starts, continuous_ends)
        core = sorted({c[key] for c in essential for key in ("under", "over")})
        core_span = float(np.linalg.norm(np.ptp(poses[core, :3], axis=0))) if core else 0.0
        row = {
            "time_s": self.sim_time,
            "phase": self.phase,
            "xy_crossings": len(crossings),
            "continuous_crossings": len(continuous_crossings),
            "knot_crossings": len(essential),
            "minimum_projected_clearance_m": projection_clearance(continuous_starts, continuous_ends),
            "minimum_projected_edge_fraction": float(
                np.min(
                    np.linalg.norm((continuous_ends - continuous_starts)[:, :2], axis=1)
                    / np.linalg.norm(continuous_ends - continuous_starts, axis=1)
                )
            ),
            "min_clearance_m": float(gaps.min()),
            "minimum_substep_clearance_m": float(self.minimum.numpy()[0]),
            "active_rope_pairs": int(np.count_nonzero(gaps < 0.0003)),
            "loadbearing_rope_pairs": int(np.count_nonzero(rope_forces > 0.01)),
            "maximum_rope_normal_force_N": float(rope_forces.max(initial=0)),
            "core_span_m": core_span,
            "end_distance_m": float(np.linalg.norm(ends[-1] - starts[0])),
            "max_joint_gap_m": float(np.linalg.norm(ends[:-1] - starts[1:], axis=1).max()),
            "gripper_force_N": forces.max(axis=1).tolist(),
            "finger_forces_N": forces.tolist(),
            "closing_spring_force_limits_N": (
                self.grip_forces.numpy().tolist() if self.args.finger_mode == "dynamic" else None
            ),
            "closing_contact_force_targets_N": (
                self.grip_forces.numpy().tolist() if self.args.finger_mode == "kinematic" else None
            ),
            "active_finger_segments": self._finger_contact_segments(),
            "pinched_finger_segments": self._finger_contact_segments(inner_only=True),
            "shaft_backing_segments": self._accessory_contact_segments(),
            "gripper_tension_N": np.linalg.norm(net[:, :2], axis=1).tolist(),
            "grasp_displacement_m": np.linalg.norm(poses[self.grasp_indices, :3] - tips, axis=1).tolist(),
            "selected_segment_distance_m": segment_tip_distances(starts, ends, self.grasp_indices, tips).tolist(),
            "rms_speed_m_s": float(
                np.sqrt(np.mean(np.sum(self.state_0.body_qd.numpy()[self.cable_begin :, :3] ** 2, axis=1)))
            ),
            "maximum_substep_anchor_gap_m": float(self.maximum.numpy()[0]),
            "maximum_coupling_force_residual_N": float(self.maximum.numpy()[2]),
            "maximum_coupling_torque_residual_Nm": float(self.maximum.numpy()[3]),
            "swept_check_failures": int(self.failures.numpy()[0]),
            "maximum_robot_proxy_error_bound_m": float(self.proxy_maximum.numpy()[0]),
            "minimum_actual_pad_clearance_bound_m": float(self.tool_minimum.numpy()[0]),
            "minimum_floor_clearance_m": float(self.tool_minimum.numpy()[1]),
            "minimum_pad_pair_projection_gap_m": float(self.tool_minimum.numpy()[2]),
            "minimum_pad_floor_clearance_m": float(self.tool_minimum.numpy()[3]),
            "minimum_robot_geometry_gap_m": (
                float(self.robot_gap.numpy()[0]) if np.isfinite(self.robot_gap.numpy()[0]) else None
            ),
        }
        self.history.append(row)
        if self.args.report and len(self.history) % 3 == 1:
            self.pose_samples.append(self.state_0.body_q.numpy())
            self.sample_times.append(self.sim_time)
        if len(self.history) % 30 == 1:
            print(
                f"t={self.sim_time:.1f}s {self.phase}: crossings={len(crossings)} core={core_span:.4f}m contact={row['active_rope_pairs']} forces={row['gripper_force_N']} segment_distance={row['selected_segment_distance_m']}",
                flush=True,
            )

    def step(self):
        if self.done or self.prepared:
            return
        if self.phase == "pull" and self.history:
            self._stop_loaded_pull()
        if self.phase == "spread" and self.history:
            row = self.history[-1]
            if row["continuous_crossings"] and max(row["gripper_tension_N"]) > 0.8:
                # Endpoint straightening cannot remove a still-loaded knot by
                # stretching the joints. Return to local manipulation first.
                self._set_phase("release", 0.6, opening=OPEN_ENDPOINT_POSITION)
                if self.args.report:
                    self._save_checkpoint(Path(self.args.report).with_suffix(".spread.checkpoint.npz"))
        if self.phase == "cinch" and self.history:
            row = self.history[-1]
            if (
                row["knot_crossings"] >= 3
                and 0 < row["core_span_m"] < 0.04
                and row["loadbearing_rope_pairs"] >= 2
                and min(row["gripper_tension_N"]) > 0.2
            ):
                # The span is a workspace limit, not a tension target. Stop
                # when the knot is loaded instead of over-stretching the rod.
                self.cinched = True
                self._set_phase("tight_hold", 0.7)
                if self.args.report:
                    self._save_checkpoint(Path(self.args.report).with_suffix(".cinch.checkpoint.npz"))
        if self.sim_time >= self.phase_start + self.phase_duration - 1e-8:
            self._next_phase()
        if self.done or self.prepared:
            return
        u = smooth((self.sim_time + self.frame_dt - self.phase_start) / self.phase_duration)
        self.hand_targets = self.hand_from + u * (self.hand_to - self.hand_from)
        self.opening = self.open_from + u * (self.open_to - self.open_from)
        self.hand_rotations = np.asarray(
            [
                wp.quat_slerp(wp.quat(*a), wp.quat(*b), u)
                for a, b in zip(self.rotation_from, self.phase_rotations, strict=True)
            ]
        )
        if self.phase.startswith("close_"):
            # Until the selected strand touches both pads, track its gravity
            # settling with joint commands. Freeze the target once it is held.
            poses, _, _ = self._geometry()
            forces = np.linalg.norm(self.wrenches.numpy()[self.fingers, :3], axis=2)
            for side in self.closing_sides:
                if min(forces[side]) < 0.05:
                    target = self._grasp_target(poses, side)
                    self.hand_targets[side] = self.hand_from[side] = self.hand_to[side] = target
        if self.phase in {"tighten", "cinch", "tight_hold", "unload", "spread"}:
            poses, _, _ = self._geometry()
            robot_poses = self.robot_state.body_q.numpy()
            rotations = []
            for side, segment in enumerate(self.grasp_indices):
                if self.grasp_custom[side]:
                    rotations.append(self.hand_rotations[side])
                    continue
                axis = np.array(wp.quat_rotate(wp.quat(*robot_poses[self.fingers[side, 0], 3:]), wp.vec3(1, 0, 0)))
                axis[2] = 0
                axis /= max(float(np.linalg.norm(axis)), 1e-12)
                inner = segment - 3 if segment > self.args.segments // 2 else segment + 3
                target = poses[inner, :3] - poses[segment, :3]
                target[2] = 0
                target /= max(float(np.linalg.norm(target)), 1e-12)
                if np.dot(target, axis) < 0:
                    target = -target
                angle = np.arctan2(axis[0] * target[1] - axis[1] * target[0], np.dot(axis, target))
                angle = float(np.clip(angle, -3 * self.frame_dt, 3 * self.frame_dt))
                tangent = [
                    np.cos(angle) * axis[0] - np.sin(angle) * axis[1],
                    np.sin(angle) * axis[0] + np.cos(angle) * axis[1],
                    0,
                ]
                rotations.append(hand_rotation(tangent))
            self.hand_rotations = np.asarray(rotations)
        if self.phase.startswith("travel_"):
            previous = self.joint_command.numpy()
            if len(self.closing_sides) == 1:
                self._solve_ik()
            q = self.joint_command.numpy()
            blended = self.approach_q_from + u * (self.approach_q_to - self.approach_q_from)
            limit = self.args.joint_command_speed * self.frame_dt
            for side in self.closing_sides:
                indices = slice(9 * side, 9 * side + 7)
                q[indices] = previous[indices] + np.clip(blended[indices] - previous[indices], -limit, limit)
            q[[7, 8, 16, 17]] = np.repeat(self.opening, 2)
            self.joint_command.assign(q)
            self.ik_q.assign(q.reshape(1, -1))
        else:
            self._solve_ik()
        self._advance_physics()
        self.solver.check_cosserat_status()
        self._check_robot(self.robot_state, self.robot_gap)
        self.sim_time += self.frame_dt
        self._record()
        self.test_post_step()

    def test_post_step(self):
        if self.failures.numpy()[0]:
            raise AssertionError("A capsule motion could not be certified free of intersection.")
        if self.maximum.numpy()[0] > self.radius:
            raise AssertionError("A rod anchor gap exceeded the cable radius.")
        if not np.isfinite(self.state_0.body_q.numpy()).all():
            raise AssertionError("Non-finite state.")
        if self.proxy_maximum.numpy()[0] > 0.001:
            raise AssertionError("The cable collision proxies lag the articulated robot by more than 1 mm.")
        if np.any(self.tool_minimum.numpy() <= 0):
            raise AssertionError("Actual finger, inter-gripper pad or floor clearance could not be certified positive.")
        if self.robot_gap.numpy()[0] < -1e-5:
            raise AssertionError("Franka collision geometry intersected the other robot or the table.")
        if self.phase in {"trial_pull", "trial_hold", "pull", "spread"}:
            try:
                self._verify_extraction_grasp()
            except AssertionError as error:
                if self.phase != "spread" and hasattr(self, "grasp_retries") and self._retry_grasp(str(error)):
                    return
                raise
        held_sides = ()
        if self.phase in {
            "tighten",
            "cinch",
            "tight_hold",
            "unload",
            "trial_pull",
            "trial_hold",
            "pull",
            "spread",
        }:
            held_sides = (0, 1)
        elif self.phase == "lift_hold":
            held_sides = getattr(self, "lift_held_sides", (0, 1))
        elif self.phase in {
            "release_pull",
            "retreat_pull",
            "travel_pull",
            "approach_pull",
            "close_pull",
            "release_retry",
            "retreat_retry",
            "release_to_tail",
            "retreat_to_tail",
            "travel_handover",
            "approach_handover",
            "close_handover",
        }:
            held_sides = (self.hold_side,)
        elif self.phase in {"release_other", "retreat_other"} or (
            self.phase in {"travel_spread", "approach_spread", "close_spread"} and len(self.closing_sides) == 1
        ):
            held_sides = (self.pull_side,)
        elif self.phase in {
            "release_support",
            "retreat_support",
            "travel_support",
            "approach_support",
            "close_support",
        }:
            held_sides = (self.pull_side,)
            self._verify_extraction_grasp(sides=held_sides)
        if any(self.history[-1]["selected_segment_distance_m"][side] > 0.02 for side in held_sides):
            raise AssertionError("A gripper lost its selected material segment under load.")

    def test_final(self):
        self.test_post_step()
        if self.args.pretension:
            if not self.tight_verified:
                raise AssertionError("The knot has not passed pretension validation.")
        elif not self.loose_verified:
            raise AssertionError("The initial loose knot has not passed validation.")
        if self.maximum.numpy()[2] > 0.1 or self.maximum.numpy()[3] > 0.003:
            raise AssertionError("Same-substep reaction coupling did not converge.")
        if self.prepared and self.args.stop_after == "pretension":
            return
        if self.prepared and self.args.stop_after == "trial" and self.trial_verified:
            self._verify_trial_pull()
            return
        if not self.done:
            raise AssertionError("The manipulation program has not finished.")
        tail = [r for r in self.history if r["time_s"] > self.sim_time - 0.5]
        if any(r["xy_crossings"] or r["continuous_crossings"] for r in tail):
            raise AssertionError("Projected crossings remain.")
        if any(r["minimum_projected_edge_fraction"] < 0.05 for r in tail):
            raise AssertionError("A nearly vertical strand makes the final projection inconclusive.")
        if any(r["minimum_projected_clearance_m"] < 1e-5 for r in tail):
            raise AssertionError("Nonadjacent projected edges overlap or approach a degenerate crossing.")
        if not self.spread_count or any(r["end_distance_m"] < 0.75 * self.rest_length for r in tail):
            raise AssertionError("The free ends have not been spread apart.")
        if self.maximum.numpy()[2] > 0.1 or self.maximum.numpy()[3] > 0.003:
            raise AssertionError("Same-substep reaction coupling did not converge.")

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def _checkpoint_arrays(self):
        rotation = self.state_0.vbd.cosserat_rotation
        dahl = tuple(
            getattr(self.state_0.vbd, "cosserat_" + name)
            for name in ("dahl_stress", "dahl_increment", "dahl_initialized")
        )
        return (
            *(
                array
                for array in self.coupling.arrays(self.robot_state, self.state_0)
                if array is not rotation and all(array is not a for a in dahl)
            ),
            self.state_0.vbd.cosserat_friction_partners,
            self.state_0.body_f,
            self.robot_state.body_q,
            self.robot_state.body_qd,
            self.ik_q,
            self.minimum,
            self.maximum,
            self.failures,
            self.proxy_maximum,
            self.tool_minimum,
            self.robot_gap,
            rotation,
            *dahl,
        )

    def _save_checkpoint(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            key: getattr(self, key)
            for key in (
                "sim_time",
                "phase",
                "phase_start",
                "phase_duration",
                "pull_count",
                "tight_verified",
                "loose_verified",
                "initial_knot_measurements",
                "trial_verified",
                "done",
                "cinched",
                "prepared",
                "spread_count",
                "spread_attempts",
                "purpose",
                "closing_sides",
                "lift_held_sides",
                "hold_side",
                "pull_side",
                "approach_waits",
                "grasp_retries",
                "rejected_grasps",
                "trial_distance",
                "support_start_index",
                "support_limit_index",
            )
            if hasattr(self, key)
        }
        metadata["angular_strain"] = "swing-twist-v1"
        metadata["dahl_eps_max"] = self.args.dahl_eps_max
        metadata["dahl_tau"] = self.args.dahl_tau
        metadata["geometry"] = "legacy" if self.args.legacy_geometry else "spread_tails"
        metadata["pull_end"] = self.args.pull_end
        metadata["fingertips"] = self.args.fingertips
        metadata["arm_mode"] = self.args.arm_mode
        metadata["finger_mode"] = self.args.finger_mode
        metadata["coupling_iterations"] = self.args.coupling_iterations
        metadata["support_grip_force"] = self.args.support_grip_force
        metadata["pull_grip_force"] = self.args.pull_grip_force
        metadata["refine_support"] = self.args.refine_support
        metadata["pretension"] = self.args.pretension
        metadata["segment_lengths"] = self.lengths_host.tolist()
        metadata["robot_base_height"] = self.args.base_height
        metadata["table_half_width"] = self.table_half_width
        for key in (
            "grasp_indices",
            "grasp_custom",
            "grasp_fractions",
            "grasp_offsets",
            "grasp_axes",
            "grasp_rotations",
            "opening",
            "hand_targets",
            "hand_rotations",
            "hand_from",
            "hand_to",
            "open_from",
            "open_to",
            "phase_rotations",
            "rotation_from",
            "approach_q_from",
            "approach_q_to",
        ):
            metadata[key] = getattr(self, key).tolist()
        if hasattr(self, "pull_index"):
            metadata.update(
                pull_index=self.pull_index, hold_index=self.hold_index, pull_direction=self.pull_direction.tolist()
            )
        for key in ("full_pull_target", "trial_start_tips", "trial_start_material"):
            if hasattr(self, key):
                metadata[key] = getattr(self, key).tolist()
        np.savez_compressed(
            path,
            metadata=json.dumps(metadata),
            **{f"state_{i}": array.numpy() for i, array in enumerate(self._checkpoint_arrays())},
        )

    def _load_checkpoint(self, path):
        data = np.load(path)
        metadata = json.loads(str(data["metadata"]))
        strain_format = metadata.get("angular_strain")
        if strain_format not in (None, "swing-twist-v1"):
            raise ValueError("Checkpoint angular strain format is not supported.")
        if strain_format is None and (
            ("state_23" in data and np.any(data["state_23"] != 0))
            or ("state_5" in data and np.any(data["state_5"] != 0))
        ):
            raise ValueError(
                "Legacy rotation-log plastic or winding history cannot be restored as swing/twist strain. "
                "Start a new episode with this material representation."
            )

        saved_dahl = tuple(metadata.get(key, 0.0) for key in ("dahl_eps_max", "dahl_tau"))
        current_dahl = (self.args.dahl_eps_max, self.args.dahl_tau)
        if (all(value > 0.0 for value in saved_dahl) or all(value > 0.0 for value in current_dahl)) and not np.allclose(
            saved_dahl, current_dahl
        ):
            raise ValueError("Checkpoint Dahl parameters do not match the requested material.")

        if abs(metadata.get("robot_base_height", -0.1) - self.args.base_height) > 1e-8:
            raise ValueError("Checkpoint robot mounting height does not match --base-height.")
        if "geometry" not in metadata and not self.args.legacy_geometry:
            raise ValueError("This older checkpoint requires --legacy-geometry.")
        if "segment_lengths" in metadata and not np.allclose(
            metadata["segment_lengths"], self.lengths_host, atol=1e-8, rtol=1e-6
        ):
            raise ValueError("Checkpoint cable lengths do not match the selected initial geometry.")
        if metadata.get("fingertips", "stock") != self.args.fingertips:
            raise ValueError("Checkpoint fingertip geometry does not match the model.")
        rows = self.args.segments + self.contact_begin + 1
        old_capacity = data["state_12"].size // rows
        new_capacity = self.state_0.vbd.cosserat_friction_partners.size // rows
        partners = data["state_12"].reshape(rows, old_capacity)
        if new_capacity < old_capacity and np.any(partners[:, new_capacity:] >= 0):
            raise ValueError("The checkpoint has occupied friction slots beyond --contact-capacity.")
        for i, array in enumerate(self._checkpoint_arrays()):
            if f"state_{i}" in data:
                values = data[f"state_{i}"]
                if i == 21 and values.size < self.tool_minimum.size:
                    values = np.r_[values, np.full(self.tool_minimum.size - values.size, np.inf, dtype=np.float32)]
                if 8 <= i <= 12 and old_capacity != new_capacity:
                    source = values.reshape(rows, old_capacity, *values.shape[1:])
                    resized = np.full((rows, new_capacity, *values.shape[1:]), -1 if i == 12 else 0, dtype=values.dtype)
                    width = min(old_capacity, new_capacity)
                    resized[:, :width] = source[:, :width]
                    values = resized.reshape(array.shape[0], *values.shape[1:])
                array.assign(values)
        for key, value in metadata.items():
            if key in {
                "angular_strain",
                "dahl_eps_max",
                "dahl_tau",
                "geometry",
                "segment_lengths",
                "robot_base_height",
                "table_half_width",
                "pull_end",
                "fingertips",
                "arm_mode",
                "finger_mode",
                "coupling_iterations",
                "support_grip_force",
                "pull_grip_force",
                "refine_support",
                "pretension",
            }:
                continue
            setattr(self, key, np.asarray(value) if isinstance(value, list) and key != "rejected_grasps" else value)
        self.closing_sides = tuple(int(i) for i in getattr(self, "closing_sides", (0, 1)))
        if hasattr(self, "lift_held_sides"):
            self.lift_held_sides = tuple(int(i) for i in self.lift_held_sides)
        if "rotation_from" not in metadata:
            self.rotation_from = self.hand_rotations.copy()
            if self.phase.startswith("approach_"):
                self.phase_duration = max(2.0, self.phase_duration)
                for side in self.closing_sides:
                    previous = np.asarray(wp.quat_rotate(wp.quat(*self.hand_rotations[side]), wp.vec3(1, 0, 0)))
                    desired = np.asarray(wp.quat_rotate(wp.quat(*self.phase_rotations[side]), wp.vec3(1, 0, 0)))
                    if np.dot(previous[:2], desired[:2]) < 0:
                        self.phase_rotations[side] = hand_rotation(-desired)
        if self.phase == "tight_hold":
            self.prepared = False
            self.phase_start, self.phase_duration = self.sim_time, 0.7
        self.joint_command.assign(self.robot_state.joint_q)
        self._solve_ik()

    def save_report(self, failure=None):
        if not self.args.report:
            return
        validation_error = None
        try:
            self.test_final()
        except (AssertionError, RuntimeError, ValueError) as error:
            validation_error = str(error)
        path = Path(self.args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "settings": vars(self.args),
                    "wall_time_s": time.perf_counter() - self.started,
                    "simulation_time_s": self.sim_time,
                    "tight_verified": self.tight_verified,
                    "initial_condition": "pretensioned" if self.args.pretension else "loose",
                    "loose_verified": self.loose_verified,
                    "initial_knot_measurements": self.initial_knot_measurements,
                    "done": self.done,
                    "prepared": self.prepared,
                    "validation_passed": failure is None and validation_error is None,
                    "validation_scope": self.args.stop_after,
                    "failure": failure,
                    "validation_error": validation_error,
                    "free_frames": self.free_frames,
                    "replayed_frames": self.replayed_frames,
                    "actions": self.actions,
                    "history": self.history,
                    "scope": f"{self.args.arm_mode.capitalize()} Franka arms with {self.args.finger_mode} fingers; finger pad/shaft/backing friction; robot/table and inter-robot geometry checks without collision response; ground-truth forward planner.",
                    "cable_solves_per_substep": 1 if self.args.finger_mode == "kinematic" else self.coupling.iterations,
                    "references": [
                        "https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf",
                        "https://www.roboticsproceedings.org/rss17/p013.pdf",
                        "https://www.roboticsproceedings.org/rss18/p034.pdf",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        self.pose_samples.append(self.state_0.body_q.numpy())
        self.sample_times.append(self.sim_time)
        np.savez_compressed(
            path.with_suffix(".npz"),
            poses=self.pose_samples,
            times=self.sample_times,
            lengths=self.lengths_host,
            radius=self.radius,
            cable_begin=self.cable_begin,
            robot_base_height=self.args.base_height,
            table_half_width=self.table_half_width,
            fingertips=self.args.fingertips,
        )
        self._save_checkpoint(path.with_suffix(".last.checkpoint.npz"))
        print(f"Saved {path}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        add_gradient_mode(parser)
        add_material_modes(parser)
        parser.set_defaults(num_frames=5000)
        parser.add_argument("--segments", type=int, default=64)
        parser.add_argument(
            "--base-height",
            type=float,
            default=None,
            help="Franka mounting height [m]; restored from a checkpoint on resume.",
        )
        parser.add_argument("--substeps", type=int, default=80)
        parser.add_argument("--iterations", type=int, default=12)
        parser.add_argument(
            "--arm-mode",
            choices=("dynamic", "kinematic"),
            default=None,
            help="Arm joint dynamics or prescribed IK motion. Restored on resume.",
        )
        parser.add_argument(
            "--finger-mode",
            choices=("dynamic", "kinematic"),
            default=None,
            help="Dynamic fingers or prescribed opening with contact-aware closure; restored on resume.",
        )
        parser.add_argument(
            "--coupling-iterations",
            type=int,
            default=None,
            help="Same-substep reaction iterations; defaults to 4, restored on resume.",
        )
        parser.add_argument(
            "--contact-capacity", type=int, default=32, help="Neighbor slots per contact shape; overflow stops the run."
        )
        parser.add_argument("--friction", type=float, default=0.6)
        parser.add_argument("--gripper-friction", type=float, default=1.2)
        parser.add_argument(
            "--friction-anchor-memory",
            action="store_true",
            help="Retain material contact anchors across steps for position-level sticking stabilization.",
        )
        parser.add_argument("--closed-finger-position", type=float, default=0.0025)
        parser.add_argument(
            "--grip-force",
            type=float,
            default=3.0,
            help="Closing spring limit (dynamic fingers) or contact-force target (kinematic fingers), per finger [N].",
        )
        parser.add_argument(
            "--fingertips",
            choices=("stock", "slender"),
            default=None,
            help="Finger geometry; stock for fresh runs, restored on resume.",
        )
        parser.add_argument(
            "--support-grip-force",
            type=float,
            default=None,
            help="Standing-hand closing force setting per finger [N]; defaults to --grip-force.",
        )
        parser.add_argument(
            "--pull-grip-force",
            type=float,
            default=None,
            help="Extraction-hand closing force setting per finger [N]; defaults to --grip-force.",
        )
        parser.add_argument(
            "--trial-pull-distance",
            type=float,
            default=0.01,
            help="Short extraction stroke [m] validated before continuing the full pull.",
        )
        parser.add_argument(
            "--max-grasp-retries",
            type=int,
            default=2,
            help="Release/retreat/regrasp attempts while the standing hand remains secure.",
        )
        parser.add_argument("--stretch-stiffness", type=float, default=2000.0, help="Rod joint axial stiffness [N/m].")
        parser.add_argument(
            "--shear-stiffness", type=float, default=500.0, help="Rod joint transverse stiffness [N/m]."
        )
        parser.add_argument("--tighten-span", type=float, default=1.04)
        parser.add_argument(
            "--pretension",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Pretension before untying (default); --no-pretension starts from the settled loose knot. Restored on resume.",
        )
        parser.add_argument(
            "--legacy-geometry", action="store_true", help="Read older local checkpoints with the original short tails."
        )
        parser.add_argument("--stop-after", choices=("pretension", "trial", "untie"), default="untie")
        parser.add_argument(
            "--joint-command-speed", type=float, default=1.5, help="Arm joint target rate limit [rad/s]."
        )
        parser.add_argument("--pull-distance", type=float, default=0.25)
        parser.add_argument("--pull-end", choices=("first", "last"), default=None)
        parser.add_argument(
            "--pull-lift",
            type=float,
            default=0.0,
            help="Upward component [m] added to the knot-to-grasp extraction direction before normalization.",
        )
        parser.add_argument("--max-pulls", type=int, default=4)
        parser.add_argument(
            "--refine-support",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="After extraction, move distant support nearer its overpass while retaining the pulled strand.",
        )
        parser.add_argument("--no-graph", action="store_true")
        parser.add_argument(
            "--no-free-graph", action="store_true", help="Use all coupling trials during free-hand motion too."
        )
        parser.add_argument("--report", default=None)
        parser.add_argument("--resume", default=None)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    failure = None
    try:
        newton.examples.run(example, args)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        example.save_report(failure)
