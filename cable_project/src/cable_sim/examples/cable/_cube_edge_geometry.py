# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent continuous segment/AABB measurements for the edge benchmark."""

from itertools import pairwise

import numpy as np
import warp as wp

_Vec8 = wp.types.vector(length=8, dtype=wp.float32)


@wp.func
def box_sdf(point: wp.vec3, lower: wp.vec3, upper: wp.vec3):
    q = wp.abs(point - 0.5 * (lower + upper)) - 0.5 * (upper - lower)
    outside = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
    return wp.length(outside) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)


@wp.func
def segment_box_minimum(start: wp.vec3, end: wp.vec3, lower: wp.vec3, upper: wp.vec3):
    """Minimize the sharp-box SDF over a complete segment, including its interior.

    Outside the box, squared distance is quadratic between face crossings.
    Inside, signed distance is the maximum of six affine face distances;
    its minimum occurs at an endpoint or an intersection of two face distances.
    No spatial sampling or solver contact witnesses are used.
    """
    delta = end - start
    best = box_sdf(start, lower, upper)
    witness = float(0.0)
    value = box_sdf(end, lower, upper)
    if value < best:
        best, witness = value, 1.0
    cuts = _Vec8(1.0)
    cuts[0] = 0.0
    for axis in range(3):
        if wp.abs(delta[axis]) > 1.0e-20:
            cuts[1 + 2 * axis] = wp.clamp((lower[axis] - start[axis]) / delta[axis], 0.0, 1.0)
            cuts[2 + 2 * axis] = wp.clamp((upper[axis] - start[axis]) / delta[axis], 0.0, 1.0)
    for i in range(1, 8):
        for j in range(i, 0, -1):
            if cuts[j] < cuts[j - 1]:
                temporary = cuts[j]
                cuts[j] = cuts[j - 1]
                cuts[j - 1] = temporary
    for i in range(7):
        left, right = cuts[i], cuts[i + 1]
        middle = start + 0.5 * (left + right) * delta
        numerator, denominator = float(0.0), float(0.0)
        for axis in range(3):
            if middle[axis] < lower[axis] or middle[axis] > upper[axis]:
                bound = lower[axis] if middle[axis] < lower[axis] else upper[axis]
                numerator += delta[axis] * (start[axis] - bound)
                denominator += delta[axis] * delta[axis]
        fraction = left
        if denominator > 1.0e-30:
            fraction = wp.clamp(-numerator / denominator, left, right)
        value = box_sdf(start + fraction * delta, lower, upper)
        if value < best:
            best, witness = value, fraction
    for i in range(6):
        axis_i = i % 3
        sign_i = 1.0 if i < 3 else -1.0
        intercept_i = start[axis_i] - upper[axis_i] if i < 3 else lower[axis_i] - start[axis_i]
        for j in range(i + 1, 6):
            axis_j = j % 3
            sign_j = 1.0 if j < 3 else -1.0
            intercept_j = start[axis_j] - upper[axis_j] if j < 3 else lower[axis_j] - start[axis_j]
            denominator = sign_i * delta[axis_i] - sign_j * delta[axis_j]
            if wp.abs(denominator) > 1.0e-20:
                fraction = (intercept_j - intercept_i) / denominator
                if fraction >= 0.0 and fraction <= 1.0:
                    value = box_sdf(start + fraction * delta, lower, upper)
                    if value < best:
                        best, witness = value, fraction
    return best, witness


def segment_box_minimum_host(start, end, lower, upper):
    """Return an independent float64 minimum SDF and segment parameter [m, unitless]."""
    start, end, lower, upper = (np.asarray(v, dtype=np.float64) for v in (start, end, lower, upper))
    delta = end - start
    cuts = [0.0, 1.0]
    for axis in range(3):
        if delta[axis] != 0:
            cuts.extend(np.clip((np.array([lower[axis], upper[axis]]) - start[axis]) / delta[axis], 0, 1))
    cuts = np.unique(cuts)
    candidates = list(cuts)
    for left, right in pairwise(cuts):
        point = start + 0.5 * (left + right) * delta
        active = (point < lower) | (point > upper)
        bound = np.where(point < lower, lower, upper)
        denominator = np.sum(delta[active] ** 2)
        if denominator:
            candidates.append(np.clip(-np.dot(delta[active], (start - bound)[active]) / denominator, left, right))
    intercepts, slopes = np.r_[start - upper, lower - start], np.r_[delta, -delta]
    for i in range(6):
        for j in range(i + 1, 6):
            if slopes[i] != slopes[j]:
                fraction = (intercepts[j] - intercepts[i]) / (slopes[i] - slopes[j])
                if 0 <= fraction <= 1:
                    candidates.append(fraction)
    points = start + np.asarray(candidates)[:, None] * delta
    q = np.abs(points - 0.5 * (lower + upper)) - 0.5 * (upper - lower)
    values = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    index = int(values.argmin())
    return float(values[index]), float(candidates[index])


def initial_path(side, radius, clearance, segments):
    """Return a radius-safe polygonal path and two outward slider directions [m]."""
    a = np.array([-0.3 * side, 0.0, -side])
    b = np.array([side, 0.0, 0.3 * side])
    corner = np.array([-(radius + clearance), 0.0, radius + clearance])
    half = segments // 2
    points = np.vstack((np.linspace(a, corner, half + 1), np.linspace(corner, b, half + 1)[1:]))
    directions = np.array([a - corner, b - corner])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return points, directions
