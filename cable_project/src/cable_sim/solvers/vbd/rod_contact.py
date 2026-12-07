# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Differentiable capsule contact and conservative pose updates for Cosserat rods.

Geometry and friction are evaluated from current poses. Broad-phase queries only select
candidates; their integer results are immutable while a Tape uses them. This is
an experimental barrier model, not the full IPC nonlinear solver.
"""

import numpy as np
import warp as wp

from cable_sim.solvers.vbd.rod_cosserat import rotation_log
from cable_sim.solvers.vbd.rod_sdf import SDFGrid, build_grids, capsule_sdf
from newton._src.geometry.broad_phase_sap import BroadPhaseSAP
from newton._src.geometry.flags import ShapeFlags
from newton._src.geometry.types import GeoType
from newton._src.sim.enums import BodyFlags

wp.set_module_options({"max_unroll": 32})


@wp.struct
class FrictionHistory:
    partners: wp.array[int]
    multiplier: wp.array[wp.vec3]
    anchor_a: wp.array[wp.vec3]
    anchor_b: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]


def empty_friction(device):
    history = FrictionHistory()
    history.partners = wp.empty(0, dtype=int, device=device)
    for name in ("multiplier", "anchor_a", "anchor_b", "normal"):
        setattr(history, name, wp.empty(0, dtype=wp.vec3, device=device))
    return history


@wp.struct
class RodContacts:
    shapes: wp.array[int]
    neighbors: wp.array2d[int]
    counts: wp.array[int]
    body_offsets: wp.array[int]
    body_shapes: wp.array[int]
    world_offsets: wp.array[int]
    world_shapes: wp.array[int]
    movable: wp.array[bool]
    shape_body: wp.array[int]
    types: wp.array[int]
    sdf_index: wp.array[int]
    sdf_scale: wp.array[wp.vec3]
    sdfs: wp.array[SDFGrid]
    samples: int
    sdf_smoothing: float
    transform: wp.array[wp.transform]
    scale: wp.array[wp.vec3]
    margin: wp.array[float]
    gap: wp.array[float]
    ke: wp.array[float]
    kd: wp.array[float]
    mu: wp.array[float]
    epsilon: float
    static_friction: bool
    friction_smoothing: float
    friction: FrictionHistory
    inverse_mass: wp.array[float]
    body_flags: wp.array[int]


def empty_contacts(device):
    """Provide valid array handles for Tape even when the contact branch is disabled."""
    data = RodContacts()
    empty_int = wp.empty(0, dtype=int, device=device)
    for name in (
        "shapes",
        "counts",
        "body_offsets",
        "body_shapes",
        "world_offsets",
        "world_shapes",
        "shape_body",
        "types",
        "sdf_index",
    ):
        setattr(data, name, empty_int)
    data.neighbors = wp.empty((0, 0), dtype=int, device=device)
    data.friction = empty_friction(device)
    data.body_flags = empty_int
    data.movable = wp.empty(0, dtype=bool, device=device)
    data.transform = wp.empty(0, dtype=wp.transform, device=device)
    data.scale = wp.empty(0, dtype=wp.vec3, device=device)
    data.sdf_scale = data.scale
    data.sdfs = wp.empty(0, dtype=SDFGrid, device=device)
    empty_float = wp.empty(0, dtype=float, device=device)
    for name in ("margin", "gap", "ke", "kd", "mu"):
        setattr(data, name, empty_float)
    data.inverse_mass = empty_float
    return data


@wp.func
def _pose(poses: wp.array[wp.transform], body: int, local: wp.transform):
    result = local
    if body >= 0:
        result = poses[body] * local
    return result


@wp.func
def _endpoints(pose: wp.transform, half_length: float):
    return wp.transform_point(pose, wp.vec3(0.0, 0.0, -half_length)), wp.transform_point(
        pose, wp.vec3(0.0, 0.0, half_length)
    )


@wp.func
def _closest(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3):
    # Double intermediates reduce cancellation for nearly parallel rod segments.
    # Differentiate the same clamped branch used in forward, including s and t.
    u = wp.vec3d(a1) - wp.vec3d(a0)
    v = wp.vec3d(b1) - wp.vec3d(b0)
    r = wp.vec3d(a0) - wp.vec3d(b0)
    aa, bb, ab = wp.dot(u, u), wp.dot(v, v), wp.dot(u, v)
    ar, br = wp.dot(u, r), wp.dot(v, r)
    s, t = wp.float64(0.0), wp.float64(0.0)
    tiny = wp.float64(1.0e-24)
    if aa <= tiny:
        if bb > tiny:
            t = wp.clamp(br / bb, wp.float64(0.0), wp.float64(1.0))
    elif bb <= tiny:
        s = wp.clamp(-ar / aa, wp.float64(0.0), wp.float64(1.0))
    else:
        denominator = aa * bb - ab * ab
        if denominator > wp.float64(0.0):
            s = wp.clamp((ab * br - ar * bb) / denominator, wp.float64(0.0), wp.float64(1.0))
        t = (ab * s + br) / bb
        if t < wp.float64(0.0):
            t = wp.float64(0.0)
            s = wp.clamp(-ar / aa, wp.float64(0.0), wp.float64(1.0))
        elif t > wp.float64(1.0):
            t = wp.float64(1.0)
            s = wp.clamp((ab - ar) / aa, wp.float64(0.0), wp.float64(1.0))
    return a0 + float(s) * (a1 - a0), b0 + float(t) * (b1 - b0)


@wp.func
def _geometry(a: wp.transform, b: wp.transform, scale_a: wp.vec3, scale_b: wp.vec3, radius_a: float, radius_b: float):
    a0, a1 = _endpoints(a, scale_a[1])
    b0, b1 = _endpoints(b, scale_b[1])
    pa, pb = _closest(a0, a1, b0, b1)
    difference = pa - pb
    distance = wp.length(difference)
    normal = wp.normalize(difference)
    # A shared application point preserves angular momentum for pair friction.
    point = 0.5 * (pa + pb + (radius_b - radius_a) * normal)
    return distance - radius_a - radius_b, normal, point


@wp.func
def _shapes_geometry(data: RodContacts, pose_a: wp.transform, pose_b: wp.transform, a: int, b: int):
    if data.types[a] == GeoType.CAPSULE and data.types[b] == GeoType.CAPSULE:
        return _geometry(
            pose_a,
            pose_b,
            data.scale[a],
            data.scale[b],
            data.scale[a][0] + data.margin[a],
            data.scale[b][0] + data.margin[b],
        )
    capsule, environment = a, b
    pose, obstacle = pose_a, pose_b
    sign = float(1.0)
    if data.types[a] != GeoType.CAPSULE:
        capsule, environment = b, a
        pose, obstacle = pose_b, pose_a
        sign = -1.0
    gap, gradient, point = capsule_sdf(
        pose,
        obstacle,
        data.scale[capsule][1],
        data.scale[capsule][0] + data.margin[capsule],
        data.margin[environment],
        data.types[environment],
        data.scale[environment],
        data.sdf_index[environment],
        data.sdf_scale[environment],
        data.sdfs,
        data.samples,
        data.sdf_smoothing,
    )
    return gap, sign * gradient, point


@wp.func
def _body_shapes_geometry(data: RodContacts, body_a: wp.transform, body_b: wp.transform, a: int, b: int):
    # Compose shape offsets near a shared origin, retaining sub-mm clearances
    # without adding offsets to large world translations first.
    origin = wp.transform_get_translation(body_b)
    local_a = wp.transform(wp.transform_get_translation(body_a) - origin, wp.transform_get_rotation(body_a))
    local_b = wp.transform(wp.vec3(0.0), wp.transform_get_rotation(body_b))
    gap, normal, point = _shapes_geometry(
        data,
        local_a * data.transform[a],
        local_b * data.transform[b],
        a,
        b,
    )
    return gap, normal, origin + point


@wp.func
def _pair_geometry(data: RodContacts, poses: wp.array[wp.transform], a: int, b: int):
    return _body_shapes_geometry(
        data, _body_pose(poses, data.shape_body[a]), _body_pose(poses, data.shape_body[b]), a, b
    )


@wp.func
def _local_point(pose: wp.transform, point: wp.vec3):
    return wp.quat_rotate_inv(wp.transform_get_rotation(pose), point - wp.transform_get_translation(pose))


@wp.func
def _point_velocity(
    poses: wp.array[wp.transform], previous: wp.array[wp.transform], body: int, point: wp.vec3, dt: float
):
    velocity = wp.vec3(0.0)
    if body >= 0:
        now, old = poses[body], previous[body]
        local = _local_point(now, point)
        rotation_displacement = wp.quat_rotate(wp.transform_get_rotation(now), local) - wp.quat_rotate(
            wp.transform_get_rotation(old), local
        )
        velocity = (wp.transform_get_translation(now) - wp.transform_get_translation(old) + rotation_displacement) / dt
    return velocity


@wp.func
def _barrier(gap: float, activation: float, stiffness: float):
    offset = gap - activation
    logarithm = wp.log(gap / activation)
    force = stiffness * (2.0 * offset * logarithm + offset * offset / gap)
    hessian = -stiffness * (2.0 * logarithm + 4.0 * offset / gap - offset * offset / (gap * gap))
    return force, hessian


@wp.func
def _partner_slot(partners: wp.array[int], row: int, capacity: int, partner: int):
    # Warp aliases bare scalar assignments inside mutable loops. Copy the upper
    # bound so reducing it cannot change the row stride or final range check.
    lo, hi = int(0), int(capacity)
    while lo < hi:
        mid = (lo + hi) // 2
        value = partners[row * capacity + mid]
        if value >= 0 and value < partner:
            lo = mid + 1
        else:
            hi = mid
    result = int(-1)
    if lo < capacity and partners[row * capacity + lo] == partner:
        result = row * capacity + lo
    return result


@wp.func
def _friction_index(data: RodContacts, row: int, slot: int):
    other = data.neighbors[row, slot]
    index = row * data.neighbors.shape[1] + slot
    if data.movable[other] and other < row:
        index = _partner_slot(data.friction.partners, other, data.neighbors.shape[1], row)
    return index


@wp.func
def _friction_scale(length: float, limit: float, smoothing: float):
    """Round the projection's corner while preserving identity well inside the disk."""
    if limit <= 0.0:
        return 0.0
    if length <= (1.0 - smoothing) * limit:
        return 1.0
    if smoothing > 0.0 and length < (1.0 + smoothing) * limit:
        offset = length / limit - (1.0 - smoothing)
        return 1.0 - limit * offset * offset / (4.0 * smoothing * length)
    return limit / length


@wp.func
def _friction_projection(trial: wp.vec3, limit: float, smoothing: float):
    return _friction_scale(wp.length(trial), limit, smoothing) * trial


@wp.func
def _friction_limit_slope(length: float, limit: float, smoothing: float):
    """Sensitivity of the projected tangent magnitude to its Coulomb bound."""
    if limit <= 0.0 or length <= (1.0 - smoothing) * limit:
        return 0.0
    if smoothing > 0.0 and length < (1.0 + smoothing) * limit:
        ratio = length / limit
        lower = 1.0 - smoothing
        return (ratio - lower) * (ratio + lower) / (4.0 * smoothing)
    return 1.0


@wp.func
def _friction_activation(gap: float, activation: float, smoothing: float):
    if smoothing <= 0.0:
        return 1.0
    x = wp.clamp((1.0 - gap / activation) / smoothing, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.func
def _friction_trial(
    data: RodContacts, poses: wp.array[wp.transform], a: int, b: int, index: int, normal: wp.vec3, dt: float, gap: float
):
    xa = _pose(poses, data.shape_body[a], wp.transform_identity())
    xb = _pose(poses, data.shape_body[b], wp.transform_identity())
    offset_a = wp.transform_vector(xa, data.friction.anchor_a[index])
    offset_b = wp.transform_vector(xb, data.friction.anchor_b[index])
    delta = wp.transform_get_translation(xa) - wp.transform_get_translation(xb)
    slip = delta + (offset_a - offset_b)
    slip = slip - wp.dot(slip, normal) * normal
    multiplier = wp.transform_vector(xa, data.friction.multiplier[index])
    multiplier = multiplier - wp.dot(multiplier, normal) * normal
    inverse_mass = float(0.0)
    for side in range(2):
        shape = a if side == 0 else b
        body = data.shape_body[shape]
        if body >= 0:
            if (data.body_flags[body] & BodyFlags.KINEMATIC) == 0:
                inverse_mass = inverse_mass + data.inverse_mass[body]
    rho = wp.max(0.5 * (data.ke[a] + data.ke[b]), 1.0 / (wp.max(inverse_mass, 1.0e-12) * dt * dt))
    rho = rho * _friction_activation(gap, data.gap[a] + data.gap[b], data.friction_smoothing)
    point = wp.transform_get_translation(xb) + 0.5 * (delta + offset_a + offset_b)
    return multiplier + rho * slip, rho, point


@wp.func
def _pair_terms(
    data: RodContacts,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    a: int,
    b: int,
    index: int,
    dt: float,
):
    f, friction_force = wp.vec3(0.0), wp.vec3(0.0)
    h, friction_hessian = wp.mat33(0.0), wp.mat33(0.0)
    sdf_angular = wp.mat33(0.0)
    friction_point = wp.vec3(0.0)
    gap, gradient, point = _pair_geometry(data, poses, a, b)
    normal = wp.normalize(gradient)
    activation = data.gap[a] + data.gap[b]
    if gap < activation and gap > 0.0:
        ke = 0.5 * (data.ke[a] + data.ke[b])
        kd = 0.5 * (data.kd[a] + data.kd[b])
        mu = 0.5 * (data.mu[a] + data.mu[b])
        fn, kn = _barrier(gap, activation, ke)
        gradient_length = wp.length(gradient)
        fn = fn * gradient_length
        kn = kn * gradient_length * gradient_length
        velocity = _point_velocity(poses, previous, data.shape_body[a], point, dt) - _point_velocity(
            poses, previous, data.shape_body[b], point, dt
        )
        vn = wp.dot(normal, velocity)
        weight = (1.0 - gap / activation) * (1.0 - gap / activation)
        if vn < 0.0:
            fn = fn - kd * weight * vn
            kn = kn + kd * weight / dt
        # Soft-min witness motion contributes rotational curvature even when
        # its mean lever arm is zero (a capsule parallel to a flat face).
        # Bound the centerline variance by half_length squared. Omitting it
        # permits alternating endpoint torques and unstable finite sweeps.
        capsule, environment = a, b
        if data.types[a] != GeoType.CAPSULE:
            capsule, environment = b, a
        if (
            data.sdf_smoothing > 0.0
            and data.types[environment] != GeoType.CAPSULE
            and data.types[environment] != GeoType.SPHERE
        ):
            pose = _pose(poses, data.shape_body[capsule], data.transform[capsule])
            axis = wp.transform_vector(pose, wp.vec3(0.0, 0.0, 1.0))
            tangent_axis = wp.cross(axis, normal)
            sdf_angular = (fn * data.scale[capsule][1] * data.scale[capsule][1] / data.sdf_smoothing) * wp.outer(
                tangent_axis, tangent_axis
            )
        tangent = velocity - vn * normal
        speed = wp.sqrt(wp.dot(tangent, tangent) + data.epsilon * data.epsilon)
        f = fn * (normal - mu * tangent / speed)
        nn = wp.outer(normal, normal)
        # Lag the speed in the local friction matrix. Keeping the
        # tangential upper curvature prevents a rapidly moving tool
        # from taking an almost unregularized Newton step along slip.
        # The force is unchanged; all matrix dependencies remain on Tape.
        h = kn * nn + (mu * fn / (dt * speed)) * (wp.identity(3, float) - nn)
        friction_force = wp.vec3(0.0)
        friction_hessian = wp.mat33(0.0)
        friction_point = point
        if data.static_friction and mu * fn > 0.0:
            trial, rho, friction_point = _friction_trial(data, poses, a, b, index, normal, dt, gap)
            scale = _friction_scale(wp.length(trial), mu * fn, data.friction_smoothing)
            friction_force = -scale * trial
            # Retain a PSD upper metric along slip, as in the smooth mode.
            metric = rho * scale
            friction_hessian = metric * (wp.identity(3, float) - nn)
            f = fn * normal
            # The diagonal tangent metric omits the normal-to-tangent
            # sensitivity of the Coulomb bound. Stabilize that coupling
            # without changing forces or adding stiffness at zero contact.
            support = _friction_activation(gap, activation, data.friction_smoothing)
            sensitivity = _friction_limit_slope(wp.length(trial), mu * fn, data.friction_smoothing)
            stabilization = sensitivity * mu * fn / activation + sensitivity * sensitivity * mu * mu * kn * support
            h = kn * nn + stabilization * wp.identity(3, float)
    return f, friction_force, point, friction_point, h, friction_hessian, sdf_angular


@wp.func
def contact_terms(
    body: int,
    data: RodContacts,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    dt: float,
):
    force, torque = wp.vec3(0.0), wp.vec3(0.0)
    ll, al, aa = wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)
    center = wp.transform_point(poses[body], com[body])
    # A function boundary makes Warp replay the complete dynamic reduction.
    for entry in range(data.body_offsets[body], data.body_offsets[body + 1]):
        row = data.body_shapes[entry]
        for slot in range(data.counts[row]):
            other = data.neighbors[row, slot]
            a = data.shapes[wp.min(row, other)]
            b = data.shapes[wp.max(row, other)]
            index = int(0)
            if data.static_friction:
                index = _friction_index(data, row, slot)
            f, friction_force, point, friction_point, h, friction_hessian, sdf_angular = _pair_terms(
                data, poses, previous, a, b, index, dt
            )
            if data.shape_body[b] == body:
                f = -f
                friction_force = -friction_force
            lever = point - center
            skew = wp.skew(lever)
            force = force + f
            torque = torque + wp.cross(lever, f)
            ll = ll + h
            al = al + skew * h
            aa = aa - skew * h * skew
            if data.types[data.shapes[row]] == GeoType.CAPSULE:
                aa = aa + sdf_angular
            if data.static_friction:
                lever_f = friction_point - center
                skew_f = wp.skew(lever_f)
                force = force + friction_force
                torque = torque + wp.cross(lever_f, friction_force)
                ll = ll + friction_hessian
                al = al + skew_f * friction_hessian
                aa = aa - skew_f * friction_hessian * skew_f
    return force, torque, ll, al, aa


@wp.kernel
def contact_wrenches(
    data: RodContacts,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    dt: float,
    output: wp.array[wp.spatial_vector],
):
    row = wp.tid()
    for slot in range(data.counts[row]):
        other = data.neighbors[row, slot]
        # Static/kinematic rows have no neighbors. Count dynamic pairs once.
        if not data.movable[other] or row < other:
            a = data.shapes[wp.min(row, other)]
            b = data.shapes[wp.max(row, other)]
            index = int(0)
            if data.static_friction:
                index = _friction_index(data, row, slot)
            normal, tangent, point, friction_point, _h, _ht, _ha = _pair_terms(data, poses, previous, a, b, index, dt)
            for side in range(2):
                body = data.shape_body[a]
                sign = float(1.0)
                if side == 1:
                    body = data.shape_body[b]
                    sign = -1.0
                if body >= 0:
                    center = wp.transform_point(poses[body], com[body])
                    torque = wp.cross(point - center, normal) + wp.cross(friction_point - center, tangent)
                    wp.atomic_add(output, body, sign * wp.spatial_vector(normal + tangent, torque))


@wp.func
def _interpolate(start: wp.transform, end: wp.transform, fraction: float):
    q0 = wp.normalize(wp.transform_get_rotation(start))
    q1 = wp.normalize(wp.transform_get_rotation(end))
    half = 0.5 * fraction * rotation_log(wp.quat_inverse(q0) * q1)
    squared = wp.dot(half, half)
    sine_scale, cosine = 1.0 - squared / 6.0, 1.0 - squared / 2.0
    if squared > 1.0e-12:
        angle = wp.sqrt(squared)
        sine_scale, cosine = wp.sin(angle) / angle, wp.cos(angle)
    v = sine_scale * half
    # Constant-speed rotation ensures that truncating a motion preserves its
    # checked path, including simultaneous translation. The series preserves
    # the rotation derivative at identity without a normalized-axis singularity.
    rotation = wp.normalize(q0 * wp.quat(v[0], v[1], v[2], cosine))
    position = (1.0 - fraction) * wp.transform_get_translation(start) + fraction * wp.transform_get_translation(end)
    return wp.transform(position, rotation)


@wp.func
def _motion_bound(start: wp.transform, end: wp.transform, local: wp.transform, half_length: float):
    q0 = wp.normalize(wp.transform_get_rotation(start))
    q1 = wp.normalize(wp.transform_get_rotation(end))
    angular = wp.length(rotation_log(wp.quat_inverse(q0) * q1))
    p0, p1 = _endpoints(local, half_length)
    radius = wp.max(wp.length(p0), wp.length(p1))
    return wp.length(wp.transform_get_translation(end) - wp.transform_get_translation(start)) + angular * radius


@wp.func
def _body_pose(poses: wp.array[wp.transform], body: int):
    result = wp.transform_identity()
    if body >= 0:
        result = poses[body]
    return result


@wp.func
def _pair_motion_bound(data: RodContacts, start: wp.array[wp.transform], end: wp.array[wp.transform], a: int, b: int):
    capsule, obstacle = a, b
    if data.types[a] != GeoType.CAPSULE:
        capsule, obstacle = b, a
    a0, a1 = _body_pose(start, data.shape_body[capsule]), _body_pose(end, data.shape_body[capsule])
    b0, b1 = _body_pose(start, data.shape_body[obstacle]), _body_pose(end, data.shape_body[obstacle])
    bound = _motion_bound(a0, a1, data.transform[capsule], data.scale[capsule][1])
    if data.types[obstacle] == GeoType.CAPSULE:
        return bound + _motion_bound(b0, b1, data.transform[obstacle], data.scale[obstacle][1])
    # Bound centerline speed in the moving obstacle's frame. In particular,
    # rotating planes need the capsule's distance from the obstacle body origin,
    # not the obstacle's own (possibly zero) shape extent.
    p0, p1 = _endpoints(data.transform[capsule], data.scale[capsule][1])
    radius = wp.max(wp.length(p0), wp.length(p1))
    separation = (
        wp.max(
            wp.length(wp.transform_get_translation(a0) - wp.transform_get_translation(b0)),
            wp.length(wp.transform_get_translation(a1) - wp.transform_get_translation(b1)),
        )
        + radius
    )
    angle = wp.length(rotation_log(wp.quat_inverse(wp.transform_get_rotation(b0)) * wp.transform_get_rotation(b1)))
    bound = bound + wp.length(wp.transform_get_translation(b1) - wp.transform_get_translation(b0)) + angle * separation
    sdf = data.sdf_index[obstacle]
    if sdf >= 0:
        bound = bound * data.sdfs[sdf].lipschitz
    return bound


@wp.kernel(enable_backward=False)
def _bounds(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    swept: bool,
    finite_environment: bool,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
):
    row = wp.tid()
    shape = data.shapes[row]
    kind = data.types[shape]
    if kind != GeoType.CAPSULE and (
        not finite_environment or kind == GeoType.PLANE or kind == GeoType.MESH or kind == GeoType.CONVEX_MESH
    ):
        # Environment fields are always considered within their world. This
        # includes infinite planes and conservative nonuniformly scaled grids.
        lower[row] = wp.vec3(-1.0e20)
        upper[row] = wp.vec3(1.0e20)
        return
    local = data.transform[shape]
    body = data.shape_body[shape]
    a = _body_pose(start, body)
    b = _body_pose(end, body)
    if kind != GeoType.CAPSULE:
        env_extent = data.scale[shape]
        if kind == GeoType.SPHERE:
            env_extent = wp.vec3(env_extent[0])
        elif kind == GeoType.CYLINDER:
            env_extent = wp.vec3(env_extent[0], env_extent[0], env_extent[1])
        padding = data.margin[shape] + data.gap[shape]
        if swept and body >= 0:
            radius = wp.length(wp.transform_get_translation(local)) + wp.length(env_extent) + padding
            lower[row] = wp.min(wp.transform_get_translation(a), wp.transform_get_translation(b)) - wp.vec3(radius)
            upper[row] = wp.max(wp.transform_get_translation(a), wp.transform_get_translation(b)) + wp.vec3(radius)
        else:
            pose = a * local
            rotation = wp.transform_get_rotation(pose)
            world_env_extent = (
                wp.abs(wp.quat_rotate(rotation, wp.vec3(env_extent[0], 0.0, 0.0)))
                + wp.abs(wp.quat_rotate(rotation, wp.vec3(0.0, env_extent[1], 0.0)))
                + wp.abs(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, env_extent[2])))
                + wp.vec3(padding)
            )
            lower[row] = wp.transform_get_translation(pose) - world_env_extent
            upper[row] = wp.transform_get_translation(pose) + world_env_extent
        return
    radius = data.scale[shape][0] + data.margin[shape] + data.gap[shape]
    # Include both conservative SDF offsets before culling finite obstacles.
    # Grid fields remain unbounded here, so their Lipschitz allowance cannot
    # invalidate the finite analytic-shape bounds.
    if finite_environment:
        radius += data.scale[shape][1] / float(data.samples) + data.sdf_smoothing * wp.log(float(data.samples + 1))
    p0, p1 = _endpoints(a * local, data.scale[shape][1])
    lo, hi = wp.min(p0, p1) - wp.vec3(radius), wp.max(p0, p1) + wp.vec3(radius)
    if swept:
        l0, l1 = _endpoints(local, data.scale[shape][1])
        extent = radius + wp.max(wp.length(l0), wp.length(l1))
        lo = wp.min(wp.transform_get_translation(a), wp.transform_get_translation(b)) - wp.vec3(extent)
        hi = wp.max(wp.transform_get_translation(a), wp.transform_get_translation(b)) + wp.vec3(extent)
    lower[row] = lo
    upper[row] = hi


@wp.func
def _allowed(
    a: int,
    b: int,
    bodies: wp.array[int],
    worlds: wp.array[int],
    groups: wp.array[int],
    excluded: wp.array[wp.int64],
    shape_count: int,
):
    allowed = a != b and (bodies[a] < 0 or bodies[a] != bodies[b]) and (bodies[a] >= 0 or bodies[b] >= 0)
    allowed = allowed and (worlds[a] == worlds[b] or worlds[a] == -1 or worlds[b] == -1)
    ga, gb = groups[a], groups[b]
    allowed = allowed and ga != 0 and gb != 0 and ((ga > 0 and ga == gb) or (ga != gb and (ga < 0 or gb < 0)))
    key = wp.int64(wp.min(a, b)) * wp.int64(shape_count) + wp.int64(wp.max(a, b))
    lo, hi = int(0), excluded.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if excluded[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < excluded.shape[0]:
        allowed = allowed and excluded[lo] != key
    return allowed


@wp.kernel(enable_backward=False)
def _candidates(
    data: RodContacts,
    bvh: wp.uint64,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    worlds: wp.array[int],
    groups: wp.array[int],
    excluded: wp.array[wp.int64],
    error: wp.array[int],
):
    row = wp.tid()
    if not data.movable[row]:
        data.counts[row] = 0
        return
    shape = data.shapes[row]
    count = int(0)
    query = wp.bvh_query_aabb(bvh, lower[row], upper[row])
    other = int(0)
    while wp.bvh_query_next(query, other):
        if (data.movable[row] or data.movable[other]) and _allowed(
            shape, data.shapes[other], data.shape_body, worlds, groups, excluded, data.shape_body.shape[0]
        ):
            if count < data.neighbors.shape[1]:
                data.neighbors[row, count] = other
            else:
                wp.atomic_max(error, 0, 1)
            count = count + 1
    count = wp.min(count, data.neighbors.shape[1])
    # Stable summation and replay order regardless of BVH traversal order.
    for i in range(1, count):
        value = data.neighbors[row, i]
        j = i - 1
        while j >= 0:
            if data.neighbors[row, j] <= value:
                break
            data.neighbors[row, j + 1] = data.neighbors[row, j]
            j = j - 1
        data.neighbors[row, j + 1] = value
    data.counts[row] = count


@wp.kernel(enable_backward=False)
def _pair_neighbors(data: RodContacts, pairs: wp.array[wp.vec2i], count: wp.array[int], error: wp.array[int]):
    i = wp.tid()
    if count[0] > pairs.shape[0]:
        wp.atomic_max(error, 0, 1)
    if i < wp.min(count[0], pairs.shape[0]):
        pair = pairs[i]
        for side in range(2):
            row, other = pair[side], pair[1 - side]
            if data.movable[row]:
                slot = wp.atomic_add(data.counts, row, 1)
                if slot < data.neighbors.shape[1]:
                    data.neighbors[row, slot] = other
                else:
                    wp.atomic_max(error, 0, 1)


@wp.kernel(enable_backward=False)
def _sort_neighbors(data: RodContacts):
    row = wp.tid()
    count = wp.min(data.counts[row], data.neighbors.shape[1])
    for i in range(1, count):
        value = data.neighbors[row, i]
        j = i - 1
        while j >= 0:
            if data.neighbors[row, j] <= value:
                break
            data.neighbors[row, j + 1] = data.neighbors[row, j]
            j = j - 1
        data.neighbors[row, j + 1] = value
    data.counts[row] = count


@wp.kernel(enable_backward=False)
def _check_gaps(data: RodContacts, poses: wp.array[wp.transform], error: wp.array[int]):
    row = wp.tid()
    for slot in range(data.counts[row]):
        other = data.neighbors[row, slot]
        if other > row or not data.movable[other]:
            gap, _normal, _point = _pair_geometry(data, poses, data.shapes[row], data.shapes[other])
            if gap <= 0.0 or not wp.isfinite(gap):
                wp.atomic_max(error, 0, 2)


@wp.func
def _initial_fraction(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    row: int,
    slot: int,
):
    value = float(1.0)
    bound, reserve = float(0.0), float(0.0)
    if slot < data.counts[row]:
        other = data.neighbors[row, slot]
        if other > row or not data.movable[other]:
            a, b = data.shapes[row], data.shapes[other]
            bound = _pair_motion_bound(data, start, end, a, b)
            gap, _normal, _point = _pair_geometry(data, start, a, b)
            reserve = 0.1 * gap
            if bound > 1.0e-12:
                value = 0.0
    return wp.vec2(bound, reserve), value


@wp.kernel
def _fractions(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion: wp.array2d[wp.vec2],
    fractions: wp.array2d[float],
):
    row, slot = wp.tid()
    bound, fraction = _initial_fraction(data, start, end, row, slot)
    motion[row, slot] = bound
    fractions[row, slot] = fraction


@wp.kernel
def _active_initial_fraction(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion_seed: wp.array2d[wp.vec2],
    fraction_seed: wp.array2d[float],
    motion: wp.array2d[wp.vec2],
    fractions: wp.array2d[float],
):
    row, slot = wp.tid()
    seed = motion_seed[row, slot]
    if seed[0] != 0.0 or seed[1] != 0.0 or fraction_seed[row, slot] != 0.0:
        bound, fraction = _initial_fraction(data, start, end, row, slot)
        motion[row, slot] = bound
        fractions[row, slot] = fraction


@wp.func
def _fraction_pair_step(
    data: RodContacts,
    a: int,
    b: int,
    start_a: wp.transform,
    end_a: wp.transform,
    start_b: wp.transform,
    end_b: wp.transform,
    motion: wp.vec2,
    fraction: float,
):
    result = fraction
    if fraction < 1.0:
        pose_a = _interpolate(start_a, end_a, fraction)
        pose_b = _interpolate(start_b, end_b, fraction)
        gap, _normal, _point = _body_shapes_geometry(data, pose_a, pose_b, a, b)
        bound, reserve = motion[0], motion[1]
        result = wp.min(1.0, fraction + 0.8 * wp.max(gap - reserve, 0.0) / bound)
    return result


@wp.func
def _fraction_step(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    row: int,
    slot: int,
    motion: wp.vec2,
    fraction: float,
):
    result = fraction
    if fraction < 1.0:
        other = data.neighbors[row, slot]
        a, b = data.shapes[row], data.shapes[other]
        result = _fraction_pair_step(
            data,
            a,
            b,
            _body_pose(start, data.shape_body[a]),
            _body_pose(end, data.shape_body[a]),
            _body_pose(start, data.shape_body[b]),
            _body_pose(end, data.shape_body[b]),
            motion,
            fraction,
        )
    return result


@wp.kernel
def _advance_fractions(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion: wp.array2d[wp.vec2],
    previous: wp.array2d[float],
    output: wp.array2d[float],
):
    row, slot = wp.tid()
    output[row, slot] = _fraction_step(data, start, end, row, slot, motion[row, slot], previous[row, slot])


@wp.kernel(enable_backward=False)
def _advance_all_fractions(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion: wp.array2d[wp.vec2],
    initial: wp.array2d[float],
    history: wp.array3d[float],
    output: wp.array2d[float],
):
    row, slot = wp.tid()
    fraction = initial[row, slot]
    history[0, row, slot] = fraction
    # A dynamic loop keeps SDF geometry from being inlined sixteen times.
    for iteration in range(history.shape[0] - 1):
        fraction = _fraction_step(data, start, end, row, slot, motion[row, slot], fraction)
        history[iteration + 1, row, slot] = fraction
    output[row, slot] = fraction


@wp.kernel
def _advance_active_fraction(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion: wp.array2d[wp.vec2],
    previous: wp.array2d[float],
    seed: wp.array2d[float],
    output: wp.array2d[float],
):
    # Used only for the adjoint replay. The world argmin seeds at most one
    # pair; replaying geometry for zero-seeded pairs cannot contribute a VJP.
    row, slot = wp.tid()
    if seed[row, slot] != 0.0:
        output[row, slot] = _fraction_step(data, start, end, row, slot, motion[row, slot], previous[row, slot])


@wp.kernel(enable_backward=False)
def _advance_fixed_geometry_adjoint(
    data: RodContacts,
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    motion: wp.array2d[wp.vec2],
    history: wp.array3d[float],
    output_gradient: wp.array2d[float],
    start_gradient: wp.array2d[float],
    end_gradient: wp.array2d[float],
    motion_gradient: wp.array2d[wp.vec2],
    initial_gradient: wp.array2d[float],
):
    row, slot = wp.tid()
    seed = output_gradient[row, slot]
    # Pairs that never advance have no pose or bound dependence.
    if seed == 0.0 or history[0, row, slot] >= 1.0:
        return
    other = data.neighbors[row, slot]
    a, b = data.shapes[row], data.shapes[other]
    body_a, body_b = data.shape_body[a], data.shape_body[b]
    start_a, end_a = _body_pose(start, body_a), _body_pose(end, body_a)
    start_b, end_b = _body_pose(start, body_b), _body_pose(end, body_b)
    # These are explicit VJP updates over immutable saved primal fractions,
    # not automatic differentiation of a loop with mutable intermediates.
    for offset in range(history.shape[0] - 1):
        iteration = history.shape[0] - 2 - offset
        fraction = history[iteration, row, slot]
        if seed != 0.0 and fraction < 1.0:
            _data, _a, _b, ds_a, de_a, ds_b, de_b, dm, df = wp.grad(_fraction_pair_step)(
                data, a, b, start_a, end_a, start_b, end_b, motion[row, slot], fraction
            )
            for axis in range(7):
                if body_a >= 0:
                    if start_gradient:
                        wp.atomic_add(start_gradient, body_a, axis, seed * ds_a[axis])
                    if end_gradient:
                        wp.atomic_add(end_gradient, body_a, axis, seed * de_a[axis])
                if body_b >= 0:
                    if start_gradient:
                        wp.atomic_add(start_gradient, body_b, axis, seed * ds_b[axis])
                    if end_gradient:
                        wp.atomic_add(end_gradient, body_b, axis, seed * de_b[axis])
            wp.atomic_add(motion_gradient, row, slot, seed * dm)
            seed *= df
    initial_gradient[row, slot] += seed


@wp.kernel(enable_backward=False)
def _fraction_adjoint(source: wp.array2d[float], history: wp.array3d[float], initial: wp.array2d[float], seed: bool):
    row, slot = wp.tid()
    if seed:
        history[history.shape[0] - 1, row, slot] += source[row, slot]
    else:
        initial[row, slot] += history[0, row, slot]


@wp.kernel(enable_backward=False)
def _argmin(data: RodContacts, worlds: wp.array[int], fractions: wp.array2d[float], indices: wp.array[wp.vec2i]):
    world = wp.tid() - 1
    best = float(1.0)
    index = wp.vec2i(-1, -1)
    for entry in range(data.world_offsets[world + 1], data.world_offsets[world + 2]):
        row = data.world_shapes[entry]
        a = data.shapes[row]
        for slot in range(data.counts[row]):
            b = data.shapes[data.neighbors[row, slot]]
            if (worlds[a] == world or worlds[b] == world) and fractions[row, slot] < best:
                best = fractions[row, slot]
                index = wp.vec2i(row, slot)
    indices[world + 1] = index


@wp.kernel
def _apply_fraction(
    start: wp.array[wp.transform],
    end: wp.array[wp.transform],
    worlds: wp.array[int],
    indices: wp.array[wp.vec2i],
    fractions: wp.array2d[float],
    output: wp.array[wp.transform],
):
    body = wp.tid()
    index = indices[worlds[body] + 1]
    fraction = float(1.0)
    if index[0] >= 0:
        fraction = fractions[index[0], index[1]]
    output[body] = _interpolate(start[body], end[body], fraction)


class CapsuleContact:
    """Own immutable topology and build bounded candidate lists per update."""

    def __init__(
        self, model, *, capacity: int, friction_epsilon: float, sdf_samples: int = 16, sdf_smoothing: float = 0.0
    ):
        self._finite_environment_bounds = True
        if capacity < 1 or not np.isfinite(friction_epsilon) or friction_epsilon <= 0.0:
            raise ValueError("Cosserat contact requires positive contact capacity and friction_epsilon.")
        flags = model.shape_flags.numpy()
        groups = model.shape_collision_group.numpy()
        shapes = np.flatnonzero(((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0) & (groups != 0)).astype(np.int32)
        if not isinstance(sdf_samples, int) or sdf_samples < 1:
            raise ValueError("cosserat_sdf_samples must be a positive integer.")
        kinds = model.shape_type.numpy()
        bodies = model.shape_body.numpy()
        body_world = model.body_world.numpy()
        dynamic = (model.body_inv_mass.numpy() > 0) & ((model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) == 0)
        movable = np.array([bodies[s] >= 0 and dynamic[bodies[s]] for s in shapes], dtype=bool)
        supported = (
            GeoType.CAPSULE,
            GeoType.PLANE,
            GeoType.SPHERE,
            GeoType.BOX,
            GeoType.CYLINDER,
            GeoType.MESH,
            GeoType.CONVEX_MESH,
        )
        if any(kinds[s] not in supported for s in shapes) or np.any(kinds[shapes[movable]] != GeoType.CAPSULE):
            raise ValueError("Cosserat contact requires dynamic CAPSULE shapes and supported SDF environments.")
        for name in ("shape_gap", "shape_material_ke", "shape_material_kd", "shape_material_mu", "shape_margin"):
            values = getattr(model, name).numpy()[shapes]
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"Cosserat contact requires finite nonnegative {name}.")
        scale = model.shape_scale.numpy()[shapes]
        if not np.all(np.isfinite(scale)):
            raise ValueError("Cosserat contact requires finite shape scales.")
        for s, size in zip(shapes, scale, strict=True):
            kind = kinds[s]
            if kind == GeoType.PLANE:
                if size[0] > 0 or size[1] > 0:
                    raise ValueError("Cosserat SDF planes must be infinite; use a box for a finite platform.")
            elif kind in (GeoType.CAPSULE, GeoType.CYLINDER, GeoType.SPHERE):
                if size[0] <= 0 or size[1] < 0 or (kind == GeoType.CYLINDER and size[2] > 0):
                    raise ValueError(
                        "Cosserat contact requires positive radii, nonnegative lengths and no barrel cylinders."
                    )
            elif np.any(size <= 0):
                raise ValueError("Cosserat SDF boxes and meshes require positive scales.")
        if np.any(model.shape_gap.numpy()[shapes] <= 0) or np.any(model.shape_material_ke.numpy()[shapes] <= 0):
            raise ValueError("Cosserat contact requires positive shape gap and material stiffness.")
        if np.any(body_world[dynamic] == -1) and np.any(body_world[dynamic] >= 0):
            raise ValueError("Cosserat contact cannot mix global dynamic bodies with world-specific dynamic bodies.")
        self.model, self.capacity = model, capacity
        self.data = RodContacts()
        self.data.friction = empty_friction(model.device)
        self.data.inverse_mass = model.body_inv_mass
        self.data.body_flags = model.body_flags
        self.data.shapes = wp.array(shapes, dtype=int, device=model.device)
        self.data.movable = wp.array(movable, dtype=bool, device=model.device)
        self.data.types = model.shape_type
        self.data.sdf_index, self.data.sdf_scale, self.data.sdfs, self.grids = build_grids(model, shapes)
        if not np.isfinite(sdf_smoothing) or sdf_smoothing < 0:
            raise ValueError("cosserat_sdf_smoothing must be finite and nonnegative.")
        self.data.sdf_smoothing = sdf_smoothing
        self.data.samples = sdf_samples
        worlds = model.shape_world.numpy()[shapes]
        world_shapes = [[] for _ in range(model.world_count + 1)]
        for row in np.flatnonzero(movable):
            world_shapes[worlds[row] + 1].append(row)
        self.data.world_offsets = wp.array(
            np.cumsum([0, *(len(rows) for rows in world_shapes)], dtype=np.int32), dtype=int, device=model.device
        )
        self.data.world_shapes = wp.array(
            [row for rows in world_shapes for row in rows], dtype=int, device=model.device
        )
        body_shapes = [[] for _ in range(model.body_count)]
        for row, shape in enumerate(shapes):
            if bodies[shape] >= 0:
                body_shapes[bodies[shape]].append(row)
        offsets = np.cumsum([0, *(len(rows) for rows in body_shapes)], dtype=np.int32)
        self.data.body_offsets = wp.array(offsets, dtype=int, device=model.device)
        self.data.body_shapes = wp.array([row for rows in body_shapes for row in rows], dtype=int, device=model.device)
        self.data.shape_body = model.shape_body
        for field, attr in (
            ("transform", "shape_transform"),
            ("scale", "shape_scale"),
            ("margin", "shape_margin"),
            ("gap", "shape_gap"),
            ("ke", "shape_material_ke"),
            ("kd", "shape_material_kd"),
            ("mu", "shape_material_mu"),
        ):
            setattr(self.data, field, getattr(model, attr))
        self.data.epsilon = friction_epsilon
        self.excluded = wp.array(
            sorted(a * model.shape_count + b for a, b in model.shape_collision_filter_pairs),
            dtype=wp.int64,
            device=model.device,
        )
        # Spatially overlapping worlds must not share a BVH traversal. Reuse
        # Newton's segmented SAP and retain the smaller BVH path for one world.
        self.sap = BroadPhaseSAP(worlds, device=model.device) if model.world_count > 1 else None
        n = len(shapes)
        self.lower = wp.empty(n, dtype=wp.vec3, device=model.device)
        self.upper = wp.empty_like(self.lower)
        self.error = wp.zeros(1, dtype=int, device=model.device)
        self._forward_buffers = {}
        self.bvh = None
        if self.sap is not None:
            self.pairs = wp.empty(max(1, int(movable.sum()) * capacity), dtype=wp.vec2i, device=model.device)
            self.pair_count = wp.zeros(1, dtype=int, device=model.device)
            self.worlds = wp.array(worlds, dtype=int, device=model.device)
            self.groups = wp.array(groups[shapes], dtype=int, device=model.device)
            self.bodies = wp.array(np.where(movable, bodies[shapes], -1), dtype=int, device=model.device)
            compact = {int(shape): row for row, shape in enumerate(shapes)}
            self.filter_pairs = wp.array(
                sorted(
                    (compact[a], compact[b])
                    for a, b in model.shape_collision_filter_pairs
                    if a in compact and b in compact
                ),
                dtype=wp.vec2i,
                device=model.device,
            )
            self.no_gap = wp.empty(0, dtype=float, device=model.device)

    def _buffer(self, name, shape, dtype, *, requires_grad=False):
        if requires_grad or wp._src.context.runtime.tape is not None:
            return wp.empty(shape, dtype=dtype, device=self.model.device, requires_grad=requires_grad)
        result = self._forward_buffers.get(name)
        if result is None:
            result = wp.empty(shape, dtype=dtype, device=self.model.device)
            self._forward_buffers[name] = result
        return result

    def candidates(self, start, end=None, *, validate=False):
        """Use swept bounds when end is supplied; never differentiate integer selection."""
        data = RodContacts()
        for name in (
            "shapes",
            "body_offsets",
            "body_shapes",
            "world_offsets",
            "world_shapes",
            "movable",
            "shape_body",
            "types",
            "sdf_index",
            "sdf_scale",
            "sdfs",
            "samples",
            "sdf_smoothing",
            "transform",
            "scale",
            "margin",
            "gap",
            "ke",
            "kd",
            "mu",
            "epsilon",
            "friction",
            "inverse_mass",
            "body_flags",
        ):
            setattr(data, name, getattr(self.data, name))
        n = data.shapes.size
        device = self.model.device
        data.neighbors = self._buffer("neighbors", (n, self.capacity), int)
        data.counts = self._buffer("counts", n, int)
        data.counts.zero_()
        if not n:
            return data
        lower, upper = self.lower, self.upper
        wp.launch(
            _bounds,
            n,
            inputs=[data, start, start if end is None else end, end is not None, self._finite_environment_bounds],
            outputs=[lower, upper],
            device=device,
            record_tape=False,
        )
        error = self.error
        # Captured queries latch errors until the caller checks the entire
        # segment. A later successful query must not hide an earlier overflow.
        if not device.is_capturing:
            error.zero_()
        if self.sap is None:
            if self.bvh is None:
                if device.is_capturing:
                    raise RuntimeError("Warm up Cosserat contact with an eager step before CUDA capture.")
                self.bvh = wp.Bvh(lower, upper)
            else:
                self.bvh.refit()
            wp.launch(
                _candidates,
                n,
                inputs=[
                    data,
                    self.bvh.id,
                    lower,
                    upper,
                    self.model.shape_world,
                    self.model.shape_collision_group,
                    self.excluded,
                ],
                outputs=[error],
                device=device,
                record_tape=False,
            )
        else:
            self.sap.launch(
                lower,
                upper,
                self.no_gap,
                self.groups,
                self.worlds,
                n,
                self.pairs,
                self.pair_count,
                device=device,
                filter_pairs=self.filter_pairs,
                shape_body=self.bodies,
                body_flags=self.model.body_flags,
                include_static_kinematic_pairs=False,
            )
            wp.launch(
                _pair_neighbors,
                self.pairs.size,
                inputs=[data, self.pairs, self.pair_count],
                outputs=[error],
                device=device,
                record_tape=False,
            )
            wp.launch(_sort_neighbors, n, inputs=[data], device=device, record_tape=False)
        if validate:
            wp.launch(_check_gaps, n, inputs=[data, start], outputs=[error], device=device, record_tape=False)
        if not device.is_capturing:
            self.check_status()
        return data

    def check_status(self):
        status = int(self.error.numpy()[0])
        self.error.zero_()
        if status == 1:
            raise RuntimeError("Cosserat contact candidate overflow; increase rigid_body_contact_buffer_size.")
        if status == 2:
            raise ValueError(
                "Cosserat barrier contact requires strictly separated initial surfaces (positive conservative SDF clearance)."
            )

    def limit(self, start, end, *, requires_grad, differentiate_geometry=True):
        data = self.candidates(start, end)
        if not data.shapes.size:
            return end
        device = self.model.device
        geometry_grad = requires_grad and differentiate_geometry
        fractions = self._buffer("initial", (data.shapes.size, self.capacity), float, requires_grad=geometry_grad)
        motion = self._buffer("motion", fractions.shape, wp.vec2, requires_grad=geometry_grad)
        indices = self._buffer("indices", self.model.world_count + 1, wp.vec2i)
        initial = fractions
        wp.launch(
            _fractions,
            fractions.shape,
            inputs=[data, start, end],
            outputs=[motion, initial],
            device=device,
            record_tape=False,
        )
        tape = wp._src.context.runtime.tape
        if tape is not None and geometry_grad:

            def initial_backward():
                wp.launch(
                    _active_initial_fraction,
                    initial.shape,
                    inputs=[data, start, end, motion.grad, initial.grad],
                    outputs=[motion, initial],
                    adj_inputs=[tape.get_adjoint(data), tape.get_adjoint(start), tape.get_adjoint(end), None, None],
                    adj_outputs=[motion.grad, initial.grad],
                    adjoint=True,
                    device=device,
                )

            arrays = [start, end, motion, initial, *self.gradient_arrays()]
            tape.record_func(initial_backward, [array for array in arrays if array.requires_grad])
        fixed_geometry = not any(array.requires_grad for array in self.gradient_arrays())
        history = self._buffer(
            "history", (17, *fractions.shape), float, requires_grad=geometry_grad and not fixed_geometry
        )
        fractions = self._buffer("fractions", initial.shape, float, requires_grad=geometry_grad)
        wp.launch(
            _advance_all_fractions,
            fractions.shape,
            inputs=[data, start, end, motion, initial],
            outputs=[history, fractions],
            device=device,
            record_tape=False,
        )
        if tape is not None and geometry_grad:

            def backward():
                if fixed_geometry:
                    wp.launch(
                        _advance_fixed_geometry_adjoint,
                        fractions.shape,
                        inputs=[
                            data,
                            start,
                            end,
                            motion,
                            history,
                            fractions.grad,
                            None if start.grad is None else start.grad.view(float),
                            None if end.grad is None else end.grad.view(float),
                            motion.grad,
                            initial.grad,
                        ],
                        device=device,
                    )
                    return
                wp.launch(
                    _fraction_adjoint,
                    fractions.shape,
                    inputs=[fractions.grad, history.grad, initial.grad, True],
                    device=device,
                )
                adjoints = [tape.get_adjoint(value) for value in (data, start, end, motion)]
                # Reverse the identical sixteen finite updates. The stored
                # fractions avoid differentiating a loop with overwritten AD
                # locals, and keep arbitrary shape/material gradients intact.
                for iteration in reversed(range(16)):
                    previous, following = history[iteration], history[iteration + 1]
                    wp.launch(
                        _advance_active_fraction,
                        fractions.shape,
                        inputs=[data, start, end, motion, previous, following.grad],
                        outputs=[following],
                        adj_inputs=[*adjoints, previous.grad, None],
                        adj_outputs=[following.grad],
                        adjoint=True,
                        device=device,
                    )
                wp.launch(
                    _fraction_adjoint,
                    fractions.shape,
                    inputs=[fractions.grad, history.grad, initial.grad, False],
                    device=device,
                )

            arrays = [start, end, motion, initial, history, fractions, *self.gradient_arrays()]
            tape.record_func(backward, [array for array in arrays if array.requires_grad])
        wp.launch(
            _argmin,
            indices.size,
            inputs=[data, self.model.shape_world, fractions],
            outputs=[indices],
            device=device,
            record_tape=False,
        )
        output = self._buffer("poses_0", end.shape, end.dtype, requires_grad=requires_grad)
        if output.ptr in (start.ptr, end.ptr):
            output = self._buffer("poses_1", end.shape, end.dtype, requires_grad=requires_grad)
        wp.launch(
            _apply_fraction,
            output.size,
            inputs=[start, end, self.model.body_world, indices, fractions],
            outputs=[output],
            device=device,
        )
        return output

    def gradient_arrays(self):
        return [
            self.data.transform,
            self.data.scale,
            self.data.margin,
            self.data.gap,
            self.data.ke,
            self.data.kd,
            self.data.mu,
        ]
