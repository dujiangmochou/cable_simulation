# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded dynamic plug servo; contacts remain ordinary VBD constraints."""

import warp as wp


@wp.func
def smooth(value: float):
    u = wp.clamp(value, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


@wp.kernel
def control(
    counter: wp.array[int],
    dt: float,
    controls: wp.array[float],
    start_z: float,
    seat_z: float,
    socket: wp.transform,
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    com: wp.array[wp.vec3],
    linear_drag: float,
    angular_drag: float,
    forces: wp.array[wp.spatial_vector],
    drive: wp.array[wp.spatial_vector],
    target_pose: wp.array[wp.transform],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    v, w = wp.spatial_top(velocity[i]), wp.spatial_bottom(velocity[i])
    f = -linear_drag * mass[i] * v
    moment = -angular_drag * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, w))
    if i == 0:
        drive[0] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
    if i == 0 and controls[4] > -0.5:
        time = float(counter[0] + 1) * dt
        fraction = controls[0]
        if controls[4] > 0.5:
            phase = time - 4.0 * wp.floor(time / 4.0)
            fraction = smooth((phase - 0.25) / 1.5)
            if phase > 2.25:
                fraction = 1.0 - smooth((phase - 2.25) / 1.5)
        p = wp.transform_point(socket, wp.vec3(controls[1], controls[2], start_z + (seat_z - start_z) * fraction))
        target_q = wp.transform_get_rotation(socket) * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), controls[3])
        target_pose[0] = wp.transform(p, target_q)
        actual_com = wp.transform_point(poses[i], com[i])
        desired_com = p + wp.quat_rotate(target_q, com[i])
        # Backward-Euler PD keeps the bounded drive stiff enough to overcome
        # connector resistance without destabilizing light plugs.
        stiffness, damping = 1.0e8, 20000.0
        f = (
            mass[i]
            * (stiffness * (desired_com - actual_com) - damping * v)
            / (1.0 + damping * dt + stiffness * dt * dt)
        )
        dq = target_q * wp.quat_inverse(q)
        if dq[3] < 0.0:
            dq = -dq
        vector = wp.vec3(dq[0], dq[1], dq[2])
        sine = wp.length(vector)
        error = 2.0 * vector
        if sine > 1.0e-8:
            error = vector * (2.0 * wp.atan2(sine, dq[3]) / sine)
        acceleration = 2560000.0 * error - 3200.0 * w
        moment = wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, acceleration))
        if wp.length(f) > 20.0:
            f = wp.normalize(f) * 20.0
        if wp.length(moment) > 0.2:
            moment = wp.normalize(moment) * 0.2
        drive[0] = wp.spatial_vector(f, moment)
    forces[i] = wp.spatial_vector(f, moment)


@wp.kernel
def advance(counter: wp.array[int]):
    counter[0] += 1


@wp.kernel(enable_backward=False)
def audit_contacts(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[int],
    poses: wp.array[wp.transform],
    socket_body: int,
    results: wp.array[float],
):
    number = int(0)
    for i in range(count[0]):
        a, b = shape_body[shape0[i]], shape_body[shape1[i]]
        if a == socket_body or b == socket_body:
            number += 1
            pa = wp.vec3(point0[i][0], point0[i][1], point0[i][2])
            pb = wp.vec3(point1[i][0], point1[i][1], point1[i][2])
            if a >= 0:
                pa = wp.transform_point(poses[a], pa)
            if b >= 0:
                pb = wp.transform_point(poses[b], pb)
            separation = wp.dot(pb - pa, normal[i]) - margin0[i] - margin1[i]
            wp.atomic_max(results, 0, -separation)
    wp.atomic_max(results, 1, float(number))
