# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Forward controls and diagnostics for the data-cable example."""

import warp as wp

from cable_sim.examples.cable._cube_edge_geometry import segment_box_minimum
from cable_sim.solvers.vbd.rigid_vbd_kernels import evaluate_cosserat_rod_force_hessian
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial


@wp.func
def smooth(t: float):
    t = wp.clamp(t, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@wp.kernel
def prepare(
    counter: wp.array[int],
    dt: float,
    scenario: int,
    initial: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    linear_drag: float,
    angular_drag: float,
    directions: wp.array[wp.vec3],
    targets: wp.array[wp.transform],
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    time = float(counter[0] + 1) * dt
    q = wp.transform_get_rotation(poses[i])
    v, omega = wp.spatial_top(velocity[i]), wp.spatial_bottom(velocity[i])
    f = -linear_drag * mass[i] * v
    torque = -angular_drag * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, omega))
    if scenario == 2 and i >= 2 and time < 0.4:
        # A known total transverse pulse is applied to the cable, never plugs.
        if i >= poses.shape[0] // 2 - 3 and i < poses.shape[0] // 2 + 3:
            f += wp.vec3(0, 0.025 / 6.0 * wp.sin(wp.pi * time / 0.4), 0)
            torque += wp.quat_rotate(q, wp.vec3(0, 0, 0.00003 / 6.0 * wp.sin(wp.pi * time / 0.4)))
    forces[i] = wp.spatial_vector(f, torque)
    targets[i] = initial[i]
    if i < 2:
        p, r = wp.transform_get_translation(initial[i]), wp.transform_get_rotation(initial[i])
        if scenario == 1 and i == 0:
            ramp = smooth(time / 1.0)
            p += wp.vec3(0.035 * ramp * wp.sin(1.8 * time), 0.075 * ramp * wp.sin(1.6 * time), 0.07 * ramp)
            r = r * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.0 * smooth(time / 2.5))
            r = r * wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.45 * ramp * wp.sin(1.4 * time))
        if scenario == 3:
            p += directions[i] * (0.018 * smooth((time - 0.3) / 1.6))
        targets[i] = wp.transform(p, r)


@wp.kernel
def advance(counter: wp.array[int]):
    counter[0] += 1


@wp.kernel(enable_backward=False)
def reactions(
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    joints: wp.array[int],
    dt: float,
    result: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    force, moment, _ll, _al, _aa = evaluate_cosserat_rod_force_hessian(
        i, joints[i], poses, previous, rest, com, enabled, parents, children, xp, xc, material, dt
    )
    result[i] = wp.spatial_vector(force, moment)


@wp.kernel(enable_backward=False)
def audit(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    lengths: wp.array[float],
    radii: wp.array[float],
    ground: bool,
    cube: bool,
    lower: wp.vec3,
    upper: wp.vec3,
    proxy_points: wp.array2d[wp.vec3],
    proxy_radius: wp.array2d[float],
    joints: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    result: wp.array[float],
):
    i = wp.tid()
    if i >= 2:
        j = i - 2
        start = wp.transform_point(poses[i], wp.vec3(0, 0, -lengths[j] * 0.5))
        end = wp.transform_point(poses[i], wp.vec3(0, 0, lengths[j] * 0.5))
        if ground:
            depth = radii[j] - wp.min(start[2], end[2])
            wp.atomic_max(result, 0, depth)
        if cube:
            sdf, _fraction = segment_box_minimum(start, end, lower, upper)
            wp.atomic_max(result, 2, radii[j] - sdf)
    else:
        if ground:
            for k in range(proxy_points.shape[1]):
                point = wp.transform_point(poses[i], proxy_points[i, k])
                wp.atomic_max(result, 1, proxy_radius[i, k] - point[2])
        joint = joints[i]
        a = wp.transform_point(poses[parents[joint]], wp.transform_get_translation(xp[joint]))
        b = wp.transform_point(poses[children[joint]], wp.transform_get_translation(xc[joint]))
        wp.atomic_max(result, 3, wp.length(a - b))
    wp.atomic_max(result, 4, wp.length(wp.spatial_top(velocities[i])))
    # Internal joint gaps can expose render bridges that need separate auditing.
    if i > 2:
        j = i - 2
        a = wp.transform_point(poses[i - 1], wp.vec3(0, 0, lengths[j - 1] * 0.5))
        b = wp.transform_point(poses[i], wp.vec3(0, 0, -lengths[j] * 0.5))
        wp.atomic_max(result, 5, wp.length(a - b))
