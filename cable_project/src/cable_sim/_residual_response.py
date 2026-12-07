# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure residual-shape consistency using the production rod strain definition."""

import numpy as np
import warp as wp

from cable_sim.solvers.vbd.rigid_vbd_kernels import _cosserat_anchor_gap, compute_cosserat_kappa_and_jacobian


@wp.kernel
def _residual_errors(
    poses: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    plastic: wp.array[wp.vec3],
    rotation: wp.array[wp.vec3],
    stiffness: wp.array[wp.vec3],
    linear_stiffness: wp.array[wp.vec3],
    joints: wp.array[int],
    errors: wp.array[wp.vec3],
    energies: wp.array[float],
):
    i = wp.tid()
    j = joints[i]
    parent, child = parents[j], children[j]
    pp, pc = poses[parent], poses[child]
    ap, ac = pp * xp[j], pc * xc[j]
    rp, rc = rest[parent] * xp[j], rest[child] * xc[j]
    strain, _, valid = compute_cosserat_kappa_and_jacobian(
        wp.transform_get_rotation(ap),
        wp.transform_get_rotation(ac),
        wp.transform_get_rotation(rp),
        wp.transform_get_rotation(rc),
        rotation[j],
    )
    difference = strain - plastic[j]
    angle = wp.length(difference)
    if not valid:
        angle = 1.0e10
    errors[i] = wp.vec3(
        angle, wp.length(wp.cw_mul(stiffness[j], difference)), wp.length(_cosserat_anchor_gap(pp, pc, xp[j], xc[j]))
    )
    gap = wp.quat_rotate_inv(wp.transform_get_rotation(ap), _cosserat_anchor_gap(pp, pc, xp[j], xc[j]))
    kl = linear_stiffness[j]
    energies[i] = 0.5 * (
        wp.dot(difference, wp.cw_mul(stiffness[j], difference))
        + kl[1] * gap[0] * gap[0]
        + kl[2] * gap[1] * gap[1]
        + kl[0] * gap[2] * gap[2]
    )


def measure_strain(asset):
    """Return maximum elastic angular residual, moment, anchor gap and total elastic energy."""
    model, state = asset.model, asset.state
    joints = wp.array(asset.material_joints, dtype=int, device=model.device)
    errors = wp.empty(len(asset.material_joints), dtype=wp.vec3, device=model.device)
    energies = wp.empty(len(asset.material_joints), dtype=float, device=model.device)
    wp.launch(
        _residual_errors,
        len(asset.material_joints),
        inputs=[
            state.body_q,
            model.body_q,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            state.vbd.cosserat_plastic,
            state.vbd.cosserat_rotation,
            model.vbd.cosserat_angular_stiffness,
            model.vbd.cosserat_linear_stiffness,
            joints,
        ],
        outputs=[errors, energies],
        device=model.device,
    )
    maximum = np.max(errors.numpy(), axis=0)
    return {
        "maximum_elastic_angle_rad": float(maximum[0]),
        "maximum_elastic_moment_Nm": float(maximum[1]),
        "maximum_anchor_gap_m": float(maximum[2]),
        "elastic_energy_J": float(np.sum(energies.numpy(), dtype=float)),
    }
