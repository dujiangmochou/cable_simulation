# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable-specific kernels; unchanged functions and structs come from Newton.

Functions that call a changed Warp function are retained locally so their
compiled dependency graph uses the cable implementation.
"""

import warp as wp

from cable_sim.solvers.vbd.rod_cosserat import (
    CosseratRodMaterial,
    bend_twist_coordinates,
    cable_angular_return,
    cosserat_relative_rotation,
    dahl_response,
    rotation_log,
    rotation_right_jacobian_inverse,
    rotation_velocity,
)
from newton._src.math import quat_velocity
from newton._src.sim import JointType
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    _SMALL_ANGLE_EPS,
    _USE_SMALL_ANGLE_APPROX,
    RigidForceElementAdjacencyInfo,
    _bilateral_auto_rho,
    _drive_limit_needs_support,
    _drive_row_applies_force,
    _drive_row_needs_state_update,
    _eval_joint_axis_drive_limit,
    _joint_angular_rho_seed,
    _joint_axis_angular_support,
    _joint_axis_linear_support,
    _joint_linear_rho_seed,
    _limit_row_exists,
    _load_joint_axis_drive_limit,
    _load_solve_weight,
    _material_force_terms,
    _structural_joint_auto_rho,
    _structural_row_has_stiffness,
    _unwrap_hinge_angle,
    _update_joint_axis_drive_limit_state,
    _update_joint_structural_dual,
    _world_selected,
    _zero_force_hessian,
    apply_angular_drive_limit_torque,
    apply_linear_drive_limit_force,
    build_joint_projectors,
    compute_geometric_rod_kappa_cached_z,
    compute_kappa,
    compute_kappa_dot,
    compute_right_jacobian_inverse,
    evaluate_linear_constraint_force_hessian,
    evaluate_rod_bend_twist_force_hessian_z,
    evaluate_rod_stretch_shear_force_hessian,
    get_body_adjacent_joint_id,
    get_body_num_adjacent_joints,
    ldlt6_solve,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def compute_kappa_and_jacobian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
):
    """Compute rotation-vector residual and world-frame Jacobian from quaternion poses.

    Returns:
        (kappa, J_world) -- rotation vector and world-frame force Jacobian.
    """
    q_rel = wp.quat_inverse(q_wp) * q_wc
    q_rel_rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    q_align = q_rel * wp.quat_inverse(q_rel_rest)
    if q_align[3] < 0.0:
        q_align = wp.quat(-q_align[0], -q_align[1], -q_align[2], -q_align[3])
    kappa = rotation_log(q_align)

    Jr_inv = compute_right_jacobian_inverse(kappa)
    R_wp = wp.quat_to_matrix(q_wp)
    R_align = wp.quat_to_matrix(q_align)
    J_world = R_wp * (R_align * wp.transpose(Jr_inv))
    return kappa, J_world


@wp.func
def compute_cosserat_kappa_and_jacobian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
    reference: wp.vec3,
):
    """Return separated swing/twist strain and its exact world force Jacobian."""
    aligned = cosserat_relative_rotation(q_wp, q_wc, q_wp_rest, q_wc_rest)
    kappa, swing, valid = bend_twist_coordinates(aligned, reference)
    if not valid:
        return kappa, wp.mat33(0.0), False
    bend = wp.vec3(kappa[0], kappa[1], 0.0)
    # For a left perturbation dq = [dtheta, 0] * q / 2, d(twist) = g.dtheta.
    x, y, z, w = aligned[0], aligned[1], aligned[2], aligned[3]
    projected = z * z + w * w
    g = wp.vec3((z * x + w * y) / projected, (z * y - w * x) / projected, 1.0)
    ez = wp.vec3(0.0, 0.0, 1.0)
    swing_spin = wp.identity(3, float) - wp.outer(swing * ez, g)
    left_inverse = wp.transpose(rotation_right_jacobian_inverse(bend))
    bending_rows = wp.diag(wp.vec3(1.0, 1.0, 0.0)) * left_inverse * swing_spin
    derivative = bending_rows + wp.outer(ez, g)
    return kappa, wp.quat_to_matrix(q_wp) * wp.transpose(derivative), True


@wp.func
def _cosserat_anchor_gap(parent: wp.transform, child: wp.transform, xp: wp.transform, xc: wp.transform):
    # Preserve small strains by subtracting body translations before adding
    # the rotated local anchors, rather than subtracting two world anchors.
    return (wp.transform_get_translation(child) - wp.transform_get_translation(parent)) + (
        wp.transform_vector(child, wp.transform_get_translation(xc))
        - wp.transform_vector(parent, wp.transform_get_translation(xp))
    )


@wp.func
def evaluate_cosserat_rod_force_hessian(
    body_index: int,
    j: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    material: CosseratRodMaterial,
    dt: float,
):
    """Evaluate the migrated six-coefficient Cosserat force and GN blocks.

    Retains the legacy frozen linear projectors and separated swing/twist
    angular strain. Damping coefficients are absolute, as in the current rod API.
    Plastic reference angles are fixed throughout a time step.
    """
    if not joint_enabled[j]:
        return wp.vec3(0.0), wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)
    parent = joint_parent[j]
    child = joint_child[j]
    is_parent = body_index == parent
    parent_pose = wp.transform_identity()
    parent_prev = wp.transform_identity()
    parent_rest = wp.transform_identity()
    if parent >= 0:
        parent_pose = body_q[parent]
        parent_prev = body_q_prev[parent]
        parent_rest = body_q_rest[parent]
    child_pose = body_q[child]
    Xp = parent_pose * joint_X_p[j]
    Xc = child_pose * joint_X_c[j]
    Xp_prev = parent_prev * joint_X_p[j]
    Xc_prev = body_q_prev[child] * joint_X_c[j]
    Xp_rest = parent_rest * joint_X_p[j]
    Xc_rest = body_q_rest[child] * joint_X_c[j]
    qp = wp.transform_get_rotation(Xp)
    qc = wp.transform_get_rotation(Xc)
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    Hll = wp.mat33(0.0)
    Hal = wp.mat33(0.0)
    Haa = wp.mat33(0.0)
    if material.linear_enabled:
        R = wp.quat_to_matrix(qp)
        k = material.linear_stiffness[j]
        d = material.linear_damping[j]
        # Public order is [stretch(z), shear1(x), shear2(y)].
        K = R * wp.diag(wp.vec3(k[1], k[2], k[0])) * wp.transpose(R)
        D = R * wp.diag(wp.vec3(d[1], d[2], d[0])) * wp.transpose(R)
        gap = _cosserat_anchor_gap(parent_pose, child_pose, joint_X_p[j], joint_X_c[j])
        gap_prev = _cosserat_anchor_gap(parent_prev, body_q_prev[child], joint_X_p[j], joint_X_c[j])
        force = K * gap + D * ((gap - gap_prev) / dt)
        r = wp.transform_vector(child_pose, wp.transform_get_translation(joint_X_c[j]) - body_com[child])
        if is_parent:
            r = wp.transform_vector(parent_pose, wp.transform_get_translation(joint_X_p[j]) - body_com[parent])
        else:
            force = -force
        rx = wp.skew(r)
        Hll = K + D / dt
        Hal = rx * Hll
        Haa = wp.transpose(rx) * Hll * rx
        torque = wp.cross(r, force)

    if material.angular_enabled:
        kappa, J, valid = compute_cosserat_kappa_and_jacobian(
            qp, qc, wp.transform_get_rotation(Xp_rest), wp.transform_get_rotation(Xc_rest), material.rotation[j]
        )
        if not valid:
            wp.atomic_max(material.error, 0, 1)
        ka = material.angular_stiffness[j]
        da = material.angular_damping[j]
        omega_p = rotation_velocity(qp, wp.transform_get_rotation(Xp_prev), dt)
        omega_c = rotation_velocity(qc, wp.transform_get_rotation(Xc_prev), dt)
        rate = compute_kappa_dot(J, omega_p, omega_c)
        moment = wp.cw_mul(ka, kappa - material.plastic[j]) + wp.cw_mul(da, rate)
        dahl_tangent = wp.vec3(0.0)
        if material.dahl_enabled:
            initial_angle = material.rotation[j]
            if material.dahl_initialized[j] == 0.0:
                initial_angle, _initial_J, _initial_valid = compute_cosserat_kappa_and_jacobian(
                    wp.transform_get_rotation(Xp_prev),
                    wp.transform_get_rotation(Xc_prev),
                    wp.transform_get_rotation(Xp_rest),
                    wp.transform_get_rotation(Xc_rest),
                    material.rotation[j],
                )
            stress, dahl_tangent, _increment = dahl_response(
                kappa,
                initial_angle,
                ka,
                material.dahl_stress[j],
                material.dahl_increment[j],
                material.dahl_eps_max[j],
                material.dahl_tau[j],
            )
            moment = moment + stress
        moment_torque = J * moment
        if not is_parent:
            moment_torque = -moment_torque
        torque = torque + moment_torque
        Haa = Haa + J * wp.diag(ka + da / dt + dahl_tangent) * wp.transpose(J)
    return force, torque, Hll, Hal, Haa


@wp.kernel
def update_cosserat_rod_history(
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    material: CosseratRodMaterial,
    plasticity: bool,
):
    """Commit rotation continuation and optional plastic return once per accepted step."""
    j = wp.tid()
    # Disabled material clears its friction memory, as in Newton's DER path.
    if not material.enabled[j] or not joint_enabled[j] or not material.angular_enabled:
        material.dahl_stress[j] = wp.vec3(0.0)
        material.dahl_increment[j] = wp.vec3(0.0)
        material.dahl_initialized[j] = 0.0
        return
    parent = joint_parent[j]
    child = joint_child[j]
    Xp = joint_X_p[j]
    Xp_rest = Xp
    if parent >= 0:
        Xp = body_q[parent] * Xp
        Xp_rest = body_q_rest[parent] * Xp_rest
    Xc = body_q[child] * joint_X_c[j]
    Xc_rest = body_q_rest[child] * joint_X_c[j]
    kappa, _J, valid = compute_cosserat_kappa_and_jacobian(
        wp.transform_get_rotation(Xp),
        wp.transform_get_rotation(Xc),
        wp.transform_get_rotation(Xp_rest),
        wp.transform_get_rotation(Xc_rest),
        material.rotation[j],
    )
    if not valid:
        wp.atomic_max(material.error, 0, 1)
        return
    stress, increment = wp.vec3(0.0), wp.vec3(0.0)
    if material.dahl_enabled:
        Xp_prev = joint_X_p[j]
        if parent >= 0:
            Xp_prev = body_q_prev[parent] * Xp_prev
        Xc_prev = body_q_prev[child] * joint_X_c[j]
        initial_angle = material.rotation[j]
        if material.dahl_initialized[j] == 0.0:
            initial_angle, _initial_J, _initial_valid = compute_cosserat_kappa_and_jacobian(
                wp.transform_get_rotation(Xp_prev),
                wp.transform_get_rotation(Xc_prev),
                wp.transform_get_rotation(Xp_rest),
                wp.transform_get_rotation(Xc_rest),
                material.rotation[j],
            )
        stress, _tangent, increment = dahl_response(
            kappa,
            initial_angle,
            material.angular_stiffness[j],
            material.dahl_stress[j],
            material.dahl_increment[j],
            material.dahl_eps_max[j],
            material.dahl_tau[j],
        )
    material.dahl_stress[j] = stress
    material.dahl_increment[j] = increment
    material.dahl_initialized[j] = 1.0
    material.rotation[j] = kappa
    if not plasticity:
        return
    trial = kappa - material.plastic[j]
    y = material.yield_angles[j]
    k = material.angular_stiffness[j]
    y = wp.vec3(y[0] if k[0] > 0.0 else 0.0, y[1] if k[1] > 0.0 else 0.0, y[2] if k[2] > 0.0 else 0.0)
    returned = cable_angular_return(
        trial,
        y,
        material.hardening[j],
        material.hardening_iso[j],
        material.measure[j],
        material.measure_axes[j],
        material.flow[j],
    )
    increment = trial - wp.vec3(returned[0], returned[1], returned[2])
    material.plastic[j] = material.plastic[j] + increment
    material.measure[j] = material.measure[j] + returned[3]
    material.measure_axes[j] = material.measure_axes[j] + wp.vec3(
        wp.abs(increment[0]), wp.abs(increment[1]), wp.abs(increment[2])
    )


@wp.func
def evaluate_angular_constraint_force_hessian(
    q_wp: wp.quat,
    q_wc: wp.quat,
    q_wp_rest: wp.quat,
    q_wc_rest: wp.quat,
    q_wp_prev: wp.quat,
    q_wc_prev: wp.quat,
    is_parent: bool,
    solve_weight: float,
    material_k: float,
    P: wp.mat33,
    lambda_ang: wp.vec3,
    C0_ang: wp.vec3,
    alpha: float,
    damping: float,
    use_compliant_alm: int,
    dt: float,
):
    """Projected angular constraint force/Hessian using rotation-vector error (kappa).

    Generic evaluator for non-rod angular constraints. Computes force and
    Hessian in the constrained subspace defined by the orthogonal-complement
    projector P. Angular Dahl friction is rod-only and handled separately, so
    this evaluator carries no friction term.

    C0 stabilization: when alpha > 0 and C0_ang is nonzero, the effective
    kappa is kappa - alpha*C0_ang (initial violation snapshot).

    Special cases by projector:
      - P = I: isotropic (FIXED angular)
      - P = I - a*a^T: revolute (1 free angular axis)
      - arbitrary P: D6 (0-3 free angular axes)

    ``solve_weight`` is ALM ``rho`` in compliant mode and the mutable penalty
    stiffness in legacy mode. ``material_k`` supplies the finite material stiffness
    used by compliant ALM.
    Returns:
        (tau_world, H_aa, kappa, J_world) -- constraint torque and Hessian in world
        frame, plus the rotation vector and world-frame Jacobian for reuse by the
        drive/limit block.
    """
    inv_dt = 1.0 / dt

    kappa_now_vec, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
    kappa_stab = kappa_now_vec - alpha * C0_ang
    kappa_perp = P * kappa_stab
    joint_primal_k, lambda_eff = _material_force_terms(solve_weight, material_k, lambda_ang, use_compliant_alm)

    # P_ang is constant for joint angular residuals, so lambda_ang should already
    # be in-basis. Project here too so stale or externally edited state cannot
    # apply force along a free angular DOF.
    f_local = joint_primal_k * kappa_perp + P * lambda_eff
    H_local = joint_primal_k * P

    if damping > 0.0:
        omega_p_world = quat_velocity(q_wp, q_wp_prev, dt)
        omega_c_world = quat_velocity(q_wc, q_wc_prev, dt)

        dkappa_dt_vec = compute_kappa_dot(J_world, omega_p_world, omega_c_world)
        dkappa_perp = P * dkappa_dt_vec
        f_damp_local = damping * dkappa_perp
        f_local = f_local + f_damp_local

        k_damp = damping * inv_dt
        H_local = H_local + k_damp * P

    H_aa = J_world * (H_local * wp.transpose(J_world))

    tau_world = J_world * f_local
    if not is_parent:
        tau_world = -tau_world

    return tau_world, H_aa, kappa_now_vec, J_world


@wp.func
def evaluate_joint_force_hessian(
    body_index: int,
    joint_index: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    joint_penalty_k: wp.array[float],
    joint_rho: wp.array[float],
    joint_material_k: wp.array[float],
    joint_penalty_kd: wp.array[float],
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
    # Drive parameters (DOF-indexed via joint_qd_start)
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    # Limit parameters (DOF-indexed via joint_qd_start)
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_is_hard: wp.array[wp.int32],
    stab_alpha: float,
    joint_compliant_alm: int,
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    dt: float,
):
    """Compute VBD joint force and Hessian contributions for one body.

    Supported joint types: ROD, BALL, FIXED, REVOLUTE, PRISMATIC, D6.
    Rod joints use split stretch/shear and bend/twist helpers; other joints use
    projector-based linear/angular evaluators.

    Indexing:
        joint_constraint_start[j] is a solver-owned start offset into the per-constraint
        arrays (joint_penalty_k, joint_penalty_kd, joint_material_k, joint_rho,
        and joint_is_hard). Layout per joint type:
          - ROD:   4 scalars -> [stretch, shear, bend, twist]
          - BALL:  1 scalar  -> [linear]
          - FIXED: 2 scalars -> [linear, angular]
          - REVOLUTE:  3 scalars -> [linear, angular, ang_drive_limit]
          - PRISMATIC: 3 scalars -> [linear, angular, lin_drive_limit]
          - D6: 2 + lin_count + ang_count scalars -> [linear, angular, per-DOF drive/limit]
        Legacy drive/limit slots use AVBD-ramped penalty stiffness. Under
        compliant ALM, each free DOF is a scalar finite-material row with its
        own multiplier; active limits project onto the appropriate half-line.
    """
    jt = joint_type[joint_index]
    if (
        jt != JointType.ROD
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return _zero_force_hessian()

    if not joint_enabled[joint_index]:
        return _zero_force_hessian()

    parent_index = joint_parent[joint_index]
    child_index = joint_child[joint_index]
    if body_index != child_index and (parent_index < 0 or body_index != parent_index):
        return _zero_force_hessian()

    is_parent_body = parent_index >= 0 and body_index == parent_index

    X_pj = joint_X_p[joint_index]
    X_cj = joint_X_c[joint_index]

    if parent_index >= 0:
        parent_pose = body_q[parent_index]
        parent_pose_prev = body_q_prev[parent_index]
        parent_com = body_com[parent_index]
    else:
        parent_pose = wp.transform(wp.vec3(0.0), wp.quat_identity())
        parent_pose_prev = parent_pose
        parent_com = wp.vec3(0.0)

    child_pose = body_q[child_index]
    child_pose_prev = body_q_prev[child_index]
    child_com = body_com[child_index]

    X_wp = parent_pose * X_pj
    X_wc = child_pose * X_cj
    X_wp_prev = parent_pose_prev * X_pj
    X_wc_prev = child_pose_prev * X_cj

    c_start = joint_constraint_start[joint_index]

    # Hoist quaternion extraction (shared by all angular constraints and drive/limits)
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_prev = wp.transform_get_rotation(X_wp_prev)
    q_wc_prev = wp.transform_get_rotation(X_wc_prev)

    if jt == JointType.ROD:
        stretch_idx = c_start
        shear_idx = c_start + 1
        bend_idx = c_start + 2
        twist_idx = c_start + 3

        solve_weight_stretch = _load_solve_weight(joint_penalty_k, joint_rho, stretch_idx, joint_compliant_alm)
        solve_weight_shear = _load_solve_weight(joint_penalty_k, joint_rho, shear_idx, joint_compliant_alm)
        solve_weight_bend = _load_solve_weight(joint_penalty_k, joint_rho, bend_idx, joint_compliant_alm)
        solve_weight_twist = _load_solve_weight(joint_penalty_k, joint_rho, twist_idx, joint_compliant_alm)

        material_stretch = joint_material_k[stretch_idx]
        material_shear = joint_material_k[shear_idx]
        material_bend = joint_material_k[bend_idx]
        material_twist = joint_material_k[twist_idx]

        kd_stretch = joint_penalty_kd[stretch_idx]
        kd_shear = joint_penalty_kd[shear_idx]
        kd_bend = joint_penalty_kd[bend_idx]
        kd_twist = joint_penalty_kd[twist_idx]

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        bend_stiff = _structural_row_has_stiffness(solve_weight_bend, material_bend, joint_compliant_alm)
        twist_stiff = _structural_row_has_stiffness(solve_weight_twist, material_twist, joint_compliant_alm)
        bend_active = bend_stiff or kd_bend > 0.0
        twist_active = twist_stiff or kd_twist > 0.0
        if bend_active or twist_active:
            lambda_ang = joint_lambda_ang[joint_index]
            C0_ang = joint_C0_ang[joint_index]
            bend_hard = bend_stiff and joint_compliant_alm == 0 and joint_is_hard[bend_idx] == 1
            twist_hard = twist_stiff and joint_compliant_alm == 0 and joint_is_hard[twist_idx] == 1

            bend_dual = wp.vec3(lambda_ang[0], lambda_ang[1], 0.0)
            twist_dual = wp.vec3(0.0, 0.0, lambda_ang[2])
            bend_dual_active = joint_compliant_alm == 1 or bend_hard
            twist_dual_active = joint_compliant_alm == 1 or twist_hard
            if not bend_dual_active:
                bend_dual = wp.vec3(0.0)
            if not twist_dual_active:
                twist_dual = wp.vec3(0.0)

            bend_primal_k, bend_dual_eff = _material_force_terms(
                solve_weight_bend, material_bend, bend_dual, joint_compliant_alm
            )
            twist_primal_k, twist_dual_eff = _material_force_terms(
                solve_weight_twist, material_twist, twist_dual, joint_compliant_alm
            )

            K_elastic_diag = wp.vec3(bend_primal_k, bend_primal_k, twist_primal_k)
            K_damp_diag = wp.vec3(kd_bend, kd_bend, kd_twist)
            damping_active = kd_bend > 0.0 or kd_twist > 0.0

            bend_alpha = float(0.0)
            twist_alpha = float(0.0)
            if joint_compliant_alm == 1 or bend_hard:
                bend_alpha = stab_alpha
            if joint_compliant_alm == 1 or twist_hard:
                twist_alpha = stab_alpha

            sigma = wp.vec3(0.0)
            H_fric_diag = wp.vec3(0.0)
            lambda_projected = bend_dual_eff + twist_dual_eff
            C0_force = bend_primal_k * bend_alpha * wp.vec3(C0_ang[0], C0_ang[1], 0.0)
            C0_force = C0_force + twist_primal_k * twist_alpha * wp.vec3(0.0, 0.0, C0_ang[2])
            dahl_sigma = joint_sigma_start[joint_index]
            dahl_fric = joint_C_fric[joint_index]
            if bend_stiff and not bend_hard:
                sigma = sigma + wp.vec3(dahl_sigma[0], dahl_sigma[1], 0.0)
                H_fric_diag = H_fric_diag + wp.vec3(dahl_fric[0], dahl_fric[1], 0.0)
            if twist_stiff and not twist_hard:
                sigma = sigma + wp.vec3(0.0, 0.0, dahl_sigma[2])
                H_fric_diag = H_fric_diag + wp.vec3(0.0, 0.0, dahl_fric[2])

            rod_torque, rod_H_aa, _rod_kappa, _rod_J = evaluate_rod_bend_twist_force_hessian_z(
                q_wp,
                q_wc,
                joint_rod_rest_kb_local[joint_index],
                joint_rod_rest_twist[joint_index],
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                K_elastic_diag,
                C0_force,
                sigma,
                H_fric_diag,
                lambda_projected,
                K_damp_diag,
                damping_active,
                dt,
            )
            total_torque = total_torque + rod_torque
            total_H_aa = total_H_aa + rod_H_aa

        stretch_stiff = _structural_row_has_stiffness(solve_weight_stretch, material_stretch, joint_compliant_alm)
        shear_stiff = _structural_row_has_stiffness(solve_weight_shear, material_shear, joint_compliant_alm)
        stretch_active = stretch_stiff or kd_stretch > 0.0
        shear_active = shear_stiff or kd_shear > 0.0
        if stretch_active or shear_active:
            lambda_lin = joint_lambda_lin[joint_index]
            C0_lin = joint_C0_lin[joint_index]
            stretch_hard = stretch_stiff and joint_compliant_alm == 0 and joint_is_hard[stretch_idx] == 1
            shear_hard = shear_stiff and joint_compliant_alm == 0 and joint_is_hard[shear_idx] == 1

            stretch_dual = wp.vec3(0.0, 0.0, lambda_lin[2])
            shear_dual = wp.vec3(lambda_lin[0], lambda_lin[1], 0.0)
            stretch_dual_active = joint_compliant_alm == 1 or stretch_hard
            shear_dual_active = joint_compliant_alm == 1 or shear_hard
            if not stretch_dual_active:
                stretch_dual = wp.vec3(0.0)
            if not shear_dual_active:
                shear_dual = wp.vec3(0.0)

            stretch_primal_k, stretch_dual_eff = _material_force_terms(
                solve_weight_stretch, material_stretch, stretch_dual, joint_compliant_alm
            )
            shear_primal_k, shear_dual_eff = _material_force_terms(
                solve_weight_shear, material_shear, shear_dual, joint_compliant_alm
            )

            k_diag = wp.vec3(shear_primal_k, shear_primal_k, stretch_primal_k)
            kd_diag = wp.vec3(kd_shear, kd_shear, kd_stretch)
            damping_active = kd_stretch > 0.0 or kd_shear > 0.0

            stretch_alpha = float(0.0)
            shear_alpha = float(0.0)
            if joint_compliant_alm == 1 or stretch_hard:
                stretch_alpha = stab_alpha
            if joint_compliant_alm == 1 or shear_hard:
                shear_alpha = stab_alpha

            lambda_local = stretch_dual_eff + shear_dual_eff
            C0_force_local = shear_primal_k * shear_alpha * wp.vec3(C0_lin[0], C0_lin[1], 0.0)
            C0_force_local = C0_force_local + stretch_primal_k * stretch_alpha * wp.vec3(0.0, 0.0, C0_lin[2])

            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_rod_stretch_shear_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                k_diag,
                C0_force_local,
                lambda_local,
                kd_diag,
                damping_active,
                dt,
            )
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    P_I = wp.identity(3, float)

    # AL gating for non-rod structural slots.
    lin_lambda = wp.vec3(0.0)
    lin_C0 = wp.vec3(0.0)
    lin_alpha = float(0.0)
    lin_hard = joint_is_hard[c_start] == 1
    if lin_hard or joint_compliant_alm == 1:
        lin_lambda = joint_lambda_lin[joint_index]
        lin_C0 = joint_C0_lin[joint_index]
        lin_alpha = stab_alpha

    # BALL has no angular structural slot; other non-rod joints do.
    ang_lambda = wp.vec3(0.0)
    ang_C0 = wp.vec3(0.0)
    ang_alpha = float(0.0)
    ang_hard = jt != JointType.BALL and joint_is_hard[c_start + 1] == 1
    if jt != JointType.BALL and (ang_hard or joint_compliant_alm == 1):
        ang_lambda = joint_lambda_ang[joint_index]
        ang_C0 = joint_C0_ang[joint_index]
        ang_alpha = stab_alpha

    if jt == JointType.BALL:
        solve_weight = _load_solve_weight(joint_penalty_k, joint_rho, c_start, joint_compliant_alm)
        damping = joint_penalty_kd[c_start]
        if solve_weight > 0.0:
            return evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight,
                joint_material_k[c_start],
                P_I,
                lin_lambda,
                lin_C0,
                lin_alpha,
                damping,
                joint_compliant_alm,
                dt,
            )
        return _zero_force_hessian()

    if parent_index >= 0:
        X_wp_rest = body_q_rest[parent_index] * X_pj
    else:
        X_wp_rest = X_pj
    X_wc_rest = body_q_rest[child_index] * X_cj
    q_wp_rest = wp.transform_get_rotation(X_wp_rest)
    q_wc_rest = wp.transform_get_rotation(X_wc_rest)

    if jt == JointType.FIXED:
        solve_weight_lin = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 0, joint_compliant_alm)
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_I,
                lin_lambda,
                lin_C0,
                lin_alpha,
                kd_lin,
                joint_compliant_alm,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 1, joint_compliant_alm)
        kd_ang = joint_penalty_kd[c_start + 1]
        if solve_weight_ang > 0.0:
            t_ang, Haa_ang, _ang_kappa, _ang_J = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_I,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                joint_compliant_alm,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.REVOLUTE:
        qd_start = joint_qd_start[joint_index]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)
        a = wp.normalize(joint_axis[qd_start])

        solve_weight_lin = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 0, joint_compliant_alm)
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                lin_alpha,
                kd_lin,
                joint_compliant_alm,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 1, joint_compliant_alm)
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa_cached = wp.vec3(0.0)
        J_world_cached = wp.mat33(0.0)
        has_cached = False

        if solve_weight_ang > 0.0:
            t_ang, Haa_ang, kappa_cached, J_world_cached = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                joint_compliant_alm,
                dt,
            )
            has_cached = True
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on free angular DOF (constraint slot c_start + 2)
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[joint_index],
            c_start + 2,
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_penalty_k,
            joint_compliant_alm,
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            if has_cached:
                kappa = kappa_cached
                J_world = J_world_cached
            else:
                kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)

            theta = wp.dot(kappa, a)
            theta_abs = _unwrap_hinge_angle(theta + joint_rest_angle[dof_idx], joint_angle_prev[dof_idx])
            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)
            dtheta_dt = wp.dot(dkappa_dt, a)

            f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                axis_dl,
                theta_abs,
                dtheta_dt,
                has_drive,
                has_limits,
                joint_drive_limit_support[dof_idx],
                joint_drive_lambda[dof_idx],
                joint_limit_lambda[dof_idx],
                joint_compliant_alm,
                inv_dt,
            )
            if H_scalar > 0.0:
                tau_drive, Haa_drive = apply_angular_drive_limit_torque(a, J_world, is_parent_body, f_scalar, H_scalar)
                t_ang = t_ang + tau_drive
                Haa_ang = Haa_ang + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.PRISMATIC:
        qd_start = joint_qd_start[joint_index]
        axis_local = joint_axis[qd_start]
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        solve_weight_lin = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 0, joint_compliant_alm)
        kd_lin = joint_penalty_kd[c_start + 0]
        if solve_weight_lin > 0.0:
            f_lin, t_lin, Hll_lin, Hal_lin, Haa_lin = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                lin_alpha,
                kd_lin,
                joint_compliant_alm,
                dt,
            )
        else:
            f_lin = wp.vec3(0.0)
            t_lin = wp.vec3(0.0)
            Hll_lin = wp.mat33(0.0)
            Hal_lin = wp.mat33(0.0)
            Haa_lin = wp.mat33(0.0)

        solve_weight_ang = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 1, joint_compliant_alm)
        kd_ang = joint_penalty_kd[c_start + 1]
        if solve_weight_ang > 0.0:
            t_ang, Haa_ang, _ang_kappa, _ang_J = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                joint_compliant_alm,
                dt,
            )
        else:
            t_ang = wp.vec3(0.0)
            Haa_ang = wp.mat33(0.0)

        # Drive + limits on free linear DOF (constraint slot c_start + 2)
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[joint_index],
            c_start + 2,
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_penalty_k,
            joint_compliant_alm,
        )
        has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            inv_dt = 1.0 / dt

            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            axis_w = wp.normalize(wp.quat_rotate(q_wp, axis_local))

            d_along = wp.dot(C_vec, axis_w)
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            dC_dt = (C_vec - C_vec_prev) * inv_dt
            dd_dt = wp.dot(dC_dt, axis_w)

            f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                axis_dl,
                d_along,
                dd_dt,
                has_drive,
                has_limits,
                joint_drive_limit_support[dof_idx],
                joint_drive_lambda[dof_idx],
                joint_limit_lambda[dof_idx],
                joint_compliant_alm,
                inv_dt,
            )
            if H_scalar > 0.0:
                if is_parent_body:
                    com_w = wp.transform_point(parent_pose, parent_com)
                    r = x_p - com_w
                else:
                    com_w = wp.transform_point(child_pose, child_com)
                    r = x_c - com_w

                force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                    axis_w, r, is_parent_body, f_scalar, H_scalar
                )

                f_lin = f_lin + force_drive
                t_lin = t_lin + torque_drive
                Hll_lin = Hll_lin + Hll_drive
                Hal_lin = Hal_lin + Hal_drive
                Haa_lin = Haa_lin + Haa_drive

        return f_lin, t_lin + t_ang, Hll_lin, Hal_lin, Haa_lin + Haa_ang

    elif jt == JointType.D6:
        lin_count = joint_dof_dim[joint_index, 0]
        ang_count = joint_dof_dim[joint_index, 1]
        qd_start = joint_qd_start[joint_index]

        P_lin, P_ang = build_joint_projectors(
            jt,
            joint_axis,
            qd_start,
            lin_count,
            ang_count,
            q_wp,
        )

        total_force = wp.vec3(0.0)
        total_torque = wp.vec3(0.0)
        total_H_ll = wp.mat33(0.0)
        total_H_al = wp.mat33(0.0)
        total_H_aa = wp.mat33(0.0)

        # Linear constraint (constrained when lin_count < 3)
        solve_weight_lin = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 0, joint_compliant_alm)
        kd_lin = joint_penalty_kd[c_start + 0]

        if lin_count < 3 and solve_weight_lin > 0.0:
            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_linear_constraint_force_hessian(
                X_wp,
                X_wc,
                X_wp_prev,
                X_wc_prev,
                parent_pose,
                child_pose,
                parent_com,
                child_com,
                is_parent_body,
                solve_weight_lin,
                joint_material_k[c_start + 0],
                P_lin,
                lin_lambda,
                lin_C0,
                lin_alpha,
                kd_lin,
                joint_compliant_alm,
                dt,
            )
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l

        # Angular constraint (constrained when ang_count < 3)
        solve_weight_ang = _load_solve_weight(joint_penalty_k, joint_rho, c_start + 1, joint_compliant_alm)
        kd_ang = joint_penalty_kd[c_start + 1]

        kappa_cached = wp.vec3(0.0)
        J_world_cached = wp.mat33(0.0)
        has_cached = False

        if ang_count < 3 and solve_weight_ang > 0.0:
            t_ang, Haa_ang, kappa_cached, J_world_cached = evaluate_angular_constraint_force_hessian(
                q_wp,
                q_wc,
                q_wp_rest,
                q_wc_rest,
                q_wp_prev,
                q_wc_prev,
                is_parent_body,
                solve_weight_ang,
                joint_material_k[c_start + 1],
                P_ang,
                ang_lambda,
                ang_C0,
                ang_alpha,
                kd_ang,
                joint_compliant_alm,
                dt,
            )
            has_cached = True

            total_torque = total_torque + t_ang
            total_H_aa = total_H_aa + Haa_ang

        # Linear drives/limits (per free linear DOF)
        if lin_count > 0:
            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            C_vec = x_c - x_p
            q_wp_rot = q_wp
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            C_vec_prev = x_c_prev - x_p_prev
            inv_dt = 1.0 / dt
            dC_dt = (C_vec - C_vec_prev) * inv_dt

            if is_parent_body:
                com_w = wp.transform_point(parent_pose, parent_com)
                r_drive = x_p - com_w
            else:
                com_w = wp.transform_point(child_pose, child_com)
                r_drive = x_c - com_w

            target_q_base = joint_target_q_start[joint_index]
            for li in range(3):
                if li < lin_count:
                    dof_idx = qd_start + li
                    axis_dl = _load_joint_axis_drive_limit(
                        dof_idx,
                        target_q_base + li,
                        c_start + 2 + li,
                        joint_target_ke,
                        joint_target_kd,
                        joint_target_q,
                        joint_target_qd,
                        joint_limit_lower,
                        joint_limit_upper,
                        joint_limit_ke,
                        joint_limit_kd,
                        joint_penalty_k,
                        joint_compliant_alm,
                    )
                    has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                    has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                    if has_drive or has_limits:
                        axis_w = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                        d_along = wp.dot(C_vec, axis_w)
                        dd_dt = wp.dot(dC_dt, axis_w)

                        f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                            axis_dl,
                            d_along,
                            dd_dt,
                            has_drive,
                            has_limits,
                            joint_drive_limit_support[dof_idx],
                            joint_drive_lambda[dof_idx],
                            joint_limit_lambda[dof_idx],
                            joint_compliant_alm,
                            inv_dt,
                        )
                        if H_scalar > 0.0:
                            force_drive, torque_drive, Hll_drive, Hal_drive, Haa_drive = apply_linear_drive_limit_force(
                                axis_w, r_drive, is_parent_body, f_scalar, H_scalar
                            )

                            total_force = total_force + force_drive
                            total_torque = total_torque + torque_drive
                            total_H_ll = total_H_ll + Hll_drive
                            total_H_al = total_H_al + Hal_drive
                            total_H_aa = total_H_aa + Haa_drive

        # Angular drives/limits (per free angular DOF)
        if ang_count > 0:
            inv_dt = 1.0 / dt

            if has_cached:
                kappa = kappa_cached
                J_world = J_world_cached
            else:
                kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)

            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)

            target_q_base = joint_target_q_start[joint_index]
            for ai in range(3):
                if ai < ang_count:
                    dof_idx = qd_start + lin_count + ai
                    axis_dl = _load_joint_axis_drive_limit(
                        dof_idx,
                        target_q_base + lin_count + ai,
                        c_start + 2 + lin_count + ai,
                        joint_target_ke,
                        joint_target_kd,
                        joint_target_q,
                        joint_target_qd,
                        joint_limit_lower,
                        joint_limit_upper,
                        joint_limit_ke,
                        joint_limit_kd,
                        joint_penalty_k,
                        joint_compliant_alm,
                    )
                    has_drive = _drive_row_applies_force(axis_dl.material_drive_ke, axis_dl.drive_kd)
                    has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                    if has_drive or has_limits:
                        a = wp.normalize(joint_axis[dof_idx])
                        theta = wp.dot(kappa, a)
                        theta_abs = theta + joint_rest_angle[dof_idx]
                        if ang_count == 1:
                            theta_abs = _unwrap_hinge_angle(theta_abs, joint_angle_prev[dof_idx])
                        dtheta_dt = wp.dot(dkappa_dt, a)

                        f_scalar, H_scalar = _eval_joint_axis_drive_limit(
                            axis_dl,
                            theta_abs,
                            dtheta_dt,
                            has_drive,
                            has_limits,
                            joint_drive_limit_support[dof_idx],
                            joint_drive_lambda[dof_idx],
                            joint_limit_lambda[dof_idx],
                            joint_compliant_alm,
                            inv_dt,
                        )
                        if H_scalar > 0.0:
                            tau_drive, Haa_drive = apply_angular_drive_limit_torque(
                                a, J_world, is_parent_body, f_scalar, H_scalar
                            )
                            total_torque = total_torque + tau_drive
                            total_H_aa = total_H_aa + Haa_drive

        return total_force, total_torque, total_H_ll, total_H_al, total_H_aa

    return _zero_force_hessian()


@wp.kernel
def step_joint_C0_lambda_rho(
    joint_type: wp.array[int],
    joint_world: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    joint_rest_angle: wp.array[float],
    pose_rebaseline_mask: wp.array[wp.bool],
    joint_constraint_start: wp.array[wp.int32],
    joint_constraint_dim: wp.array[wp.int32],
    joint_is_hard: wp.array[wp.int32],
    joint_compliant_alm: int,
    lambda_retention: float,
    penalty_decay: float,
    joint_penalty_k_min: wp.array[float],
    joint_material_k: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    inv_dt_sq: float,
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    joint_penalty_k: wp.array[float],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_rho: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_angle_prev: wp.array[float],
):
    """Once-per-step joint setup before the iteration loop (dim = joint_count).

    Sole owner of hinge-angle history and all per-step joint maintenance:
      0. revolute and one-axis-D6 winding history (enabled or not; reset-selected
         worlds re-anchor to the rest coordinate);
      1. penalty-k decay (runs even for disabled joints);
      2. compliant-ALM auto-``rho`` refresh for structural rows;
      3. directional support + multiplier retention for drive/limit rows;
      4. C0 snapshot + lambda retention for stabilized structural rows.

    Bilateral structural and drive auto-rho keep ``k_eff >= 0.9K`` in each local
    solve. Limits use their directional support directly as the ALM metric.
    """
    j = wp.tid()
    zero = wp.vec3(0.0)
    c_start = int(joint_constraint_start[j])
    c_dim = int(joint_constraint_dim[j])
    child = joint_child[j]
    parent = joint_parent[j]

    # body_q already holds the forward prediction for dynamic bodies, so use
    # body_q_prev there. Kinematic bodies are not integrated and may be caller-moved.
    jt = joint_type[j]
    ang_count = joint_dof_dim[j, 1]
    if (jt == JointType.REVOLUTE or (jt == JointType.D6 and ang_count == 1)) and child >= 0:
        X_wp = joint_X_p[j]
        X_wp_rest = X_wp
        if parent >= 0:
            parent_pose = body_q_prev[parent] if body_inv_mass[parent] > 0.0 else body_q[parent]
            X_wp = parent_pose * X_wp
            X_wp_rest = body_q_rest[parent] * X_wp_rest
        child_pose = body_q_prev[child] if body_inv_mass[child] > 0.0 else body_q[child]
        X_wc = child_pose * joint_X_c[j]
        X_wc_rest = body_q_rest[child] * joint_X_c[j]
        dof = joint_qd_start[j]
        if jt == JointType.D6:
            dof = dof + joint_dof_dim[j, 0]
        kappa = compute_kappa(X_wp.q, X_wc.q, X_wp_rest.q, X_wc_rest.q)
        angle = wp.dot(kappa, wp.normalize(joint_axis[dof])) + joint_rest_angle[dof]
        reference = joint_angle_prev[dof]
        # Re-anchor winding after construction or reset instead of retaining old turns.
        if _world_selected(joint_world[j], pose_rebaseline_mask):
            reference = joint_rest_angle[dof]
        joint_angle_prev[dof] = _unwrap_hinge_angle(angle, reference)

    # 1. Penalty-k decay runs unconditionally (even for disabled joints).
    for s in range(c_dim):
        idx = c_start + s
        joint_penalty_k[idx] = wp.clamp(
            penalty_decay * joint_penalty_k[idx], joint_penalty_k_min[idx], joint_material_k[idx]
        )

    # 2. Auto-rho refresh under compliant ALM. Unconditional like the decay above
    #    (no enabled gate, to avoid a divergent branch); a disabled joint's rho is unused.
    if joint_compliant_alm == 1 and c_dim > 0 and child >= 0:
        jt = joint_type[j]
        if jt == JointType.ROD:
            linear_support = _joint_linear_rho_seed(parent, child, body_inv_mass, inv_dt_sq)
            angular_support = _joint_angular_rho_seed(parent, child, body_inv_mass, body_inv_inertia, inv_dt_sq)
            joint_rho[c_start] = _bilateral_auto_rho(linear_support, joint_material_k[c_start])
            joint_rho[c_start + 1] = _bilateral_auto_rho(linear_support, joint_material_k[c_start + 1])
            joint_rho[c_start + 2] = _bilateral_auto_rho(angular_support, joint_material_k[c_start + 2])
            joint_rho[c_start + 3] = _bilateral_auto_rho(angular_support, joint_material_k[c_start + 3])
        else:
            if joint_material_k[c_start] > 0.0:
                linear_support = _joint_linear_rho_seed(parent, child, body_inv_mass, inv_dt_sq)
                joint_rho[c_start] = _structural_joint_auto_rho(linear_support, joint_material_k[c_start])

            if c_dim > 1 and joint_material_k[c_start + 1] > 0.0:
                angular_support = _joint_angular_rho_seed(parent, child, body_inv_mass, body_inv_inertia, inv_dt_sq)
                joint_rho[c_start + 1] = _structural_joint_auto_rho(angular_support, joint_material_k[c_start + 1])

    # 3. Free DOFs use their exact scalar support; structural vec3 slots use
    #    the isotropic seeds above.
    if joint_compliant_alm == 1:
        jt = joint_type[j]
        linear_count = 0
        angular_count = 0
        if jt == JointType.PRISMATIC:
            linear_count = 1
        elif jt == JointType.REVOLUTE:
            angular_count = 1
        elif jt == JointType.D6:
            linear_count = joint_dof_dim[j, 0]
            angular_count = joint_dof_dim[j, 1]

        qd_start = joint_qd_start[j]
        has_material_row = bool(False)
        has_angular_material_row = bool(False)
        for axis in range(linear_count + angular_count):
            dof = qd_start + axis
            joint_drive_limit_support[dof] = 0.0
            if _drive_limit_needs_support(
                dof,
                joint_target_ke,
                joint_target_kd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
            ):
                has_material_row = True
                if axis >= linear_count:
                    has_angular_material_row = True
                if joint_enabled[j] and child >= 0:
                    joint_drive_lambda[dof] = lambda_retention * joint_drive_lambda[dof]
                    joint_limit_lambda[dof] = lambda_retention * joint_limit_lambda[dof]
                else:
                    joint_drive_lambda[dof] = 0.0
                    joint_limit_lambda[dof] = 0.0
            else:
                joint_drive_lambda[dof] = 0.0
                joint_limit_lambda[dof] = 0.0

        if joint_enabled[j] and child >= 0 and has_material_row:
            parent_pose = wp.transform_identity()
            if parent >= 0:
                parent_pose = body_q_prev[parent]
            child_pose = body_q_prev[child]
            X_wp = parent_pose * joint_X_p[j]
            X_wc = child_pose * joint_X_c[j]
            q_wp = wp.transform_get_rotation(X_wp)
            q_wc = wp.transform_get_rotation(X_wc)
            for axis in range(linear_count):
                dof = qd_start + axis
                if _drive_limit_needs_support(
                    dof,
                    joint_target_ke,
                    joint_target_kd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                ):
                    axis_world = wp.normalize(wp.quat_rotate(q_wp, joint_axis[dof]))
                    joint_drive_limit_support[dof] = _joint_axis_linear_support(
                        parent,
                        child,
                        parent_pose,
                        child_pose,
                        joint_X_p[j],
                        joint_X_c[j],
                        axis_world,
                        body_com,
                        body_inv_mass,
                        body_inv_inertia,
                        inv_dt_sq,
                    )

            if has_angular_material_row:
                q_wp_rest = wp.transform_get_rotation(
                    (body_q_rest[parent] * joint_X_p[j]) if parent >= 0 else joint_X_p[j]
                )
                q_wc_rest = wp.transform_get_rotation(body_q_rest[child] * joint_X_c[j])
                _kappa, angular_jacobian_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
                for axis in range(angular_count):
                    dof = qd_start + linear_count + axis
                    if _drive_limit_needs_support(
                        dof,
                        joint_target_ke,
                        joint_target_kd,
                        joint_limit_lower,
                        joint_limit_upper,
                        joint_limit_ke,
                    ):
                        gradient_world = angular_jacobian_world * wp.normalize(joint_axis[dof])
                        joint_drive_limit_support[dof] = _joint_axis_angular_support(
                            parent,
                            child,
                            parent_pose,
                            child_pose,
                            gradient_world,
                            body_inv_mass,
                            body_inv_inertia,
                            inv_dt_sq,
                        )

    # 4. C0 snapshot + lambda retention for stabilized structural slots.
    if not joint_enabled[j] or c_dim == 0 or child < 0:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero
        return

    jt = joint_type[j]

    # Rod joints have four structural slots, but AL state is stored as two vec3
    # blocks: linear = stretch/shear, angular = bend/twist.
    if jt == JointType.ROD:
        stretch_idx = c_start
        shear_idx = c_start + 1
        bend_idx = c_start + 2
        twist_idx = c_start + 3

        has_linear = int(0)
        has_angular = int(0)
        if joint_is_hard[stretch_idx] == 1 or joint_is_hard[shear_idx] == 1:
            has_linear = 1
        if joint_is_hard[bend_idx] == 1 or joint_is_hard[twist_idx] == 1:
            has_angular = 1
        if joint_compliant_alm == 1:
            if joint_material_k[stretch_idx] > 0.0 or joint_material_k[shear_idx] > 0.0:
                has_linear = 1
            if joint_material_k[bend_idx] > 0.0 or joint_material_k[twist_idx] > 0.0:
                has_angular = 1

        if has_linear == 0 and has_angular == 0:
            joint_C0_lin[j] = zero
            joint_lambda_lin[j] = zero
            joint_C0_ang[j] = zero
            joint_lambda_ang[j] = zero
            return

        if parent >= 0:
            X_wp = body_q_prev[parent] * joint_X_p[j]
        else:
            X_wp = joint_X_p[j]
        X_wc = body_q_prev[child] * joint_X_c[j]

        if has_linear == 1:
            x_p = wp.transform_get_translation(X_wp)
            x_c = wp.transform_get_translation(X_wc)
            # Parent-material residual: [shear_x, shear_y, stretch_z].
            joint_C0_lin[j] = wp.quat_rotate_inv(wp.transform_get_rotation(X_wp), x_c - x_p)
            joint_lambda_lin[j] = joint_lambda_lin[j] * lambda_retention
        else:
            joint_C0_lin[j] = zero
            joint_lambda_lin[j] = zero

        if has_angular == 1:
            q_wp = wp.transform_get_rotation(X_wp)
            q_wc = wp.transform_get_rotation(X_wc)
            joint_C0_ang[j] = compute_geometric_rod_kappa_cached_z(
                q_wp,
                q_wc,
                joint_rod_rest_kb_local[j],
                joint_rod_rest_twist[j],
            )
            joint_lambda_ang[j] = joint_lambda_ang[j] * lambda_retention
        else:
            joint_C0_ang[j] = zero
            joint_lambda_ang[j] = zero
        return

    # Non-rod joints have at most two structural slots here; drive/limit
    # slots are maintained separately.
    has_linear = int(0)
    has_angular = int(0)
    if joint_is_hard[c_start] == 1:
        has_linear = 1
    if c_dim > 1 and joint_is_hard[c_start + 1] == 1:
        has_angular = 1
    if joint_compliant_alm == 1:
        if joint_material_k[c_start] > 0.0:
            has_linear = 1
        if c_dim > 1 and joint_material_k[c_start + 1] > 0.0:
            has_angular = 1

    if has_linear == 0 and has_angular == 0:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero
        return

    if parent >= 0:
        X_wp = body_q_prev[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
    X_wc = body_q_prev[child] * joint_X_c[j]

    if has_linear == 1:
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        joint_C0_lin[j] = x_c - x_p
        joint_lambda_lin[j] = joint_lambda_lin[j] * lambda_retention
    else:
        joint_C0_lin[j] = zero
        joint_lambda_lin[j] = zero

    if has_angular == 1:
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        if parent >= 0:
            X_wp_rest = body_q_rest[parent] * joint_X_p[j]
        else:
            X_wp_rest = joint_X_p[j]
        X_wc_rest = body_q_rest[child] * joint_X_c[j]
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        joint_C0_ang[j] = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        joint_lambda_ang[j] = joint_lambda_ang[j] * lambda_retention
    else:
        joint_C0_ang[j] = zero
        joint_lambda_ang[j] = zero


@wp.kernel
def solve_rigid_body(
    dt: float,
    body_ids_in_color: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inv_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_inertia_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    adjacency: RigidForceElementAdjacencyInfo,
    cosserat: CosseratRodMaterial,
    # Joint data
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    # Joint constraint state (scalar constraints indexed via joint_constraint_start)
    joint_penalty_k: wp.array[float],
    joint_rho: wp.array[float],
    joint_material_k: wp.array[float],
    joint_penalty_kd: wp.array[float],
    # Dahl hysteresis parameters (frozen for this timestep, component-wise vec3 per joint)
    joint_sigma_start: wp.array[wp.vec3],
    joint_C_fric: wp.array[wp.vec3],
    # Drive parameters (DOF-indexed via joint_qd_start)
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    # Limit parameters (DOF-indexed via joint_qd_start)
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_is_hard: wp.array[wp.int32],
    stab_alpha: float,
    joint_compliant_alm: int,
    joint_dof_dim: wp.array2d[int],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    external_forces: wp.array[wp.vec3],
    external_torques: wp.array[wp.vec3],
    # Preaccumulated rigid-contact Hessian contributions
    external_hessian_ll: wp.array[wp.mat33],
    external_hessian_al: wp.array[wp.mat33],
    external_hessian_aa: wp.array[wp.mat33],
    # Output
    body_q_new: wp.array[wp.transform],
):
    """
    AVBD solve step for rigid bodies.

    Assembles inertial, joint, and collision contributions into a 6x6 SPD
    block system and solves via direct LDL^T.

    Algorithm:
      1. Compute inertial forces/Hessians
      2. Accumulate contact and joint forces/Hessians
      3. Update the pose from one 6x6 LDL^T solve

    Args:
        dt: Time step.
        body_ids_in_color: Body indices in current color group (for parallel coloring).
        body_q_prev: Previous body transforms (for damping and friction).
        body_q_rest: Rest transforms (for joint targets).
        body_mass: Body masses.
        body_inv_mass: Inverse masses (0 for kinematic bodies).
        body_inertia: Inertia tensors (local body frame).
        body_inertia_q: Inertial target transforms (from forward integration).
        body_com: Center of mass offsets (local body frame).
        adjacency: Body-joint adjacency (CSR format).
        joint_*: Joint configuration arrays.
        joint_penalty_k: Per-constraint legacy penalty stiffness.
        joint_sigma_start: Dahl hysteresis state at start of step.
        joint_C_fric: Dahl friction configuration per joint.
        external_forces: External linear forces from rigid contacts.
        external_torques: External angular torques from rigid contacts.
        external_hessian_ll: Preaccumulated rigid-contact linear block.
        external_hessian_al: Preaccumulated rigid-contact angular-linear block.
        external_hessian_aa: Preaccumulated rigid-contact angular block.
        body_q: Current body transforms (input).
        body_q_new: Updated body transforms (output) for the current solve sweep.

    Note:
      - All forces, torques, and Hessian blocks are expressed in the world frame.
    """
    tid = wp.tid()
    body_index = body_ids_in_color[tid]

    q_current = body_q[body_index]

    # Early exit for kinematic bodies
    if body_inv_mass[body_index] == 0.0:
        body_q_new[body_index] = q_current
        return

    # Inertial force and Hessian
    dt_sqr_reciprocal = 1.0 / (dt * dt)

    # Read body properties
    q_inertial = body_inertia_q[body_index]
    body_com_local = body_com[body_index]
    m = body_mass[body_index]
    I_body = body_inertia[body_index]

    # Extract poses
    pos_current = wp.transform_get_translation(q_current)
    rot_current = wp.transform_get_rotation(q_current)
    pos_star = wp.transform_get_translation(q_inertial)
    rot_star = wp.transform_get_rotation(q_inertial)

    # Compute COM positions
    com_current = pos_current + wp.quat_rotate(rot_current, body_com_local)
    com_star = pos_star + wp.quat_rotate(rot_star, body_com_local)

    # Linear inertial force and Hessian
    inertial_coeff = m * dt_sqr_reciprocal
    f_lin = (com_star - com_current) * inertial_coeff

    # Compute relative rotation via quaternion difference
    # dq = q_current^-1 * q_star
    q_delta = wp.mul(wp.quat_inverse(rot_current), rot_star)

    # Enforce shortest path (w > 0) to avoid double-cover ambiguity
    if q_delta[3] < 0.0:
        q_delta = wp.quat(-q_delta[0], -q_delta[1], -q_delta[2], -q_delta[3])

    # Rotation vector
    axis_body, angle_body = wp.quat_to_axis_angle(q_delta)
    theta_body = axis_body * angle_body

    # Angular inertial torque
    tau_body = I_body * (theta_body * dt_sqr_reciprocal)
    tau_world = wp.quat_rotate(rot_current, tau_body)

    # Angular Hessian in world frame: use full inertia (supports off-diagonal products of inertia)
    R_cur = wp.quat_to_matrix(rot_current)
    I_world = R_cur * I_body * wp.transpose(R_cur)
    angular_hessian = dt_sqr_reciprocal * I_world

    # Accumulate external forces (rigid contacts)
    # Read external contributions
    ext_torque = external_torques[body_index]
    ext_force = external_forces[body_index]
    ext_h_aa = external_hessian_aa[body_index]
    ext_h_al = external_hessian_al[body_index]
    ext_h_ll = external_hessian_ll[body_index]

    f_torque = tau_world + ext_torque
    f_force = f_lin + ext_force

    h_aa = angular_hessian + ext_h_aa
    h_al = ext_h_al
    h_ll = wp.mat33(
        ext_h_ll[0, 0] + inertial_coeff,
        ext_h_ll[0, 1],
        ext_h_ll[0, 2],
        ext_h_ll[1, 0],
        ext_h_ll[1, 1] + inertial_coeff,
        ext_h_ll[1, 2],
        ext_h_ll[2, 0],
        ext_h_ll[2, 1],
        ext_h_ll[2, 2] + inertial_coeff,
    )

    # Accumulate joint forces (constraints)
    num_adj_joints = get_body_num_adjacent_joints(adjacency, body_index)
    for joint_counter in range(num_adj_joints):
        joint_idx = get_body_adjacent_joint_id(adjacency, body_index, joint_counter)
        if cosserat.enabled.shape[0] > 0 and cosserat.enabled[joint_idx]:
            joint_force, joint_torque, joint_H_ll, joint_H_al, joint_H_aa = evaluate_cosserat_rod_force_hessian(
                body_index,
                joint_idx,
                body_q,
                body_q_prev,
                body_q_rest,
                body_com,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_X_p,
                joint_X_c,
                cosserat,
                dt,
            )
        else:
            joint_force, joint_torque, joint_H_ll, joint_H_al, joint_H_aa = evaluate_joint_force_hessian(
                body_index,
                joint_idx,
                body_q,
                body_q_prev,
                body_q_rest,
                body_com,
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_X_p,
                joint_X_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                joint_penalty_k,
                joint_rho,
                joint_material_k,
                joint_penalty_kd,
                joint_sigma_start,
                joint_C_fric,
                joint_target_ke,
                joint_target_kd,
                joint_target_q,
                joint_target_qd,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
                joint_lambda_lin,
                joint_lambda_ang,
                joint_C0_lin,
                joint_C0_ang,
                joint_is_hard,
                stab_alpha,
                joint_compliant_alm,
                joint_dof_dim,
                joint_rest_angle,
                joint_angle_prev,
                dt,
            )

        f_force = f_force + joint_force
        f_torque = f_torque + joint_torque

        h_ll = h_ll + joint_H_ll
        h_al = h_al + joint_H_al
        h_aa = h_aa + joint_H_aa

    # Regularize angular Hessian
    trA = wp.trace(h_aa) / 3.0
    epsA = 1.0e-9 * (trA + 1.0)
    h_aa[0, 0] = h_aa[0, 0] + epsA
    h_aa[1, 1] = h_aa[1, 1] + epsA
    h_aa[2, 2] = h_aa[2, 2] + epsA

    # Solve 6x6 system via direct LDL^T
    x_inc, w_world = ldlt6_solve(h_ll, h_aa, h_al, f_force, f_torque)

    # Update pose from increments
    # Convert angular increment to quaternion
    if _USE_SMALL_ANGLE_APPROX:
        half_w = w_world * 0.5
        dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
        dq_world = wp.normalize(dq_world)
    else:
        ang_mag = wp.length(w_world)
        if ang_mag > _SMALL_ANGLE_EPS:
            dq_world = wp.quat_from_axis_angle(w_world / ang_mag, ang_mag)
        else:
            half_w = w_world * 0.5
            dq_world = wp.quat(half_w[0], half_w[1], half_w[2], 1.0)
            dq_world = wp.normalize(dq_world)

    # Apply rotation
    rot_new = wp.mul(dq_world, rot_current)
    rot_new = wp.normalize(rot_new)

    # Update position
    com_new = com_current + x_inc
    pos_new = com_new - wp.quat_rotate(rot_new, body_com_local)

    body_q_new[body_index] = wp.transform(pos_new, rot_new)


@wp.kernel
def update_duals_joint(
    # Inputs
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_constraint_start: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_q_rest: wp.array[wp.transform],
    joint_dof_dim: wp.array2d[int],
    joint_C0_lin: wp.array[wp.vec3],
    joint_C0_ang: wp.array[wp.vec3],
    joint_is_hard: wp.array[wp.int32],
    stab_alpha: float,
    joint_material_k: wp.array[float],
    joint_rho: wp.array[float],
    joint_compliant_alm: int,
    beta_lin: float,
    beta_ang: float,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_rest_angle: wp.array[float],
    joint_angle_prev: wp.array[float],
    joint_drive_limit_support: wp.array[float],
    dt: float,
    # Input/output
    joint_penalty_k: wp.array[float],
    joint_lambda_lin: wp.array[wp.vec3],
    joint_lambda_ang: wp.array[wp.vec3],
    joint_drive_lambda: wp.array[float],
    joint_limit_lambda: wp.array[float],
):
    """Update joint duals / legacy penalties each iteration.

    ALM structural and legacy-hard slots update vector multipliers; legacy soft
    only ramps penalty. Drive/limit: legacy ramps penalty, ALM uses separate
    scalar lambdas (limits half-line projected). Rho is fixed within the step.
    """
    j = wp.tid()

    if not joint_enabled[j]:
        return

    parent = joint_parent[j]
    child = joint_child[j]

    # Early exit for invalid joints
    if child < 0:
        return

    jt = joint_type[j]
    if (
        jt != JointType.ROD
        and jt != JointType.BALL
        and jt != JointType.FIXED
        and jt != JointType.REVOLUTE
        and jt != JointType.PRISMATIC
        and jt != JointType.D6
    ):
        return

    # Read solver constraint start index
    c_start = joint_constraint_start[j]

    # Compute joint frames in world space
    if parent >= 0:
        X_wp = body_q[parent] * joint_X_p[j]
        X_wp_prev = body_q_prev[parent] * joint_X_p[j]
    else:
        X_wp = joint_X_p[j]
        X_wp_prev = joint_X_p[j]
    X_wc = body_q[child] * joint_X_c[j]
    X_wc_prev = body_q_prev[child] * joint_X_c[j]

    # ROD joint: fixed stretch/shear/bend/twist slots.
    if jt == JointType.ROD:
        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p

        kappa = compute_geometric_rod_kappa_cached_z(
            q_wp,
            q_wc,
            joint_rod_rest_kb_local[j],
            joint_rod_rest_twist[j],
        )

        # Linear penalty update in the parent-material frame: local
        # u = [shear_x, shear_y, stretch_z], so stretch is z and shear is xy.
        stretch_idx = c_start
        shear_idx = c_start + 1
        u = wp.quat_rotate_inv(q_wp, C_vec)
        lambda_lin = joint_lambda_lin[j]
        C0_lin = joint_C0_lin[j]

        u_stretch = wp.vec3(0.0, 0.0, u[2])
        lam_stretch = _update_joint_structural_dual(
            u_stretch,
            wp.vec3(0.0, 0.0, C0_lin[2]),
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            stretch_idx,
            wp.vec3(0.0, 0.0, lambda_lin[2]),
            joint_compliant_alm,
            beta_lin,
        )
        if joint_compliant_alm == 0 and joint_is_hard[stretch_idx] == 0:
            lam_stretch = wp.vec3(0.0)

        u_shear = wp.vec3(u[0], u[1], 0.0)
        lam_shear = _update_joint_structural_dual(
            u_shear,
            wp.vec3(C0_lin[0], C0_lin[1], 0.0),
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            shear_idx,
            wp.vec3(lambda_lin[0], lambda_lin[1], 0.0),
            joint_compliant_alm,
            beta_lin,
        )
        if joint_compliant_alm == 0 and joint_is_hard[shear_idx] == 0:
            lam_shear = wp.vec3(0.0)
        joint_lambda_lin[j] = lam_stretch + lam_shear

        bend_idx = c_start + 2
        twist_idx = c_start + 3
        lambda_ang = joint_lambda_ang[j]
        C0_ang = joint_C0_ang[j]

        kappa_bend = wp.vec3(kappa[0], kappa[1], 0.0)
        lam_bend = _update_joint_structural_dual(
            kappa_bend,
            wp.vec3(C0_ang[0], C0_ang[1], 0.0),
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            bend_idx,
            wp.vec3(lambda_ang[0], lambda_ang[1], 0.0),
            joint_compliant_alm,
            beta_ang,
        )
        if joint_compliant_alm == 0 and joint_is_hard[bend_idx] == 0:
            lam_bend = wp.vec3(0.0)

        kappa_twist = wp.vec3(0.0, 0.0, kappa[2])
        lam_twist = _update_joint_structural_dual(
            kappa_twist,
            wp.vec3(0.0, 0.0, C0_ang[2]),
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            twist_idx,
            wp.vec3(0.0, 0.0, lambda_ang[2]),
            joint_compliant_alm,
            beta_ang,
        )
        if joint_compliant_alm == 0 and joint_is_hard[twist_idx] == 0:
            lam_twist = wp.vec3(0.0)
        joint_lambda_ang[j] = lam_bend + lam_twist
        return

    # BALL joint: update isotropic linear anchor-coincidence penalty (single scalar).
    if jt == JointType.BALL:
        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p

        i0 = c_start
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec,
            joint_C0_lin[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i0,
            joint_lambda_lin[j],
            joint_compliant_alm,
            beta_lin,
        )
        return

    if parent >= 0:
        X_wp_rest = body_q_rest[parent] * joint_X_p[j]
    else:
        X_wp_rest = joint_X_p[j]
    X_wc_rest = body_q_rest[child] * joint_X_c[j]

    # FIXED joint: update isotropic linear + isotropic angular penalties (2 scalars).
    if jt == JointType.FIXED:
        i_lin = c_start + 0
        i_ang = c_start + 1

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec_lin = x_c - x_p
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_lin,
            joint_C0_lin[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_lin,
            joint_lambda_lin[j],
            joint_compliant_alm,
            beta_lin,
        )

        q_wp = wp.transform_get_rotation(X_wp)
        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa,
            joint_C0_ang[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_ang,
            joint_lambda_ang[j],
            joint_compliant_alm,
            beta_ang,
        )
        return

    # REVOLUTE joint: isotropic linear + perpendicular angular penalties (2 scalars).
    if jt == JointType.REVOLUTE:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 0, 1, q_wp)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec_lin = P_lin * (x_c - x_p)
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_lin,
            P_lin * joint_C0_lin[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_lin,
            joint_lambda_lin[j],
            joint_compliant_alm,
            beta_lin,
        )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        kappa_perp = P_ang * kappa
        lam_old = P_ang * joint_lambda_ang[j]
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa_perp,
            P_ang * joint_C0_ang[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_ang,
            lam_old,
            joint_compliant_alm,
            beta_ang,
        )

        # Drive/limit dual update for free angular DOF (slot c_start + 2)
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[j],
            c_start + 2,
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_penalty_k,
            joint_compliant_alm,
        )
        has_drive = _drive_row_needs_state_update(axis_dl.material_drive_ke, axis_dl.drive_kd, joint_compliant_alm)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            a = wp.normalize(joint_axis[qd_start])
            theta_abs = _unwrap_hinge_angle(wp.dot(kappa, a) + joint_rest_angle[dof_idx], joint_angle_prev[dof_idx])
            q_wp_prev = wp.transform_get_rotation(X_wp_prev)
            q_wc_prev = wp.transform_get_rotation(X_wc_prev)
            omega_p = quat_velocity(q_wp, q_wp_prev, dt)
            omega_c = quat_velocity(q_wc, q_wc_prev, dt)
            _kappa, J_world = compute_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest)
            rate = wp.dot(compute_kappa_dot(J_world, omega_p, omega_c), a)
            _update_joint_axis_drive_limit_state(
                axis_dl,
                theta_abs,
                rate,
                has_drive,
                has_limits,
                dof_idx,
                c_start + 2,
                beta_ang,
                1.0 / dt,
                joint_penalty_k,
                joint_material_k,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
                joint_compliant_alm,
            )
        return

    # PRISMATIC joint: perpendicular linear + isotropic angular penalties (2 scalars).
    if jt == JointType.PRISMATIC:
        i_lin = c_start + 0
        i_ang = c_start + 1
        qd_start = joint_qd_start[j]
        q_wp = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, 1, 0, q_wp)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        C_vec_perp = P_lin * C_vec
        # P_lin rotates with the parent; re-project stored lambda into the current
        # constrained subspace before accumulating.
        lam_old = P_lin * joint_lambda_lin[j]
        joint_lambda_lin[j] = _update_joint_structural_dual(
            C_vec_perp,
            P_lin * joint_C0_lin[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_lin,
            lam_old,
            joint_compliant_alm,
            beta_lin,
        )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa = compute_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
        kappa_perp = P_ang * kappa
        joint_lambda_ang[j] = _update_joint_structural_dual(
            kappa_perp,
            P_ang * joint_C0_ang[j],
            stab_alpha,
            joint_penalty_k,
            joint_rho,
            joint_material_k,
            joint_is_hard,
            i_ang,
            joint_lambda_ang[j],
            joint_compliant_alm,
            beta_ang,
        )

        # Drive/limit dual update for free linear DOF (slot c_start + 2)
        dof_idx = qd_start
        axis_dl = _load_joint_axis_drive_limit(
            dof_idx,
            joint_target_q_start[j],
            c_start + 2,
            joint_target_ke,
            joint_target_kd,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            joint_limit_ke,
            joint_limit_kd,
            joint_penalty_k,
            joint_compliant_alm,
        )
        has_drive = _drive_row_needs_state_update(axis_dl.material_drive_ke, axis_dl.drive_kd, joint_compliant_alm)
        has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

        if has_drive or has_limits:
            axis_w_dl = wp.normalize(wp.quat_rotate(q_wp, joint_axis[qd_start]))
            d_along = wp.dot(C_vec, axis_w_dl)
            x_p_prev = wp.transform_get_translation(X_wp_prev)
            x_c_prev = wp.transform_get_translation(X_wc_prev)
            rate = wp.dot((C_vec - (x_c_prev - x_p_prev)) / dt, axis_w_dl)
            _update_joint_axis_drive_limit_state(
                axis_dl,
                d_along,
                rate,
                has_drive,
                has_limits,
                dof_idx,
                c_start + 2,
                beta_lin,
                1.0 / dt,
                joint_penalty_k,
                joint_material_k,
                joint_drive_limit_support,
                joint_drive_lambda,
                joint_limit_lambda,
                joint_compliant_alm,
            )
        return

    # D6 joint: projected linear + projected angular penalties (2 scalars).
    if jt == JointType.D6:
        i_lin = c_start + 0
        i_ang = c_start + 1
        lin_count = joint_dof_dim[j, 0]
        ang_count = joint_dof_dim[j, 1]
        qd_start = joint_qd_start[j]
        q_wp_rot = wp.transform_get_rotation(X_wp)
        P_lin, P_ang = build_joint_projectors(jt, joint_axis, qd_start, lin_count, ang_count, q_wp_rot)

        x_p = wp.transform_get_translation(X_wp)
        x_c = wp.transform_get_translation(X_wc)
        C_vec = x_c - x_p
        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        C_vec_prev = x_c_prev - x_p_prev
        if lin_count < 3:
            C_vec_perp = P_lin * C_vec
            # P_lin rotates with the parent; re-project stored lambda into the current
            # constrained subspace before accumulating.
            lam_old = P_lin * joint_lambda_lin[j]
            joint_lambda_lin[j] = _update_joint_structural_dual(
                C_vec_perp,
                P_lin * joint_C0_lin[j],
                stab_alpha,
                joint_penalty_k,
                joint_rho,
                joint_material_k,
                joint_is_hard,
                i_lin,
                lam_old,
                joint_compliant_alm,
                beta_lin,
            )

        q_wc = wp.transform_get_rotation(X_wc)
        q_wp_prev = wp.transform_get_rotation(X_wp_prev)
        q_wc_prev = wp.transform_get_rotation(X_wc_prev)
        q_wp_rest = wp.transform_get_rotation(X_wp_rest)
        q_wc_rest = wp.transform_get_rotation(X_wc_rest)
        kappa, J_world = compute_kappa_and_jacobian(q_wp_rot, q_wc, q_wp_rest, q_wc_rest)
        omega_p = quat_velocity(q_wp_rot, q_wp_prev, dt)
        omega_c = quat_velocity(q_wc, q_wc_prev, dt)
        dkappa_dt = compute_kappa_dot(J_world, omega_p, omega_c)
        inv_dt = 1.0 / dt
        if ang_count < 3:
            kappa_perp = P_ang * kappa
            lam_old = P_ang * joint_lambda_ang[j]
            joint_lambda_ang[j] = _update_joint_structural_dual(
                kappa_perp,
                P_ang * joint_C0_ang[j],
                stab_alpha,
                joint_penalty_k,
                joint_rho,
                joint_material_k,
                joint_is_hard,
                i_ang,
                lam_old,
                joint_compliant_alm,
                beta_ang,
            )

        # Drive/limit dual update for D6 free DOFs
        target_q_base = joint_target_q_start[j]
        for li in range(3):
            if li < lin_count:
                dof_idx = qd_start + li
                axis_dl = _load_joint_axis_drive_limit(
                    dof_idx,
                    target_q_base + li,
                    c_start + 2 + li,
                    joint_target_ke,
                    joint_target_kd,
                    joint_target_q,
                    joint_target_qd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                    joint_limit_kd,
                    joint_penalty_k,
                    joint_compliant_alm,
                )
                has_drive = _drive_row_needs_state_update(
                    axis_dl.material_drive_ke, axis_dl.drive_kd, joint_compliant_alm
                )
                has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                if has_drive or has_limits:
                    axis_w_dl = wp.normalize(wp.quat_rotate(q_wp_rot, joint_axis[dof_idx]))
                    _update_joint_axis_drive_limit_state(
                        axis_dl,
                        wp.dot(C_vec, axis_w_dl),
                        wp.dot((C_vec - C_vec_prev) / dt, axis_w_dl),
                        has_drive,
                        has_limits,
                        dof_idx,
                        c_start + 2 + li,
                        beta_lin,
                        inv_dt,
                        joint_penalty_k,
                        joint_material_k,
                        joint_drive_limit_support,
                        joint_drive_lambda,
                        joint_limit_lambda,
                        joint_compliant_alm,
                    )

        for ai in range(3):
            if ai < ang_count:
                dof_idx = qd_start + lin_count + ai
                axis_dl = _load_joint_axis_drive_limit(
                    dof_idx,
                    target_q_base + lin_count + ai,
                    c_start + 2 + lin_count + ai,
                    joint_target_ke,
                    joint_target_kd,
                    joint_target_q,
                    joint_target_qd,
                    joint_limit_lower,
                    joint_limit_upper,
                    joint_limit_ke,
                    joint_limit_kd,
                    joint_penalty_k,
                    joint_compliant_alm,
                )
                has_drive = _drive_row_needs_state_update(
                    axis_dl.material_drive_ke, axis_dl.drive_kd, joint_compliant_alm
                )
                has_limits = _limit_row_exists(axis_dl.material_limit_ke, axis_dl.lower, axis_dl.upper)

                if has_drive or has_limits:
                    a_dl = wp.normalize(joint_axis[dof_idx])
                    theta_abs = wp.dot(kappa, a_dl) + joint_rest_angle[dof_idx]
                    if ang_count == 1:
                        theta_abs = _unwrap_hinge_angle(theta_abs, joint_angle_prev[dof_idx])
                    _update_joint_axis_drive_limit_state(
                        axis_dl,
                        theta_abs,
                        wp.dot(dkappa_dt, a_dl),
                        has_drive,
                        has_limits,
                        dof_idx,
                        c_start + 2 + lin_count + ai,
                        beta_ang,
                        inv_dt,
                        joint_penalty_k,
                        joint_material_k,
                        joint_drive_limit_support,
                        joint_drive_lambda,
                        joint_limit_lambda,
                        joint_compliant_alm,
                    )
        return
