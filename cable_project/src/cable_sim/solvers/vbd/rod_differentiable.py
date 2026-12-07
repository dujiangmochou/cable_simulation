# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Out-of-place Cosserat VBD steps and checkpointed rollouts.

The material forces are shared with forward VBD. Optional capsule contacts
use a separate barrier model; no global Jacobian is assembled.
"""

import math
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import warp as wp

from cable_sim.solvers.vbd.rigid_vbd_kernels import (
    compute_cosserat_kappa_and_jacobian,
    evaluate_cosserat_rod_force_hessian,
)
from cable_sim.solvers.vbd.rod_contact import (
    CapsuleContact,
    RodContacts,
    _friction_index,
    _pair_terms,
    contact_terms,
    contact_wrenches,
    empty_contacts,
)
from cable_sim.solvers.vbd.rod_cosserat import (
    _ATTRIBUTES,
    _HISTORY_FIELDS,
    CosseratRodMaterial,
    cable_angular_return,
    dahl_response,
    rotation_log,
    rotation_velocity,
)
from cable_sim.solvers.vbd.rod_friction import StaticFriction, get_history, history_arrays, set_history
from cable_sim.solvers.vbd.rod_friction import allocate as allocate_friction
from cable_sim.solvers.vbd.rod_kinematics import _check_targets
from newton._src.geometry.types import GeoType
from newton._src.sim import BodyFlags, State
from newton._src.solvers.solver import integrate_rigid_body
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    RigidForceElementAdjacencyInfo,
    get_body_adjacent_joint_id,
    get_body_num_adjacent_joints,
    ldlt6_solve,
)


@wp.func
def _solve(ll: wp.mat33, aa: wp.mat33, al: wp.mat33, linear: wp.vec3, angular: wp.vec3):
    x, w = ldlt6_solve(ll, aa, al, linear, angular)
    return wp.spatial_vector(x, w)


@wp.func_grad(_solve)
def _solve_grad(
    ll: wp.mat33, aa: wp.mat33, al: wp.mat33, linear: wp.vec3, angular: wp.vec3, adj_ret: wp.spatial_vector
):
    # LDLT reads the lower triangle. Account for both symmetric entries there.
    x, w = ldlt6_solve(ll, aa, al, linear, angular)
    u, v = ldlt6_solve(ll, aa, al, wp.spatial_top(adj_ret), wp.spatial_bottom(adj_ret))
    grad_ll = wp.mat33(0.0)
    grad_aa = wp.mat33(0.0)
    for i in range(3):
        grad_ll[i, i] = -u[i] * x[i]
        grad_aa[i, i] = -v[i] * w[i]
        for j in range(i):
            grad_ll[i, j] = -u[i] * x[j] - u[j] * x[i]
            grad_aa[i, j] = -v[i] * w[j] - v[j] * w[i]
    wp.adjoint[ll] += grad_ll
    wp.adjoint[aa] += grad_aa
    wp.adjoint[al] += -wp.outer(v, x) - wp.outer(w, u)
    wp.adjoint[linear] += u
    wp.adjoint[angular] += v


@wp.kernel
def _resolve_coefficients(
    authored: wp.array[wp.vec3],
    inherited: wp.array[float],
    starts: wp.array[int],
    angular: bool,
    mask: wp.vec3,
    result: wp.array[wp.vec3],
):
    j = wp.tid()
    value = authored[j]
    offset = starts[j]
    slots = wp.vec3i(0, 1, 1)
    if angular:
        slots = wp.vec3i(2, 2, 3)
    for axis in range(3):
        if value[axis] == -1.0:
            value[axis] = inherited[offset + slots[axis]]
    # Indexed vector assignment retains component adjoints in Warp. Mask the
    # whole result so disabled coefficients have exactly zero derivatives.
    result[j] = wp.cw_mul(value, mask)


@wp.kernel
def _bend_yield_angles(authored: wp.array[wp.vec3], result: wp.array[wp.vec3]):
    j = wp.tid()
    value = authored[j]
    result[j] = wp.vec3(value[0], value[1], 0.0)


@wp.kernel
def _predict(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    forces: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    inertia: wp.array[wp.mat33],
    inverse_mass: wp.array[float],
    inverse_inertia: wp.array[wp.mat33],
    flags: wp.array[int],
    worlds: wp.array[int],
    gravity: wp.array[wp.vec3],
    targets: wp.array[wp.transform],
    use_targets: bool,
    dt: float,
    predicted: wp.array[wp.transform],
):
    i = wp.tid()
    pose = poses[i]
    if use_targets and (flags[i] & BodyFlags.KINEMATIC) != 0:
        target = targets[i]
        pose = wp.transform(wp.transform_get_translation(target), wp.normalize(wp.transform_get_rotation(target)))
    if (flags[i] & BodyFlags.KINEMATIC) == 0 and inverse_mass[i] > 0.0:
        pose, _velocity = integrate_rigid_body(
            pose,
            velocities[i],
            forces[i],
            com[i],
            inertia[i],
            inverse_mass[i],
            inverse_inertia[i],
            gravity[worlds[i]],
            0.0,
            dt,
        )
    predicted[i] = pose


@wp.func
def _joint_terms(
    i: int,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    adjacency: RigidForceElementAdjacencyInfo,
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    dt: float,
):
    # Keep the dynamic reduction behind a function boundary: Warp must replay
    # the complete sums before differentiating the nonlinear solve that uses them.
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    ll = wp.mat33(0.0)
    aa = wp.mat33(0.0)
    al = wp.mat33(0.0)
    for adjacent in range(get_body_num_adjacent_joints(adjacency, i)):
        j = get_body_adjacent_joint_id(adjacency, i, adjacent)
        f, t, jll, jal, jaa = evaluate_cosserat_rod_force_hessian(
            i, j, poses, previous, rest, com, enabled, parents, children, xp, xc, material, dt
        )
        force = force + f
        torque = torque + t
        ll = ll + jll
        al = al + jal
        aa = aa + jaa
    return force, torque, ll, al, aa


@wp.func
def _update_pose(
    pose: wp.transform,
    target: wp.transform,
    com: wp.vec3,
    mass: float,
    inertia: wp.mat33,
    force: wp.vec3,
    torque: wp.vec3,
    jll: wp.mat33,
    al: wp.mat33,
    jaa: wp.mat33,
    dt: float,
):
    rotation = wp.transform_get_rotation(pose)
    center = wp.transform_point(pose, com)
    inverse_dt2 = 1.0 / (dt * dt)
    coefficient = mass * inverse_dt2
    force = force + coefficient * (wp.transform_point(target, com) - center)
    angle = rotation_log(wp.quat_inverse(rotation) * wp.transform_get_rotation(target))
    torque = torque + wp.quat_rotate(rotation, inertia * (inverse_dt2 * angle))
    R = wp.quat_to_matrix(rotation)
    ll = coefficient * wp.identity(3, float) + jll
    aa = inverse_dt2 * R * inertia * wp.transpose(R) + jaa
    aa = aa + (1.0e-9 * (wp.trace(aa) / 3.0 + 1.0)) * wp.identity(3, float)
    increment = _solve(ll, aa, al, force, torque)
    half = 0.5 * wp.spatial_bottom(increment)
    delta = wp.normalize(wp.quat(half[0], half[1], half[2], 1.0))
    rotation_new = wp.normalize(delta * rotation)
    position = center + wp.spatial_top(increment) - wp.quat_rotate(rotation_new, com)
    return wp.transform(position, rotation_new)


@wp.struct
class _ContactTerms:
    force: wp.array[wp.vec3]
    torque: wp.array[wp.vec3]
    ll: wp.array[wp.mat33]
    al: wp.array[wp.mat33]
    aa: wp.array[wp.mat33]


@wp.kernel
def _freeze_contact(
    color: int,
    colors: wp.array[int],
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    flags: wp.array[int],
    contacts: RodContacts,
    dt: float,
    terms: _ContactTerms,
):
    i = wp.tid()
    if colors[i] == color and inverse_mass[i] != 0.0 and (flags[i] & BodyFlags.KINEMATIC) == 0:
        f, t, ll, al, aa = contact_terms(i, contacts, poses, previous, com, dt)
        terms.force[i] = f
        terms.torque[i] = t
        terms.ll[i] = ll
        terms.al[i] = al
        terms.aa[i] = aa


@wp.kernel
def _solve_color(
    color: int,
    colors: wp.array[int],
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    predicted: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    mass: wp.array[float],
    inverse_mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    flags: wp.array[int],
    adjacency: RigidForceElementAdjacencyInfo,
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    contacts: RodContacts,
    use_contact: bool,
    frozen: _ContactTerms,
    frozen_contact: bool,
    dt: float,
    output: wp.array[wp.transform],
):
    i = wp.tid()
    pose = poses[i]
    if (flags[i] & BodyFlags.KINEMATIC) != 0:
        # Propose the target together with each body-color update. The common
        # contact line search limits tools and rods along the same checked path.
        output[i] = predicted[i]
        return
    if colors[i] != color or inverse_mass[i] == 0.0:
        output[i] = pose
        return
    force, torque, jll, al, jaa = _joint_terms(
        i, poses, previous, rest, com, adjacency, enabled, parents, children, xp, xc, material, dt
    )
    if frozen_contact:
        force = force + frozen.force[i]
        torque = torque + frozen.torque[i]
        jll = jll + frozen.ll[i]
        al = al + frozen.al[i]
        jaa = jaa + frozen.aa[i]
    elif use_contact:
        cf, ct, contact_ll, contact_al, contact_aa = contact_terms(i, contacts, poses, previous, com, dt)
        force = force + cf
        torque = torque + ct
        jll = jll + contact_ll
        al = al + contact_al
        jaa = jaa + contact_aa
    output[i] = _update_pose(pose, predicted[i], com[i], mass[i], inertia[i], force, torque, jll, al, jaa, dt)


@wp.kernel
def _assemble_color(
    color: int,
    colors: wp.array[int],
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    flags: wp.array[int],
    adjacency: RigidForceElementAdjacencyInfo,
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    contacts: RodContacts,
    use_contact: bool,
    frozen: _ContactTerms,
    frozen_contact: bool,
    dt: float,
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    ll: wp.array[wp.mat33],
    al: wp.array[wp.mat33],
    aa: wp.array[wp.mat33],
):
    i = wp.tid()
    if colors[i] == color and inverse_mass[i] != 0.0 and (flags[i] & BodyFlags.KINEMATIC) == 0:
        # Inline the linear reductions here. Unlike _solve_color(), no
        # nonlinear operation consumes them until the next kernel, so Warp
        # can replay each contribution only during its reverse loop.
        f, t = wp.vec3(0.0), wp.vec3(0.0)
        jll, jal, jaa = wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)
        for adjacent in range(get_body_num_adjacent_joints(adjacency, i)):
            j = get_body_adjacent_joint_id(adjacency, i, adjacent)
            jf, jt, hll, hal, haa = evaluate_cosserat_rod_force_hessian(
                i, j, poses, previous, rest, com, enabled, parents, children, xp, xc, material, dt
            )
            f = f + jf
            t = t + jt
            jll = jll + hll
            jal = jal + hal
            jaa = jaa + haa
        if frozen_contact:
            f = f + frozen.force[i]
            t = t + frozen.torque[i]
            jll = jll + frozen.ll[i]
            jal = jal + frozen.al[i]
            jaa = jaa + frozen.aa[i]
        elif use_contact:
            # Keep the same reduction order as contact_terms(), including
            # separate normal and friction additions, for identical primals.
            cf, ct = wp.vec3(0.0), wp.vec3(0.0)
            contact_ll, contact_al, contact_aa = wp.mat33(0.0), wp.mat33(0.0), wp.mat33(0.0)
            center = wp.transform_point(poses[i], com[i])
            for entry in range(contacts.body_offsets[i], contacts.body_offsets[i + 1]):
                row = contacts.body_shapes[entry]
                for slot in range(contacts.counts[row]):
                    other = contacts.neighbors[row, slot]
                    a = contacts.shapes[wp.min(row, other)]
                    b = contacts.shapes[wp.max(row, other)]
                    index = int(0)
                    if contacts.static_friction:
                        index = _friction_index(contacts, row, slot)
                    normal, tangent, point, friction_point, h, ht, ha = _pair_terms(
                        contacts, poses, previous, a, b, index, dt
                    )
                    if contacts.shape_body[b] == i:
                        normal = -normal
                        tangent = -tangent
                    lever = point - center
                    skew = wp.skew(lever)
                    cf = cf + normal
                    ct = ct + wp.cross(lever, normal)
                    contact_ll = contact_ll + h
                    contact_al = contact_al + skew * h
                    contact_aa = contact_aa - skew * h * skew
                    if contacts.types[contacts.shapes[row]] == GeoType.CAPSULE:
                        contact_aa = contact_aa + ha
                    if contacts.static_friction:
                        lever_f = friction_point - center
                        skew_f = wp.skew(lever_f)
                        cf = cf + tangent
                        ct = ct + wp.cross(lever_f, tangent)
                        contact_ll = contact_ll + ht
                        contact_al = contact_al + skew_f * ht
                        contact_aa = contact_aa - skew_f * ht * skew_f
            f = f + cf
            t = t + ct
            jll = jll + contact_ll
            jal = jal + contact_al
            jaa = jaa + contact_aa
        force[i] = f
        torque[i] = t
        ll[i] = jll
        al[i] = jal
        aa[i] = jaa


@wp.kernel
def _apply_color(
    color: int,
    colors: wp.array[int],
    poses: wp.array[wp.transform],
    predicted: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    mass: wp.array[float],
    inverse_mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    flags: wp.array[int],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    ll: wp.array[wp.mat33],
    al: wp.array[wp.mat33],
    aa: wp.array[wp.mat33],
    dt: float,
    output: wp.array[wp.transform],
):
    i = wp.tid()
    if (flags[i] & BodyFlags.KINEMATIC) != 0:
        output[i] = predicted[i]
    elif colors[i] != color or inverse_mass[i] == 0.0:
        output[i] = poses[i]
    else:
        output[i] = _update_pose(
            poses[i], predicted[i], com[i], mass[i], inertia[i], force[i], torque[i], ll[i], al[i], aa[i], dt
        )


@wp.kernel
def _finish(
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    dt: float,
    poses_out: wp.array[wp.transform],
    velocities_out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    pose, old = poses[i], previous[i]
    velocity = (wp.transform_point(pose, com[i]) - wp.transform_point(old, com[i])) / dt
    omega = rotation_velocity(wp.transform_get_rotation(pose), wp.transform_get_rotation(old), dt)
    poses_out[i] = pose
    velocities_out[i] = wp.spatial_vector(velocity, omega)


@wp.kernel
def _update_history(
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    material: CosseratRodMaterial,
    plasticity: bool,
    plastic_out: wp.array[wp.vec3],
    measure_out: wp.array[float],
    axes_out: wp.array[wp.vec3],
    rotation_out: wp.array[wp.vec3],
    dahl_stress_out: wp.array[wp.vec3],
    dahl_increment_out: wp.array[wp.vec3],
    dahl_initialized_out: wp.array[float],
):
    j = wp.tid()
    plastic = material.plastic[j]
    measure = material.measure[j]
    axes = material.measure_axes[j]
    rotation = material.rotation[j]
    stress, increment = wp.vec3(0.0), wp.vec3(0.0)
    initialized = float(0.0)
    if enabled[j] and material.angular_enabled:
        parent = parents[j]
        child = children[j]
        Xp = xp[j]
        Xpr = xp[j]
        if parent >= 0:
            Xp = poses[parent] * Xp
            Xpr = rest[parent] * Xpr
        Xc = poses[child] * xc[j]
        Xcr = rest[child] * xc[j]
        kappa, _jacobian, valid = compute_cosserat_kappa_and_jacobian(
            wp.transform_get_rotation(Xp),
            wp.transform_get_rotation(Xc),
            wp.transform_get_rotation(Xpr),
            wp.transform_get_rotation(Xcr),
            rotation,
        )
        if not valid:
            wp.atomic_max(material.error, 0, 1)
        else:
            if material.dahl_enabled:
                Xp_prev = xp[j]
                if parent >= 0:
                    Xp_prev = previous[parent] * Xp_prev
                Xc_prev = previous[child] * xc[j]
                initial_angle = rotation
                if material.dahl_initialized[j] == 0.0:
                    initial_angle, _initial_J, _initial_valid = compute_cosserat_kappa_and_jacobian(
                        wp.transform_get_rotation(Xp_prev),
                        wp.transform_get_rotation(Xc_prev),
                        wp.transform_get_rotation(Xpr),
                        wp.transform_get_rotation(Xcr),
                        rotation,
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
            rotation = kappa
            initialized = 1.0
            if plasticity:
                trial = kappa - plastic
                y, k = material.yield_angles[j], material.angular_stiffness[j]
                threshold = wp.vec3(
                    y[0] if k[0] > 0.0 else 0.0, y[1] if k[1] > 0.0 else 0.0, y[2] if k[2] > 0.0 else 0.0
                )
                returned = cable_angular_return(
                    trial, threshold, material.hardening[j], material.hardening_iso[j], measure, axes, material.flow[j]
                )
                plastic_increment = trial - wp.vec3(returned[0], returned[1], returned[2])
                plastic = plastic + plastic_increment
                measure = measure + returned[3]
                axes = axes + wp.vec3(
                    wp.abs(plastic_increment[0]), wp.abs(plastic_increment[1]), wp.abs(plastic_increment[2])
                )
    plastic_out[j] = plastic
    measure_out[j] = measure
    axes_out[j] = axes
    rotation_out[j] = rotation
    dahl_stress_out[j] = stress
    dahl_increment_out[j] = increment
    dahl_initialized_out[j] = initialized


def state_arrays(state: State) -> tuple:
    """List all evolving variables needed to continue or replay a cable trajectory."""
    return (
        state.body_q,
        state.body_qd,
        state.vbd.cosserat_plastic,
        state.vbd.cosserat_measure,
        state.vbd.cosserat_measure_axes,
        *history_arrays(state),
        state.vbd.cosserat_rotation,
        state.vbd.cosserat_dahl_stress,
        state.vbd.cosserat_dahl_increment,
        state.vbd.cosserat_dahl_initialized,
    )


def _empty_state(source: State, *, requires_grad: bool) -> State:
    state = State()
    state.body_q = wp.empty_like(source.body_q, requires_grad=requires_grad)
    state.body_qd = wp.empty_like(source.body_qd, requires_grad=requires_grad)
    state.body_f = wp.zeros_like(source.body_f, requires_grad=requires_grad)
    state.vbd = SimpleNamespace()
    for name in _HISTORY_FIELDS:
        setattr(
            state.vbd,
            f"cosserat_{name}",
            wp.empty_like(getattr(source.vbd, f"cosserat_{name}"), requires_grad=requires_grad),
        )
    source_history = get_history(source)
    if source_history is not None:
        set_history(
            state, allocate_friction(source_history.partners.size, source.body_q.device, requires_grad=requires_grad)
        )
    return state


def _snapshot(source: State, *, requires_grad: bool) -> State:
    state = _empty_state(source, requires_grad=requires_grad)
    for destination, value in zip(state_arrays(state), state_arrays(source), strict=True):
        wp.copy(destination, value)
    _copy_partners(source, state)
    return state


def _copy_partners(source, destination):
    if get_history(source) is not None:
        wp.copy(destination.vbd.cosserat_friction_partners, source.vbd.cosserat_friction_partners)


@wp.kernel
def _forces_at(forces: wp.array2d[wp.spatial_vector], step: int, result: wp.array[wp.spatial_vector]):
    i = wp.tid()
    result[i] = forces[step, i]


@wp.kernel
def _targets_at(targets: wp.array2d[wp.transform], step: int, result: wp.array[wp.transform]):
    i = wp.tid()
    result[i] = targets[step, i]


@wp.kernel
def _add_gradient(source: wp.array[Any], destination: wp.array[Any]):
    i = wp.tid()
    destination[i] = destination[i] + source[i]


class DifferentiableCosserat:
    """Implement the restricted differentiable mode owned by SolverVBD."""

    def __init__(
        self,
        solver,
        *,
        self_contact: bool = False,
        contact_capacity: int = 64,
        sdf_samples: int = 16,
        sdf_smoothing: float = 0.0,
        static_friction: bool = False,
        friction_smoothing: float = 0.05,
        friction_anchor_memory: bool = True,
    ):
        model = solver.model
        if model.particle_count or not np.all(solver._cosserat.enabled.numpy()):
            raise ValueError("Differentiable Cosserat VBD requires only Cosserat ROD joints and no particles.")
        if solver.collision_pipeline is not None:
            raise ValueError("Differentiable Cosserat VBD does not support collision pipelines.")
        if model.constraint_mimic_count:
            raise ValueError("Differentiable Cosserat VBD does not support mimic constraints.")
        self.solver = solver
        self.model = model
        self._cache_color_terms = model.device.is_cuda
        self._reuse_candidate_queries = True
        self._color_block_dim = 256
        if model.device.is_cuda:
            # Small cables otherwise put the entire expensive body sweep on
            # one SM. Grow the block size with scene size to retain occupancy
            # for batches while distributing small scenes across more blocks.
            per_block = max(1, model.body_count // 64)
            self._color_block_dim = min(128, 1 << (per_block.bit_length() - 1))
        self.target_error = wp.zeros(1, dtype=int, device=model.device)
        self.local_worlds = bool(np.any(model.body_world.numpy() >= 0))
        self.global_dynamic = bool(
            np.any(
                (model.body_world.numpy() < 0)
                & (model.body_inv_mass.numpy() > 0)
                & ((model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) == 0)
            )
        )
        self.contact = (
            CapsuleContact(
                model,
                capacity=contact_capacity,
                friction_epsilon=solver.friction_epsilon,
                sdf_samples=sdf_samples,
                sdf_smoothing=sdf_smoothing,
            )
            if self_contact
            else None
        )
        self.empty_contacts = empty_contacts(model.device) if self.contact is None else None
        self.friction = (
            StaticFriction(self.contact, friction_smoothing, anchor_memory=friction_anchor_memory)
            if static_friction
            else None
        )
        self._forward_buffers = {}
        self._empty_terms = _ContactTerms()
        for name, dtype in _ContactTerms.vars.items():
            setattr(self._empty_terms, name, wp.empty(0, dtype=dtype.type.dtype, device=model.device))

    def _buffer(self, name, source, *, requires_grad):
        return self._array(name, source.shape, source.dtype, requires_grad=requires_grad)

    def _array(self, name, shape, dtype, *, requires_grad):
        # Anything consumed by a Tape must remain immutable until backward,
        # including frozen constants. Eager forward and checkpoint forward
        # can reuse buffers; recorded replay always receives fresh arrays.
        if requires_grad or wp._src.context.runtime.tape is not None:
            return wp.empty(shape, dtype=dtype, device=self.model.device, requires_grad=requires_grad)
        result = self._forward_buffers.get(name)
        if result is None:
            result = wp.empty(shape, dtype=dtype, device=self.model.device, requires_grad=False)
            self._forward_buffers[name] = result
        return result

    def material(self, state: State, *, resolve: bool = True, requires_grad: bool = True) -> CosseratRodMaterial:
        model = self.model
        material = CosseratRodMaterial()
        material.enabled = model.vbd.cosserat_enabled
        material.linear_enabled = self.solver._cosserat.linear_enabled
        material.angular_enabled = self.solver._cosserat.angular_enabled
        for name, _dtype, _default in _ATTRIBUTES[1:]:
            source = getattr(model.vbd, f"cosserat_{name}")
            if resolve and name.endswith(("stiffness", "damping")):
                result = self._buffer(name, source, requires_grad=requires_grad)
                inherited = model.joint_target_ke if name.endswith("stiffness") else model.joint_target_kd
                angular = name.startswith("angular")
                mask = self.solver._cosserat_angular_mask if angular else self.solver._cosserat_linear_mask
                wp.launch(
                    _resolve_coefficients,
                    model.joint_count,
                    inputs=[source, inherited, model.joint_qd_start, angular, mask],
                    outputs=[result],
                    device=model.device,
                )
                source = result
            elif resolve and name == "yield_angles" and self.solver.cosserat_plasticity_mode.value == "bend":
                result = self._buffer(name, source, requires_grad=requires_grad)
                wp.launch(_bend_yield_angles, model.joint_count, inputs=[source], outputs=[result], device=model.device)
                source = result
            setattr(material, name, source)
        material.dahl_enabled = self.solver._cosserat.dahl_enabled
        material.dahl_eps_max = model.vbd.dahl_eps_max
        material.dahl_tau = model.vbd.dahl_tau
        for name in _HISTORY_FIELDS:
            setattr(material, name, getattr(state.vbd, f"cosserat_{name}"))
        material.error = self.solver._cosserat.error
        return material

    def validate_targets(self, targets, shape, state_out):
        if targets is None:
            return
        if self.local_worlds and self.global_dynamic:
            raise ValueError("Kinematic targets cannot mix global dynamic bodies and world-local bodies.")
        if (
            targets.dtype != wp.transform
            or targets.shape != shape
            or targets.device != self.model.device
            or not targets.is_contiguous
        ):
            raise ValueError(
                f"kinematic_targets must be a contiguous transform array of shape {shape} on the model device."
            )
        target_end = targets.ptr + targets.size * targets.strides[-1]
        for output in state_arrays(state_out):
            if output.size and targets.ptr < output.ptr + output.capacity and output.ptr < target_end:
                raise ValueError("kinematic_targets must not alias output state arrays.")
        error = self.target_error
        if not self.model.device.is_capturing:
            error.zero_()
        wp.launch(
            _check_targets,
            targets.size,
            inputs=[targets.flatten(), self.model.body_flags, self.model.body_world, self.local_worlds],
            outputs=[error],
            device=self.model.device,
            record_tape=False,
        )
        if not self.model.device.is_capturing:
            self.check_targets()

    def check_targets(self):
        status = int(self.target_error.numpy()[0])
        self.target_error.zero_()
        if status == 1:
            raise ValueError("Kinematic target poses must be finite with nonzero quaternions.")
        if status == 2:
            raise ValueError("Kinematic targets require world-local tool bodies when using world-local rods.")

    def step(
        self,
        state_in: State,
        state_out: State,
        control,
        contacts,
        dt: float,
        *,
        kinematic_targets=None,
        cosserat_contact_wrenches=None,
        validate=True,
    ) -> None:
        if contacts is not None or control is not None:
            raise ValueError(
                "Differentiable Cosserat VBD accepts no contacts or Control; apply wrenches via state.body_f."
            )
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if self.solver.iterations < 1:
            raise ValueError("Differentiable Cosserat VBD requires at least one iteration.")
        if self.model.device.is_capturing and self.model.device.is_cpu:
            raise RuntimeError("CPU graph capture is not supported for differentiable Cosserat; use eager CPU or CUDA.")
        history = None
        if self.friction is not None:
            history = self.friction.ensure(state_in)
            self.friction.ensure(state_out)
        elif history_arrays(state_in) or history_arrays(state_out):
            raise ValueError("States with static friction history require cosserat_static_friction=True.")
        if {a.ptr for a in state_arrays(state_in)} & {a.ptr for a in state_arrays(state_out)}:
            raise ValueError("Differentiable Cosserat VBD requires distinct input and output state arrays.")
        model = self.model
        if cosserat_contact_wrenches is not None:
            if self.contact is None:
                raise ValueError("cosserat_contact_wrenches requires cosserat_self_contact=True.")
            if (
                cosserat_contact_wrenches.dtype != wp.spatial_vector
                or cosserat_contact_wrenches.shape != (model.body_count,)
                or cosserat_contact_wrenches.device != model.device
                or not cosserat_contact_wrenches.is_contiguous
            ):
                raise ValueError(
                    "cosserat_contact_wrenches must be a contiguous body_count spatial-vector array on model.device."
                )
            if cosserat_contact_wrenches.ptr in {
                state_in.body_f.ptr,
                state_out.body_f.ptr,
                state_in.body_qd.ptr,
                state_out.body_qd.ptr,
            }:
                raise ValueError("cosserat_contact_wrenches must not alias state forces or velocities.")
        if validate:
            self.validate_targets(kinematic_targets, (model.body_count,), state_out)
        tape = wp._src.context.runtime.tape
        if (
            tape is not None
            and not state_out.body_q.requires_grad
            and self.solver.cosserat_gradient_mode.value != "auto"
        ):
            raise ValueError("Taped Cosserat steps require output states with requires_grad=True.")
        requires_grad = tape is not None and state_out.body_q.requires_grad
        freeze_contact = self.contact is not None and self.solver.cosserat_gradient_mode.value == "frozen-contact"
        contact_grad = requires_grad and not freeze_contact
        material = self.material(state_in, requires_grad=requires_grad)
        predicted = self._buffer("predicted", state_in.body_q, requires_grad=requires_grad)
        wp.launch(
            _predict,
            model.body_count,
            inputs=[
                state_in.body_q,
                state_in.body_qd,
                state_in.body_f,
                model.body_com,
                model.body_inertia,
                model.body_inv_mass,
                model.body_inv_inertia,
                model.body_flags,
                model.body_world,
                model.gravity,
                state_in.body_q if kinematic_targets is None else kinematic_targets,
                kinematic_targets is not None,
                dt,
            ],
            outputs=[predicted],
            device=model.device,
        )
        current = state_in.body_q if self.contact is not None else predicted
        contact_data = self.empty_contacts
        if self.contact is not None:
            contact_data = self.contact.candidates(current, validate=True)
        if self.friction is not None and not self.friction.anchor_memory:
            # Velocity-level Coulomb constraints measure slip from this step's
            # initial geometry. Build the anchors on Tape and retain the dual
            # warm start; this is a different forward constraint, not a detach.
            if not self._reuse_candidate_queries:
                contact_data = self.contact.candidates(current)
            history = self.friction.prepare(contact_data, history, current, requires_grad=contact_grad, begin_step=True)
        color_step = 0
        for _ in range(self.solver.iterations):
            for color in range(len(model.body_color_groups)):
                if self.contact is not None and (contact_data is None or not self._reuse_candidate_queries):
                    contact_data = self.contact.candidates(current)
                if self.friction is not None:
                    history = self.friction.prepare(contact_data, history, current, requires_grad=contact_grad)
                output = self._buffer(f"poses_{color_step % 2}", current, requires_grad=requires_grad)
                color_step += 1
                frozen = self._empty_terms
                if freeze_contact:
                    frozen = _ContactTerms()
                    for name, dtype in _ContactTerms.vars.items():
                        setattr(
                            frozen,
                            name,
                            self._array(f"frozen_{name}", model.body_count, dtype.type.dtype, requires_grad=False),
                        )
                    wp.launch(
                        _freeze_contact,
                        model.body_count,
                        inputs=[
                            color,
                            model.body_colors,
                            current,
                            state_in.body_q,
                            model.body_com,
                            model.body_inv_mass,
                            model.body_flags,
                            contact_data,
                            dt,
                            frozen,
                        ],
                        device=model.device,
                        block_dim=self._color_block_dim,
                        record_tape=False,
                    )
                if self._cache_color_terms:
                    common = [
                        color,
                        model.body_colors,
                        current,
                        state_in.body_q,
                        model.body_q,
                        model.body_com,
                        model.body_inv_mass,
                        model.body_flags,
                        self.solver.rigid_adjacency,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        material,
                        contact_data,
                        self.contact is not None,
                        frozen,
                        freeze_contact,
                        dt,
                    ]
                    # Use the same arithmetic in forward and checkpoint replay.
                    # Even small rounding differences between the fused solve
                    # and split assembly can change a long contact trajectory.
                    # Save immutable assembly values so the nonlinear solve's
                    # adjoint does not replay joint/contact reductions. Their
                    # complete derivatives, including the local matrix, remain
                    # on Tape through the separate assembly kernel.
                    terms = []
                    for name, dtype in _ContactTerms.vars.items():
                        terms.append(
                            self._array(
                                f"assembled_{name}", model.body_count, dtype.type.dtype, requires_grad=requires_grad
                            )
                        )
                    wp.launch(
                        _assemble_color,
                        model.body_count,
                        inputs=common,
                        outputs=terms,
                        device=model.device,
                        block_dim=self._color_block_dim,
                    )
                    wp.launch(
                        _apply_color,
                        model.body_count,
                        inputs=[
                            color,
                            model.body_colors,
                            current,
                            predicted,
                            model.body_com,
                            model.body_mass,
                            model.body_inv_mass,
                            model.body_inertia,
                            model.body_flags,
                            *terms,
                            dt,
                        ],
                        outputs=[output],
                        device=model.device,
                        block_dim=self._color_block_dim,
                    )
                else:
                    wp.launch(
                        _solve_color,
                        model.body_count,
                        inputs=[
                            color,
                            model.body_colors,
                            current,
                            state_in.body_q,
                            predicted,
                            model.body_q,
                            model.body_com,
                            model.body_mass,
                            model.body_inv_mass,
                            model.body_inertia,
                            model.body_flags,
                            self.solver.rigid_adjacency,
                            model.joint_enabled,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_X_p,
                            model.joint_X_c,
                            material,
                            contact_data,
                            self.contact is not None,
                            frozen,
                            freeze_contact,
                            dt,
                        ],
                        outputs=[output],
                        device=model.device,
                        block_dim=self._color_block_dim,
                    )
                current = (
                    self.contact.limit(
                        current, output, requires_grad=requires_grad, differentiate_geometry=not freeze_contact
                    )
                    if self.contact is not None
                    else output
                )
                # Any pose update invalidates the unswept candidate list.
                # A friction multiplier update leaves geometry unchanged,
                # so the next sweep can use its already computed candidates.
                if self.contact is not None:
                    contact_data = None
            if self.friction is not None:
                contact_data = self.contact.candidates(current)
                self.friction.prepare(contact_data, history, current, requires_grad=contact_grad)
                history = self.friction.update(contact_data, current, state_in.body_q, dt, requires_grad=contact_grad)
        if self.contact is not None:
            # Also protect the physical substep interpolation, not just the
            # piecewise path taken by the nonlinear iterations.
            current = self.contact.limit(
                state_in.body_q, current, requires_grad=requires_grad, differentiate_geometry=not freeze_contact
            )
        if self.friction is not None:
            contact_data = self.contact.candidates(current)
            self.friction.prepare(contact_data, history, current, requires_grad=contact_grad)
        elif cosserat_contact_wrenches is not None:
            contact_data = self.contact.candidates(current)
        if cosserat_contact_wrenches is not None:
            cosserat_contact_wrenches.zero_()
            wp.launch(
                contact_wrenches,
                contact_data.shapes.size,
                inputs=[contact_data, current, state_in.body_q, model.body_com, dt],
                outputs=[cosserat_contact_wrenches],
                device=model.device,
                record_tape=not freeze_contact,
            )
        if self.friction is not None:
            self.friction.update(
                contact_data,
                current,
                state_in.body_q,
                dt,
                finish=True,
                requires_grad=contact_grad,
                destination=get_history(state_out),
            )
        wp.launch(
            _finish,
            model.body_count,
            inputs=[current, state_in.body_q, model.body_com, dt],
            outputs=[state_out.body_q, state_out.body_qd],
            device=model.device,
        )
        wp.launch(
            _update_history,
            model.joint_count,
            inputs=[
                model.joint_enabled,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                state_out.body_q,
                state_in.body_q,
                model.body_q,
                material,
                self.solver.cosserat_plasticity,
            ],
            outputs=[
                *state_arrays(state_out)[2:5],
                state_out.vbd.cosserat_rotation,
                state_out.vbd.cosserat_dahl_stress,
                state_out.vbd.cosserat_dahl_increment,
                state_out.vbd.cosserat_dahl_initialized,
            ],
            device=model.device,
        )
        if not model.device.is_capturing:
            self.solver._check_cosserat_rotation()

    def rollout(self, state_in, state_out, *, steps, dt, checkpoint_interval, body_forces, kinematic_targets, tape):
        """Record a replay callback on an explicit, inactive outer Tape."""
        model = self.model
        if tape is not None and self.solver.cosserat_gradient_mode.value == "off":
            raise ValueError("cosserat_gradient_mode='off' cannot record a backward rollout.")
        if wp._src.context.runtime.tape is not None:
            raise RuntimeError("Call SolverVBD.rollout outside a Tape context; pass the tape explicitly.")
        if model.device.is_capturing:
            raise RuntimeError("Checkpointed Cosserat rollout currently requires eager execution, not CUDA capture.")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer.")
        if not isinstance(checkpoint_interval, int) or checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer.")
        if self.friction is not None:
            self.friction.ensure(state_in)
            self.friction.ensure(state_out)
        elif history_arrays(state_in) or history_arrays(state_out):
            raise ValueError("States with static friction history require cosserat_static_friction=True.")
        if {a.ptr for a in state_arrays(state_in)} & {a.ptr for a in state_arrays(state_out)}:
            raise ValueError("Checkpointed rollout requires distinct input and output state arrays.")
        if tape is not None and any(not a.requires_grad for a in state_arrays(state_out)):
            raise ValueError("Checkpointed outputs must have requires_grad=True when a tape is supplied.")
        if body_forces is not None and (
            body_forces.dtype != wp.spatial_vector
            or body_forces.shape != (steps, model.body_count)
            or body_forces.device != model.device
        ):
            raise ValueError(
                "body_forces must be a spatial_vector array of shape (steps, body_count) on the model device."
            )
        self.validate_targets(kinematic_targets, (steps, model.body_count), state_out)

        def advance(current, begin, end, segment_tape=None):
            for step in range(begin, end):
                output = _empty_state(current, requires_grad=segment_tape is not None)
                # A prescribed wrench is an input, not evolving material history.
                if body_forces is None:
                    current.body_f = state_in.body_f
                with segment_tape if segment_tape is not None else nullcontext():
                    targets = None
                    if kinematic_targets is not None:
                        targets = wp.empty_like(current.body_q, requires_grad=segment_tape is not None)
                        wp.launch(
                            _targets_at,
                            model.body_count,
                            inputs=[kinematic_targets, step],
                            outputs=[targets],
                            device=model.device,
                        )
                    if body_forces is not None:
                        wp.launch(
                            _forces_at,
                            model.body_count,
                            inputs=[body_forces, step],
                            outputs=[current.body_f],
                            device=model.device,
                        )
                    self.step(current, output, None, None, dt, kinematic_targets=targets, validate=False)
                current = output
            return current

        checkpoints = []
        current = _snapshot(state_in, requires_grad=False)
        for begin in range(0, steps, checkpoint_interval):
            if tape is not None:
                checkpoints.append(current)
            current = advance(current, begin, min(begin + checkpoint_interval, steps))
        for destination, value in zip(state_arrays(state_out), state_arrays(current), strict=True):
            wp.copy(destination, value)
        _copy_partners(current, state_out)
        if tape is None:
            return

        def backward():
            carry = [wp.clone(a.grad, requires_grad=False) for a in state_arrays(state_out)]
            for segment in reversed(range(len(checkpoints))):
                begin = segment * checkpoint_interval
                start = _snapshot(checkpoints[segment], requires_grad=True)
                segment_tape = wp.Tape()
                result = advance(start, begin, min(begin + checkpoint_interval, steps), segment_tape)
                segment_tape.backward(grads=dict(zip(state_arrays(result), carry, strict=True)))
                carry = [wp.clone(a.grad, requires_grad=False) for a in state_arrays(start)]
                # Never zero this tape: shared material/control adjoints must accumulate.
                del segment_tape, result
            for array, gradient in zip(state_arrays(state_in), carry, strict=True):
                if array.requires_grad:
                    wp.launch(_add_gradient, array.size, inputs=[gradient], outputs=[array.grad], device=model.device)

        arrays = list(state_arrays(state_in)) + list(state_arrays(state_out))
        arrays.append(state_in.body_f if body_forces is None else body_forces)
        if kinematic_targets is not None:
            arrays.append(kinematic_targets)
        arrays += [getattr(model.vbd, f"cosserat_{name}") for name, _, _ in _ATTRIBUTES[1:]]
        arrays += [model.vbd.dahl_eps_max, model.vbd.dahl_tau]
        arrays += [
            model.body_q,
            model.body_com,
            model.body_mass,
            model.body_inv_mass,
            model.body_inertia,
            model.body_inv_inertia,
            model.gravity,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_target_ke,
            model.joint_target_kd,
        ]
        if self.contact is not None:
            arrays += self.contact.gradient_arrays()
        tape.record_func(backward, [a for a in arrays if a.requires_grad])
