# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Forward Cosserat interface to Newton's native rigid contact solver."""

import numpy as np
import warp as wp

from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS
from cable_sim.solvers.vbd.rod_differentiable import state_arrays
from cable_sim.solvers.vbd.rod_kinematics import _check_targets
from newton._src.math import quat_velocity
from newton._src.sim import BodyFlags


@wp.kernel(enable_backward=False)
def restore_tangent_multiplier(
    count: wp.array[int],
    matches: wp.array[int],
    normals: wp.array[wp.vec3],
    previous_normals: wp.array[wp.vec3],
    previous_lambda: wp.array[wp.vec3],
    mu: wp.array[float],
    multipliers: wp.array[wp.vec3],
):
    """Transport a valid friction force, including with persistent geometry."""
    i = wp.tid()
    if i < count[0] and matches[i] >= 0:
        n = normals[i]
        normal_load = wp.dot(multipliers[i], n)
        # A reset/unmatched/separating normal row cannot carry old friction.
        if normal_load > 0.0:
            slot = matches[i]
            old_n = previous_normals[slot]
            tangent = previous_lambda[slot] - old_n * wp.dot(previous_lambda[slot], old_n)
            tangent = tangent - n * wp.dot(tangent, n)
            length = wp.length(tangent)
            limit = mu[i] * normal_load
            if length > limit:
                tangent = tangent * (limit / length)
            multipliers[i] = n * normal_load + tangent


@wp.kernel(enable_backward=False)
def incremental_contact_residual(
    count: wp.array[int],
    normals: wp.array[wp.vec3],
    residual: wp.array[wp.vec3],
):
    """Keep normal compliance; friction uses this step's surface displacement.

    Tangential force memory lives in the projected multiplier, not in an
    accumulated anchor gap that is added again on every physical step.
    """
    i = wp.tid()
    if i < count[0]:
        n = normals[i]
        residual[i] = n * wp.dot(n, residual[i])


@wp.kernel(enable_backward=False)
def _finish_velocity(
    poses: wp.array[wp.transform],
    predicted: wp.array[wp.transform],
    predicted_velocity: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    inverse_mass: wp.array[float],
    dt: float,
    previous: wp.array[wp.transform],
    poses_out: wp.array[wp.transform],
    velocity_out: wp.array[wp.spatial_vector],
    velocity_mirror: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    pose, old = poses[i], previous[i]
    q, q_old = wp.transform_get_rotation(pose), wp.transform_get_rotation(old)
    reference = old
    velocity = wp.vec3(0.0)
    if inverse_mass[i] > 0.0:
        reference = predicted[i]
        velocity = wp.spatial_top(predicted_velocity[i])
    # Subtract nearby origins before adding rotated COM offsets. Keeping the
    # integrated velocity avoids feeding world-position roundoff into the next
    # prediction, even when the solve makes no positional correction.
    correction = (wp.transform_get_translation(pose) - wp.transform_get_translation(reference)) + (
        wp.quat_rotate(q, com[i]) - wp.quat_rotate(wp.transform_get_rotation(reference), com[i])
    )
    velocity += correction / dt
    result = wp.spatial_vector(velocity, quat_velocity(q, q_old, dt))
    velocity_out[i] = result
    velocity_mirror[i] = result
    poses_out[i] = pose
    previous[i] = pose


@wp.kernel(enable_backward=False)
def _targets(
    targets: wp.array[wp.transform],
    flags: wp.array[int],
    poses: wp.array[wp.transform],
):
    i = wp.tid()
    if (flags[i] & BodyFlags.KINEMATIC) != 0:
        target = targets[i]
        poses[i] = wp.transform(wp.transform_get_translation(target), wp.normalize(wp.transform_get_rotation(target)))


@wp.kernel(enable_backward=False)
def _wrenches(
    count: wp.array[int],
    body0: wp.array[int],
    body1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    force: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    output: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    if i < count[0]:
        a, b, f = body0[i], body1[i], force[i]
        if a >= 0:
            center = wp.transform_point(poses[a], com[a])
            wp.atomic_add(output, a, wp.spatial_vector(-f, wp.cross(point0[i] - center, -f)))
        if b >= 0:
            center = wp.transform_point(poses[b], com[b])
            wp.atomic_add(output, b, wp.spatial_vector(f, wp.cross(point1[i] - center, f)))


class NativeCosseratContact:
    """Keep state-owned plastic history and preserve inputs across coupled trials.

    Optional matched contact history carries projected Coulomb forces across
    physical steps. Reset the solver and pipeline for discontinuous trials.
    No barrier search, SDF sampling or contact Tape runs. The native formulation
    uses compliant contact and supports dynamic articulated bodies alongside
    Cosserat rods. Kinematic tool targets are optional.
    Linear velocities retain the integrated prediction plus pose corrections
    to avoid accumulating float32 world-position differencing errors.
    """

    def __init__(self, solver):
        self.solver = solver
        self.model = solver.model
        if self.model.particle_count:
            raise ValueError("Native Cosserat contact mode does not support particles.")
        self.workspace = self.model.state(requires_grad=False)
        self.predicted_velocity = wp.empty_like(self.workspace.body_qd)
        self.target_error = wp.zeros(1, dtype=int, device=self.model.device)
        self.local_worlds = bool(np.any(self.model.body_world.numpy() >= 0))
        self.global_dynamic = bool(
            np.any(
                (self.model.body_world.numpy() < 0)
                & (self.model.body_inv_mass.numpy() > 0)
                & ((self.model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) == 0)
            )
        )

    def stage(self, state_in, state_out, targets, wrenches):
        model = self.model
        if {a.ptr for a in state_arrays(state_in)} & {a.ptr for a in state_arrays(state_out)}:
            raise ValueError("Native Cosserat contact mode requires distinct input and output states.")
        if targets is not None:
            if (
                targets.dtype != wp.transform
                or targets.shape != (model.body_count,)
                or targets.device != model.device
                or not targets.is_contiguous
            ):
                raise ValueError("kinematic_targets must be a contiguous body_count transform array on model.device.")
            if self.local_worlds and self.global_dynamic:
                raise ValueError("Kinematic targets cannot mix global dynamic bodies and world-local bodies.")
            if targets.ptr in {a.ptr for a in state_arrays(state_out)}:
                raise ValueError("kinematic_targets must not alias output state arrays.")
            if not model.device.is_capturing:
                self.target_error.zero_()
            wp.launch(
                _check_targets,
                model.body_count,
                inputs=[targets, model.body_flags, model.body_world, self.local_worlds],
                outputs=[self.target_error],
                device=model.device,
                record_tape=False,
            )
            if not model.device.is_capturing:
                self.check_status()
        if wrenches is not None:
            if (
                wrenches.dtype != wp.spatial_vector
                or wrenches.shape != (model.body_count,)
                or wrenches.device != model.device
                or not wrenches.is_contiguous
            ):
                raise ValueError("cosserat_contact_wrenches must be a contiguous body_count spatial-vector array.")
            if wrenches.ptr in (state_in.body_f.ptr, state_out.body_f.ptr, state_in.body_qd.ptr, state_out.body_qd.ptr):
                raise ValueError("cosserat_contact_wrenches must not alias state forces or velocities.")
        for name in ("body_q", "body_qd", "body_f"):
            wp.copy(getattr(self.workspace, name), getattr(state_in, name))
        wp.copy(self.solver.body_q_prev, state_in.body_q)
        for name in _HISTORY_FIELDS:
            wp.copy(getattr(self.solver._cosserat, name), getattr(state_in.vbd, f"cosserat_{name}"))
        return self.workspace

    def apply_targets(self, targets, state):
        if targets is not None:
            wp.launch(
                _targets,
                self.model.body_count,
                inputs=[targets, self.model.body_flags, state.body_q],
                device=self.model.device,
            )

    def save_prediction(self, state):
        """Keep integrated velocities before kinematic targets and pose iterations."""
        wp.copy(self.predicted_velocity, state.body_qd)

    def finalize_velocity(self, state_in, state_out, dt):
        """Retain prediction velocity plus the solved pose correction [m/s, rad/s]."""
        wp.launch(
            _finish_velocity,
            self.model.body_count,
            inputs=[
                state_in.body_q,
                self.solver.body_inertia_q,
                self.predicted_velocity,
                self.model.body_com,
                self.solver.body_inv_mass_effective,
                dt,
            ],
            outputs=[self.solver.body_q_prev, state_out.body_q, state_out.body_qd, state_in.body_qd],
            device=self.model.device,
        )

    def collect_wrenches(self, state, contacts, dt, output):
        if output is None:
            return
        body0, body1, point0, point1, force, count = self.solver.collect_rigid_contact_forces(
            state.body_q, self.solver.body_q_prev, contacts, dt
        )
        output.zero_()
        if force.size:
            wp.launch(
                _wrenches,
                force.size,
                inputs=[count, body0, body1, point0, point1, force, state.body_q, self.model.body_com],
                outputs=[output],
                device=self.model.device,
            )

    def finish(self, state_out):
        for name in _HISTORY_FIELDS:
            wp.copy(getattr(state_out.vbd, f"cosserat_{name}"), getattr(self.solver._cosserat, name))

    def check_status(self):
        status = int(self.target_error.numpy()[0])
        self.target_error.zero_()
        if status == 1:
            raise ValueError("Kinematic target poses must be finite with nonzero quaternions.")
        if status == 2:
            raise ValueError("Kinematic targets require world-local tool bodies when using world-local rods.")

    def _contact_history_arrays(self):
        """Keep matcher geometry and solved multipliers in the same row order."""
        solver = self.solver
        if not solver.rigid_contact_history:
            return {}
        matcher = solver.collision_pipeline._contact_matcher
        arrays = {
            "keys": matcher._prev_sorted_keys,
            "position": matcher._sorter.scratch_pos_world,
            "normal": matcher._sorter.scratch_normal,
            "claim": matcher._prev_claim,
            "lambda": solver._prev_contact_lambda,
            "penalty": solver._prev_contact_penalty_k,
            "solver_normal": solver._prev_contact_normal,
        }
        if matcher.is_sticky:
            for name in ("point0", "point1", "offset0", "offset1", "normal_sticky"):
                arrays[name] = getattr(matcher, "_prev_" + name)
        return arrays

    def snapshot_contact_history(self):
        """Serialize active contact rows without issuing another collision query."""
        arrays = self._contact_history_arrays()
        if not arrays:
            return {}
        matcher = self.solver.collision_pipeline._contact_matcher
        count = matcher._prev_count.numpy().copy()
        return {
            "contact_count": count,
            **{"contact_" + name: array.numpy()[: int(count[0])].copy() for name, array in arrays.items()},
        }

    def restore_contact_history(self, snapshot):
        """Restore a compatible complete friction cache before the next query."""
        arrays = self._contact_history_arrays()
        if not arrays:
            return
        if "contact_count" not in snapshot:
            raise ValueError("Initial snapshot lacks contact friction history; regenerate its physical initialization.")
        matcher = self.solver.collision_pipeline._contact_matcher
        counts = snapshot["contact_count"]
        if counts.shape != (1,) or not 0 <= int(counts[0]) <= matcher._capacity:
            raise ValueError("Invalid contact history count.")
        count = int(counts[0])
        for name, array in arrays.items():
            values = snapshot["contact_" + name]
            expected = array.numpy()[:count].shape
            if values.shape != expected or not np.isfinite(values).all():
                raise ValueError("Invalid saved contact history: " + name)
            if count:
                wp.copy(array, wp.array(values, dtype=array.dtype, device=self.model.device), count=count)
        matcher._prev_count.assign(counts)
        matcher._reset_world_mask.zero_()
        self.solver._contact_history_reset_mask.zero_()
        self.solver._contact_history_reset_pending.zero_()
