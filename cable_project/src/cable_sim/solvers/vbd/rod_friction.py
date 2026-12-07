# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""State-owned anchors and projected tangential multipliers for cable contacts."""

import math

import warp as wp

from cable_sim.solvers.vbd.rod_contact import (
    FrictionHistory,
    RodContacts,
    _barrier,
    _friction_activation,
    _friction_projection,
    _friction_trial,
    _local_point,
    _pair_geometry,
    _partner_slot,
    _point_velocity,
    _pose,
    empty_friction,
)

FIELDS = ("multiplier", "anchor_a", "anchor_b", "normal")


@wp.func
def _ramp(value: float):
    x = wp.clamp(value, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def get_history(state):
    if not hasattr(state.vbd, "cosserat_friction_partners"):
        return None
    history = FrictionHistory()
    for name in ("partners", *FIELDS):
        setattr(history, name, getattr(state.vbd, f"cosserat_friction_{name}"))
    return history


def set_history(state, history):
    for name in ("partners", *FIELDS):
        setattr(state.vbd, f"cosserat_friction_{name}", getattr(history, name))


def history_arrays(state):
    history = get_history(state)
    return tuple(getattr(history, name) for name in FIELDS) if history is not None else ()


def allocate(size, device, *, requires_grad, initialize=True):
    history = FrictionHistory()
    history.partners = (
        wp.full(size, -1, dtype=int, device=device) if initialize else wp.empty(size, dtype=int, device=device)
    )
    for name in FIELDS:
        setattr(
            history,
            name,
            (wp.zeros if initialize else wp.empty)(size, dtype=wp.vec3, device=device, requires_grad=requires_grad),
        )
    return history


@wp.func
def _has_adjoint(seed: FrictionHistory, index: int):
    multiplier, anchor_a, anchor_b, normal = (
        seed.multiplier[index],
        seed.anchor_a[index],
        seed.anchor_b[index],
        seed.normal[index],
    )
    active = bool(False)
    # An exact component test also preserves very small nonzero adjoints.
    for axis in range(3):
        active = (
            active or multiplier[axis] != 0.0 or anchor_a[axis] != 0.0 or anchor_b[axis] != 0.0 or normal[axis] != 0.0
        )
    return active


@wp.kernel
def _prepare(
    data: RodContacts,
    old: FrictionHistory,
    poses: wp.array[wp.transform],
    begin_step: bool,
    seed: FrictionHistory,
    check_seed: bool,
    output: FrictionHistory,
):
    index = wp.tid()
    if check_seed and not _has_adjoint(seed, index):
        return
    capacity = data.neighbors.shape[1]
    row, slot = index // capacity, index % capacity
    partner = int(-1)
    multiplier, anchor_a, anchor_b, saved_normal = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if slot < data.counts[row]:
        partner = data.neighbors[row, slot]
        if partner > row or not data.movable[partner]:
            a, b = data.shapes[wp.min(row, partner)], data.shapes[wp.max(row, partner)]
            gap, gradient, point = _pair_geometry(data, poses, a, b)
            if gap > 0.0 and gap < data.gap[a] + data.gap[b] and data.mu[a] + data.mu[b] > 0.0:
                normal = wp.normalize(gradient)
                activation_weight = _friction_activation(gap, data.gap[a] + data.gap[b], data.friction_smoothing)
                xa = _pose(poses, data.shape_body[a], wp.transform_identity())
                xb = _pose(poses, data.shape_body[b], wp.transform_identity())
                old_index = _partner_slot(old.partners, row, capacity, partner)
                weight = float(0.0)
                if old_index >= 0:
                    alignment = wp.dot(wp.transform_vector(xa, old.normal[old_index]), normal)
                    displacement = 0.5 * (
                        (wp.transform_get_translation(xa) - point)
                        + wp.transform_vector(xa, old.anchor_a[old_index])
                        + (wp.transform_get_translation(xb) - point)
                        + wp.transform_vector(xb, old.anchor_b[old_index])
                    )
                    distance = wp.length(displacement)
                    reach = data.gap[a] + data.gap[b]
                    if data.friction_smoothing > 0.0:
                        # Fade a departing contact patch before discarding it.
                        # Keep an exact plateau for ordinary sticking contacts.
                        weight = _ramp(4.0 * (alignment - 0.5)) * _ramp(2.0 * (1.0 - distance / reach))
                    elif alignment > 0.5 and distance <= reach:
                        weight = 1.0
                anchor_a = _local_point(xa, point)
                anchor_b = _local_point(xb, point)
                if old_index >= 0:
                    weight = weight * activation_weight
                    multiplier = weight * old.multiplier[old_index]
                    if not begin_step:
                        anchor_a = (1.0 - weight) * anchor_a + weight * old.anchor_a[old_index]
                        anchor_b = (1.0 - weight) * anchor_b + weight * old.anchor_b[old_index]
                saved_normal = activation_weight * wp.transform_vector(wp.transform_inverse(xa), normal)
    output.partners[index] = partner
    output.multiplier[index] = multiplier
    output.anchor_a[index] = anchor_a
    output.anchor_b[index] = anchor_b
    output.normal[index] = saved_normal


@wp.kernel
def _update(
    data: RodContacts,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    dt: float,
    finish: bool,
    seed: FrictionHistory,
    check_seed: bool,
    output: FrictionHistory,
):
    index = wp.tid()
    if check_seed and not _has_adjoint(seed, index):
        return
    capacity = data.neighbors.shape[1]
    partner = data.friction.partners[index]
    row = index // capacity
    multiplier, anchor_a, anchor_b, saved_normal = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if partner >= 0 and (partner > row or not data.movable[partner]):
        a, b = data.shapes[wp.min(row, partner)], data.shapes[wp.max(row, partner)]
        gap, gradient, point = _pair_geometry(data, poses, a, b)
        activation = data.gap[a] + data.gap[b]
        mu = 0.5 * (data.mu[a] + data.mu[b])
        if gap > 0.0 and gap < activation and mu > 0.0:
            normal = wp.normalize(gradient)
            fn, _kn = _barrier(gap, activation, 0.5 * (data.ke[a] + data.ke[b]))
            fn = fn * wp.length(gradient)
            velocity = _point_velocity(poses, previous, data.shape_body[a], point, dt) - _point_velocity(
                poses, previous, data.shape_body[b], point, dt
            )
            vn = wp.dot(normal, velocity)
            if vn < 0.0:
                weight = (1.0 - gap / activation) * (1.0 - gap / activation)
                fn = fn - 0.5 * (data.kd[a] + data.kd[b]) * weight * vn
            xa = _pose(poses, data.shape_body[a], wp.transform_identity())
            xb = _pose(poses, data.shape_body[b], wp.transform_identity())
            anchor_a = data.friction.anchor_a[index]
            anchor_b = data.friction.anchor_b[index]
            trial, rho, _point = _friction_trial(data, poses, a, b, index, normal, dt, gap)
            limit = mu * fn
            returned = _friction_projection(trial, limit, data.friction_smoothing)
            if finish:
                # Return only the excess tangential displacement. Resetting both
                # anchors to the geometric witness jumps at incipient sliding.
                correction = 0.5 * (trial - returned) / rho
                anchor_a = anchor_a - wp.transform_vector(wp.transform_inverse(xa), correction)
                anchor_b = anchor_b + wp.transform_vector(wp.transform_inverse(xb), correction)
                trial = wp.transform_vector(xa, data.friction.multiplier[index])
                trial = trial - wp.dot(trial, normal) * normal
            tangent = _friction_projection(trial, limit, data.friction_smoothing)
            if not finish:
                # A full dual update overreacts to the incompletely solved
                # colored primal sweep when several contacts constrain one rod.
                old_tangent = wp.transform_vector(xa, data.friction.multiplier[index])
                old_tangent = old_tangent - wp.dot(old_tangent, normal) * normal
                tangent = old_tangent + 0.5 * (tangent - old_tangent)
            multiplier = wp.transform_vector(wp.transform_inverse(xa), tangent)
            saved_normal = _friction_activation(gap, activation, data.friction_smoothing) * wp.transform_vector(
                wp.transform_inverse(xa), normal
            )
    output.partners[index] = partner
    output.multiplier[index] = multiplier
    output.anchor_a[index] = anchor_a
    output.anchor_b[index] = anchor_b
    output.normal[index] = saved_normal


@wp.kernel(enable_backward=False)
def _reset(
    history: FrictionHistory,
    shapes: wp.array[int],
    worlds: wp.array[int],
    capacity: int,
    mask: wp.array[bool],
    reset_all: bool,
    world_count: int,
):
    i = wp.tid()
    world = worlds[shapes[i // capacity]]
    selected = reset_all
    if not reset_all:
        selected = mask[world if world >= 0 else world_count]
    if selected:
        history.partners[i] = -1
        history.multiplier[i] = wp.vec3(0.0)
        history.anchor_a[i] = wp.vec3(0.0)
        history.anchor_b[i] = wp.vec3(0.0)
        history.normal[i] = wp.vec3(0.0)


class StaticFriction:
    """Own allocation policy; evolving contact memory belongs to each State."""

    def __init__(self, contact, smoothing, *, anchor_memory=True):
        if not math.isfinite(smoothing) or not 0.0 <= smoothing < 1.0:
            raise ValueError("cosserat_friction_smoothing must be finite and in [0, 1).")
        self.contact = contact
        self.smoothing = smoothing
        self.size = contact.data.shapes.size * contact.capacity
        self.device = contact.model.device
        self.anchor_memory = anchor_memory
        self._sparse_adjoint = self.device.is_cuda
        self._empty_seed = empty_friction(self.device)
        self._block_dim = 256
        self._forward_history = []

    def _output(self, *, requires_grad, exclude):
        if requires_grad or wp._src.context.runtime.tape is not None:
            return allocate(self.size, self.device, requires_grad=requires_grad, initialize=False)
        # An output must not overwrite either the incoming history or the
        # prepared contact history. Three buffers cover prepare/update reuse.
        pointers = {history.partners.ptr for history in exclude}
        for history in self._forward_history:
            if history.partners.ptr not in pointers:
                return history
        output = allocate(self.size, self.device, requires_grad=False, initialize=False)
        self._forward_history.append(output)
        return output

    def _launch(self, kernel, inputs, output, requires_grad):
        tape = wp._src.context.runtime.tape
        # prepare() installs a new history on the caller's contact descriptor.
        # Preserve its handles for both automatic and custom adjoints when
        # unchanged geometry reuses the descriptor in a subsequent sweep.
        data = RodContacts()
        for name in RodContacts.vars:
            setattr(data, name, getattr(inputs[0], name))
        inputs = [data, *inputs[1:]]
        if not self._sparse_adjoint or not requires_grad or tape is None:
            wp.launch(
                kernel,
                self.size,
                inputs=[*inputs, self._empty_seed, False],
                outputs=[output],
                device=self.device,
                block_dim=self._block_dim,
                record_tape=requires_grad,
            )
            return
        adjoints = [tape.get_adjoint(value) for value in inputs]
        output_adjoint = tape.get_adjoint(output)
        wp.launch(
            kernel,
            self.size,
            inputs=[*inputs, self._empty_seed, False],
            outputs=[output],
            device=self.device,
            record_tape=False,
            block_dim=self._block_dim,
        )

        def backward():
            wp.launch(
                kernel,
                self.size,
                inputs=[*inputs, output_adjoint, True],
                outputs=[output],
                adj_inputs=[*adjoints, FrictionHistory(), None],
                adj_outputs=[output_adjoint],
                adjoint=True,
                device=self.device,
                block_dim=self._block_dim,
            )

        tape.record_func(backward, [getattr(output, name) for name in FIELDS])

    def ensure(self, state):
        history = get_history(state)
        if history is None:
            history = allocate(self.size, self.device, requires_grad=state.body_q.requires_grad)
            set_history(state, history)
        elif history.partners.size != self.size or history.partners.device != self.device:
            raise ValueError("Cosserat friction State history must match the solver's contact capacity and device.")
        return history

    def prepare(self, data, history, poses, *, requires_grad, begin_step=False):
        output = self._output(requires_grad=requires_grad, exclude=[history, data.friction])
        data.friction_smoothing = self.smoothing
        self._launch(_prepare, [data, history, poses, begin_step], output, requires_grad)
        data.friction = output
        data.static_friction = True
        return output

    def update(self, data, poses, previous, dt, *, finish=False, requires_grad, destination=None):
        output = (
            destination
            if destination is not None
            else self._output(requires_grad=requires_grad, exclude=[data.friction])
        )
        self._launch(_update, [data, poses, previous, dt, finish], output, requires_grad)
        return output

    def reset(self, state, world_mask):
        history = self.ensure(state)
        model = self.contact.model
        wp.launch(
            _reset,
            self.size,
            inputs=[
                history,
                self.contact.data.shapes,
                model.shape_world,
                self.contact.capacity,
                world_mask,
                world_mask is None,
                model.world_count,
            ],
            device=self.device,
            record_tape=False,
        )
