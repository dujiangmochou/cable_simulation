# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material update for the migrated Cosserat rod model.

This preserves the cable's non-associative radial flow in angular strain space.
It is not a Hill associated-flow model or a closest-point moment projection.
Thresholds and history are joint angles [rad], not curvature per unit length.
"""

import numpy as np
import warp as wp

from newton._src.sim import JointType, Model, ModelBuilder


@wp.struct
class CosseratRodMaterial:
    """Six directional material coefficients and solver-owned angular history."""

    enabled: wp.array[bool]
    linear_enabled: bool
    angular_enabled: bool
    linear_stiffness: wp.array[wp.vec3]
    angular_stiffness: wp.array[wp.vec3]
    linear_damping: wp.array[wp.vec3]
    angular_damping: wp.array[wp.vec3]
    yield_angles: wp.array[wp.vec3]
    hardening: wp.array[wp.vec3]
    hardening_iso: wp.array[float]
    flow: wp.array[float]
    plastic: wp.array[wp.vec3]
    measure: wp.array[float]
    measure_axes: wp.array[wp.vec3]
    rotation: wp.array[wp.vec3]
    dahl_enabled: bool
    dahl_eps_max: wp.array[float]
    dahl_tau: wp.array[float]
    dahl_stress: wp.array[wp.vec3]
    dahl_increment: wp.array[wp.vec3]
    dahl_initialized: wp.array[float]
    error: wp.array[int]


_ATTRIBUTES = (
    ("enabled", wp.bool, False),
    ("linear_stiffness", wp.vec3, wp.vec3(-1.0)),
    ("angular_stiffness", wp.vec3, wp.vec3(-1.0)),
    ("linear_damping", wp.vec3, wp.vec3(-1.0)),
    ("angular_damping", wp.vec3, wp.vec3(-1.0)),
    ("yield_angles", wp.vec3, wp.vec3(0.0)),
    ("hardening", wp.vec3, wp.vec3(0.0)),
    ("hardening_iso", wp.float32, 0.0),
    ("flow", wp.float32, 1.0),
)

_HISTORY_FIELDS = (
    "plastic",
    "measure",
    "measure_axes",
    "rotation",
    "dahl_stress",
    "dahl_increment",
    "dahl_initialized",
)


def register_attributes(builder: ModelBuilder) -> None:
    """Register opt-in JOINT-frequency material attributes for builder replication."""
    for name, dtype, default in _ATTRIBUTES:
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name=f"cosserat_{name}",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=dtype,
                default=default,
                namespace="vbd",
            )
        )
    for name in _HISTORY_FIELDS:
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name=f"cosserat_{name}",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.STATE,
                dtype=float if name in ("measure", "dahl_initialized") else wp.vec3,
                namespace="vbd",
            )
        )


def make_material(
    model: Model,
    *,
    integrates_bodies: bool,
    linear_mask: wp.vec3,
    angular_mask: wp.vec3,
    bend_only: bool,
) -> CosseratRodMaterial:
    """Validate authoring and allocate history; no buffers are allocated during steps."""
    namespace = getattr(model, "vbd", None)
    enabled_array = getattr(namespace, "cosserat_enabled", None)
    enabled = enabled_array.numpy() if enabled_array is not None else np.zeros(model.joint_count, dtype=bool)
    active = bool(np.any(enabled))
    if active:
        if not integrates_bodies:
            raise ValueError("Cosserat rods require SolverVBD to integrate rigid bodies.")
        if np.any(model.joint_type.numpy()[enabled] != JointType.ROD):
            raise ValueError("vbd:cosserat_enabled is supported only on ROD joints.")

    material = CosseratRodMaterial()
    material.linear_enabled = any(linear_mask)
    material.angular_enabled = any(angular_mask)
    count = model.joint_count if active else 0
    material.enabled = wp.array(enabled if active else [], dtype=bool, device=model.device)
    dof_starts = model.joint_qd_start.numpy() if active else None
    for name, dtype, _default in _ATTRIBUTES[1:]:
        values = (
            getattr(namespace, f"cosserat_{name}").numpy().copy()
            if active
            else np.empty((0, 3) if dtype == wp.vec3 else 0)
        )
        if active:
            selected = values[enabled]
            if not np.isfinite(selected).all():
                raise ValueError(f"vbd:cosserat_{name} must contain finite values.")
            if name.endswith(("stiffness", "damping")):
                if np.any((selected < 0.0) & (selected != -1.0)):
                    raise ValueError(f"vbd:cosserat_{name} must be nonnegative or -1 (inherit).")
                source = model.joint_target_ke if name.endswith("stiffness") else model.joint_target_kd
                slots = (0, 1, 1) if name.startswith("linear") else (2, 2, 3)
                inherited = source.numpy()[dof_starts[:-1][enabled, None] + np.array(slots)]
                selected = np.where(selected == -1.0, inherited, selected)
                if not np.isfinite(selected).all() or np.any(selected < 0.0):
                    raise ValueError(f"Inherited Cosserat {name} must be finite and nonnegative.")
                mask = linear_mask if name.startswith("linear") else angular_mask
                values[enabled] = selected * np.asarray(mask)
            elif np.any(selected < 0.0) or (name == "flow" and np.any(selected > 1.0)):
                raise ValueError(f"vbd:cosserat_{name} must be nonnegative (flow must also be <= 1).")
            if name == "yield_angles" and bend_only:
                values[enabled, 2] = 0.0
        setattr(material, name, wp.array(values, dtype=dtype, device=model.device))
    material.plastic = wp.zeros(count, dtype=wp.vec3, device=model.device)
    material.measure = wp.zeros(count, dtype=float, device=model.device)
    material.measure_axes = wp.zeros(count, dtype=wp.vec3, device=model.device)
    material.rotation = wp.zeros(count, dtype=wp.vec3, device=model.device)
    for name in ("dahl_eps_max", "dahl_tau"):
        values = getattr(namespace, name).numpy() if active else np.empty(0)
        if active and (not np.isfinite(values[enabled]).all() or np.any(values[enabled] < 0.0)):
            raise ValueError(f"vbd:{name} must be finite and nonnegative on Cosserat joints.")
        setattr(material, name, wp.array(values, dtype=float, device=model.device))
    material.dahl_enabled = (
        active
        and material.angular_enabled
        and bool(np.any((material.dahl_eps_max.numpy() > 0.0) & (material.dahl_tau.numpy() > 0.0) & enabled))
    )
    material.dahl_stress = wp.zeros(count, dtype=wp.vec3, device=model.device)
    material.dahl_increment = wp.zeros(count, dtype=wp.vec3, device=model.device)
    material.dahl_initialized = wp.zeros(count, dtype=float, device=model.device)
    material.error = wp.zeros(1 if active else 0, dtype=int, device=model.device)
    return material


@wp.kernel
def filter_constraint_enabled(
    enabled: wp.array[bool], material: CosseratRodMaterial, constraint_enabled: wp.array[bool]
):
    """Exclude direct Cosserat material forces from the DER dual update."""
    j = wp.tid()
    constraint_enabled[j] = enabled[j] and not material.enabled[j]


@wp.kernel
def refresh_structural_stiffness(
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    material: CosseratRodMaterial,
    body_stiffness: wp.array[float],
):
    """Include the authored Cosserat linear stiffness in contact conditioning."""
    j = wp.tid()
    if material.enabled[j] and enabled[j]:
        k = material.linear_stiffness[j]
        bound = wp.max(k[0], wp.max(k[1], k[2]))
        if parents[j] >= 0:
            wp.atomic_max(body_stiffness, parents[j], bound)
        wp.atomic_max(body_stiffness, children[j], bound)


@wp.kernel
def reset_material(
    world_mask: wp.array[bool],
    all_worlds: bool,
    world_count: int,
    joint_world: wp.array[int],
    material: CosseratRodMaterial,
):
    """Clear angular history only for reset-selected worlds, including globals."""
    j = wp.tid()
    world = joint_world[j]
    slot = world if world >= 0 else world_count
    if all_worlds or world_mask[slot]:
        material.plastic[j] = wp.vec3(0.0)
        material.measure[j] = 0.0
        material.measure_axes[j] = wp.vec3(0.0)
        material.rotation[j] = wp.vec3(0.0)
        material.dahl_stress[j] = wp.vec3(0.0)
        material.dahl_increment[j] = wp.vec3(0.0)
        material.dahl_initialized[j] = 0.0


@wp.func
def dahl_response(
    angle: wp.vec3,
    initial_angle: wp.vec3,
    stiffness: wp.vec3,
    previous_stress: wp.vec3,
    previous_increment: wp.vec3,
    eps_max: float,
    tau: float,
):
    """Evaluate Newton's Dahl law in Cosserat joint-angle coordinates.

    Each axis has moment envelope stiffness * eps_max [N m] and transition
    angle tau [rad]. Trial stresses always start from committed input history;
    nonlinear iterations do not accumulate material memory. The tangent is
    the derivative of the exponential trial response on its loading branch.
    """
    stress, tangent, increment = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if eps_max > 0.0 and tau > 0.0:
        for axis in range(3):
            envelope = stiffness[axis] * eps_max
            if envelope > 0.0:
                delta = angle[axis] - initial_angle[axis]
                old = wp.clamp(previous_stress[axis], -envelope, envelope)
                # The loading direction must follow every nonzero increment.
                # Reusing the previous sign in a deadband makes exp(-s*delta/tau)
                # exceed one on small reversals and amplifies stored stress.
                direction = 1.0 if previous_increment[axis] >= 0.0 else -1.0
                if delta > 0.0:
                    direction = 1.0
                elif delta < 0.0:
                    direction = -1.0
                x = wp.abs(delta) / tau
                weight = 1.0 - wp.exp(-x)
                if x < 0.01:
                    # Evaluate 1-exp(-x) without cancellation near rest.
                    weight = x * (1.0 + x * (-0.5 + x * (1.0 / 6.0 - x / 24.0)))
                trial = old + (direction * envelope - old) * weight
                stress[axis] = wp.clamp(trial, -envelope, envelope)
                tangent[axis] = wp.max((envelope - direction * stress[axis]) / tau, 0.0)
                increment[axis] = delta
    return stress, tangent, increment


@wp.func
def _radial_fraction(trial: wp.vec3, radius: wp.vec3, growth: wp.vec3):
    """Solve sum(((1-s)*trial/(radius+s*growth))**2)=1 on [0,1]."""
    normalized = wp.cw_div(trial, radius)
    if wp.dot(normalized, normalized) <= 1.0:
        return 0.0
    lower = float(0.0)
    upper = float(1.0)
    for _ in range(32):
        middle = 0.5 * (lower + upper)
        normalized = wp.cw_div((1.0 - middle) * trial, radius + middle * growth)
        if wp.dot(normalized, normalized) > 1.0:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


@wp.func_grad(_radial_fraction)
def _radial_fraction_grad(trial: wp.vec3, radius: wp.vec3, growth: wp.vec3, adj_ret: float):
    """Differentiate the consistency equation at its root, not bisection decisions."""
    fraction = _radial_fraction(trial, radius, growth)
    if fraction > 0.0:
        remaining = 1.0 - fraction
        r = radius + fraction * growth
        r2 = wp.cw_mul(r, r)
        scaled_square = wp.cw_div(wp.cw_mul(trial, trial), wp.cw_mul(r2, r))
        derivative = -2.0 * remaining * wp.dot(scaled_square, radius + growth)
        weight = -adj_ret / derivative
        wp.adjoint[trial] += (2.0 * remaining * remaining * weight) * wp.cw_div(trial, r2)
        radius_grad = (-2.0 * remaining * remaining * weight) * scaled_square
        wp.adjoint[radius] += radius_grad
        wp.adjoint[growth] += fraction * radius_grad


@wp.func
def rotation_log(q: wp.quat) -> wp.vec3:
    """Return the principal rotation vector with a finite derivative at identity."""
    r = wp.normalize(q)
    if r[3] < 0.0:
        r = -r
    v = wp.vec3(r[0], r[1], r[2])
    squared = wp.dot(v, v)
    if squared < 1.0e-12:
        return (2.0 + squared / 3.0) * v
    length = wp.sqrt(squared)
    return (2.0 * wp.atan2(length, r[3]) / length) * v


@wp.func
def cosserat_relative_rotation(q_wp: wp.quat, q_wc: wp.quat, q_wp_rest: wp.quat, q_wc_rest: wp.quat) -> wp.quat:
    """Return rest-aligned relative orientation in the parent anchor frame."""
    relative = wp.quat_inverse(q_wp) * q_wc
    rest = wp.quat_inverse(q_wp_rest) * q_wc_rest
    return wp.normalize(relative * wp.quat_inverse(rest))


@wp.func
def bend_twist_coordinates(q: wp.quat, reference: wp.vec3):
    """Separate finite swing angles from a temporally continuous scalar twist.

    Factor q = swing * twist around the parent material z axis. Bending is
    the principal swing logarithm; torsion alone retains its 2*pi winding.
    A half-turn swing has no unique twist and is outside this chart.
    """
    projected = q[2] * q[2] + q[3] * q[3]
    if projected < 1.0e-6:
        return reference, wp.mat33(0.0), False
    angle = 2.0 * wp.atan2(q[2], q[3])
    turns = wp.floor((reference[2] - angle) / (2.0 * wp.pi) + 0.5)
    twist = angle + 2.0 * wp.pi * turns
    # Use the bounded projection, never trigonometry of an accumulated angle.
    scale = 1.0 / wp.sqrt(projected)
    twist_quat = wp.quat(0.0, 0.0, q[2] * scale, q[3] * scale)
    swing = wp.normalize(q * wp.quat_inverse(twist_quat))
    bend = rotation_log(swing)
    # Reject a sampled crossing of the excluded antiparallel configuration,
    # including crossings that skip the exact half-turn sample.
    difference = wp.vec3(bend[0] - reference[0], bend[1] - reference[1], 0.0)
    if wp.length_sq(difference) > wp.pi * wp.pi:
        return reference, wp.mat33(0.0), False
    return wp.vec3(bend[0], bend[1], twist), wp.quat_to_matrix(swing), True


@wp.func
def rotation_right_jacobian_inverse(rotation: wp.vec3) -> wp.mat33:
    """Return the inverse right Jacobian of a bounded local rotation logarithm."""
    squared = wp.dot(rotation, rotation)
    skew = wp.skew(rotation)
    coefficient = float(1.0 / 12.0)
    if squared < 1.0e-4:
        coefficient += squared / 720.0 + squared * squared / 30240.0
    else:
        half = 0.5 * wp.sqrt(squared)
        coefficient = (1.0 - half * wp.cos(half) / wp.sin(half)) / squared
    return wp.identity(3, float) + 0.5 * skew + coefficient * (skew * skew)


@wp.func
def rotation_velocity(q: wp.quat, previous: wp.quat, dt: float) -> wp.vec3:
    """Return the world angular velocity, including the identity tangent limit."""
    return rotation_log(wp.normalize(q) * wp.quat_inverse(wp.normalize(previous))) / dt


@wp.func
def cable_angular_return(
    trial: wp.vec3,
    yield_angles: wp.vec3,
    hardening: wp.vec3,
    hardening_iso: float,
    measure: float,
    measure_axes: wp.vec3,
    flow: float,
):
    """Return elastic angles and the magnitude of the plastic angular increment.

    A nonpositive threshold disables plasticity on that axis. For enabled axes,
    Y_i = yield_angles_i + H_iso * measure + H_i * measure_axes_i. The return
    solves the expanded ellipsoid with measure increment ||delta_p|| and
    directional increments |delta_p_i|. Full flow lands on this updated surface;
    flow in (0,1) deliberately under-relaxes that correction and may stay outside.
    """
    x = trial[0] if yield_angles[0] > 0.0 else 0.0
    y = trial[1] if yield_angles[1] > 0.0 else 0.0
    z = trial[2] if yield_angles[2] > 0.0 else 0.0
    active = wp.vec3(x, y, z)
    h_iso = wp.max(hardening_iso, 0.0)
    h = wp.vec3(wp.max(hardening[0], 0.0), wp.max(hardening[1], 0.0), wp.max(hardening[2], 0.0))
    alpha = wp.max(measure, 0.0)
    a = wp.vec3(wp.max(measure_axes[0], 0.0), wp.max(measure_axes[1], 0.0), wp.max(measure_axes[2], 0.0))
    r = yield_angles + wp.vec3(h_iso * alpha) + wp.cw_mul(h, a)
    radius = wp.vec3(
        r[0] if yield_angles[0] > 0.0 else 1.0,
        r[1] if yield_angles[1] > 0.0 else 1.0,
        r[2] if yield_angles[2] > 0.0 else 1.0,
    )
    normalized = wp.cw_div(active, radius)
    fraction = float(0.0)
    magnitude = float(0.0)
    if wp.dot(normalized, normalized) > 1.0 and flow > 0.0:
        magnitude = wp.length(active)
        abs_active = wp.vec3(wp.abs(x), wp.abs(y), wp.abs(z))
        growth = wp.vec3(h_iso * magnitude) + wp.cw_mul(h, abs_active)
        fraction = wp.clamp(flow, 0.0, 1.0) * _radial_fraction(active, radius, growth)
    elastic = trial - fraction * active
    return wp.vec4(elastic[0], elastic[1], elastic[2], fraction * magnitude)
