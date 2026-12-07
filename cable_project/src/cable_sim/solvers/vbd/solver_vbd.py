# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Project solver extensions built on the unmodified Newton solver."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from enum import Enum, IntFlag

import numpy as np
import warp as wp

from cable_sim.solvers.vbd import rigid_vbd_kernels, rod_cosserat
from cable_sim.solvers.vbd.rigid_vbd_kernels import (
    solve_rigid_body,
    step_joint_C0_lambda_rho,
    update_cosserat_rod_history,
    update_duals_joint,
)
from cable_sim.solvers.vbd.rod_differentiable import DifferentiableCosserat
from cable_sim.solvers.vbd.rod_native import (
    NativeCosseratContact,
    incremental_contact_residual,
    restore_tangent_multiplier,
)
from newton._src.core.types import override
from newton._src.sim import (
    CollisionPipeline,
    Contacts,
    Control,
    JointType,
    Model,
    ModelBuilder,
    ModelFlags,
    State,
    StateFlags,
)
from newton._src.sim.joint_mimic import has_supported_joint_mimics
from newton._src.solvers.solver import SolverBase
from newton._src.solvers.vbd import particle_vbd_kernels, vbd_coupling_kernels
from newton._src.solvers.vbd.particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    reset_particle_state,
)
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    _NUM_CONTACT_THREADS_PER_BODY,
    accumulate_body_body_contacts_per_body,
    accumulate_body_particle_contacts_per_body,
    compute_rigid_contact_forces,
    compute_rod_dahl_parameters,
    forward_step_rigid_bodies,
    refresh_body_structural_k,
    reset_rigid_state,
    update_body_velocity,
    update_duals_body_body_contacts,
    update_duals_body_particle_contacts,
    update_rod_dahl_state,
)
from newton._src.solvers.vbd.solver_vbd import (
    __all__,
    _rigid_lambda_retention,
)
from newton._src.solvers.xpbd import kernels as xpbd_kernels
from newton._src.solvers.xpbd.kernels import apply_joint_forces, project_joint_mimics
from newton.solvers import SolverVBD as _NewtonSolverVBD

__all__ = ["SolverVBD"]


@wp.kernel(enable_backward=False)
def _clear_rigid_accumulators(
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
    hessian_ll: wp.array[wp.mat33],
    hessian_al: wp.array[wp.mat33],
    hessian_aa: wp.array[wp.mat33],
):
    """Clear one iteration's scratch terms in one launch, without touching state."""
    body = wp.tid()
    forces[body] = wp.vec3(0.0)
    torques[body] = wp.vec3(0.0)
    hessian_ll[body] = wp.mat33(0.0)
    hessian_al[body] = wp.mat33(0.0)
    hessian_aa[body] = wp.mat33(0.0)


class SolverVBD(_NewtonSolverVBD):
    """Retain cable-specific changes and inherit unchanged Newton methods.

    The overridden methods preserve the migrated simulation equations.
    Import this class from ``cable_sim.solvers`` to use the extension.

    .. experimental::
        Cable-specific APIs retain their experimental status.
    """

    # Launch geometry only; the equations, color order and iteration count
    # are identical. Small scenes may opt into more independent GPU blocks.
    rigid_body_block_dim = 256

    class CosseratGradientMode(str, Enum):
        """Experimental differentiation policy for Cosserat rods.

        ``AUTO`` preserves existing Tape-driven behavior. ``OFF`` rejects
        differentiation and reuses forward workspace. ``FROZEN_CONTACT``
        differentiates rod dynamics with contact forces, matrices, friction
        history and intersection-limiting fractions held constant. Its
        gradients are approximate. ``FULL`` retains all supported derivatives.
        All modes retain the same contact and friction forward computation.
        Choose the policy before recording or capturing a rollout.

        .. experimental::
        """

        AUTO = "auto"
        OFF = "off"
        FROZEN_CONTACT = "frozen-contact"
        FULL = "full"

    class CosseratContactMode(str, Enum):
        """Experimental Cosserat contact backend selected at construction.

        ``AUTO`` preserves ``cosserat_self_contact`` selection. ``NEWTON``
        owns a Newton CollisionPipeline and runs native forward VBD contact
        and friction. It accepts prescribed kinematic targets and exports
        reactions, but permits penetration and has no contact gradients or
        barrier intersection limiting. ``BARRIER`` selects capsule/SDF barrier
        contact and optional differentiable static friction.

        .. experimental::
        """

        AUTO = "auto"
        NEWTON = "newton"
        BARRIER = "barrier"

    class CosseratStiffness(IntFlag):
        """Experimental material groups, combined with ``|``.

        Disabling a group removes its stiffness and material damping. Segment
        rigid-body DOFs, ambient drag and contact friction are unaffected.

        .. experimental::
        """

        NONE = 0
        STRETCH = 1
        SHEAR = 2
        BEND = 4
        TWIST = 8
        ALL = STRETCH | SHEAR | BEND | TWIST

    class CosseratPlasticityMode(str, Enum):
        """Experimental selection of axes allowed to accumulate plastic strain.

        Positive authored yield angles and enabled angular stiffness are also
        required. Existing plastic strain and hardening history are retained.

        .. experimental::
        """

        OFF = "off"
        BEND = "bend"
        BEND_TWIST = "bend-twist"

    def __init__(
        self,
        model: Model,
        *,
        # Common parameters
        iterations: int = 10,
        friction_epsilon: float = 1e-2,
        dat_conservative_bound_relaxation: float = 0.85,
        integrate_with_external_rigid_solver: bool = False,
        # Particle parameters
        particle_enable_self_contact: bool = False,
        particle_self_contact_radius: float | None = None,
        particle_self_contact_margin: float | None = None,
        particle_self_contact_gap: float | None = None,
        particle_conservative_bound_relaxation: float | None = None,
        particle_vertex_contact_buffer_size: int = 32,
        particle_edge_contact_buffer_size: int = 64,
        particle_collision_detection_interval: int | None = None,
        particle_edge_parallel_epsilon: float = 1e-5,
        particle_enable_tile_solve: bool = True,
        particle_topological_contact_filter_threshold: int = 2,
        particle_rest_shape_contact_exclusion_radius: float = 0.0,
        particle_external_vertex_contact_filtering_map: dict | None = None,
        particle_external_edge_contact_filtering_map: dict | None = None,
        # Rigid body - constraint formulation and stabilization
        rigid_compliant_alm: bool | None = None,  # None retains legacy and emits the scoped migration warning
        rigid_avbd_alpha: float | None = None,  # Shared alpha override; None uses mode defaults
        rigid_avbd_joint_alpha: float | None = None,  # Joint alpha override
        rigid_avbd_contact_alpha: float | None = None,  # Body-body contact alpha override
        rigid_avbd_beta: float = 0.0,  # Legacy AVBD penalty ramp rate per iteration
        rigid_avbd_linear_beta: float | None = None,  # Legacy linear beta override
        rigid_avbd_angular_beta: float | None = None,  # Legacy angular beta override
        rigid_avbd_gamma: float = 0.999,  # Per-step decay for persisted lambda (and legacy penalty k)
        # Rigid body - contacts
        rigid_contact_hard: bool = True,  # Legacy body-body contact hard/soft mode
        rigid_contact_history: bool = False,  # Body-body contact numeric warm-start
        rigid_contact_stick_motion_eps: float | None = None,  # Deprecated and ignored
        rigid_contact_stick_freeze_translation_eps: float | None = None,  # Deprecated and ignored
        rigid_contact_stick_freeze_angular_eps: float | None = None,  # Deprecated and ignored
        rigid_contact_k_start: float = 1.0e2,  # Legacy AVBD contact penalty ramp seed
        rigid_body_contact_buffer_size: int = 64,  # Per-body body-body contact list capacity
        rigid_body_particle_contact_buffer_size: int = 256,  # Per-body soft-contact list capacity (particle + edge/face)
        rigid_soft_contact_use_log_barrier: bool = False,  # Use particle-style normal log barrier
        cosserat_self_contact: bool = False,
        cosserat_sdf_samples: int = 16,
        cosserat_sdf_smoothing: float = 0.0,
        cosserat_static_friction: bool = False,
        cosserat_friction_smoothing: float = 0.05,
        cosserat_friction_anchor_memory: bool = True,
        cosserat_gradient_mode: CosseratGradientMode | str = CosseratGradientMode.AUTO,
        cosserat_contact_mode: CosseratContactMode | str = CosseratContactMode.AUTO,
        cosserat_plasticity: CosseratPlasticityMode | str | bool = True,
        cosserat_stiffness: CosseratStiffness | int = CosseratStiffness.ALL,
        # Rigid body - joints
        rigid_joint_linear_ke: float = 1.0e5,  # Structural linear joint stiffness
        rigid_joint_angular_ke: float = 1.0e5,  # Structural angular joint stiffness
        rigid_joint_linear_k_start: float = 1.0e2,  # Legacy AVBD linear joint penalty ramp seed
        rigid_joint_angular_k_start: float = 1.0e1,  # Legacy AVBD angular joint penalty ramp seed
        rigid_joint_linear_kd: float = 0.0,  # Absolute damping for non-rod linear joint constraints
        rigid_joint_angular_kd: float = 0.0,  # Absolute damping for non-rod angular joint constraints
        # Rigid body - penetration-free DAT truncation
        rigid_soft_enable_dat: bool = False,  # Truncate rigid pose updates against per-contact division planes
        rigid_soft_dat_use_interval_arithmetic: bool = False,  # Experimental interval verification of rigid trajectories
        deterministic: wp.DeterministicMode | None = None,
        collision_pipeline: CollisionPipeline | None = None,
        collision_frequency: Mapping[SolverBase.CollisionSlot, int] | None = None,
        collision_frequency_type: Mapping[SolverBase.CollisionSlot, SolverBase.CollisionFrequencyType] | None = None,
    ):
        """
        Args:
            model: The `Model` object used to initialize the integrator. Must be identical to the `Model` object passed
                to the `step` function.

            Common parameters:

            iterations: Number of VBD iterations per step.
            friction_epsilon: Threshold to smooth small relative velocities in friction computation (used for both particle
                and rigid body contacts).
            dat_conservative_bound_relaxation: Relaxation factor in (0, 1) shared by every Divide-and-Truncate
                (DAT) truncation: soft self-contact (``particle_enable_self_contact``) and rigid-soft
                (``rigid_soft_enable_dat``). It scales every truncation scalar, and each side's motion
                budget between detections is 0.5 x relaxation x the detection query radius.
            integrate_with_external_rigid_solver: Indicator for coupled rigid body-cloth simulation. When set to `True`,
                the solver assumes rigid bodies are integrated by an external solver (one-way coupling).

            Particle parameters:

            particle_enable_self_contact: Whether to enable self-contact detection for particles.
                Requires an active soft self-contact collision schedule: ``CollisionFrequencyType.NONE``
                for the ``SOFT_SELF_CONTACT`` slot raises at :meth:`step`, because the self-contact
                trajectory reference is refreshed only when detection runs.
            particle_self_contact_radius: Deprecated; use ``particle_self_contact_margin`` +
                ``particle_self_contact_gap`` instead. When set, the legacy interpretation applies
                exactly: radius = interaction distance and ``particle_self_contact_margin`` = detection
                query radius.
            particle_self_contact_margin: Self-contact interaction distance [m] — the surface offset at
                which vertex-triangle and edge-edge pairs start to interact. Defaults to 0.2.
                (Legacy meaning — the detection query radius — applies only while the deprecated
                ``particle_self_contact_radius`` is set or when ``particle_self_contact_gap`` is omitted.)
            particle_self_contact_gap: Additional detection-only distance [m]; self-contact detection
                queries use ``margin + gap``, mirroring the ``ShapeConfig.margin`` / ``gap`` convention.
                Defaults to 0. Give it ~0.5-1x the margin of slack to avoid missing contacts.
            particle_conservative_bound_relaxation: Deprecated; use ``dat_conservative_bound_relaxation``
                instead. When set, it overrides ``dat_conservative_bound_relaxation``.

                .. deprecated:: 1.7
            particle_vertex_contact_buffer_size: Preallocation size for each vertex's vertex-triangle collision
                buffer. Pairs beyond this capacity are silently dropped during detection.
            particle_edge_contact_buffer_size: Preallocation size for each edge's edge-edge collision buffer. Pairs
                beyond this capacity are silently dropped during detection.
            particle_collision_detection_interval: Deprecated; use the self-contact slot of
                ``collision_frequency`` / ``collision_frequency_type`` instead.
                Controls how frequently particle self-contact detection is applied
                during the simulation. If set to a value < 0, collision detection is only performed once before the
                initialization step. If set to 0, collision detection is applied twice: once before and once immediately
                after initialization. If set to a value `n` >= 1, collision detection is applied before every `n` VBD
                iterations.
            particle_edge_parallel_epsilon: Threshold to detect near-parallel edges in edge-edge collision handling.
            particle_enable_tile_solve: Whether to accelerate the particle solver using tile API.
                The tiled kernel is specialized once at construction from the model's element
                materials (e.g. a tetrahedra-only model compiles without triangle/edge code paths);
                rebuild the solver after changing triangle or edge stiffness.
            particle_topological_contact_filter_threshold: Maximum topological distance (measured in rings) under which candidate
                self-contacts are discarded. Set to a higher value to tolerate contacts between more closely connected mesh
                elements. Only used when `particle_enable_self_contact` is `True`. Note that setting this to a value larger than 3 will
                result in a significant increase in computation time.
            particle_rest_shape_contact_exclusion_radius: Additional world-space distance threshold for filtering topologically close
                primitives. Candidate contacts with a rest separation shorter than this value are ignored. The distance is
                evaluated in the rest configuration conveyed by `model.particle_q`. Only used when `particle_enable_self_contact` is `True`.
            particle_external_vertex_contact_filtering_map: Optional dictionary used to exclude additional vertex-triangle pairs during
                contact generation. Keys must be vertex primitive ids (integers), and each value must be a `list` or
                `set` containing the triangle primitives to be filtered out. Only used when `particle_enable_self_contact` is `True`.
            particle_external_edge_contact_filtering_map: Optional dictionary used to exclude additional edge-edge pairs during contact
                generation. Keys must be edge primitive ids (integers), and each value must be a `list` or `set`
                containing the edges to be filtered out. Only used when `particle_enable_self_contact` is `True`.

            Rigid body parameters:

            rigid_compliant_alm: Unified compliant-ALM mode for body-body contacts,
                structural joints, drives, and limits. This is the recommended path.
                Defaults to ``None``, which currently selects the legacy path. When
                ``SolverVBD`` integrates rigid bodies, omitting this argument emits a
                ``DeprecationWarning`` because the default will change to ``True``
                (deprecated as of Newton 1.6; the legacy path will be removed in a
                future release). Pass ``True`` to adopt compliant ALM now, or ``False``
                to keep the legacy path during the migration window. Finite authored
                coefficients define the material response, while ``SolverVBD`` selects
                ``rho`` internally for numerical conditioning. Values used with legacy
                hard constraints may require retuning for the desired deformation.
                Values must be finite and representable in float32; infinity is unsupported.
            rigid_avbd_alpha: C0 stabilization strength (``C_stab = C - alpha * C0``). Range: [0, 1].
                Controls both joints and body-body contacts when neither class-specific
                override (``rigid_avbd_joint_alpha`` / ``rigid_avbd_contact_alpha``) is set.
                ``None`` leaves mode defaults: compliant ALM uses ``0.0`` for both
                constraint classes (the raw material residual), while the legacy path
                uses ``0.95``.
            rigid_avbd_joint_alpha: Joint-specific alpha override. ``None`` falls back to
                ``rigid_avbd_alpha`` when set, otherwise to ``0.0`` under compliant ALM or
                ``0.95`` on the legacy path.
            rigid_avbd_contact_alpha: Body-body contact alpha override. ``None`` falls back
                to ``rigid_avbd_alpha`` when set, otherwise ``0.0`` under compliant ALM (authored
                contact stiffness applies to the raw residual) or ``0.95`` on the legacy path.
                Under compliant ALM, alpha is stabilization only; retention is set separately by
                ``rigid_avbd_gamma``.
            rigid_avbd_beta: Legacy AVBD penalty ramp rate per iteration. ``0`` (default)
                disables ramping (fixed-k). Set to e.g. ``1e5`` for ramping. Used for both
                linear and angular constraints unless overridden. Does not tune the
                internal compliant-ALM ``rho`` for converted rigid rows. Note: linear
                (meters) and angular (radians) constraints have different units, so the
                overrides should be used for production tuning.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated for all uses. Body-particle contacts
                    continue to honor this control during migration; keep the effective beta
                    at ``0`` (the default behavior) and author fixed material stiffness instead.
            rigid_avbd_linear_beta: Legacy linear beta override for linear constraints
                (meters). ``None`` (default) uses ``rigid_avbd_beta``. Does not tune
                compliant-ALM ``rho``.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated for all uses. Body-particle contacts
                    continue to honor this control during migration; keep the effective beta
                    at ``0`` (the default behavior) and author fixed material stiffness instead.
            rigid_avbd_angular_beta: Legacy angular beta override for angular constraints
                (radians). ``None`` (default) uses ``rigid_avbd_beta``. Does not tune
                compliant-ALM ``rho``.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated. Keep the effective beta at ``0`` (the
                    default behavior) and author fixed material stiffness instead.
            rigid_avbd_gamma: Per-step decay factor for penalty k and persisted lambda.
                Compliant ALM joints and validated contacts retain lambda by ``gamma``;
                the legacy path retains lambda by ``alpha * gamma``. Lower values
                discard history faster.
            rigid_contact_hard: Legacy body-body contact hard/soft mode. With
                ``rigid_compliant_alm=True``, contacts use the ALM path. With
                ``rigid_compliant_alm=False``, ``True`` selects legacy hard AVBD contact
                and ``False`` selects legacy penalty-only contact.

                .. deprecated:: 1.6
                    Use ``rigid_compliant_alm=True`` and author finite contact stiffness.
            rigid_contact_history: Whether to persist body-body numeric contact state
                across steps using ``Contacts.rigid_contact_match_index``. Compliant ALM
                restores the normal multiplier for matched rows. With latest
                matching it also restores projected tangential multipliers as a
                numerical warm start; with sticky matching, tangential memory is
                represented by the collision pipeline's replayed material anchor.
                Legacy hard contacts restore the full multiplier; legacy soft contacts
                restore penalty k only. Contact geometry remains owned by the
                collision pipeline. Requires ``CollisionPipeline(contact_matching="latest")`` or ``"sticky"``.
                Ignored when ``integrate_with_external_rigid_solver=True`` or
                ``model.body_count == 0``. During graph capture, construct the
                collision pipeline before ``SolverVBD`` so history is pre-allocated,
                or run one uncaptured solver step before capture.
            rigid_contact_stick_motion_eps: Deprecated and ignored. SolverVBD no longer
                classifies contacts as sticking. Use
                ``CollisionPipeline(contact_matching="sticky",
                contact_matching_pos_threshold=...)`` for persistent contact geometry.

                .. deprecated:: 1.5
            rigid_contact_stick_freeze_translation_eps: Deprecated and ignored. The
                SolverVBD body-level contact deadzone was removed.

                .. deprecated:: 1.5
            rigid_contact_stick_freeze_angular_eps: Deprecated and ignored. The
                SolverVBD body-level contact deadzone was removed.

                .. deprecated:: 1.5
            rigid_contact_k_start: Body-body and body-particle contact penalty seed for
                legacy AVBD ramping [N/m]. Used when ``rigid_avbd_linear_beta`` (or
                ``rigid_avbd_beta`` fallback) is greater than zero. When the linear beta
                is 0, k is fixed at the contact stiffness regardless of this value.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated for all uses. Body-particle contacts
                    continue to honor this control during migration; keep the effective beta
                    at ``0`` (the default behavior) and author fixed contact stiffness instead.
            rigid_body_contact_buffer_size: Max body-body contacts per rigid body for per-body contact lists.
            rigid_body_particle_contact_buffer_size: Max body-particle soft contacts tracked per rigid
                body, covering both particle-vs-surface and full-surface edge/face contacts.
            rigid_soft_contact_use_log_barrier: Whether body-particle normal contacts use the same C2
                log-barrier law as particle self-contact. When ``False`` (default), they use the legacy quadratic
                penalty law.
            cosserat_self_contact: Experimental Cosserat capsule self-contact and SDF environments using a distance barrier,
                regularized Coulomb friction and conservative pose updates. Uses out-of-place steps
                with or without gradients. Requires positive shape gaps and initially separated
                surfaces. Candidate capacity per capsule is ``rigid_body_contact_buffer_size``.
                See :doc:`/solvers/cosserat_rods` for supported inputs and limitations.
            cosserat_sdf_samples: Number of centerline intervals for conservative capsule contact
                with SDF boxes, cylinders and mesh grids. Must be positive. Plane and sphere
                contacts use exact centerline minima when smoothing is disabled.
                Used only with ``cosserat_self_contact``.
            cosserat_sdf_smoothing: Experimental soft-min temperature [m] for capsule/SDF witnesses.
                Zero preserves hard sample selection. Positive values blend witnesses on planes,
                boxes, cylinders and grids while retaining a conservative distance lower bound.
                The extra clearance bias is at most this value times ``log(cosserat_sdf_samples + 1)``.
                Used only with ``cosserat_self_contact``; must be finite and nonnegative.
            cosserat_static_friction: Experimental projected Coulomb friction with persistent
                material anchors and tangential multipliers. Requires ``cosserat_self_contact``.
                Uses existing shape ``mu`` for both sticking and sliding. History resides in
                ``state.vbd.cosserat_friction_*`` arrays and participates in checkpoint replay. Sticking
                accuracy depends on the finite iteration count. See ``cosserat_friction_smoothing``
                for the regularized stick/slip transition and contact-history matching.
            cosserat_friction_anchor_memory: Experimental position-level friction stabilization.
                When True, retain material anchors across physical steps. When False, construct
                anchors at each step's initial contact point and constrain the within-step slip,
                retaining the projected multiplier as a warm start. Both formulations use the
                same Coulomb disk; finite iterations can leave holding drift in the latter.
                All state dependencies are differentiated in either formulation.
            cosserat_friction_smoothing: Experimental relative transition half-width, in [0, 1),
                used only with ``cosserat_static_friction``. The default 0.05 gives a C1-rounded
                Coulomb projection near the friction limit and fades incipient/departing contact
                history. Well inside the sticking region the projection is unchanged; the narrow
                transition region permits small slip. Zero selects the nonsmooth projection and
                hard contact-history matching. Sliding anchor return remains continuous.
            cosserat_gradient_mode: Experimental differentiation policy, see
                :class:`CosseratGradientMode`. ``off`` rejects taped Cosserat
                steps and backward rollouts. ``frozen-contact`` keeps contact
                physics but supplies approximate gradients with contact held constant.
                ``auto`` and ``full`` retain supported contact derivatives.
                Gradient states still need ``requires_grad=True``. Immutable
                after construction; rebuild the solver and CUDA graphs to change it.
            cosserat_plasticity: Experimental switch for Cosserat plastic flow.
                Select ``off``, ``bend`` (both bending axes), or ``bend-twist``
                (also torsion). Positive authored yield angles and enabled
                angular stiffness are required. Existing plastic reference and
                hardening history are retained. Legacy False/True select
                off/bend-twist respectively; default yield angles keep torsional
                plasticity off. Immutable after construction.
            cosserat_stiffness: Experimental combination of
                :class:`CosseratStiffness` flags. Defaults to ALL. Disabled
                groups contribute neither stiffness nor material damping;
                rigid-body DOFs, ambient drag and contact friction are retained.
                Applies only to the migrated Cosserat material. Immutable after
                construction.
            cosserat_contact_mode: Experimental contact backend, see
                :class:`CosseratContactMode`. ``newton`` disables barrier/SDF
                contact and its friction history, requires a gradient-free
                model and ``off``/``auto`` gradient policy, and owns a native
                collision pipeline. The automatic default preserves existing
                ``cosserat_self_contact`` behavior. ``barrier`` enables it.
            rigid_joint_linear_ke: Material stiffness for non-rod structural linear joint slots [N/m].
            rigid_joint_angular_ke: Material stiffness for non-rod structural angular joint slots [N·m/rad].
            rigid_joint_linear_k_start: Linear penalty seed for legacy AVBD ramping [N/m]. Used when
                ``rigid_avbd_linear_beta`` (or ``rigid_avbd_beta`` fallback) is greater than zero.
                When the linear beta is 0, k is fixed at the joint stiffness regardless of this value.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated. Keep the effective beta at ``0`` (the
                    default behavior) and author fixed joint stiffness instead.
            rigid_joint_angular_k_start: Angular penalty seed for legacy AVBD ramping [N·m/rad]. Used when
                ``rigid_avbd_angular_beta`` (or ``rigid_avbd_beta`` fallback) is greater than zero.
                When the angular beta is 0, k is fixed at the joint stiffness regardless of this value.

                .. deprecated:: 1.6
                    Penalty ramping is deprecated. Keep the effective beta at ``0`` (the
                    default behavior) and author fixed joint stiffness instead.
            rigid_joint_linear_kd: Damping coefficient for non-rod linear joint constraints [N·s/m].
                Negative values are clamped to 0.
            rigid_joint_angular_kd: Damping coefficient for non-rod angular joint constraints [N·m·s/rad].
                Negative values are clamped to 0.
            rigid_soft_enable_dat: Whether to apply Divide-and-Truncate (DAT) penetration-free
                truncation to rigid-soft contacts, symmetric to particle self-contact truncation.
                Each rigid-soft contact reported by the owned collision pipeline defines a division
                plane at its detection-time reference configuration; rigid pose updates and particle
                displacements are jointly truncated so neither side crosses it. Rigid rotation makes
                trajectories curved, so crossing times against the contact's stored surface point are
                found by sampling and bisection.
                Requires a solver-owned pipeline (``collision_pipeline=``); each side's motion budget
                between detections is 0.5 x ``dat_conservative_bound_relaxation`` x the minimum
                rigid-soft query radius,
                where a query radius is the pipeline gap plus the soft feature radius and rigid
                shape margin. With
                ``collision_frequency_type`` AUTO, the rigid slot resolves to ``PRE_POST_INIT``
                (detect before and right after initialization), matching the self-contact slot;
                raise the detection frequency (``ITERATIONS``) to widen the per-step motion budget
                for fast bodies. Kinematic bodies move outside the solver and are not truncated.
                The motion budget is fixed at construction from the pipeline's
                ``soft_contact_gap`` and the model's particle radii and shape margins; later
                changes to those values are not reflected. While enabled, the isotropic budget
                bounds the per-detection motion of every dynamic body and particle in the
                model, not only those near soft geometry.

                Truncation acts per reported contact against its own division plane; it does not
                attempt dense primitive-pair coverage, so it does not by itself guarantee a globally
                penetration-free rigid-soft state for general nonconvex geometry. If a soft-contact
                overflow warning is reported, contacts were dropped and are not truncated on that pass.
                Sampling and bisection alone can miss a rigid trajectory that crosses and returns
                between samples; the optional interval path detects such cases but remains experimental.
            rigid_soft_dat_use_interval_arithmetic: Selector for rigid DAT trajectory
                truncation. ``False`` uses sampling and bisection, plus an interval
                derivative bound that releases rows starting inside the empty band only
                when their signed distance is certified nonincreasing; ``True``
                additionally certifies the whole sampled prefix with interval arithmetic
                to detect crossings between sample points. Only used when
                ``rigid_soft_enable_dat`` is ``True``.

                .. experimental::
                    The Stage-2 prefix certification is experimental and may change or be
                    removed; the derivative bound is part of the default path.
            deterministic: Opt-in determinism for this solver's atomic-emitting
                kernel modules. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode.

            Collision pipeline ownership:

            collision_pipeline: Optional :class:`~newton.CollisionPipeline`
                owned by this solver. When given, the solver allocates its own
                contacts buffer (:attr:`contacts`), seeds the pipeline's
                self-contact configuration from the ``particle_self_contact_*``
                parameters, and runs rigid collision detection itself per the
                schedule below; ``step()`` must then receive ``contacts=None``.
            collision_frequency: Iteration frequencies keyed by
                :class:`SolverBase.CollisionSlot`; only used by ``ITERATIONS``
                slots (before iterations k, 2k, and so on).
            collision_frequency_type: In-step detection points keyed by
                :class:`SolverBase.CollisionSlot`; runtime-changeable via
                :meth:`SolverBase.set_collision_frequency`. A slot whose DAT family is
                active may not be ``NONE`` (``RIGID`` with ``rigid_soft_enable_dat``,
                ``SOFT_SELF_CONTACT`` with ``particle_enable_self_contact``); :meth:`step`
                raises otherwise.

        Note:
            - The `integrate_with_external_rigid_solver` argument enables one-way coupling between rigid body and soft body
              solvers. If set to True, the rigid states should be integrated externally, with `state_in` passed to `step`
              representing the previous rigid state and `state_out` representing the current one. Frictional forces are
              computed accordingly.
            - `particle_vertex_contact_buffer_size`, `particle_edge_contact_buffer_size`, `rigid_body_contact_buffer_size`,
              and `rigid_body_particle_contact_buffer_size` are fixed and will not be dynamically resized during runtime.
              Setting them too small may result in undetected collisions (particles) or contact overflow (rigid body
              contacts).
              Setting them excessively large may increase memory usage and degrade performance.
            - Dahl hysteresis friction for rod angular response is controlled by custom model attributes
              ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau``. Register them with
              ``SolverVBD.register_custom_attributes`` before building the model. Dahl friction is
              enabled only when positive Dahl parameters are authored.

        """
        integrates_rigid_bodies = model.body_count > 0 and not integrate_with_external_rigid_solver

        # TODO: Complete the Newton 1.6 deprecation by defaulting omitted
        # rigid_compliant_alm to True and removing this warning after the migration window.
        if rigid_compliant_alm is None:
            if integrates_rigid_bodies:
                warnings.warn(
                    "Omitting rigid_compliant_alm is deprecated as of Newton 1.6 because the default will "
                    "change from the legacy penalty/AVBD path (False) to unified compliant ALM (True), which "
                    "is becoming the standard for rigid VBD. The legacy path is deprecated and will be removed "
                    "in a future release. Pass rigid_compliant_alm=True to adopt compliant ALM now, or "
                    "rigid_compliant_alm=False to keep the legacy path during the migration window.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            rigid_compliant_alm = False

        if rigid_avbd_beta < 0:
            raise ValueError(f"rigid_avbd_beta must be >= 0, got {rigid_avbd_beta}")
        rigid_avbd_linear_beta = rigid_avbd_linear_beta if rigid_avbd_linear_beta is not None else rigid_avbd_beta
        rigid_avbd_angular_beta = rigid_avbd_angular_beta if rigid_avbd_angular_beta is not None else rigid_avbd_beta
        if (
            rigid_contact_stick_motion_eps is not None
            or rigid_contact_stick_freeze_translation_eps is not None
            or rigid_contact_stick_freeze_angular_eps is not None
        ):
            warnings.warn(
                "SolverVBD rigid_contact_stick_motion_eps, "
                "rigid_contact_stick_freeze_translation_eps, and "
                "rigid_contact_stick_freeze_angular_eps are deprecated and ignored, "
                "and will be removed in a future release. "
                "Use CollisionPipeline(contact_matching='sticky', "
                "contact_matching_pos_threshold=...) for persistent contact geometry. "
                "The SolverVBD body-level contact deadzone was removed.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Self-contact geometry: margin/gap scheme (margin = interaction distance,
        # detection query radius = margin + gap). The legacy radius/margin pair is
        # deprecated; its presence selects the legacy interpretation exactly.
        if particle_self_contact_radius is not None:
            # Validate before warning: under warnings-as-errors (CI) a warning
            # emitted first would mask the ValueError with a DeprecationWarning.
            if particle_self_contact_gap is not None:
                raise ValueError(
                    "particle_self_contact_gap cannot be combined with the deprecated "
                    "particle_self_contact_radius; migrate to margin + gap."
                )
            _sc_margin = particle_self_contact_radius
            _legacy_query = particle_self_contact_margin if particle_self_contact_margin is not None else 0.2
            _sc_gap = _legacy_query - _sc_margin
            if _sc_gap < 0.0:
                raise ValueError(
                    "particle_self_contact_margin is smaller than particle_self_contact_radius, this will result in missing contacts and cause instability.\n"
                    "It is advisable to make particle_self_contact_margin 1.5-2 times larger than particle_self_contact_radius."
                )
            warnings.warn(
                "particle_self_contact_radius is deprecated; use particle_self_contact_margin "
                "(interaction distance) and particle_self_contact_gap (extra detection reach, "
                "query radius = margin + gap) instead. With radius set, "
                "particle_self_contact_margin keeps its legacy meaning (detection query radius).",
                DeprecationWarning,
                stacklevel=3,
            )
        else:
            if particle_self_contact_margin is not None and particle_self_contact_gap is None:
                _sc_gap = particle_self_contact_margin - 0.2
                if _sc_gap < 0.0:
                    if particle_enable_self_contact and model.particle_count > 0:
                        raise ValueError(
                            "particle_self_contact_margin is smaller than the legacy interaction radius 0.2; "
                            "this would miss contacts. Pass particle_self_contact_gap explicitly to use the "
                            "new margin + gap convention."
                        )
                    _sc_gap = 0.0
                warnings.warn(
                    "particle_self_contact_margin without particle_self_contact_gap retains its deprecated "
                    "meaning as the detection query radius; pass particle_self_contact_gap explicitly "
                    "to use particle_self_contact_margin as the interaction distance.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                _sc_margin = 0.2
            else:
                _sc_margin = particle_self_contact_margin if particle_self_contact_margin is not None else 0.2
                _sc_gap = particle_self_contact_gap if particle_self_contact_gap is not None else 0.0
            if _sc_gap < 0.0:
                raise ValueError(f"particle_self_contact_gap must be >= 0, got {_sc_gap}")

        if particle_collision_detection_interval is not None:
            if (
                collision_frequency_type is not None
                and SolverBase.CollisionSlot.SOFT_SELF_CONTACT in collision_frequency_type
                and SolverBase.CollisionFrequencyType(
                    collision_frequency_type[SolverBase.CollisionSlot.SOFT_SELF_CONTACT]
                )
                != SolverBase.CollisionFrequencyType.AUTO
            ):
                raise ValueError(
                    "set either the deprecated particle_collision_detection_interval or the "
                    "self-contact slot of collision_frequency_type, not both"
                )
            warnings.warn(
                "particle_collision_detection_interval is deprecated; use the self-contact slot of "
                "collision_frequency / collision_frequency_type instead (PRE_INIT ~ interval < 0, "
                "PRE_POST_INIT ~ interval == 0, ITERATIONS ~ interval >= 1).",
                DeprecationWarning,
                stacklevel=3,
            )
        self._deprecated_particle_interval = particle_collision_detection_interval

        # Shared DAT relaxation; the deprecated particle-only name overrides it with a warning.
        self._cosserat_contact_mode = self.CosseratContactMode(cosserat_contact_mode)
        if self._cosserat_contact_mode == self.CosseratContactMode.NEWTON:
            if model.requires_grad or self.CosseratGradientMode(cosserat_gradient_mode) not in (
                self.CosseratGradientMode.AUTO,
                self.CosseratGradientMode.OFF,
            ):
                raise ValueError(
                    "Native Cosserat contact requires requires_grad=False and gradient mode 'off' or 'auto'."
                )
            cosserat_gradient_mode = self.CosseratGradientMode.OFF
            cosserat_self_contact = False
            cosserat_static_friction = False
            if collision_pipeline is None:
                collision_pipeline = CollisionPipeline(model)
            collision_frequency_type = dict(collision_frequency_type or {})
            collision_frequency_type[SolverBase.CollisionSlot.RIGID] = SolverBase.CollisionFrequencyType.PRE_POST_INIT
        elif self._cosserat_contact_mode == self.CosseratContactMode.BARRIER:
            cosserat_self_contact = True

        if particle_conservative_bound_relaxation is not None:
            dat_conservative_bound_relaxation = particle_conservative_bound_relaxation
        # Validate before warning so warnings-as-errors cannot mask the ValueError.
        if not (0.0 < dat_conservative_bound_relaxation < 1.0):
            raise ValueError(
                f"dat_conservative_bound_relaxation must be in (0, 1), got {dat_conservative_bound_relaxation}"
            )
        if particle_conservative_bound_relaxation is not None:
            warnings.warn(
                "particle_conservative_bound_relaxation is deprecated and overrides "
                "dat_conservative_bound_relaxation; pass only dat_conservative_bound_relaxation.",
                DeprecationWarning,
                stacklevel=3,
            )
        self.dat_conservative_bound_relaxation = dat_conservative_bound_relaxation
        # Set before SolverBase.__init__: _default_collision_frequency_type (AUTO
        # resolution) reads them as soon as the base class is constructed.
        self.particle_enable_self_contact = particle_enable_self_contact
        self.rigid_soft_enable_dat = rigid_soft_enable_dat

        # With an owned pipeline, seed its self-contact configuration from the solver's
        # parameters before the base class allocates the owned Contacts buffer.
        if collision_pipeline is not None and particle_enable_self_contact:
            collision_pipeline.init_soft_self_contact(
                margin=_sc_margin,
                gap=_sc_gap,
                rest_shape_exclusion_radius=particle_rest_shape_contact_exclusion_radius,
                vertex_buffer_pre_alloc=particle_vertex_contact_buffer_size,
                edge_buffer_pre_alloc=particle_edge_contact_buffer_size,
                edge_edge_parallel_epsilon=particle_edge_parallel_epsilon,
                topological_filter_threshold=particle_topological_contact_filter_threshold,
                external_vertex_filter_map=particle_external_vertex_contact_filtering_map,
                external_edge_filter_map=particle_external_edge_contact_filtering_map,
            )

        SolverBase.__init__(
            self,
            model,
            collision_pipeline=collision_pipeline,
            collision_frequency=collision_frequency,
            collision_frequency_type=collision_frequency_type,
        )
        # The solver's warm-start setting is authoritative for an owned pipeline:
        # lambda/penalty restores ride the pipeline's matched contact indices, so
        # history without matching silently cold-starts every refresh (k times per
        # step under rigid ITERATIONS). Matching is fixed at pipeline construction,
        # so surface the mismatch instead of repairing it.
        if (
            collision_pipeline is not None
            and rigid_contact_history
            and collision_pipeline.contact_matching == "disabled"
        ):
            raise ValueError(
                "SolverVBD(rigid_contact_history=True) with an owned pipeline requires contact "
                "matching for the warm-start restore; construct the pipeline with "
                "contact_matching='latest' (or 'sticky' for persistent friction anchors). "
                "Alternatively, set rigid_contact_history=False."
            )
        # Per-step schedule cache; refreshed at every step() so runtime
        # set_collision_frequency() changes take effect at the next step.
        self._self_contact_mode_this_step, self._self_contact_freq_this_step = self._resolve_self_contact_schedule()
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        particle_deterministic_max_records = 0
        coupling_deterministic_max_records = 0
        if particle_enable_self_contact and effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED:
            edge_iterations = (
                particle_edge_contact_buffer_size + NUM_THREADS_PER_COLLISION_PRIMITIVE - 1
            ) // NUM_THREADS_PER_COLLISION_PRIMITIVE
            vertex_iterations = (
                particle_vertex_contact_buffer_size + NUM_THREADS_PER_COLLISION_PRIMITIVE - 1
            ) // NUM_THREADS_PER_COLLISION_PRIMITIVE
            truncation_records = 4 * (edge_iterations + vertex_iterations)
            force_records = 2 * edge_iterations + 4 * vertex_iterations
            if model.shape_count > 0:
                force_records += 1
            particle_deterministic_max_records = max(truncation_records, force_records)
            coupling_deterministic_max_records = 2 * edge_iterations + 3 * vertex_iterations
        if model.particle_count > 0:
            self._set_module_options(
                {
                    "deterministic": effective_deterministic,
                    "deterministic_max_records": particle_deterministic_max_records,
                },
                module=particle_vbd_kernels,
            )
        self._set_module_options(
            {
                "deterministic": effective_deterministic,
                "deterministic_max_records": coupling_deterministic_max_records,
            },
            module=vbd_coupling_kernels,
        )

        options = {"deterministic": effective_deterministic, "deterministic_max_records": 0}
        if integrates_rigid_bodies:
            rigid_modules = (
                rigid_vbd_kernels,
                accumulate_body_body_contacts_per_body.module,
                compute_rigid_contact_forces.module,
                update_duals_body_body_contacts.module,
            )
            for module in rigid_modules:
                self._set_module_options(options, module=module)
        if model.joint_count > 0:
            self._set_module_options(
                {"deterministic": effective_deterministic, "deterministic_max_records": 0},
                module=xpbd_kernels,
            )

        # Common parameters
        self.iterations = iterations
        self.friction_epsilon = friction_epsilon
        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)
        self._joint_mode_deprecation_warned = False

        # Rigid integration mode: when True, rigid bodies are integrated by an external
        # solver (one-way coupling). SolverVBD will not move rigid bodies, but can still
        # participate in particle-rigid interaction on the particle side.
        self.integrate_with_external_rigid_solver = integrate_with_external_rigid_solver
        self._integrates_rigid_bodies = integrates_rigid_bodies

        # Initialize particle system
        self._init_particle_system(
            model,
            particle_enable_self_contact,
            _sc_margin,
            _sc_gap,
            particle_vertex_contact_buffer_size,
            particle_edge_contact_buffer_size,
            particle_collision_detection_interval,
            particle_edge_parallel_epsilon,
            particle_enable_tile_solve,
            particle_topological_contact_filter_threshold,
            particle_rest_shape_contact_exclusion_radius,
            particle_external_vertex_contact_filtering_map,
            particle_external_edge_contact_filtering_map,
        )

        # Initialize rigid body system and rigid-particle (body-particle) interaction state
        self._init_rigid_system(
            model,
            rigid_compliant_alm,
            rigid_avbd_alpha,
            rigid_avbd_linear_beta,
            rigid_avbd_angular_beta,
            rigid_avbd_gamma,
            rigid_avbd_joint_alpha,
            rigid_avbd_contact_alpha,
            rigid_contact_hard,
            rigid_contact_history,
            rigid_contact_k_start,
            rigid_body_contact_buffer_size,
            rigid_body_particle_contact_buffer_size,
            rigid_joint_linear_ke,
            rigid_joint_angular_ke,
            rigid_joint_linear_k_start,
            rigid_joint_angular_k_start,
            rigid_joint_linear_kd,
            rigid_joint_angular_kd,
        )

        self._cosserat_gradient_mode = self.CosseratGradientMode(cosserat_gradient_mode)
        if isinstance(cosserat_plasticity, bool):
            cosserat_plasticity = "bend-twist" if cosserat_plasticity else "off"
        self._cosserat_plasticity_mode = self.CosseratPlasticityMode(cosserat_plasticity)
        if int(cosserat_stiffness) < 0 or int(cosserat_stiffness) & ~int(self.CosseratStiffness.ALL):
            raise ValueError("cosserat_stiffness must contain only CosseratStiffness flags.")
        self._cosserat_stiffness = self.CosseratStiffness(cosserat_stiffness)
        groups = self.CosseratStiffness
        selected = self._cosserat_stiffness
        self._cosserat_linear_mask = wp.vec3(
            float(bool(selected & groups.STRETCH)),
            float(bool(selected & groups.SHEAR)),
            float(bool(selected & groups.SHEAR)),
        )
        self._cosserat_angular_mask = wp.vec3(
            float(bool(selected & groups.BEND)),
            float(bool(selected & groups.BEND)),
            float(bool(selected & groups.TWIST)),
        )
        self._cosserat = rod_cosserat.make_material(
            model,
            integrates_bodies=self._integrates_rigid_bodies,
            linear_mask=self._cosserat_linear_mask,
            angular_mask=self._cosserat_angular_mask,
            bend_only=self.cosserat_plasticity_mode == self.CosseratPlasticityMode.BEND,
        )
        self._has_cosserat = self._cosserat.enabled.size > 0
        if self._has_cosserat:
            self._refresh_dahl_parameters()
        self._joint_constraint_enabled = (
            wp.empty_like(model.joint_enabled) if self._has_cosserat else model.joint_enabled
        )
        self.rod_plastic_strain = self._cosserat.plastic
        """Cosserat plastic rotation vectors [rad], shape (joint_count,) when enabled, otherwise empty.

        Experimental history for models without gradients and with capsule self-contact disabled,
        in [bend1, bend2, twist] order.
        Updated once at the end of each step and cleared by selected-world reset.
        The out-of-place mode instead uses ``state.vbd.cosserat_plastic``,
        ``state.vbd.cosserat_measure`` and ``state.vbd.cosserat_measure_axes``.
        """
        self.rod_plastic_measure = self._cosserat.measure
        """Accumulated norms of plastic angle increments [rad], indexed by joint."""
        self.rod_plastic_measure_axes = self._cosserat.measure_axes
        """Accumulated absolute plastic angle increments per axis [rad], indexed by joint."""
        self.rod_rotation = self._cosserat.rotation
        """Accepted Cosserat swing angles and continuous twist [rad], indexed by joint.

        Experimental branch history for the native forward path. Out-of-place
        and explicit native-contact models use ``state.vbd.cosserat_rotation``.
        Components are [bend1, bend2, twist]. Only twist retains full turns.
        Preserve this history when restoring a trajectory across pi.
        """
        self.rod_dahl_stress = self._cosserat.dahl_stress
        """Experimental committed Dahl moments [N m], ordered [bend1, bend2, twist].

        The native forward path owns this history. Out-of-place and explicit
        native-contact models use ``state.vbd.cosserat_dahl_stress`` instead.
        """
        self.rod_dahl_increment = self._cosserat.dahl_increment
        """Experimental previous angular increments [rad] for Dahl reversal memory."""
        if self._has_cosserat:
            self._refresh_structural_k()

        self._cosserat_differentiable = None
        if cosserat_static_friction and not cosserat_self_contact:
            raise ValueError("cosserat_static_friction requires cosserat_self_contact=True.")
        if cosserat_self_contact and not self._has_cosserat:
            raise ValueError("cosserat_self_contact requires a Cosserat rod model.")
        gradient_mode = self.cosserat_gradient_mode
        explicit_gradients = gradient_mode in (self.CosseratGradientMode.FROZEN_CONTACT, self.CosseratGradientMode.FULL)
        if explicit_gradients and not self._has_cosserat:
            raise ValueError("Cosserat gradient modes require a Cosserat rod model.")
        if self._has_cosserat and (model.requires_grad or cosserat_self_contact or explicit_gradients):
            self._cosserat_differentiable = DifferentiableCosserat(
                self,
                self_contact=cosserat_self_contact,
                contact_capacity=rigid_body_contact_buffer_size,
                sdf_samples=cosserat_sdf_samples,
                sdf_smoothing=cosserat_sdf_smoothing,
                static_friction=cosserat_static_friction,
                friction_smoothing=cosserat_friction_smoothing,
                friction_anchor_memory=cosserat_friction_anchor_memory,
            )
        self._cosserat_native = None
        if self.cosserat_contact_mode == self.CosseratContactMode.NEWTON:
            if not self._has_cosserat or not self._integrates_rigid_bodies:
                raise ValueError("Native Cosserat contact mode requires a Cosserat rod model integrated by VBD.")
            self._cosserat_native = NativeCosseratContact(self)

        self._has_joint_mimics = self._integrates_rigid_bodies and has_supported_joint_mimics(model, "SolverVBD")
        self._mimic_body_deltas = None
        if self._has_joint_mimics:
            self._mimic_body_deltas = wp.zeros_like(model.body_qd)

        # Initialize rigid penetration-free (DAT) truncation state
        self._init_rigid_penetration_free(model, rigid_soft_dat_use_interval_arithmetic)

        # Controls whether the next step() refreshes contact state derived from
        # the Contacts buffer or reuses the current rigid/body-particle contact state.
        # Defaults to True and is reset to True when consumed by step().
        self._update_rigid_history = True

    @property
    def cosserat_contact_mode(self) -> CosseratContactMode:
        """Experimental, immutable contact backend selected at construction."""
        return self._cosserat_contact_mode

    @property
    def cosserat_gradient_mode(self) -> CosseratGradientMode:
        """Experimental, immutable differentiation policy selected at construction."""
        return self._cosserat_gradient_mode

    @property
    def cosserat_plasticity(self) -> bool:
        """Whether experimental plastic flow has any selected material axes (immutable)."""
        mode = self.cosserat_plasticity_mode
        axes = self.CosseratStiffness.BEND
        if mode == self.CosseratPlasticityMode.BEND_TWIST:
            axes |= self.CosseratStiffness.TWIST
        return mode != self.CosseratPlasticityMode.OFF and bool(self.cosserat_stiffness & axes)

    @property
    def cosserat_plasticity_mode(self) -> CosseratPlasticityMode:
        """Experimental, immutable choice of plastic-flow axes."""
        return self._cosserat_plasticity_mode

    @property
    def cosserat_stiffness(self) -> CosseratStiffness:
        """Experimental, immutable selection of material stiffness/damping groups."""
        return self._cosserat_stiffness

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        self._apply_module_options()
        if flags & (ModelFlags.JOINT_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES):
            material = rod_cosserat.make_material(
                self.model,
                integrates_bodies=self._integrates_rigid_bodies,
                linear_mask=self._cosserat_linear_mask,
                angular_mask=self._cosserat_angular_mask,
                bend_only=self.cosserat_plasticity_mode == self.CosseratPlasticityMode.BEND,
            )
            if not np.array_equal(material.enabled.numpy(), self._cosserat.enabled.numpy()):
                raise ValueError("Changing vbd:cosserat_enabled requires constructing a new SolverVBD.")
            if self._has_cosserat:
                # Keep array identities and history stable for captured forward graphs.
                for name, _dtype, _default in rod_cosserat._ATTRIBUTES[1:]:
                    wp.copy(getattr(self._cosserat, name), getattr(material, name))
                for name in ("dahl_eps_max", "dahl_tau"):
                    wp.copy(getattr(self._cosserat, name), getattr(material, name))
                self._cosserat.dahl_enabled = material.dahl_enabled
                self._refresh_dahl_parameters()
        refresh_structural_k = (
            bool(flags & (ModelFlags.JOINT_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES))
            and self._integrates_rigid_bodies
            and self.model.joint_count > 0
        )
        if flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES):
            self._refresh_kinematic_state()
        if flags & ModelFlags.JOINT_DOF_PROPERTIES and self._integrates_rigid_bodies and self.model.joint_count > 0:
            if self.rigid_compliant_alm:
                self._validate_compliant_joint_dof_materials()
            # Must run before _refresh_structural_k() below: that summary reads
            # joint_material_k as an input, so a stale material_k here would
            # produce a stale body_structural_k that is harder to spot.
            self._refresh_joint_material_params()
        if refresh_structural_k:
            self._refresh_structural_k()
        if flags & (ModelFlags.JOINT_PROPERTIES | ModelFlags.BODY_PROPERTIES):
            self._refresh_rod_rest_bend_twist_cache()

    def _refresh_dahl_parameters(self) -> None:
        """Route each joint through exactly one Dahl constitutive implementation."""
        namespace = self.model.vbd
        if self.joint_dahl_eps_max is namespace.dahl_eps_max:
            self.joint_dahl_eps_max = wp.empty_like(namespace.dahl_eps_max)
            self.joint_dahl_tau = wp.empty_like(namespace.dahl_tau)
        der = ~self._cosserat.enabled.numpy()
        eps = np.where(der, namespace.dahl_eps_max.numpy(), 0.0)
        tau = np.where(der, namespace.dahl_tau.numpy(), 0.0)
        self.joint_dahl_eps_max.assign(eps)
        self.joint_dahl_tau.assign(tau)
        self.enable_dahl_friction = bool(np.any((eps > 0.0) & (tau > 0.0)))

    def _refresh_structural_k(self) -> None:
        """Refresh the structural summary in place, without reallocating it.

        Depends on joint-enable flags and on rod stretch/shear ``joint_material_k``, so it is
        rerun for both ``JOINT_PROPERTIES`` and ``JOINT_DOF_PROPERTIES``.
        """
        self.body_structural_k.zero_()
        if self.model.joint_count == 0:
            return
        enabled = self.model.joint_enabled
        if getattr(self, "_has_cosserat", False):
            wp.launch(
                rod_cosserat.filter_constraint_enabled,
                dim=self.model.joint_count,
                inputs=[enabled, self._cosserat, self._joint_constraint_enabled],
                device=self.device,
            )
            enabled = self._joint_constraint_enabled
        wp.launch(
            kernel=refresh_body_structural_k,
            dim=self.model.joint_count,
            inputs=[
                self.model.joint_type,
                enabled,
                self.model.joint_parent,
                self.model.joint_child,
                self.joint_constraint_start,
                self.joint_constraint_dim,
                self.joint_material_k,
            ],
            outputs=[self.body_structural_k],
            device=self.device,
        )
        if getattr(self, "_has_cosserat", False):
            wp.launch(
                rod_cosserat.refresh_structural_stiffness,
                dim=self.model.joint_count,
                inputs=[
                    self.model.joint_enabled,
                    self.model.joint_parent,
                    self.model.joint_child,
                    self._cosserat,
                ],
                outputs=[self.body_structural_k],
                device=self.device,
            )

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register SolverVBD custom Model attributes.

        Currently registers:
          - ``vbd:joint_is_hard`` for per-joint hard/soft constraint mode (non-rod joints)
          - ``vbd:dahl_eps_max`` and ``vbd:dahl_tau`` for optional rod angular Dahl friction
          - ``vbd:cosserat_*`` for experimental six-coefficient Cosserat rods and angular plasticity

        Attributes are declared in the ``vbd`` namespace. The existing Dahl and
        hard/soft attributes can be authored in USD as ``newton:vbd:<attr>``.
        Experimental Cosserat material authoring currently targets Python
        builders and models; it has no dedicated USD schema or importer contract.

        Dahl rod friction is enabled per joint only where both
        ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau`` are authored
        positive; the attributes default to zero.

        Experimental Cosserat mode is selected per ROD joint by ``cosserat_enabled``
        (default False). It uses separated swing/twist strain and direct
        material forces, independently of joint ALM/penalty settings. It supports
        differentiable simulation, optionally with capsule/SDF barrier contact.
        That mode requires all joints to be Cosserat rods and no particles or
        native contacts; history belongs to State. Dahl angular friction uses
        the same dahl_eps_max and dahl_tau attributes on Cosserat joints.
        External rigid integration is unsupported. Configure the mode before constructing the solver.

        ``cosserat_linear_stiffness`` [N/m] and ``cosserat_linear_damping`` [N s/m]
        are vec3 values ordered [stretch, shear1, shear2]. Angular counterparts
        [N m/rad, N m s/rad] use [bend1, bend2, twist]. Each coefficient defaults
        to -1, inheriting the corresponding upstream ROD coefficient; zero disables
        that coefficient. ``cosserat_yield_angles`` [rad] defaults to (0, 0, 0):
        positive components enable plasticity, so torsional plasticity is off by
        default. ``cosserat_hardening`` is a vec3 of directional slopes and
        ``cosserat_hardening_iso`` is an optional common slope (both dimensionless,
        default zero). ``cosserat_flow`` is the return fraction in [0, 1], default 1.
        After editing material attributes, notify ``JOINT_DOF_PROPERTIES``.
        In differentiable mode material arrays are read directly at every step;
        update them before recording a rollout and do not mutate them until backward.

        Args:
            builder: Model builder to register attributes on.
        """
        rod_cosserat.register_attributes(builder)
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_eps_max",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="dahl_tau",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="vbd",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_is_hard",
                frequency=Model.AttributeFrequency.JOINT,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=1,
                namespace="vbd",
            )
        )

    def set_joint_constraint_mode(self, joint_index: int, hard: bool, slot: int | None = None):
        """Set legacy hard/soft mode for a joint's structural slots at runtime.

        .. deprecated:: 1.6
            Per-slot joint hard/soft mode is deprecated. Under compliant ALM (the
            future default) all structural slots use the unified scheme, so this
            has no solver-mode effect; it will be removed with the legacy path.

        Non-rod structural slots are LINEAR (slot 0) and ANGULAR (slot 1).
        Builder-created rod joints expose STRETCH (slot 0), SHEAR
        (slot 1), BEND (slot 2), and TWIST (slot 3). Other drive/limit slots
        are always soft and cannot be set to hard.

        By default, rod stretch, shear, bend, and twist slots are soft, while
        non-rod structural slots are hard.

        For non-rod joints, hard/soft mode can also be authored per joint at
        build time via the ``vbd:joint_is_hard`` custom attribute, avoiding a
        runtime :meth:`set_joint_constraint_mode` call::

            SolverVBD.register_custom_attributes(builder)  # before adding joints
            builder.add_joint_fixed(..., custom_attributes={"vbd:joint_is_hard": 0})
            model = builder.finalize()
            solver = SolverVBD(model, rigid_compliant_alm=False)

        Args:
            joint_index: Index of the joint to modify.
            hard: In legacy mode, True selects hard AL mode and False selects
                soft penalty mode. Has no solver-mode effect under compliant ALM.
            slot: Specific slot index to set. If None, sets all structural slots.
                Use JointSlot.LINEAR / JointSlot.ANGULAR for non-rod joints,
                or JointSlot.STRETCH / JointSlot.SHEAR / JointSlot.BEND /
                JointSlot.TWIST for rod joints.

        Raises:
            ValueError: If the joint index is out of range or the slot is not a
                structural slot for this joint.
        """
        if not self._joint_mode_deprecation_warned:
            warnings.warn(
                "SolverVBD.set_joint_constraint_mode (per-slot joint hard/soft mode) is deprecated as of "
                "Newton 1.6 and will be removed with the legacy path. Under compliant ALM it has no "
                "solver-mode effect; legacy AVBD still honors it during the migration window.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._joint_mode_deprecation_warned = True
        n_j = self.model.joint_count
        if joint_index < 0 or joint_index >= n_j:
            raise ValueError(f"joint_index={joint_index} out of range [0, {n_j}).")
        if self._has_cosserat and self._cosserat.enabled.numpy()[joint_index]:
            raise ValueError("Cosserat rods use direct material forces; joint hard/soft slots do not apply.")

        with wp.ScopedDevice("cpu"):
            c_start_np = self._to_numpy(self.joint_constraint_start, dtype=np.int32)
            c_dim_np = self._to_numpy(self.joint_constraint_dim, dtype=np.int32)
            is_hard_np = self._to_numpy(self.joint_is_hard, dtype=np.int32)
            joint_type_np = self._to_numpy(self.model.joint_type, dtype=np.int32)

            c0 = int(c_start_np[joint_index])
            cdim = int(c_dim_np[joint_index])
            joint_type = int(joint_type_np[joint_index])
            structural_count = cdim if joint_type == int(JointType.ROD) else min(cdim, 2)
            val = 1 if hard else 0

            if slot is not None:
                if slot < 0 or slot >= structural_count:
                    if structural_count == 0:
                        names = "no structural slots"
                    elif joint_type == int(JointType.ROD):
                        names = "STRETCH=0, SHEAR=1, BEND=2, TWIST=3"
                    elif structural_count == 1:
                        names = "LINEAR=0"
                    else:
                        names = "LINEAR=0, ANGULAR=1"
                    raise ValueError(
                        f"Cannot set hard mode on slot={slot}: this joint has "
                        f"{structural_count} structural slot(s) ({names})."
                    )
                is_hard_np[c0 + slot] = val
            else:
                for s in range(structural_count):
                    is_hard_np[c0 + s] = val

            # Mutate in place: a rebuilt wp.array would orphan pointers captured
            # in existing CUDA graphs, silently ignoring the mode change on replay.
            self.joint_is_hard.assign(is_hard_np)

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        kinematic_targets: wp.array[wp.transform] | None = None,
        cosserat_contact_wrenches: wp.array[wp.spatial_vector] | None = None,
    ) -> None:
        """Execute one simulation timestep using VBD (particles) and AVBD (rigid bodies).

        The solver follows a 3-phase structure:
        1. Initialize: Forward integrate particles and rigid bodies, detect collisions, initialize contact state
        2. Iterate: Interleave particle and rigid-body VBD iterations
        3. Finalize: Update velocities and persistent state (Dahl friction)

        Experimental differentiable Cosserat models use out-of-place color
        iterations and State-owned plastic history. Pass distinct states for
        every taped step. This mode accepts no contacts or Control; prescribe
        world-frame wrenches through ``state_in.body_f``. Kinematic poses pass
        through unchanged unless ``kinematic_targets`` is supplied. Contact
        limits the realized tool motion together with the rods. Only body poses, velocities and Cosserat history
        are written to state_out; forces are supplied separately for each step.
        CUDA capture defers device-value checks. Warm up contact with an eager
        step, then call :meth:`check_cosserat_status` after a batch of graph launches,
        before consuming their outputs.

        Explicit native Cosserat contact mode preserves the input State in a
        reusable forward workspace and writes plastic history to the output
        State. Its owned collision pipeline runs before and after prediction.
        Kinematic targets are prescribed after prediction, before the second
        collision query. Native reactions are evaluated before advancing the
        previous-pose history. This mode requires distinct states, supports no
        differentiation, and permits contact penetration.

        To control rigid body substepping behavior, call set_rigid_history_update().
        When True (default), the step rebuilds rigid contact lists, re-initializes
        rigid contact state (penalty_k, lambda, C0), and restores from history if enabled.
        When False, reuses previous rigid contact state. The flag is reset to True when consumed.

        Args:
            state_in: Input state.
            state_out: Output state.
            control: Control inputs.
            contacts: Contact data produced by :meth:`~newton.CollisionPipeline.collide` (rigid-rigid and
                rigid-particle contacts), allocated with :meth:`~newton.CollisionPipeline.contacts`.
                If None, rigid contact handling is skipped. Note that particle self-contact (if enabled) does not
                depend on this argument.
            dt: Time step size.
            kinematic_targets: Experimental Cosserat-only target world poses, shape
                (body_count,), translations [m] and XYZW quaternions (normalized internally).
                Only bodies flagged KINEMATIC read their entries. With contact, targets
                may be truncated; state_out contains the realized poses and velocities.
                Keep inputs unchanged until backward. Use world-local tools in batched worlds.
            cosserat_contact_wrenches: Experimental optional output, shape (body_count,),
                for Cosserat contact mode. Overwritten with world-frame contact forces [N]
                and torques [N m] about each body's COM, including reactions on kinematic
                tools. Evaluated at the final poses before the friction anchor return.
                World-owned shapes (body=-1) have no output entry. Includes neither rod
        elasticity nor gravity. Use a distinct array per taped
                step, with requires_grad=True to differentiate reactions. Finite solver
                residuals mean these are not exact net momentum changes divided by dt.

        Raises:
            RuntimeError: If required rigid contact-matching data is unavailable, or contact-history storage would
                need to be allocated or grown during graph capture.
        """
        if self._has_cosserat and self.cosserat_gradient_mode == self.CosseratGradientMode.OFF:
            if wp._src.context.runtime.tape is not None:
                raise ValueError("cosserat_gradient_mode='off' cannot record a step; use 'full' or 'frozen-contact'.")
        if self._cosserat_differentiable is not None:
            self._cosserat_differentiable.step(
                state_in,
                state_out,
                control,
                contacts,
                dt,
                kinematic_targets=kinematic_targets,
                cosserat_contact_wrenches=cosserat_contact_wrenches,
            )
            return

        native = self._cosserat_native
        if native is not None:
            if not np.isfinite(dt) or dt <= 0 or self.iterations < 1:
                raise ValueError("Native Cosserat contact requires positive finite dt and iterations.")
            state_in = native.stage(state_in, state_out, kinematic_targets, cosserat_contact_wrenches)
        elif kinematic_targets is not None:
            raise ValueError("kinematic_targets requires the out-of-place Cosserat mode.")
        if native is None and cosserat_contact_wrenches is not None:
            raise ValueError("cosserat_contact_wrenches requires Cosserat contact mode.")

        self._apply_module_options()
        update_rigid = self._update_rigid_history
        self._update_rigid_history = True

        _Frequency = SolverBase.CollisionFrequencyType
        self._self_contact_mode_this_step, self._self_contact_freq_this_step = self._resolve_self_contact_schedule()
        self._rigid_mode_this_step = _Frequency.NONE
        self._rigid_freq_this_step = 1
        if self.collision_pipeline is not None:
            contacts = self._resolve_step_contacts(contacts)
            rigid_slot = SolverBase.CollisionSlot.RIGID
            self._rigid_mode_this_step = self._resolved_collision_frequency_type(rigid_slot)
            self._rigid_freq_this_step = self._collision_frequency[rigid_slot]

        self._validate_dat_collision_schedules()

        if self._pre_initialization_detection(state_in, dt):
            update_rigid = True

        if control is None:
            control = self.model.control(clone_variables=False)

        self._initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid)
        self._initialize_particles(state_in, state_out, contacts, dt)
        if native is not None:
            native.save_prediction(state_in)
            native.apply_targets(kinematic_targets, state_in)

        rigid_due, soft_due = self._collision_detection_due((_Frequency.PRE_POST_INIT,))
        self._mid_step_detection(
            state_in,
            state_out,
            contacts,
            dt,
            rigid_due=rigid_due,
            soft_due=soft_due,
            preserve_history=native is not None and self.rigid_contact_history,
        )

        for iter_num in range(self.iterations):
            rigid_due = self.collision_pipeline is not None and self._rigid_collision_is_due(iter_num)
            soft_due = self.particle_enable_self_contact and self._self_contact_is_due(iter_num)
            self._mid_step_detection(
                state_in, state_out, contacts, dt, rigid_due=rigid_due, soft_due=soft_due, preserve_history=True
            )
            self._solve_rigid_body_iteration(state_in, state_out, control, contacts, dt)
            self._solve_particle_iteration(state_in, state_out, contacts, dt)

        # Snapshot solved rigid contact state for next-frame warm-start.
        self._snapshot_rigid_contact_history(contacts)
        if native is not None:
            native.collect_wrenches(state_in, contacts, dt, cosserat_contact_wrenches)
        self._finalize_rigid_bodies(state_in, state_out, dt)
        self._finalize_particles(state_out, dt)
        if native is not None:
            native.finish(state_out)
        if self._has_cosserat and not self.device.is_capturing:
            self._check_cosserat_rotation()

    def _refresh_rigid_contact_state(self, contacts, refresh, *, restore_history=False):
        super()._refresh_rigid_contact_state(contacts, refresh, restore_history=restore_history)
        if (
            getattr(self, "_cosserat_native", None) is not None
            and self.rigid_contact_history
            and refresh
            and contacts is not None
            and contacts.rigid_contact_max > 0
            and contacts.contact_matching_mode == "sticky"
        ):
            wp.launch(
                restore_tangent_multiplier,
                contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_match_index,
                    contacts.rigid_contact_normal,
                    self._prev_contact_normal,
                    self._prev_contact_lambda,
                    self.body_body_contact_material_mu,
                ],
                outputs=[self.body_body_contact_lambda],
                device=self.device,
            )

    def _step_body_body_contact_frame(self, contacts, body_q, dt, lambda_retention, penalty_decay):
        super()._step_body_body_contact_frame(contacts, body_q, dt, lambda_retention, penalty_decay)
        if (
            getattr(self, "_cosserat_native", None) is not None
            and self.rigid_contact_history
            and contacts.rigid_contact_max > 0
        ):
            wp.launch(
                incremental_contact_residual,
                contacts.rigid_contact_max,
                inputs=[contacts.rigid_contact_count, contacts.rigid_contact_normal],
                outputs=[self.body_body_contact_C0],
                device=self.device,
            )

    def _check_cosserat_rotation(self) -> None:
        """Consume angular-chart errors latched by material evaluation and update."""
        if not self._cosserat.angular_enabled:
            return
        error = int(self._cosserat.error.numpy()[0])
        self._cosserat.error.zero_()
        if error:
            raise ValueError(
                "Cosserat bending reaches or crosses an antiparallel material-axis configuration. "
                "Refine the cable into shorter segments; reduce the timestep for unresolved motion. "
                "Discard outputs and restore the pre-step state and material history."
            )

    def check_cosserat_status(self) -> None:
        """Check and clear errors deferred by captured Cosserat steps.

        .. experimental::
            Call outside CUDA capture after a graph launch or batch of launches
            containing Cosserat :meth:`step` calls, before consuming outputs. Warm up contact with an eager step
            before capture. Invalid target poses, contact overflow and initial
            penetration and antiparallel bending are latched across the entire batch. Checking
            raises the same exceptions as eager execution and clears the flags.

        This synchronizes the device. Eager steps check their errors directly.
        All Cosserat modes check antiparallel bending errors. Native contact
        also checks kinematic targets; collision/contact errors follow the native VBD pipeline.
        """
        if not self._has_cosserat:
            raise ValueError("check_cosserat_status requires Cosserat mode.")
        if self.device.is_capturing:
            raise RuntimeError("check_cosserat_status must run outside CUDA capture.")
        # Consume every flag even when an earlier checker raises.
        try:
            self._check_cosserat_rotation()
        finally:
            if self._cosserat_native is not None:
                self._cosserat_native.check_status()
            elif self._cosserat_differentiable is not None:
                differentiable = self._cosserat_differentiable
                try:
                    differentiable.check_targets()
                finally:
                    if differentiable.contact is not None:
                        differentiable.contact.check_status()

    def rollout(
        self,
        state_in: State,
        state_out: State,
        *,
        steps: int,
        dt: float,
        checkpoint_interval: int = 32,
        body_forces: wp.array2d[wp.spatial_vector] | None = None,
        kinematic_targets: wp.array2d[wp.transform] | None = None,
        tape: wp.Tape | None = None,
    ) -> None:
        """Advance differentiable Cosserat rods with segmented recomputation.

        .. experimental::
            This method supports only the differentiable Cosserat mode in eager
            execution. Call outside a Tape context, passing an optional Tape to
            record the backward callback. Then record the loss on that same Tape.

        All evolving arrays, including plastic and optional static-friction history,
        cross checkpoint boundaries. Parameters, prescribed forces and targets must
        remain unchanged until backward completes. Without a tape this computes only
        the forward rollout.

        Args:
            state_in: Initial poses, velocities, plastic and enabled contact history;
                existing array values remain unchanged.
            state_out: Distinct destination state. Requires gradients when recording.
            steps: Number of physical substeps.
            dt: Substep duration [s].
            checkpoint_interval: Number of steps to replay together during backward.
            body_forces: Optional spatial wrenches [N, N m], shape (steps, body_count).
                Uses state_in.body_f at every substep if omitted.
            kinematic_targets: Optional experimental target world poses at each substep's
                end, shape (steps, body_count), translations [m] and XYZW quaternions.
                Uses the same contact-limited semantics as :meth:`step`; omitting targets
                holds kinematic bodies at their input poses. Gradients accumulate into this
                array during replay. Dynamic-body entries are ignored.
            tape: Inactive Warp tape to receive a custom backward callback.
        """
        if self._cosserat_differentiable is None:
            raise ValueError("rollout requires Cosserat mode with requires_grad=True or cosserat_self_contact=True.")
        self._cosserat_differentiable.rollout(
            state_in,
            state_out,
            steps=steps,
            dt=dt,
            checkpoint_interval=checkpoint_interval,
            body_forces=body_forces,
            kinematic_targets=kinematic_targets,
            tape=tape,
        )

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset rigid solver history and optional body and particle state for selected worlds.

        Body fields selected by *flags* are copied from the model defaults.
        Joint penalty is restored to its minimum; joint C0 and AVBD dual history
        is zeroed immediately. Pose and enabled-rod friction history (curvature,
        stress, and increment) are rebaselined together from the next :meth:`step`
        input pose, after any intervening state edits or forward kinematics.
        REVOLUTE and one-axis-D6 winding re-anchors to the pose-equivalent angle
        nearest the authored rest coordinate; a pose alone cannot restore an
        independently intended multi-turn coordinate.
        Selected-world contact warm-start is cold-started when fresh rigid contacts
        are next processed. Internal rigid history is reset regardless of *flags*.
        Cosserat plastic angles and hardening measures are cleared immediately
        in the selected worlds, including when *flags* is zero.
        When an external solver integrates the bodies, reset performs no rigid
        mutation; ``state`` and ``world_mask`` validation and particle reset still
        apply, but body State arrays are not accessed or validated.

        ``BODY_Q`` / ``BODY_QD`` copy ``model.body_q`` / ``model.body_qd`` into
        *state*; they do not restore a previously supplied state. A requested field
        is skipped if its *state* array is ``None``. If your initial pose differs
        from the model defaults, pass ``flags=0`` and author the pose any time
        before the next step; reset then preserves it and only clears VBD history.
        ``JOINT_Q`` / ``JOINT_QD`` are ignored (VBD uses maximal ``body_q`` /
        ``body_qd``); to reset from joint coordinates, run :func:`~newton.eval_fk`
        after reset so the resulting ``body_q`` supersedes reset's model copy.

        Cosserat plastic history and enabled static-friction anchors/multipliers
        are cleared in the selected worlds regardless of *flags*. Static-friction
        buffers are allocated on a fresh state, allowing subsequent ``state.assign``
        to copy a warm state's complete history.

        ``PARTICLE_Q`` / ``PARTICLE_QD`` likewise copy ``model.particle_q`` /
        ``model.particle_qd`` into *state* for particles in the selected worlds,
        using the same masking as the body fields (``world_mask=None`` also
        restores global ``world == -1`` particles; an explicit mask restores
        globals only through its final entry). One path covers both cloth and
        volumetric (tet) soft bodies, and it runs even when an external solver
        integrates the bodies or the model has none. A requested particle field is
        skipped if its *state* array is ``None``. Particle and body-particle solver
        history is intentionally left untouched: ``particle_q_prev`` is rebaselined
        from the incoming state at the start of the next :meth:`step`, self-contact
        and body-particle contacts rebuild per step, and tet/cloth elasticity is
        stateless, so no particle history cold-start is required. Reset does not
        refresh the particle self-contact BVH; the next :meth:`step` refits it from
        the incoming positions. After a large reset displacement, call
        :meth:`rebuild_bvh` to restore acceleration-structure quality. Both reset
        and :meth:`rebuild_bvh` are graph-capturable, so either may run inside a
        captured episode-reset graph.

        Reset does not run collision detection, and :meth:`step` consumes the
        supplied contacts rather than rerunning
        :meth:`~newton.CollisionPipeline.collide`. After moving bodies or
        particles, regenerate contacts so stale soft contacts are not reused, and
        let the next :meth:`step` refresh rigid contact state. The next
        rigid :meth:`step` consumes the pose and rod rebaseline even when
        ``contacts=None``, so author the final pose (or run :func:`~newton.eval_fk`)
        before stepping; contact invalidation instead waits for a fresh refresh.
        VBD cold-starts its numeric contact state for reset-selected worlds.
        Frame-to-frame correspondence and sticky contact geometry remain owned by
        :class:`~newton.CollisionPipeline`; after a discontinuous episode reset,
        call :meth:`~newton.CollisionPipeline.reset_contact_matching` with the
        same world mask to discard that history. Reset does not change
        ``set_rigid_history_update()``; leave rigid history refresh enabled for the
        next contact-bearing step. Reusing contacts
        (``set_rigid_history_update(False)``) is unsupported only while contact
        invalidation is still pending.

        Args:
            state: The simulation state to reset (modified in place).
            world_mask: One-dimensional Warp boolean mask on the solver device.
                Shape ``(world_count + 1,)``, with the final entry selecting
                entities in global world ``-1``. ``None`` selects all local and
                global entities.
            flags: :class:`~newton.StateFlags` (or ``int``) selecting which body
                and particle fields to copy from the model defaults. VBD honors
                :attr:`~newton.StateFlags.BODY_Q`,
                :attr:`~newton.StateFlags.BODY_QD`,
                :attr:`~newton.StateFlags.PARTICLE_Q`, and
                :attr:`~newton.StateFlags.PARTICLE_QD`; ``None`` requests all flags.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        model = self.model
        world_mask = self._normalize_reset_world_mask(world_mask)

        flags_value = int(StateFlags.ALL if flags is None else flags)

        # Only requested BODY flags reach the launch as actionable arrays; everything
        # else stays None so an unrequested (possibly wrong-device) State array never
        # binds, and a supplied array is itself the kernel's reset signal.
        body_q = None
        body_qd = None
        if self._integrates_rigid_bodies:
            if flags_value & int(StateFlags.BODY_Q) and state.body_q is not None:
                if state.body_q.device != self.device:
                    raise ValueError(
                        f"state.body_q is on device {state.body_q.device}, expected solver device {self.device}."
                    )
                body_q = state.body_q
            if flags_value & int(StateFlags.BODY_QD) and state.body_qd is not None:
                if state.body_qd.device != self.device:
                    raise ValueError(
                        f"state.body_qd is on device {state.body_qd.device}, expected solver device {self.device}."
                    )
                body_qd = state.body_qd

        # Particle state reset mirrors the rigid path: only a requested, on-device
        # State array binds, and a bound array is itself the kernel's per-field
        # reset signal. This runs before the rigid early-return so particle-only
        # models and external-rigid coupling still restore deformables.
        if model.particle_count > 0:
            particle_q = None
            particle_qd = None
            if flags_value & int(StateFlags.PARTICLE_Q) and state.particle_q is not None:
                if state.particle_q.device != self.device:
                    raise ValueError(
                        f"state.particle_q is on device {state.particle_q.device}, "
                        f"expected solver device {self.device}."
                    )
                particle_q = state.particle_q
            if flags_value & int(StateFlags.PARTICLE_QD) and state.particle_qd is not None:
                if state.particle_qd.device != self.device:
                    raise ValueError(
                        f"state.particle_qd is on device {state.particle_qd.device}, "
                        f"expected solver device {self.device}."
                    )
                particle_qd = state.particle_qd
            if particle_q is not None or particle_qd is not None:
                wp.launch(
                    kernel=reset_particle_state,
                    dim=model.particle_count,
                    inputs=[
                        world_mask,
                        world_mask is None,
                        model.world_count,
                        model.particle_world,
                        model.particle_q,
                        model.particle_qd,
                    ],
                    outputs=[particle_q, particle_qd],
                    device=self.device,
                )

        if not self._integrates_rigid_bodies:
            return

        # Entity-parallel launch over the widest lane: world slots (+1 global),
        # joints, and bodies (bodies only when copying model-default body state).
        reset_dim = max(
            model.world_count + 1,
            model.joint_count,
            model.body_count if (body_q is not None or body_qd is not None) else 0,
        )
        wp.launch(
            kernel=reset_rigid_state,
            dim=reset_dim,
            inputs=[
                world_mask,
                world_mask is None,
                model.world_count,
                model.body_world,
                model.joint_world,
                self.joint_constraint_start,
                self.joint_constraint_dim,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.body_q,
                model.body_qd,
                self.joint_penalty_k_min,
            ],
            outputs=[
                body_q,
                body_qd,
                self.joint_penalty_k,
                self.joint_C0_lin,
                self.joint_C0_ang,
                self.joint_lambda_lin,
                self.joint_lambda_ang,
                self.joint_drive_lambda,
                self.joint_limit_lambda,
                self._rigid_pose_rebaseline_mask,
                self._contact_history_reset_mask,
                self._contact_history_reset_pending,
            ],
            device=self.device,
        )

        if self._has_cosserat:
            material = self._cosserat
            if self._cosserat_differentiable is not None:
                material = self._cosserat_differentiable.material(state, resolve=False)
                if self._cosserat_differentiable.friction is not None:
                    self._cosserat_differentiable.friction.reset(state, world_mask)
            elif self._cosserat_native is not None:
                material = rod_cosserat.CosseratRodMaterial()
                for name in rod_cosserat._HISTORY_FIELDS:
                    setattr(material, name, getattr(state.vbd, f"cosserat_{name}"))
            wp.launch(
                rod_cosserat.reset_material,
                dim=model.joint_count,
                inputs=[world_mask, world_mask is None, model.world_count, model.joint_world, material],
                device=self.device,
            )

    def _initialize_rigid_bodies(
        self,
        state_in: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        refresh: bool,
    ) -> None:
        """Initialize rigid body states for AVBD solver (pre-iteration phase).

        Performs forward integration and initializes contact-related AVBD state when contacts are provided.

        If contacts is None, rigid contact-related work is skipped:
        no per-body contact lists are built, and no contact state is initialized or restored.

        If control provides joint_f, per-DOF joint forces are mapped to body spatial
        wrenches and included in the forward integration (shifting the inertial target).

        The ``refresh`` input controls whether rigid contact lists and contact
        state are rebuilt. It may be promoted locally when contact state needs
        first-time allocation or resizing.

        """
        model = self.model
        rigid_capacity = contacts.rigid_contact_max if contacts is not None else 0
        # Rigid undersizing is folded into ``refresh`` here (the rigid helper
        # relies on the caller for this); particle undersizing is handled inside
        # _refresh_body_particle_contact_state, so no soft capacity is needed here.
        body_undersized = self._integrates_rigid_bodies and self.body_body_contact_penalty_k.shape[0] < rigid_capacity

        # Rigid contact history is cross-replay-persistent state: allocating it
        # during capture records a `wp.zeros` fill into the graph, which then
        # re-zeros the warm-start buffers on every replay -- silently
        # equivalent to `rigid_contact_history=False`. So this guard fires
        # unconditionally when capturing, regardless of the device's
        # allocation-during-capture support.
        if self.device.is_capturing and self._integrates_rigid_bodies and self.rigid_contact_history:
            history_capacity = 0 if self._prev_contact_lambda is None else self._prev_contact_lambda.shape[0]
            if history_capacity < rigid_capacity:
                raise RuntimeError(
                    "SolverVBD contact history must be allocated before graph capture. "
                    "Construct CollisionPipeline before SolverVBD, or run one uncaptured solver step before capture."
                )

        refresh = refresh or body_undersized

        # ---------------------------
        # Rigid-only initialization
        # ---------------------------
        if self._integrates_rigid_bodies:
            self._refresh_rigid_contact_state(contacts, refresh)

            # Per-step penalty decay, lambda retention, C0, and ALM auto-rho
            # (body_q is still collide frame here).
            if contacts is not None and contacts.rigid_contact_max > 0:
                contact_lambda_retention = _rigid_lambda_retention(
                    self.rigid_contact_alpha, self.rigid_avbd_gamma, self.rigid_compliant_alm
                )
                self._step_body_body_contact_frame(
                    contacts,
                    state_in.body_q,
                    dt,
                    contact_lambda_retention,
                    self.rigid_avbd_gamma,
                )

            # Accumulate joint_f into body wrenches (scratch buffer avoids mutating user state).
            body_f_for_integration = state_in.body_f
            if model.joint_count > 0 and control is not None and control.joint_f is not None:
                wp.copy(self._body_f_for_integration, state_in.body_f)
                body_f_for_integration = self._body_f_for_integration
                wp.launch(
                    kernel=apply_joint_forces,
                    dim=model.joint_count,
                    inputs=[
                        state_in.body_q,
                        model.body_com,
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_axis,
                        control.joint_f,
                        dt,
                    ],
                    outputs=[
                        body_f_for_integration,
                        None,  # joint_impulse: VBD does not populate body_parent_f
                    ],
                    device=self.device,
                )

            # Forward integrate rigid bodies (body_q modified in-place for dynamic bodies only).
            wp.launch(
                kernel=forward_step_rigid_bodies,
                inputs=[
                    dt,
                    model.gravity,
                    model.body_world,
                    self._rigid_pose_rebaseline_mask,
                    body_f_for_integration,
                    model.body_com,
                    model.body_inertia,
                    self.body_inv_mass_effective,
                    self.body_inv_inertia_effective,
                    state_in.body_q,  # input/output
                    state_in.body_qd,  # input/output
                ],
                outputs=[
                    self.body_q_prev,  # rebaselined for flagged worlds (first step / reset)
                    self.body_inertia_q,
                ],
                dim=model.body_count,
                device=self.device,
            )

            # Truncate the forward step against the division planes before any
            # solve iterations run on the predicted poses.
            self._rigid_penetration_free_truncation(state_in, contacts)

            if self._has_cosserat:
                wp.launch(
                    rod_cosserat.filter_constraint_enabled,
                    dim=model.joint_count,
                    inputs=[model.joint_enabled, self._cosserat, self._joint_constraint_enabled],
                    device=self.device,
                )

            if model.joint_count > 0:
                # Per-step joint setup: penalty-k decay, C0 snapshot, lambda retention,
                # and automatic per-row rho refresh for compliant ALM.
                joint_lambda_retention = _rigid_lambda_retention(
                    self.rigid_joint_alpha, self.rigid_avbd_gamma, self.rigid_compliant_alm
                )
                wp.launch(
                    kernel=step_joint_C0_lambda_rho,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_world,
                        self._joint_constraint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        state_in.body_q,
                        self.body_q_prev,
                        model.body_q,
                        self.joint_rest_angle,
                        self._rigid_pose_rebaseline_mask,
                        self.joint_constraint_start,
                        self.joint_constraint_dim,
                        self.joint_is_hard,
                        self.rigid_compliant_alm,
                        joint_lambda_retention,
                        self.rigid_avbd_gamma,
                        self.joint_penalty_k_min,
                        self.joint_material_k,
                        model.joint_target_ke,
                        model.joint_target_kd,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        model.joint_limit_ke,
                        1.0 / (dt * dt),
                        model.body_com,
                        self.body_inv_mass_effective,
                        self.body_inv_inertia_effective,
                    ],
                    outputs=[
                        self.joint_penalty_k,
                        self.joint_C0_lin,
                        self.joint_C0_ang,
                        self.joint_lambda_lin,
                        self.joint_lambda_ang,
                        self.joint_rho,
                        self.joint_drive_limit_support,
                        self.joint_drive_lambda,
                        self.joint_limit_lambda,
                        self.joint_angle_prev,
                    ],
                    device=self.device,
                )

            # Compute rod bend/twist Dahl hysteresis parameters once per timestep.
            if self.enable_dahl_friction and model.joint_count > 0:
                wp.launch(
                    kernel=compute_rod_dahl_parameters,
                    inputs=[
                        model.joint_type,
                        model.joint_enabled,
                        model.joint_world,
                        self._rigid_pose_rebaseline_mask,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        self.joint_constraint_start,
                        self.joint_penalty_k,
                        self.joint_material_k,
                        self.joint_is_hard,
                        self.rigid_compliant_alm,
                        self.joint_rod_rest_kb_local,
                        self.joint_rod_rest_twist,
                        self.body_q_prev,
                        self.joint_sigma_prev,
                        self.joint_kappa_prev,
                        self.joint_dkappa_prev,
                        self.joint_dahl_eps_max,
                        self.joint_dahl_tau,
                    ],
                    outputs=[
                        self.joint_sigma_start,
                        self.joint_C_fric,
                    ],
                    dim=model.joint_count,
                    device=self.device,
                )

            # The forward step and any enabled rod update have consumed the mask.
            self._rigid_pose_rebaseline_mask.zero_()

        self._refresh_body_particle_contact_state(contacts, refresh)

    def _solve_rigid_body_iteration(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
    ):
        """Solve one rigid-body VBD iteration (per-iteration phase).

        Accumulates contact and joint forces/hessians, solves 6x6 rigid body systems per color,
        and updates AVBD penalty parameters (dual update).
        """
        model = self.model
        # Body-particle soft contacts still need penalty updates when VBD skips rigid solves:
        # external rigid mode uses state_out.body_q, while static-shape contacts use _empty_body_q.
        skip_rigid_solve = not self._integrates_rigid_bodies
        if skip_rigid_solve:
            if model.particle_count > 0 and contacts is not None:
                body_q = state_out.body_q if self.integrate_with_external_rigid_solver else state_in.body_q
                if body_q is None:
                    body_q = self._empty_body_q

                wp.launch(
                    kernel=update_duals_body_particle_contacts,
                    dim=contacts.soft_contact_max,
                    inputs=[
                        contacts.soft_contact_count,
                        contacts.soft_contact_indices,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_normal,
                        contacts.soft_contact_barycentric,
                        state_in.particle_q,
                        model.particle_radius,
                        model.shape_body,
                        model.shape_margin,
                        body_q,
                        self.body_particle_contact_material_ke,
                        self.rigid_linear_beta,
                        self.body_particle_contact_penalty_k,  # input/output
                    ],
                    device=self.device,
                )
            return

        # Batch small scratch clears to reduce GPU launch overhead.
        # These are solver scratch terms, never positions or velocities.
        wp.launch(
            _clear_rigid_accumulators,
            dim=model.body_count,
            inputs=[
                self.body_forces,
                self.body_torques,
                self.body_hessian_ll,
                self.body_hessian_al,
                self.body_hessian_aa,
            ],
            device=self.device,
        )

        body_color_groups = model.body_color_groups

        # Gauss-Seidel-style per-color updates
        for color in range(len(body_color_groups)):
            color_group = body_color_groups[color]

            # Accumulate body-particle contact forces/hessians for bodies in this color
            if model.particle_count > 0 and contacts is not None:
                wp.launch(
                    kernel=accumulate_body_particle_contacts_per_body,
                    dim=color_group.size * _NUM_CONTACT_THREADS_PER_BODY,
                    inputs=[
                        dt,
                        color_group,
                        state_in.particle_q,
                        self.particle_q_prev,
                        model.particle_radius,
                        self.body_q_prev,
                        state_in.body_q,
                        state_in.body_qd,
                        model.body_com,
                        self.body_inv_mass_effective,
                        model.shape_body,
                        self.friction_epsilon,
                        self.rigid_soft_contact_use_log_barrier,
                        self.body_particle_contact_penalty_k,
                        self.body_particle_contact_material_ke,
                        self.body_particle_contact_material_kd,
                        self.body_particle_contact_material_mu,
                        contacts.soft_contact_count,
                        contacts.soft_contact_indices,
                        contacts.soft_contact_shape,
                        contacts.soft_contact_body_pos,
                        contacts.soft_contact_body_vel,
                        contacts.soft_contact_normal,
                        contacts.soft_contact_barycentric,
                        model.shape_margin,
                        self.body_particle_contact_buffer_pre_alloc,
                        self.body_particle_contact_counts,
                        self.body_particle_contact_indices,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            # Accumulate body-body (rigid-rigid) contact forces and Hessians on bodies (per-body, per-color)
            if contacts is not None:
                wp.launch(
                    kernel=accumulate_body_body_contacts_per_body,
                    dim=color_group.size * _NUM_CONTACT_THREADS_PER_BODY,
                    block_dim=self.rigid_body_block_dim,
                    inputs=[
                        dt,
                        color_group,
                        self.body_q_prev,
                        state_in.body_q,
                        model.body_com,
                        self.body_inv_mass_effective,
                        self.friction_epsilon,
                        self.body_body_contact_penalty_k,
                        self.body_body_contact_normal_rho,
                        self.body_body_contact_material_ke,
                        self.body_body_contact_material_kd,
                        self.body_body_contact_material_mu,
                        self.body_body_contact_tangent_rho,
                        self.body_body_contact_lambda,
                        self.body_body_contact_C0,
                        self.rigid_contact_alpha,
                        self.rigid_contact_hard,
                        self.rigid_compliant_alm,
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        contacts.rigid_contact_point0,
                        contacts.rigid_contact_point1,
                        contacts.rigid_contact_surface_velocity,
                        contacts.rigid_contact_offset0,
                        contacts.rigid_contact_offset1,
                        contacts.rigid_contact_normal,
                        contacts.rigid_contact_margin0,
                        contacts.rigid_contact_margin1,
                        model.shape_body,
                        self.body_body_contact_buffer_pre_alloc,
                        self.body_body_contact_counts,
                        self.body_body_contact_indices,
                    ],
                    outputs=[
                        self.body_forces,
                        self.body_torques,
                        self.body_hessian_ll,
                        self.body_hessian_al,
                        self.body_hessian_aa,
                    ],
                    device=self.device,
                )

            wp.launch(
                kernel=solve_rigid_body,
                inputs=[
                    dt,
                    color_group,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_q,
                    model.body_mass,
                    self.body_inv_mass_effective,
                    model.body_inertia,
                    self.body_inertia_q,
                    model.body_com,
                    self.rigid_adjacency,
                    self._cosserat,
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    self.joint_constraint_start,
                    self.joint_penalty_k,
                    self.joint_rho,
                    self.joint_material_k,
                    self.joint_penalty_kd,
                    self.joint_sigma_start,
                    self.joint_C_fric,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    control.joint_target_q,
                    control.joint_target_qd,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    model.joint_limit_ke,
                    model.joint_limit_kd,
                    self.joint_drive_limit_support,
                    self.joint_drive_lambda,
                    self.joint_limit_lambda,
                    self.joint_lambda_lin,
                    self.joint_lambda_ang,
                    self.joint_C0_lin,
                    self.joint_C0_ang,
                    self.joint_is_hard,
                    self.rigid_joint_alpha,
                    self.rigid_compliant_alm,
                    model.joint_dof_dim,
                    self.joint_rest_angle,
                    self.joint_angle_prev,
                    self.body_forces,
                    self.body_torques,
                    self.body_hessian_ll,
                    self.body_hessian_al,
                    self.body_hessian_aa,
                ],
                outputs=[
                    state_in.body_q,
                ],
                dim=color_group.size,
                block_dim=self.rigid_body_block_dim,
                device=self.device,
            )
            # Truncate this color's pose updates before the next color accumulates
            # forces against them; the last color also feeds the dual updates.
            self._rigid_penetration_free_truncation(state_in, contacts)

        if self._has_joint_mimics:
            project_joint_mimics(
                model,
                state_in.body_q,
                state_in.body_qd,
                self.body_inv_mass_effective,
                self.body_inv_inertia_effective,
                self._mimic_body_deltas,
                dt,
            )

        if contacts is not None and contacts.rigid_contact_max > 0:
            wp.launch(
                kernel=update_duals_body_body_contacts,
                dim=contacts.rigid_contact_max,
                block_dim=self.rigid_body_block_dim,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_surface_velocity,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    model.shape_body,
                    state_in.body_q,
                    self.body_q_prev,
                    dt,
                    self.body_body_contact_material_mu,
                    self.body_body_contact_C0,
                    self.rigid_contact_alpha,
                    self.rigid_contact_hard,
                    self.rigid_compliant_alm,
                    self.body_body_contact_material_ke,
                    self.body_body_contact_tangent_rho,
                    self.body_body_contact_normal_rho,
                    self.rigid_linear_beta,
                    self.body_body_contact_penalty_k,  # input/output
                    self.body_body_contact_lambda,  # input/output
                ],
                device=self.device,
            )
        if contacts is not None and model.particle_count > 0:
            wp.launch(
                kernel=update_duals_body_particle_contacts,
                dim=contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    contacts.soft_contact_normal,
                    contacts.soft_contact_barycentric,
                    state_in.particle_q,
                    model.particle_radius,
                    model.shape_body,
                    model.shape_margin,
                    state_in.body_q,
                    self.body_particle_contact_material_ke,
                    self.rigid_linear_beta,
                    self.body_particle_contact_penalty_k,  # input/output
                ],
                device=self.device,
            )

        if model.joint_count > 0:
            wp.launch(
                kernel=update_duals_joint,
                dim=model.joint_count,
                block_dim=self.rigid_body_block_dim,
                inputs=[
                    model.joint_type,
                    self._joint_constraint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    self.joint_constraint_start,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_q,
                    model.joint_dof_dim,
                    self.joint_C0_lin,
                    self.joint_C0_ang,
                    self.joint_is_hard,
                    self.rigid_joint_alpha,
                    self.joint_material_k,
                    self.joint_rho,
                    self.rigid_compliant_alm,
                    self.rigid_linear_beta,
                    self.rigid_angular_beta,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    control.joint_target_q,
                    control.joint_target_qd,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    model.joint_limit_ke,
                    model.joint_limit_kd,
                    self.joint_rest_angle,
                    self.joint_angle_prev,
                    self.joint_drive_limit_support,
                    dt,
                    self.joint_penalty_k,  # input/output
                    self.joint_lambda_lin,  # input/output
                    self.joint_lambda_ang,  # input/output
                    self.joint_drive_lambda,  # input/output
                    self.joint_limit_lambda,  # input/output
                ],
                device=self.device,
            )

    def _finalize_rigid_bodies(self, state_in: State, state_out: State, dt: float):
        """Finalize rigid body velocities and Dahl friction state after VBD iterations (post-iteration phase).

        Updates rigid body velocities using BDF1 and updates Dahl hysteresis state for rod bend/twist.
        Also transfers the final body poses from state_in to state_out.
        """
        model = self.model

        # Early exit if no rigid bodies or rigid bodies are driven by an external solver
        if not self._integrates_rigid_bodies:
            return

        if self._has_cosserat:
            wp.launch(
                update_cosserat_rod_history,
                dim=model.joint_count,
                inputs=[
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    state_in.body_q,
                    self.body_q_prev,
                    model.body_q,
                    self._cosserat,
                    self.cosserat_plasticity,
                ],
                device=self.device,
            )

        if self._cosserat_native is not None:
            self._cosserat_native.finalize_velocity(state_in, state_out, dt)
        else:
            wp.launch(
                kernel=update_body_velocity,
                inputs=[dt, state_in.body_q, model.body_com],
                outputs=[self.body_q_prev, state_out.body_qd, state_in.body_qd, state_out.body_q],
                dim=model.body_count,
                device=self.device,
            )

        if self.enable_dahl_friction and model.joint_count > 0:
            wp.launch(
                kernel=update_rod_dahl_state,
                inputs=[
                    model.joint_type,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    self.joint_constraint_start,
                    self.joint_penalty_k,
                    self.joint_material_k,
                    self.joint_is_hard,
                    self.rigid_compliant_alm,
                    self.joint_rod_rest_kb_local,
                    self.joint_rod_rest_twist,
                    state_out.body_q,
                    self.joint_dahl_eps_max,
                    self.joint_dahl_tau,
                    self.joint_sigma_prev,
                    self.joint_kappa_prev,
                    self.joint_dkappa_prev,
                ],
                dim=model.joint_count,
                device=self.device,
            )
