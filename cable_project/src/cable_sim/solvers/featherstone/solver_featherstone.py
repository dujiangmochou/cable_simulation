# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Project solver extensions built on the unmodified Newton solver."""

import warp as wp

from cable_sim.solvers.featherstone import kernels
from cable_sim.solvers.featherstone.kernels import eval_dense_gemm_batched, eval_dense_gemm_parallel
from newton._src.core.types import override
from newton._src.sim import Contacts, Control, Model, State
from newton._src.sim.joint_mimic import eval_mimic_joints, has_supported_joint_mimics
from newton._src.solvers.featherstone.kernels import (
    accumulate_free_distance_joint_f_to_body_force,
    compute_body_parent_f,
    convert_free_distance_joint_f_public_to_internal,
    convert_free_distance_joint_qd_internal_to_public,
    convert_free_distance_joint_qd_public_to_internal,
    copy_kinematic_joint_state,
    correct_free_distance_body_pose_from_world_twist,
    create_inertia_matrix_cholesky_kernel,
    create_inertia_matrix_kernel,
    eval_dense_cholesky_batched,
    eval_dense_solve_batched,
    eval_fk_with_velocity_conversion,
    eval_fk_with_velocity_conversion_from_joint_starts,
    eval_rigid_fk,
    eval_rigid_id,
    eval_rigid_jacobian,
    eval_rigid_mass,
    eval_rigid_tau,
    expand_mimic_accelerations,
    integrate_generalized_joints,
    reconstruct_free_distance_joint_q_from_body_pose,
    reduce_mimic_forces,
    reduce_mimic_inertia,
    zero_kinematic_body_forces,
    zero_kinematic_joint_qdd,
)
from newton._src.solvers.semi_implicit import kernels_contact, kernels_muscle, kernels_particle
from newton._src.solvers.semi_implicit.kernels_contact import (
    eval_body_contact,
    eval_particle_body_contact_forces,
    eval_particle_contact_forces,
)
from newton._src.solvers.semi_implicit.kernels_muscle import eval_muscle_forces
from newton._src.solvers.semi_implicit.kernels_particle import (
    eval_bending_forces,
    eval_spring_forces,
    eval_tetrahedra_forces,
    eval_triangle_forces,
)
from newton._src.solvers.solver import SolverBase
from newton.solvers import SolverFeatherstone as _NewtonSolverFeatherstone

__all__ = ["SolverFeatherstone"]


class SolverFeatherstone(_NewtonSolverFeatherstone):
    """Retain cable-specific changes and inherit unchanged Newton methods.

    The overridden methods preserve the migrated simulation equations.
    Import this class from ``cable_sim.solvers`` to use the extension.

    .. experimental::
        The project's rollout and matrix-gradient extensions may change.
    """

    def __init__(
        self,
        model: Model,
        *,
        angular_damping: float = 0.05,
        update_mass_matrix_interval: int = 1,
        friction_smoothing: float = 1.0,
        use_tile_gemm: bool = False,
        fuse_cholesky: bool = True,
        deterministic: wp.DeterministicMode | None = None,
    ):
        """
        Args:
            model: The model to be simulated.
            angular_damping: Angular damping factor. Defaults to 0.05.
            update_mass_matrix_interval: How often to update the mass matrix (every n-th call to
                :meth:`step`). Defaults to 1. States with ``requires_grad=True`` always recompute
                and retain a separate matrix for each output state, so backward uses the matrix
                belonging to that step instead of a subsequently overwritten cache.
            friction_smoothing: The delta value for the Huber norm (see :func:`warp.norm_huber() <warp._src.lang.norm_huber>`) used for the friction velocity normalization. Defaults to 1.0.
            use_tile_gemm: Whether to use operators from Warp's Tile API to solve for joint accelerations. Defaults to False.
            fuse_cholesky: Whether to fuse the Cholesky decomposition into the inertia matrix evaluation kernel when using the Tile API. Only used if `use_tile_gemm` is true. Defaults to True.
            deterministic: Opt-in determinism for this solver's atomic-emitting
                kernel modules. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode.
        """
        SolverBase.__init__(self, model)
        self._has_joint_mimics = has_supported_joint_mimics(model, "SolverFeatherstone")
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        if model.joint_count > 0:
            self._set_module_options(
                {
                    "deterministic": effective_deterministic,
                    "deterministic_max_records": 0,
                },
                module=kernels,
            )

        borrowed_modules = []
        has_shape_contacts = getattr(model, "shape_count", 0) > 0 and (model.body_count > 0 or model.particle_count > 0)
        if has_shape_contacts:
            borrowed_modules.append(kernels_contact)
        if getattr(model, "muscle_count", 0) > 0:
            borrowed_modules.append(kernels_muscle)
        if model.particle_count > 0:
            borrowed_modules.append(kernels_particle)
        borrowed_options = {"deterministic": effective_deterministic, "deterministic_max_records": 0}
        for module in borrowed_modules:
            self._set_module_options(borrowed_options, module=module)

        self.angular_damping = angular_damping
        self.update_mass_matrix_interval = update_mass_matrix_interval
        self.friction_smoothing = friction_smoothing
        self.use_tile_gemm = use_tile_gemm
        self.fuse_cholesky = fuse_cholesky

        self._step = 0
        self._mass_matrix_dirty = False

        self._update_kinematic_state()

        self._compute_articulation_indices(model)
        self._allocate_model_aux_vars(model)

        if self.use_tile_gemm:
            # create a custom kernel to evaluate the system matrix for this type
            if self.fuse_cholesky and not self._has_joint_mimics:
                self.eval_inertia_matrix_cholesky_kernel = create_inertia_matrix_cholesky_kernel(
                    int(self.joint_count), int(self.dof_count)
                )
            else:
                self.eval_inertia_matrix_kernel = create_inertia_matrix_kernel(
                    int(self.joint_count), int(self.dof_count)
                )

            # ensure matrix is reloaded since otherwise an unload can happen during graph capture
            # todo: should not be necessary?
            wp.load_module(device=wp.get_device())

    def _compute_articulation_indices(self, model):
        # calculate total size and offsets of Jacobian and mass matrices for entire system
        if model.joint_count:
            self.J_size = 0
            self.M_size = 0
            self.H_size = 0

            articulation_J_start = []
            articulation_M_start = []
            articulation_H_start = []

            articulation_M_rows = []
            articulation_H_rows = []
            articulation_J_rows = []
            articulation_J_cols = []

            articulation_dof_start = []
            articulation_coord_start = []

            articulation_start = model.articulation_start.numpy()
            articulation_end = model.articulation_end.numpy()
            joint_q_start = model.joint_q_start.numpy()
            joint_qd_start = model.joint_qd_start.numpy()

            for i in range(model.articulation_count):
                first_joint = articulation_start[i]
                last_joint = articulation_end[i]

                first_coord = joint_q_start[first_joint]

                first_dof = joint_qd_start[first_joint]
                last_dof = joint_qd_start[last_joint]

                joint_count = last_joint - first_joint
                dof_count = last_dof - first_dof

                articulation_J_start.append(self.J_size)
                articulation_M_start.append(self.M_size)
                articulation_H_start.append(self.H_size)
                articulation_dof_start.append(first_dof)
                articulation_coord_start.append(first_coord)

                # bit of data duplication here, but will leave it as such for clarity
                articulation_M_rows.append(joint_count * 6)
                articulation_H_rows.append(dof_count)
                articulation_J_rows.append(joint_count * 6)
                articulation_J_cols.append(dof_count)

                if self.use_tile_gemm:
                    # store the joint and dof count assuming all
                    # articulations have the same structure
                    self.joint_count = joint_count
                    self.dof_count = dof_count

                self.J_size += 6 * joint_count * dof_count
                self.M_size += 6 * joint_count * 6 * joint_count
                self.H_size += dof_count * dof_count

            # matrix offsets for batched gemm
            self.articulation_J_start = wp.array(articulation_J_start, dtype=wp.int32, device=model.device)
            self.articulation_M_start = wp.array(articulation_M_start, dtype=wp.int32, device=model.device)
            self.articulation_H_start = wp.array(articulation_H_start, dtype=wp.int32, device=model.device)

            self.articulation_M_rows = wp.array(articulation_M_rows, dtype=wp.int32, device=model.device)
            self.articulation_H_rows = wp.array(articulation_H_rows, dtype=wp.int32, device=model.device)
            self.articulation_J_rows = wp.array(articulation_J_rows, dtype=wp.int32, device=model.device)
            self.articulation_J_cols = wp.array(articulation_J_cols, dtype=wp.int32, device=model.device)
            self._parallel_gemm = model.device.is_cuda
            self._gemm_p_entries = max(
                (rows * cols for rows, cols in zip(articulation_M_rows, articulation_J_cols, strict=True)), default=0
            )
            self._gemm_h_entries = max((cols * cols for cols in articulation_J_cols), default=0)

            self.articulation_dof_start = wp.array(articulation_dof_start, dtype=wp.int32, device=model.device)
            self.articulation_coord_start = wp.array(articulation_coord_start, dtype=wp.int32, device=model.device)

    def _allocate_state_aux_vars(self, model, target, requires_grad):
        if requires_grad and model.joint_count:
            # Every recorded solve must retain its own inertia and factorization.
            # Solver-owned buffers are overwritten by subsequent time steps.
            for name in ("M", "J", "P", "H", "L", "H_mimic"):
                source = getattr(self, name)
                setattr(target, name, None if source is None else wp.zeros_like(source, requires_grad=True))
        # allocate auxiliary variables that vary with state
        if model.body_count:
            # joints
            # Generalized joint accelerations solved from H * qdd = tau.
            target.joint_qdd = wp.zeros_like(model.joint_qd, requires_grad=requires_grad)
            # Net generalized joint forces after targets, limits, controls, and the RNEA pass.
            target.joint_tau = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            target.joint_tau_mimic = (
                wp.zeros_like(model.joint_qd, requires_grad=requires_grad) if self._has_joint_mimics else None
            )
            if requires_grad:
                # used in the custom grad implementation of eval_dense_solve_batched
                target.joint_solve_tmp = wp.zeros_like(model.joint_qd, requires_grad=True)
            else:
                target.joint_solve_tmp = None
            # Public FREE/DISTANCE qd converted to Featherstone's internal anchor-velocity basis.
            target.joint_qd_internal_in = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Internal joint velocity result before converting FREE/DISTANCE qd back to public COM velocity.
            target.joint_qd_internal_out = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Public joint_f with FREE/DISTANCE wrenches removed; those are routed through body_f_ext.
            target.joint_f_internal = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Joint motion subspace columns expressed in the internal Featherstone solve frame.
            target.joint_S_s = wp.empty(
                (model.joint_dof_count,),
                dtype=wp.spatial_vector,
                device=model.device,
                requires_grad=requires_grad,
            )

            # derived rigid body data (maximal coordinates)
            # Previous public body poses used when step-in-place refreshes descendant FREE/DISTANCE joints.
            target._featherstone_body_q_prev = wp.empty_like(model.body_q, requires_grad=requires_grad)
            # FK body twists in the public COM/world-coordinate convention.
            target.body_qd_fk = wp.empty_like(model.body_qd, requires_grad=requires_grad)
            # Body COM poses in world coordinates for frame shifts back to public wrenches.
            target.body_q_com = wp.empty_like(model.body_q, requires_grad=requires_grad)
            # Per-body origin of the internal solve frame; floating roots use root COM to avoid large moment arms.
            target.body_solve_origin = wp.zeros(
                (model.body_count,), dtype=wp.vec3, device=model.device, requires_grad=requires_grad
            )
            # Body spatial inertia expressed about body_solve_origin with world-aligned axes.
            target.body_I_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_matrix, device=model.device, requires_grad=requires_grad
            )
            # Body spatial velocity expressed in the internal solve frame.
            target.body_v_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Body spatial acceleration/bias recurrence value expressed in the internal solve frame.
            target.body_a_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Per-body inertial bias minus gravity wrench in the internal solve frame.
            target.body_f_s = wp.zeros(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # External/contact body-force buffer. Before eval_rigid_tau it stores public
            # COM/world wrenches; eval_rigid_tau shifts articulated entries to the solve frame.
            target.body_f_ext = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Accumulated descendant-subtree wrenches during the RNEA backward pass.
            target.body_ft_s = wp.zeros(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )

            target._featherstone_augmented = True

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts,
        dt: float,
    ) -> None:
        self._apply_module_options()
        requires_grad = state_in.requires_grad
        step_in_place = state_in is state_out

        # optionally create dynamical auxiliary variables
        if requires_grad:
            state_aug = state_out
        else:
            state_aug = self

        matrices = state_aug if requires_grad else self
        model = self.model
        descendant_body_q_prev = state_in.body_q

        if not getattr(state_aug, "_featherstone_augmented", False):
            self._allocate_state_aux_vars(model, state_aug, requires_grad)
        if control is None:
            control = model.control(clone_variables=False)

        with wp.ScopedTimer("simulate", False):
            if model.joint_count:
                if self._has_joint_mimics:
                    wp.launch(
                        kernel=eval_mimic_joints,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_mimic_joint,
                            model.joint_mimic_coeffs,
                            model.joint_q_start,
                            model.joint_qd_start,
                        ],
                        outputs=[state_in.joint_q, state_in.joint_qd],
                        device=model.device,
                    )

                # Keep articulated body poses current before any body/world-frame
                # force accumulation. Generalized-coordinate callers should not
                # need an explicit pre-step eval_fk() for FREE/DISTANCE wrenches.
                wp.launch(
                    eval_rigid_fk,
                    dim=model.articulation_count,
                    inputs=[
                        model.articulation_start,
                        model.articulation_end,
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        state_in.joint_q,
                        model.joint_X_p,
                        model.joint_X_c,
                        self.body_X_com,
                        model.joint_axis,
                        model.joint_dof_dim,
                    ],
                    outputs=[state_in.body_q, state_aug.body_q_com],
                    device=model.device,
                )
                if step_in_place and self.descendant_free_distance_joint_indices is not None:
                    wp.copy(state_aug._featherstone_body_q_prev, state_in.body_q)
                    descendant_body_q_prev = state_aug._featherstone_body_q_prev

            particle_f = None
            body_f = None

            if state_in.particle_count:
                particle_f = state_in.particle_f

            if state_in.body_count:
                body_f = state_aug.body_f_ext
                wp.copy(body_f, state_in.body_f)
                if model.joint_count:
                    wp.launch(
                        accumulate_free_distance_joint_f_to_body_force,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_type,
                            model.joint_child,
                            model.joint_qd_start,
                            control.joint_f,
                        ],
                        outputs=[body_f],
                        device=model.device,
                    )

            # damped springs
            eval_spring_forces(model, state_in, particle_f)

            # triangle elastic and lift/drag forces
            eval_triangle_forces(model, state_in, control, particle_f)

            # triangle bending
            eval_bending_forces(model, state_in, particle_f)

            # tetrahedral FEM
            eval_tetrahedra_forces(model, state_in, control, particle_f)

            # particle-particle interactions
            eval_particle_contact_forces(model, state_in, particle_f)

            # particle shape contact for non-articulated models; articulated models run this after ID
            # so contacts see the freshly reconstructed public COM twist.
            if not model.joint_count:
                eval_particle_body_contact_forces(model, state_in, contacts, particle_f, body_f)

            # muscles
            if False:
                eval_muscle_forces(model, state_in, control, body_f)

            # ----------------------------
            # articulations

            if model.joint_count:
                wp.launch(
                    convert_free_distance_joint_qd_public_to_internal,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_qd_start,
                        model.joint_X_p,
                        state_in.body_q,
                        model.body_com,
                        state_in.joint_qd,
                    ],
                    outputs=[state_aug.joint_qd_internal_in],
                    device=model.device,
                )

                wp.launch(
                    convert_free_distance_joint_f_public_to_internal,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_qd_start,
                        control.joint_f,
                    ],
                    outputs=[state_aug.joint_f_internal],
                    device=model.device,
                )

                # print("body_X_sc:")
                # print(state_in.body_q.numpy())

                # Evaluate solve-frame Featherstone scratch data. Only internal spatial quantities
                # use ``body_solve_origin``; public state twists and wrenches keep their COM/world contract.
                state_aug.body_f_s.zero_()

                wp.launch(
                    eval_rigid_id,
                    dim=model.articulation_count,
                    inputs=[
                        None,  # articulation_mask: solver runs on all articulations
                        model.articulation_start,
                        model.articulation_end,
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        state_in.joint_q,
                        state_aug.joint_qd_internal_in,
                        model.joint_axis,
                        model.joint_dof_dim,
                        self.body_I_m,
                        state_in.body_q,
                        state_aug.body_q_com,
                        model.joint_X_p,
                        model.body_world,
                        model.gravity,
                    ],
                    outputs=[
                        state_aug.body_qd_fk,
                        state_aug.joint_S_s,
                        state_aug.body_solve_origin,
                        state_aug.body_I_s,
                        state_aug.body_v_s,
                        state_aug.body_f_s,
                        state_aug.body_a_s,
                    ],
                    device=model.device,
                )

                eval_particle_body_contact_forces(
                    model,
                    state_in,
                    contacts,
                    particle_f,
                    body_f,
                    body_q=state_in.body_q,
                    body_qd=state_aug.body_qd_fk,
                )

                if contacts is not None and contacts.rigid_contact_max:
                    wp.launch(
                        kernel=eval_body_contact,
                        dim=contacts.rigid_contact_max,
                        inputs=[
                            state_in.body_q,
                            state_aug.body_qd_fk,
                            model.body_com,
                            model.shape_material_ke,
                            model.shape_material_kd,
                            model.shape_material_kf,
                            model.shape_material_ka,
                            model.shape_material_mu,
                            model.shape_body,
                            contacts.rigid_contact_count,
                            contacts.rigid_contact_point0,
                            contacts.rigid_contact_point1,
                            contacts.rigid_contact_surface_velocity,
                            contacts.rigid_contact_normal,
                            contacts.rigid_contact_shape0,
                            contacts.rigid_contact_shape1,
                            contacts.rigid_contact_margin0,
                            contacts.rigid_contact_margin1,
                            contacts.rigid_contact_stiffness,
                            contacts.rigid_contact_damping,
                            contacts.rigid_contact_friction,
                            False,
                            self.friction_smoothing,
                        ],
                        outputs=[body_f],
                        device=model.device,
                    )

                if self.has_kinematic_bodies and body_f is not None:
                    wp.launch(
                        zero_kinematic_body_forces,
                        dim=model.body_count,
                        inputs=[model.body_flags],
                        outputs=[body_f],
                        device=model.device,
                    )

                # ``body_parent_f`` is populated below from the RNEA
                # backward-pass spatial forces. Zero it unconditionally so
                # bodies that are not the child of any joint (or models
                # without articulations) report a deterministic zero rather
                # than stale buffer contents.
                if state_out.body_parent_f is not None:
                    state_out.body_parent_f.zero_()

                if model.articulation_count:
                    # evaluate joint torques
                    state_aug.body_ft_s.zero_()
                    wp.launch(
                        eval_rigid_tau,
                        dim=model.articulation_count,
                        inputs=[
                            None,  # articulation_mask: solver runs on all articulations
                            model.articulation_start,
                            model.articulation_end,
                            model.joint_type,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_q_start,
                            model.joint_qd_start,
                            model.joint_target_q_start,
                            model.joint_dof_dim,
                            control.joint_target_q,
                            control.joint_target_qd,
                            state_in.joint_q,
                            state_aug.joint_qd_internal_in,
                            state_aug.joint_f_internal,
                            model.joint_target_ke,
                            model.joint_target_kd,
                            model.joint_limit_lower,
                            model.joint_limit_upper,
                            model.joint_limit_ke,
                            model.joint_limit_kd,
                            model.joint_damping,
                            state_aug.joint_S_s,
                            state_aug.body_q_com,
                            state_aug.body_solve_origin,
                            state_aug.body_f_s,
                            body_f,
                        ],
                        outputs=[
                            state_aug.body_ft_s,
                            state_aug.joint_tau,
                        ],
                        device=model.device,
                    )

                    # Optionally populate ``state_out.body_parent_f`` (incoming
                    # joint wrench per body in world frame at COM) from the
                    # RNEA backward-pass spatial forces. Only runs when the
                    # extended state attribute has been requested.
                    if state_out.body_parent_f is not None:
                        wp.launch(
                            compute_body_parent_f,
                            dim=model.body_count,
                            inputs=[
                                state_aug.body_q_com,
                                state_aug.body_solve_origin,
                                state_aug.body_f_s,
                                state_aug.body_ft_s,
                                body_f,
                            ],
                            outputs=[state_out.body_parent_f],
                            device=model.device,
                        )

                    # print("joint_tau:")
                    # print(state_aug.joint_tau.numpy())
                    # print("body_q:")
                    # print(state_in.body_q.numpy())
                    # print("body_qd:")
                    # print(state_in.body_qd.numpy())

                    if requires_grad or self._mass_matrix_dirty or self._step % self.update_mass_matrix_interval == 0:
                        # build J
                        wp.launch(
                            eval_rigid_jacobian,
                            dim=model.articulation_count,
                            inputs=[
                                model.articulation_start,
                                model.articulation_end,
                                self.articulation_J_start,
                                model.joint_ancestor,
                                model.joint_qd_start,
                                state_aug.joint_S_s,
                            ],
                            outputs=[matrices.J],
                            device=model.device,
                        )

                        # build M
                        wp.launch(
                            eval_rigid_mass,
                            dim=model.articulation_count,
                            inputs=[
                                model.articulation_start,
                                model.articulation_end,
                                self.articulation_M_start,
                                state_aug.body_I_s,
                            ],
                            outputs=[matrices.M],
                            device=model.device,
                        )

                        if self.use_tile_gemm:
                            # reshape arrays
                            M_tiled = matrices.M.reshape((-1, 6 * self.joint_count, 6 * self.joint_count))
                            J_tiled = matrices.J.reshape((-1, 6 * self.joint_count, self.dof_count))
                            R_tiled = self.joint_armature_effective.reshape((-1, self.dof_count))
                            H_tiled = matrices.H.reshape((-1, self.dof_count, self.dof_count))
                            L_tiled = matrices.L.reshape((-1, self.dof_count, self.dof_count))
                            assert H_tiled.shape == (model.articulation_count, 18, 18)
                            assert L_tiled.shape == (model.articulation_count, 18, 18)
                            assert R_tiled.shape == (model.articulation_count, 18)

                            if self.fuse_cholesky and not self._has_joint_mimics:
                                wp.launch_tiled(
                                    self.eval_inertia_matrix_cholesky_kernel,
                                    dim=model.articulation_count,
                                    inputs=[J_tiled, M_tiled, R_tiled],
                                    outputs=[H_tiled, L_tiled],
                                    device=model.device,
                                    block_dim=64,
                                )

                            else:
                                wp.launch_tiled(
                                    self.eval_inertia_matrix_kernel,
                                    dim=model.articulation_count,
                                    inputs=[J_tiled, M_tiled],
                                    outputs=[H_tiled],
                                    device=model.device,
                                    block_dim=256,
                                )

                            # import numpy as np
                            # J = J_tiled.numpy()
                            # M = M_tiled.numpy()
                            # R = R_tiled.numpy()
                            # for i in range(model.articulation_count):
                            #     r = R[i,:,0]
                            #     H = J[i].T @ M[i] @ J[i]
                            #     L = np.linalg.cholesky(H + np.diag(r))
                            #     np.testing.assert_allclose(H, H_tiled.numpy()[i], rtol=1e-2, atol=1e-2)
                            #     np.testing.assert_allclose(L, L_tiled.numpy()[i], rtol=1e-1, atol=1e-1)

                        else:
                            gemm_kernel = eval_dense_gemm_parallel if self._parallel_gemm else eval_dense_gemm_batched
                            # form P = M*J
                            wp.launch(
                                gemm_kernel,
                                dim=(model.articulation_count, self._gemm_p_entries)
                                if self._parallel_gemm
                                else model.articulation_count,
                                inputs=[
                                    self.articulation_M_rows,
                                    self.articulation_J_cols,
                                    self.articulation_J_rows,
                                    False,
                                    False,
                                    self.articulation_M_start,
                                    self.articulation_J_start,
                                    # P start is the same as J start since it has the same dims as J
                                    self.articulation_J_start,
                                    matrices.M,
                                    matrices.J,
                                ],
                                outputs=[matrices.P],
                                device=model.device,
                            )

                            # form H = J^T*P
                            wp.launch(
                                gemm_kernel,
                                dim=(model.articulation_count, self._gemm_h_entries)
                                if self._parallel_gemm
                                else model.articulation_count,
                                inputs=[
                                    self.articulation_J_cols,
                                    self.articulation_J_cols,
                                    # P rows is the same as J rows
                                    self.articulation_J_rows,
                                    True,
                                    False,
                                    self.articulation_J_start,
                                    # P start is the same as J start since it has the same dims as J
                                    self.articulation_J_start,
                                    self.articulation_H_start,
                                    matrices.J,
                                    matrices.P,
                                ],
                                outputs=[matrices.H],
                                device=model.device,
                            )

                        if not (self.use_tile_gemm and self.fuse_cholesky and not self._has_joint_mimics):
                            solve_H = matrices.H
                            solve_armature = self.joint_armature_effective
                            if self._has_joint_mimics:
                                matrices.H_mimic.zero_()
                                wp.launch(
                                    reduce_mimic_inertia,
                                    dim=model.articulation_count,
                                    inputs=[
                                        model.articulation_start,
                                        model.articulation_end,
                                        self.articulation_H_start,
                                        self.articulation_H_rows,
                                        self.articulation_dof_start,
                                        model.joint_qd_start,
                                        model.joint_mimic_joint,
                                        model.joint_mimic_coeffs,
                                        self.joint_armature_effective,
                                        matrices.H,
                                    ],
                                    outputs=[matrices.H_mimic],
                                    device=model.device,
                                )
                                solve_H = matrices.H_mimic
                                solve_armature = self.joint_armature_zero

                            # compute decomposition
                            wp.launch(
                                eval_dense_cholesky_batched,
                                dim=model.articulation_count,
                                inputs=[
                                    self.articulation_H_start,
                                    self.articulation_H_rows,
                                    self.articulation_dof_start,
                                    solve_H,
                                    solve_armature,
                                ],
                                outputs=[matrices.L],
                                device=model.device,
                            )

                        # print("joint_target:")
                        # print(control.joint_target.numpy())
                        # print("joint_tau:")
                        # print(state_aug.joint_tau.numpy())
                        # print("H:")
                        # print(matrices.H.numpy())
                        # print("L:")
                        # print(matrices.L.numpy())
                        self._mass_matrix_dirty = requires_grad

                    # solve for qdd
                    state_aug.joint_qdd.zero_()
                    solve_H = matrices.H
                    solve_tau = state_aug.joint_tau
                    if self._has_joint_mimics:
                        solve_H = matrices.H_mimic
                        state_aug.joint_tau_mimic.zero_()
                        wp.launch(
                            reduce_mimic_forces,
                            dim=model.articulation_count,
                            inputs=[
                                model.articulation_start,
                                model.articulation_end,
                                model.joint_qd_start,
                                model.joint_mimic_joint,
                                model.joint_mimic_coeffs,
                                state_aug.joint_tau,
                            ],
                            outputs=[state_aug.joint_tau_mimic],
                            device=model.device,
                        )
                        solve_tau = state_aug.joint_tau_mimic

                    wp.launch(
                        eval_dense_solve_batched,
                        dim=model.articulation_count,
                        inputs=[
                            self.articulation_H_start,
                            self.articulation_H_rows,
                            self.articulation_dof_start,
                            solve_H,
                            matrices.L,
                            solve_tau,
                        ],
                        outputs=[
                            state_aug.joint_qdd,
                            state_aug.joint_solve_tmp,
                        ],
                        device=model.device,
                    )

                    if self.has_kinematic_joints:
                        wp.launch(
                            zero_kinematic_joint_qdd,
                            dim=model.joint_count,
                            inputs=[model.joint_child, model.body_flags, model.joint_qd_start],
                            outputs=[state_aug.joint_qdd],
                            device=model.device,
                        )

                    if self._has_joint_mimics:
                        wp.launch(
                            expand_mimic_accelerations,
                            dim=model.joint_count,
                            inputs=[
                                model.joint_qd_start,
                                model.joint_mimic_joint,
                                model.joint_mimic_coeffs,
                            ],
                            outputs=[state_aug.joint_qdd],
                            device=model.device,
                        )
                    # print("joint_qdd:")
                    # print(state_aug.joint_qdd.numpy())
                    # print("\n\n")

            # -------------------------------------
            # integrate bodies

            if model.joint_count:
                wp.launch(
                    kernel=integrate_generalized_joints,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_X_c,
                        model.body_com,
                        state_in.joint_q,
                        state_aug.joint_qd_internal_in,
                        state_aug.joint_qdd,
                        dt,
                    ],
                    outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                    device=model.device,
                )

                if self.has_kinematic_joints:
                    wp.launch(
                        copy_kinematic_joint_state,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_child,
                            model.body_flags,
                            model.joint_q_start,
                            model.joint_qd_start,
                            state_in.joint_q,
                            state_aug.joint_qd_internal_in,
                        ],
                        outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                        device=model.device,
                    )

                if self._has_joint_mimics:
                    wp.launch(
                        kernel=eval_mimic_joints,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_mimic_joint,
                            model.joint_mimic_coeffs,
                            model.joint_q_start,
                            model.joint_qd_start,
                        ],
                        outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                        device=model.device,
                    )

                # Reconstruct public maximal coordinates once from the updated
                # generalized state while the solver still carries internal
                # FREE/DISTANCE speeds.
                eval_fk_with_velocity_conversion(
                    model,
                    state_out.joint_q,
                    state_aug.joint_qd_internal_out,
                    state_out,
                )

                if self.descendant_free_distance_joint_indices is not None:
                    wp.launch(
                        correct_free_distance_body_pose_from_world_twist,
                        dim=len(self.descendant_free_distance_joint_indices),
                        inputs=[
                            self.descendant_free_distance_joint_indices,
                            model.joint_child,
                            model.body_com,
                            descendant_body_q_prev,
                            state_out.body_qd,
                            state_out.body_q,
                            dt,
                        ],
                        device=model.device,
                    )

                    wp.launch(
                        reconstruct_free_distance_joint_q_from_body_pose,
                        dim=len(self.descendant_free_distance_joint_indices),
                        inputs=[
                            self.descendant_free_distance_joint_indices,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_q_start,
                            model.joint_X_p,
                            model.joint_X_c,
                            state_out.body_q,
                        ],
                        outputs=[state_out.joint_q],
                        device=model.device,
                    )

                    eval_fk_with_velocity_conversion_from_joint_starts(
                        model,
                        self.descendant_free_distance_articulation_indices,
                        self.descendant_free_distance_refresh_joint_starts,
                        state_out.joint_q,
                        state_aug.joint_qd_internal_out,
                        state_out,
                    )

                wp.launch(
                    convert_free_distance_joint_qd_internal_to_public,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_qd_start,
                        model.joint_X_p,
                        state_out.body_q,
                        model.body_com,
                        state_aug.joint_qd_internal_out,
                    ],
                    outputs=[state_out.joint_qd],
                    device=model.device,
                )

            self.integrate_particles(model, state_in, state_out, dt)

            self._step += 1
