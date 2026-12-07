# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared VBD contacts, mouse forces and per-cable sleeping for the gallery."""

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.solvers import SolverVBD


@wp.kernel
def _pick_force(
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia_inv: wp.array[wp.mat33],
    cable_mass: wp.array[float],
    picked: wp.array[int],
    local_point: wp.array[wp.vec3],
    goal: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
    target_velocity: wp.array[wp.vec3],
    controls: wp.array[float],
    max_height: wp.array[float],
    dt: float,
    forces: wp.array[wp.spatial_vector],
):
    body = picked[0]
    if body < 0:
        return
    pose = poses[body]
    rotation = wp.transform_get_rotation(pose)
    point = wp.transform_point(pose, local_point[0])
    requested = goal[0]
    requested = wp.vec3(
        wp.clamp(requested[0], -1.7, 1.7),
        wp.clamp(requested[1], -1.1, 1.1),
        wp.clamp(requested[2], 0.006, max_height[0]),
    )
    movement = requested - target[0]
    distance = wp.length(movement)
    desired_speed = wp.min(controls[2], wp.sqrt(2.0 * controls[5] * distance))
    desired_velocity = movement * (desired_speed / wp.max(distance, 1.0e-8))
    change = desired_velocity - target_velocity[0]
    change *= wp.min(1.0, controls[5] * dt / wp.max(wp.length(change), 1.0e-8))
    hand_velocity = target_velocity[0] + change
    step = hand_velocity * dt
    if wp.length(step) > distance and wp.dot(step, movement) >= 0.0:
        step = movement
        hand_velocity = wp.vec3(0.0)
    target_velocity[0] = hand_velocity
    controlled = target[0] + step
    error = controlled - point
    target[0] = controlled
    offset = point - wp.transform_point(pose, com[body])
    speed = wp.spatial_top(velocity[body]) + wp.cross(wp.spatial_bottom(velocity[body]), offset)
    stiffness = controls[0] * wp.max(1.0, cable_mass[body] / 0.05)
    damping = controls[1] * 2.0 * wp.sqrt(stiffness * cable_mass[body])
    # Account for the picked cell's predicted motion in the spring/damper
    # force, rather than arbitrarily capping its damping on light cells.
    # Rod/contact response is still solved by VBD.
    denominator = 1.0 + (damping * dt + stiffness * dt * dt) / wp.max(mass[body], 1.0e-8)
    force = (stiffness * error - (damping + stiffness * dt) * speed) / denominator
    limit = cable_mass[body] * controls[3] * 9.81
    force *= wp.min(1.0, limit / wp.max(wp.length(force), 1.0e-8))
    torque = wp.cross(offset, force)
    local_torque = wp.quat_rotate_inv(rotation, torque)
    equivalent_acceleration = wp.sqrt(
        wp.max(0.0, wp.dot(local_torque, inertia_inv[body] * local_torque) / wp.max(mass[body], 1.0e-8))
    )
    torque *= wp.min(1.0, controls[4] * 9.81 / wp.max(equivalent_acceleration, 1.0e-8))
    wp.atomic_add(forces, body, wp.spatial_vector(force, torque))


@wp.kernel
def drag(
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    linear: float,
    angular: float,
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    f = -linear * mass[i] * wp.spatial_top(velocity[i])
    m = -angular * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocity[i])))
    forces[i] = wp.spatial_vector(f, m)


@wp.kernel
def _contact_wake(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    owner: wp.array[int],
    awake: wp.array[int],
    picked_body: wp.array[int],
    velocity: wp.array[wp.spatial_vector],
    candidates: wp.array[int],
):
    k = wp.tid()
    if k >= count[0]:
        return
    a, b = shape_body[shape0[k]], shape_body[shape1[k]]
    if a < 0 or b < 0:
        return
    i, j = owner[a], owner[b]
    if i == j:
        return
    picked = int(-1)
    if picked_body[0] >= 0:
        picked = owner[picked_body[0]]
    if awake[i] != 0 and awake[j] == 0:
        if picked == i or wp.length(wp.spatial_top(velocity[a])) > 0.02:
            wp.atomic_max(candidates, j, 1)
    if awake[j] != 0 and awake[i] == 0:
        if picked == j or wp.length(wp.spatial_top(velocity[b])) > 0.02:
            wp.atomic_max(candidates, i, 1)


class ShowcaseDynamics:
    def __init__(self, viewer, items, *, substeps=12, iterations=24, interaction="showcase", material_mode="off", template_drag=False):
        if min(substeps, iterations) < 1:
            raise ValueError("Require positive substeps and iterations.")
        self.viewer, self.items, self.substeps = viewer, items, substeps
        if interaction not in ("showcase", "responsive"):
            raise ValueError("Unknown cable interaction profile.")
        self.responsive_drag = interaction == "responsive"
        if template_drag:
            simulation = items[0][0].config.data["simulation"]
            self.linear_drag, self.angular_drag = simulation["linear_drag_per_s"], simulation["angular_drag_per_s"]
        else:
            self.linear_drag, self.angular_drag = (3.0, 4.0) if self.responsive_drag else (0.25, 0.7)
        self.dt = 1 / (60 * substeps)
        self.awake = np.zeros(len(items), dtype=bool)
        self.quiet_frames = np.zeros(len(items), dtype=int)
        self.spans, owner = [], []
        builder = newton.ModelBuilder()
        SolverVBD.register_custom_attributes(builder)
        for index, (asset, _, poses) in enumerate(items):
            first, shape_first = builder.body_count, builder.shape_count
            builder.add_builder(asset.builder, label_prefix=f"cable_{index}")
            self.spans.append(slice(first, builder.body_count))
            owner.extend([index] * len(poses))
            # Every template has a ground plane; retain one physical tabletop.
            if index:
                for shape in range(shape_first, builder.shape_count):
                    if builder.shape_type[shape] == newton.GeoType.PLANE:
                        builder.shape_flags[shape] = 0
        builder.color()
        self.model = builder.finalize(device=items[0][0].model.device)
        self.owner = np.asarray(owner)
        self.owner_device = wp.array(self.owner, dtype=int, device=self.model.device)
        self.awake_device = wp.zeros(len(items), dtype=int, device=self.model.device)
        self.wake_candidates = wp.zeros(len(items), dtype=int, device=self.model.device)
        self.shape_body = self.model.shape_body.numpy()
        self.dynamic_flags = self.model.body_flags.numpy().copy()
        self.inverse_mass = self.model.body_inv_mass.numpy().copy()
        self.inverse_inertia = self.model.body_inv_inertia.numpy().copy()
        self.mass = self.model.body_mass.numpy()
        self.inertia = self.model.body_inertia.numpy()
        self.pipeline = newton.CollisionPipeline(self.model, contact_matching="sticky")
        self.solver = SolverVBD(
            self.model,
            iterations=iterations,
            rigid_compliant_alm=True,
            rigid_contact_history=False,
            rigid_body_contact_buffer_size=max(
                256, 32 * max(len(spec["collision"]) for asset, _, _ in items for spec in asset.specs)
            ),
            cosserat_contact_mode="newton",
            cosserat_gradient_mode="off",
            cosserat_plasticity=material_mode,
            collision_pipeline=self.pipeline,
        )
        self.state, self.output = self.model.state(), self.model.state()
        self.state.body_q.assign(np.concatenate([poses for _, _, poses in items]))
        self.initial_poses = self.state.body_q.numpy().copy()
        self.output.assign(self.state)
        self.targets = wp.clone(self.state.body_q)
        self.solver.reset(self.state, flags=0)
        self.solver.reset(self.output, flags=0)
        self.initial_state = self.model.state()
        self.initial_state.assign(self.state)
        viewer.set_model(self.model)
        viewer.show_collision = False
        self.picking = getattr(viewer, "picking", None)
        self.drag_goal = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self.drag_target = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self.drag_velocity = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self.drag_point = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        # Reference grip stiffness for up to 50 g: original pick_stiffness=20
        # with the viewer's approximately 10x multiplier. Scale heavier cables
        # by mass to maintain response. Other entries are damping
        # ratio, cursor speed [m/s], force/weight, torque acceleration [g],
        # and cursor acceleration [m/s^2].
        self.drag_controls = wp.array([200.0, 1.0, 1.0, 3.0, 3.0, 6.0], dtype=float, device=self.model.device)
        self.drag_height_limit = wp.array([0.35], dtype=float, device=self.model.device)
        self.drag_mass = wp.array(
            [self.mass[self.spans[index]].sum() for index in self.owner], dtype=float, device=self.model.device
        )
        if self.picking is not None:
            settings = self.picking.pick_state.numpy()
            settings["pick_stiffness"] = 20.0
            settings["pick_damping"] = 0.2
            settings["pick_max_acceleration"] = 20.0
            self.picking.pick_state.assign(settings)
            self.picking.pick = self.pick
            if self.responsive_drag:
                self.picking.update = self.update_pick
                self.picking._apply_picking_force = self._apply_pick_force
        self.ray_origin = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self.ray_direction = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self.ray_world = wp.array([-1], dtype=int, device=self.model.device)
        self.hit_shape = wp.full(1, -1, dtype=int, device=self.model.device)
        self.hit_distance = wp.zeros(1, dtype=float, device=self.model.device)
        self.model.bvh_build_shapes(self.state, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)
        self.picked_body = (
            self.picking.pick_body if self.picking is not None else wp.array([-1], dtype=int, device=self.model.device)
        )
        self.graph = None
        self._capture()
        self._sleep_properties()
        viewer.log_state(self.state)

    def reset(self):
        """Return all cables to their cached initial poses and release the mouse."""
        if self.picking is not None:
            self.picking.release()
        self.awake[:], self.quiet_frames[:] = False, 0
        self.state.assign(self.initial_state)
        self.output.assign(self.initial_state)
        self.targets.assign(self.initial_poses)
        self.solver.reset(self.state, flags=0)
        self.solver.reset(self.output, flags=0)
        self.pipeline.reset_contact_matching()
        self._sleep_properties()
        for index, span in enumerate(self.spans):
            self.items[index][2][:] = self.initial_poses[span]

    def _sleep_properties(self):
        sleeping = ~self.awake[self.owner]
        flags, mass, inertia = self.dynamic_flags.copy(), self.inverse_mass.copy(), self.inverse_inertia.copy()
        flags[sleeping] = (flags[sleeping] | int(newton.BodyFlags.KINEMATIC)) & ~int(newton.BodyFlags.DYNAMIC)
        mass[sleeping], inertia[sleeping] = 0, 0
        self.model.body_flags.assign(flags)
        self.model.body_inv_mass.assign(mass)
        self.model.body_inv_inertia.assign(inertia)
        self.awake_device.assign(self.awake.astype(np.int32))
        self.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

    def wake(self, index):
        """Restore a cable's original dynamics without changing its material rest state."""
        if not 0 <= index < len(self.items):
            raise ValueError("Unknown cable index.")
        if not self.awake[index]:
            self.awake[index], self.quiet_frames[index] = True, 0
            self._sleep_properties()

    def pick(self, state, ray_start, ray_dir):
        """Raycast sleeping proxies, then wake the complete selected cable."""
        if self.picking is None:
            return
        self.picking.release()
        self.model.bvh_refit_shapes(state)
        self.ray_origin.assign(np.asarray(ray_start, dtype=np.float32)[None])
        self.ray_direction.assign(np.asarray(ray_dir, dtype=np.float32)[None])
        newton.intersect_ray(
            self.model,
            ray_origins=self.ray_origin,
            ray_directions=self.ray_direction,
            ray_worlds=self.ray_world,
            out_dist=self.hit_distance,
            out_shape_id=self.hit_shape,
            fast_math=False,
        )
        shape = int(self.hit_shape.numpy()[0])
        if shape < 0:
            return
        body = int(self.shape_body[shape])
        if body < 0 or self.dynamic_flags[body] & int(newton.BodyFlags.KINEMATIC):
            return
        distance = float(self.hit_distance.numpy()[0])
        point = np.asarray(ray_start) + distance * np.asarray(ray_dir)
        pose = state.body_q.numpy()[body]
        settings = self.picking.pick_state.numpy()
        settings["picked_point_local"] = rotate(pose[3:] * [-1, -1, -1, 1], point - pose[:3])
        settings["picked_point_world"] = point
        settings["picking_target_world"] = point
        self.picking.pick_state.assign(settings)
        self.picking.pick_body.fill_(body)
        self.picking.picking_active, self.picking.pick_dist = True, distance
        self.drag_goal.assign(point[None])
        self.drag_target.assign(point[None])
        self.drag_velocity.zero_()
        self.drag_point.assign(np.asarray(settings["picked_point_local"], dtype=np.float32))
        self._last_display_target = settings["picking_target_world"].copy()
        self.drag_plane_point = point.copy()
        camera = getattr(self.viewer, "camera", None)
        self.drag_plane_normal = np.asarray(camera.get_front() if camera is not None else ray_dir, dtype=float)
        self.wake(int(self.owner[body]))

    def update_pick(self, ray_start, ray_dir):
        """Project onto the initial screen plane, then bound the hand workspace."""
        if self.picking is None or not self.picking.is_picking():
            return
        settings = self.picking.pick_state.numpy()
        denominator = float(self.drag_plane_normal @ np.asarray(ray_dir))
        if abs(denominator) < 1e-6:
            return
        distance = float(self.drag_plane_normal @ (self.drag_plane_point - np.asarray(ray_start))) / denominator
        goal = np.asarray(ray_start) + max(0.0, distance) * np.asarray(ray_dir)
        goal = np.clip(goal, [-1.7, -1.1, 0.006], [1.7, 1.1, float(self.drag_height_limit.numpy()[0])])
        settings["picking_target_world"] = goal
        self.picking.pick_state.assign(settings)

    def _apply_pick_force(self, state):
        wp.launch(
            _pick_force,
            1,
            inputs=[
                state.body_q,
                state.body_qd,
                self.model.body_com,
                self.model.body_mass,
                self.model.body_inv_inertia,
                self.drag_mass,
                self.picked_body,
                self.drag_point,
                self.drag_goal,
                self.drag_target,
                self.drag_velocity,
                self.drag_controls,
                self.drag_height_limit,
                self.dt,
            ],
            outputs=[state.body_f],
            device=self.model.device,
        )

    def _substep(self):
        wp.launch(
            drag,
            self.model.body_count,
            inputs=[
                self.state.body_q,
                self.state.body_qd,
                self.model.body_mass,
                self.model.body_inertia,
                self.linear_drag,
                self.angular_drag,
            ],
            outputs=[self.state.body_f],
            device=self.model.device,
        )
        self.viewer.apply_forces(self.state)
        self.solver.step(self.state, self.output, None, None, self.dt, kinematic_targets=self.targets)
        self.state, self.output = self.output, self.state
        contacts = self.solver.contacts
        wp.launch(
            _contact_wake,
            contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                self.model.shape_body,
                self.owner_device,
                self.awake_device,
                self.picked_body,
                self.state.body_qd,
            ],
            outputs=[self.wake_candidates],
            device=self.model.device,
        )

    def _capture(self):
        if not self.model.device.is_cuda:
            return
        initial = self.model.state()
        initial.assign(self.state)
        self._substep()
        self.state.assign(initial)
        self.output.assign(initial)
        self.solver.reset(self.state, flags=0)
        self.solver.reset(self.output, flags=0)
        self.pipeline.reset_contact_matching()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            self.output.assign(self.state)
            self.state, self.output = self.output, self.state
        self.graph = capture.graph

    def step(self):
        """Advance active cables and wake neighbours contacted during manipulation."""
        if not self.awake.any():
            return set()
        changed = set(np.flatnonzero(self.awake).tolist())
        picked_owner = -1
        if self.picking is not None and self.picking.is_picking():
            picked_owner = int(self.owner[int(self.picking.pick_body.numpy()[0])])
            if self.responsive_drag:
                settings = self.picking.pick_state.numpy()
                if not np.array_equal(settings["picking_target_world"], self._last_display_target):
                    self.drag_goal.assign(np.asarray(settings["picking_target_world"], dtype=np.float32))
        self.wake_candidates.zero_()
        for _ in range(self.substeps):
            self._substep() if self.graph is None else wp.capture_launch(self.graph)
        self.solver.check_cosserat_status()
        poses, velocity = self.state.body_q.numpy(), self.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise RuntimeError("Nonfinite interactive cable state.")
        if picked_owner >= 0 and self.responsive_drag:
            body = int(self.picking.pick_body.numpy()[0])
            settings = self.picking.pick_state.numpy()
            settings["picked_point_world"] = poses[body, :3] + rotate(poses[body, 3:], settings["picked_point_local"])
            settings["picking_target_world"] = self.drag_target.numpy()
            self._last_display_target = settings["picking_target_world"].copy()
            self.picking.pick_state.assign(settings)
        local_omega = rotate(poses[:, 3:] * [-1, -1, -1, 1], velocity[:, 3:])
        twice_energy = self.mass * np.sum(velocity[:, :3] ** 2, axis=1) + np.einsum(
            "bi,bij,bj->b", local_omega, self.inertia, local_omega
        )
        speeds = np.array([np.sqrt(twice_energy[s].sum() / self.mass[s].sum()) for s in self.spans])
        linear_speeds = np.array([np.linalg.norm(velocity[s, :3], axis=1).max() for s in self.spans])
        for index in np.flatnonzero(self.wake_candidates.numpy()):
            self.wake(int(index))
        for i in changed:
            self.items[i][2][:] = poses[self.spans[i]]
            quiet = speeds[i] < 0.007 and linear_speeds[i] < 0.015 and i != picked_owner
            self.quiet_frames[i] = self.quiet_frames[i] + 1 if quiet else 0
        sleep = (self.quiet_frames >= 30) & self.awake
        if sleep.any():
            self.awake[sleep] = False
            velocity[sleep[self.owner]] = 0
            self.state.body_qd.assign(velocity)
            self.output.body_qd.assign(velocity)
            self.targets.assign(poses)
            self._sleep_properties()
        return changed
