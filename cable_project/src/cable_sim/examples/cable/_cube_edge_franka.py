# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Two PD-driven Frankas frictionally grip the cube-edge benchmark cable.

The cable has free ends: no weld, endpoint spring, or position projection holds
it in a hand. Only the four stock rubber-tip boxes exchange contact wrenches
with Featherstone. Arm/environment collisions are omitted, as in the bend demo.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._cube_edge_geometry import initial_path, segment_box_minimum, segment_box_minimum_host
from cable_sim.examples.cable._franka_coupling import FrankaCableCoupling
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable.example_cable_cube_edge import COLUMNS, Example, _audit_segments, _commands, _record_step
from cable_sim.solvers import SolverFeatherstone, SolverVBD

GRASP_COLUMNS = (
    "material_drift_A_m",
    "material_drift_B_m",
    "finger_A_left_force_N",
    "finger_A_right_force_N",
    "finger_B_left_force_N",
    "finger_B_right_force_N",
    "tcp_target_error_A_m",
    "tcp_target_error_B_m",
    "grip_chord_min_sdf_m",
)


@wp.kernel(enable_backward=False)
def _arm_commands(
    counter: wp.array[int],
    dt: float,
    grasp_time: float,
    initial_opening: float,
    closed_opening: float,
    position: wp.array[float],
    velocity: wp.array[float],
    table: wp.array2d[float],
    spacing: float,
    target: wp.array[float],
    rate: wp.array[float],
):
    i = wp.tid()
    if i % 9 >= 7:
        u = wp.clamp(float(counter[0] + 1) * dt / grasp_time, 0.0, 1.0)
        smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        target[i] = initial_opening + smooth * (closed_opening - initial_opening)
        rate[i] = 30.0 * u * u * (1.0 - u) * (1.0 - u) * (closed_opening - initial_opening) / grasp_time
    else:
        s = wp.clamp(position[0] / spacing, 0.0, float(table.shape[0] - 1))
        row = wp.min(int(s), table.shape[0] - 2)
        target[i] = wp.lerp(table[row, i], table[row + 1, i], s - float(row))
        rate[i] = (table[row + 1, i] - table[row, i]) / spacing * velocity[0]


@wp.kernel(enable_backward=False)
def _pack_cable(
    poses: wp.array[wp.transform], begin: int, count: int, lengths: wp.array[float], compact: wp.array[wp.transform]
):
    """Use cable end frames in slots 0/1, so endpoint audit bridges have zero length."""
    i = wp.tid()
    if i < count:
        compact[i + 2] = poses[begin + i]
    if i == 0:
        compact[0] = wp.transform_multiply(poses[begin], wp.transform(wp.vec3(0, 0, -0.5 * lengths[0])))
        compact[1] = wp.transform_multiply(
            poses[begin + count - 1], wp.transform(wp.vec3(0, 0, 0.5 * lengths[count - 1]))
        )


@wp.kernel(enable_backward=False)
def _grasp_measurements(
    counter: wp.array[int],
    poses: wp.array[wp.transform],
    fingers: wp.array[int],
    material_bodies: wp.array[int],
    material_offsets: wp.array[wp.vec3],
    starts: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    command: wp.array[float],
    reactions: wp.array[wp.spatial_vector],
    residual: wp.array[wp.spatial_vector],
    lower: wp.vec3,
    upper: wp.vec3,
    displacement: wp.array[float],
    reduced_forces: wp.array[wp.spatial_vector],
    reduced_residual: wp.array[wp.spatial_vector],
    history: wp.array2d[float],
):
    step = counter[0]
    tcp_a, tcp_b = wp.vec3(), wp.vec3()
    for side in range(2):
        a, b = int(fingers[2 * side]), int(fingers[2 * side + 1])
        tcp = 0.5 * (
            wp.transform_point(poses[a], wp.vec3(0, 0, 0.04525)) + wp.transform_point(poses[b], wp.vec3(0, 0, 0.04525))
        )
        if side == 0:
            tcp_a = tcp
        else:
            tcp_b = tcp
        displacement[side] = wp.dot(tcp - starts[side], directions[side])
        force = wp.spatial_top(reactions[a]) + wp.spatial_top(reactions[b])
        reduced_forces[side] = wp.spatial_vector(force, wp.vec3())
        # Preserve the worst individual finger residual; opposed normal errors
        # must not cancel when reporting coupling convergence.
        rf = wp.max(wp.length(wp.spatial_top(residual[a])), wp.length(wp.spatial_top(residual[b])))
        rt = wp.max(wp.length(wp.spatial_bottom(residual[a])), wp.length(wp.spatial_bottom(residual[b])))
        reduced_residual[side] = wp.spatial_vector(wp.vec3(rf, 0, 0), wp.vec3(rt, 0, 0))
        point = wp.transform_point(poses[material_bodies[side]], material_offsets[side])
        history[step, side] = wp.length(point - tcp)
        history[step, 2 + 2 * side] = wp.length(wp.spatial_top(reactions[a]))
        history[step, 3 + 2 * side] = wp.length(wp.spatial_top(reactions[b]))
        history[step, 6 + side] = wp.length(tcp - (starts[side] + command[0] * directions[side]))
    chord, _fraction = segment_box_minimum(tcp_a, tcp_b, lower, upper)
    history[step, 8] = chord


@wp.kernel(enable_backward=False)
def _save_scene_pose(
    counter: wp.array[int], stride: int, poses: wp.array[wp.transform], history: wp.array2d[wp.transform]
):
    i = wp.tid()
    if counter[0] % stride == 0:
        history[counter[0] // stride, i] = poses[i]


@wp.kernel(enable_backward=False)
def _contact_colors(bodies: wp.array[int], begin: int, sdf: wp.array[float], radius: float, colors: wp.array[wp.vec3]):
    i = wp.tid()
    body = bodies[i]
    if body >= begin:
        colors[i] = wp.vec3(0.95, 0.06, 0.06) if sdf[body - begin] < radius else wp.vec3(0.08, 0.38, 0.9)


@wp.kernel(enable_backward=False)
def _gap_lines(
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    sdf: wp.array[float],
    radius: float,
    starts: wp.array[wp.vec3],
    ends: wp.array[wp.vec3],
    colors: wp.array[wp.vec3],
):
    i = wp.tid()
    joint, dash = i // 3 + 1, i % 3
    p = wp.transform_point(poses[joint + 1], wp.vec3(0, 0, 0.5 * lengths[joint - 1]))
    q = wp.transform_point(poses[joint + 2], wp.vec3(0, 0, -0.5 * lengths[joint]))
    starts[i] = wp.lerp(p, q, float(2 * dash) / 6.0)
    ends[i] = wp.lerp(p, q, float(2 * dash + 1) / 6.0)
    colors[i] = wp.vec3(1, 0.03, 0.03) if sdf[lengths.shape[0] + joint] < radius else wp.vec3(0.2, 0.4, 0.7)


class DualFrankaExample(Example):
    """Keep the benchmark schedule and analytic audit with real friction grippers."""

    def __init__(self, viewer, args):
        super().__init__(viewer, args)
        self.set_view(getattr(args, "view", "overview"))
        if hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(self._draw_view_controls, position="free")
            viewer.register_ui_callback(self._draw_metrics, position="free")
        self.gap_starts, self.gap_ends, self.gap_colors = (
            wp.empty(3 * (args.segments - 1), dtype=wp.vec3) for _ in range(3)
        )
        self.edge_start = wp.array([[0, -args.side / 2, 0]], dtype=wp.vec3)
        self.edge_end = wp.array([[0, args.side / 2, 0]], dtype=wp.vec3)

    def set_view(self, view):
        """Switch the live camera and cube opacity without changing collision geometry."""
        if not hasattr(self.viewer, "camera"):
            return
        bodies, types = self.model.shape_body.numpy(), self.model.shape_type.numpy()
        cube = int(np.flatnonzero((bodies < 0) & (types == int(newton.GeoType.BOX)))[0])
        opacity = self.model.shape_opacity.numpy()
        opacity[cube] = 0.22 if view == "edge" else 1.0
        self.model.shape_opacity.assign(opacity)
        self.viewer.camera.near = 0.0005
        if view == "edge":
            self.viewer.set_camera(pos=wp.vec3(-0.003, -0.21, 0.008))
            self.viewer.camera.look_at((0, 0, 0))
            self.viewer.camera.fov = 22
        else:
            self.viewer.set_camera(pos=wp.vec3(1.22, -1.75, 0.68), pitch=-24, yaw=123)
            self.viewer.camera.look_at((0.07, 0, -0.25))
            self.viewer.camera.fov = 48

    def _draw_view_controls(self, ui):
        viewport = ui.get_main_viewport()
        ui.set_next_window_pos(
            ui.ImVec2(viewport.pos.x + 0.5 * viewport.size.x, viewport.pos.y + 10), pivot=ui.ImVec2(0.5, 0)
        )
        flags = ui.WindowFlags_.no_decoration | ui.WindowFlags_.always_auto_resize | ui.WindowFlags_.no_saved_settings
        if ui.begin("##cube_edge_camera_controls", None, flags)[0]:
            if ui.button("Overview"):
                self.set_view("overview")
            ui.same_line()
            if ui.button("Edge close-up"):
                self.set_view("edge")
        ui.end()

    def _draw_metrics(self, ui):
        """Draw only the two requested measurements in the live viewport footer."""
        row = self.latest.numpy()
        left = f"Reaction force A / B: {row[6]:.2f} / {row[7]:.2f} N"
        right = f"Max penetration: {1000 * row[8]:.3f} mm"
        viewport = ui.get_main_viewport()
        padding = ui.get_font_size()
        left_width, right_width = ui.calc_text_size(left).x, ui.calc_text_size(right).x
        stacked = left_width + right_width + 3 * padding > viewport.size.x
        height = padding * (4 if stacked else 3)
        x, y = viewport.pos.x, viewport.pos.y + viewport.size.y - height
        draw = ui.get_foreground_draw_list()
        background = ui.color_convert_float4_to_u32(ui.ImVec4(22 / 255, 28 / 255, 38 / 255, 0.96))
        foreground = ui.color_convert_float4_to_u32(ui.ImVec4(1, 1, 1, 1))
        draw.add_rect_filled(ui.ImVec2(x, y), ui.ImVec2(x + viewport.size.x, y + height), background)
        draw.add_text(ui.ImVec2(x + padding, y + padding), foreground, left)
        right_x = x + padding if stacked else x + viewport.size.x - right_width - padding
        right_y = y + 2.5 * padding if stacked else y + padding
        draw.add_text(ui.ImVec2(right_x, right_y), foreground, right)

    def _validate(self):
        super()._validate()
        a = self.args
        for value in (
            a.grasp_time,
            a.finger_stiffness,
            a.finger_damping,
            a.finger_friction,
            a.arm_stiffness,
            a.arm_damping,
            a.grip_tail,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Franka grasp time, gains, friction and cable tail must be finite and positive.")
        if not 0 <= a.finger_position < a.radius:
            raise ValueError("The commanded finger position must lie in [0, cable radius).")

    def _make_schedule(self):
        super()._make_schedule()
        self.schedule_host[:, :2] += self.args.grasp_time
        self.schedule_host = np.vstack(([0, self.args.grasp_time, 0, 0], self.schedule_host)).astype(np.float32)
        self.phase_labels.insert(0, "grasp_close")
        self.total_steps = (
            math.ceil((self.total_time + self.args.grasp_time) / self.args.dt / self.pose_stride) * self.pose_stride
        )
        self.total_time = self.total_steps * self.args.dt

    def _build(self):
        a = self.args
        points, directions = initial_path(a.side, a.radius, a.clearance, a.segments)
        self.grip_starts = points[[0, -1]].copy()
        corner = points[a.segments // 2].copy()
        ends = self.grip_starts + a.grip_tail * directions
        half = a.segments // 2
        points = np.vstack((np.linspace(ends[0], corner, half + 1), np.linspace(corner, ends[1], half + 1)[1:]))
        self.lower, self.upper = np.array([0, -a.side / 2, -a.side]), np.array([a.side, a.side / 2, 0])
        self.initial_gap = min(
            segment_box_minimum_host(p, q, self.lower, self.upper)[0] - a.radius for p, q in pairwise(points)
        )
        if self.initial_gap <= 0:
            raise ValueError("The initial cable must be outside the radius-inflated cube.")
        self.directions_host = directions
        self._build_arms()

        builder = newton.ModelBuilder(gravity=(0, 0, -a.gravity))
        SolverVBD.register_custom_attributes(builder)
        contact = builder.ShapeConfig(
            density=0, ke=a.contact_stiffness, kd=a.contact_damping, mu=a.friction, gap=a.contact_gap, margin=0
        )
        # Reuse the stock finger boxes and visual meshes; their proxy motion is
        # always taken from the current massive Featherstone trial.
        pad_contact = contact.copy()
        # Native contact uses geometric-mean friction mixing. Keep cable/cube
        # friction equal to --friction and the pinch pair at --finger-friction.
        cable_mu = a.friction if a.friction > 0 else 1.0
        pad_contact.mu = a.finger_friction**2 / cable_mu
        for fixture in self.fixtures:
            fixture.build(builder, pad_contact)
            for shape in fixture.pads:
                builder.shape_material_mu[shape] = pad_contact.mu
        self.cable_begin = builder.body_count
        self.fingers_host = np.array(
            [b for f in self.fixtures for b in (f.bodies[i] for i in f.fingers)], dtype=np.int32
        )
        self.pad_shapes = np.array([s for f in self.fixtures for s in f.pads])

        rod = newton.Rod(points, radius=a.radius)
        rod.compute_frames()
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        joints = []
        for i, length in enumerate(lengths):
            mass = a.density * np.pi * a.radius**2 * length
            inertia = mass * np.array(
                [length**2 / 12 + a.radius**2 / 4, length**2 / 12 + a.radius**2 / 4, a.radius**2 / 2]
            )
            body = builder.add_link(
                xform=wp.transform(wp.vec3(0.5 * (points[i] + points[i + 1])), wp.quat(rod.quaternions[i])),
                mass=float(mass),
                inertia=wp.mat33(np.diag(inertia)),
                label=f"cable_{i}",
            )
            cable_contact = contact.copy()
            cable_contact.mu = cable_mu
            builder.add_shape_capsule(
                body, radius=a.radius, half_height=float(length / 2), cfg=cable_contact, color=(0.08, 0.38, 0.9)
            )
            if i:
                dual = (lengths[i - 1] + length) / 2
                joints.append(
                    builder.add_joint_rod(
                        body - 1,
                        body,
                        parent_xform=wp.transform(wp.vec3(0, 0, float(lengths[i - 1] / 2))),
                        child_xform=wp.transform(wp.vec3(0, 0, float(-length / 2))),
                        stretch_stiffness=a.axial_rigidity / dual,
                        shear_stiffness=a.shear_rigidity / dual,
                        bend_stiffness=a.bend_rigidity / dual,
                        twist_stiffness=a.twist_rigidity / dual,
                        stretch_damping=a.material_damping,
                        shear_damping=a.material_damping,
                        bend_damping=a.bend_damping,
                        twist_damping=a.bend_damping,
                        custom_attributes={"vbd:cosserat_enabled": True},
                    )
                )
        builder.add_articulation(joints)
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(a.side / 2, 0, -a.side / 2)),
            hx=a.side / 2,
            hy=a.side / 2,
            hz=a.side / 2,
            cfg=contact,
            color=(0.52, 0.57, 0.64),
            label="sharp_cube",
        )
        visual = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        builder.add_ground_plane(height=-0.68, cfg=visual)
        # Fixed visual pedestal does not alter the cube's sharp collision box.
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(a.side / 2, 0, (-a.side - 0.68) / 2)),
            hx=0.055,
            hy=0.055,
            hz=(0.68 - a.side) / 2,
            cfg=visual,
            color=(0.22, 0.25, 0.29),
        )
        builder.color()
        self.model = builder.finalize()
        initial = self.model.body_q.numpy()
        rest = initial.copy()
        rest[self.cable_begin :, 3:] = [0, 0, 0, 1]
        self.model.body_q.assign(rest)
        self.solver = SolverVBD(
            self.model,
            iterations=a.iterations,
            rigid_compliant_alm=True,
            cosserat_self_contact=True,
            cosserat_static_friction=True,
            cosserat_contact_mode="newton",
            cosserat_gradient_mode="off",
            cosserat_plasticity="off",
            rigid_body_contact_buffer_size=128,
        )
        self.state_0 = self.model.state()
        self.state_0.body_q.assign(initial)
        self.solver.reset(self.state_0, flags=0)
        self.coupling = FrankaCableCoupling(
            self.robot_model,
            self.model,
            self.robot_solver,
            self.solver,
            iterations=a.coupling_iterations,
            relaxation=0.02,
            relaxation_bounds=(1e-6, 1.0),
        )
        self.lengths_host = lengths
        self.initial_poses = initial.copy()
        material_bodies, material_offsets = [], []
        for side, point in enumerate(self.grip_starts):
            index = (
                min(half - 1, int(a.grip_tail / lengths[0]))
                if side == 0
                else a.segments - 1 - min(half - 1, int(a.grip_tail / lengths[-1]))
            )
            body = self.cable_begin + index
            local = wp.transform_point(wp.transform_inverse(wp.transform(*initial[body])), wp.vec3(point))
            material_bodies.append(body)
            material_offsets.append(local)
        self.material_bodies = wp.array(material_bodies, dtype=int)
        self.material_offsets = wp.array(material_offsets, dtype=wp.vec3)

    def _build_arms(self):
        a = self.args
        self.fixtures = []
        rotation_targets = []
        maximum = a.preload + max(a.levels)
        count = max(3, math.ceil(maximum / 0.00075) + 1)
        self.ik_spacing = maximum / (count - 1)
        self.ik_table_host = np.empty((count, 18), dtype=np.float32)
        max_error = 0.0
        for side, (base, yaw) in enumerate((((-0.62, 0, -0.68), 0), ((0.78, 0, -0.68), np.pi))):
            fixture = FrankaFixture(
                base=base, yaw=yaw, gripper=True, label=("left", "right")[side], device=wp.get_device(), use_graph=True
            )
            x, y = self.directions_host[side], np.array([0, 1, 0])
            rotation = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, y, np.cross(x, y))))))
            rotation_targets.append(rotation)
            for i in range(count):
                target = np.r_[self.grip_starts[side] + i * self.ik_spacing * x, rotation]
                q = fixture.solve(target, opening=a.radius, iterations=100 if i == 0 else 12)
                error = float(np.linalg.norm(fixture.tcp()[:3] - target[:3]))
                if error > 2e-4:
                    q = fixture.solve(target, opening=a.radius, iterations=100)
                    error = float(np.linalg.norm(fixture.tcp()[:3] - target[:3]))
                max_error = max(max_error, error)
                if error > 5e-4:
                    raise ValueError(f"Franka {side} cannot reach commanded pinch: IK error {error:g} m.")
                self.ik_table_host[i, 9 * side : 9 * side + 9] = q
            initial = self.ik_table_host[0, 9 * side : 9 * side + 9]
            fixture.fk(initial)
            fixture.raw.joint_q[:] = initial.tolist()
            for dof in range(9):
                fixture.raw.joint_armature[dof] = 0.1
                fixture.raw.joint_target_ke[dof] = a.arm_stiffness if dof < 7 else a.finger_stiffness
                fixture.raw.joint_target_kd[dof] = a.arm_damping if dof < 7 else a.finger_damping
            self.fixtures.append(fixture)
        self.ik_max_error = max_error
        robot = newton.ModelBuilder(gravity=(0, 0, 0))
        for side, fixture in enumerate(self.fixtures):
            robot.add_builder(fixture.raw, label_prefix=("left", "right")[side])
        self.robot_model = robot.finalize()
        self.robot_state = self.robot_model.state()
        newton.eval_fk(self.robot_model, self.robot_state.joint_q, self.robot_state.joint_qd, self.robot_state)
        self.robot_solver = SolverFeatherstone(self.robot_model)
        self.control = self.robot_model.control()
        self.control.joint_target_q.assign(self.ik_table_host[0])

    def _allocate(self):
        self.schedule, self.lengths = (
            wp.array(self.schedule_host, dtype=wp.vec4),
            wp.array(self.lengths_host, dtype=float),
        )
        self.directions = wp.array(self.directions_host, dtype=wp.vec3)
        self.starts = wp.array(self.grip_starts, dtype=wp.vec3)
        self.fingers = wp.array(self.fingers_host, dtype=int)
        self.ik_table = wp.array(self.ik_table_host, dtype=float)
        self.counter, self.phase = wp.zeros(1, dtype=int), wp.zeros(1, dtype=int)
        self.command, self.command_rate, self.displacement = (wp.zeros(2, dtype=float) for _ in range(3))
        self.first_bad = wp.full(1, self.total_steps, dtype=int)
        self.compact = wp.empty(self.args.segments + 2, dtype=wp.transform)
        self.failure_pose = wp.empty_like(self.compact)
        self.reduced_forces, self.reduced_residual = (wp.zeros(2, dtype=wp.spatial_vector) for _ in range(2))
        self.measurements = wp.zeros((self.total_steps, len(COLUMNS)), dtype=float)
        self.grasp_history = wp.zeros((self.total_steps, len(GRASP_COLUMNS)), dtype=float)
        self.latest = wp.zeros(len(COLUMNS), dtype=float)
        self.sdf = wp.empty(2 * self.args.segments + 1, dtype=float)
        self.witnesses = wp.empty(self.sdf.size, dtype=wp.vec3)
        frames = self.total_steps // self.pose_stride + 1
        self.pose_history = wp.empty((frames, self.compact.size), dtype=wp.transform)
        self.scene_pose_history = wp.empty((frames, self.model.body_count), dtype=wp.transform)
        self._pack()
        wp.launch(
            _audit_segments,
            self.sdf.size,
            inputs=[self.compact, self.lengths, wp.vec3(self.lower), wp.vec3(self.upper)],
            outputs=[self.sdf, self.witnesses],
        )
        wp.copy(self.pose_history[0], self.compact)
        wp.copy(self.scene_pose_history[0], self.state_0.body_q)

    def _pack(self):
        wp.launch(
            _pack_cable,
            self.args.segments,
            inputs=[self.state_0.body_q, self.cable_begin, self.args.segments, self.lengths],
            outputs=[self.compact],
        )

    def _substep(self):
        a = self.args
        wp.launch(
            _commands,
            1,
            inputs=[self.counter, a.dt, self.schedule],
            outputs=[self.command, self.command_rate, self.phase],
        )
        wp.launch(
            _arm_commands,
            18,
            inputs=[
                self.counter,
                a.dt,
                a.grasp_time,
                a.radius,
                a.finger_position,
                self.command,
                self.command_rate,
                self.ik_table,
                self.ik_spacing,
            ],
            outputs=[self.control.joint_target_q, self.control.joint_target_qd],
        )
        robot, cable, reactions, _targets, residual = self.coupling.step(
            self.robot_state, self.state_0, self.control, a.dt
        )
        self.robot_state.assign(robot)
        self.state_0.assign(cable)
        self._pack()
        wp.launch(
            _audit_segments,
            self.sdf.size,
            inputs=[self.compact, self.lengths, wp.vec3(self.lower), wp.vec3(self.upper)],
            outputs=[self.sdf, self.witnesses],
        )
        wp.launch(
            _grasp_measurements,
            1,
            inputs=[
                self.counter,
                self.state_0.body_q,
                self.fingers,
                self.material_bodies,
                self.material_offsets,
                self.starts,
                self.directions,
                self.command,
                reactions,
                residual,
                wp.vec3(self.lower),
                wp.vec3(self.upper),
            ],
            outputs=[self.displacement, self.reduced_forces, self.reduced_residual, self.grasp_history],
        )
        wp.launch(
            _record_step,
            1,
            inputs=[
                self.counter,
                a.dt,
                self.compact,
                self.lengths,
                self.displacement,
                self.command,
                self.directions,
                self.reduced_forces,
                self.reduced_residual,
                self.sdf,
                self.witnesses,
                a.radius,
                wp.vec3(self.lower),
                wp.vec3(self.upper),
                self.phase,
                self.measurements,
                self.latest,
                self.first_bad,
                self.failure_pose,
                a.failure_depth,
                self.pose_stride,
                self.pose_history,
            ],
        )
        wp.launch(
            _save_scene_pose,
            self.model.body_count,
            inputs=[self.counter, self.pose_stride, self.state_0.body_q],
            outputs=[self.scene_pose_history],
        )

    def render(self):
        wp.launch(
            _contact_colors,
            self.model.shape_count,
            inputs=[self.model.shape_body, self.cable_begin, self.sdf, self.args.radius],
            outputs=[self.model.shape_color],
        )
        wp.launch(
            _gap_lines,
            self.gap_starts.size,
            inputs=[self.compact, self.lengths, self.sdf, self.args.radius],
            outputs=[self.gap_starts, self.gap_ends, self.gap_colors],
        )
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines("material_joint_gaps", self.gap_starts, self.gap_ends, self.gap_colors)
        self.viewer.log_lines("target_edge", self.edge_start, self.edge_end, (0.95, 0.65, 0.05))
        self.viewer.end_frame()

    def save_report(self):
        path = Path(self.args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.measurements.numpy()[: self.executed_steps].astype(np.float64)
        grasp = self.grasp_history.numpy()[: self.executed_steps].astype(np.float64)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()}
        report = {
            "settings": settings,
            "columns": COLUMNS,
            "device": str(self.model.device),
            "dynamic_clamps": True,
            "clamp_type": "dual_franka_friction",
            "coupling": "bidirectional Featherstone/VBD; physical finger contact only",
            "endpoint_attachments": False,
            "initial_min_surface_gap_m": self.initial_gap,
            "phase_labels": self.phase_labels,
            "schedule": self.schedule_host.tolist(),
            "steps": self.executed_steps,
            "max_penetration_m": float(data[:, 8].max()) if len(data) else 0,
            "history_file": path.with_suffix(".npz").name,
            "grasp_columns": GRASP_COLUMNS,
            "cable_body_offset": self.cable_begin,
            "fingers": self.fingers_host.tolist(),
            "ik_max_position_error_m": self.ik_max_error,
            "collision_scope": "cable/cube, cable/four stock finger pads and cable self-contact; arm/environment collisions omitted",
            "compact_pose_layout": "two actual cable-end frames followed by cable capsules; full Newton scene in scene_poses",
        }
        loaded = data[:, 19] >= 1
        if np.any(loaded):
            valid = grasp[loaded]
            report["max_material_drift_A_B_m"] = valid[:, :2].max(axis=0).tolist()
            report["minimum_loaded_finger_forces_N"] = valid[:, 2:6].min(axis=0).tolist()
            loss = loaded & (np.min(grasp[:, 2:6], axis=1) < 0.1)
            slip = loaded & (np.max(grasp[:, :2], axis=1) > 0.5 * self.args.grip_tail)
            for label, mask in (("first_grasp_contact_loss", loss), ("first_grasp_slip", slip)):
                found = np.flatnonzero(mask)
                report[label] = (
                    None
                    if not len(found)
                    else {
                        "step": int(found[0]) + 1,
                        "time_s": float(data[found[0], 0]),
                        "command_from_initial_m": float(data[found[0], 1]),
                        "material_drift_A_B_m": grasp[found[0], :2].tolist(),
                        "finger_forces_N": grasp[found[0], 2:6].tolist(),
                    }
                )
        report["grip_chord_always_crosses_cube"] = bool(np.all(grasp[:, 8] < 0))
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        frames = self.executed_steps // self.pose_stride + 1
        np.savez_compressed(
            path.with_suffix(".npz"),
            measurements=data,
            grasp_measurements=grasp,
            poses=self.pose_history.numpy()[:frames],
            scene_poses=self.scene_pose_history.numpy()[:frames],
            times=np.arange(frames) * self.frame_dt,
            lengths=self.lengths_host,
            radius=self.args.radius,
            lower=self.lower,
            upper=self.upper,
            cable_body_offset=self.cable_begin,
            first_failure_poses=self.failure_pose.numpy()
            if int(self.first_bad.numpy()[0]) < self.executed_steps
            else np.empty((0, 7)),
            first_failure_step=int(self.first_bad.numpy()[0]),
            initial_robot_q=self.ik_table_host[0],
        )
        return report, data
