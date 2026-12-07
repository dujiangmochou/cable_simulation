# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dynamically tighten a cable around a sharp cube edge and audit penetration.

The default scene uses two PD-driven Featherstone Frankas with frictional
finger contact and free cable ends. ``--clamps slider`` retains the ideal
attached-slider benchmark implemented in this module. VBD integrates every
cable capsule, exchanging robot/contact reactions in each physical substep.
No position projection, velocity reset, or quasi-static relaxation is used.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim.examples.cable._cube_edge_geometry import initial_path, segment_box_minimum, segment_box_minimum_host
from cable_sim.examples.cable._franka_coupling import FrankaCableCoupling
from cable_sim.solvers import SolverFeatherstone, SolverVBD
from cable_sim.solvers.vbd.rigid_vbd_kernels import evaluate_cosserat_rod_force_hessian
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial

COLUMNS = (
    "time_s",
    "command_displacement_m",
    "actual_displacement_A_m",
    "actual_displacement_B_m",
    "tension_A_N",
    "tension_B_N",
    "reaction_A_N",
    "reaction_B_N",
    "max_penetration_m",
    "capsule_penetration_m",
    "min_capsule_sdf_m",
    "max_joint_gap_m",
    "coupling_force_residual_N",
    "coupling_torque_residual_Nm",
    "witness_x_m",
    "witness_y_m",
    "witness_z_m",
    "max_abs_y_m",
    "clamp_chord_min_sdf_m",
    "phase_index",
    "reaction_A_x_N",
    "reaction_A_y_N",
    "reaction_A_z_N",
    "reaction_B_x_N",
    "reaction_B_y_N",
    "reaction_B_z_N",
)


@wp.kernel(enable_backward=False)
def _endpoint_reactions(
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    joints: wp.array[int],
    dt: float,
    reactions: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    force, torque, _ll, _al, _aa = evaluate_cosserat_rod_force_hessian(
        body, joints[body], poses, previous, rest, com, enabled, parents, children, xp, xc, material, dt
    )
    reactions[body] += wp.spatial_vector(force, torque)


class _ClampedCableSolver(SolverVBD):
    """Include the two clamp attachments in the existing wrench exchange.

    The standard optional wrench output contains contact forces only. These
    fixtures attach through ROD material joints, so their material forces and
    moments must also be returned. The cable force law itself is unchanged.
    """

    def step(
        self, state_in, state_out, control, contacts, dt, *, kinematic_targets=None, cosserat_contact_wrenches=None
    ):
        super().step(
            state_in,
            state_out,
            control,
            contacts,
            dt,
            kinematic_targets=kinematic_targets,
            cosserat_contact_wrenches=cosserat_contact_wrenches,
        )
        if cosserat_contact_wrenches is not None:
            model = self.model
            wp.launch(
                _endpoint_reactions,
                2,
                inputs=[
                    state_out.body_q,
                    state_in.body_q,
                    model.body_q,
                    model.body_com,
                    model.joint_enabled,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    self._cosserat,
                    self.endpoint_joints,
                    dt,
                ],
                outputs=[cosserat_contact_wrenches],
                device=model.device,
            )


@wp.kernel(enable_backward=False)
def _commands(
    counter: wp.array[int],
    dt: float,
    schedule: wp.array[wp.vec4],
    position: wp.array[float],
    velocity: wp.array[float],
    phase: wp.array[int],
):
    time = float(counter[0] + 1) * dt
    displacement = schedule[schedule.shape[0] - 1][2] + schedule[schedule.shape[0] - 1][3]
    speed = float(0.0)
    selected = schedule.shape[0] - 1
    for i in range(schedule.shape[0]):
        row = schedule[i]
        if time > row[0] and time <= row[1]:
            u = wp.clamp((time - row[0]) / (row[1] - row[0]), 0.0, 1.0)
            smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            rate = 30.0 * u * u * (1.0 - u) * (1.0 - u) / (row[1] - row[0])
            displacement = row[2] + row[3] * smooth
            speed = row[3] * rate
            selected = i
    for i in range(2):
        position[i] = displacement
        velocity[i] = speed
    phase[0] = selected


@wp.kernel(enable_backward=False)
def _audit_segments(
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    lower: wp.vec3,
    upper: wp.vec3,
    sdf: wp.array[float],
    witnesses: wp.array[wp.vec3],
):
    i = wp.tid()
    count = lengths.shape[0]
    if i < count:
        start = wp.transform_point(poses[i + 2], wp.vec3(0, 0, -0.5 * lengths[i]))
        end = wp.transform_point(poses[i + 2], wp.vec3(0, 0, 0.5 * lengths[i]))
    else:
        j = i - count
        if j == 0:
            start = wp.transform_get_translation(poses[0])
            end = wp.transform_point(poses[2], wp.vec3(0, 0, -0.5 * lengths[0]))
        elif j == count:
            start = wp.transform_point(poses[count + 1], wp.vec3(0, 0, 0.5 * lengths[count - 1]))
            end = wp.transform_get_translation(poses[1])
        else:
            start = wp.transform_point(poses[j + 1], wp.vec3(0, 0, 0.5 * lengths[j - 1]))
            end = wp.transform_point(poses[j + 2], wp.vec3(0, 0, -0.5 * lengths[j]))
    value, fraction = segment_box_minimum(start, end, lower, upper)
    sdf[i] = value
    witnesses[i] = wp.lerp(start, end, fraction)


@wp.kernel(enable_backward=False)
def _record_step(
    counter: wp.array[int],
    dt: float,
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    q: wp.array[float],
    command: wp.array[float],
    directions: wp.array[wp.vec3],
    reactions: wp.array[wp.spatial_vector],
    residual: wp.array[wp.spatial_vector],
    sdf: wp.array[float],
    witnesses: wp.array[wp.vec3],
    radius: float,
    lower: wp.vec3,
    upper: wp.vec3,
    phase: wp.array[int],
    history: wp.array2d[float],
    latest: wp.array[float],
    first_bad: wp.array[int],
    failure_pose: wp.array[wp.transform],
    failure_depth: float,
    pose_stride: int,
    pose_history: wp.array2d[wp.transform],
):
    step = counter[0]
    count = lengths.shape[0]
    worst, cap_min, index = float(1.0e10), float(1.0e10), int(0)
    for i in range(sdf.shape[0]):
        if sdf[i] < worst:
            worst, index = float(sdf[i]), i
        if i < count:
            cap_min = wp.min(cap_min, sdf[i])
    gap = float(0.0)
    for i in range(count + 1):
        left = wp.transform_get_translation(poses[0])
        right = wp.transform_point(poses[2], wp.vec3(0, 0, -0.5 * lengths[0]))
        if i > 0 and i < count:
            left = wp.transform_point(poses[i + 1], wp.vec3(0, 0, 0.5 * lengths[i - 1]))
            right = wp.transform_point(poses[i + 2], wp.vec3(0, 0, -0.5 * lengths[i]))
        elif i == count:
            left = wp.transform_point(poses[count + 1], wp.vec3(0, 0, 0.5 * lengths[count - 1]))
            right = wp.transform_get_translation(poses[1])
        gap = wp.max(gap, wp.length(left - right))
    max_y = float(0.0)
    for i in range(poses.shape[0]):
        max_y = wp.max(max_y, wp.abs(poses[i][1]))
    chord, _fraction = segment_box_minimum(
        wp.transform_get_translation(poses[0]), wp.transform_get_translation(poses[1]), lower, upper
    )
    history[step, 0] = float(step + 1) * dt
    history[step, 1] = command[0]
    history[step, 2] = q[0]
    history[step, 3] = q[1]
    for i in range(2):
        history[step, 4 + i] = -wp.dot(wp.spatial_top(reactions[i]), directions[i])
        history[step, 6 + i] = wp.length(wp.spatial_top(reactions[i]))
        for axis in range(3):
            history[step, 20 + 3 * i + axis] = reactions[i][axis]
    history[step, 8] = wp.max(0.0, radius - worst)
    history[step, 9] = wp.max(0.0, radius - cap_min)
    history[step, 10] = cap_min
    history[step, 11] = gap
    history[step, 12] = wp.max(wp.length(wp.spatial_top(residual[0])), wp.length(wp.spatial_top(residual[1])))
    history[step, 13] = wp.max(wp.length(wp.spatial_bottom(residual[0])), wp.length(wp.spatial_bottom(residual[1])))
    for axis in range(3):
        history[step, 14 + axis] = witnesses[index][axis]
    history[step, 17] = max_y
    history[step, 18] = chord
    history[step, 19] = float(phase[0])
    for j in range(26):
        latest[j] = history[step, j]
    if history[step, 8] >= failure_depth and step < first_bad[0]:
        first_bad[0] = step
        for i in range(poses.shape[0]):
            failure_pose[i] = poses[i]
    if (step + 1) % pose_stride == 0:
        frame = (step + 1) // pose_stride
        for i in range(poses.shape[0]):
            pose_history[frame, i] = poses[i]
    counter[0] = step + 1


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        self.sim_time, self.executed_steps = 0.0, 0
        self.graph = None
        self._validate()
        self.pose_stride = max(1, round(1.0 / (args.fps * args.dt)))
        self.frame_dt = self.pose_stride * args.dt
        self._make_schedule()
        self._build()
        self._allocate()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.43, -0.8, 0.32), pitch=-17, yaw=111)
        self._capture()

    def _validate(self):
        a = self.args
        positive = (
            a.side,
            a.radius,
            a.dt,
            a.speed,
            a.preload_speed,
            a.hold_time,
            a.seating_hold,
            a.clearance,
            a.axial_rigidity,
            a.shear_rigidity,
            a.clamp_mass,
            a.drive_stiffness,
            a.clamp_stiffness,
            a.contact_stiffness,
            a.density,
        )
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Geometry, time, loading speed, masses and stiffnesses must be finite and positive.")
        if a.segments < 8 or a.segments % 2 or a.iterations < 1 or a.coupling_iterations < 2:
            raise ValueError("Require an even segment count >=8, positive VBD sweeps and >=2 coupling trials.")
        if a.radius >= 0.05 * a.side or not math.isfinite(a.preload) or a.preload < 0 or not a.levels or a.fps < 1:
            raise ValueError("Require radius <0.05*side, nonnegative preload and at least one load level.")
        if any(not math.isfinite(v) or v <= 0 for v in a.levels) or any(np.diff(a.levels) <= 0):
            raise ValueError("Load levels must be finite, positive and strictly increasing [m per clamp].")
        for value in (
            a.bend_rigidity,
            a.twist_rigidity,
            a.contact_damping,
            a.friction,
            a.material_damping,
            a.bend_damping,
            a.drive_damping,
            a.soft_tolerance,
            a.gravity,
            a.contact_gap,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Damping, friction, angular rigidities and soft tolerance must be finite and nonnegative."
                )
        if a.failure_depth is None:
            a.failure_depth = 1.1 * a.radius
        if a.failure_depth <= max(a.soft_tolerance, a.radius) or not math.isfinite(a.failure_depth):
            raise ValueError("Clear penetration depth must exceed both the radius and soft-contact tolerance [m].")

    def _make_schedule(self):
        args = self.args
        rows, labels = [], []
        time, position = 0.0, 0.0

        def append(target, duration, label):
            nonlocal time, position
            rows.append((time, time + duration, position, target - position))
            labels.append(label)
            time, position = time + duration, target

        if args.preload > 0:
            append(args.preload, 1.875 * args.preload / args.preload_speed, "seat_ramp")
        append(position, args.seating_hold, "seat_hold")
        for level in args.levels:
            target = args.preload + level
            append(target, 1.875 * (target - position) / args.speed, f"ramp_{level:g}m")
            append(target, args.hold_time, f"hold_{level:g}m")
        self.schedule_host, self.phase_labels = np.asarray(rows, dtype=np.float32), labels
        self.total_steps = int(math.ceil(time / args.dt / self.pose_stride)) * self.pose_stride
        self.total_time = self.total_steps * args.dt

    def _build(self):
        args = self.args
        points, directions = initial_path(args.side, args.radius, args.clearance, args.segments)
        self.lower = np.array([0.0, -args.side / 2, -args.side])
        self.upper = np.array([args.side, args.side / 2, 0.0])
        self.initial_gap = min(
            segment_box_minimum_host(p, q, self.lower, self.upper)[0] - args.radius for p, q in pairwise(points)
        )
        if self.initial_gap < 0:
            raise ValueError(f"Initial cable penetrates the cube: gap={self.initial_gap} m.")
        if segment_box_minimum_host(points[0], points[-1], self.lower, self.upper)[0] >= 0:
            raise ValueError("The endpoint chord must pass through the cube interior.")
        rod = newton.Rod(points, radius=args.radius)
        rod.compute_frames()
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        rotations = rod.quaternions
        robot = newton.ModelBuilder(gravity=(0, 0, 0))
        clamp_poses = []
        for side, index in enumerate((0, -1)):
            pose = wp.transform(wp.vec3(points[index]), wp.quat(rotations[index]))
            clamp_poses.append(pose)
            body = robot.add_link(
                xform=pose, mass=args.clamp_mass, inertia=wp.diag(wp.vec3(0.001)), label=f"clamp_{side}"
            )
            joint = robot.add_joint_prismatic(
                -1,
                body,
                parent_xform=pose,
                axis=wp.vec3(0, 0, -1 if side == 0 else 1),
                target_ke=args.drive_stiffness,
                target_kd=args.drive_damping,
                limit_lower=-100,
                limit_upper=100,
                armature=0.0,
            )
            robot.add_articulation([joint])
        self.robot_model = robot.finalize()
        self.robot_state = self.robot_model.state()
        newton.eval_fk(self.robot_model, self.robot_state.joint_q, self.robot_state.joint_qd, self.robot_state)
        self.robot_solver = SolverFeatherstone(self.robot_model)
        self.control = self.robot_model.control()
        builder = newton.ModelBuilder(gravity=(0, 0, -args.gravity))
        SolverVBD.register_custom_attributes(builder)
        visual = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        for side, pose in enumerate(clamp_poses):
            body = builder.add_link(xform=pose, is_kinematic=True, label=f"clamp_proxy_{side}")
            builder.add_shape_box(body, hx=0.012, hy=0.015, hz=0.009, cfg=visual, color=(0.15, 0.55, 0.3))
        cfg = builder.ShapeConfig(
            density=0,
            ke=args.contact_stiffness,
            kd=args.contact_damping,
            mu=args.friction,
            margin=0.0,
            gap=args.contact_gap,
        )
        for i, length in enumerate(lengths):
            mass = args.density * np.pi * args.radius**2 * length
            inertia = mass * np.array(
                [length**2 / 12 + args.radius**2 / 4, length**2 / 12 + args.radius**2 / 4, args.radius**2 / 2]
            )
            body = builder.add_link(
                xform=wp.transform(wp.vec3(0.5 * (points[i] + points[i + 1])), wp.quat(rotations[i])),
                mass=float(mass),
                inertia=wp.mat33(np.diag(inertia)),
                label=f"cable_{i}",
            )
            builder.add_shape_capsule(
                body, radius=args.radius, half_height=float(length / 2), cfg=cfg, color=(0.1, 0.4, 0.9)
            )
        joints = []
        for i in range(args.segments + 1):
            if i == 0:
                parent, child, rp, rc, rotation = 0, 2, 0.0, -lengths[0] / 2, wp.quat_identity()
            elif i == args.segments:
                parent, child, rp, rc = 1, args.segments + 1, 0.0, lengths[-1] / 2
                rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi)
            else:
                parent, child, rp, rc, rotation = i + 1, i + 2, lengths[i - 1] / 2, -lengths[i] / 2, wp.quat_identity()
            dual = (
                lengths[0] / 2
                if i == 0
                else lengths[-1] / 2
                if i == args.segments
                else (lengths[i - 1] + lengths[i]) / 2
            )
            boundary = i in (0, args.segments)
            joints.append(
                builder.add_joint_rod(
                    parent,
                    child,
                    parent_xform=wp.transform(wp.vec3(0, 0, float(rp)), rotation),
                    child_xform=wp.transform(wp.vec3(0, 0, float(rc)), rotation),
                    stretch_stiffness=args.clamp_stiffness if boundary else args.axial_rigidity / dual,
                    shear_stiffness=args.clamp_stiffness if boundary else args.shear_rigidity / dual,
                    bend_stiffness=args.bend_rigidity / dual,
                    twist_stiffness=args.twist_rigidity / dual,
                    stretch_damping=args.material_damping,
                    shear_damping=args.material_damping,
                    bend_damping=args.bend_damping,
                    twist_damping=args.bend_damping,
                    custom_attributes={"vbd:cosserat_enabled": True},
                )
            )
        builder.add_articulation(joints[:-1])
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(args.side / 2, 0, -args.side / 2)),
            hx=args.side / 2,
            hy=args.side / 2,
            hz=args.side / 2,
            cfg=cfg,
            color=(0.55, 0.58, 0.62),
            label="sharp_cube",
        )
        builder.color()
        self.model = builder.finalize()
        initial = self.model.body_q.numpy()
        # A straight stress-free material, initialized in a bent configuration.
        rest = initial.copy()
        rest[:, 3:] = [0, 0, 0, 1]
        self.model.body_q.assign(rest)
        self.solver = _ClampedCableSolver(
            self.model,
            iterations=args.iterations,
            rigid_compliant_alm=True,
            cosserat_self_contact=True,
            cosserat_gradient_mode="off",
            cosserat_contact_mode="newton",
            cosserat_plasticity="off",
            rigid_body_contact_buffer_size=64,
        )
        self.solver.endpoint_joints = wp.array([joints[0], joints[-1]], dtype=int)
        self.state_0 = self.model.state()
        self.state_0.body_q.assign(initial)
        self.solver.reset(self.state_0, flags=0)
        self.coupling = FrankaCableCoupling(
            self.robot_model,
            self.model,
            self.robot_solver,
            self.solver,
            iterations=args.coupling_iterations,
            relaxation=0.5,
            relaxation_bounds=(1.0e-6, 1.0),
        )
        self.lengths_host, self.directions_host = lengths, directions
        self.initial_poses = initial.copy()

    def _allocate(self):
        self.schedule = wp.array(self.schedule_host, dtype=wp.vec4)
        self.lengths = wp.array(self.lengths_host, dtype=float)
        self.directions = wp.array(self.directions_host, dtype=wp.vec3)
        self.counter, self.phase = wp.zeros(1, dtype=int), wp.zeros(1, dtype=int)
        self.first_bad = wp.full(1, self.total_steps, dtype=int)
        self.failure_pose = wp.empty(self.model.body_count, dtype=wp.transform)
        self.measurements = wp.zeros((self.total_steps, len(COLUMNS)), dtype=float)
        self.latest = wp.zeros(len(COLUMNS), dtype=float)
        self.sdf = wp.empty(2 * self.args.segments + 1, dtype=float)
        self.witnesses = wp.empty(self.sdf.size, dtype=wp.vec3)
        self.pose_history = wp.empty(
            (self.total_steps // self.pose_stride + 1, self.model.body_count), dtype=wp.transform
        )
        wp.copy(self.pose_history[0], self.state_0.body_q)

    def _substep(self):
        wp.launch(
            _commands,
            1,
            inputs=[self.counter, self.args.dt, self.schedule],
            outputs=[self.control.joint_target_q, self.control.joint_target_qd, self.phase],
        )
        robot, cable, reactions, _targets, residual = self.coupling.step(
            self.robot_state, self.state_0, self.control, self.args.dt
        )
        self.robot_state.assign(robot)
        self.state_0.assign(cable)
        wp.launch(
            _audit_segments,
            self.sdf.size,
            inputs=[self.state_0.body_q, self.lengths, wp.vec3(self.lower), wp.vec3(self.upper)],
            outputs=[self.sdf, self.witnesses],
        )
        wp.launch(
            _record_step,
            1,
            inputs=[
                self.counter,
                self.args.dt,
                self.state_0.body_q,
                self.lengths,
                self.robot_state.joint_q,
                self.control.joint_target_q,
                self.directions,
                reactions,
                residual,
                self.sdf,
                self.witnesses,
                self.args.radius,
                wp.vec3(self.lower),
                wp.vec3(self.upper),
                self.phase,
                self.measurements,
                self.latest,
                self.first_bad,
                self.failure_pose,
                self.args.failure_depth,
                self.pose_stride,
                self.pose_history,
            ],
        )

    def _capture(self):
        if not self.model.device.is_cuda or self.args.no_graph:
            return
        robot, cable = self.coupling.snapshot(self.robot_state, self.state_0)
        self._substep()
        self.robot_state.assign(robot)
        self.state_0.assign(cable)
        self.solver.reset(self.state_0, flags=0)
        self.counter.zero_()
        self.first_bad.fill_(self.total_steps)
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
        self.graph = capture.graph

    def step(self):
        if self.executed_steps >= self.total_steps:
            return
        count = min(self.pose_stride, self.total_steps - self.executed_steps)
        for _ in range(count):
            if self.graph is None:
                self._substep()
            else:
                wp.capture_launch(self.graph)
        self.executed_steps += count
        self.sim_time = self.executed_steps * self.args.dt
        self.solver.check_cosserat_status()
        if self.executed_steps == self.total_steps and self.args.output:
            self.save_report()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Require a complete, finite dynamic run before interpreting penetration."""
        if self.executed_steps < self.total_steps:
            raise AssertionError("The prescribed loading and holding sequence is incomplete.")
        values = self.measurements.numpy()[: self.executed_steps]
        if not np.isfinite(values).all():
            raise AssertionError("The dynamic run contains nonfinite measurements.")
        if np.any(values[:, 18] >= 0):
            raise AssertionError("The actual clamp chord no longer crosses the cube.")

    def save_report(self):
        path = Path(self.args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.measurements.numpy()[: self.executed_steps].astype(np.float64)
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(self.args).items()}
        report = {
            "settings": settings,
            "columns": COLUMNS,
            "device": str(self.model.device),
            "dynamic_clamps": True,
            "coupling": "bidirectional Featherstone/VBD with endpoint material reactions",
            "initial_min_surface_gap_m": self.initial_gap,
            "phase_labels": self.phase_labels,
            "schedule": self.schedule_host.tolist(),
            "steps": self.executed_steps,
            "max_penetration_m": float(data[:, 8].max()),
            "history_file": path.with_suffix(".npz").name,
        }
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        frames = self.executed_steps // self.pose_stride + 1
        np.savez_compressed(
            path.with_suffix(".npz"),
            measurements=data,
            poses=self.pose_history.numpy()[:frames],
            times=np.arange(frames) * self.frame_dt,
            lengths=self.lengths_host,
            radius=self.args.radius,
            lower=self.lower,
            upper=self.upper,
            first_failure_poses=self.failure_pose.numpy()
            if int(self.first_bad.numpy()[0]) < self.executed_steps
            else np.empty((0, 7)),
            first_failure_step=int(self.first_bad.numpy()[0]),
        )
        return report, data

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1000000)
        parser.add_argument(
            "--view", choices=("overview", "edge"), default="overview", help="Initial live camera view."
        )
        parser.add_argument(
            "--clamps",
            choices=("franka", "slider"),
            default="franka",
            help="Dynamic friction grippers or ideal attached sliders.",
        )
        parser.add_argument("--grasp-time", type=float, default=0.6)
        parser.add_argument("--finger-position", type=float, default=0.0005)
        parser.add_argument("--finger-stiffness", type=float, default=30000.0)
        parser.add_argument("--finger-damping", type=float, default=50.0)
        parser.add_argument("--finger-friction", type=float, default=2.0)
        parser.add_argument("--arm-stiffness", type=float, default=12000.0)
        parser.add_argument("--arm-damping", type=float, default=150.0)
        parser.add_argument("--grip-tail", type=float, default=0.018, help="Free cable beyond each pinch [m].")
        parser.add_argument("--side", type=float, default=0.2)
        parser.add_argument("--radius", type=float, default=0.003)
        parser.add_argument("--clearance", type=float, default=0.001)
        parser.add_argument("--segments", type=int, default=32)
        parser.add_argument("--dt", type=float, default=1.0 / 2400, help="Physical time step [s].")
        parser.add_argument("--fps", type=int, default=30, help="Saved trajectory rate [Hz].")
        parser.add_argument("--iterations", type=int, default=16)
        parser.add_argument("--coupling-iterations", type=int, default=4)
        parser.add_argument(
            "--levels", type=float, nargs="+", default=[0.002], help="Additional outward displacement per clamp [m]."
        )
        parser.add_argument(
            "--preload", type=float, default=0.002, help="Slow initial seating displacement per clamp [m]."
        )
        parser.add_argument("--preload-speed", type=float, default=0.002, help="Peak seating speed [m/s].")
        parser.add_argument("--speed", type=float, default=0.01, help="Peak loading speed per clamp [m/s].")
        parser.add_argument("--seating-hold", type=float, default=0.3)
        parser.add_argument("--hold-time", type=float, default=0.5)
        parser.add_argument("--contact-stiffness", type=float, default=1.0e5)
        parser.add_argument("--contact-damping", type=float, default=150.0)
        parser.add_argument("--contact-gap", type=float, default=0.0005)
        parser.add_argument("--friction", type=float, default=0.6)
        parser.add_argument(
            "--axial-rigidity", type=float, default=1000.0, help="EA [N]; joint stiffness is EA/dual length."
        )
        parser.add_argument("--shear-rigidity", type=float, default=800.0, help="GA [N].")
        parser.add_argument("--bend-rigidity", type=float, default=1.0e-4, help="EI [N m^2].")
        parser.add_argument("--twist-rigidity", type=float, default=5.0e-5, help="GJ [N m^2].")
        parser.add_argument("--material-damping", type=float, default=1.0)
        parser.add_argument("--bend-damping", type=float, default=0.0001)
        parser.add_argument("--density", type=float, default=1000.0)
        parser.add_argument(
            "--gravity", type=float, default=0.0, help="Gravity magnitude [m/s^2]; zero isolates tension."
        )
        parser.add_argument("--clamp-mass", type=float, default=1.0)
        parser.add_argument("--clamp-stiffness", type=float, default=1.0e6, help="Endpoint attachment stiffness [N/m].")
        parser.add_argument("--drive-stiffness", type=float, default=1.0e5)
        parser.add_argument("--drive-damping", type=float, default=650.0)
        parser.add_argument("--soft-tolerance", type=float, default=0.0003, help="Allowed surface indentation [m].")
        parser.add_argument("--failure-depth", type=float, help="Clear penetration threshold [m], default 1.1*radius.")
        parser.add_argument("--no-graph", action="store_true")
        parser.add_argument("--output", type=Path, default=Path("runs/cube_edge.json"))
        return parser


def create_example(viewer, args):
    """Use two massive Frankas by default; retain sliders for the original benchmark."""
    if args.clamps == "franka":
        from cable_sim.examples.cable._cube_edge_franka import DualFrankaExample  # noqa: PLC0415

        return DualFrankaExample(viewer, args)
    return Example(viewer, args)


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = create_example(viewer, args)
    args.num_frames = min(args.num_frames, example.total_steps // example.pose_stride)
    if hasattr(viewer, "num_frames"):
        viewer.num_frames = args.num_frames
    newton.examples.run(example, args)
