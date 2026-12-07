# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Two Frankas grasp, lift, bend and release a Cosserat cable.

Migrates the legacy dual-Franka tabletop task to the experimental Cosserat
contact solver. The URDF supplies the visuals and finger collision boxes;
friction holds the fully dynamic cable. Featherstone integrates the robot joints
with PD commands and contact reactions corrected within each substep. Robot gravity is ideally
compensated (zero robot gravity); cable gravity remains active. Robot/environment
collisions are omitted. No endpoint attachment is used.

Run: python -m cable_sim.examples dual_franka_rope_bending
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from cable_sim.examples.cable._config import (
    add_contact_mode,
    add_gradient_mode,
    add_material_modes,
    material_attributes,
    resolve_material_modes,
)
from cable_sim.examples.cable._franka_coupling import CapturedCouplingSegment, FrankaCableCoupling, checkpointed_rollout
from cable_sim.solvers import SolverFeatherstone, SolverVBD

# Joint poses from the legacy kinematic dual-Franka lift/bend example [rad, m].
LOWER_Q = [0.0000345, -0.3663226, 0.0, -2.0404795, 0.0, 2.1113313, 0.7559339, 0.04, 0.04]
LIFT_Q = [0.0, -0.4, 0.0, -1.8, 0.0, 2.4, 0.75, 0.04, 0.04]
BEND_Q = [
    [0.037466, -0.142931, 0.051896, -1.516579, 0.006356, 2.667179, 0.750012, 0.04, 0.04],
    [0.037882, -0.142927, 0.051510, -1.516574, 0.006630, 2.667169, 0.750169, 0.04, 0.04],
]
PHASES = ("close", "lift", "bend", "hold", "release", "settle")
DURATIONS = np.array([0.6, 1.2, 1.8, 0.6, 0.6, 1.2])


def _smooth(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


@wp.kernel
def _joint_targets(
    lower: wp.array[float],
    lift_delta: wp.array[float],
    bend_delta: wp.array[float],
    amplitudes: wp.array[float],
    lift: float,
    bend: float,
    opening: float,
    result: wp.array[float],
):
    i = wp.tid()
    if i % 9 >= 7:
        result[i] = opening
    else:
        result[i] = lower[i] + lift * amplitudes[0] * lift_delta[i] + bend * amplitudes[1] * bend_delta[i]


@wp.kernel
def _sampled_joint_targets(
    lower: wp.array[float],
    lift_delta: wp.array[float],
    bend_delta: wp.array[float],
    amplitudes: wp.array[float],
    schedule: wp.array[wp.vec3],
    step: int,
    result: wp.array[float],
):
    i = wp.tid()
    command = schedule[step]
    if i % 9 >= 7:
        result[i] = command[2]
    else:
        result[i] = lower[i] + command[0] * amplitudes[0] * lift_delta[i] + command[1] * amplitudes[1] * bend_delta[i]


@wp.kernel
def _height_loss(
    poses: wp.array[wp.transform], reference: wp.array[wp.transform], begin: int, count: int, loss: wp.array[float]
):
    i = wp.tid()
    height = wp.transform_get_translation(poses[begin + i])[2] - wp.transform_get_translation(reference[begin + i])[2]
    wp.atomic_add(loss, 0, height / float(count))


@wp.kernel
def _trajectory_loss(
    poses: wp.array[wp.transform],
    reference: wp.array[wp.transform],
    begin: int,
    count: int,
    steps: int,
    loss: wp.array[wp.float64],
):
    i = wp.tid()
    height = wp.float64(poses[begin + i][2]) - wp.float64(reference[begin + i][2])
    wp.atomic_add(loss, 0, height / wp.float64(count * steps))


@wp.kernel
def _sampled_trajectory_loss(
    poses: wp.array[wp.transform],
    reference: wp.array[wp.transform],
    begin: int,
    count: int,
    steps: wp.array[int],
    loss: wp.array[wp.float64],
):
    i = wp.tid()
    height = wp.float64(poses[begin + i][2]) - wp.float64(reference[begin + i][2])
    wp.atomic_add(loss, 0, height / wp.float64(count * steps[0]))


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.args = args
        resolve_material_modes(args)
        args.elastic = args.plasticity == "off"
        if args.contact_mode == "newton":
            if args.gradient_mode not in ("auto", "off") or args.check_gradients:
                raise ValueError("--contact-mode newton supports --gradient-mode off/auto and no --check-gradients.")
            args.gradient_mode = "off"
        if args.check_gradients and args.gradient_mode in ("off", "frozen-contact"):
            raise ValueError("--check-gradients requires --gradient-mode auto or full (exact contact derivatives).")
        if args.iterations is None:
            args.iterations = 32 if args.elastic else 16
        if args.substeps is None:
            args.substeps = 40 if args.contact_mode == "newton" else 12
        if args.closed_finger_position is None:
            args.closed_finger_position = 0.003 if args.contact_mode == "newton" else 0.005
        self.fps = 30
        self.frame_dt = 1.0 / self.fps
        self.sim_dt = self.frame_dt / args.substeps
        self.sim_time = 0.0
        self.ends = np.cumsum(DURATIONS)
        self.snapshots = {}
        self._captured_segments = {}
        self.gradient_checks = []
        self.max_target_error = 0.0
        self.max_joint_gap = 0.0
        self.max_reaction_force = 0.0
        self.max_coupling_force_residual = 0.0
        self.max_coupling_torque_residual = 0.0
        self.grasp_samples = 0
        self.min_grasp_force = np.full(4, np.inf)
        self.first_grasp_loss = None
        self._build()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(1.2, -2.3, 1.25), pitch=-20.0, yaw=126.0)
        self._record("initial")

    def _build(self):
        args = self.args
        if args.segments < 8 or args.substeps < 1 or args.iterations < 1:
            raise ValueError("Require at least 8 cable segments and positive substeps/iterations.")
        if not 0.0 < args.closed_finger_position < 0.04 or args.friction < 0:
            raise ValueError("Require finger position in (0, 0.04) m and nonnegative friction.")
        if args.contact_mode == "newton" and (
            not np.isfinite(args.native_contact_stiffness)
            or args.native_contact_stiffness <= 0
            or not np.isfinite(args.native_contact_damping)
            or args.native_contact_damping < 0
        ):
            raise ValueError("Native contact stiffness must be positive and damping nonnegative, both finite.")
        robot = newton.ModelBuilder(gravity=(0, 0, 0))
        asset = Path(__file__).resolve().parents[2] / "assets/franka_emika_panda"
        if not (asset / "urdf/fr3_franka_hand.urdf").is_file():
            asset = newton.utils.download_asset("franka_emika_panda")
        for side, x in enumerate((-0.7, 0.7)):
            arm = newton.ModelBuilder(gravity=(0, 0, 0))
            arm.add_urdf(
                asset / "urdf/fr3_franka_hand.urdf",
                xform=wp.transform(wp.vec3(x, -0.5, -0.1), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), side * np.pi)),
                floating=False,
                collapse_fixed_joints=True,
                enable_self_collisions=False,
            )
            if arm.joint_coord_count != 9:
                raise ValueError("This trajectory requires a Franka with seven arm and two finger coordinates.")
            arm.joint_q[:] = LOWER_Q
            # Both fingers receive independent symmetric commands; no in-place mimic update.
            for joint in range(arm.joint_count):
                arm.set_joint_mimic(joint, None)
            for dof in range(9):
                arm.joint_armature[dof] = 0.1
                arm.joint_target_ke[dof] = 600.0 if dof < 7 else 3000.0
                arm.joint_target_kd[dof] = 12.0 if dof < 7 else 20.0
                arm.joint_limit_ke[dof] = 1000.0
                arm.joint_limit_kd[dof] = 10.0
            robot.add_builder(arm, label_prefix=("left", "right")[side])
        self.robot_model = robot.finalize()
        self.robot_state = self.robot_model.state()
        self.robot_solver = SolverFeatherstone(self.robot_model)
        self.robot_control = self.robot_model.control()
        newton.eval_fk(self.robot_model, self.robot_model.joint_q, self.robot_model.joint_qd, self.robot_state)
        robot_poses = self.robot_state.body_q.numpy().copy()
        self.robot_count = robot.body_count
        self.fingers = [i for i, name in enumerate(robot.body_label) if "finger" in name]
        self.lower = wp.array(LOWER_Q * 2, dtype=float)
        self.lift_delta = wp.array(np.tile(np.array(LIFT_Q) - LOWER_Q, 2), dtype=float)
        self.bend_delta = wp.array((np.array(BEND_Q) - LIFT_Q).flatten(), dtype=float)
        self.amplitudes = wp.array([1.0, 1.0], dtype=float, requires_grad=args.check_gradients)

        builder = newton.ModelBuilder()
        SolverVBD.register_custom_attributes(builder)
        for i, (name, pose) in enumerate(zip(robot.body_label, robot_poses, strict=True)):
            builder.add_link(xform=wp.transform(*pose), com=robot.body_com[i], is_kinematic=True, label=name)
        native = args.contact_mode == "newton"
        contact_cfg = builder.ShapeConfig(
            density=0,
            ke=args.native_contact_stiffness if native else 150,
            kd=args.native_contact_damping if native else 0.03,
            mu=args.friction,
            gap=0.003,
        )
        pads = []
        for i in range(robot.shape_count):
            body = robot.shape_body[i]
            visible = bool(robot.shape_flags[i] & int(newton.ShapeFlags.VISIBLE))
            # Keep all visual meshes and the URDF rubber-tip boxes only.
            pad = (
                body in self.fingers
                and robot.shape_type[i] == newton.GeoType.BOX
                and abs(robot.shape_transform[i][2] - 0.04525) < 1e-5
            )
            if not visible and not pad:
                continue
            cfg = contact_cfg.copy()
            cfg.has_shape_collision = pad
            cfg.has_particle_collision = False
            cfg.is_visible = visible
            shape = builder.add_shape(
                body=body,
                type=robot.shape_type[i],
                xform=robot.shape_transform[i],
                scale=robot.shape_scale[i],
                src=robot.shape_source[i],
                color=robot.shape_color[i],
                cfg=cfg,
                label=robot.shape_label[i],
            )
            if pad:
                pads.append(shape)
        if len(pads) != 4:
            raise ValueError("Expected four rubber-tip collision boxes in the Franka asset.")
        self.pad_shapes = np.array(pads)
        tips = (
            np.array([wp.transform_point(wp.transform(*robot_poses[b]), wp.vec3(0, 0, 0.04525)) for b in self.fingers])
            .reshape(2, 2, 3)
            .mean(axis=1)
        )
        self.grasp_centers = tips
        self.cable_radius = radius = 0.004
        start, end = tips.copy()
        start[0] -= 0.012
        end[0] += 0.012
        self.segment_length = float(np.linalg.norm(end - start) / args.segments)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)
        self.cable_begin = builder.body_count
        joints = []
        for i in range(args.segments):
            center = start + (i + 0.5) / args.segments * (end - start)
            body = builder.add_link(
                xform=wp.transform(wp.vec3(center), rotation),
                mass=0.001,
                inertia=wp.diag(wp.vec3(1.1e-6, 1.1e-6, 1.1e-6)),
                label=f"cable_{i}",
            )
            builder.add_shape_capsule(
                body, radius=radius, half_height=self.segment_length / 2, cfg=contact_cfg, color=(0.1, 0.35, 0.85)
            )
            if i:
                joints.append(
                    builder.add_joint_rod(
                        body - 1,
                        body,
                        parent_xform=wp.transform(wp.vec3(0, 0, self.segment_length / 2)),
                        child_xform=wp.transform(wp.vec3(0, 0, -self.segment_length / 2)),
                        stretch_stiffness=2000,
                        shear_stiffness=500,
                        bend_stiffness=0.008,
                        twist_stiffness=0.004,
                        bend_damping=0.002,
                        custom_attributes=material_attributes(args),
                    )
                )
        builder.add_articulation(joints)
        self.table_top = float(start[2] - radius - 0.004)
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0, -0.5, self.table_top - 0.02)),
            hx=0.3,
            hy=0.22,
            hz=0.02,
            cfg=contact_cfg,
            color=(0.55, 0.42, 0.3),
        )
        visual_cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        for x in (-0.26, 0.26):
            for y in (-0.68, -0.32):
                height = self.table_top - 0.04
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(x, y, height / 2)),
                    hx=0.015,
                    hy=0.015,
                    hz=height / 2,
                    cfg=visual_cfg,
                    color=(0.3, 0.3, 0.32),
                )
        builder.add_ground_plane(cfg=visual_cfg)
        builder.color()
        self.model = builder.finalize()
        self.solver = SolverVBD(
            self.model,
            iterations=args.iterations,
            rigid_compliant_alm=True,
            cosserat_self_contact=True,
            cosserat_static_friction=True,
            cosserat_friction_anchor_memory=False,
            cosserat_sdf_smoothing=args.sdf_smoothing,
            cosserat_gradient_mode=args.gradient_mode,
            cosserat_contact_mode=args.contact_mode,
            cosserat_plasticity=args.plasticity,
            cosserat_stiffness=args.cosserat_stiffness,
        )
        self.state_0 = self.model.state()
        self.targets = wp.empty_like(self.model.body_q)
        self.wrenches = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)
        self.coupling = FrankaCableCoupling(
            self.robot_model,
            self.model,
            self.robot_solver,
            self.solver,
            iterations=args.coupling_iterations,
            relaxation=0.02 if native else 0.5,
            relaxation_bounds=(0.000001 if native else 0.1, 1.0),
        )
        self.solver.reset(self.state_0, flags=0)
        self.initial_state = self.coupling.snapshot(self.robot_state, self.state_0)
        self.initial_centers = self.state_0.body_q.numpy()[self.cable_begin :, :3].copy()

    def _schedule(self, time):
        close = _smooth(time / DURATIONS[0])
        lift = _smooth((time - self.ends[0]) / DURATIONS[1])
        bend = _smooth((time - self.ends[1]) / DURATIONS[2])
        release = _smooth((time - self.ends[3]) / DURATIONS[4])
        # Withdraw the open hands during settling so a released cable cannot
        # remain draped over a stationary fingertip.
        bend *= 1.0 - _smooth((time - self.ends[4]) / DURATIONS[5])
        opening = 0.04 + (self.args.closed_finger_position - 0.04) * close * (1 - release)
        return lift, bend, opening

    def step(self):
        if self.sim_time >= self.ends[-1] - 1e-8:
            return
        for substep in range(self.args.substeps):
            time = self.sim_time + (substep + 1) * self.sim_dt
            wp.launch(
                _joint_targets,
                self.robot_model.joint_coord_count,
                inputs=[self.lower, self.lift_delta, self.bend_delta, self.amplitudes, *self._schedule(time)],
                outputs=[self.robot_control.joint_target_q],
            )
            self.robot_state, self.state_0, self.wrenches, self.targets, residual = self.coupling.step(
                self.robot_state, self.state_0, self.robot_control, self.sim_dt
            )
            residual = residual.numpy()[: self.robot_count]
            if not np.isfinite(residual).all():
                raise AssertionError("Non-finite robot/cable coupling residual.")
            self.max_coupling_force_residual = max(
                self.max_coupling_force_residual, float(np.linalg.norm(residual[:, :3], axis=1).max())
            )
            self.max_coupling_torque_residual = max(
                self.max_coupling_torque_residual, float(np.linalg.norm(residual[:, 3:], axis=1).max())
            )
            forces = np.linalg.norm(self.wrenches.numpy()[self.fingers, :3], axis=1)
            self.max_reaction_force = max(self.max_reaction_force, float(forces.max()))
            self._monitor_grasp(time, forces)
        self.sim_time += self.frame_dt
        q = self.state_0.body_q.numpy()
        if not np.isfinite(q).all():
            raise AssertionError("Non-finite cable or robot state.")
        self.max_target_error = max(
            self.max_target_error,
            float(
                np.linalg.norm(q[: self.robot_count, :3] - self.targets.numpy()[: self.robot_count, :3], axis=1).max()
            ),
        )
        ends = np.array(
            [
                [
                    wp.transform_point(wp.transform(*pose), wp.vec3(0, 0, sign * self.segment_length / 2))
                    for sign in (-1, 1)
                ]
                for pose in q[self.cable_begin :]
            ]
        )
        self.max_joint_gap = max(self.max_joint_gap, float(np.linalg.norm(ends[1:, 0] - ends[:-1, 1], axis=1).max()))
        for name, end in zip(PHASES, self.ends, strict=True):
            if name not in self.snapshots and self.sim_time >= end - 1e-8:
                self._record(name)
        if self.args.check_gradients and not self.gradient_checks and self.sim_time >= self.ends[1] + 0.5:
            self.gradient_checks = self.check_gradients()
        if self.sim_time >= self.ends[-1] - 1e-8:
            self._save()

    def _monitor_grasp(self, time, forces):
        # Phase snapshots can miss a dropped grasp followed by recontact.
        # Monitor every substep after closure, stopping before commanded release.
        if self.ends[0] + 1e-8 < time <= self.ends[3] + 1e-8:
            if not np.isfinite(forces).all():
                raise AssertionError("Non-finite finger reaction force.")
            self.grasp_samples += 1
            self.min_grasp_force = np.minimum(self.min_grasp_force, forces)
            if self.first_grasp_loss is None and float(forces.min()) < 0.01:
                self.first_grasp_loss = {"time_s": time, "finger_force_norms_n": forces.tolist()}

    def _record(self, name):
        self.snapshots[name] = {
            "body_q": self.state_0.body_q.numpy().copy(),
            "plastic": self.state_0.vbd.cosserat_plastic.numpy().copy(),
            "finger_forces": self.wrenches.numpy()[self.fingers, :3].copy(),
        }

    def check_gradients(self):
        """Check eight coupled substeps from a fixed warm state against finite differences."""

        def evaluate(values, *, backward=False):
            amplitudes = wp.array(values, dtype=float, requires_grad=backward)
            current = self.model.state(requires_grad=backward)
            self.solver.reset(current, flags=0)
            current.assign(self.state_0)
            tape = wp.Tape()
            loss = wp.zeros(1, requires_grad=backward)
            robot_previous = self.robot_state
            with tape if backward else nullcontext():
                for i in range(8):
                    control = self.robot_model.control()
                    control.joint_target_q = wp.empty_like(control.joint_target_q, requires_grad=backward)
                    wp.launch(
                        _joint_targets,
                        self.robot_model.joint_coord_count,
                        inputs=[
                            self.lower,
                            self.lift_delta,
                            self.bend_delta,
                            amplitudes,
                            *self._schedule(self.sim_time + (i + 1) * self.sim_dt),
                        ],
                        outputs=[control.joint_target_q],
                    )
                    robot_previous, current, _, _, _ = self.coupling.step(
                        robot_previous, current, control, self.sim_dt, requires_grad=backward
                    )
                wp.launch(
                    _height_loss,
                    self.args.segments,
                    inputs=[current.body_q, self.state_0.body_q, self.cable_begin, self.args.segments],
                    outputs=[loss],
                )
            gradient = None
            if backward:
                tape.backward(loss)
                gradient = amplitudes.grad.numpy().copy()
                tape.zero()
            return float(loss.numpy()[0]), gradient

        _, gradient = evaluate([1.0, 1.0], backward=True)
        checks = []
        for i, name in enumerate(("lift", "bend")):
            for epsilon in (0.003, 0.001):
                plus, minus = np.ones(2), np.ones(2)
                plus[i] += epsilon
                minus[i] -= epsilon
                fd = (evaluate(plus)[0] - evaluate(minus)[0]) / (2 * epsilon)
                ad = float(gradient[i])
                checks.append(
                    {
                        "parameter": name,
                        "epsilon": epsilon,
                        "ad": ad,
                        "fd": fd,
                        "passed": bool(abs(ad) > 1e-7 and abs(ad - fd) <= max(2e-4, 0.05 * abs(fd))),
                    }
                )
        return checks

    def rollout(
        self,
        amplitudes,
        *,
        steps,
        checkpoint_interval=8,
        tape=None,
        initial=None,
        start_time=0.0,
        progress=None,
        use_cuda_graph=True,
        verify_replay=False,
    ):
        """Evaluate mean cable lift over a trajectory, with complete state replay.

        The initial state defaults to the ungrasped scene. Gradients cover both
        command amplitudes and the initial state; material parameters are fixed.
        Pass ``checkpoint_interval=None`` to record all steps for comparison.
        CUDA checkpoint segments cache forward, backward and zeroing graphs.
        Set ``use_cuda_graph=False`` for an eager reference. CPU uses eager
        replay. Cached workspaces are serial; complete backward before reusing
        them. Recreate the example after changing model/material configuration.
        ``verify_replay=True`` checks every checkpoint endpoint during backward
        and incurs host transfers; use it only for validation.
        """
        if initial is None:
            initial = self.initial_state
        if self.args.gradient_mode == "off":
            if tape is not None:
                raise ValueError("--gradient-mode off cannot compute a backward rollout.")
            # CUDA segments capture a Tape for reusable backward graphs.
            # Forward-only execution must not create those graphs.
            use_cuda_graph = False

        def advance(state, begin, end, local_tape):
            grad = local_tape is not None
            loss = wp.zeros(1, dtype=wp.float64, device=self.model.device, requires_grad=grad)
            robot, cable = state
            with local_tape if grad else nullcontext():
                for step in range(begin, end):
                    control = self.robot_model.control()
                    control.joint_target_q = wp.empty_like(control.joint_target_q, requires_grad=grad)
                    wp.launch(
                        _joint_targets,
                        self.robot_model.joint_coord_count,
                        inputs=[
                            self.lower,
                            self.lift_delta,
                            self.bend_delta,
                            amplitudes,
                            *self._schedule(start_time + (step + 1) * self.sim_dt),
                        ],
                        outputs=[control.joint_target_q],
                        device=self.model.device,
                    )
                    robot, cable, _, _, _ = self.coupling.step(robot, cable, control, self.sim_dt, requires_grad=grad)
                    wp.launch(
                        _trajectory_loss,
                        self.args.segments,
                        inputs=[cable.body_q, self.model.body_q, self.cable_begin, self.args.segments, steps],
                        outputs=[loss],
                        device=self.model.device,
                    )
            return (robot, cable), loss

        if checkpoint_interval is None:
            return advance(initial, 0, steps, tape)
        captured = None
        if use_cuda_graph and self.model.device.is_cuda:
            # Preserve the exact host schedule, including its double precision
            # phase boundaries; only the existing float32 kernel inputs move
            # into a runtime buffer so the graph works at any segment time.
            schedule = wp.array(
                [self._schedule(start_time + (step + 1) * self.sim_dt) for step in range(steps)],
                dtype=wp.vec3,
                device=self.model.device,
            )

            def get_segment(count):
                key = (count, self.sim_dt, self.solver.iterations, self.coupling.iterations)
                if key not in self._captured_segments:
                    samples = wp.empty(count, dtype=wp.vec3, device=self.model.device)
                    horizon = wp.full(1, steps, dtype=int, device=self.model.device)
                    wp.copy(samples, schedule, count=count)

                    def captured_advance(state, local_tape, parameters):
                        grad = local_tape is not None
                        loss = wp.zeros(1, dtype=wp.float64, device=self.model.device, requires_grad=grad)
                        robot, cable = state
                        with local_tape if grad else nullcontext():
                            for step in range(count):
                                control = self.robot_model.control()
                                control.joint_target_q = wp.empty_like(control.joint_target_q, requires_grad=grad)
                                wp.launch(
                                    _sampled_joint_targets,
                                    self.robot_model.joint_coord_count,
                                    inputs=[self.lower, self.lift_delta, self.bend_delta, parameters[0], samples, step],
                                    outputs=[control.joint_target_q],
                                    device=self.model.device,
                                )
                                robot, cable, _, _, _ = self.coupling.step(
                                    robot, cable, control, self.sim_dt, requires_grad=grad
                                )
                                wp.launch(
                                    _sampled_trajectory_loss,
                                    self.args.segments,
                                    inputs=[
                                        cable.body_q,
                                        self.model.body_q,
                                        self.cable_begin,
                                        self.args.segments,
                                        horizon,
                                    ],
                                    outputs=[loss],
                                    device=self.model.device,
                                )
                        return (robot, cable), loss

                    segment = CapturedCouplingSegment(self.coupling, initial, [amplitudes], captured_advance)
                    segment.schedule = samples
                    segment.horizon = horizon
                    self._captured_segments[key] = segment
                return self._captured_segments[key]

            def prepare(segment, begin, end):
                wp.copy(segment.schedule, schedule, src_offset=begin, count=end - begin)
                segment.horizon.fill_(steps)

            captured = get_segment, prepare
        return checkpointed_rollout(
            self.coupling,
            initial,
            advance,
            [amplitudes],
            steps=steps,
            checkpoint_interval=checkpoint_interval,
            tape=tape,
            progress=progress,
            captured=captured,
            verify_replay=verify_replay,
        )

    def metrics(self):
        result = {
            "time_s": self.sim_time,
            "segments": self.args.segments,
            "iterations": self.args.iterations,
            "substeps": self.args.substeps,
            "plasticity": not self.args.elastic,
            "plasticity_mode": self.args.plasticity,
            "stiffness_modes": self.args.cosserat_stiffness,
            "friction": self.args.friction,
            "closed_finger_position_m": self.args.closed_finger_position,
            "friction_anchor_memory": False,
            "sdf_smoothing_m": self.args.sdf_smoothing,
            "robot_dynamics": "featherstone",
            "coupling": "bidirectional",
            "contact_mode": self.args.contact_mode,
            "gradient_mode": self.args.gradient_mode,
            "native_contact_stiffness_n_per_m": self.args.native_contact_stiffness,
            "native_contact_damping_ns_per_m": self.args.native_contact_damping,
            "coupling_iterations": self.coupling.iterations,
            "coupling_relaxation": self.coupling.relaxation,
            "coupling_relaxation_bounds": self.coupling.relaxation_bounds,
            "max_coupling_force_residual_n": self.max_coupling_force_residual,
            "max_coupling_torque_residual_nm": self.max_coupling_torque_residual,
            "max_finger_reaction_force_n": self.max_reaction_force,
            "max_target_position_error_m": self.max_target_error,
            "max_joint_gap_m": self.max_joint_gap,
            "grasp_substeps_checked": self.grasp_samples,
            "min_grasp_finger_force_norms_n": self.min_grasp_force.tolist() if self.grasp_samples else None,
            "first_grasp_contact_loss": self.first_grasp_loss,
            "gradient_checks": self.gradient_checks,
        }
        initial_height = float(self.initial_centers[:, 2].mean())
        for name, snapshot in self.snapshots.items():
            centers = snapshot["body_q"][self.cable_begin :, :3]
            chord = centers[-1] - centers[0]
            distance = np.linalg.norm(np.cross(centers - centers[0], chord), axis=1) / np.linalg.norm(chord)
            result[name] = {
                "mean_height_m": float(centers[:, 2].mean()),
                "lift_m": float(centers[:, 2].mean() - initial_height),
                "bend_depth_m": float(distance.max()),
                "max_plastic_angle_rad": float(np.linalg.norm(snapshot["plastic"], axis=1).max()),
                "finger_force_norms_n": np.linalg.norm(snapshot["finger_forces"], axis=1).tolist(),
            }
        return result

    def _save(self):
        if self.args.output is not None:
            path = Path(self.args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.metrics(), indent=2) + "\n")
            np.savez(path.with_suffix(".npz"), **{name: data["body_q"] for name, data in self.snapshots.items()})

    def test_final(self):
        """Require both lifting and bending before accepting the complete task."""
        metrics = self.metrics()
        if self.max_coupling_force_residual > 0.1 or self.max_coupling_torque_residual > 0.003:
            raise AssertionError(f"Robot/cable coupling has not reached the demo residual tolerance: {metrics}")
        # Compliant joints permit shear/stretch. Their adjoining capsule end caps
        # must still overlap; this checks continuity, not an inextensibility bound.
        if self.max_target_error > 0.003 or self.max_joint_gap >= 2 * self.cable_radius:
            raise AssertionError(f"Disconnected cable geometry or excessive tool lag: {metrics}")
        if self.sim_time < self.ends[-1] - 1e-8:
            raise AssertionError("Run at least 180 frames to validate the complete manipulation.")
        if metrics["lift"]["lift_m"] < 0.10 or metrics["bend"]["bend_depth_m"] < 0.025:
            raise AssertionError(f"Cable grasp/lift/bend failed: {metrics}")
        if not self.grasp_samples or self.first_grasp_loss is not None:
            raise AssertionError(f"Finger contact was not maintained before release: {metrics}")
        for phase in ("lift", "bend", "hold"):
            if min(metrics[phase]["finger_force_norms_n"]) < 0.01:
                raise AssertionError(f"A finger lost contact during {phase}: {metrics[phase]}")
        if max(metrics["settle"]["finger_force_norms_n"]) > 0.001:
            raise AssertionError("A finger still contacts the cable after release.")
        if metrics["settle"]["mean_height_m"] >= metrics["hold"]["mean_height_m"] - 0.05:
            raise AssertionError(f"Cable did not fall after opening the grippers: {metrics}")
        if (
            self.solver.cosserat_plasticity
            and self.solver.cosserat_stiffness & SolverVBD.CosseratStiffness.BEND
            and metrics["bend"]["max_plastic_angle_rad"] <= 0.001
        ):
            raise AssertionError("Bending did not activate plasticity.")
        if self.args.check_gradients and (
            not self.gradient_checks or not all(c["passed"] for c in self.gradient_checks)
        ):
            raise AssertionError(f"Joint-trajectory gradient check failed: {self.gradient_checks}")

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        add_gradient_mode(parser, differentiable=True)
        add_contact_mode(parser)
        add_material_modes(parser, plasticity="bend")
        parser.add_argument(
            "--native-contact-stiffness",
            type=float,
            default=4000.0,
            help="Newton native contact stiffness [N/m]; only used with --contact-mode newton.",
        )
        parser.add_argument(
            "--native-contact-damping",
            type=float,
            default=0.1,
            help="Newton native normal damping [N s/m]; only used with --contact-mode newton.",
        )
        parser.set_defaults(num_frames=180)
        parser.add_argument("--segments", type=int, default=16)
        parser.add_argument(
            "--substeps", type=int, help="Physical substeps per frame (default: 12; 40 with --contact-mode newton)."
        )
        parser.add_argument("--iterations", type=int, help="VBD sweeps (default: 16; 32 with --elastic).")
        parser.add_argument("--coupling-iterations", type=int, default=4)
        parser.add_argument(
            "--closed-finger-position",
            type=float,
            help="Per-finger joint position [m] (default: 0.005; 0.003 with --contact-mode newton).",
        )
        parser.add_argument("--friction", type=float, default=2.0)
        parser.add_argument("--sdf-smoothing", type=float, default=0.0002)
        parser.add_argument("--elastic", action="store_true", help="Alias for --plasticity off.")
        parser.add_argument(
            "--check-gradients",
            action="store_true",
            help="Check short-window robot/contact derivatives during bending.",
        )
        parser.add_argument("--output", type=Path, help="Write JSON metrics and phase snapshots (.npz).")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
