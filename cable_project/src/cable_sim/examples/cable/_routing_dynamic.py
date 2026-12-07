# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dynamic Franka assemblies and torque control for the Z routing experiment.

IK lives in an independent planning model. Only actuator targets cross into
the simulation. No FK evaluation writes to the simulated body poses.
"""

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.examples.cable._franka_fixture import FrankaFixture


@wp.kernel(enable_backward=False)
def torque_control(
    joints: wp.array[int],
    coordinates: wp.array[int],
    dofs: wp.array[int],
    ends: wp.array[int],
    bodies: wp.array[int],
    parent: wp.array[int],
    child: wp.array[int],
    xp: wp.array[wp.transform],
    axes: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    mass: wp.array[float],
    q: wp.array[float],
    qd: wp.array[float],
    targets: wp.array[float],
    target_ids: wp.array[int],
    implicit: bool,
    kp: wp.array[float],
    kd: wp.array[float],
    limits: wp.array[float],
    force_bodies: wp.array[int],
    force_points: wp.array[wp.vec3],
    cartesian_forces: wp.array[wp.vec3],
    load_bodies: wp.array[int],
    load_points: wp.array[wp.vec3],
    load_compensation: wp.array[wp.vec3],
    main_finger_bias: wp.array[float],
    main_finger_bias_limit: float,
    forces: wp.array[float],
    drive_targets: wp.array[float],
):
    """Apply bounded PD and gravity compensation through physical joint forces."""
    i = wp.tid()
    j, d = joints[i], dofs[i]
    X = xp[j]
    if parent[j] >= 0:
        X = poses[parent[j]] * X
    axis = wp.transform_vector(X, axes[d])
    origin = wp.transform_get_translation(X)
    compensation = float(0.0)
    # The last two axes of each imported hand are prismatic fingers.
    if i % 9 < 7:
        for k in range(i % 9, 9):
            b = bodies[(i // 9) * 9 + k]
            point = wp.transform_point(poses[b], com[b])
            gravity = wp.vec3(0.0, 0.0, -9.81 * mass[b])
            compensation -= wp.dot(axis, wp.cross(point - origin, gravity))
    else:
        b = child[j]
        compensation = -wp.dot(axis, wp.vec3(0.0, 0.0, -9.81 * mass[b]))
    value = compensation
    if i % 9 < 7:
        a = i // 9
        point = wp.transform_point(poses[force_bodies[a]], force_points[a])
        value += wp.dot(axis, wp.cross(point - origin, cartesian_forces[a]))
        load_point = wp.transform_point(poses[load_bodies[a]], load_points[a])
        value += wp.dot(axis, wp.cross(load_point - origin, load_compensation[a]))
    elif i % 9 == 7:
        value += wp.dot(axis, cartesian_forces[i // 9])
    drive_targets[target_ids[i]] = targets[i]
    main_bias_enabled = i // 9 == 1 and i % 9 >= 7 and main_finger_bias_limit > 0.0
    if not implicit:
        value += kp[i] * (targets[i] - q[coordinates[i]]) - kd[i] * qd[d]
    effort_limit = limits[i]
    if main_bias_enabled:
        closing = wp.clamp((0.004 - targets[i]) / 0.0033, 0.0, 1.0)
        closing = closing * closing * (3.0 - 2.0 * closing)
        value -= main_finger_bias[0] * closing
        effort_limit = main_finger_bias_limit
    forces[d] = wp.clamp(value, -effort_limit, effort_limit)


class DynamicArms:
    """Import the existing FR3 URDF twice with dynamic links and physical joints."""

    def __init__(
        self,
        bases,
        poses,
        *,
        openings=(0.035, 0.035),
        pad_model="stock",
        actuation="implicit",
        main_finger_stiffness=2000,
        helper_finger_stiffness=2000,
        main_finger_damping=5,
        helper_finger_damping=5,
        press_tool=False,
        main_finger_closing_bias=0.0,
        main_finger_bias_limit=0.0,
        initial_ik_restarts=0,
        main_pad_friction=0.8,
    ):
        self.arms = []
        self.targets = []
        self.pad_model = pad_model
        self.implicit = actuation == "implicit"
        self.press_tool = press_tool
        self.main_finger_closing_bias = float(main_finger_closing_bias)
        self.main_finger_bias_limit = float(main_finger_bias_limit)
        self.main_pad_friction = float(main_pad_friction)
        self.drive_kp = np.array([600, 600, 500, 500, 250, 200, 120, 2000, 2000], dtype=float)
        self.drive_kd = np.array([45, 45, 35, 35, 8, 6, 2, 5, 5], dtype=float)
        self.drive_kps = [self.drive_kp.copy(), self.drive_kp.copy()]
        self.drive_kds = [self.drive_kd.copy(), self.drive_kd.copy()]
        self.drive_kps[0][-2:] = helper_finger_stiffness
        self.drive_kps[1][-2:] = main_finger_stiffness
        self.drive_kds[0][-2:] = helper_finger_damping
        self.drive_kds[1][-2:] = main_finger_damping
        for i, (base, pose, opening) in enumerate(zip(bases, poses, openings, strict=True)):
            arm = FrankaFixture(
                base=base,
                yaw=-np.pi / 2,
                gripper=True,
                label=f"arm{i}",
                device="cpu",
                use_graph=True,
                self_collisions=True,
            )
            initial_q = arm.q.copy()
            arm.solve(pose, opening=opening, iterations=200)
            error = np.linalg.norm(arm.tcp()[:3] - pose[:3])
            if i == 1 and error > 0.004 and initial_ik_restarts:
                lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
                rng = np.random.default_rng(719)
                found = False
                for _ in range(initial_ik_restarts):
                    seed = initial_q.copy()
                    seed[:7] = lower[:7] + (upper[:7] - lower[:7]) * rng.uniform(0.05, 0.95, 7)
                    arm.ik_q.assign(seed[None])
                    arm.solve(pose, opening=opening, iterations=200)
                    error = np.linalg.norm(arm.tcp()[:3] - pose[:3])
                    angle = 2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ pose[3:]), 0, 1))
                    if error <= 0.004 and angle <= 0.06:
                        found = True
                        break
                if not found:
                    raise ValueError(f"Initial arm {i} IK residual {error:.4f} m after {initial_ik_restarts} restarts.")
            if error > 0.004:
                raise ValueError(f"Initial arm {i} IK residual {error:.4f} m.")
            self.arms.append(arm)
            self.targets.append(arm.q.copy())

    @staticmethod
    def add_press_tool(arm):
        """A bolted steel tongue, including its rigid assembly mass and inertia."""
        raw, body = arm.raw, arm.fingers[0]
        tcp = arm.tcp()
        parent = arm._poses[body]
        rotation = multiply(inverse(parent[3:]), tcp[3:])
        base = rotate(inverse(parent[3:]), tcp[:3] - parent[:3])
        # Body-local placement is calibrated at the 4 mm reference opening.
        current_opening = arm.q[-2]
        reference_correction = np.array([0, current_opening - 0.004, 0])
        specs = [([0.0145, 0.006, 0.005], [0.0095, 0.001, 0.001]), ([0.020, 0.006, 0.01125], [0.004, 0.001, 0.006])]
        additions = []
        cfg = newton.ModelBuilder.ShapeConfig(density=0, mu=0.5, is_visible=True, ke=18000, kd=15, gap=0.00015)
        for label, (point, half) in zip(("bridge", "blade"), specs, strict=True):
            local = base + reference_correction + rotate(rotation, point)
            raw.add_shape_box(
                body,
                xform=wp.transform(wp.vec3(local), wp.quat(rotation)),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=cfg,
                color=(0.48, 0.53, 0.57),
                label="press_tool/" + label,
            )
            mass = float(np.prod(np.asarray(half) * 2) * 7850)
            diagonal = (
                mass
                / 3
                * np.array([half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2])
            )
            basis = np.stack([rotate(rotation, np.eye(3)[i]) for i in range(3)], axis=1)
            additions.append((mass, local, basis @ np.diag(diagonal) @ basis.T))
        old_mass, old_com = raw.body_mass[body], np.asarray(raw.body_com[body])
        total = old_mass + sum(m for m, _, _ in additions)
        center = (old_mass * old_com + sum(m * p for m, p, _ in additions)) / total
        inertia = np.asarray(raw.body_inertia[body]).reshape(3, 3).copy()
        d = old_com - center
        inertia += old_mass * (np.eye(3) * np.dot(d, d) - np.outer(d, d))
        for mass, point, own_inertia in additions:
            d = point - center
            inertia += own_inertia + mass * (np.eye(3) * np.dot(d, d) - np.outer(d, d))
        raw.body_mass[body], raw.body_com[body], raw.body_inertia[body] = total, wp.vec3(center), wp.mat33(inertia)
        arm.press_tip_local = base + reference_correction + rotate(rotation, [0.020, 0.006, 0.01725])

    def build(self, builder, cfg):
        """Preserve the URDF joints, inertia and full link collision geometry."""
        self.joints, self.coordinates, self.dofs = [], [], []
        self.descendants = []
        for i, arm in enumerate(self.arms):
            raw = arm.raw
            # add_builder imports the source builder's gravity as well.
            # The planning model is weightless, but the physical model is not.
            raw.gravity = wp.vec3(0, 0, -9.81)
            bstart, jstart = builder.body_count, builder.joint_count
            qstart, dstart = len(builder.joint_q), len(builder.joint_qd)
            raw.joint_target_ke[:] = self.drive_kps[i].tolist() if self.implicit else [0.0] * len(raw.joint_target_ke)
            raw.joint_target_kd[:] = self.drive_kds[i].tolist() if self.implicit else [0.0] * len(raw.joint_target_kd)
            raw.joint_q[:] = arm.q.tolist()
            raw.body_q[:] = [wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])) for p in arm._poses]
            if self.press_tool and i == 0:
                self.add_press_tool(arm)
            pad_sources = []
            for s in range(raw.shape_count):
                raw.shape_material_ke[s] = cfg.ke
                raw.shape_material_kd[s] = cfg.kd
                raw.shape_material_mu[s] = 0.5
                raw.shape_gap[s] = 0.00015
                b = raw.shape_body[s]
                pad = b in arm.fingers and raw.shape_type[s] == newton.GeoType.BOX
                if pad and abs(raw.shape_transform[s][2] - 0.04525) < 1e-5:
                    raw.shape_material_mu[s] = self.main_pad_friction if i == 1 else 0.8
                    if self.pad_model != "stock":
                        raw.shape_flags[s] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
                    pad_sources.append(s)
            # The base joint is fixed. Remaining joints are seven revolutes
            # and two independent prismatic fingers after fixed-link collapse.
            selected = [
                j
                for j in range(raw.joint_count)
                if raw.joint_type[j] in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)
            ]
            if len(selected) != 9:
                raise ValueError(f"Expected 9 driven FR3 axes, found {len(selected)}.")
            self.joints += [jstart + j for j in selected]
            self.coordinates += [qstart + raw.joint_q_start[j] for j in selected]
            self.dofs += [dstart + raw.joint_qd_start[j] for j in selected]
            self.descendants += [bstart + raw.joint_child[j] for j in selected]
            builder.add_builder(raw, label_prefix=f"dynamic_arm{i}/")
            arm.bodies = list(range(bstart, builder.body_count))
            # Four rounded rubber contact lands resolve a finite patch. Their
            # separated convex surfaces avoid internal tile-edge normals.
            assembly_shapes = list(range(builder.shape_count - raw.shape_count, builder.shape_count))
            for s in pad_sources:
                if self.pad_model == "stock":
                    arm.pads.append(assembly_shapes[s])
                    continue
                hy = raw.shape_scale[s][1]
                material = cfg.copy()
                material.mu, material.is_visible, material.gap = 0.8, True, 0.00015
                for sx in (-1, 1):
                    for sz in (-1, 1):
                        original = raw.shape_transform[s]
                        center = wp.transform_point(original, wp.vec3(sx * 0.0045, -hy + 0.0025, sz * 0.0015))
                        pad = builder.add_shape_sphere(
                            bstart + raw.shape_body[s],
                            xform=wp.transform(center),
                            radius=0.0025,
                            cfg=material,
                            color=(0.06, 0.065, 0.07),
                            label=f"arm{i}/pad{s}/{sx}/{sz}",
                        )
                        for other in assembly_shapes + arm.pads:
                            builder.add_shape_collision_filter_pair(pad, other)
                        arm.pads.append(pad)
            plate = cfg.copy()
            plate.is_visible = True
            base = arm.raw.joint_X_p[0]
            p = np.array(wp.transform_get_translation(base))
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(p[0], p[1], p[2] - 0.005)),
                hx=0.085,
                hy=0.085,
                hz=0.005,
                cfg=plate,
                color=(0.25, 0.29, 0.33),
                label=f"arm{i}/mount",
            )

    def bind(self, model):
        """Allocate target and force buffers after finalizing the common model."""
        self.model = model
        device = model.device
        self.joint_ids = wp.array(self.joints, dtype=int, device=device)
        self.coordinate_ids = wp.array(self.coordinates, dtype=int, device=device)
        self.dof_ids = wp.array(self.dofs, dtype=int, device=device)
        self.body_ids = wp.array(self.descendants, dtype=int, device=device)
        self.ends = wp.array([0] * 18, dtype=int, device=device)
        self.target_array = wp.array(np.concatenate(self.targets), dtype=float, device=device)
        self.target_ids = wp.array(model.joint_target_q_start.numpy()[self.joints], dtype=int, device=device)
        self.kp = wp.array(np.concatenate(self.drive_kps), dtype=float, device=device)
        self.kd = wp.array(np.concatenate(self.drive_kds), dtype=float, device=device)
        self.limits = wp.array(np.tile([87, 87, 87, 87, 12, 12, 12, 12, 12], 2), dtype=float, device=device)
        force_bodies = [arm.bodies[arm.fingers[0]] for arm in self.arms]
        force_points = [getattr(arm, "press_tip_local", np.zeros(3)) for arm in self.arms]
        self.force_bodies = wp.array(force_bodies, dtype=int, device=device)
        self.force_points = wp.array(force_points, dtype=wp.vec3, device=device)
        self.cartesian_forces = wp.zeros(2, dtype=wp.vec3, device=device)
        self.load_bodies = wp.array([arm.bodies[arm.link] for arm in self.arms], dtype=int, device=device)
        self.load_points = wp.array([arm.offset for arm in self.arms], dtype=wp.vec3, device=device)
        self.load_compensation = wp.zeros(2, dtype=wp.vec3, device=device)
        self.main_finger_bias_command = wp.array([self.main_finger_closing_bias], dtype=float, device=device)
        self.control = model.control()
        self.measured_q = wp.clone(model.joint_q)
        self.measured_qd = wp.clone(model.joint_qd)
        self.joint_geometry = {
            name: getattr(model, name).numpy()
            for name in ("joint_parent", "joint_child", "joint_X_p", "joint_X_c", "joint_axis", "joint_type")
        }

    def actuate(self, state):
        """Read generalized coordinates; write actuator forces only."""
        # Implicit drives consume targets in the VBD solve; their gravity
        # feedforward uses body poses, not generalized-coordinate measurements.
        if not self.implicit:
            self.measure(state)
        wp.launch(
            torque_control,
            18,
            inputs=[
                self.joint_ids,
                self.coordinate_ids,
                self.dof_ids,
                self.ends,
                self.body_ids,
                self.model.joint_parent,
                self.model.joint_child,
                self.model.joint_X_p,
                self.model.joint_axis,
                state.body_q,
                self.model.body_com,
                self.model.body_mass,
                self.measured_q,
                self.measured_qd,
                self.target_array,
                self.target_ids,
                self.implicit,
                self.kp,
                self.kd,
                self.limits,
                self.force_bodies,
                self.force_points,
                self.cartesian_forces,
                self.load_bodies,
                self.load_points,
                self.load_compensation,
                self.main_finger_bias_command,
                self.main_finger_bias_limit,
            ],
            outputs=[self.control.joint_f, self.control.joint_target_q],
            device=self.model.device,
        )

    def measure(self, state):
        """Measure joints for observation (or explicit feedback), without FK."""
        newton.eval_ik(self.model, state, self.measured_q, self.measured_qd)

    def press_tip(self, state):
        arm = self.arms[0]
        pose = state.body_q.numpy()[arm.bodies[arm.fingers[0]]]
        return pose[:3] + rotate(pose[3:], arm.press_tip_local)

    def limit_planning_elbow(self, index, upper_rad):
        """Keep IK away from a straight elbow without changing physical limits."""
        model = self.arms[index].model
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        if not np.isfinite(upper_rad) or not lower[3] < upper_rad <= upper[3]:
            raise ValueError("Planning elbow bound must tighten the existing IK interval.")
        upper[3] = upper_rad
        model.joint_limit_upper.assign(upper)

    def command(self, index, pose, opening, *, iterations=12, uniform_rate=False, dt=1 / 60):
        """Run IK on the separate planning model and send joint targets."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("INVALID_CONTROL_DT")
        arm = self.arms[index]
        arm.solve(pose, opening=opening, iterations=iterations)
        lower = arm.model.joint_limit_lower.numpy()
        upper = arm.model.joint_limit_upper.numpy()
        goal = np.clip(arm.q, lower, upper)
        rate = np.r_[np.full(7, 0.4), 0.03, 0.03] * dt
        delta = goal - self.targets[index]
        if uniform_rate:
            # Keep the IK update direction when one joint limits the step.
            scale = min(1.0, float(np.min(rate / np.maximum(np.abs(delta), 1e-12))))
            self.targets[index] += delta * scale
        else:
            self.targets[index] += np.clip(delta, -rate, rate)
        arm.q = self.targets[index].copy()
        arm.ik_q.assign(arm.q[None])
        arm.fk(arm.q)
        self.target_array.assign(np.concatenate(self.targets))
        return float(np.linalg.norm(arm.tcp()[:3] - pose[:3]))

    def tcp(self, index, state, poses=None):
        """Measure TCP from the dynamically integrated link pose."""
        arm = self.arms[index]
        p = (state.body_q.numpy() if poses is None else poses)[arm.bodies[arm.link]]
        return np.r_[p[:3] + rotate(p[3:], arm.offset), multiply(p[3:], arm.rotation_offset)]

    def constraint_errors(self, state, poses=None):
        """Measure forbidden joint translation [m] and rotation [rad]."""
        poses = state.body_q.numpy() if poses is None else poses
        parent, child = self.joint_geometry["joint_parent"], self.joint_geometry["joint_child"]
        xp, xc = self.joint_geometry["joint_X_p"], self.joint_geometry["joint_X_c"]
        axes, types = self.joint_geometry["joint_axis"], self.joint_geometry["joint_type"]
        translation, rotation = [], []
        for joint, dof in zip(self.joints, self.dofs, strict=True):
            p = np.array([0, 0, 0, 0, 0, 0, 1], dtype=float) if parent[joint] < 0 else poses[parent[joint]]
            c = poses[child[joint]]
            pp = p[:3] + rotate(p[3:], xp[joint, :3])
            pc = c[:3] + rotate(c[3:], xc[joint, :3])
            qp, qc = multiply(p[3:], xp[joint, 3:]), multiply(c[3:], xc[joint, 3:])
            gap = pc - pp
            axis = axes[dof]
            q = multiply(inverse(qp), qc)
            if types[joint] == newton.JointType.PRISMATIC:
                world_axis = rotate(qp, axis)
                gap -= world_axis * np.dot(gap, world_axis)
            else:
                twist = np.r_[axis * np.dot(q[:3], axis), q[3]]
                twist /= np.linalg.norm(twist)
                q = multiply(q, inverse(twist))
            translation.append(float(np.linalg.norm(gap)))
            rotation.append(float(2 * np.arctan2(np.linalg.norm(q[:3]), abs(q[3]))))
        return {"maximum_translation_m": max(translation), "maximum_rotation_rad": max(rotation)}
