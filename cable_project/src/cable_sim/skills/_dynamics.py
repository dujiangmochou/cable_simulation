# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Opt-in dynamic EpisodeRuntime adapter using the existing Franka raw models.

Robot links are dynamic, with implicit joint drives and gravity feedforward as
in DynamicArms. The existing pneumatic cutter remains a prescribed wrist tool;
this limitation is recorded separately from robot and cable dynamics.
"""

import hashlib

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import multiply, rotate
from cable_sim._episode_runtime import _RIGID_JOINT_WARM_FIELDS, EpisodeRuntime
from cable_sim.examples.cable._episode_robots import EpisodeRobots
from cable_sim.examples.cable._physical_workcell import set_joints


@wp.kernel(enable_backward=False)
def _contact_capacity(
    global_count: wp.array[int],
    body_count: wp.array[int],
    maximum: wp.array[int],
):
    i = wp.tid()
    wp.atomic_max(maximum, 1, body_count[i])
    if i == 0:
        wp.atomic_max(maximum, 0, global_count[0])


@wp.kernel(enable_backward=False)
def _gravity_drive(
    joints: wp.array[int],
    dofs: wp.array[int],
    first: wp.array[int],
    last: wp.array[int],
    descendants: wp.array[int],
    parent: wp.array[int],
    child: wp.array[int],
    xp: wp.array[wp.transform],
    axes: wp.array[wp.vec3],
    types: wp.array[int],
    poses: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    mass: wp.array[float],
    targets: wp.array[float],
    finger_bias: wp.array[float],
    target_ids: wp.array[int],
    limits: wp.array[float],
    force: wp.array[float],
    drive: wp.array[float],
):
    i = wp.tid()
    j, d = joints[i], dofs[i]
    X = xp[j]
    if parent[j] >= 0:
        X = poses[parent[j]] * X
    axis = wp.transform_vector(X, axes[d])
    origin = wp.transform_get_translation(X)
    value = float(0.0)
    for k in range(first[i], last[i]):
        b = descendants[k]
        gravity = wp.vec3(0.0, 0.0, -9.81 * mass[b])
        if types[j] == int(newton.JointType.REVOLUTE):
            point = wp.transform_point(poses[b], com[b])
            value -= wp.dot(axis, wp.cross(point - origin, gravity))
        else:
            value -= wp.dot(axis, gravity)
    value -= finger_bias[i]
    force[d] = wp.clamp(value, -limits[i], limits[i])
    drive[target_ids[i]] = targets[i]


class _DynamicEpisodeRobots(EpisodeRobots):
    def build(self, builder, cfg):
        self.joints, self.coordinates, self.dofs = [], [], []
        self.first, self.last, self.descendants, self.effort = [], [], [], []
        for index, arm in enumerate(self.arms):
            raw = arm.raw
            raw.gravity = wp.vec3(0, 0, -9.81)
            bstart, jstart = builder.body_count, builder.joint_count
            qstart, dstart = len(builder.joint_q), len(builder.joint_qd)
            selected = [
                j
                for j in range(raw.joint_count)
                if raw.joint_type[j] in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)
            ]
            count = len(selected)
            raw.joint_target_ke[:] = [600, 600, 500, 500, 250, 200, 120] + ([2000, 2000] if arm.gripper else [])
            raw.joint_target_kd[:] = [45, 45, 35, 35, 8, 6, 2] + ([5, 5] if arm.gripper else [])
            raw.joint_q[:] = arm.q.tolist()
            raw.body_q[:] = [wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])) for p in arm._poses]
            pad_sources = []
            for s in range(raw.shape_count):
                if "robot_contact_gap_m" in self.spec:
                    raw.shape_gap[s] = self.spec["robot_contact_gap_m"]
                raw.shape_material_ke[s], raw.shape_material_kd[s] = cfg.ke, cfg.kd
                raw.shape_material_mu[s] = cfg.mu
                if (
                    raw.shape_body[s] in arm.fingers
                    and raw.shape_type[s] == newton.GeoType.BOX
                    and abs(raw.shape_transform[s][2] - 0.04525) < 1e-5
                ):
                    raw.shape_material_mu[s] = 0.8
                    pad_sources.append(s)
            sstart = builder.shape_count
            builder.add_builder(raw, label_prefix=f"skill_dynamic_arm{index}/")
            arm.bodies = list(range(bstart, builder.body_count))
            arm.pads = [sstart + s for s in pad_sources]
            self.joints.extend(jstart + j for j in selected)
            self.coordinates.extend(qstart + raw.joint_q_start[j] for j in selected)
            self.dofs.extend(dstart + raw.joint_qd_start[j] for j in selected)
            self.effort.extend([87, 87, 87, 87, 12, 12, 12] + ([15, 15] if arm.gripper else []))
            for j in selected:
                bodies = {raw.joint_child[j]}
                for _ in range(raw.body_count):
                    bodies.update(raw.joint_child[k] for k in range(raw.joint_count) if raw.joint_parent[k] in bodies)
                self.first.append(len(self.descendants))
                self.descendants.extend(bstart + b for b in sorted(bodies))
                self.last.append(len(self.descendants))
            if count != len(arm.q):
                raise ValueError("Dynamic fixture axes differ from planning coordinates")
        if self.wrist_cutter:
            wrist = set(self.arms[1].bodies[5:])
            wrist_shapes = [s for s, body in enumerate(builder.shape_body) if body in wrist]
            tool_shapes = [s for s, body in enumerate(builder.shape_body) if body in self.tool.bodies]
            for first in wrist_shapes:
                for second in tool_shapes:
                    builder.add_shape_collision_filter_pair(first, second)

    def snapshot(self):
        return {
            **super().snapshot(),
            "execution_mode": "dynamic_joint_drives",
            "tray_version": 1,
            "finger_bias_N": self.finger_bias.tolist(),
        }

    def restore(self, data):
        if data.get("execution_mode") != "dynamic_joint_drives" or data.get("tray_version") != 1:
            raise ValueError("Snapshot must use the compatible dynamic skill installation")
        super().restore(data)
        self.set_finger_bias(data.get("finger_bias_N", [0.0, 0.0]))

    def bind(self, model):
        self.model = model
        device = model.device
        for name in ("joints", "dofs", "first", "last", "descendants"):
            setattr(self, name + "_array", wp.array(getattr(self, name), dtype=int, device=device))
        self.effort_array = wp.array(self.effort, dtype=float, device=device)
        self.target_ids = wp.array(model.joint_target_q_start.numpy()[self.joints], dtype=int, device=device)
        self.target_array = wp.array(np.concatenate(self.commands), dtype=float, device=device)
        if not hasattr(self, "finger_bias"):
            self.finger_bias = np.zeros(len(self.arms))
        self.finger_bias_array = wp.zeros(len(self.joints), dtype=float, device=device)
        self.set_finger_bias(self.finger_bias)
        self.measured_q, self.measured_qd = wp.clone(model.joint_q), wp.clone(model.joint_qd)
        self.control = model.control()

    def set_finger_bias(self, values):
        """Reuse Z-harness's bounded physical closing-force channel [N]."""
        self.finger_bias = np.asarray(values, dtype=float).copy()
        forces = []
        for arm, value in zip(self.arms, self.finger_bias, strict=True):
            forces.extend([0.0] * 7 + ([float(value), float(value)] if arm.gripper else []))
        self.finger_bias_array.assign(forces)

    def actuate(self, state):
        m = self.model
        wp.launch(
            _gravity_drive,
            len(self.joints),
            inputs=[
                self.joints_array,
                self.dofs_array,
                self.first_array,
                self.last_array,
                self.descendants_array,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_axis,
                m.joint_type,
                state.body_q,
                m.body_com,
                m.body_mass,
                self.target_array,
                self.finger_bias_array,
                self.target_ids,
                self.effort_array,
            ],
            outputs=[self.control.joint_f, self.control.joint_target_q],
            device=m.device,
        )

    def measure(self, state):
        newton.eval_ik(self.model, state, self.measured_q, self.measured_qd)
        q = self.measured_q.numpy()[self.coordinates]
        offset = 0
        for arm in self.arms:
            set_joints(arm, q[offset : offset + len(arm.q)])
            offset += len(arm.q)

    def tcp_actual(self, index, state):
        arm = self.arms[index]
        pose = state.body_q.numpy()[arm.bodies[arm.link]]
        return np.r_[pose[:3] + rotate(pose[3:], arm.offset), multiply(pose[3:], arm.rotation_offset)]

    def advance(self, dt):
        # Only the pneumatic tool uses prescribed kinematics. Dynamic arm poses
        # are never written by this method or by write_targets.
        if self.wrist_cutter:
            self.tool.command(mount_pose=self.tcp_actual(1, self.runtime.asset.state))

    def write_targets(self, poses):
        pass

    def begin_control_interval(self, duration, guard, *, end_tool_angle):
        raise RuntimeError("Dynamic runner applies drive targets directly")


class _DynamicEpisodeRuntime(EpisodeRuntime):
    def __init__(self, record, *, device="cuda:0", initial_state=None):
        super().__init__(record, device=device, initialize=False, robots_factory=_DynamicEpisodeRobots)
        if self.robots is None:
            raise ValueError("A skill episode must contain robot installation metadata")
        self.robots.runtime = self
        self.robots.bind(self.asset.model)
        self._drive_graphs = {}
        self._frame_graphs = {}
        self._capacity = wp.zeros(2, dtype=int, device=self.asset.model.device)
        if initial_state is not None:
            self.restore_state(initial_state)
        for cutter in self.controllers if self.tool else ():
            cutter.automatic_cutting = False

    def cut_connection(self, wire_index, material_s):
        previous = self.asset.solver.joint_angle_prev.numpy().copy()
        body_previous = self.asset.solver.body_q_prev.numpy().copy()
        rebaseline = self.asset.solver._rigid_pose_rebaseline_mask.numpy().copy()
        warm = {field: getattr(self.asset.solver, field).numpy().copy() for field in _RIGID_JOINT_WARM_FIELDS}
        model = self.asset.model
        fields = ("joint_type", "joint_parent", "joint_child", "joint_qd_start", "joint_dof_dim")
        identity = [getattr(model, name).numpy().copy() for name in fields]
        event = super().cut_connection(wire_index, material_s)
        if event is not None:
            current = self.asset.model
            if any(
                not np.array_equal(before, getattr(current, name).numpy())
                for before, name in zip(identity, fields, strict=True)
            ):
                raise RuntimeError("EXISTING_CUT_CHANGED_RIGID_JOINT_IDENTITIES")
            self.asset.solver.joint_angle_prev.assign(previous)
            self.asset.solver.body_q_prev.assign(body_previous)
            self.asset.solver._rigid_pose_rebaseline_mask.assign(rebaseline)
            for field, values in warm.items():
                getattr(self.asset.solver, field).assign(values)
            event["rigid_joint_angle_history_preserved"] = True
            event["rigid_joint_angle_history_sha256"] = hashlib.sha256(previous.tobytes()).hexdigest()
            event["rigid_pose_history_sha256"] = hashlib.sha256(body_previous.tobytes()).hexdigest()
            event["rigid_rebaseline_mask_sha256"] = hashlib.sha256(rebaseline.tobytes()).hexdigest()
            event["rigid_joint_warm_history_sha256"] = {
                field: hashlib.sha256(values.tobytes()).hexdigest() for field, values in warm.items()
            }
        return event

    def advance_control(self, dt, blade_angle):
        """Integrate one 60 Hz command with one coupled physics clock.

        The prescribed pneumatic tool updates at the control boundary. Robot
        joints, material, gravity and contacts integrate at every substep.
        """
        a, robots = self.asset, self.robots
        if robots.model is not a.model:
            robots.bind(a.model)
            self._frame_graphs.clear()
        if self.tool:
            self.tool.command(angle=blade_angle, mount_pose=robots.tcp_actual(1, a.state))
        poses = a.state.body_q.numpy()
        if self.tool:
            poses[self.tool.bodies] = self.tool.poses()
            a.pipeline.configure([self.tool], [], {self.tool: []}, {self.tool: False})
        self._targets.assign(poses)
        substeps = int(self.settings["substeps"])
        step = dt / substeps

        def solve():
            for _ in range(substeps):
                a.state.clear_forces()
                self._apply_drag()
                robots.actuate(a.state)
                a.solver.step(a.state, a.output, robots.control, None, step, kinematic_targets=self._targets)
                wp.launch(
                    _contact_capacity,
                    a.model.body_count,
                    inputs=[a.contacts.rigid_contact_count, a.solver.body_body_contact_counts],
                    outputs=[self._capacity],
                    device=a.model.device,
                )
                a.state, a.output = a.output, a.state

        key = (a.model, a.state.body_q.ptr, step, substeps)
        if key in self._frame_graphs:
            wp.capture_launch(self._frame_graphs[key])
            if substeps % 2:
                a.state, a.output = a.output, a.state
        elif a.model.device.is_cuda and getattr(self, "_frame_warmed", None) is a.model:
            with wp.ScopedCapture(device=a.model.device) as capture:
                solve()
            self._frame_graphs[key] = capture.graph
            wp.capture_launch(capture.graph)
        else:
            solve()
            self._frame_warmed = a.model
        self.time += dt
        self._sync(a)
        a.solver.check_cosserat_status()
        global_count, body_count = self._capacity.numpy()
        self.contact_capacity = {
            "global_peak": int(global_count),
            "per_body_peak": int(body_count),
            "global_capacity": a.contacts.rigid_contact_max,
            "per_body_capacity": a.solver.body_body_contact_buffer_pre_alloc,
        }
        if global_count >= a.contacts.rigid_contact_max or body_count >= a.solver.body_body_contact_buffer_pre_alloc:
            raise RuntimeError("CONTACT_CAPACITY_EXHAUSTED:" + str(self.contact_capacity))

    def _advance_asset(self, dt, targets):
        a, robots = self.asset, self.robots
        if robots.model is not a.model:
            robots.bind(a.model)
            self._drive_graphs.clear()
        key = (a.state.body_q.ptr, dt)
        if a.model.device.is_cuda and key in self._drive_graphs:
            wp.capture_launch(self._drive_graphs[key])
        elif a.model.device.is_cuda and getattr(self, "_drive_warmed", False):
            with wp.ScopedCapture(device=a.model.device) as capture:
                robots.actuate(a.state)
                a.solver.step(a.state, a.output, robots.control, None, dt, kinematic_targets=self._targets)
            self._drive_graphs[key] = capture.graph
            wp.capture_launch(capture.graph)
        else:
            robots.actuate(a.state)
            a.solver.step(a.state, a.output, robots.control, None, dt, kinematic_targets=self._targets)
            self._drive_warmed = True
        a.state, a.output = a.output, a.state
