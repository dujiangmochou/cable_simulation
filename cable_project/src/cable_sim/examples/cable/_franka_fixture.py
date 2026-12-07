# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prescribed Franka links and stock contact fingers for the pick/cut example."""

from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.ik as ik
import newton.utils
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._scissor_geometry import MOUNT_LENGTH
from cable_sim.data_cable import _cpu_graphs_available


class FrankaFixture:
    """Map an IK robot onto kinematic bodies in the cable's contact model."""

    def __init__(
        self,
        *,
        base,
        yaw=0.0,
        base_rotation=None,
        initial_joints=None,
        gripper,
        label,
        device,
        use_graph=False,
        full_collisions=True,
        self_collisions=False,
    ):
        self.label, self.gripper = label, gripper
        self.base_pose = np.r_[
            base,
            base_rotation if base_rotation is not None else [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)],
        ]
        self.full_collisions = full_collisions
        self.raw = b = newton.ModelBuilder(gravity=(0, 0, 0))
        asset = Path(__file__).resolve().parents[2] / "assets/franka_emika_panda"
        if not (asset / "urdf/fr3_franka_hand.urdf").is_file():
            asset = newton.utils.download_asset("franka_emika_panda")
        b.add_urdf(
            asset / ("urdf/fr3_franka_hand.urdf" if gripper else "urdf/fr3.urdf"),
            xform=wp.transform(
                wp.vec3(base),
                wp.quat(base_rotation)
                if base_rotation is not None
                else wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw)),
            ),
            floating=False,
            collapse_fixed_joints=True,
            enable_self_collisions=self_collisions,
        )
        for joint in range(b.joint_count):
            b.set_joint_mimic(joint, None)
        b.joint_q[:] = [0, -0.6, 0, -2.0, 0, 1.8, 0.78] + ([0.035, 0.035] if gripper else [])
        if initial_joints is not None:
            if len(initial_joints) != len(b.joint_q) or not np.isfinite(initial_joints).all():
                raise ValueError("Initial joints must provide one finite coordinate per robot joint.")
            b.joint_q[:] = list(initial_joints)
        self.model = b.finalize(device=device)
        self.state = self.model.state()
        self.q = np.asarray(b.joint_q).copy()
        self.link = next(i for i, name in enumerate(b.body_label) if name.endswith("link7"))
        self.fingers = [i for i, name in enumerate(b.body_label) if "finger" in name]
        self.fk(self.q)
        if gripper:
            p = self.state.body_q.numpy()
            tip = np.mean([p[i, :3] + rotate(p[i, 3:], [0, 0, 0.04525]) for i in self.fingers], axis=0)
            self.offset = rotate(inverse(p[self.link, 3:]), tip - p[self.link, :3])
            self.rotation_offset = multiply(inverse(p[self.link, 3:]), p[self.fingers[0], 3:])
        else:
            # FR3 link7 -> flange is 107 mm. The pneumatic cutter's rear
            # adapter is MOUNT_LENGTH behind its pivot along cutter -X.
            self.offset = np.array([0.0, 0, 0.107 + MOUNT_LENGTH])
            self.rotation_offset = np.array([0, -np.sqrt(0.5), 0, np.sqrt(0.5)])
        pose = self.tcp()
        self.position = ik.IKObjectivePosition(
            link_index=self.link,
            link_offset=wp.vec3(self.offset),
            target_positions=wp.array([pose[:3]], dtype=wp.vec3, device=device),
        )
        self.rotation = ik.IKObjectiveRotation(
            link_index=self.link,
            link_offset_rotation=wp.quat(self.rotation_offset),
            target_rotations=wp.array([pose[3:]], dtype=wp.vec4, device=device),
        )
        self.solver = ik.IKSolver(
            self.model,
            n_problems=1,
            objectives=[
                self.position,
                self.rotation,
                ik.IKObjectiveJointLimit(
                    joint_limit_lower=self.model.joint_limit_lower,
                    joint_limit_upper=self.model.joint_limit_upper,
                    weight=10.0,
                ),
            ],
            lambda_initial=0.025,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.ik_q = wp.array(self.q[None], dtype=float, device=device)
        self.use_graph = use_graph and (self.model.device.is_cuda or _cpu_graphs_available())
        self.ik_graphs = {}
        self.bodies, self.pads = [], []

    def fk(self, q):
        self.state.joint_q.assign(np.asarray(q, dtype=np.float32))
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self._poses = self.state.body_q.numpy().copy()
        return self._poses

    def tcp(self):
        p = self._poses[self.link]
        return np.r_[p[:3] + rotate(p[3:], self.offset), multiply(p[3:], self.rotation_offset)]

    def solve(self, pose, *, opening=0.035, iterations=12):
        self.position.set_target_position(0, wp.vec3(pose[:3]))
        self.rotation.set_target_rotation(0, wp.vec4(pose[3:]))
        if self.use_graph:
            if iterations not in self.ik_graphs:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self.solver.step(self.ik_q, self.ik_q, iterations=iterations)
                self.ik_graphs[iterations] = capture.graph
            wp.capture_launch(self.ik_graphs[iterations])
        else:
            self.solver.step(self.ik_q, self.ik_q, iterations=iterations)
        self.q = self.ik_q.numpy()[0].copy()
        if self.gripper:
            self.q[-2:] = opening
        self.ik_q.assign(self.q[None])
        self.fk(self.q)
        return self.q.copy()

    def build(self, builder, cfg):
        poses = self.state.body_q.numpy()
        shape_map = {}
        for name, pose in zip(self.raw.body_label, poses, strict=True):
            self.bodies.append(
                builder.add_link(
                    xform=wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:])),
                    is_kinematic=True,
                    label=f"{self.label}/{name}",
                )
            )
        for i in range(self.raw.shape_count):
            body = self.raw.shape_body[i]
            visible = bool(self.raw.shape_flags[i] & int(newton.ShapeFlags.VISIBLE))
            collidable = bool(self.raw.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES))
            pad = (
                body in self.fingers
                and self.raw.shape_type[i] == newton.GeoType.BOX
                and abs(self.raw.shape_transform[i][2] - 0.04525) < 1e-5
            )
            if not visible and not pad and not (self.full_collisions and collidable):
                continue
            material = cfg.copy()
            material.is_visible = visible
            material.has_shape_collision = pad or (self.full_collisions and collidable)
            material.has_particle_collision = False
            material.mu = 1.0 if pad else cfg.mu
            material.gap = 0.0004
            shape = builder.add_shape(
                body=-1 if body < 0 else self.bodies[body],
                type=self.raw.shape_type[i],
                xform=self.raw.shape_transform[i],
                scale=self.raw.shape_scale[i],
                src=self.raw.shape_source[i],
                color=self.raw.shape_color[i],
                cfg=material,
                label=f"{self.label}/shape_{i}",
            )
            if pad:
                self.pads.append(shape)
            shape_map[i] = shape
        # Preserve the URDF assembly filters. Full link/cable contacts must
        # not introduce fictitious contact forces within one rigid robot.
        for a, b in self.raw.shape_collision_filter_pairs:
            if a in shape_map and b in shape_map:
                builder.add_shape_collision_filter_pair(shape_map[a], shape_map[b])
        for i, a in enumerate(self.pads):
            for b in self.pads[i + 1 :]:
                builder.add_shape_collision_filter_pair(a, b)


class PlugRest:
    """Support the metal nose and cable boot while leaving the pinch faces free."""

    def __init__(self, base_z=0.0, *, pose=None):
        self.base_z = float(base_z)
        self.pose = pose

    def build(self, builder, cfg):
        plug = np.asarray(builder.body_q[0] if self.pose is None else self.pose)
        for z, radius in ((-0.02125, 0.0042), (0.0035, 0.0029)):
            point = plug[:3] + rotate(plug[3:], [0, 0, z])
            top = float(point[2] - radius)
            height = top - self.base_z
            if height <= 0:
                continue
            rest = cfg.copy()
            rest.is_visible = True
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(point[0], point[1], self.base_z + height / 2)),
                hx=0.0025,
                hy=0.006,
                hz=height / 2,
                cfg=rest,
                color=(0.36, 0.40, 0.43),
                label="pickup/plug_rest",
            )
