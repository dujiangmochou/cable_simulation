# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Geometric cross-arm checks using the original URDF collision meshes."""

import numpy as np

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.scissors import ScissorTool


class ArmClearance:
    """Separate collision-only model; never advances robot or cable dynamics."""

    def __init__(self, left, right, *, device="cpu"):
        self.left, self.right = left, right
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        builder.add_builder(left.raw, label_prefix="left")
        self.split = builder.body_count
        builder.add_builder(right.raw, label_prefix="right")
        self.tool = ScissorTool(mount_pose=right.tcp(), angle=0.8)
        self.tool.build(builder, builder.ShapeConfig())
        # The tool and right wrist form one assembly; retain left/tool checks.
        shapes = [i for i, body in enumerate(builder.shape_body) if body >= self.split]
        for i, a in enumerate(shapes):
            for b in shapes[i + 1 :]:
                builder.add_shape_collision_filter_pair(a, b)
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.shape_body = self.model.shape_body.numpy()
        self.previous = None
        self.result = (0.0, None)

    def penetration(self, *, angle=0.8, poses=None):
        """Return largest cross-arm penetration [m] and the contacting link names."""
        if poses is None:
            self.tool.command(mount_pose=self.right.tcp(), angle=angle)
            poses = np.concatenate((self.left._poses, self.right._poses, self.tool.poses()))
        if self.previous is not None and np.max(np.abs(self.previous - poses)) < 1e-6:
            return self.result
        self.previous = poses.copy()
        self.result = self._measure(poses)
        return self.result

    def _measure(self, poses):
        self.state.body_q.assign(poses)
        self.pipeline.collide(self.state, self.contacts)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if not count:
            return 0.0, None
        shape0 = self.contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:count]
        body0, body1 = self.shape_body[shape0], self.shape_body[shape1]
        cross = (body0 >= 0) & (body1 >= 0) & ((body0 < self.split) != (body1 < self.split))
        if not cross.any():
            return 0.0, None
        indices = np.flatnonzero(cross)
        b0, b1 = body0[indices], body1[indices]
        p0 = self.contacts.rigid_contact_point0.numpy()[indices]
        p1 = self.contacts.rigid_contact_point1.numpy()[indices]
        p0 = poses[b0, :3] + rotate(poses[b0, 3:], p0)
        p1 = poses[b1, :3] + rotate(poses[b1, 3:], p1)
        normal = self.contacts.rigid_contact_normal.numpy()[indices]
        distance = np.sum((p1 - p0) * normal, axis=1)
        distance -= self.contacts.rigid_contact_margin0.numpy()[indices]
        distance -= self.contacts.rigid_contact_margin1.numpy()[indices]
        i = int(np.argmin(distance))
        return max(0.0, -float(distance[i])), (self.model.body_label[b0[i]], self.model.body_label[b1[i]])
