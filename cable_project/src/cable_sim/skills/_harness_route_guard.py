# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collision previews for the existing dynamic Z-harness scene."""

import numpy as np

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate


class HarnessRouteGuard:
    """Check robot and fixed-scene contacts on a scratch state of the actual model.

    Material contacts are excluded because the grasped cable is dynamic. The
    original model's collision filters and shape geometry remain authoritative.
    """

    def __init__(self, experiment, *, payload_body=None, payload_arm=None):
        self.experiment = experiment
        self.routing_bench = experiment.bench
        self.model = experiment.asset.model
        self.state = self.model.state()
        self.pipeline = newton.CollisionPipeline(self.model, contact_matching="disabled", rigid_contact_max=16384)
        self.contacts = self.pipeline.contacts()
        self.shape_body = self.model.shape_body.numpy()
        self.owners = np.full(self.model.body_count, -1, dtype=int)
        self.owners[experiment.asset.rod_bodies + experiment.asset.plug_bodies] = -2
        for index, arm in enumerate(experiment.arms.arms):
            self.owners[arm.bodies] = index
        self.payload_body = payload_body
        self.payload_arm = payload_arm
        self.preview_pair_tolerances = {}
        self.last_witness = None
        self.capture_witness = False
        if payload_body is not None:
            if payload_arm not in (0, 1):
                raise ValueError("PAYLOAD_ARM_REQUIRED")
            self.owners[payload_body] = -3
            tcp = np.asarray(experiment.arms.arms[payload_arm].tcp())
            payload = experiment.asset.state.body_q.numpy()[payload_body]
            self.payload_relative_position = rotate(inverse(tcp[3:]), payload[:3] - tcp[:3])
            self.payload_relative_rotation = multiply(inverse(tcp[3:]), payload[3:])

    def penetration(self, *, angle=0.8):
        """Return the largest robot/environment or robot/robot penetration [m]."""
        self.last_witness = None
        e = self.experiment
        poses = e.asset.state.body_q.numpy().copy()
        for arm in e.arms.arms:
            poses[arm.bodies] = arm._poses
        if getattr(self, "payload_body", None) is not None:
            tcp = np.asarray(e.arms.arms[self.payload_arm].tcp())
            poses[self.payload_body, :3] = tcp[:3] + rotate(tcp[3:], self.payload_relative_position)
            poses[self.payload_body, 3:] = multiply(tcp[3:], self.payload_relative_rotation)
        self.state.body_q.assign(poses)
        try:
            self.pipeline.collide(self.state, self.contacts)
            count = int(self.contacts.rigid_contact_count.numpy()[0])
            if count >= self.contacts.rigid_contact_max:
                raise ValueError("ROUTING_COLLISION_BUFFER_FULL")
            shapes0 = self.contacts.rigid_contact_shape0.numpy()[:count]
            shapes1 = self.contacts.rigid_contact_shape1.numpy()[:count]
            body0, body1 = self.shape_body[shapes0], self.shape_body[shapes1]
            owner0, owner1 = np.full(count, -1), np.full(count, -1)
            owner0[body0 >= 0] = self.owners[body0[body0 >= 0]]
            owner1[body1 >= 0] = self.owners[body1[body1 >= 0]]
            selected = ((owner0 >= 0) | (owner1 >= 0)) & (owner0 != -2) & (owner1 != -2)
            if getattr(self, "payload_body", None) is not None:
                payload_pair = ((owner0 == -3) & (owner1 != -2) & (owner1 != -3) & (owner1 != self.payload_arm)) | (
                    (owner1 == -3) & (owner0 != -2) & (owner0 != -3) & (owner0 != self.payload_arm)
                )
                selected = (selected & (owner0 != -3) & (owner1 != -3)) | payload_pair
            indices = np.flatnonzero(selected)
            if not len(indices):
                return 0.0, None
            points = []
            for bodies, array in (
                (body0, self.contacts.rigid_contact_point0),
                (body1, self.contacts.rigid_contact_point1),
            ):
                p = array.numpy()[:count][indices].copy()
                ids = bodies[indices]
                dynamic = ids >= 0
                p[dynamic] = poses[ids[dynamic], :3] + rotate(poses[ids[dynamic], 3:], p[dynamic])
                points.append(p)
            normals = self.contacts.rigid_contact_normal.numpy()[:count][indices]
            depth = self.contacts.rigid_contact_margin0.numpy()[:count][indices]
            depth += self.contacts.rigid_contact_margin1.numpy()[:count][indices]
            depth -= np.sum((points[1] - points[0]) * normals, axis=1)
            if getattr(self, "preview_pair_tolerances", None):
                keep = np.ones(len(indices), dtype=bool)
                for position, contact in enumerate(indices):
                    pair = frozenset((self.model.shape_label[shapes0[contact]], self.model.shape_label[shapes1[contact]]))
                    limit = self.preview_pair_tolerances.get(pair)
                    if limit is not None and depth[position] <= limit:
                        keep[position] = False
                if not np.any(keep):
                    return 0.0, None
                indices, depth = indices[keep], depth[keep]
            worst = int(np.argmax(depth))
            pair = (self.model.shape_label[shapes0[indices[worst]]], self.model.shape_label[shapes1[indices[worst]]])
            if not self.capture_witness:
                return max(0.0, float(depth[worst])), pair
            # ``points`` is indexed before optional pair-tolerance filtering.
            contact_index = int(indices[worst])
            raw0 = self.contacts.rigid_contact_point0.numpy()[contact_index].copy()
            raw1 = self.contacts.rigid_contact_point1.numpy()[contact_index].copy()
            world = []
            for raw, body_id in ((raw0, body0[contact_index]), (raw1, body1[contact_index])):
                world.append((poses[body_id, :3] + rotate(poses[body_id, 3:], raw)).tolist() if body_id >= 0 else raw.tolist())
            shape_ids = (int(shapes0[contact_index]), int(shapes1[contact_index]))
            body_ids = (int(body0[contact_index]), int(body1[contact_index]))
            self.last_witness = {"shape_ids": list(shape_ids), "shape_labels": list(pair),
                                 "body_ids": list(body_ids),
                                 "body_labels": [self.model.body_label[i] if i >= 0 else "world" for i in body_ids],
                                 "shape_types": [int(self.model.shape_type.numpy()[i]) for i in shape_ids],
                                 "shape_scales": self.model.shape_scale.numpy()[list(shape_ids)].tolist(),
                                 "world_points_m": world,
                                 "normal": self.contacts.rigid_contact_normal.numpy()[contact_index].tolist(),
                                 "depth_m": max(0.0, float(depth[worst]))}
            return max(0.0, float(depth[worst])), pair
        finally:
            self.model.bvh_build_shapes(e.asset.state)
