# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check robot, cutter and workcell geometry for a prescribed motion preview."""

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._tangled_workcell import Workcell
from cable_sim.scissors import ScissorTool


class WorkcellClearance:
    """Retain nonadjacent self contacts, cross-arm contacts and fixture contacts.

    Adjacent links, the hand assembly and the cutter's flange attachment are
    excluded. Fixed robot bases may touch their mounting beam. Cable contact is
    deliberately outside this geometric robot-path check.
    """

    def __init__(
        self,
        left,
        right,
        rig,
        *,
        table_z=0.75,
        device="cpu",
        basket=None,
        table_bounds_m=None,
        cutter_arm_clearance_m=0.0,
    ):
        self.left, self.right = left, right
        if not np.isfinite(cutter_arm_clearance_m) or not 0 <= cutter_arm_clearance_m <= 0.04:
            raise ValueError("INVALID_CUTTER_ARM_CLEARANCE")
        self.cutter_arm_clearance_m = float(cutter_arm_clearance_m)
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        owners = []
        self.body_maps = []
        cfg = builder.ShapeConfig(gap=self.cutter_arm_clearance_m, is_visible=False)
        for arm_index, arm in enumerate((left, right)):
            mapping = []
            for pose in arm._poses:
                mapping.append(builder.add_link(xform=wp.transform(pose[:3], pose[3:]), is_kinematic=True))
            self.body_maps.append(np.asarray(mapping))
            for i, flags in enumerate(arm.raw.shape_flags):
                if not flags & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    continue
                body = arm.raw.shape_body[i]
                builder.add_shape(
                    body=-1 if body < 0 else mapping[body],
                    type=arm.raw.shape_type[i],
                    xform=arm.raw.shape_transform[i],
                    scale=arm.raw.shape_scale[i],
                    src=arm.raw.shape_source[i],
                    cfg=cfg,
                    label=f"{arm.label}/{arm.raw.body_label[body] if body >= 0 else 'base'}",
                )
                owners.append((arm_index, body))
        self.tool = ScissorTool(mount_pose=right.tcp(), angle=0.8)
        start = builder.shape_count
        self.tool.build(builder, cfg)
        owners.extend((2, builder.shape_body[i]) for i in range(start, builder.shape_count))
        fixtures = Workcell(table_z, rig=rig, table_bounds_m=table_bounds_m)
        geometry = newton.ModelBuilder()
        fixtures.build(geometry, geometry.ShapeConfig())
        aliases = {"table/mat": "table", "stand/column": "column", "stand/beam": "beam"}
        for raw_name, center, half, _color, _roughness, _metallic in fixtures.boxes:
            if "groove" in raw_name:
                continue
            name = aliases.get(raw_name, raw_name)
            builder.add_shape_box(
                -1, xform=wp.transform(center), hx=half[0], hy=half[1], hz=half[2], cfg=cfg, label=name
            )
            owners.append((3, name))
        if basket is not None:
            basket.build(builder, cfg)
            owners.extend((3, name) for name, _center, _half in basket.boxes)
        for a, first in enumerate(owners):
            for b in range(a + 1, len(owners)):
                second = owners[b]
                ignore = False
                if first[0] == second[0]:
                    if first[0] in (0, 1):
                        ignore = abs(first[1] - second[1]) <= 1
                        if first[0] == 0:
                            ignore |= min(first[1], second[1]) >= 5
                    else:
                        ignore = True
                elif first[0] == 1 and second[0] == 2:
                    ignore = first[1] >= 5
                elif first[0] in (0, 1) and second[0] == 3:
                    plate = "stand/grasp_arm_plate" if first[0] == 0 else "stand/scissor_arm_plate"
                    ignore = first[1] <= 0 and second[1] in ("beam", plate)
                if ignore:
                    builder.add_shape_collision_filter_pair(a, b)
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.shape_body = self.model.shape_body.numpy()
        self.owners = owners

    def _distances(self, angle):
        poses = self.state.body_q.numpy()
        for arm, mapping in zip((self.left, self.right), self.body_maps, strict=True):
            poses[mapping] = arm._poses
        self.tool.command(mount_pose=self.right.tcp(), angle=angle)
        poses[self.tool.bodies] = self.tool.poses()
        self.state.body_q.assign(poses)
        self.pipeline.collide(self.state, self.contacts)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if not count:
            return np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
        shape0 = self.contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:count]
        body0, body1 = self.shape_body[shape0], self.shape_body[shape1]
        point0 = self.contacts.rigid_contact_point0.numpy()[:count].copy()
        point1 = self.contacts.rigid_contact_point1.numpy()[:count].copy()
        for body, point in ((body0, point0), (body1, point1)):
            dynamic = body >= 0
            point[dynamic] = poses[body[dynamic], :3] + rotate(poses[body[dynamic], 3:], point[dynamic])
        normal = self.contacts.rigid_contact_normal.numpy()[:count]
        distance = np.sum((point1 - point0) * normal, axis=1)
        distance -= self.contacts.rigid_contact_margin0.numpy()[:count]
        distance -= self.contacts.rigid_contact_margin1.numpy()[:count]
        return distance, shape0, shape1

    def penetration(self, *, angle=0.8):
        """Return overlap or configured cutter-arm clearance deficit [m]."""
        distance, a, b = self._distances(angle)
        if not len(distance):
            return 0.0, None
        if self.cutter_arm_clearance_m:
            for i, (first, second) in enumerate(zip(a, b, strict=True)):
                owners = self.owners[first], self.owners[second]
                if any(x[0] == 1 and x[1] < 5 for x in owners) and any(x[0] == 2 for x in owners):
                    distance[i] -= self.cutter_arm_clearance_m
        i = int(np.argmin(distance))
        return max(0.0, -float(distance[i])), (self.model.shape_label[a[i]], self.model.shape_label[b[i]])
