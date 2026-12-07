# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental prescribed scissors and binary Cosserat cable separation.

Only registered tools can issue geometric cutting events. The host-side event
search and topology rebuild are not differentiable or CUDA-graph capturable.
Dimensions are in metres; the opening angle is in radians.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim._scissor_geometry import (
    ADAPTER_LENGTH,
    BODY_DIAMETER,
    BODY_LENGTH,
    MOUNT_LENGTH,
    NOSE_LENGTH,
    blade_geometry,
    pneumatic_visuals,
)
from cable_sim._scissor_surface import CableCutSurface
from cable_sim._scissor_topology import CableTopology

__all__ = ["CableCutSurface", "CableScissors", "ScissorTool"]


def _pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all() or abs(np.linalg.norm(value[3:]) - 1) > 1e-6:
        raise ValueError("A pose requires xyz [m] and a unit xyzw quaternion.")
    return value.copy()


class ScissorTool:
    """Experimental base and two kinematic, interleaved rigid blades.

    Mount +X points from the pivot to the tips, +Y spans the opening, and +Z
    is the hinge axis. The two facing blade surfaces meet at mount z=0.
    Positive opening angles open the blades; negative angles pass the edges.
    ``mount_pose`` is the blade-pivot frame in world space, not the arm flange.
    The rear adapter meets the flange at local x=-0.197 m. The housing follows
    GT-NR30 dimensions; the adapter and blades are simulation approximations.
    The base and blade bodies are prescribed through the native target API.
    """

    def __init__(
        self,
        *,
        mount_pose=(0, 0, 0, 0, 0, 0, 1),
        angle=0.8,
        heel=0.018,
        tip=0.095,
        width=0.014,
        thickness=0.002,
        guide_half_gap=0.0,
        label="scissors",
    ):
        self.mount_pose = _pose(mount_pose)
        if not (0 < heel < tip) or not np.isfinite([heel, tip, width, thickness]).all() or min(width, thickness) <= 0:
            raise ValueError("Require 0 < heel < tip and positive blade width/thickness.")
        self.heel, self.tip, self.width, self.thickness = heel, tip, width, thickness
        if not np.isfinite(guide_half_gap) or guide_half_gap < 0:
            raise ValueError("guide_half_gap must be finite and nonnegative [m].")
        self.guide_half_gap = guide_half_gap
        self.label = label
        self.angle = self._angle(angle)
        self.bodies, self.shapes, self.surfaces = [], [], {}
        self.blade_shapes = []

    @staticmethod
    def _angle(value):
        if not np.isfinite(value) or not -0.5 <= value <= 1.5:
            raise ValueError("Scissor opening angle must be in [-0.5, 1.5] rad.")
        return float(value)

    def command(self, *, mount_pose=None, angle=None):
        """Prescribe the mounting pose [m, xyzw] and total opening angle [rad]."""
        if mount_pose is not None:
            self.mount_pose = _pose(mount_pose)
        if angle is not None:
            self.angle = self._angle(angle)

    def poses(self, *, mount_pose=None, angle=None):
        """Return the base and blade world poses [m, xyzw]."""
        p = self.mount_pose if mount_pose is None else mount_pose
        a = self.angle if angle is None else angle
        result = [p.copy()]
        for sign in (1, -1):
            q = np.array([0, 0, np.sin(sign * a / 4), np.cos(a / 4)])
            result.append(np.r_[p[:3] + rotate(p[3:], [0, 0, sign * self.thickness / 2]), multiply(p[3:], q)])
        return np.asarray(result)

    def build(self, builder, cfg):
        """Author rigid bodies and collision shapes before model finalization."""
        if self.bodies:
            raise ValueError("A ScissorTool can be built into only one asset.")
        collision = cfg.copy()
        collision.is_visible = False
        for i, p in enumerate(self.poses()):
            body = builder.add_link(
                xform=wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])),
                mass=0.15 if i == 0 else 0.03,
                inertia=wp.mat33(np.eye(3) * 1e-4),
                lock_inertia=True,
                is_kinematic=True,
                label=f"{self.label}_{('base', 'upper_blade', 'lower_blade')[i]}",
            )
            self.bodies.append(body)
            if i == 0:
                axial = wp.quat(0, np.sqrt(0.5), 0, np.sqrt(0.5))
                base = builder.add_shape_cylinder(
                    body,
                    xform=wp.transform(wp.vec3(-NOSE_LENGTH - BODY_LENGTH / 2, 0, 0), axial),
                    radius=BODY_DIAMETER / 2,
                    half_height=BODY_LENGTH / 2,
                    cfg=collision,
                )
                nose = builder.add_shape_cylinder(
                    body,
                    xform=wp.transform(wp.vec3(-NOSE_LENGTH / 2, 0, 0), axial),
                    radius=0.018,
                    half_height=NOSE_LENGTH / 2,
                    cfg=collision,
                )
                hinge = builder.add_shape_cylinder(
                    body,
                    radius=0.008,
                    half_height=self.thickness * 2.5,
                    cfg=collision,
                    color=wp.vec3(0.65, 0.46, 0.18),
                )
                self.shapes.extend([base, nose, hinge])
                self.surfaces.update({base: "base", nose: "nose", hinge: "hinge"})
                collar = builder.add_shape_cylinder(
                    body,
                    xform=wp.transform(wp.vec3(-MOUNT_LENGTH + ADAPTER_LENGTH / 2, 0, 0), axial),
                    radius=0.0315,
                    half_height=ADAPTER_LENGTH / 2,
                    cfg=collision,
                )
                self.shapes.append(collar)
                self.surfaces[collar] = "mount_collar"
                # Noncutting feed guides keep a loose strand inside the fixture
                # while the two offset blades pass. Their slot remains open
                # along X and Z; all contacts use the ordinary native solver.
                if self.guide_half_gap:
                    guide_cfg = collision.copy()
                    guide_cfg.is_visible = True
                    for zsign in (-1, 1):
                        for ysign in (-1, 1):
                            guide = builder.add_shape_box(
                                body,
                                xform=wp.transform(
                                    wp.vec3(
                                        (self.heel + self.tip) / 2,
                                        ysign * (self.guide_half_gap + 0.002),
                                        zsign * 0.006,
                                    )
                                ),
                                hx=(self.tip - self.heel) / 2,
                                hy=0.002,
                                hz=0.0015,
                                cfg=guide_cfg,
                                color=wp.vec3(0.23, 0.29, 0.33),
                            )
                            self.shapes.append(guide)
                            self.surfaces[guide] = "noncutting_feed_guide"
            else:
                sign = 1 if i == 1 else -1
                # Bevel the inward edge to the common shear plane. A square
                # inward face acts like a gripper and ejects the intact strand
                # sideways before the two edges can pass it.
                vertices, faces, bevel = blade_geometry(self, sign)
                faces = np.vstack((faces, bevel))
                mesh = newton.Mesh(vertices, faces.reshape(-1), compute_inertia=False)
                shape = builder.add_shape_convex_hull(
                    body,
                    mesh=mesh,
                    cfg=collision,
                    color=wp.vec3(0.63, 0.68, 0.73),
                )
                self.shapes.append(shape)
                self.blade_shapes.append(shape)
                # This marks the solid blade, not all its faces as cutting edges.
                # Only the y=0, z=0 inward line in the mounting frame can cut.
                self.surfaces[shape] = "blade: inward edge / side / back"
                carrier = builder.add_shape_box(
                    body,
                    xform=wp.transform(wp.vec3(0.0185, sign * self.width * 0.72, 0)),
                    hx=0.0245,
                    hy=0.007,
                    hz=0.005,
                    cfg=collision,
                )
                self.shapes.append(carrier)
                self.surfaces[carrier] = "noncutting_jaw_carrier"
        for i, a in enumerate(self.shapes):
            for b in self.shapes[i + 1 :]:
                builder.add_shape_collision_filter_pair(a, b)
        self.visual_shapes = pneumatic_visuals(builder, self)

    def edge_lines(self):
        """Return effective cutting-edge endpoints in world space [m]."""
        lines = []
        for sign in (1, -1):
            h = sign * self.angle / 2
            local = np.array(
                [[self.heel * np.cos(h), self.heel * np.sin(h), 0], [self.tip * np.cos(h), self.tip * np.sin(h), 0]]
            )
            lines.append(self.mount_pose[:3] + rotate(self.mount_pose[3:], local))
        return np.asarray(lines)


@dataclass(frozen=True)
class _CutEvent:
    tool: ScissorTool
    stroke: int
    material_s: float
    point: tuple
    fraction: float
    opening: float
    support: tuple
    clearance: tuple
    authority: object


class CableScissors:
    """Experimental scissors-only cutting controller for a :class:`CableAsset`.

    Register tools already authored with ``CableAsset(..., tools=[tool])``.
    Call ``step`` in place of ``asset.step``. Cutting is evaluated before each
    physical substep using the actual previous cable poses and a swept target
    motion. ``cut_connection`` also exposes an explicit, immediate command for
    an existing material connection, independently of tool pose and blade sweep.
    """

    def __init__(self, asset, tools):
        self.asset = asset
        self.tools = tuple(tools)
        if not self.tools or len(set(self.tools)) != len(self.tools):
            raise ValueError("Register at least one distinct scissor tool.")
        if any(type(t) is not ScissorTool or t not in asset.tools or len(t.bodies) != 3 for t in self.tools):
            raise ValueError("Only explicitly authored ScissorTool instances can register.")
        if getattr(asset, "cutting", None) is not None:
            raise ValueError("An asset can have only one cutting controller.")
        self._authority = object()
        self.topology = CableTopology(asset, self._authority, self.tools)
        asset.cutting = self
        self._previous = {t: (t.mount_pose.copy(), t.angle) for t in self.tools}
        self._armed = {t: [] for t in self.tools}
        self._closing = dict.fromkeys(self.tools, False)
        self._stroke = dict.fromkeys(self.tools, 0)
        self._previous_cable = asset.state.body_q.numpy().copy()
        self.events = []
        self.debug = []
        self.time = 0.0
        self.automatic_cutting = True

    @property
    def automatic_cutting(self):
        """Whether blade sweeps automatically issue cuts; explicit commands remain available."""
        return self._automatic_cutting

    @automatic_cutting.setter
    def automatic_cutting(self, enabled):
        self._automatic_cutting = bool(enabled)
        if not self._automatic_cutting:
            for tool in self.tools:
                self._armed[tool].clear()
                self._closing[tool] = False

    def cut_connection(self, material_s):
        """Sever the connection at material arclength ``material_s`` [m].

        This explicit command removes the existing connection's elastic and
        damping forces. It does not require blade contact, add bodies, move
        material or change its velocity. Return False for an already cut face;
        reject coordinates inside a segment or at a cable endpoint.
        """
        if self.asset.model.device.is_capturing:
            raise RuntimeError("Connection cuts require host execution outside CUDA graphs.")
        s = float(material_s)
        pair = next(((a, b) for a, b in pairwise(self.topology.cells) if abs(a.hi - s) < 1e-8), None)
        if pair is None:
            raise ValueError("cut_connection requires an existing internal material connection [m].")
        left, right = pair
        poses = self.asset.state.body_q.numpy()
        point = (
            self.topology._offset(poses[left.body], left.length / 2)[:3]
            + self.topology._offset(poses[right.body], -right.length / 2)[:3]
        ) / 2
        if not self.topology.cut_connection(s):
            return False
        self.events.append(
            {
                "trigger": "command",
                "material_s_m": left.hi,
                "world_point_m": point.tolist(),
                "detected_time_s": self.time,
                "fragment_count": len(self.topology.fragments),
                "tool": self.tools[0].label,
                "stroke": None,
                "opening_rad": self.tools[0].angle,
                "sweep_fraction": None,
                "support_m": None,
                "clearance_m": None,
            }
        )
        self._previous_cable = self.asset.state.body_q.numpy()
        for tool in self.tools:
            self._previous[tool] = (tool.mount_pose.copy(), tool.angle)
            self._armed[tool].clear()
            self._closing[tool] = False
        return True

    def _candidates(self, poses, base, angle, tool):
        """Intersect cell axes and active material-joint gaps with the shear plane."""
        h = angle / 2
        ch, sh = np.cos(h), np.sin(h)
        sections = []
        local = {}
        cells = self.topology.cells
        p = poses[[c.body for c in cells]]
        base_inverse = inverse(base[3:])
        tangents = rotate(base_inverse, rotate(p[:, 3:], np.array([0.0, 0, 1])))
        centers = rotate(base_inverse, p[:, :3] - base[:3])
        for cell, center, tangent in zip(cells, centers, tangents, strict=True):
            local[cell.body] = (center, tangent)
            # An almost in-plane strand is not a transverse scissor cut.
            if abs(tangent[2]) < 0.2:
                continue
            z = -center[2] / tangent[2]
            if abs(z) > cell.length / 2 + 1e-9:
                continue
            s = cell.lo + z + cell.length / 2
            sections.append((s, cell.radius, center + z * tangent, tangent))
        # Native Cosserat stretch/shear lives in the gap between rigid cell
        # faces. That gap is connected material, not a hole in the cable. A
        # scissor through it must sever the existing face joint at its material
        # coordinate rather than miss the strand or fabricate a tiny cell.
        for fragment in self.topology.fragments:
            for left, right in pairwise(fragment):
                ca, ta = local[left.body]
                cb, tb = local[right.body]
                pa, pb = ca + ta * left.length / 2, cb - tb * right.length / 2
                dz = pb[2] - pa[2]
                if abs(dz) < 1e-10 or pa[2] * pb[2] > 0:
                    continue
                tangent = ta + tb
                tangent /= max(np.linalg.norm(tangent), 1e-20)
                if abs(tangent[2]) < 0.2:
                    continue
                point = pa + (-pa[2] / dz) * (pb - pa)
                sections.append((left.hi, max(left.radius, right.radius), point, tangent))
        for s, r, point, tangent in sections:
            x, y, _ = point
            # Exact support of a cylinder/plane ellipse along each inward normal.
            normals_xy = np.array([[sh, -ch], [sh, ch]])
            support = r * np.sqrt(1 + (normals_xy @ tangent[:2] / tangent[2]) ** 2)
            along = np.array([x * ch + y * sh, x * ch - y * sh])
            along_axes = np.array([[ch, sh], [ch, -sh]])
            along_support = r * np.sqrt(1 + (along_axes @ tangent[:2] / tangent[2]) ** 2)
            if np.any(along < tool.heel + along_support) or np.any(along > tool.tip - along_support):
                continue
            if min(s, self.topology.length - s) < r:
                continue
            if any(abs(s - cut) < 2 * r for cut in self.topology.cuts):
                continue
            clearance = normals_xy @ np.array([x, y])
            world = base[:3] + rotate(base[3:], [x, y, 0])
            yield s, r, world, clearance, support

    def _detect(self, current):
        events = []
        self.debug = []
        for tool in self.tools:
            base0, a0 = self._previous[tool]
            a1 = tool.angle
            if a1 >= a0 - 1e-10:
                if a1 > a0 + 1e-10:
                    self._armed[tool].clear()
                self._closing[tool] = False
                self.debug.append({"tool": tool.label, "status": "opening_or_stationary", "angle": a1})
                continue
            if not self._closing[tool]:
                self._stroke[tool] += 1
                self._closing[tool] = True
            # Bound blade travel and relative strand/base displacement by r/4.
            # This samples the sweep, not just the two endpoint distances.
            rmin = min(c.radius for c in self.topology.cells)
            common = min(len(current), len(self._previous_cable))
            travel = np.max(np.linalg.norm(current[:common, :3] - self._previous_cable[:common, :3], axis=1))
            rot = 2 * np.arccos(np.clip(abs(np.dot(base0[3:], tool.mount_pose[3:])), 0, 1))
            cable_rot = 2 * np.arccos(
                np.clip(np.abs(np.sum(current[:common, 3:] * self._previous_cable[:common, 3:], axis=1)), 0, 1)
            )
            travel += max(c.length for c in self.topology.cells) * np.max(cable_rot)
            travel += np.linalg.norm(base0[:3] - tool.mount_pose[:3]) + tool.tip * (abs(a1 - a0) + rot)
            count = max(2, int(np.ceil(travel / (rmin / 4))))
            if count > 20000:
                raise ValueError("Scissor motion exceeds sweep budget; subdivide the commanded motion.")
            for f in np.linspace(0, 1, count + 1):
                base = np.r_[(1 - f) * base0[:3] + f * tool.mount_pose[:3], slerp(base0[3:], tool.mount_pose[3:], f)]
                poses = current.copy()
                poses[:common, :3] = (1 - f) * self._previous_cable[:common, :3] + f * current[:common, :3]
                poses[:common, 3:] = slerp(self._previous_cable[:common, 3:], current[:common, 3:], f)
                angle = (1 - f) * a0 + f * a1
                candidates = list(self._candidates(poses, base, angle, tool))
                for s, r, p, clearance, support in candidates:
                    if any(abs(s - e.material_s) < 2 * r for e in events):
                        continue
                    nearby = [v for v in self._armed[tool] if abs(v - s) < 2 * r]
                    if np.all(clearance >= support) and not nearby:
                        self._armed[tool].append(s)
                        nearby = [s]
                    elif nearby:
                        # Follow a captured strand as it feeds axially through
                        # the shear plane, without resetting its entry witness.
                        self._armed[tool][self._armed[tool].index(nearby[0])] = s
                    if nearby and np.all(clearance <= -support):
                        events.append(
                            _CutEvent(
                                tool,
                                self._stroke[tool],
                                float(s),
                                tuple(p),
                                float(f),
                                float(angle),
                                tuple(support),
                                tuple(clearance),
                                self._authority,
                            )
                        )
                        self._armed[tool] = [v for v in self._armed[tool] if abs(v - s) >= 2 * r]
                # Keep the final geometric witness for the on-screen/JSON debugger.
                if f == 1:
                    self.debug.extend(
                        {
                            "tool": tool.label,
                            "s_m": float(s),
                            "angle": angle,
                            "clearance_m": d.tolist(),
                            "support_m": r.tolist(),
                            "status": "captured" if any(abs(v - s) < 2 * rad for v in self._armed[tool]) else "outside",
                        }
                        for s, rad, _p, d, r in candidates
                    )
            self.debug.append({"tool": tool.label, "status": "closing", "sweep_intervals": count, "angle": a1})
        return sorted(events, key=lambda e: e.fraction)

    def step(self, dt: float, *, targets=None):
        """Check swept blade coverage, apply validated cuts, then advance VBD [s]."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")
        a = self.asset
        if a.model.device.is_capturing:
            raise RuntimeError("Scissor events require host execution outside CUDA graphs.")
        current = a.state.body_q.numpy().copy()
        supplied = None if targets is None else targets.numpy().copy()
        if supplied is not None and supplied.shape != current.shape:
            raise ValueError("targets must match the current topology's body_count.")
        for event in self._detect(current) if self.automatic_cutting else ():
            if self.topology.apply(event):
                self.events.append(
                    {
                        "tool": event.tool.label,
                        "stroke": event.stroke,
                        "material_s_m": event.material_s,
                        "world_point_m": list(event.point),
                        "detected_time_s": self.time,
                        "sweep_fraction": event.fraction,
                        "opening_rad": event.opening,
                        "support_m": list(event.support),
                        "clearance_m": list(event.clearance),
                        "fragment_count": len(self.topology.fragments),
                    }
                )
        poses = a.state.body_q.numpy().copy()
        if supplied is not None:
            poses[: len(supplied)] = supplied
        for tool in self.tools:
            poses[tool.bodies] = tool.poses()
            self._previous[tool] = (tool.mount_pose.copy(), tool.angle)
        a.pipeline.configure(self.tools, self.topology.cells, self._armed, self._closing)
        # Retain the pre-solve cable state for the following interval's sweep.
        self._previous_cable = a.state.body_q.numpy().copy()
        target_array = wp.array(poses, dtype=wp.transform, device=a.model.device)
        a.step(dt, targets=target_array)
        self.time += dt
