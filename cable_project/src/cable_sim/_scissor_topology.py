# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private conservative topology edits for detected cuts and explicit connection commands."""

import copy
import itertools
from dataclasses import dataclass

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.solvers.vbd.rod_cosserat import _ATTRIBUTES, _HISTORY_FIELDS


@dataclass
class _Cell:
    body: int
    shape: int
    lo: float
    hi: float
    radius: float

    @property
    def length(self):
        return self.hi - self.lo


class CableTopology:
    """Own material intervals and rebuild all solver/contact caches at a cut."""

    def __init__(self, asset, authority, tools):
        self.asset, self._authority, self._tools = asset, authority, tools
        self.cells = [
            _Cell(b, shape, float(lo), float(hi), float(r))
            for b, shape, lo, hi, r in zip(
                asset.rod_bodies, asset.rod_shapes, asset.rest_s[:-1], asset.rest_s[1:], asset.radii, strict=True
            )
        ]
        self.length = float(asset.rest_s[-1])
        self.cuts = []
        self.revision = 0
        self.fragments = [self.cells.copy()]
        self.adjacency = []
        self._update_metadata()

    def _update_metadata(self):
        self.cells.sort(key=lambda c: c.lo)
        self.fragments = [[]]
        for cell in self.cells:
            if self.fragments[-1] and any(abs(cell.lo - s) < 1e-9 for s in self.cuts):
                self.fragments.append([])
            self.fragments[-1].append(cell)
        self.body_fragment = {c.body: i for i, fragment in enumerate(self.fragments) for c in fragment}
        self.adjacency = [(a.body, b.body) for f in self.fragments for a, b in itertools.pairwise(f)]
        self.plug_fragment = [0, len(self.fragments) - 1]
        a = self.asset
        a.rod_bodies = [c.body for c in self.cells]
        a.rod_shapes = [c.shape for c in self.cells]
        a.lengths = np.array([c.length for c in self.cells])
        a.radii = np.array([c.radius for c in self.cells])
        a.rest_s = np.r_[self.cells[0].lo, [c.hi for c in self.cells]]

    @staticmethod
    def _offset(pose, distance):
        out = np.asarray(pose, dtype=float).copy()
        out[:3] += rotate(out[3:], [0, 0, distance])
        return out

    def apply(self, event):
        """Accept only complete-coverage events carrying the controller capability."""
        if (
            event.authority is not self._authority
            or event.tool not in self._tools
            or not np.all(np.asarray(event.clearance) <= -np.asarray(event.support))
        ):
            raise PermissionError("Topology separation requires a validated registered-scissors event.")
        return self._cut_at(event.material_s)

    def cut_connection(self, material_s):
        """Explicitly sever an existing material connection [m], without a sweep."""
        s = float(material_s)
        if not np.isfinite(s) or not 0 < s < self.length:
            raise ValueError("Connection coordinate must be finite and inside the cable.")
        boundary = next(
            (a.hi for a, b in itertools.pairwise(self.cells) if abs(a.hi - s) < 1e-8 and abs(a.hi - b.lo) < 1e-8), None
        )
        if boundary is None:
            raise ValueError("cut_connection requires an existing cell boundary; it does not split a segment.")
        return self._cut_at(boundary, command=True)

    def _cut_at(self, s, *, command=False):
        """Shared conservative rebuild for detected cuts and explicit commands."""
        if not np.isfinite(s) or not 0 < s < self.length:
            raise ValueError("Cut material coordinate must be inside the cable.")
        spacing = 1e-8 if command else 2 * self.asset.radius_at(s)
        if any(abs(s - v) < spacing for v in self.cuts):
            return False
        a = self.asset
        old_model, old_state = a.model, a.state
        poses = old_state.body_q.numpy().copy()
        velocities = old_state.body_qd.numpy().copy()
        forces = old_state.body_f.numpy().copy()
        histories = {name: getattr(old_state.vbd, f"cosserat_{name}").numpy().copy() for name in _HISTORY_FIELDS}
        model_attrs = {name: getattr(old_model.vbd, f"cosserat_{name}").numpy().copy() for name, _, _ in _ATTRIBUTES}
        for name in ("dahl_eps_max", "dahl_tau"):
            model_attrs[name] = getattr(old_model.vbd, name).numpy().copy()
        # Shape sources own device meshes/ctypes pointers and are immutable
        # here. Share them while copying all editable topology/material lists.
        sources = {id(src): src for src in a.builder.shape_source if src is not None}
        b = copy.deepcopy(a.builder, sources)
        # Use current runtime references, never the deformed state as the new rest pose.
        rest = old_model.body_q.numpy()
        b.body_q = [wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])) for p in rest]
        b.joint_X_p = list(old_model.joint_X_p.numpy())
        b.joint_X_c = list(old_model.joint_X_c.numpy())
        b.joint_enabled = list(old_model.joint_enabled.numpy())
        b.joint_target_ke = list(old_model.joint_target_ke.numpy())
        b.joint_target_kd = list(old_model.joint_target_kd.numpy())
        cells = copy.deepcopy(self.cells)
        epsilon = 1e-8
        interior = next((c for c in cells if c.lo + epsilon < s < c.hi - epsilon), None)
        if interior is not None:
            c = interior
            original_hi, h = c.hi, c.length
            left, right = s - c.lo, c.hi - s
            old = c.body
            offsets = (-right / 2, left / 2)
            mass = float(old_model.body_mass.numpy()[old])
            original_inertia = old_model.body_inertia.numpy()[old].astype(float)
            pieces = []
            for length, offset in zip((left, right), offsets, strict=True):
                fraction = length / h
                # Partition a uniform cylinder, preserving the parallel-axis sum.
                inertia = original_inertia * fraction
                correction = mass * fraction * (h * h - length * length) / 12
                inertia[0, 0] -= correction
                inertia[1, 1] -= correction
                pieces.append((mass * fraction, inertia, self._offset(rest[old], offset)))
            lm, li, lp = pieces[0]
            rm, ri, rp = pieces[1]
            b.body_q[old] = wp.transform(wp.vec3(lp[:3]), wp.quat(lp[3:]))
            b.body_mass[old], b.body_inv_mass[old] = lm, 1 / lm
            b.body_inertia[old], b.body_inv_inertia[old] = wp.mat33(li), wp.mat33(np.linalg.inv(li))
            new = b.add_link(
                xform=wp.transform(wp.vec3(rp[:3]), wp.quat(rp[3:])),
                mass=rm,
                inertia=wp.mat33(ri),
                lock_inertia=True,
                label=f"cut_cell_{self.revision + 1}",
            )
            proxy = b.ShapeConfig(
                density=0,
                ke=b.shape_material_ke[c.shape],
                kd=b.shape_material_kd[c.shape],
                mu=b.shape_material_mu[c.shape],
                is_visible=False,
                collision_filter_parent=False,
                gap=b.shape_gap[c.shape],
            )
            shape = b.add_shape_cylinder(new, radius=c.radius, half_height=right / 2, cfg=proxy)
            b.shape_scale[c.shape] = (c.radius, left / 2, 0.0)
            b.shape_collision_radius[c.shape] = float(np.hypot(c.radius, left / 2))
            # A joint at the negative face stays on the left piece; a joint at the
            # positive face is redirected to the right, with the same world anchor.
            for bodies, anchors in ((b.joint_parent, b.joint_X_p), (b.joint_child, b.joint_X_c)):
                for j, body in enumerate(bodies):
                    if body != old:
                        continue
                    anchor = np.asarray(anchors[j], dtype=float).copy()
                    positive = anchor[2] > s - (c.lo + h / 2)
                    bodies[j] = new if positive else old
                    anchor[2] -= offsets[1 if positive else 0]
                    anchors[j] = wp.transform(wp.vec3(anchor[:3]), wp.quat(anchor[3:]))
            original_pose = poses[old].copy()
            original_v = velocities[old].copy()
            original_force = forces[old].copy()
            poses = np.vstack((poses, self._offset(original_pose, offsets[1])))
            velocities = np.vstack((velocities, original_v))
            forces = np.vstack((forces, original_force * (right / h)))
            poses[old] = self._offset(original_pose, offsets[0])
            for body, offset in ((old, offsets[0]), (new, offsets[1])):
                velocities[body, :3] = original_v[:3] + np.cross(
                    original_v[3:], rotate(original_pose[3:], [0, 0, offset])
                )
            forces[old] *= left / h
            c.hi = s
            b.shape_type[c.shape] = newton.GeoType.CYLINDER
            cells.append(_Cell(new, shape, s, original_hi, c.radius))
        else:
            # A plane through an existing material face removes its entire 6-DOF
            # constraint, including all damping. No duplicate zero-length cell.
            boundary = min((c.hi for c in cells[:-1]), key=lambda x: abs(x - s))
            if abs(s - boundary) > epsilon:
                return False
            s = boundary
            left = next(c for c in cells if abs(c.hi - s) < epsilon)
            right = next(c for c in cells if abs(c.lo - s) < epsilon)
            # Background cables may use capsule proxies. Their overlapping
            # hemispheres were excluded while connected; a cut exposes flat
            # faces, not two initially interpenetrating rounded caps.
            for cell in (left, right):
                if b.shape_type[cell.shape] == newton.GeoType.CAPSULE:
                    b.shape_type[cell.shape] = newton.GeoType.CYLINDER
                    b.shape_collision_radius[cell.shape] = float(np.hypot(cell.radius, cell.length / 2))
            for j, (parent, child) in enumerate(zip(b.joint_parent, b.joint_child, strict=True)):
                if {parent, child} == {left.body, right.body}:
                    b.joint_enabled[j] = False
        b.joint_X_p = [wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])) for p in b.joint_X_p]
        b.joint_X_c = [wp.transform(wp.vec3(p[:3]), wp.quat(p[3:])) for p in b.joint_X_c]
        # Rebuild filters from actual active material connections. A split cannot
        # inherit an old neighbour's exclusion across the new free face.
        rod_shapes = {c.shape for c in cells}
        plug_shapes = {shape for group in a.plug_shapes for shape in group}
        rebuilt_shapes = rod_shapes | plug_shapes
        b.shape_collision_filter_pairs = [
            (i, j)
            for i, j in b.shape_collision_filter_pairs
            if not ((i in rod_shapes and j in rebuilt_shapes) or (j in rod_shapes and i in rebuilt_shapes))
        ]
        if interior is not None:
            for i, j in b.shape_collision_filter_pairs.copy():
                if i == interior.shape:
                    b.add_shape_collision_filter_pair(shape, j)
                elif j == interior.shape:
                    b.add_shape_collision_filter_pair(i, shape)
        for j, (parent, child) in enumerate(zip(b.joint_parent, b.joint_child, strict=True)):
            if b.joint_enabled[j] and parent >= 0:
                for i in b.body_shapes[parent]:
                    for k in b.body_shapes[child]:
                        b.add_shape_collision_filter_pair(i, k)
        for end in range(2):
            reach = max(a.radii[0 if end == 0 else -1], a.specs[end]["dimensions_m"]["boot_radius"])
            for c in cells:
                if (c.lo if end == 0 else self.length - c.hi) < reach:
                    for shape in a.plug_shapes[end]:
                        b.add_shape_collision_filter_pair(shape, c.shape)
        b.joint_parents, b.joint_children = {}, {}
        for j, (parent, child) in enumerate(zip(b.joint_parent, b.joint_child, strict=True)):
            if b.joint_enabled[j]:
                b.joint_parents.setdefault(child, []).append((parent, j))
                b.joint_children.setdefault(parent, []).append((child, j))
        # The far plug attachment starts as a loop outside the rod articulation.
        # Splitting the last cell can make it the sole root of the new fragment.
        endpoint = a.endpoint_joints[1]
        if b.joint_articulation[endpoint] < 0:
            child = b.joint_child[endpoint]
            reachable = any(
                art >= 0 and child in (parent, body)
                for art, parent, body in zip(b.joint_articulation, b.joint_parent, b.joint_child, strict=True)
            )
            if not reachable:
                b.add_articulation([endpoint], label=f"cut_plug_root_{self.revision + 1}")
        # Build in a temporary asset so a failed finalize leaves the running asset intact.
        candidate = copy.copy(a)
        candidate.builder = b
        candidate._build_runtime(old_model.device)
        for name, values in model_attrs.items():
            target = f"cosserat_{name}" if name not in ("dahl_eps_max", "dahl_tau") else name
            getattr(candidate.model.vbd, target).assign(values)
        candidate.solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        for state in (candidate.state, candidate.output):
            state.body_q.assign(poses)
            state.body_qd.assign(velocities)
            state.body_f.assign(forces)
            for name, values in histories.items():
                getattr(state.vbd, f"cosserat_{name}").assign(values)
        for name, values in histories.items():
            getattr(candidate.solver._cosserat, name).assign(values)
        # Preserve the solver policy used by the source asset, including plasticity.
        # CableAsset's native defaults are used unless the caller selected a mode.
        candidate.solver._cosserat_plasticity_mode = a.solver.cosserat_plasticity_mode
        for key in (
            "builder",
            "model",
            "initial_poses",
            "pipeline",
            "contacts",
            "solver",
            "state",
            "output",
            "_step_graphs",
            "_graph_warmed",
            "_graph_targets",
        ):
            setattr(a, key, getattr(candidate, key))
        self.cells = cells
        self.cuts = sorted([*self.cuts, float(s)])
        self.revision += 1
        self._update_metadata()
        return True

    def invariants(self):
        """Return material length [m], cable mass [kg] and connectivity diagnostics."""
        a = self.asset
        return {
            "reference_length_m": float(sum(c.length for c in self.cells)),
            "cable_mass_kg": float(a.model.body_mass.numpy()[a.rod_bodies].sum()),
            "fragments": len(self.fragments),
            "cells": len(self.cells),
            "cuts_m": self.cuts.copy(),
            "plug_fragments": self.plug_fragment.copy(),
            "revision": self.revision,
        }
