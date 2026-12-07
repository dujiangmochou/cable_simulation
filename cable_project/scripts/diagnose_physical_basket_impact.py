# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay a complete release snapshot and audit the physical basket impact."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim.examples.cable._physical_workcell import load_physical_workcell
from cable_sim.solvers.vbd.rigid_vbd_kernels import compute_cosserat_kappa_and_jacobian
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial
from newton import GeoType


@wp.kernel
def _rod_energy(
    poses: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    enabled: wp.array[bool],
    selected: wp.array[bool],
    material: CosseratRodMaterial,
    result: wp.array[wp.vec3],
):
    j = wp.tid()
    result[j] = wp.vec3(0.0)
    if enabled[j] and material.enabled[j] and selected[children[j]]:
        a, b = parents[j], children[j]
        pa = wp.transform_identity()
        ra = wp.transform_identity()
        if a >= 0:
            pa = poses[a]
            ra = rest[a]
        pb, rb = poses[b], rest[b]
        wa, wb = pa * xp[j], pb * xc[j]
        gap = (wp.transform_get_translation(pb) - wp.transform_get_translation(pa)) + (
            wp.transform_vector(pb, wp.transform_get_translation(xc[j]))
            - wp.transform_vector(pa, wp.transform_get_translation(xp[j]))
        )
        local = wp.quat_rotate_inv(wp.transform_get_rotation(wa), gap)
        linear = wp.vec3(local[2], local[0], local[1])
        e_linear = 0.5 * wp.dot(material.linear_stiffness[j], wp.cw_mul(linear, linear))
        angle, _jacobian, _valid = compute_cosserat_kappa_and_jacobian(
            wp.transform_get_rotation(wa),
            wp.transform_get_rotation(wb),
            wp.transform_get_rotation(ra * xp[j]),
            wp.transform_get_rotation(rb * xc[j]),
            material.rotation[j],
        )
        elastic = angle - material.plastic[j]
        e_angular = 0.5 * wp.dot(material.angular_stiffness[j], wp.cw_mul(elastic, elastic))
        # Quadratic storage for the Dahl differential law. It is bounded
        # by stress*strain work; the remaining work is dissipated.
        e_dahl = float(0.0)
        if material.dahl_enabled and material.dahl_tau[j] > 0.0:
            for axis in range(3):
                envelope = material.angular_stiffness[j][axis] * material.dahl_eps_max[j]
                if envelope > 0.0:
                    stress = material.dahl_stress[j][axis]
                    e_dahl += 0.5 * material.dahl_tau[j] * stress * stress / envelope
        result[j] = wp.vec3(e_linear, e_angular, e_dahl)


class ImpactAudit:
    """Read solved states without issuing another collision query."""

    def __init__(self, runtime, bodies, floor):
        self.r, self.ids, self.floor = runtime, np.asarray(bodies, dtype=int), floor
        self.model = runtime.asset.model
        self.mass = self.model.body_mass.numpy()[self.ids].astype(float)
        self.inertia = self.model.body_inertia.numpy()[self.ids].astype(float)
        self.com = self.model.body_com.numpy()[self.ids].astype(float)
        self.shape_body = self.model.shape_body.numpy()
        self.shape_type = self.model.shape_type.numpy()
        self.shape_scale = self.model.shape_scale.numpy()
        self.shape_transform = self.model.shape_transform.numpy()
        mask = np.zeros(self.model.body_count, dtype=bool)
        mask[self.ids] = True
        self.selected = wp.array(mask, dtype=bool, device=self.model.device)
        self.energies = wp.zeros(self.model.joint_count, dtype=wp.vec3, device=self.model.device)

    def read(self):
        a, m = self.r.asset, self.model
        q, v = a.state.body_q.numpy().astype(float), a.state.body_qd.numpy().astype(float)
        centers = q[self.ids, :3] + rotate(q[self.ids, 3:], self.com)
        inverse = q[self.ids, 3:].copy()
        inverse[:, :3] *= -1
        omega = rotate(inverse, v[self.ids, 3:])
        kinetic = float(0.5 * np.sum(self.mass[:, None] * v[self.ids, :3] ** 2))
        rotational = float(0.5 * np.einsum("bi,bij,bj->", omega, self.inertia, omega))
        gravitational = float(np.sum(self.mass * 9.81 * (centers[:, 2] - self.floor)))
        wp.launch(
            _rod_energy,
            m.joint_count,
            inputs=[
                a.state.body_q,
                m.body_q,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                m.joint_enabled,
                self.selected,
                a.solver._cosserat,
                self.energies,
            ],
            device=m.device,
        )
        linear, angular, dahl = self.energies.numpy().astype(float).sum(axis=0)
        return {
            "time_s": self.r.time,
            "speed_m_s": float(np.linalg.norm(v[self.ids, :3], axis=1).max()),
            "kinetic_J": kinetic,
            "rotational_J": rotational,
            "gravity_J": gravitational,
            "linear_elastic_J": float(linear),
            "angular_elastic_J": float(angular),
            "dahl_storage_J": float(dahl),
            "mechanical_J": float(kinetic + rotational + gravitational + linear + angular + dahl),
        }

    def contacts(self, previous, dt):
        a, s, c = self.r.asset, self.r.asset.solver, self.r.asset.contacts
        count = int(c.rigid_contact_count.numpy()[0])
        shapes = [getattr(c, f"rigid_contact_shape{i}").numpy()[:count] for i in (0, 1)]
        bodies = [self.shape_body[x] for x in shapes]
        selected = np.flatnonzero(np.isin(bodies[0], self.ids) | np.isin(bodies[1], self.ids))
        if not len(selected):
            return []
        before = wp.array(previous, dtype=wp.transform, device=a.model.device)
        # Reevaluate the final force with the actual start-of-step transforms.
        # The solver's body_q_prev has already advanced at finalization.
        force = s.collect_rigid_contact_forces(a.state.body_q, before, c, dt)[4].numpy()
        points = [getattr(c, f"rigid_contact_point{i}").numpy()[:count] for i in (0, 1)]
        normals = c.rigid_contact_normal.numpy()[:count]
        geometry = {}
        for i in selected:
            world, errors = [], []
            for side in (0, 1):
                shape = shapes[side][i]
                body = bodies[side][i]
                point = points[side][i]
                world.append(previous[body, :3] + rotate(previous[body, 3:], point) if body >= 0 else point)
                transform = self.shape_transform[shape]
                local = rotate(inverse(transform[3:]), point - transform[:3])
                scale, kind = self.shape_scale[shape], self.shape_type[shape]
                error = 0.0
                if kind == int(GeoType.CYLINDER):
                    error = max(0.0, abs(local[2]) - scale[1], np.linalg.norm(local[:2]) - scale[0])
                elif kind == int(GeoType.BOX):
                    error = max(0.0, float(np.max(np.abs(local) - scale)))
                errors.append(float(error))
            geometry[i] = {
                "normal": normals[i].tolist(),
                "surface_gap_before_m": float((world[1] - world[0]) @ normals[i]),
                "witness_outside_shape_m": errors,
                "body_local_points_m": [points[side][i].tolist() for side in (0, 1)],
            }
        return [
            {
                "shapes": [a.model.shape_label[x[i]] for x in shapes],
                "bodies": [int(x[i]) for x in bodies],
                "force_on_body1_N": force[i].tolist(),
                **geometry[i],
            }
            for i in selected
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("../runs/ten_cable_cut/random_initial"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=1.7)
    parser.add_argument("--substeps", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--save-from", type=float, default=0.25)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_WARNING
    r, basket, guard, setup = load_physical_workcell(args.initial, device=args.device)
    r.restore_state(args.snapshot)
    for controller in r.controllers:
        controller.automatic_cutting = False
    release = json.loads((args.snapshot.parent / "release_controller.json").read_text())
    wire = release["wire"]
    cells = [c for c in r.controllers[wire].topology.cells if c.body in release["bodies"]]
    bodies = list(release["bodies"])
    for end, body in enumerate(r.views[wire].plug_bodies):
        if (end == 0 and cells[0].lo == 0) or (end == 1 and cells[-1].hi == r.controllers[wire].topology.length):
            bodies.append(body)
    audit = ImpactAudit(r, bodies, basket.floor)
    r.asset.solver.iterations = args.iterations
    start = r.time
    rows, records, topologies = [audit.read()], {}, {}
    for frame in range(round(args.seconds * 60)):
        command = np.asarray(release["drop_hold_q"], dtype=float)
        command[-2:] = r.robots.arms[0].q[-2:] + np.clip(0.035 - r.robots.arms[0].q[-2:], -0.012 / 60, 0.012 / 60)
        r.robots.commands[0] = command
        if not r.robots.begin_control_interval(1 / 60, guard, end_tool_angle=r.tool.angle):
            raise RuntimeError(r.robots.message)
        for substep in range(args.substeps):
            dt = 1 / (60 * args.substeps)
            before = r.asset.state.body_q.numpy()
            r.step(dt)
            row = audit.read()
            if r.time - start >= args.save_from:
                row["contacts"] = audit.contacts(before, dt)
            rows.append(row)
            if substep == args.substeps - 1 and r.time - start >= args.save_from:
                r.save_state(args.output, f"state_{frame:04d}")
        r.asset.solver.check_cosserat_status()
        records[f"poses_{frame:05d}"] = r.asset.state.body_q.numpy()
        topologies[str(frame)] = [
            [[[c.body, c.lo, c.hi] for c in fragment] for fragment in controller.topology.fragments]
            for controller in r.controllers
        ]
        print(json.dumps(rows[-1]), flush=True)
        if rows[-1]["mechanical_J"] > 3 * rows[0]["mechanical_J"] + 0.01:
            break
    np.savez_compressed(args.output / "poses.npz", **records)
    r.save_state(args.output, "final")
    r.record.save(args.output / "episode.json")
    result = {
        "mode": "Exact full-state release restore, followed by coupled physical dynamics.",
        "setup": setup,
        "snapshot": str(args.snapshot.resolve()),
        "substeps": args.substeps,
        "iterations": args.iterations,
        "rows": rows,
        "force_limit": "Final forces are reevaluated after the last dual update, not integrated impulses.",
        "energy_limit": "mechanical_J excludes normal contact storage; each body has its recorded velocity.",
    }
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
