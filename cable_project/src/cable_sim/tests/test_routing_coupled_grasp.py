# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regress Coulomb grasp stability when a stiff Cosserat joint loads the plug."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._rigid_coloring import separate_contact_color_domains
from cable_sim.solvers import SolverVBD


def simulate_coupled_grip(com_offset=0.00846, *, iterations=64):
    mode, threshold = "sticky", 0.0005
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=18000, kd=15, mu=0.35, gap=0.0002)
    box = builder.add_link(
        xform=wp.transform(wp.vec3(com_offset, 0, 0.05)),
        com=wp.vec3(-com_offset, 0, 0),
        mass=0.007,
        inertia=wp.diag(wp.vec3(1e-7, 2e-7, 2.5e-7)),
    )
    builder.add_shape_box(box, xform=wp.transform(wp.vec3(-com_offset, 0, 0)), hx=0.009, hy=0.0055, hz=0.003, cfg=cfg)
    wrist = builder.add_link(
        xform=wp.transform(wp.vec3(0, 0, 0.055)), mass=0.5, inertia=wp.diag(wp.vec3(1e-3)), label="robot/wrist"
    )
    joint = builder.add_joint_revolute(
        -1, wrist, parent_xform=wp.transform(wp.vec3(0, 0, 0.055)), axis=wp.vec3(1, 0, 0), target_ke=200, target_kd=5
    )
    joints = [joint]
    cfg.mu = 0.8
    for sign in (-1, 1):
        jaw = builder.add_link(
            xform=wp.transform(wp.vec3(0, sign * 0.0131, 0.055)),
            mass=0.0291,
            inertia=wp.diag(wp.vec3(2e-6)),
            label=f"robot/finger{sign}",
        )
        builder.add_shape_box(jaw, hx=0.00875, hy=0.0076, hz=0.00925, cfg=cfg)
        joints.append(
            builder.add_joint_prismatic(
                wrist,
                jaw,
                parent_xform=wp.transform(wp.vec3(0, sign * 0.0131, 0)),
                axis=wp.vec3(0, sign, 0),
                target_pos=-0.0046,
                target_ke=3500,
                target_kd=20,
            )
        )
    builder.add_articulation(joints)
    load = builder.add_link(xform=wp.transform(wp.vec3(0.022, 0, 0.05)), mass=0.001, inertia=wp.diag(wp.vec3(2e-8)))
    material_rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)
    material_joint = builder.add_joint_rod(
        box,
        load,
        parent_xform=wp.transform(wp.vec3(0.010 - com_offset, 0, 0), material_rotation),
        child_xform=wp.transform(wp.vec3(-0.012, 0, 0), material_rotation),
        stretch_stiffness=45000,
        shear_stiffness=15000,
        bend_stiffness=0.002,
        twist_stiffness=0.00075,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    builder.add_articulation([material_joint])
    builder.color()
    groups = [list(g) for g in builder.body_color_groups]

    def color_of(body):
        return next(i for i, group in enumerate(groups) if body in group)

    if color_of(box) != color_of(jaw):
        for body in [box, load]:
            old = color_of(body)
            groups[old].remove(body)
            groups[1 - old].append(body)
    builder.body_color_groups = [np.asarray(g, dtype=np.int32) for g in groups]
    separate_contact_color_domains(builder, ["robot/"])
    model = builder.finalize(device="cpu")
    pipeline = newton.CollisionPipeline(model, contact_matching=mode, contact_matching_pos_threshold=threshold)
    solver = SolverVBD(
        model,
        iterations=iterations,
        rigid_compliant_alm=True,
        rigid_contact_history=True,
        rigid_avbd_gamma=1,
        cosserat_contact_mode="newton",
        collision_pipeline=pipeline,
    )
    state, out = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    slot = int(model.joint_target_q_start.numpy()[joint])
    graph = None
    rows = []

    def step():
        nonlocal state, out
        state.clear_forces()
        solver.step(state, out, control, None, 1 / 960)
        state, out = out, state

    for frame in range(7 * 60):
        t = frame / 60
        u = np.clip((t - 1) / 4, 0, 1)
        targets[slot] = np.pi / 2 * (u**3 * (10 + u * (-15 + 6 * u)))
        control.joint_target_q.assign(targets)
        if graph is None:
            for _ in range(16):
                step()
            with wp.ScopedCapture(device="cpu") as capture:
                for _ in range(16):
                    step()
            graph = capture.graph
        else:
            wp.capture_launch(graph)
        q = state.body_q.numpy()
        local = rotate(inverse(q[wrist, 3:]), q[box, :3] + rotate(q[box, 3:], [-com_offset, 0, 0]) - q[wrist, :3])
        c = solver.contacts
        n = int(c.rigid_contact_count.numpy()[0])
        load = np.sum(c.rigid_contact_normal.numpy()[:n] * solver.body_body_contact_lambda.numpy()[:n], axis=1)
        rows.append(
            {"time_s": (frame + 1) / 60, "local_m": local.tolist(), "normal_load_N": float(np.maximum(0, load).sum())}
        )
    result = {
        "com_offset_m": com_offset,
        "mode": mode,
        "threshold_m": threshold,
        "final": rows[-1],
        "vertical_drift_after_settling_m": rows[-1]["local_m"][2] - rows[59]["local_m"][2],
        "history": rows,
    }
    return result


class TestRoutingCoupledGrasp(unittest.TestCase):
    def test_elastic_load_does_not_destroy_static_grasp(self):
        """Preserve a physical Coulomb grasp while rotating a stiff rod load."""
        # The endpoint and jaw deliberately start with the same structural
        # color, as in the original full robot model. Removing separation
        # causes this mixed contact/joint system to eject the specimen.
        result = simulate_coupled_grip()
        self.assertLess(abs(result["vertical_drift_after_settling_m"]), 0.0002)
        relative = np.asarray([row["local_m"] for row in result["history"][60:]])
        self.assertLess(np.abs(relative[:, 2] + 0.005).max(), 0.0005)
        self.assertGreater(result["final"]["normal_load_N"], 5)


if __name__ == "__main__":
    unittest.main()
