# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that jacket compression cannot remove the inner contact barrier."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.data_cable import CableAsset, CableAssetConfig
from cable_sim.examples.cable._routing_contact import CableContactCore
from cable_sim.solvers import SolverVBD


class TestRoutingContactCore(unittest.TestCase):
    def test_same_mass_and_neighbor_filters(self):
        config = CableAssetConfig.load()
        config.data["cable"].update(length_m=0.16, segments=8)
        points = np.column_stack((np.zeros(9), np.linspace(-0.08, 0.08, 9), np.full(9, 0.05)))
        plain = CableAsset(config, points, modes=["dynamic", "dynamic"], ground=False, device="cpu")
        core = CableContactCore(0.00145)
        layered = CableAsset(config, points, modes=["dynamic", "dynamic"], ground=False, device="cpu", fixtures=[core])
        np.testing.assert_array_equal(plain.model.body_mass.numpy(), layered.model.body_mass.numpy())
        np.testing.assert_array_equal(plain.model.body_inertia.numpy(), layered.model.body_inertia.numpy())
        stiffness = layered.model.shape_material_ke.numpy()
        stiffness[layered.rod_shapes] = 1000
        layered.model.shape_material_ke.assign(stiffness)
        np.testing.assert_array_equal(stiffness[core.shapes], np.full(8, 18000))
        filters = {tuple(sorted(pair)) for pair in layered.builder.shape_collision_filter_pairs}
        for i in range(7):
            for first in (layered.rod_shapes[i], core.shapes[i]):
                for second in (layered.rod_shapes[i + 1], core.shapes[i + 1]):
                    self.assertIn(tuple(sorted((first, second))), filters)

    def test_rail_mounted_specimen_reacts_before_center_enters_wall(self):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        SolverVBD.register_custom_attributes(builder)
        soft = builder.ShapeConfig(density=0, ke=1000, kd=15, mu=0.35, gap=0.00015)
        rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0, 0, 0.015), rotation),
            mass=0.002,
            inertia=wp.diag(wp.vec3(4e-7)),
            lock_inertia=True,
            label="cable_segment_0",
        )
        builder.add_shape_capsule(body, radius=0.0022, half_height=0.01, cfg=soft)
        j = builder.add_joint_prismatic(
            -1,
            body,
            parent_xform=builder.body_q[body],
            # Parent frame rotates X into X; the physical rail isolates the
            # normal contact response from free rotation and sliding off an end.
            axis=wp.vec3(1, 0, 0),
            target_ke=0,
            target_kd=0,
            limit_lower=-0.02,
            limit_upper=0.02,
        )
        builder.add_articulation([j])
        for sign in (-1, 1):
            builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(sign * 0.0056, 0, 0.02)), hx=0.004, hy=0.04, hz=0.02, cfg=soft
            )
        CableContactCore(0.00145).build(builder, soft)
        builder.color()
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
        solver = SolverVBD(
            model,
            iterations=64,
            rigid_compliant_alm=True,
            rigid_contact_history=True,
            rigid_avbd_gamma=1,
            cosserat_contact_mode="auto",
            cosserat_gradient_mode="off",
            collision_pipeline=pipeline,
        )
        state, output = model.state(), model.state()
        forces = np.zeros((1, 6), dtype=np.float32)
        positions = []
        for frame in range(240):
            state.clear_forces()
            forces[0, 0] = -8 * min(1, frame / 60)
            state.body_f.assign(forces)
            solver.step(state, output, None, None, 1 / 960)
            state, output = output, state
            positions.append(state.body_q.numpy()[0, 0])
        self.assertGreater(min(positions), -0.001)
        self.assertLess(positions[-1], -0.00005)


if __name__ == "__main__":
    unittest.main()
