# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise bidirectional Coulomb contact between rods and dynamic jointed jaws."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


def run_grip(mu, device="cpu", *, force_driven=False, rod_ke=18000, jaw_ke=None):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=rod_ke, kd=0.1, mu=mu, gap=0.0002)
    pose = wp.transform(q=wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    rod = builder.add_link(xform=pose, mass=0.02, inertia=wp.diag(wp.vec3(1e-5)))
    builder.add_shape_capsule(rod, radius=0.008, half_height=0.015, cfg=cfg)
    j = builder.add_joint_rod(
        -1,
        rod,
        parent_xform=pose,
        stretch_stiffness=0,
        shear_stiffness=0,
        bend_stiffness=0,
        twist_stiffness=0,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    builder.add_articulation([j])
    if jaw_ke is not None:
        cfg.ke = jaw_ke
    for sign in (-1, 1):
        p = wp.vec3(0, sign * 0.0159, 0)
        jaw = builder.add_link(xform=wp.transform(p), mass=0.05, inertia=wp.diag(wp.vec3(1e-5)))
        builder.add_shape_capsule(jaw, radius=0.008, half_height=0.20, cfg=cfg)
        j = builder.add_joint_prismatic(
            -1,
            jaw,
            parent_xform=wp.transform(p),
            axis=wp.vec3(0, sign, 0),
            target_pos=-0.001,
            target_ke=0 if force_driven else 500,
            target_kd=0 if force_driven else 2,
        )
        builder.add_articulation([j])
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
    solver = SolverVBD(
        model,
        iterations=32,
        rigid_compliant_alm=True,
        rigid_contact_history=True,
        rigid_avbd_gamma=1,
        cosserat_contact_mode="newton",
        cosserat_gradient_mode="off",
        collision_pipeline=pipeline,
    )
    state, output = model.state(), model.state()
    control = None
    if force_driven:
        control = model.control()
        action = np.zeros(model.joint_dof_count, dtype=np.float32)
        # Rod material slots also occupy joint_f storage. Use metadata, not
        # the ordinal number of the two actuated jaws.
        action[model.joint_qd_start.numpy()[[1, 2]]] = -0.5
        control.joint_f.assign(action)
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[rod, 2] = 0.03
    reactions = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
    # Integrate all three dynamic bodies through the same contact solve.
    for _ in range(200):
        state.body_f.assign(force)
        solver.step(state, output, control, None, 0.001, cosserat_contact_wrenches=reactions)
        state, output = output, state
    return {"poses": state.body_q.numpy(), "reactions": reactions.numpy(), "flags": model.body_flags.numpy()}


class TestRoutingMixedDynamics(unittest.TestCase):
    def test_zero_surface_contribution_keeps_coulomb_pair_contact(self):
        """Keep normal reaction and friction when one mixed coefficient is zero."""
        held = run_grip(0.6, force_driven=True, rod_ke=1000, jaw_ke=0)
        slipping = run_grip(0, force_driven=True, rod_ke=1000, jaw_ke=0)
        self.assertLess(abs(held["poses"][0, 2]), 0.001)
        self.assertGreater(slipping["poses"][0, 2], 0.015)
        self.assertAlmostEqual(held["reactions"][0, 2], -0.03, delta=0.002)
        np.testing.assert_allclose(held["reactions"][:, :3].sum(0), 0, atol=2e-5)

    def test_prismatic_joint_force_reaches_contact(self):
        """Keep the actuator force and its frictional reaction in the same solve."""
        result = run_grip(0.6, force_driven=True)
        self.assertLess(abs(result["poses"][0, 2]), 0.0002)
        self.assertAlmostEqual(result["reactions"][0, 2], -0.03, delta=0.002)
        self.assertAlmostEqual(abs(result["reactions"][1, 1]), 0.5, delta=0.01)
        np.testing.assert_allclose(result["reactions"][:, :3].sum(axis=0), 0, atol=2e-5)

    def test_dynamic_jaws_transmit_normal_and_friction(self):
        """Show load support depends on friction and moves the spring-loaded jaws."""
        held = run_grip(0.6)
        slipping = run_grip(0)
        self.assertLess(abs(held["poses"][0, 2]), 0.001)
        self.assertGreater(slipping["poses"][0, 2], 0.015)
        self.assertAlmostEqual(held["reactions"][0, 2], -0.03, delta=0.002)
        # Equal and opposite reactions act on the dynamic jaws, not just the rod.
        np.testing.assert_allclose(held["reactions"][:, :3].sum(axis=0), 0, atol=2e-5)
        self.assertGreater(abs(held["poses"][1, 1]) - 0.0149, 0.0002)
        self.assertTrue(np.all((held["flags"] & int(newton.BodyFlags.KINEMATIC)) == 0))


if __name__ == "__main__":
    unittest.main()
