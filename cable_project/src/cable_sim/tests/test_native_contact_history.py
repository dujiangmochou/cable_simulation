# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check native Coulomb support, reversal dissipation and contact release."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _scene(device):
    # Opposed, prescribed fingers provide a symmetric normal load. A free rod
    # has no elastic joint stiffness and must be supported by contact friction.
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=1e4, kd=0.01, mu=0.6, gap=0.001)
    pose = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    rod = builder.add_link(xform=pose, mass=0.02, inertia=wp.diag(wp.vec3(1e-5)))
    builder.add_shape_capsule(rod, radius=0.008, half_height=0.015, cfg=cfg)
    joint = builder.add_joint_rod(
        -1,
        rod,
        parent_xform=pose,
        stretch_stiffness=0,
        shear_stiffness=0,
        bend_stiffness=0,
        twist_stiffness=0,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    builder.add_articulation([joint])
    for sign in (-1, 1):
        finger = builder.add_link(xform=wp.transform(wp.vec3(0, sign * 0.0159, 0)), is_kinematic=True)
        builder.add_shape_capsule(finger, radius=0.008, half_height=0.2, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
    solver = SolverVBD(
        model,
        iterations=32,
        rigid_compliant_alm=True,
        rigid_contact_history=True,
        rigid_avbd_gamma=1.0,
        collision_pipeline=pipeline,
        cosserat_contact_mode="newton",
        cosserat_gradient_mode="off",
    )
    return model, solver


def test_hold_slide_reverse_release(test, device):
    """Balance a weak load, dissipate during reversal, then release the rod."""
    model, solver = _scene(device)
    current, output = model.state(), model.state()
    reactions = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
    flags, masses = model.body_flags.numpy().copy(), model.body_mass.numpy().copy()
    start_hold = None
    powers, positions = [], []
    for step in range(400):
        forces = np.zeros((model.body_count, 6), dtype=np.float32)
        forces[0, 2] = 0.1 if step < 200 else 2.0 if step < 240 else -2.0 if step < 320 else 0.0
        current.body_f.assign(forces)
        solver.step(current, output, None, None, 0.001, cosserat_contact_wrenches=reactions)
        current, output = output, current
        position = float(current.body_q.numpy()[0, 2])
        speed = float(current.body_qd.numpy()[0, 2])
        if step == 100:
            start_hold = position
        if step == 199:
            test.assertLess(abs(position - start_hold), 2e-7)
            test.assertLess(abs(speed), 2e-5)
            test.assertAlmostEqual(float(reactions.numpy()[0, 2]), -0.1, delta=2e-5)
        if step >= 200 and abs(speed) > 0.01:
            # Symmetry cancels normal work and contact torques; this is the
            # actual axial friction force times the actual solved velocity.
            powers.append(float(reactions.numpy()[0, 2]) * speed)
        positions.append(position)
    test.assertLessEqual(max(powers), 1e-5)
    test.assertGreater(max(positions), 0.01)
    test.assertLess(min(positions), -0.01)
    test.assertLess(abs(float(current.body_qd.numpy()[0, 2])), 2e-5)
    np.testing.assert_array_equal(model.body_flags.numpy(), flags)
    np.testing.assert_array_equal(model.body_mass.numpy(), masses)
    # Opening the fingers removes only their contact load. The dynamic rod
    # must accelerate under the same weak external force that was held above.
    targets = current.body_q.numpy().copy()
    targets[1, 1], targets[2, 1] = -0.05, 0.05
    targets = wp.array(targets, dtype=wp.transform, device=device)
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    forces[0, 2] = 0.1
    for _ in range(50):
        current.body_f.assign(forces)
        solver.step(current, output, None, None, 0.001, kinematic_targets=targets)
        current, output = output, current
    test.assertGreater(float(current.body_qd.numpy()[0, 2]), 0.2)
    np.testing.assert_array_equal(model.body_flags.numpy(), flags)


def test_reset_discards_friction_force(test, device):
    """A discontinuous trial reset must not retain a previous support load."""
    model, solver = _scene(device)
    current, output = model.state(), model.state()
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    forces[0, 2] = 0.1
    reactions = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
    for _ in range(10):
        current.body_f.assign(forces)
        solver.step(current, output, None, None, 0.001, cosserat_contact_wrenches=reactions)
        current, output = output, current
    test.assertAlmostEqual(float(reactions.numpy()[0, 2]), -0.1, delta=2e-5)
    pose = current.body_q.numpy().copy()
    solver.reset(current, flags=0)
    solver.collision_pipeline.reset_contact_matching()
    current.clear_forces()
    solver.step(current, output, None, None, 0.001, cosserat_contact_wrenches=reactions)
    test.assertLess(abs(float(reactions.numpy()[0, 2])), 2e-5)
    np.testing.assert_allclose(output.body_q.numpy()[0], pose[0], atol=2e-7)


class TestNativeContactHistory(unittest.TestCase):
    pass


for function in (test_hold_slide_reverse_release, test_reset_discards_friction_force):
    add_function_test(TestNativeContactHistory, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
