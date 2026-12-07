# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check native cable integration against analytic free-body motion."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_free_fall_velocity_is_independent_of_scene_offset(test, device):
    """Retain integrated acceleration when float32 poses round at ordinary scene offsets."""
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverVBD.register_custom_attributes(builder)
    joints = []
    for offset in (0.0, 0.8):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(offset, 0, offset)), mass=1.0, inertia=wp.diag(wp.vec3(0.01))
        )
        joints.append(
            builder.add_joint_rod(
                -1,
                body,
                stretch_stiffness=0,
                shear_stiffness=0,
                bend_stiffness=0,
                twist_stiffness=0,
                custom_attributes={"vbd:cosserat_enabled": True},
            )
        )
    for joint in joints:
        builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    solver = SolverVBD(
        model, iterations=2, rigid_compliant_alm=True, cosserat_contact_mode="newton", cosserat_gradient_mode="off"
    )
    current, output = model.state(), model.state()
    steps, dt = 80, 1 / 4800
    for _ in range(steps):
        current.clear_forces()
        solver.step(current, output, None, None, dt)
        current, output = output, current
    expected = float(model.gravity.numpy()[0, 2]) * steps * dt
    velocity = current.body_qd.numpy()[:, 2]
    np.testing.assert_allclose(velocity, expected, atol=2e-5, rtol=0)
    test.assertAlmostEqual(float(velocity[0]), float(velocity[1]), delta=2e-5)


class TestNativeVelocityPrecision(unittest.TestCase):
    pass


add_function_test(
    TestNativeVelocityPrecision,
    "test_free_fall_velocity_is_independent_of_scene_offset",
    test_free_fall_velocity_is_independent_of_scene_offset,
    devices=get_test_devices(),
)
