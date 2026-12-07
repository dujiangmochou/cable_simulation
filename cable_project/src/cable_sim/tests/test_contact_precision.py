# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact friction must resolve small surface motion at ordinary scene offsets."""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.vbd.rigid_vbd_kernels import evaluate_rigid_contact_from_collision
from newton.tests.unittest_utils import add_function_test, get_test_devices


@wp.kernel(enable_backward=False)
def _friction(
    q: wp.array[wp.transform], previous: wp.array[wp.transform], com: wp.array[wp.vec3], result: wp.array[wp.vec3]
):
    f0, _t0, _ll0, _al0, _aa0, _f1, _t1, _ll1, _al1, _aa1 = evaluate_rigid_contact_from_collision(
        0,
        -1,
        q,
        previous,
        com,
        wp.vec3(0.02, 0.0, 0.0),
        wp.vec3(0.02, 0.0, -0.002),
        wp.vec3(0.0),
        wp.vec3(0.0, 0.0, -0.002),
        wp.vec3(0.0),
        wp.vec3(0.0, 0.0, -1.0),
        1e-5,
        1e4,
        1e4,
        1e4,
        0.0,
        wp.vec3(0.0),
        0.5,
        0.01,
        0,
        1,
        0.001,
        wp.vec3(0.0),
    )
    result[0] = f0


def test_small_rotation_friction_is_translation_invariant(test, device):
    reference = None
    result = wp.empty(1, dtype=wp.vec3, device=device)
    com = wp.zeros(1, dtype=wp.vec3, device=device)
    for offset in (0.0, 1.0):
        previous = wp.array([wp.transform(wp.vec3(0.0, offset, 0.75))], dtype=wp.transform, device=device)
        current = wp.array(
            [wp.transform(wp.vec3(0.0, offset, 0.75), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 1e-6))],
            dtype=wp.transform,
            device=device,
        )
        wp.launch(_friction, 1, inputs=[current, previous, com], outputs=[result], device=device)
        force = result.numpy()[0]
        test.assertAlmostEqual(float(force[1]), -0.0002, delta=2e-8)
        if reference is not None:
            np.testing.assert_allclose(force, reference, atol=2e-8)
        reference = force


class TestContactPrecision(unittest.TestCase):
    pass


add_function_test(
    TestContactPrecision,
    "test_small_rotation_friction_is_translation_invariant",
    test_small_rotation_friction_is_translation_invariant,
    devices=get_test_devices(),
)
