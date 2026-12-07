# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check exported cable/tool reactions for conservation, gradients and isolation."""

import unittest

import numpy as np
import warp as wp

from cable_sim.tests.test_rod_static_friction import _scene
from newton.tests.unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _loss(wrenches: wp.array[wp.spatial_vector], result: wp.array[float]):
    result[0] = wrenches[1][2]


def test_reaction_balance(test, device):
    """Balance force and world-origin torque separately in each world without changing the motion."""
    for static in (False, True):
        model, solver, initial = _scene(device, static=static, worlds=2)
        reference, result = model.state(), model.state()
        solver.step(initial, reference, None, None, 0.005)
        wrenches = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
        solver.step(initial, result, None, None, 0.005, cosserat_contact_wrenches=wrenches)
        np.testing.assert_array_equal(result.body_q.numpy(), reference.body_q.numpy())
        values = wrenches.numpy().reshape(2, 3, 6)
        poses = result.body_q.numpy().reshape(2, 3, 7)
        test.assertGreater(np.linalg.norm(values[:, 1:]), 0.01)
        np.testing.assert_allclose(values.sum(axis=1)[:, :3], 0, atol=2e-6)
        moments = values[:, :, 3:] + np.cross(poses[:, :, :3], values[:, :, :3])
        np.testing.assert_allclose(moments.sum(axis=1), 0, atol=2e-6)
        np.testing.assert_allclose(values[0], values[1], atol=2e-6)


def test_reaction_gradients(test, device):
    """Compare static and sliding reaction derivatives with complete forward perturbations."""
    for static in (False, True):
        model, solver, initial = _scene(device, static=static)
        forces = initial.body_f.numpy().copy()
        forces[0, 2] = 8.0
        initial.body_f.assign(forces)

        def evaluate(backward=False, *, model=model, solver=solver, initial=initial):
            tape = wp.Tape()
            current = initial
            loss = wp.zeros(1, device=device, requires_grad=True)
            with tape:
                for _ in range(3):
                    current.body_f = initial.body_f
                    result = model.state()
                    wrenches = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device, requires_grad=True)
                    solver.step(current, result, None, None, 0.005, cosserat_contact_wrenches=wrenches)
                    current = result
                wp.launch(_loss, 1, inputs=[wrenches], outputs=[loss], device=device)
            gradient = None
            if backward:
                tape.backward(loss)
                gradient = model.shape_material_mu.grad.numpy().copy()
                tape.zero()
            return float(loss.numpy()[0]), gradient

        _, gradient = evaluate(True)
        base = model.shape_material_mu.numpy().copy()
        epsilon = 0.001
        values = []
        for sign in (1, -1):
            altered = base.copy()
            altered[1] += sign * epsilon
            model.shape_material_mu.assign(altered)
            values.append(evaluate()[0])
        model.shape_material_mu.assign(base)
        fd = (values[0] - values[1]) / (2 * epsilon)
        test.assertTrue(np.isfinite(gradient).all())
        test.assertAlmostEqual(float(gradient[1]), fd, delta=max(2e-5, 0.03 * abs(fd)))


def test_reaction_output_validation(test, device):
    """Reject reaction outputs with wrong layout or aliases before stepping."""
    model, solver, initial = _scene(device)
    for output in (
        initial.body_f,
        initial.body_qd,
        wp.empty(model.body_count + 1, dtype=wp.spatial_vector, device=device),
        wp.empty(model.body_count, dtype=wp.vec3, device=device),
    ):
        with test.assertRaises(ValueError):
            solver.step(initial, model.state(), None, None, 0.005, cosserat_contact_wrenches=output)


class TestRodContactReactions(unittest.TestCase):
    pass


for function in (test_reaction_balance, test_reaction_gradients, test_reaction_output_validation):
    add_function_test(TestRodContactReactions, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
