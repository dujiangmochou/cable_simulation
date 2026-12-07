# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regress temporal aliasing in articulated mass-matrix adjoints."""

import unittest
from contextlib import nullcontext

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverFeatherstone
from cable_sim.solvers.featherstone.kernels import dense_gemm, eval_dense_gemm_batched, eval_dense_gemm_parallel
from newton.tests.unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _matrix_product(
    a: wp.array[float],
    b: wp.array[float],
    c: wp.array[float],
    transpose_a: bool,
    transpose_b: bool,
    add: bool,
):
    dense_gemm(2, 3, 4, transpose_a, transpose_b, add, 2, 5, 7, a, b, c)


def test_matrix_product_adjoint(test, device):
    """Check transposed and offset storage, partial gradients and shared inputs."""
    with wp.ScopedDevice(device):
        rng = np.random.default_rng(28)
        base = rng.normal(size=22).astype(np.float32)
        other = rng.normal(size=22).astype(np.float32)
        weights = rng.normal(size=(2, 3)).astype(np.float32)
        seed = np.zeros(22, dtype=np.float32)
        seed[7:13] = weights.reshape(-1)
        for transpose_a in (False, True):
            for transpose_b in (False, True):
                for add in (False, True):
                    for track_a, track_b, alias in (
                        (True, True, False),
                        (True, False, False),
                        (False, True, False),
                        (True, True, True),
                    ):
                        a = wp.array(base, requires_grad=track_a)
                        b = a if alias else wp.array(other, requires_grad=track_b)
                        c = wp.array(base, requires_grad=True)
                        effective_a = base[2:10].reshape((4, 2) if transpose_a else (2, 4))
                        effective_b = (base if alias else other)[5:17].reshape((3, 4) if transpose_b else (4, 3))
                        if transpose_a:
                            effective_a = effective_a.T
                        if transpose_b:
                            effective_b = effective_b.T
                        with wp.Tape() as tape:
                            wp.launch(_matrix_product, 1, inputs=[a, b, c, transpose_a, transpose_b, add])
                        tape.backward(grads={c: wp.array(seed)})
                        expected_a = weights @ effective_b.T
                        expected_b = effective_a.T @ weights
                        if transpose_a:
                            expected_a = expected_a.T
                        if transpose_b:
                            expected_b = expected_b.T
                        da, db = np.zeros(22, dtype=np.float32), np.zeros(22, dtype=np.float32)
                        da[2:10] = expected_a.reshape(-1)
                        db[5:17] = expected_b.reshape(-1)
                        if track_a:
                            np.testing.assert_allclose(a.grad.numpy(), da + db if alias else da, rtol=2e-6, atol=2e-6)
                        if track_b and not alias:
                            np.testing.assert_allclose(b.grad.numpy(), db, rtol=2e-6, atol=2e-6)
                        expected = effective_a @ effective_b
                        if add:
                            expected += base[7:13].reshape((2, 3))
                        np.testing.assert_allclose(c.numpy()[7:13].reshape((2, 3)), expected, rtol=2e-6, atol=2e-6)


@wp.kernel
def _loss(q: wp.array[float], loss: wp.array[float]):
    loss[0] = q[0] + 0.7 * q[1]


def test_parallel_matrix_adjoint(test, device):
    """Parallel CUDA products retain heterogeneous offsets, transpose and partial VJPs."""
    rng = np.random.default_rng(35)
    with wp.ScopedDevice(device):
        metadata = [wp.array(values, dtype=int) for values in ([2, 3], [3, 2], [4, 5])]
        offsets = [wp.array(values, dtype=int) for values in ([2, 35], [5, 37], [7, 19])]
        bases = [rng.normal(size=62).astype(np.float32) for _ in range(3)]
        seed = np.zeros(62, dtype=np.float32)
        seed[7:13], seed[19:25] = rng.normal(size=(2, 6))
        for transpose_a in (False, True):
            for transpose_b in (False, True):
                for track_a, track_b, alias in (
                    (True, True, False),
                    (False, True, False),
                    (True, False, False),
                    (True, True, True),
                ):
                    reference = None
                    for parallel in (False, True):
                        a = wp.array(bases[0], requires_grad=track_a)
                        b = a if alias else wp.array(bases[1], requires_grad=track_b)
                        c = wp.array(bases[2], requires_grad=True)
                        with wp.Tape() as tape:
                            wp.launch(
                                eval_dense_gemm_parallel if parallel else eval_dense_gemm_batched,
                                (2, 6) if parallel else 2,
                                inputs=[*metadata, transpose_a, transpose_b, *offsets, a, b],
                                outputs=[c],
                            )
                        tape.backward(grads={c: wp.array(seed)})
                        values = [c.numpy(), *[array.grad.numpy() for array in (a, b) if array.grad is not None]]
                        if reference is None:
                            reference = values
                        else:
                            np.testing.assert_array_equal(values[0], reference[0])
                            for actual, expected in zip(values[1:], reference[1:], strict=True):
                                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-6)


def test_mass_matrix_history(test, device):
    """Match multistep adjoints to differences while the articulated inertia changes."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        joints = []
        for i in range(2):
            body = builder.add_link(mass=1.0, com=wp.vec3(0.5, 0, 0), inertia=wp.diag(wp.vec3(0.1)))
            joints.append(
                builder.add_joint_revolute(
                    i - 1,
                    body,
                    axis=newton.Axis.Z,
                    parent_xform=wp.transform(wp.vec3(float(i), 0, 0)),
                    armature=0.1,
                )
            )
        builder.add_articulation(joints)
        builder.joint_q[:] = [0.2, 0.8]
        builder.joint_qd[:] = [0.7, -1.1]
        model = builder.finalize(requires_grad=True)

        def evaluate(values, *, backward=False, interval=1):
            solver = SolverFeatherstone(model, update_mass_matrix_interval=interval)
            control = model.control()
            control.joint_f.assign(values)
            current = model.state(requires_grad=backward)
            tape = wp.Tape()
            loss = wp.zeros(1, requires_grad=backward)
            with tape if backward else nullcontext():
                for _ in range(40):
                    # Input FK is workspace; preserve previously used poses.
                    workspace = model.state(requires_grad=backward)
                    wp.copy(workspace.joint_q, current.joint_q)
                    wp.copy(workspace.joint_qd, current.joint_qd)
                    current = model.state(requires_grad=backward)
                    solver.step(workspace, current, control, None, 0.01)
                wp.launch(_loss, 1, inputs=[current.joint_q], outputs=[loss])
            gradient = None
            if backward:
                tape.backward(loss)
                gradient = control.joint_f.grad.numpy().copy()
                tape.zero()
            return float(loss.numpy()[0]), gradient

        value, gradient = evaluate([0.4, -0.3], backward=True)
        test.assertTrue(np.isfinite(gradient).all())
        for i in range(2):
            plus, minus = np.array([0.4, -0.3]), np.array([0.4, -0.3])
            plus[i] += 0.003
            minus[i] -= 0.003
            fd = (evaluate(plus)[0] - evaluate(minus)[0]) / 0.006
            test.assertAlmostEqual(float(gradient[i]), fd, delta=max(1e-4, 0.005 * abs(fd)))
        cached_value, cached_gradient = evaluate([0.4, -0.3], backward=True, interval=3)
        test.assertAlmostEqual(cached_value, value, delta=1e-7)
        np.testing.assert_allclose(cached_gradient, gradient, rtol=1e-6, atol=1e-7)


class TestFeatherstoneRolloutGradients(unittest.TestCase):
    pass


add_function_test(
    TestFeatherstoneRolloutGradients,
    "test_parallel_matrix_adjoint",
    test_parallel_matrix_adjoint,
    devices=get_test_devices(),
)
add_function_test(
    TestFeatherstoneRolloutGradients, "test_mass_matrix_history", test_mass_matrix_history, devices=get_test_devices()
)
add_function_test(
    TestFeatherstoneRolloutGradients,
    "test_matrix_product_adjoint",
    test_matrix_product_adjoint,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
