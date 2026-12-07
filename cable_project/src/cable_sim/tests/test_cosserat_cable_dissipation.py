# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check dissipative power, drag adjoints and captured forward contact."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable.example_cosserat_cable_pile import Example, _ambient_drag
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from newton.viewer import ViewerNull


@wp.kernel
def _power(forces: wp.array[wp.spatial_vector], velocities: wp.array[wp.spatial_vector], result: wp.array[float]):
    result[0] = wp.dot(forces[0], velocities[0])


def test_drag_power_and_adjoint(test, device):
    """Drag removes kinetic energy and differentiates through velocity and rates."""
    with wp.ScopedDevice(device):
        rotation = wp.normalize(wp.quat(0.2, -0.4, 0.1, 0.9))
        R = np.array(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
        I = np.diag([0.3, 0.5, 0.8])
        m, v, omega = 2.0, np.array([0.2, -0.6, 0.4]), np.array([0.7, 0.3, -0.2])
        poses = wp.array([wp.transform(wp.vec3(0), rotation)], dtype=wp.transform)
        velocities = wp.array([np.r_[v, omega]], dtype=wp.spatial_vector, requires_grad=True)
        mass = wp.array([m], dtype=float)
        inertia = wp.array([I], dtype=wp.mat33)
        rates = wp.array([0.4, 0.7], dtype=float, requires_grad=True)
        forces = wp.empty(1, dtype=wp.spatial_vector, requires_grad=True)
        power = wp.empty(1, dtype=float, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_ambient_drag, 1, inputs=[poses, velocities, mass, inertia, rates], outputs=[forces])
            wp.launch(_power, 1, inputs=[forces, velocities], outputs=[power])
        tape.backward(power)
        momentum = R @ I @ R.T @ omega
        expected_rates = np.array([-m * np.dot(v, v), -np.dot(omega, momentum)])
        test.assertLess(float(power.numpy()[0]), 0)
        np.testing.assert_allclose(power.numpy()[0], expected_rates @ rates.numpy(), rtol=1e-6)
        np.testing.assert_allclose(rates.grad.numpy(), expected_rates, rtol=1e-6)
        np.testing.assert_allclose(velocities.grad.numpy()[0], np.r_[-0.8 * m * v, -1.4 * momentum], rtol=2e-6)


def _example(device, *, graph=False, segments=6, substeps=3):
    args = Example.create_parser().parse_args(
        ["--layers", "1", "--lanes", "1", "--segments", str(segments), "--substeps", str(substeps), "--iterations", "4"]
    )
    args.no_graph = not graph
    with wp.ScopedDevice(device):
        return Example(ViewerNull(), args)


def test_free_translation_decay(test, device):
    """Material damping leaves rigid translation alone; ambient drag damps it."""
    example = _example(device, segments=2, substeps=1)
    example.model.joint_target_ke.zero_()
    example.solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    # Converge the colored joint solve before comparing with the analytic
    # rigid-translation response; incomplete sweeps introduce numerical loss.
    example.solver.iterations = 32
    example.model.gravity.zero_()
    velocity = np.zeros((2, 6), dtype=np.float32)
    velocity[:, 0] = 0.4
    example.state_0.body_qd.assign(velocity)
    example.drag_rates.assign(np.array([4.0, 0.0], dtype=np.float32))
    initial_energy = 0.5 * example.model.body_mass.numpy().sum() * 0.4**2
    for _ in range(12):
        example._substep()
    final_velocity = example.state_0.body_qd.numpy()
    expected = 0.4 * (1.0 - 4.0 * example.sim_dt) ** 12
    np.testing.assert_allclose(final_velocity[:, 0], expected, rtol=2e-4)
    np.testing.assert_allclose(final_velocity[:, 1:], 0, atol=2e-4)
    example._record()
    test.assertLess(example.history[-1]["kinetic_energy_J"], 0.2 * initial_energy)


def test_capture_state_equivalence(test, device):
    """Captured forward contact matches eager state and solver-owned history."""
    eager, captured = _example(device), _example(device, graph=True)
    for example in (eager, captured):
        poses = example.state_0.body_q.numpy()
        poses[:, 2] = 0.0125
        example.state_0.body_q.assign(poses)
        velocities = np.zeros((example.model.body_count, 6), dtype=np.float32)
        velocities[:, 0] = 0.03
        velocities[:, 2] = -0.08
        example.state_0.body_qd.assign(velocities)
    for _ in range(3):
        eager.step()
        captured.step()
    for name in ("body_q", "body_qd"):
        np.testing.assert_array_equal(getattr(eager.state_0, name).numpy(), getattr(captured.state_0, name).numpy())
    for name in ("rod_plastic_strain", "rod_plastic_measure", "rod_plastic_measure_axes", "rod_rotation"):
        np.testing.assert_array_equal(getattr(eager.solver, name).numpy(), getattr(captured.solver, name).numpy())
    test.assertGreater(int(eager.contacts.rigid_contact_count.numpy()[0]), 0)


class TestCosseratCableDissipation(unittest.TestCase):
    pass


for name, function in (
    ("test_drag_power_and_adjoint", test_drag_power_and_adjoint),
    ("test_free_translation_decay", test_free_translation_decay),
):
    add_function_test(TestCosseratCableDissipation, name, function, devices=get_test_devices())
add_function_test(
    TestCosseratCableDissipation,
    "test_capture_state_equivalence",
    test_capture_state_equivalence,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
