# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check vertical free flight, ground impact and captured initial motion."""

import unittest
from unittest import mock

import numpy as np
import warp as wp

from cable_sim.examples.cable.example_cosserat_cable_drop import Example
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from newton.viewer import ViewerNull


def _example(device, *, graph=False, height=1.0, substeps=4):
    args = Example.create_parser().parse_args(
        [
            "--segments",
            "8",
            "--length",
            "0.8",
            "--drop-height",
            str(height),
            "--substeps",
            str(substeps),
            "--iterations",
            "8",
            "--lateral-speed",
            "0.02",
            "--linear-drag",
            "0",
            "--angular-drag",
            "0",
            *([] if graph else ["--no-graph"]),
        ]
    )
    with wp.ScopedDevice(device):
        return Example(ViewerNull(), args)


def test_vertical_free_flight(test, device):
    """Start vertically above the plane and follow semi-implicit free flight before impact."""
    example = _example(device)
    initial = example.state_0.body_q.numpy().copy()
    np.testing.assert_array_equal(initial[:, :2], 0)
    np.testing.assert_allclose(initial[:, 3:], np.tile([0, 0, 0, 1], (8, 1)), atol=1e-7)
    test.assertAlmostEqual(example.history[0]["min_ground_clearance_m"], 1.0, places=6)
    test.assertEqual(example.model.joint_count, 7)
    for _ in range(3):
        example.step()
    count = 3 * example.args.substeps
    duration = count * example.sim_dt
    expected_z = initial[:, 2] - 9.81 * example.sim_dt**2 * count * (count + 1) / 2
    np.testing.assert_allclose(example.state_0.body_q.numpy()[:, 2], expected_z, atol=3e-6)
    velocities = example.state_0.body_qd.numpy()
    # VBD reconstructs velocity from float32 positions around z=1 m.
    np.testing.assert_allclose(velocities[:, 2], -9.81 * duration, atol=2e-4)
    np.testing.assert_allclose(velocities[:, 0], 0.02, atol=1e-6)
    test.assertGreater(example.history[-1]["min_ground_clearance_m"], 0)


def test_vertical_ground_impact(test, device):
    """Exercise ground contact while retaining finite connected cable poses."""
    example = _example(device, height=0.02, substeps=12)
    for _ in range(18):
        example.step()
    test.assertGreater(int(example.contacts.rigid_contact_count.numpy()[0]), 0)
    example.test_final()
    test.assertLess(example.history[-1]["min_ground_clearance_m"], 0.01)


def test_captured_initial_velocity(test, device):
    """Preserve authored initial velocities through warmup and match eager ground impact."""
    eager = _example(device, height=0.02, substeps=12)
    captured = _example(device, graph=True, height=0.02, substeps=12)
    np.testing.assert_array_equal(captured.state_0.body_qd.numpy(), eager.state_0.body_qd.numpy())
    np.testing.assert_allclose(captured.state_0.body_qd.numpy()[:, 0], 0.02, atol=1e-8)
    for _ in range(8):
        eager.step()
        captured.step()
    for name in ("body_q", "body_qd"):
        np.testing.assert_array_equal(getattr(captured.state_0, name).numpy(), getattr(eager.state_0, name).numpy())


class TestCosseratCableDrop(unittest.TestCase):
    def test_live_viewer(self):
        """Send the simulated state to the inherited interactive visualization."""
        example = _example("cpu")
        with mock.patch.object(example.viewer, "log_state") as log_state:
            example.render()
        log_state.assert_called_once_with(example.state_0)

    def test_invalid_geometry(self):
        """Reject invalid drop geometry before constructing device state."""
        for options in (["--drop-height", "0"], ["--drop-height", "nan"], ["--radius", "-0.1"], ["--layers", "2"]):
            args = Example.create_parser().parse_args(options)
            with self.assertRaises(ValueError):
                Example(None, args)


for function in (test_vertical_free_flight, test_vertical_ground_impact):
    add_function_test(TestCosseratCableDrop, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestCosseratCableDrop,
    "test_captured_initial_velocity",
    test_captured_initial_velocity,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
