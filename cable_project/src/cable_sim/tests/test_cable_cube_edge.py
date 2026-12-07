# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check continuous penetration measurements and dynamic endpoint feedback."""

import unittest
from itertools import pairwise

import numpy as np
import warp as wp

from cable_sim.examples.cable._cube_edge_geometry import initial_path, segment_box_minimum, segment_box_minimum_host
from cable_sim.examples.cable.example_cable_cube_edge import Example, _audit_segments, create_example
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from newton.viewer import ViewerNull


@wp.kernel(enable_backward=False)
def _minima(starts: wp.array[wp.vec3], ends: wp.array[wp.vec3], values: wp.array[float]):
    i = wp.tid()
    value, _fraction = segment_box_minimum(starts[i], ends[i], wp.vec3(0), wp.vec3(1))
    values[i] = value


def test_continuous_segment_audit(test, device):
    """Find interior crossings with outside endpoints and match independent float64 minima."""
    rng = np.random.default_rng(39)
    starts = np.vstack(([-1, 0.5, 0.5], [-1, 2, 0.5], [0.2, 0.4, 0.7], rng.uniform(-1, 2, (64, 3))))
    ends = np.vstack(([2, 0.5, 0.5], [2, 2, 0.5], [0.2, 0.4, 0.7], rng.uniform(-1, 2, (64, 3))))
    with wp.ScopedDevice(device):
        result = wp.empty(len(starts), dtype=float)
        wp.launch(
            _minima,
            len(starts),
            inputs=[wp.array(starts, dtype=wp.vec3), wp.array(ends, dtype=wp.vec3)],
            outputs=[result],
        )
        expected = [
            segment_box_minimum_host(a, b, np.zeros(3), np.ones(3))[0] for a, b in zip(starts, ends, strict=True)
        ]
        np.testing.assert_allclose(result.numpy(), expected, atol=3e-7, rtol=2e-6)
    test.assertAlmostEqual(expected[0], -0.5)
    test.assertAlmostEqual(expected[1], 1.0)
    test.assertAlmostEqual(expected[2], -0.2)
    # A dense reference bounds the exact value from above without sharing its candidate construction.
    for a, b, exact in zip(starts, ends, expected, strict=True):
        points = a + np.linspace(0, 1, 10001)[:, None] * (b - a)
        q = np.abs(points - 0.5) - 0.5
        sampled = (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)).min()
        test.assertLessEqual(exact, sampled + 1e-12)
        test.assertLessEqual(sampled - exact, np.linalg.norm(b - a) / 10000)


class TestCubeEdgeGeometry(unittest.TestCase):
    def test_initial_radius_clearance_and_blocked_chord(self):
        """Keep all initial spans radius-clear while the clamp chord cuts through the cube."""
        side, radius = 0.2, 0.003
        lower, upper = [0, -side / 2, -side], [side, side / 2, 0]
        for count in (8, 16, 32, 64):
            points, directions = initial_path(side, radius, 0.001, count)
            for a, b in pairwise(points):
                self.assertGreater(segment_box_minimum_host(a, b, lower, upper)[0] - radius, 0)
            self.assertLess(segment_box_minimum_host(points[0], points[-1], lower, upper)[0], -0.01)
            np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
            np.testing.assert_array_equal(points[:, 1], 0)


def _example(*, graph=False):
    args = Example.create_parser().parse_args(
        [
            "--viewer",
            "null",
            "--clamps",
            "slider",
            "--segments",
            "8",
            "--iterations",
            "4",
            "--preload",
            "0",
            "--levels",
            "0.0001",
            "--seating-hold",
            "0.1",
            "--hold-time",
            "0.02",
        ]
    )
    args.no_graph, args.output = not graph, None
    return Example(ViewerNull(), args)


def test_dynamic_clamp_material_feedback(test, device):
    """Move a massive slider in the same substep in response to cable attachment stress."""
    with wp.ScopedDevice(device):
        scene = _example()
        poses = scene.state_0.body_q.numpy()
        poses[2, :3] -= 1e-4 * scene.directions_host[0]
        scene.state_0.body_q.assign(poses)
        original = scene.robot_state.joint_q.numpy().copy()
        free = scene.robot_model.state()
        scene.robot_solver.step(scene.robot_state, free, scene.control, None, scene.args.dt)
        np.testing.assert_array_equal(free.joint_q.numpy(), original)
        robot, cable, reactions, _targets, residual = scene.coupling.step(
            scene.robot_state, scene.state_0, scene.control, scene.args.dt
        )
        test.assertGreater(abs(float(robot.joint_q.numpy()[0] - original[0])), 1e-7)
        test.assertGreater(np.linalg.norm(reactions.numpy()[0, :3]), 0.01)
        np.testing.assert_array_equal(scene.robot_state.joint_q.numpy(), original)
        np.testing.assert_array_equal(scene.state_0.body_q.numpy(), poses)
        test.assertTrue(np.isfinite(cable.body_q.numpy()).all())
        test.assertLess(np.linalg.norm(residual.numpy()[:2, :3]), 0.1)


def test_joint_bridge_interior_crossing(test, device):
    """Detect a joint connector entering the box while both capsule axes remain outside."""
    poses = np.array(
        [
            [-0.001, 0, -0.21, 0, 0, 0, 1],
            [0.21, 0, 0.001, 0, 0, 0, 1],
            [-0.001, 0, -0.11, 0, 0, 0, 1],
            [0.11, 0, 0.001, 0, np.sqrt(0.5), 0, np.sqrt(0.5)],
        ],
        dtype=np.float32,
    )
    with wp.ScopedDevice(device):
        distances, witnesses = wp.empty(5, dtype=float), wp.empty(5, dtype=wp.vec3)
        wp.launch(
            _audit_segments,
            5,
            inputs=[
                wp.array(poses, dtype=wp.transform),
                wp.array([0.2, 0.2], dtype=float),
                wp.vec3(0, -0.1, -0.2),
                wp.vec3(0.2, 0.1, 0),
            ],
            outputs=[distances, witnesses],
        )
        actual = distances.numpy()
        test.assertTrue(np.all(actual[:2] > 0))
        test.assertLess(float(actual[3]), -0.004)
        test.assertEqual(int(actual.argmin()), 3)


def test_captured_dynamic_trajectory(test, device):
    """Match captured and eager state, force and continuous-gap measurements."""
    with wp.ScopedDevice(device):
        eager, captured = _example(), _example(graph=True)
        for _ in range(2):
            eager.step()
            captured.step()
        np.testing.assert_allclose(eager.state_0.body_q.numpy(), captured.state_0.body_q.numpy(), atol=2e-7)
        np.testing.assert_allclose(eager.robot_state.joint_q.numpy(), captured.robot_state.joint_q.numpy(), atol=2e-7)
        np.testing.assert_allclose(eager.measurements.numpy(), captured.measurements.numpy(), atol=5e-5, rtol=1e-4)


def _franka_example(*, graph=False):
    args = Example.create_parser().parse_args(
        [
            "--viewer",
            "null",
            "--segments",
            "16",
            "--iterations",
            "8",
            "--grasp-time",
            "0.08",
            "--preload",
            "0",
            "--levels",
            "0.0003",
            "--speed",
            "0.02",
            "--seating-hold",
            "0.08",
            "--hold-time",
            "0.04",
        ]
    )
    args.output, args.no_graph = None, not graph
    return create_example(ViewerNull(), args)


def test_franka_friction_feedback(test, device):
    """Free cable ends exert same-substep contact feedback on massive finger joints."""
    with wp.ScopedDevice(device):
        scene = _franka_example()
        test.assertEqual(scene.robot_model.joint_coord_count, 18)
        test.assertEqual(len(scene.fingers_host), 4)
        test.assertEqual(scene.model.joint_count, scene.args.segments - 1)
        test.assertTrue(np.all(scene.model.joint_parent.numpy() >= scene.cable_begin))
        test.assertTrue(np.all(scene.model.joint_child.numpy() >= scene.cable_begin))
        test.assertTrue(np.all(scene.robot_model.body_inv_mass.numpy()[scene.fingers_host] > 0))
        original = scene.robot_state.joint_q.numpy().copy()
        original_poses = scene.state_0.body_q.numpy().copy()
        free = scene.robot_model.state()
        scene.robot_solver.step(scene.robot_state, free, scene.control, None, scene.args.dt)
        robot, cable, reactions, _targets, residual = scene.coupling.step(
            scene.robot_state, scene.state_0, scene.control, scene.args.dt
        )
        force = np.linalg.norm(reactions.numpy()[scene.fingers_host, :3], axis=1)
        test.assertGreater(force.min(), 0.01)
        difference = robot.joint_qd.numpy() - free.joint_qd.numpy()
        test.assertGreater(np.max(np.abs(difference[[7, 8, 16, 17]])), 1e-6)
        np.testing.assert_array_equal(scene.robot_state.joint_q.numpy(), original)
        np.testing.assert_array_equal(scene.state_0.body_q.numpy(), original_poses)
        test.assertTrue(np.isfinite(cable.body_q.numpy()).all())
        test.assertTrue(np.isfinite(residual.numpy()).all())


def test_franka_grasp_and_load(test, device):
    """Close all four real pads and retain material under a complete dynamic pull."""
    with wp.ScopedDevice(device):
        scene = _franka_example(graph=True)
        while scene.executed_steps < scene.total_steps:
            scene.step()
        scene.test_final()
        data = scene.measurements.numpy()
        grasp = scene.grasp_history.numpy()
        loaded = data[:, 19] >= 2
        test.assertGreater(grasp[loaded, 2:6].min(), 1.0)
        test.assertLess(grasp[loaded, :2].max(), 0.002)
        test.assertLess(data[loaded, 11].max(), 2 * scene.args.radius)
        test.assertGreater(np.max(data[loaded, 6:8]), 0.2)
        test.assertTrue(np.all(grasp[loaded, 8] < 0))


class TestCubeEdgeDynamics(unittest.TestCase):
    pass


for function in (
    test_continuous_segment_audit,
    test_dynamic_clamp_material_feedback,
    test_joint_bridge_interior_crossing,
):
    add_function_test(TestCubeEdgeDynamics, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestCubeEdgeDynamics,
    "test_captured_dynamic_trajectory",
    test_captured_dynamic_trajectory,
    devices=get_cuda_test_devices(),
)
for function in (test_franka_friction_feedback, test_franka_grasp_and_load):
    add_function_test(TestCubeEdgeDynamics, function.__name__, function, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
