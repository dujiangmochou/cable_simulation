# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check crossing order, swept collision rejection and prescribed grasp replay."""

import unittest

import numpy as np
import warp as wp

from cable_sim.examples.cable.example_cosserat_untie import (
    Example,
    _clearance,
    _motion_bounds,
    diagram_crossings,
    knot_points,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from newton.viewer import ViewerNull


class TestUntieGeometry(unittest.TestCase):
    def test_alternating_overhand_diagram(self):
        points = knot_points(80)
        crossings = diagram_crossings(points[:-1], points[1:])
        self.assertEqual(len(crossings), 3)
        events = sorted([(c[key], key) for c in crossings for key in ("under", "over")])
        self.assertEqual([e[1] for e in events], ["over", "under"] * 3)
        self.assertGreater(min(c["height_gap"] for c in crossings), 0.012)

    def test_crossing_height_order(self):
        starts = np.array([[-1, 0, 0], [3, 3, 0], [0, -1, 0.1]], dtype=float)
        ends = np.array([[1, 0, 0], [4, 4, 0], [0, 1, 0.1]], dtype=float)
        crossing = diagram_crossings(starts, ends)[0]
        self.assertEqual((crossing["under"], crossing["over"]), (0, 2))
        np.testing.assert_allclose(crossing["xy"], [0, 0])
        starts[0, 2], ends[0, 2] = 0.2, 0.2
        crossing = diagram_crossings(starts, ends)[0]
        self.assertEqual((crossing["under"], crossing["over"]), (2, 0))


def test_swept_tunneling_rejected(test, device):
    """Two separated endpoint states can conceal an intersection between them."""
    with wp.ScopedDevice(device):
        x = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(1, 0, 0))
        y = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(0, 1, 0))
        previous = wp.array(
            [wp.transform(wp.vec3(0), x), wp.transform(wp.vec3(10), x), wp.transform(wp.vec3(0, 0, -0.03), y)],
            dtype=wp.transform,
        )
        poses = wp.clone(previous)
        host = poses.numpy()
        host[2, 2] = 0.03
        poses.assign(host)
        lengths = wp.array([1.0] * 3, dtype=float)
        motion = wp.zeros(3, dtype=float)
        maximum_anchor_gap = wp.zeros(1, dtype=float)
        pairs = wp.array([(0, 2)], dtype=wp.vec2i)
        gaps = wp.empty(1, dtype=float)
        minimum, swept = wp.array([np.inf], dtype=float), wp.array([np.inf], dtype=float)
        wp.launch(_motion_bounds, 3, inputs=[previous, poses, lengths], outputs=[motion, maximum_anchor_gap])
        wp.launch(_clearance, 1, inputs=[poses, lengths, pairs, 0.005, motion], outputs=[gaps, minimum, swept])
        test.assertGreater(float(gaps.numpy()[0]), 0)
        test.assertLess(float(swept.numpy()[0]), 0)
        previous.assign(poses)
        swept.fill_(np.inf)
        wp.launch(_motion_bounds, 3, inputs=[previous, poses, lengths], outputs=[motion, maximum_anchor_gap])
        wp.launch(_clearance, 1, inputs=[poses, lengths, pairs, 0.005, motion], outputs=[gaps, minimum, swept])
        test.assertGreater(float(swept.numpy()[0]), 0)


def test_capture_regrasp_matches_eager(test, device):
    """Captured control must read new grasp flags, indices and base poses."""
    args = Example.create_parser().parse_args(["--segments", "40", "--iterations", "4", "--substeps", "2"])
    with wp.ScopedDevice(device):
        captured = Example(ViewerNull(), args)
        args.no_graph = True
        eager = Example(ViewerNull(), args)
        for example in (captured, eager):
            for _ in range(2):
                example.step()
            # Regrasp at the current poses, without resetting or teleporting the rope.
            example._set_grasps([4, 35], [[0, 0, 0], [0.02, 0, 0]], "hold_pull", 1.5)
            for _ in range(2):
                example.step()
            example.test_final()
        np.testing.assert_allclose(captured.state_0.body_q.numpy(), eager.state_0.body_q.numpy(), atol=3e-6)
        np.testing.assert_allclose(captured.state_0.body_qd.numpy(), eager.state_0.body_qd.numpy(), atol=4e-4)
        test.assertGreater(float(captured.swept_minimum.numpy()[0]), 0)


class TestUntiePhysics(unittest.TestCase):
    pass


for device in get_test_devices():
    add_function_test(
        TestUntiePhysics, "test_swept_tunneling_rejected", test_swept_tunneling_rejected, devices=[device]
    )
for device in get_cuda_test_devices():
    add_function_test(
        TestUntiePhysics, "test_capture_regrasp_matches_eager", test_capture_regrasp_matches_eager, devices=[device]
    )


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
