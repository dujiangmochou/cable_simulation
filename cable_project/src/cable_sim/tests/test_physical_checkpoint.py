# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Preserve control progress when a physical episode is continued."""

import tempfile
import unittest
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cable_sim.examples.cable._physical_checkpoint import restore_controller, save_controller, topology_changes
from scripts.run_physical_ten_cable_cut import recorded_before


class TestPhysicalCheckpoint(unittest.TestCase):
    def test_topology_changes_preserve_cut_frame_boundaries(self):
        """Reconstruct every topology exactly across recorded cut boundaries."""
        whole = [[[3, 0.0, 0.5], [4, 0.5, 1.0]]]
        cut = [[[3, 0.0, 0.5]], [[4, 0.5, 1.0]]]
        dense = {str(frame): whole if frame < 4 else cut for frame in range(10)}
        sparse = topology_changes(dense)
        self.assertEqual(list(sparse), ["0", "4"])
        frames = sorted(map(int, sparse))
        for frame in range(10):
            key = str(frames[bisect_right(frames, frame) - 1])
            self.assertEqual(sparse[key], dense[str(frame)])
        self.assertEqual(topology_changes(sparse), sparse)

    def test_capture_prefix_drops_later_actions_and_preserves_numeric_data(self):
        """Exclude future control decisions without replacing any recorded state."""
        events = [
            {"time_s": 1.0, "point": [1.1, 2.2], "updates": [{"time_s": 1.5}, {"time_s": 2.5}]},
            {"time_s": 3.0, "point": [3.3, 4.4]},
        ]
        retained = recorded_before(events, 2.0)
        self.assertEqual(retained, [{"time_s": 1.0, "point": [1.1, 2.2], "updates": [{"time_s": 1.5}]}])
        self.assertEqual(len(events[0]["updates"]), 2)

    def test_restore_spline_timers_and_array_types(self):
        """Keep insertion derivatives and joint velocities across a continuation."""
        from scipy.interpolate import CubicSpline

        curve = CubicSpline([0, 0.4, 1], [[0, 1], [0.2, 0.7], [1, 0]], bc_type="clamped")
        controller = SimpleNamespace(
            r=SimpleNamespace(time=17.4),
            phase="insert_cutter",
            entered=16.9,
            attempted={(7, 0.4)},
            collected_bodies={1, 2},
            material_probe=object(),
            insertion_plan={"curve": curve, "elapsed": 0.24, "duration": 1.8},
            servo=SimpleNamespace(velocity=[np.arange(7, dtype=np.float64)], paths=[[np.ones(9)]], material_guard=None),
        )
        restored = SimpleNamespace(
            r=SimpleNamespace(time=17.4), material_probe=object(), servo=SimpleNamespace(material_guard=None)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.json"
            save_controller(controller, path)
            restore_controller(restored, path)
        self.assertEqual(restored.phase, controller.phase)
        self.assertEqual(restored.attempted, controller.attempted)
        self.assertEqual(restored.insertion_plan["elapsed"], 0.24)
        np.testing.assert_array_equal(restored.servo.velocity[0], controller.servo.velocity[0])
        for derivative in (0, 1, 2):
            np.testing.assert_array_equal(
                restored.insertion_plan["curve"](np.linspace(0, 1, 101), derivative),
                curve(np.linspace(0, 1, 101), derivative),
            )

    def test_reject_control_and_physics_time_mismatch(self):
        """Reject control progress from a different physical boundary."""
        controller = SimpleNamespace(
            r=SimpleNamespace(time=1.0), material_probe=None, servo=SimpleNamespace(material_guard=None)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.json"
            save_controller(controller, path)
            controller.r.time = 1.01
            with self.assertRaisesRegex(ValueError, "snapshot time"):
                restore_controller(controller, path)
