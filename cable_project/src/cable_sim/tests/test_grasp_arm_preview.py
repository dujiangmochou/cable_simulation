# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Test the arm preview when independently controlled fingers are loaded."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
import fixed_cable_route_y_controller as controller


class TestGraspArmPreview(unittest.TestCase):
    def setup_context(self, collision_on_arm=False):
        measured = np.r_[np.zeros(7), 0.0053, 0.0053]
        predicted = np.r_[np.full(7, 0.01), -0.006, -0.005]
        arm0 = np.r_[np.zeros(7), 0.03, 0.03]
        arms = SimpleNamespace(
            measure=lambda _: None,
            measured_q=SimpleNamespace(numpy=lambda: np.r_[arm0, measured]),
            coordinates=np.arange(18), arms=[object(), object()],
            tcp=lambda *_: np.array([0, 0, 0.8, 0, 0, 0, 1]),
            targets=[arm0.copy(), predicted.copy()],
            command=lambda *_args, **_kwargs: None,
        )
        seen = []

        def clearance(_index, start, target):
            seen.append((start.copy(), target.copy()))
            if collision_on_arm:
                return 0.002, ('arm', 'bench')
            return (0.011, ('leftfinger', 'rightfinger')) if np.min(target[7:]) < 0 else (0.0, None)

        context = controller.FixedEndContext.__new__(controller.FixedEndContext)
        context.experiment = SimpleNamespace(arms=arms, asset=SimpleNamespace(state=object()))
        context.grasp_servo = SimpleNamespace(interval_clearance=clearance, clearance_limit=0.0005)
        context.hold_command = lambda: {'joint_targets': [arm0.copy(), predicted.copy()]}
        context._set_targets = lambda _cmd: None
        return context, measured, predicted, seen

    def test_measured_finger_preview_avoids_impossible_finger_overlap(self):
        context, measured, predicted, seen = self.setup_context()
        command = {'joint_targets': [np.zeros(9), np.zeros(9)]}
        with patch.object(controller, 'set_joints'):
            result = context.move(command, 1, np.array([0, 0, 0.815, 0, 0, 0, 1]), 1 / 60,
                                  preview_measured_fingers=True)
        self.assertFalse(result['blocked'])
        np.testing.assert_allclose(seen[0][1][:7], predicted[:7])
        np.testing.assert_allclose(seen[0][1][7:], measured[7:])
        np.testing.assert_allclose(command['joint_targets'][1], predicted)

    def test_same_preview_still_blocks_arm_collision(self):
        context, _, _, _ = self.setup_context(collision_on_arm=True)
        command = {'joint_targets': [np.zeros(9), np.zeros(9)]}
        with patch.object(controller, 'set_joints'):
            result = context.move(command, 1, np.array([0, 0, 0.815, 0, 0, 0, 1]), 1 / 60,
                                  preview_measured_fingers=True)
        self.assertTrue(result['blocked'])
        self.assertEqual(result['collision']['pair'], ('arm', 'bench'))

    def test_default_keeps_original_preview(self):
        context, _, _, seen = self.setup_context()
        command = {'joint_targets': [np.zeros(9), np.zeros(9)]}
        with patch.object(controller, 'set_joints'):
            result = context.move(command, 1, np.array([0, 0, 0.815, 0, 0, 0, 1]), 1 / 60)
        self.assertTrue(result['blocked'])
        self.assertLess(seen[0][1][7], 0)


if __name__ == '__main__':
    unittest.main()
