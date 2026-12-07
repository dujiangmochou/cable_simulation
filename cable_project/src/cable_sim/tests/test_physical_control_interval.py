# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep physical robot substeps on the collision-checked control segment."""

import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim.examples.cable._episode_robots import EpisodeRobots


class Arm:
    def __init__(self, n, gripper):
        self.q = np.zeros(n)
        self.gripper = gripper
        self.fk_q = self.q.copy()

    def fk(self, q):
        self.fk_q = np.asarray(q).copy()


def robots():
    rig = EpisodeRobots.__new__(EpisodeRobots)
    rig.arms = [Arm(9, True), Arm(7, False)]
    rig.settings = {"joint_speed_rad_s": 0.5, "finger_speed_m_s": 0.012}
    rig.spec = {"kind": "test"}
    rig.tool = SimpleNamespace(angle=0.8)
    rig.commands = [np.array([0.003, 0.001, -0.002, 0.004, 0, -0.001, 0.002, 0.0001, 0.0001]), np.full(7, 0.002)]
    return rig


class TestPhysicalControlInterval(unittest.TestCase):
    def test_all_substeps_share_the_checked_joint_fraction(self):
        rig = robots()
        guard = SimpleNamespace(penetration=lambda **_kwargs: (0, None))
        self.assertTrue(rig.begin_control_interval(1 / 60, guard, end_tool_angle=0.8))
        dt = 1 / (60 * 128)
        previous = [arm.q.copy() for arm in rig.arms]
        for step in range(1, 129):
            rig.advance(dt)
            for i, arm in enumerate(rig.arms):
                np.testing.assert_allclose(arm.q, step / 128 * rig.commands[i], atol=1e-15)
                self.assertLessEqual(float(np.abs((arm.q[:7] - previous[i][:7]) / dt).max()), 0.5 + 1e-10)
                previous[i] = arm.q.copy()

    def test_reject_an_obstacle_between_safe_endpoints(self):
        rig = robots()
        guard = SimpleNamespace(
            penetration=lambda **_kwargs: (0.001 if 0.001 < rig.arms[0].fk_q[0] < 0.002 else 0, "middle obstacle")
        )
        self.assertFalse(rig.begin_control_interval(1 / 60, guard, end_tool_angle=0.8))
        for arm in rig.arms:
            np.testing.assert_array_equal(arm.q, 0)
            np.testing.assert_array_equal(arm.fk_q, arm.q)

    def test_check_the_blade_angle_between_open_and_closed(self):
        rig = robots()
        guard = SimpleNamespace(penetration=lambda *, angle: (0.001 if 0.789 < angle < 0.791 else 0, "blade obstacle"))
        self.assertFalse(rig.begin_control_interval(1 / 60, guard, end_tool_angle=0.78))


if __name__ == "__main__":
    unittest.main()
