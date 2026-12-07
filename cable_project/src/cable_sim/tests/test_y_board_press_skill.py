# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim.skills import PressInYClip, SkillStatus


class FakeContext:
    supported_skills = frozenset({"PressInYClip"})

    def __init__(self):
        self.time = 0.0
        self._skill_owner = None
        self.targets = np.array([[0, -0.06, 0.8, 0, 0, 0, 1], [0, 0.06, 0.8, 0, 0, 0, 1]], dtype=float)
        self.openings = [0.00225, 0.00225]
        self.runner = SimpleNamespace(
            args=SimpleNamespace(fixture="Y1"),
            fixture=np.array([0, 0, 0, 0, 0, 0, 1]),
            geometry={"stroke_m": 0.035},
            grasps=[(0.44, 74, 0), (0.56, 95, 0)],
            board_z_offset=np.zeros(2),
            board_controller_active=[False, False],
        )
        self.row = {
            "time_s": 0.0,
            "phase": "prepared",
            "actual_tcp": self.targets.tolist(),
            "target_tcp": self.targets.tolist(),
            "finite": True,
            "channel": {"in_straight_slot": False, "uncompressed_jacket_fit": False},
            "physical_grasp_valid": [True, True],
            "material_slip_m": [0, 0],
            "shape": {
                "arc_extension_ratio": 0.001,
                "slack_ratio": 0.003,
                "max_deviation_m": 0.004,
                "max_abs_joint_axial_strain": 0.001,
            },
            "max_robot_obstacle_penetration_m": 0.0,
            "max_fixture_penetration_m": 0.0015,
            "robot_joint_constraints": {"maximum_translation_m": 0, "maximum_rotation_rad": 0},
            "finger_support_contacts": [{"touching": False, "load_N": 0}, {"touching": False, "load_N": 0}],
            "arm_speed_m_s": [0, 0],
            "pad_loads_N": [[0, 0], [1, 1]],
            "helper_material_contact_candidates": 0,
        }

    def observe(self):
        self.row["time_s"] = self.time
        return copy.deepcopy(self.row)

    def hold_command(self):
        return {"targets": self.targets.tolist(), "openings": self.openings[:], "phase": "hold"}

    def tick(self, skill, seconds=1 / 60):
        self.time += seconds
        result = skill.tick(self, self.observe(), 1 / 60)
        self.targets = np.array(result.command["targets"])
        self.openings = result.command["openings"]
        self.row["target_tcp"] = self.targets.tolist()
        self.row["phase"] = result.command["phase"]
        return result


def advance_to_retention(c, skill):
    c.row["finger_support_contacts"] = [{"touching": True, "load_N": 1}, {"touching": True, "load_N": 1}]
    c.tick(skill)
    c.tick(skill, 0.51)
    c.row["channel"]["in_straight_slot"] = True
    for _ in range(11):
        c.tick(skill)
    c.tick(skill, 0.51)
    c.tick(skill, 0.76)
    c.tick(skill, 2.01)


class TestYBoardPressSkill(unittest.TestCase):
    def test_reject_already_seated(self):
        c = FakeContext()
        c.row["channel"]["in_straight_slot"] = True
        skill = PressInYClip().start(c, {})
        self.assertEqual(skill.phase, "CLEANUP")
        self.assertEqual(skill.pending[2], "ALREADY_SEATED_AT_START")

    def test_grasps_and_bounded_extension_are_required(self):
        """Require both physical grasps and reject excessive extension."""
        c = FakeContext()
        c.row["physical_grasp_valid"][0] = False
        skill = PressInYClip().start(c, {})
        self.assertEqual(skill.pending[2], "TWO_PHYSICAL_GRASPS_REQUIRED")
        c = FakeContext()
        c.row["shape"]["arc_extension_ratio"] = 0.006
        skill = PressInYClip().start(c, {})
        self.assertEqual(skill.pending[2], "EXCESSIVE_INITIAL_EXTENSION")

    def test_straight_and_relaxed_preparations_are_accepted(self):
        """Start pressing with straight or slack cable held on both sides."""
        for slack, deviation in ((0.0, 0.0), (0.003, 0.004)):
            with self.subTest(slack=slack):
                c = FakeContext()
                c.row["shape"].update(slack_ratio=slack, max_deviation_m=deviation)
                skill = PressInYClip().start(c, {})
                self.assertEqual(skill.phase, "lower")
                self.assertIsNone(skill.pending)

    def test_configured_slip_limit_requires_matching_context(self):
        """Apply the requested slip limit only with matching grasp feedback."""
        c = FakeContext()
        mismatch = PressInYClip().start(c, {"slip_limit_m": 0.015})
        self.assertEqual(mismatch.pending[2], "SLIP_LIMIT_CONTEXT_MISMATCH")
        c = FakeContext()
        c.runner.args.grasp_slip_limit_m = 0.015
        skill = PressInYClip().start(c, {"slip_limit_m": 0.015})
        c.row["material_slip_m"][1] = 0.010
        self.assertEqual(c.tick(skill).status, SkillStatus.RUNNING)
        c.row["material_slip_m"][1] = 0.016
        c.tick(skill)
        self.assertEqual(skill.pending[2], "GRASP_SLIP")

    def test_contact_feedback_and_same_time_tick(self):
        c = FakeContext()
        skill = PressInYClip().start(c, {})
        c.row["finger_support_contacts"] = [{"touching": True, "load_N": 1}, {"touching": True, "load_N": 1}]
        c.tick(skill)
        c.row["finger_support_contacts"][0] = {"touching": False, "load_N": 0}
        a = c.tick(skill)
        self.assertAlmostEqual(a.metrics["board_z_offset_m"][0], -0.0001)
        b = skill.tick(c, c.observe(), 1 / 60)
        self.assertEqual(a.command, b.command)
        self.assertEqual(a.metrics["board_z_offset_m"], b.metrics["board_z_offset_m"])
        self.assertGreater(a.metrics["max_fixture_overlap_m"], 0.001)
        self.assertEqual(a.status, SkillStatus.RUNNING)

    def test_helper_fixture_touchdown_waits_for_main_board_contact(self):
        c = FakeContext()
        skill = PressInYClip().start(c, {"helper_fixture_touchdown": True})
        c.row["actual_tcp"][0][2] = 0.77
        c.row["helper_fixture_contact"] = {"touching": True, "load_N": 1.0}
        result = c.tick(skill)
        self.assertEqual(skill.phase, "lower")
        self.assertAlmostEqual(result.command["targets"][0][2], 0.77)
        c.row["helper_fixture_contact"]["touching"] = False
        result = c.tick(skill, 0.5)
        self.assertEqual(skill.phase, "lower")
        self.assertAlmostEqual(result.command["targets"][0][2], 0.77)
        self.assertLess(result.command["targets"][1][2], 0.8)
        c.row["finger_support_contacts"][1] = {"touching": True, "load_N": 1.0}
        c.tick(skill)
        self.assertEqual(skill.phase, "bottom_hold")
        result = c.tick(skill, 0.51)
        self.assertEqual(skill.phase, "horizontal")
        self.assertAlmostEqual(result.command["targets"][0][2], 0.77)

    def test_held_branch_tracking_corrects_main_without_moving_stopped_helper(self):
        c = FakeContext()
        skill = PressInYClip().start(c, {"helper_fixture_touchdown": True, "track_held_branch": True})
        c.row["actual_tcp"][0][2] = 0.77
        c.row["helper_fixture_contact"] = {"touching": True, "load_N": 1.0}
        c.row["held_branch_crossing_local_m"] = [0.004, 0.0, 0.03]
        a = c.tick(skill)
        b = c.tick(skill)
        self.assertAlmostEqual(b.command["targets"][0][2], 0.77)
        self.assertEqual(b.command["targets"][0][0], a.command["targets"][0][0])
        self.assertLess(b.command["targets"][1][0], a.command["targets"][1][0])
        self.assertEqual(skill.phase, "lower")

    def test_horizontal_continuation_retains_strain_guard_and_has_no_30mm_cutoff(self):
        c = FakeContext()
        c.row["shape"].update(arc_extension_ratio=0.02, max_abs_joint_axial_strain=0.019)
        c.row["finger_support_contacts"][1] = {"touching": True, "load_N": 1.0}
        skill = PressInYClip().start(c, {"continue_horizontal": True, "horizontal_previous_m": 0.03,
                                         "horizontal_start_tcp": c.targets[:, :3].tolist(),
                                         "board_z_offset_m": [0, 0], "helper_fixture_was_touched": True})
        self.assertEqual(skill.phase, "horizontal")
        result = c.tick(skill, 1.0)
        self.assertEqual(skill.phase, "horizontal")
        self.assertGreater(result.metrics["target_horizontal_m"], 0.03)
        c.row["shape"]["max_abs_joint_axial_strain"] = 0.031
        c.tick(skill)
        self.assertEqual(skill.pending[2], "EXCESSIVE_AXIAL_STRAIN")

    def test_press_survives_failed_release_and_helper_contact_blocks_b(self):
        c = FakeContext()
        skill = PressInYClip().start(c, {})
        advance_to_retention(c, skill)
        self.assertEqual(skill.phase, "retention")
        self.assertTrue(skill.metrics["press_in_success"])
        c.row["actual_tcp"][0][2] = 0.9
        c.row["helper_material_contact_candidates"] = 1
        c.tick(skill)
        result = c.tick(skill, 0.51)
        self.assertFalse(result.metrics["release_retention"])
        self.assertTrue(result.metrics["press_in_success"])
        self.assertEqual(skill.pending[2], "PRESSED_BUT_NOT_RETAINED")

    def test_release_retention_success(self):
        c = FakeContext()
        skill = PressInYClip().start(c, {})
        advance_to_retention(c, skill)
        c.row["actual_tcp"][0][2] = 0.9
        c.tick(skill)
        result = c.tick(skill, 0.51)
        self.assertEqual(result.status, SkillStatus.DONE)
        self.assertTrue(result.metrics["press_in_success"])
        self.assertTrue(result.metrics["release_retention"])
        self.assertFalse(result.metrics["uncompressed_jacket_fit"])


if __name__ == "__main__":
    unittest.main()
