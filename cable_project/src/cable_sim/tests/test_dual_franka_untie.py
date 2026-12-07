# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Continuous clearance and frictional grasp setup for the Franka knot task."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable.example_cosserat_untie import diagram_crossings
from cable_sim.examples.cable.example_dual_franka_untie import (
    Example,
    _finger_mount_force,
    _limited_commands,
    _pad_pair_clearance,
    _robot_contact_gap,
    _sample_arm_frame,
    _sample_finger_frame,
    _swept_check,
    _tool_clearances,
    centerline_edges,
    fingertip_geometry,
    franka_knot_points,
    hand_rotation,
    knot_crossings,
    projection_clearance,
    segment_tip_distances,
    stock_grasp_options,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from newton.viewer import ViewerNull


class TestHandFrame(unittest.TestCase):
    def test_checkpoint_rejects_legacy_angular_history(self):
        """Reject incompatible log-strain histories before loading them as swing/twist."""
        example = Example.__new__(Example)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            for name in ("state_5", "state_23"):
                np.savez(path, metadata=json.dumps({}), **{name: np.array([[0.2, 0.3, 0.4]])})
                with self.assertRaisesRegex(ValueError, "Legacy rotation-log"):
                    example._load_checkpoint(path)
            np.savez(path, metadata=json.dumps({"angular_strain": "unknown"}))
            with self.assertRaisesRegex(ValueError, "angular strain format"):
                example._load_checkpoint(path)

    def test_loose_mode_rejects_pretension_checkpoint(self):
        """Do not relabel an already tightened physical state as a loose start."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tight.npz"
            # Checkpoints predating this option always used pretensioning.
            np.savez(path, metadata=json.dumps({"fingertips": "stock"}))
            args = Example.create_parser().parse_args(["--resume", str(path), "--no-pretension"])
            with self.assertRaisesRegex(ValueError, "Checkpoint pretension mode differs"):
                Example(ViewerNull(), args)
        args = Example.create_parser().parse_args(["--no-pretension", "--stop-after", "pretension"])
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            Example(ViewerNull(), args)

    def test_loose_mode_skips_tightening_after_settle(self):
        """Go directly to hold/lift planning; preserve the loaded-knot default."""
        example = Example.__new__(Example)
        points = franka_knot_points(64)
        example._geometry = lambda: ((points[:-1] + points[1:]) / 2, points[:-1], points[1:])
        example.phase = "settle"
        example.args = SimpleNamespace(pretension=False, report=None)
        calls = []
        example._verify_loose = lambda: calls.append("validate_loose")
        example._pull_crossing = lambda *args: "crossing"
        example._plan_loosen = lambda crossing, poses: calls.append(crossing)
        example._approach = calls.append
        example._next_phase()
        self.assertEqual(calls, ["validate_loose", "crossing"])
        calls.clear()
        example.args.pretension = True
        example._next_phase()
        self.assertEqual(calls, ["tighten"])

    def test_loose_validation_rejects_passive_opening_and_intersection(self):
        example = Example.__new__(Example)
        points = franka_knot_points(64)
        example._geometry = lambda: ((points[:-1] + points[1:]) / 2, points[:-1], points[1:])
        example.test_post_step = lambda: None
        example.sim_time, example.loose_verified = 0.5, False
        example.history = [
            {
                "core_span_m": 0.13,
                "min_clearance_m": 0.001,
                "minimum_substep_clearance_m": 0.0001,
                "maximum_substep_anchor_gap_m": 0.00001,
            }
        ]
        example.actions = []
        example.history[0]["min_clearance_m"] = -0.0001
        with self.assertRaisesRegex(AssertionError, "intersecting"):
            example._verify_loose()
        self.assertFalse(example.loose_verified)
        example.history[0]["min_clearance_m"] = 0.001
        knot = points.copy()
        points[:] = np.column_stack((np.linspace(0, 1, 65), np.zeros(65), np.full(65, 0.4)))
        with self.assertRaisesRegex(AssertionError, "lost its three-crossing"):
            example._verify_loose()
        self.assertFalse(example.loose_verified)
        points[:] = knot
        example._verify_loose()
        self.assertTrue(example.loose_verified)
        self.assertEqual(example.actions[0]["event"], "loose_knot_verified")

    def test_loose_lift_leaves_the_other_end_free(self):
        example = Example.__new__(Example)
        points = franka_knot_points(64)
        points[:, 2] += 0.329 - points[:, 2].min()
        poses = (points[:-1] + points[1:]) / 2
        example.args = SimpleNamespace(
            segments=64, pull_end="first", pretension=False, fingertips="stock", closed_finger_position=0.0025
        )
        example._geometry = lambda: (poses, points[:-1], points[1:])
        example.lengths_host = np.linalg.norm(points[1:] - points[:-1], axis=1)
        example.radius, example.table_top = 0.003, 0.32
        example.grasp_indices = np.array([61, 2])
        example.grasp_custom = np.zeros(2, dtype=bool)
        example.grasp_fractions = np.full(2, 0.5)
        example.grasp_offsets, example.grasp_axes = np.zeros((2, 3)), np.zeros((2, 3))
        example.grasp_rotations = np.zeros((2, 4))
        crossing = min(knot_crossings(points[:-1], points[1:]), key=lambda c: c["under"])
        calls = []
        example._approach = lambda *args, **kwargs: calls.append(args)
        example._plan_loosen(crossing, poses)
        self.assertEqual(calls[-1], ("loosen", (example.hold_side,)))
        self.assertLess(abs(example.hold_index - crossing["over"]), 8)
        self.assertTrue(example.grasp_custom[example.hold_side])
        self.assertLessEqual(np.linalg.norm(example.grasp_offsets[example.hold_side]), 0.00925 - 0.003)
        example.args.pretension = True
        example._plan_loosen(crossing, poses)
        self.assertEqual(calls[-1], ("loosen",))

    def test_opened_loose_knot_continues_with_supported_endpoint_spread(self):
        example = Example.__new__(Example)
        straight = np.column_stack((np.linspace(0, 1, 65), np.zeros(65), np.full(65, 0.5)))
        two_crossing = franka_knot_points(64)[:53]
        self.assertEqual(len(knot_crossings(two_crossing[:-1], two_crossing[1:])), 2)
        for points in (straight, two_crossing):
            example._geometry = lambda points=points: ((points[:-1] + points[1:]) / 2, points[:-1], points[1:])
            actions = []
            example._release_to_tail = lambda actions=actions: actions.append("supported_tail_handover")
            example._approach_extraction()
            self.assertEqual(actions, ["supported_tail_handover"])

    def test_loose_lift_checks_only_the_loaded_grip(self):
        example = Example.__new__(Example)
        example.phase, example.radius = "lift_hold", 0.003
        example.lift_held_sides = (0,)
        example.failures = wp.zeros(1, dtype=int)
        example.maximum = wp.zeros(4, dtype=float)
        example.proxy_maximum = wp.zeros(1, dtype=float)
        example.tool_minimum = wp.full(4, 0.001, dtype=float)
        example.robot_gap = wp.full(1, 0.001, dtype=float)
        example.state_0 = SimpleNamespace(body_q=wp.zeros(2, dtype=wp.transform))
        example.history = [{"selected_segment_distance_m": [0.005, 0.1]}]
        example.test_post_step()
        example.history[-1]["selected_segment_distance_m"][0] = 0.03
        with self.assertRaisesRegex(AssertionError, "lost its selected material"):
            example.test_post_step()

    def test_loose_final_retains_crossing_and_free_end_checks(self):
        example = Example.__new__(Example)
        example.test_post_step = lambda: None
        example.args = SimpleNamespace(pretension=False, stop_after="untie")
        example.maximum = wp.zeros(4, dtype=float)
        example.tight_verified, example.loose_verified = False, True
        example.prepared, example.done = False, True
        example.sim_time, example.rest_length, example.spread_count = 5.0, 1.0, 1
        row = {
            "time_s": 5.0,
            "xy_crossings": 1,
            "continuous_crossings": 1,
            "minimum_projected_edge_fraction": 1.0,
            "minimum_projected_clearance_m": 0.001,
            "end_distance_m": 0.8,
        }
        example.history = [row]
        with self.assertRaisesRegex(AssertionError, "crossings remain"):
            example.test_final()
        row.update(xy_crossings=0, continuous_crossings=0, end_distance_m=0.5)
        with self.assertRaisesRegex(AssertionError, "free ends"):
            example.test_final()
        row["end_distance_m"] = 0.8
        example.test_final()
        example.loose_verified = False
        with self.assertRaisesRegex(AssertionError, "initial loose knot"):
            example.test_final()

    def test_slender_grasp_in_parallel_strands(self):
        """Isolate a strand with slim pads while retaining shaft/backing clearance."""
        starts = np.column_stack((np.linspace(-0.07, 0.05, 7), np.zeros(7), np.full(7, 0.5)))
        starts = np.vstack((starts, starts[3] + [0, 0, 0.015], starts[3] - [0, 0, 0.015]))
        ends = starts + np.array([0.02, 0, 0])
        lengths = np.full(9, 0.02)
        kwargs = {"axes": [[0, 1, 0]]}
        self.assertEqual(stock_grasp_options(starts, ends, lengths, 3, 0.003, 0.32, **kwargs), [])
        choices = stock_grasp_options(starts, ends, lengths, 3, 0.003, 0.32, fingertips="slender", **kwargs)
        self.assertTrue(choices)
        self.assertGreater(choices[0][0], 0.002)
        # Place nonlocal material through the backing pad. Narrowing only
        # the active tip would incorrectly approve the same grasp.
        starts[-1] = starts[3] + [0, -0.03, 0]
        ends[-1] = starts[-1] + [0.02, 0, 0]
        self.assertEqual(stock_grasp_options(starts, ends, lengths, 3, 0.003, 0.32, fingertips="slender", **kwargs), [])

    def test_checkpoint_rejects_hardware_change(self):
        """Reject a stock grasp checkpoint before rebuilding it with different hardware."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stock.npz"
            np.savez(path, metadata=json.dumps({"fingertips": "stock"}))
            args = Example.create_parser().parse_args(["--resume", str(path), "--fingertips", "slender"])
            with self.assertRaisesRegex(ValueError, "start a fresh rollout"):
                Example(ViewerNull(), args)

    def test_trial_pull_requires_material_following(self):
        """Reject robot-only travel and accept a material-following short stroke."""
        example = Example.__new__(Example)
        example.pull_side, example.trial_distance, example.sim_time = 1, 0.01, 1.0
        example.pull_direction = np.array([1.0, 0, 0])
        example.trial_start_tips = np.zeros((2, 3))
        example.trial_start_material = np.zeros((2, 3))
        example.actions = []
        example._verify_extraction_grasp = lambda: None
        example._tips = lambda: np.array([[0.0, 0, 0], [0.01, 0, 0]])
        example._selected_material_points = lambda: np.zeros((2, 3))
        with self.assertRaisesRegex(AssertionError, "Trial pull failed"):
            example._verify_trial_pull()
        self.assertEqual(example.actions, [])
        example._selected_material_points = lambda: np.array([[0.0, 0, 0], [0.009, 0, 0]])
        result = example._verify_trial_pull()
        self.assertAlmostEqual(result["slip_m"], 0.001)
        self.assertEqual(example.actions, [])

    def test_failed_grasp_releases_only_extraction_hand(self):
        """Retain standing support and retreat before choosing another grasp."""
        example = Example.__new__(Example)
        example.args = SimpleNamespace(max_grasp_retries=2)
        example.grasp_retries, example.rejected_grasps = 0, []
        example.hold_side, example.pull_side, example.sim_time = 0, 1, 0.0
        example.grasp_indices = np.array([45, 31])
        example.grasp_fractions = np.full(2, 0.5)
        example.grasp_offsets = np.zeros((2, 3))
        example.grasp_axes = np.array([[0, 0, -1.0], [-1.0, 0, 0]])
        example.opening = np.full(2, 0.0025)
        example.actions = []
        calls = []
        example._set_phase = lambda phase, duration, **kw: calls.append((phase, kw["opening"]))
        example._finger_contact_segments = lambda **kw: [[[45], [45]], [[31, 34], [31]]]
        self.assertTrue(example._retry_grasp("wrong branch"))
        self.assertEqual(calls[-1][0], "release_retry")
        np.testing.assert_array_equal(calls[-1][1], [0.0025, 0.04])
        self.assertEqual(example.grasp_retries, 1)
        example._finger_contact_segments = lambda **kw: [[[], [45]], [[31], [31]]]
        self.assertFalse(example._retry_grasp("support lost"))
        self.assertEqual(len(calls), 1)

    def test_refresh_material_target_after_lift(self):
        points = franka_knot_points(64)
        points[:, 2] += 0.5
        starts, ends = points[:-1], points[1:]
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=64, closed_finger_position=0.0025, pull_lift=0.08, pull_end="last")
        example._geometry = lambda: ((starts + ends) / 2, starts, ends)
        example.lengths_host = np.linalg.norm(ends - starts, axis=1)
        example.radius, example.table_top = 0.003, 0.32
        example.pull_index, example.pull_side = 31, 0  # A stale pre-lift target.
        example.grasp_indices = np.array([31, 17])
        example.grasp_custom = np.zeros(2, dtype=bool)
        example.grasp_fractions = np.full(2, 0.5)
        example.grasp_offsets = np.zeros((2, 3))
        example.grasp_axes = np.zeros((2, 3))
        example.grasp_rotations = np.zeros((2, 4))
        calls = []
        example._approach = lambda purpose, sides: calls.append((purpose, sides, example.grasp_indices[0]))
        before = points.copy()
        # This known diagram has first underpasses 54 from the last end and
        # 15 from the first end. The knot-side targets follow the traversal.
        for end, expected in (("last", 51), ("first", 18)):
            with self.subTest(end=end):
                example.args.pull_end = end
                calls.clear()
                example._approach_extraction()
                self.assertEqual(example.pull_index, expected)
                self.assertEqual(calls, [("pull", (0,), expected)])
                self.assertTrue(example.grasp_custom[0])
                self.assertGreater(example.pull_direction[2], 0)
                self.assertAlmostEqual(np.linalg.norm(example.pull_direction), 1.0)
                np.testing.assert_array_equal(points, before)

        # A twisted core can block every cardinal approach while leaving an
        # oblique opening. Exercise that fallback with actual pad geometry.
        calls.clear()

        def oblique_only(*args, axes=None, **kwargs):
            return [] if axes is None else stock_grasp_options(*args, axes=axes, **kwargs)

        with patch(
            "cable_sim.examples.cable.example_dual_franka_untie.stock_grasp_options", side_effect=oblique_only
        ) as search:
            example._approach_extraction()
        self.assertEqual(calls, [("pull", (0,), 18)])
        self.assertEqual(search.call_count, 2)
        self.assertGreater(np.count_nonzero(example.grasp_axes[0]), 1)
        np.testing.assert_array_equal(points, before)

        # Refinement after descent must retain the material chosen before
        # approach even if the projected first-underpass index has changed.
        calls.clear()
        example.pull_index = 51
        example._approach_extraction(refresh_material=False)
        self.assertEqual(calls, [("pull", (0,), 51)])

    def test_stock_grasp_geometry(self):
        starts = np.column_stack((np.linspace(-0.07, 0.05, 7), np.zeros(7), np.full(7, 0.5)))
        ends = starts + np.array([0.02, 0, 0])
        lengths = np.full(7, 0.02)
        options = stock_grasp_options(starts, ends, lengths, 3, 0.003, 0.32)
        self.assertTrue(options)
        for gap, fraction, _offset, rotation, axis in options:
            self.assertGreater(gap, 0.002)
            self.assertGreaterEqual(fraction, 0)
            self.assertLessEqual(fraction, 1)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            np.testing.assert_allclose(rotation[:, 2], axis)
        # Parallel nonlocal strands on both sides leave only 1 mm surface
        # clearance; the stock pads cannot isolate the middle strand here.
        blocked = np.vstack((starts, starts[3] + [0, 0, 0.007], starts[3] - [0, 0, 0.007]))
        blocked_ends = blocked + np.array([0.02, 0, 0])
        self.assertEqual(stock_grasp_options(blocked, blocked_ends, np.full(9, 0.02), 3, 0.003, 0.32), [])

    def test_stock_grasp_at_floor(self):
        starts = np.column_stack((np.linspace(-0.07, 0.05, 7), np.zeros(7), np.full(7, 0.32315)))
        ends = starts + np.array([0.02, 0, 0])
        options = stock_grasp_options(starts, ends, np.full(7, 0.02), 0, 0.003, 0.32, axes=[[0, 0, -1]])
        self.assertTrue(options)
        for _, fraction, offset, rotation, _ in options:
            point = starts[0] + fraction * (ends[0] - starts[0]) + offset
            self.assertGreaterEqual(point[2] - np.abs(rotation[2]) @ [0.00875, 0.0076, 0.00925], 0.323)

    def test_extraction_rejects_multiple_strands(self):
        example = Example.__new__(Example)
        example.grasp_indices = np.array([31, 17])
        example._finger_contact_segments = lambda **_kwargs: [[[30, 31, 32], [29, 33]], [[16, 17, 18], [16, 17, 18]]]
        with self.assertRaisesRegex(AssertionError, "single-strand grasp"):
            example._verify_extraction_grasp()
        example._finger_contact_segments = lambda **_kwargs: [[[30, 31], [31, 32]], [[16, 17, 18], [17, 18]]]
        example._verify_extraction_grasp()
        example._finger_contact_segments = lambda **_kwargs: [[[], [31]], [[17], [17]]]
        with self.assertRaisesRegex(AssertionError, "single-strand grasp"):
            example._verify_extraction_grasp()
        example._verify_extraction_grasp(sides=(1,))
        with self.assertRaisesRegex(AssertionError, "single-strand grasp"):
            example._verify_extraction_grasp(sides=(0,))

    def test_pull_stops_on_contact_loss(self):
        example = Example.__new__(Example)
        example.phase, example.radius = "pull", 0.003

        def array(values):
            return SimpleNamespace(numpy=lambda: np.asarray(values))

        example.failures, example.maximum = array([0]), array([0, 0, 0, 0])
        example.state_0 = SimpleNamespace(body_q=array([[0, 0, 0, 0, 0, 0, 1]]))
        example.proxy_maximum, example.tool_minimum, example.robot_gap = array([0]), array([1] * 4), array([1])
        example.grasp_indices = np.array([31, 17])
        example.history = [{"selected_segment_distance_m": [0.01, 0.01]}]
        example._finger_contact_segments = lambda **_kwargs: [[[31], []], [[17], [17]]]
        with self.assertRaisesRegex(AssertionError, "single-strand grasp"):
            example.test_post_step()
        example._finger_contact_segments = lambda **_kwargs: [[[31], [31]], [[17], [17]]]
        example.test_post_step()

    def test_final_spread_after_last_pull(self):
        """An earlier spread cannot certify endpoint separation after another pull."""
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=64, max_pulls=4, report=None)
        example.phase, example.purpose = "retreat", "pull"
        example.rest_length = 1.0
        example.spread_count, example.spread_attempts, example.pull_count = 1, 0, 2
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        actions = []
        example._approach_ends = lambda: actions.append("spread")
        example._set_phase = lambda phase, duration: actions.append(phase)
        example._next_phase()
        self.assertEqual(actions, ["spread"])
        example.purpose = "spread"
        example._next_phase()
        self.assertEqual(actions, ["spread", "final_hold"])
        nodes *= 0.5
        example._next_phase()
        self.assertEqual(actions, ["spread", "final_hold", "spread"])

    def test_tail_handover_retains_support(self):
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=64, report=None)
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.phase = "pull"
        example.pull_side, example.hold_side = 0, 1
        example.opening = np.full(2, 0.0025)
        example.hand_targets = np.zeros((2, 3))
        example.grasp_axes = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        actions = []

        def phase(name, duration, target=None, *, opening=None):
            example.phase = name
            if opening is not None:
                example.opening = opening
            if target is not None:
                example.hand_targets = target
            actions.append(name)

        example._set_phase = phase
        example._next_phase()
        self.assertEqual(example.phase, "release_to_tail")
        np.testing.assert_array_equal(example.opening, [0.04, 0.0025])
        example._next_phase()
        np.testing.assert_allclose(example.hand_targets, [[0, -0.06, 0.05], [0, 0, 0]])
        example._approach_ends = lambda sides, **kw: actions.append((sides, kw))
        example._next_phase()
        self.assertEqual(actions[-1], ((0,), {"purpose": "handover"}))
        example.phase = "close_handover"
        example.opening[:] = 0.0025
        example._verify_extraction_grasp = lambda: actions.append("verified")
        example._next_phase()
        self.assertEqual(actions[-2:], ["verified", "release_other"])
        np.testing.assert_array_equal(example.opening, [0.0025, 0.04])
        example._next_phase()
        example._next_phase()
        self.assertEqual(actions[-1], ((1,), {}))

    def test_support_transfer_retains_pulled_strand(self):
        """Move distant support before releasing a loaded extraction grip."""
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=64, report=None, refine_support=True, max_pulls=4)
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.phase, example.pull_count = "pull", 1
        example.pull_side, example.hold_side = 0, 1
        example.pull_index, example.hold_index = 17, 35
        example.opening = np.full(2, 0.0025)
        example.hand_targets = np.zeros((2, 3))
        example.grasp_axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        actions = []

        def phase(name, duration, target=None, *, opening=None):
            example.phase = name
            if opening is not None:
                example.opening = opening
            if target is not None:
                example.hand_targets = target
            actions.append(name)

        example._set_phase = phase
        example._verify_extraction_grasp = lambda: actions.append("verified")
        with patch(
            "cable_sim.examples.cable.example_dual_franka_untie.knot_crossings",
            return_value=[{"under": 14, "over": 20}],
        ):
            example._next_phase()
        self.assertEqual(actions, ["verified", "release_support"])
        self.assertEqual(example.support_start_index, 20)
        self.assertEqual(example.support_limit_index, 35)
        np.testing.assert_array_equal(example.opening, [0.0025, 0.04])
        example._next_phase()
        np.testing.assert_allclose(example.hand_targets, [[0, 0, 0], [0, 0, 0.065]])
        example._approach_support = lambda: actions.append("approach_support")
        example._next_phase()
        self.assertEqual(actions[-1], "approach_support")
        example.phase = "close_support"
        example._begin_pull = lambda: actions.append("trial_pull")
        example._next_phase()
        self.assertEqual(actions[-1], "trial_pull")

    def test_loaded_pull_stops_before_anchor_failure(self):
        """Stop from present strain or load, not cumulative checkpoint maxima."""
        example = Example.__new__(Example)
        example.radius, example.sim_time, example.actions = 0.003, 1.0, []
        example.history = [{"max_joint_gap_m": 0.001, "gripper_tension_N": [0.1, 0.2]}]
        stops = []
        example._finish_pull = lambda: stops.append("handover")
        self.assertFalse(example._stop_loaded_pull())
        self.assertEqual(stops, [])
        example.history[-1]["max_joint_gap_m"] = 0.0022
        self.assertTrue(example._stop_loaded_pull())
        self.assertEqual(stops, ["handover"])
        self.assertEqual(example.actions[-1]["event"], "pull_stopped_for_load")
        example.history[-1].update(max_joint_gap_m=0.001, gripper_tension_N=[0.9, 0.2])
        self.assertTrue(example._stop_loaded_pull())
        self.assertEqual(stops, ["handover", "handover"])

    def test_support_search_prefers_nearby_opposed_grasp(self):
        """Keep the pulled hand unchanged while searching toward standing support."""
        example = Example.__new__(Example)
        starts = np.column_stack((np.arange(64) * 0.02 - 0.64, np.zeros(64), np.full(64, 0.5)))
        ends = starts + np.array([0.02, 0, 0])
        example._geometry = lambda: ((starts + ends) / 2, starts, ends)
        example.args = SimpleNamespace(fingertips="stock", closed_finger_position=0.0025)
        example.lengths_host, example.radius, example.table_top = np.full(64, 0.02), 0.003, 0.32
        example.hold_side, example.pull_side = 0, 1
        example.hold_index, example.pull_index = 45, 31
        example.support_start_index, example.support_limit_index = 34, 45
        example.grasp_indices = np.array([45, 31])
        example.grasp_custom = np.ones(2, dtype=bool)
        example.grasp_fractions = np.full(2, 0.5)
        example.grasp_offsets = np.zeros((2, 3))
        example.grasp_axes = np.array([[0, 0, -1.0], [-1.0, 0, 0]])
        example.grasp_rotations = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1))
        pulled = tuple(a[1].copy() for a in (example.grasp_axes, example.grasp_offsets, example.grasp_rotations))
        calls = []
        example._approach = lambda *a, **kw: calls.append((a, kw, example.grasp_indices[0]))

        def options(*a, **kw):
            return [] if a[3] == 34 else stock_grasp_options(*a, **kw)

        with patch("cable_sim.examples.cable.example_dual_franka_untie.stock_grasp_options", side_effect=options):
            example._approach_support()
        self.assertEqual(calls, [(("support", (0,)), {"preserve_grasp": True}, 35)])
        self.assertEqual(example.hold_index, 35)
        np.testing.assert_allclose(example.grasp_axes[0], [1, 0, 0])
        for array, before in zip(
            (example.grasp_axes, example.grasp_offsets, example.grasp_rotations), pulled, strict=True
        ):
            np.testing.assert_array_equal(array[1], before)
        np.testing.assert_array_equal(example._geometry()[1], starts)

    def test_settled_support_replans_grasp_direction(self):
        """A lowered strand can invalidate the wrist's former descent path."""
        example = Example.__new__(Example)
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.args = SimpleNamespace(report=None)
        example.phase, example.purpose, example.approach_waits = "travel_support", "support", 0
        example.closing_sides, example.pull_side = (0,), 1
        example.hand_targets, example.opening = np.zeros((2, 3)), np.full(2, 0.016)
        example.grasp_custom = np.ones(2, dtype=bool)
        example.robot_state = SimpleNamespace(joint_q=SimpleNamespace(numpy=lambda: np.zeros(18)))
        example._tips = lambda: np.zeros((2, 3))
        example._descent_path_clear = lambda _: False
        calls = []

        def replan():
            calls.append("new grasp")
            example.approach_waits = 0

        example._approach_support = replan
        example._next_phase()
        self.assertEqual(calls, ["new grasp"])
        self.assertEqual(example.approach_waits, 1)

    def test_crossing_accounts_for_knot_side_grasp_offset(self):
        """Separated crossing indices can still put both grasps on adjacent material."""
        example = Example.__new__(Example)
        example.args = SimpleNamespace(pull_end="first")
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        crossings = [
            {"under": 26, "over": 30},
            {"under": 28, "over": 33},
            {"under": 33, "over": 26},
        ]
        with patch("cable_sim.examples.cable.example_dual_franka_untie.knot_crossings", return_value=crossings):
            self.assertEqual(example._pull_crossing(nodes[:-1], nodes[1:]), crossings[2])
        with patch("cable_sim.examples.cable.example_dual_franka_untie.knot_crossings", return_value=crossings[:2]):
            with self.assertRaisesRegex(AssertionError, "material separation"):
                example._pull_crossing(nodes[:-1], nodes[1:])

    def test_end_search_tries_next_material_location(self):
        """An isolated end pose may have an obstructed robot descent."""
        example = Example.__new__(Example)
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros(65), np.full(65, 0.5)))
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.args = SimpleNamespace(segments=64, fingertips="stock", closed_finger_position=0.0025)
        example.lengths_host, example.radius, example.table_top = np.full(64, 0.02), 0.003, 0.32
        example.grasp_indices, example.grasp_custom = np.array([0, 31]), np.ones(2, dtype=bool)
        example.grasp_fractions, example.grasp_offsets = np.full(2, 0.5), np.zeros((2, 3))
        example.grasp_axes = np.array([[0, 0, -1.0], [-1.0, 0, 0]])
        example.grasp_rotations = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1))
        calls = []

        def approach(purpose, sides, **kwargs):
            calls.append(int(example.grasp_indices[0]))
            self.assertEqual((purpose, sides, kwargs), ("spread", (0,), {"preserve_grasp": True}))
            if example.grasp_indices[0] == 0:
                raise AssertionError("obstructed descent")

        example._approach = approach
        example._approach_ends((0,))
        self.assertEqual(calls, [0, 0, 1])
        self.assertEqual(example.grasp_indices[1], 31)
        np.testing.assert_array_equal(example.grasp_axes[1], [-1, 0, 0])
        np.testing.assert_array_equal(example._geometry()[1], nodes[:-1])

    def test_settled_tail_replans_material_location(self):
        """Reselect a free tail while leaving the loaded other hand in place."""
        example = Example.__new__(Example)
        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.args = SimpleNamespace(report=None)
        example.phase, example.purpose, example.approach_waits = "travel_spread", "spread", 0
        example.closing_sides = (0,)
        example.hand_targets, example.opening = np.zeros((2, 3)), np.full(2, 0.016)
        example.robot_state = SimpleNamespace(joint_q=SimpleNamespace(numpy=lambda: np.zeros(18)))
        example._tips = lambda: np.zeros((2, 3))
        example._descent_path_clear = lambda _: False
        calls = []

        def replan(sides, **kwargs):
            calls.append((sides, kwargs))
            example.approach_waits = 0

        example._approach_ends = replan
        example._next_phase()
        self.assertEqual(calls, [((0,), {"purpose": "spread"})])
        self.assertEqual(example.approach_waits, 1)

    def test_fractional_grasp_arc_and_spread_budget(self):
        """An inward tail grasp cannot use the whole cable length as its spread budget."""
        example = Example.__new__(Example)
        example.lengths_host = np.array([1.0, 2.0, 3.0])
        example.grasp_indices, example.grasp_fractions = np.array([2, 0]), np.array([0.25, 0.75])
        self.assertEqual(example._grasp_arc_length(), 3.0)
        example.grasp_indices, example.grasp_fractions = np.array([1, 1]), np.array([0.25, 0.75])
        self.assertEqual(example._grasp_arc_length(), 1.0)

        nodes = np.column_stack((np.linspace(-0.5, 0.5, 65), np.zeros((65, 2))))
        example._geometry = lambda: ((nodes[:-1] + nodes[1:]) / 2, nodes[:-1], nodes[1:])
        example.args = SimpleNamespace(tighten_span=1.04, report=None)
        example.phase, example.table_top = "close_spread", 0.32
        example.spread_count, example.spread_attempts = 0, 0
        example.hand_targets = np.zeros((2, 3))
        example.lengths_host = np.full(64, 1.154 / 64)
        example.grasp_indices, example.grasp_fractions = np.array([54, 0]), np.array([0.25, 0.75])
        example._verify_extraction_grasp = lambda: None
        targets = []
        example._set_phase = lambda phase, duration, positions: targets.append(positions)
        example._next_phase()
        self.assertEqual(len(targets), 1)
        separation = np.linalg.norm(targets[0][0] - targets[0][1])
        self.assertAlmostEqual(separation, 0.95 * example._grasp_arc_length())
        self.assertLess(separation, 1.02)

    def test_lift_repositions_support_within_material_arc(self):
        """A reachable outward support target can replace an unreachable high one."""
        example = Example.__new__(Example)
        example.lengths_host, example.table_top = np.full(64, 0.02), 0.32
        example.hold_index, example.pull_index, example.hold_side = 18, 34, 1
        poses = np.zeros((64, 7))
        example.hand_targets = np.array([[-0.4, 0, 0.33], [0.2, 0, 0.33]])
        saved = example.hand_targets.copy()
        checked, actions = [], []

        def path(target):
            checked.append(target.copy())
            example.pull_rejection = "out of reach"
            return target[1, 0] >= 0.16

        example._pull_path_clear = path
        example._set_phase = lambda *args: actions.append(args)
        example._begin_lift(poses)
        self.assertEqual(len(checked), 3)
        self.assertEqual(actions[0][:2], ("lift_hold", 2.0))
        for target in checked:
            np.testing.assert_array_equal(target[0], saved[0])
            relative = target[1] - [0, 0, example.table_top + 0.10]
            self.assertAlmostEqual(np.linalg.norm(relative), 0.95 * 16 * 0.02)
        np.testing.assert_array_equal(example.hand_targets, saved)

    def test_long_loose_arc_does_not_force_unreachable_lift(self):
        """Keep arc length as a bound and accept a shorter collision-checked lift."""
        example = Example.__new__(Example)
        example.lengths_host, example.table_top = np.full(64, 0.02), 0.32
        example.hold_index, example.pull_index, example.hold_side = 61, 18, 0
        poses = np.zeros((64, 7))
        example.hand_targets = np.array([[-0.2, 0, 0.33], [0.2, 0, 0.33]])
        checked, actions = [], []

        def path(target):
            checked.append(target.copy())
            example.pull_rejection = "out of reach"
            return target[0, 2] < 0.7

        example._pull_path_clear = path
        example._set_phase = lambda *args: actions.append(args)
        example._begin_lift(poses)
        self.assertEqual(len(checked), 9)
        self.assertAlmostEqual(actions[0][2][0, 2], 0.62)
        for target in checked:
            np.testing.assert_array_equal(target[1], example.hand_targets[1])
            relative = target[0] - [0, 0, example.table_top + 0.10]
            self.assertLessEqual(np.linalg.norm(relative), 0.95 * 43 * 0.02 + 1e-12)

    def test_kinematic_closure_stops_before_overlap(self):
        """Prescribed jaws retain clearance and can stop at different positions."""
        with wp.ScopedDevice("cpu"):
            example = Example.__new__(Example)
            actual = np.zeros(18, dtype=np.float32)
            actual[[7, 8, 16, 17]] = [0.0045, 0.005, 0.0045, 0.0045]
            goal = actual.copy()
            goal[[7, 8, 16, 17]] = 0.0025
            robot = np.tile([0, 0, 0, 0, 0, 0, 1.0], (18, 1))
            for side, pair in enumerate(([7, 8], [16, 17])):
                robot[pair[0], :3] = [side, actual[pair[0]], 0]
                robot[pair[1], :3] = [side, -actual[pair[1]], 0]
                robot[pair[1], 3:] = [0, 0, 1, 0]
            example.robot_state = SimpleNamespace(
                joint_q=wp.array(actual, dtype=float), body_q=wp.array(robot, dtype=wp.transform)
            )
            example.joint_command = wp.array(goal, dtype=float)
            example.fingers = np.array([[7, 8], [16, 17]])
            example.pad_shapes = [0, 1, 2, 3]
            example.pad_offsets = wp.array(
                [wp.transform(wp.vec3(0, 0.00758, 0.04525), wp.quat_identity())] * 4, dtype=wp.transform
            )
            example.pad_scales = wp.array([[0.00875, 0.0076, 0.00925]] * 4, dtype=wp.vec3)
            example.model = SimpleNamespace(
                shape_margin=wp.zeros(5, dtype=float), shape_body=wp.array([7, 8, 16, 17, 18], dtype=int)
            )
            example.cable_begin, example.radius = 18, 0.003
            example.sdf_samples, example.sdf_smoothing = 16, 0.0001
            example.lengths_host = np.array([0.02])
            starts, ends = np.array([[-0.01, 0, 0.04525]]), np.array([[0.01, 0, 0.04525]])
            example._geometry = lambda: ((starts + ends) / 2, starts, ends)
            example.wrenches = wp.zeros(18, dtype=wp.spatial_vector)
            example.grip_forces = wp.array([3.0, 3.0], dtype=float)
            limited = example._kinematic_finger_goals()
            self.assertGreater(limited[7], goal[7])
            self.assertGreater(limited[8], goal[8])
            self.assertLess(limited[7], actual[7])
            self.assertNotEqual(limited[7], limited[8])
            self.assertGreater(limited[7] + limited[8] - 0.00004, 2 * example.radius)
            forces = np.zeros((18, 6), dtype=np.float32)
            forces[7, 0] = 4.0
            example.wrenches.assign(forces)
            self.assertEqual(example._kinematic_finger_goals()[7], actual[7])
            goal[7] = 0.016
            example.joint_command.assign(goal)
            self.assertEqual(example._kinematic_finger_goals()[7], goal[7])

    def test_finger_motion_stays_within_commanded_interval(self):
        """Opening and closing interpolate bounded positions with zero endpoint speed."""
        with wp.ScopedDevice("cpu"):
            start = wp.array(np.full(18, 0.0045), dtype=float)
            q, qd = wp.full(18, 0.99, dtype=float), wp.full(18, 9.0, dtype=float)
            counter = wp.zeros(1, dtype=int)
            fingers = np.arange(18) % 9 >= 7
            for target in (0.016, 0.003):
                goal = wp.array(np.full(18, target), dtype=float)
                for step in (0, 1, 20, 40, 79, 80, 100):
                    counter.assign([step])
                    wp.launch(
                        _sample_finger_frame,
                        18,
                        inputs=[start, goal, 1 / 30, 1 / 2400, counter],
                        outputs=[q, qd],
                    )
                    positions, velocities = q.numpy(), qd.numpy()
                    self.assertTrue(np.all(positions[fingers] >= min(0.0045, target) - 1e-8))
                    self.assertTrue(np.all(positions[fingers] <= max(0.0045, target) + 1e-8))
                    np.testing.assert_allclose(positions[~fingers], 0.99)
                    if step in (0, 80, 100):
                        np.testing.assert_allclose(velocities[fingers], 0, atol=1e-8)

    def test_pull_direction_does_not_swap_arms(self):
        """A left-side grasp can pull right while the right arm holds its strand."""
        poses = np.zeros((64, 7))
        poses[:, 0] = 0.6 - 0.02 * np.arange(64)
        poses[30, 0], poses[31, 0] = 0.03, 0.005
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=64, pull_end="last")
        example.grasp_indices = np.array([61, 2])
        example._approach = lambda purpose: None
        example._plan_loosen({"under": 34, "over": 30, "xy": [0.0, 0.0]}, poses)
        self.assertGreater(example.pull_direction[0], 0)
        self.assertEqual(example.hold_side, 1)
        self.assertEqual(example.pull_side, 0)
        self.assertGreater(poses[example.hold_index, 0], poses[example.pull_index, 0])

    def test_curl_is_not_a_knot(self):
        """An isolated tail curl cannot inflate the measured overhand core."""
        nodes = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
        self.assertEqual(len(diagram_crossings(nodes[:-1], nodes[1:])), 1)
        self.assertEqual(knot_crossings(nodes[:-1], nodes[1:]), [])
        for count in (48, 64, 96):
            points = franka_knot_points(count)
            self.assertEqual(len(knot_crossings(points[:-1], points[1:])), 3)

    def test_material_segment_grasp_distance(self):
        """A grasp near a segment end is still on that selected material."""
        starts = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
        ends = starts + np.array([0.02, 0, 0])
        tips = np.array([[0.019, 0, 0.006], [1.03, 0, 0.006]])
        result = segment_tip_distances(starts, ends, [0, 1], tips)
        np.testing.assert_allclose(result, [0.006, np.hypot(0.01, 0.006)])

    def test_spread_free_tails(self):
        """Robot clearance comes from longer tails without adding crossings."""
        for count in (48, 64, 96):
            points = franka_knot_points(count)
            self.assertEqual(len(diagram_crossings(points[:-1], points[1:])), 3)
            self.assertAlmostEqual(float(np.linalg.norm(points[0] - points[-1])), 0.36)
            self.assertGreater(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), 1.1)

    def test_parallel_projected_overlap(self):
        """Parallel stacked strands must fail the injective-projection check."""
        starts = np.array([[0, 0, 0], [1, 0, 0], [0.2, 0, 0.01]])
        ends = np.array([[1, 0, 0], [0.2, 0, 0.01], [0.8, 0, 0.01]])
        self.assertEqual(len(diagram_crossings(starts, ends)), 0)
        self.assertEqual(projection_clearance(starts, ends), 0.0)
        starts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        self.assertAlmostEqual(projection_clearance(starts, starts + np.array([1, 0, 0])), 1.0)

    def test_shared_anchor_crossing(self):
        """An elastic gap at a shared anchor must not hide a diagram crossing."""
        nodes = np.array([[-1, -1, 0], [0, 0, 0], [1, 1, 0], [-1, 1, 1], [0, 0, 1], [1, -1, 1]], dtype=float)
        directions = np.diff(nodes, axis=0)
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        starts, ends = nodes[:-1] + 0.001 * directions, nodes[1:] - 0.001 * directions
        self.assertEqual(len(diagram_crossings(starts, ends)), 0)
        continuous = centerline_edges(starts, ends)
        crossings = diagram_crossings(*continuous)
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0]["under"], 1)
        self.assertEqual(crossings[0]["over"], 4)

    def test_top_down_tangent_frame(self):
        """The pad long axis follows the strand and the fingers point down."""
        for tangent in ([1, 0, 0], [0, 1, 0], [1, 2, 0.3]):
            q = wp.quat(*hand_rotation(tangent))
            axis = np.array(tangent, dtype=float)
            axis[2] = 0
            axis /= np.linalg.norm(axis)
            np.testing.assert_allclose(wp.quat_rotate(q, wp.vec3(1, 0, 0)), axis, atol=1e-6)
            np.testing.assert_allclose(wp.quat_rotate(q, wp.vec3(0, 0, 1)), [0, 0, -1], atol=1e-6)


def test_continuous_sliding_and_crossing(test, device):
    """Certify close sliding while rejecting a hidden between-step crossing."""
    with wp.ScopedDevice(device):
        qx = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(1, 0, 0))
        qy = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(0, 1, 0))
        previous = wp.array([wp.transform(wp.vec3(0), qx), wp.transform(wp.vec3(0, 0.0062, 0), qx)], dtype=wp.transform)
        current = wp.array(
            [wp.transform(wp.vec3(0.01, 0, 0), qx), wp.transform(wp.vec3(-0.01, 0.0062, 0), qx)], dtype=wp.transform
        )
        lengths = wp.array([0.1, 0.1], dtype=float)
        pairs = wp.array([(0, 1)], dtype=wp.vec2i)
        gaps = wp.empty(1, dtype=float)
        minimum = wp.array([np.inf], dtype=float)
        failures = wp.zeros(1, dtype=int)
        wp.launch(
            _swept_check, 1, inputs=[previous, current, lengths, pairs, 0, 0.003], outputs=[gaps, minimum, failures]
        )
        test.assertEqual(int(failures.numpy()[0]), 0)
        test.assertGreater(float(gaps.numpy()[0]), 0)
        previous.assign(np.array([wp.transform(wp.vec3(0), qx), wp.transform(wp.vec3(0, 0, -0.02), qy)]))
        current.assign(np.array([wp.transform(wp.vec3(0), qx), wp.transform(wp.vec3(0, 0, 0.02), qy)]))
        wp.launch(
            _swept_check, 1, inputs=[previous, current, lengths, pairs, 0, 0.003], outputs=[gaps, minimum, failures]
        )
        test.assertGreater(float(gaps.numpy()[0]), 0)
        test.assertEqual(int(failures.numpy()[0]), 1)


def test_inter_gripper_pad_overlap(test, device):
    """Reject intersecting pads from different hands even if rope remains separated."""
    with wp.ScopedDevice(device):
        poses = wp.array(
            [wp.transform(wp.vec3(x, 0, 0), wp.quat_identity()) for x in (0, 0.03, 0.2, 0.23)], dtype=wp.transform
        )
        fingers = wp.array([0, 1, 2, 3], dtype=int)
        offsets = wp.array([wp.transform_identity()] * 4, dtype=wp.transform)
        scales = wp.array([wp.vec3(0.01, 0.02, 0.03)] * 4, dtype=wp.vec3)
        minimum = wp.array([np.inf, np.inf, np.inf], dtype=float)
        wp.launch(_pad_pair_clearance, 4, inputs=[poses, fingers, offsets, scales], outputs=[minimum])
        test.assertGreater(float(minimum.numpy()[2]), 0)
        array = poses.numpy()
        array[2] = array[0]
        poses.assign(array)
        wp.launch(_pad_pair_clearance, 4, inputs=[poses, fingers, offsets, scales], outputs=[minimum])
        test.assertLess(float(minimum.numpy()[2]), 0)


def test_pad_floor_clearance(test, device):
    """A separated rope does not excuse a finger pad penetrating the table."""
    with wp.ScopedDevice(device):
        robot = wp.array([wp.transform(wp.vec3(i, 0, 0.05), wp.quat_identity()) for i in range(4)], dtype=wp.transform)
        cable = wp.array([wp.transform(wp.vec3(0, 1, 0.2), wp.quat_identity())], dtype=wp.transform)
        fingers = wp.array([0, 1, 2, 3], dtype=int)
        offsets = wp.array([wp.transform_identity()] * 4, dtype=wp.transform)
        scales = wp.array([wp.vec3(0.01, 0.02, 0.03)] * 4, dtype=wp.vec3)
        lengths = wp.array([0.01], dtype=float)
        minimum = wp.array([np.inf] * 4, dtype=float)
        inputs = [robot, cable, fingers, offsets, scales, lengths, 0, 0.003, 0.0]
        wp.launch(_tool_clearances, (1, 4), inputs=inputs, outputs=[minimum])
        test.assertAlmostEqual(float(minimum.numpy()[3]), 0.02, places=6)
        poses = robot.numpy()
        poses[0, 2] = 0.02
        robot.assign(poses)
        wp.launch(_tool_clearances, (1, 4), inputs=inputs, outputs=[minimum])
        test.assertGreater(float(minimum.numpy()[1]), 0)
        test.assertLess(float(minimum.numpy()[3]), 0)


def test_robot_contact_gap(test, device):
    """Speculative contacts with positive distance must not count as overlaps."""
    with wp.ScopedDevice(device):
        count = wp.array([1], dtype=int)
        a, b = wp.array([0], dtype=int), wp.array([1], dtype=int)
        point = wp.array([wp.vec3(0.0)], dtype=wp.vec3)
        normal = wp.array([wp.vec3(0, 0, 1)], dtype=wp.vec3)
        ma, mb = wp.array([0.01], dtype=float), wp.array([0.02], dtype=float)
        bodies = wp.array([0, 1], dtype=int)
        poses = wp.array(
            [wp.transform_identity(), wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity())], dtype=wp.transform
        )
        minimum = wp.array([np.inf], dtype=float)
        inputs = [count, a, b, point, point, normal, ma, mb, bodies, poses]
        wp.launch(_robot_contact_gap, 1, inputs=inputs, outputs=[minimum])
        test.assertAlmostEqual(float(minimum.numpy()[0]), 0.02, places=6)
        poses.assign([wp.transform_identity()] * 2)
        count.zero_()
        wp.launch(_robot_contact_gap, 1, inputs=inputs, outputs=[minimum])
        test.assertAlmostEqual(float(minimum.numpy()[0]), 0.02, places=6)
        count.fill_(1)
        wp.launch(_robot_contact_gap, 1, inputs=inputs, outputs=[minimum])
        test.assertAlmostEqual(float(minimum.numpy()[0]), -0.03, places=6)


def test_dynamic_rope_and_ik_commands(test, device):
    """IK moves joint commands; all rope segments remain dynamic and unattached."""
    args = Example.create_parser().parse_args(
        ["--segments", "48", "--iterations", "4", "--substeps", "20", "--coupling-iterations", "2", "--no-graph"]
    )
    with wp.ScopedDevice(device):
        with redirect_stdout(StringIO()):
            example = Example(ViewerNull(), args)
        before = example.state_0.body_q.numpy().copy()
        flags = example.model.body_flags.numpy()[example.cable_begin :]
        test.assertTrue(np.all((flags & int(newton.BodyFlags.KINEMATIC)) == 0))
        test.assertEqual(len(example.pad_shapes), 4)
        np.testing.assert_allclose(example._tips(), example.hand_targets, atol=1e-4)
        saved_command, saved_ik = example.joint_command.numpy(), example.ik_q.numpy()
        test.assertTrue(example._pull_pose_clear(example.hand_targets))
        unreachable = example.hand_targets.copy()
        unreachable[0, 0] = 5
        test.assertFalse(example._pull_pose_clear(unreachable))
        np.testing.assert_array_equal(example.joint_command.numpy(), saved_command)
        np.testing.assert_array_equal(example.ik_q.numpy(), saved_ik)
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), before)
        example.hand_targets[:, 2] += 0.01
        example._solve_ik()
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), before)
        q = example.robot_control.joint_target_q.numpy()
        test.assertTrue(np.all(np.isfinite(q)))
        test.assertEqual(example.model.joint_count, args.segments - 1)


def test_contact_capacity_equivalence(test, device):
    """Unused neighbor slots do not change floor contact or articulated states."""
    with wp.ScopedDevice(device):
        results = []
        for capacity in (53, 16):
            args = Example.create_parser().parse_args(
                [
                    "--segments",
                    "48",
                    "--iterations",
                    "4",
                    "--coupling-iterations",
                    "2",
                    "--contact-capacity",
                    str(capacity),
                    "--no-graph",
                ]
            )
            with redirect_stdout(StringIO()):
                example = Example(ViewerNull(), args)
                poses = example.state_0.body_q.numpy()
                poses[example.cable_begin :, 2] -= 0.0055
                example.state_0.body_q.assign(poses)
                contact_output = example.model.state()
                forces = wp.zeros_like(example.wrenches)
                example.solver.step(
                    example.state_0,
                    contact_output,
                    None,
                    None,
                    1e-5,
                    kinematic_targets=example.state_0.body_q,
                    cosserat_contact_wrenches=forces,
                )
                example._substep()
                example.solver.check_cosserat_status()
            results.append(
                tuple(
                    array.numpy()
                    for array in (
                        contact_output.body_q,
                        contact_output.body_qd,
                        example.state_0.body_q,
                        example.state_0.body_qd,
                        example.robot_state.joint_q,
                        example.robot_state.joint_qd,
                        forces,
                    )
                )
            )
        test.assertGreater(float(np.linalg.norm(results[0][-1][:, :3])), 0.0)
        for a, b in zip(*results, strict=True):
            np.testing.assert_array_equal(a, b)


def test_free_frame_and_replay(test, device, arm_mode="dynamic"):
    """A zero-reaction shortcut is exact; rejected trials restore friction and poses."""
    args = Example.create_parser().parse_args(["--segments", "48", "--iterations", "4", "--arm-mode", arm_mode])
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        example = Example(ViewerNull(), args)
        args.substeps = 2  # Keep the constructed 1/2400 s step, shorten this batch.
        if arm_mode == "kinematic":
            command = example.joint_command.numpy()
            command[np.arange(18) % 9 < 7] += 0.001
            example.joint_command.assign(command)
        poses = example.state_0.body_q.numpy()
        poses[example.cable_begin :, 2] -= 0.0055
        example.state_0.body_q.assign(poses)
        saved = example.coupling.snapshot(example.robot_state, example.state_0)
        metrics = [wp.clone(a) for a in example._metric_arrays()]

        def restore():
            example._copy_state((example.robot_state, example.state_0), saved)
            for dst, src in zip(example._metric_arrays(), metrics, strict=True):
                wp.copy(dst, src)

        def values():
            arrays = example.coupling.arrays(example.robot_state, example.state_0)
            cursors = (example.arm_counter,) if arm_mode == "kinematic" else ()
            return [a.numpy() for a in (*arrays, example.state_0.vbd.cosserat_friction_partners, *cursors)]

        fast = example.free_graph
        example.free_graph = None
        example._advance_physics()
        reference = values()
        restore()
        example.free_graph = fast
        example._advance_physics()
        test.assertEqual(example.free_frames, 1)
        for a, b in zip(values(), reference, strict=True):
            np.testing.assert_array_equal(a, b)
        restore()
        # Force a trial rejection after actual physics, so restoring an empty
        # or stale snapshot would change the second full replay.
        with wp.ScopedCapture() as capture:
            example._substep()
            example.frame_mismatch.fill_(1)
        example.free_graph = capture.graph
        example._advance_physics()
        test.assertEqual(example.replayed_frames, 1)
        for a, b in zip(values(), reference, strict=True):
            np.testing.assert_array_equal(a, b)


def test_kinematic_frame_and_replay(test, device):
    """Restore the prescribed-motion cursor when a captured free trial is rejected."""
    test_free_frame_and_replay(test, device, arm_mode="kinematic")


def test_arm_interpolation(test, device):
    """Prescribe arms continuously, leave fingers untouched, and differentiate a sample."""
    with wp.ScopedDevice(device):
        start = wp.zeros(18, dtype=float)
        velocity = wp.full(18, 0.1, dtype=float)
        goal = wp.full(18, 0.02, dtype=float, requires_grad=True)
        actual = wp.full(18, 0.004, dtype=float)
        actual_velocity = wp.full(18, -0.003, dtype=float)
        lower, upper = wp.full(18, -1.0, dtype=float), wp.full(18, 1.0, dtype=float)
        counter = wp.array([40], dtype=int)
        q, qd, accel = [wp.zeros(18, dtype=float, requires_grad=True) for _ in range(3)]
        inputs = [start, velocity, goal, actual, actual_velocity, lower, upper, 1 / 2400, 1 / 30, counter]
        before = actual.numpy().copy()
        with wp.Tape() as tape:
            wp.launch(_sample_arm_frame, 18, inputs=inputs, outputs=[q, qd, accel])
        tape.backward(grads={q: wp.ones_like(q)})
        arms = np.arange(18) % 9 < 7
        np.testing.assert_allclose(goal.grad.numpy()[arms], 0.375, atol=1e-7)
        np.testing.assert_array_equal(goal.grad.numpy()[~arms], 0)
        np.testing.assert_allclose(q.numpy()[arms], 0.02 * 0.375 + (1 / 30) * 0.1 * 0.125, atol=1e-8)
        np.testing.assert_array_equal(q.numpy()[~arms], before[~arms])
        np.testing.assert_array_equal(actual.numpy(), before)
        np.testing.assert_array_equal(counter.numpy(), [40])
        counter.fill_(80)
        wp.launch(_sample_arm_frame, 18, inputs=inputs, outputs=[q, qd, accel])
        np.testing.assert_array_equal(q.numpy()[arms], goal.numpy()[arms])
        np.testing.assert_allclose(qd.numpy()[arms], 0.6, atol=1e-6)
        # The next frame starts with the previous endpoint velocity.
        counter.zero_()
        wp.copy(start, q)
        wp.copy(velocity, qd)
        wp.launch(_sample_arm_frame, 18, inputs=inputs, outputs=[q, qd, accel])
        np.testing.assert_allclose(qd.numpy()[arms], 0.6, atol=1e-6)
        upper.fill_(0.01)
        counter.fill_(80)
        wp.launch(_sample_arm_frame, 18, inputs=inputs, outputs=[q, qd, accel])
        np.testing.assert_allclose(q.numpy()[arms], 0.01, atol=1e-8)
        np.testing.assert_array_equal(qd.numpy()[arms], 0)
        np.testing.assert_array_equal(accel.numpy()[arms], 0)


def test_kinematic_arms_dynamic_fingers(test, device):
    """Keep prescribed arm joints fixed under load while integrating the four fingers."""
    args = Example.create_parser().parse_args(
        ["--segments", "48", "--iterations", "4", "--arm-mode", "kinematic", "--no-graph"]
    )
    with wp.ScopedDevice(device), redirect_stdout(StringIO()), tempfile.TemporaryDirectory() as directory:
        example = Example(ViewerNull(), args)
        test.assertEqual(args.coupling_iterations, 4)
        fingers = example.fingers.flatten()
        arms = np.arange(18) % 9 < 7
        flags = example.robot_model.body_flags.numpy()
        test.assertTrue(np.all(flags[arms] & int(newton.BodyFlags.KINEMATIC)))
        test.assertTrue(np.all((flags[fingers] & int(newton.BodyFlags.KINEMATIC)) == 0))
        test.assertTrue(np.all(example.robot_model.body_mass.numpy()[fingers] > 0))
        before = example.robot_state.joint_q.numpy().copy()
        goal = before.copy()
        goal[arms] += 0.001
        example.joint_command.assign(goal)
        example._begin_arm_frame()
        example._prescribe_arm()
        expected = example.robot_prescribed.joint_q.numpy().copy()
        # Finger target equals measured opening: isolate the applied load.
        example.robot_control.joint_target_q.assign(before)
        force = example.robot_control.joint_f.numpy()
        force[arms] = 1000.0
        force[fingers] += 10.0
        example.robot_control.joint_f.assign(force)
        result = example.robot_model.state(requires_grad=True)
        example.robot_solver.step(example.robot_prescribed, result, example.robot_control, None, example.dt)
        np.testing.assert_array_equal(result.joint_q.numpy()[arms], expected[arms])
        test.assertTrue(np.all(result.joint_q.numpy()[fingers] > before[fingers]))
        # With zero initial finger speed, each leaf has scalar generalized
        # inertia (body mass + slider armature). Parent speeds here are tiny;
        # their quadratic velocity bias is below this comparison's tolerance.
        effective_mass = (
            example.robot_model.body_mass.numpy()[fingers] + example.robot_model.joint_armature.numpy()[fingers]
        )
        np.testing.assert_allclose(
            result.joint_qd.numpy()[fingers], force[fingers] * example.dt / effective_mass, rtol=1e-4, atol=1e-6
        )
        np.testing.assert_array_equal(example.robot_state.joint_q.numpy(), before)
        # Check accelerating-mount force against an independent COM directional
        # finite difference, including the mirrored finger on each arm.
        accelerations = np.linspace(-2.0, 3.0, 18).astype(np.float32)
        accelerations[~arms] = 0
        direction = wp.array(accelerations, dtype=float)
        newton.eval_fk(example.robot_model, example.robot_state.joint_q, direction, example.arm_accel_state)
        wp.launch(
            _finger_mount_force,
            18,
            inputs=[
                example.arm_accel_state.body_q,
                example.arm_accel_state.body_qd,
                example.robot_model.body_mass,
                example.robot_model.joint_child,
            ],
            outputs=[example.robot_control.joint_f],
        )
        positions = []
        for sign in (-1, 1):
            sample = example.robot_model.state()
            newton.eval_fk(
                example.robot_model,
                wp.array(before + sign * 1e-3 * accelerations, dtype=float),
                example.robot_model.joint_qd,
                sample,
            )
            poses = sample.body_q.numpy()
            positions.append(
                np.array(
                    [
                        wp.transform_point(wp.transform(*p), wp.vec3(c))
                        for p, c in zip(poses, example.robot_model.body_com.numpy(), strict=True)
                    ]
                )
            )
        jacobian_accel = (positions[1] - positions[0]) / 0.002
        poses = example.arm_accel_state.body_q.numpy()
        expected_force = np.array(
            [
                -example.robot_model.body_mass.numpy()[b]
                * np.dot(wp.quat_rotate(wp.quat(*poses[b, 3:]), wp.vec3(0, 1, 0)), jacobian_accel[b])
                for b in fingers
            ]
        )
        np.testing.assert_allclose(example.robot_control.joint_f.numpy()[fingers], expected_force, atol=3e-6, rtol=1e-3)
        # Completed-frame checkpoints retain the mode and allow an explicit
        # dynamics change without altering cable, finger, or friction state.
        path = Path(directory) / "kinematic.checkpoint.npz"
        example._save_checkpoint(path)
        with np.load(path) as data:
            metadata = json.loads(str(data["metadata"]))
            test.assertEqual(metadata["arm_mode"], "kinematic")
            test.assertEqual(metadata["angular_strain"], "swing-twist-v1")
        common = ["--segments", "48", "--iterations", "4", "--no-graph", "--resume", str(path)]
        resumed = Example(ViewerNull(), Example.create_parser().parse_args(common))
        test.assertEqual(resumed.args.arm_mode, "kinematic")
        dynamic = Example(ViewerNull(), Example.create_parser().parse_args([*common, "--arm-mode", "dynamic"]))
        test.assertEqual(dynamic.args.coupling_iterations, 4)
        for array, restored in zip(example._checkpoint_arrays(), dynamic._checkpoint_arrays(), strict=True):
            # IK input and cumulative clearance diagnostics can be updated by
            # resume preflight; the physical/contact history must remain exact.
            if any(array is skip for skip in (example.ik_q, example.minimum, example.tool_minimum, example.robot_gap)):
                continue
            np.testing.assert_array_equal(array.numpy(), restored.numpy())


def test_independent_grip_forces(test, device):
    """Apply distinct per-hand spring limits and update captured graph inputs."""
    with wp.ScopedDevice(device):
        example = Example.__new__(Example)
        example.args = SimpleNamespace(grip_force=3.0, support_grip_force=3.0, pull_grip_force=1.0)
        example.hold_side, example.pull_side, example.phase = 0, 1, "close_pull"
        example.grip_forces = wp.zeros(2, dtype=float)
        example._update_grip_forces()
        desired = wp.array(np.r_[np.zeros(7), [0.0, 0.0], np.zeros(7), [0.0, 0.0]], dtype=float)
        actual = wp.full(18, 0.01, dtype=float)
        stiffness = wp.full(18, 3000.0, dtype=float)
        output = wp.zeros(18, dtype=float)

        def launch():
            wp.launch(_limited_commands, 18, inputs=[desired, actual, stiffness, example.grip_forces], outputs=[output])

        launch()
        np.testing.assert_allclose(output.numpy()[[7, 8, 16, 17]], [0.009, 0.009, 0.01 - 1 / 3000, 0.01 - 1 / 3000])
        graph = None
        if device.is_cuda:
            with wp.ScopedCapture() as capture:
                launch()
            graph = capture.graph
        example.hold_side, example.pull_side = 1, 0
        example._update_grip_forces()
        launch() if graph is None else wp.capture_launch(graph)
        np.testing.assert_allclose(output.numpy()[[7, 8, 16, 17]], [0.01 - 1 / 3000, 0.01 - 1 / 3000, 0.009, 0.009])
        example.phase = "close_spread"
        example._update_grip_forces()
        np.testing.assert_array_equal(example.grip_forces.numpy(), [3, 3])


def test_all_kinematic_robot(test, device):
    """Use prescribed FK and one cable solve; retain dynamic rope and checkpoint state."""
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        args = Example.create_parser().parse_args(
            ["--segments", "48", "--iterations", "4", "--finger-mode", "kinematic", "--no-pretension"]
        )
        example = Example(ViewerNull(), args)
        test.assertEqual(args.arm_mode, "kinematic")
        test.assertTrue(np.all(example.robot_model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)))
        test.assertTrue(np.all(example.model.body_flags.numpy()[example.cable_begin :] & int(newton.BodyFlags.DYNAMIC)))
        goal = example.robot_state.joint_q.numpy() + 0.0002
        goal = np.clip(
            goal, example.robot_model.joint_limit_lower.numpy(), example.robot_model.joint_limit_upper.numpy()
        )
        example.joint_command.assign(goal)
        initial_cable = example.state_0.body_q.numpy()[example.cable_begin :].copy()
        example.robot_state.body_f.fill_(wp.spatial_vector(1000, 0, 0, 0, 0, 1000))
        with patch.object(
            example.robot_solver, "step", side_effect=AssertionError("Prescribed robot must skip Featherstone")
        ):
            example._advance_physics()
        np.testing.assert_allclose(example.robot_state.joint_q.numpy(), goal, atol=2e-6)
        np.testing.assert_allclose(example.robot_state.body_q.numpy(), example.state_0.body_q.numpy()[:18], atol=2e-6)
        test.assertGreater(np.max(np.abs(example.state_0.body_q.numpy()[example.cable_begin :] - initial_cable)), 1e-6)
        test.assertIsNone(example.free_graph)

        saved = example.coupling.snapshot(example.robot_state, example.state_0)
        example._begin_arm_frame()
        robot_input = example._prescribe_arm()
        _, reference, reactions, _, _ = example.coupling.step(
            robot_input, example.state_0, example.robot_control, example.dt
        )
        example._copy_state((example.robot_state, example.state_0), saved)
        example.arm_counter.zero_()
        with patch.object(
            example.robot_solver, "step", side_effect=AssertionError("Prescribed robot must skip Featherstone")
        ):
            example._substep()
        # Featherstone normalizes FK rotations along its recursion. The direct
        # FK route can differ by one float32 rounding unit on prescribed bodies.
        np.testing.assert_allclose(
            example.state_0.body_q.numpy()[:18], reference.body_q.numpy()[:18], atol=2e-7, rtol=0
        )
        np.testing.assert_allclose(
            example.state_0.body_qd.numpy()[:18], reference.body_qd.numpy()[:18], atol=5e-4, rtol=0
        )
        np.testing.assert_array_equal(example.state_0.body_q.numpy()[18:], reference.body_q.numpy()[18:])
        np.testing.assert_array_equal(example.state_0.body_qd.numpy()[18:], reference.body_qd.numpy()[18:])
        np.testing.assert_array_equal(example.wrenches.numpy(), reactions.numpy())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kinematic.npz"
            example.lift_held_sides = (0,)
            example._save_checkpoint(path)
            before = example.state_0.body_q.numpy().copy()
            resumed = Example(
                ViewerNull(),
                Example.create_parser().parse_args(["--segments", "48", "--iterations", "4", "--resume", str(path)]),
            )
            test.assertEqual(resumed.args.finger_mode, "kinematic")
            test.assertFalse(resumed.args.pretension)
            test.assertFalse(resumed.loose_verified)
            test.assertEqual(resumed.lift_held_sides, (0,))
            np.testing.assert_array_equal(resumed.state_0.body_q.numpy(), before)
            resumed._save_checkpoint(Path(directory) / "resaved.npz")


def test_slender_model_geometry(test, device):
    """Match physical fingertip bodies, contact shapes, added inertia and saved hardware."""
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        args = Example.create_parser().parse_args(["--segments", "48", "--iterations", "4", "--fingertips", "slender"])
        example = Example(ViewerNull(), args)
        test.assertEqual(example.contact_begin, 12)
        test.assertEqual(example.model.body_count, 18 + 48)
        np.testing.assert_allclose(example.pad_scales.numpy(), np.tile([0.003, 0.0015, 0.006], (4, 1)))
        np.testing.assert_allclose(example.pad_offsets.numpy()[:, 2], fingertip_geometry("slender")[0])
        test.assertTrue(np.all(example.robot_model.body_mass.numpy()[example.fingers] > 0.0291))
        robot_labels = example.robot_model.shape_label
        combined_labels = example.model.shape_label
        for i in example.pad_shapes:
            robot_shape = robot_labels.index(combined_labels[i])
            np.testing.assert_array_equal(
                example.model.shape_transform.numpy()[i], example.robot_model.shape_transform.numpy()[robot_shape]
            )
            np.testing.assert_array_equal(
                example.model.shape_scale.numpy()[i], example.robot_model.shape_scale.numpy()[robot_shape]
            )
        before = example.state_0.body_q.numpy().copy()
        closed = example.robot_state.joint_q.numpy()
        closed[[7, 8, 16, 17]] = 0.0045
        collision_state = example.robot_model.state()
        newton.eval_fk(
            example.robot_model, wp.array(closed, dtype=float), example.robot_model.joint_qd, collision_state
        )
        example._check_robot(collision_state, wp.array([np.inf, np.inf], dtype=float))
        contacts = example.robot_contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        shape_bodies = example.robot_model.shape_body.numpy()
        bodies_a = shape_bodies[contacts.rigid_contact_shape0.numpy()[:count]]
        bodies_b = shape_bodies[contacts.rigid_contact_shape1.numpy()[:count]]
        both_dynamic = (bodies_a >= 0) & (bodies_b >= 0)
        test.assertTrue(
            np.all(bodies_a[both_dynamic] // 9 != bodies_b[both_dynamic] // 9),
            "New fingertips must inherit the disabled arm self-collision setting.",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slender.npz"
            example._save_checkpoint(path)
            example._load_checkpoint(path)
            np.testing.assert_array_equal(example.state_0.body_q.numpy(), before)
            with np.load(path) as data:
                test.assertEqual(json.loads(str(data["metadata"]))["fingertips"], "slender")


def test_active_grasp_materials(test, device):
    """Read active history on movable capsule rows, rather than static pad rows."""
    with wp.ScopedDevice(device):
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=5)
        partners = np.full((10, 3), -1, dtype=np.int32)
        normal = np.zeros((10, 3, 3), dtype=np.float32)
        for row, pad, weight in ((4, 0, 1.0), (6, 1, 0.01), (8, 1, 1.0), (9, 3, 1.0)):
            partners[row, 0], normal[row, 0, 0] = pad, weight
        example.state_0 = SimpleNamespace(
            vbd=SimpleNamespace(
                cosserat_friction_partners=wp.array(partners.ravel(), dtype=int),
                cosserat_friction_normal=wp.array(normal.reshape(-1, 3), dtype=wp.vec3),
            )
        )
        test.assertEqual(example._finger_contact_segments(), [[[0], [4]], [[], []]])

        # A knot strand can touch a pad edge without entering the pinch. Pair
        # normals are stored in the pad body's local frame, directed toward it.
        example.fingers = np.array([[0, 1], [2, 3]])
        example.pad_offsets = wp.array(
            [wp.transform(wp.vec3(0, 0, 0.04525), wp.quat_identity())] * 4, dtype=wp.transform
        )
        example.state_0.body_q = wp.array(
            [
                wp.transform(wp.vec3(x, y, 0), wp.quat_identity())
                for x, y in ((0, -0.01), (0, 0.01), (1, -0.01), (1, 0.01))
            ],
            dtype=wp.transform,
        )
        partners.fill(-1)
        normal.fill(0)
        partners[7, :2], normal[7, 0], normal[7, 1] = (2, 3), (0, -1, 0), (0, 1, 0)
        partners[4, 0], normal[4, 0] = 3, (1, 0, 0)

        def assign():
            example.state_0.vbd.cosserat_friction_partners.assign(partners.ravel())
            example.state_0.vbd.cosserat_friction_normal.assign(normal.reshape(-1, 3))

        assign()
        test.assertEqual(example._finger_contact_segments(), [[[], []], [[3], [0, 3]]])
        test.assertEqual(example._finger_contact_segments(inner_only=True), [[[], []], [[3], [3]]])
        normal[4, 0] = (0, 1, 0)  # A second branch on an inward face is rejected.
        assign()
        test.assertEqual(example._finger_contact_segments(inner_only=True), [[[], []], [[3], [0, 3]]])
        normal[4, 0] = (0, -1, 0)  # The outward face does not form the pinch.
        normal[7, 0] = (1, 0, 0)  # Losing one selected pinch face remains visible.
        assign()
        test.assertEqual(example._finger_contact_segments(inner_only=True), [[[], []], [[], [3]]])


def test_accessory_material_contacts(test, device):
    """Reject a foreign backing-pad contact even when both terminal pads pinch correctly."""
    with wp.ScopedDevice(device):
        example = Example.__new__(Example)
        example.args, example.contact_begin = SimpleNamespace(segments=5), 12
        example.accessory_sides = [0, 0, 1, 1, 0, 0, 1, 1]
        example.grasp_indices = np.array([0, 3])
        partners = np.full((18, 2), -1, dtype=np.int32)
        normal = np.zeros((18, 2, 3), dtype=np.float32)
        example.state_0 = SimpleNamespace(
            vbd=SimpleNamespace(
                cosserat_friction_partners=wp.array(partners.ravel(), dtype=int),
                cosserat_friction_normal=wp.array(normal.reshape(-1, 3), dtype=wp.vec3),
            )
        )
        example._finger_contact_segments = lambda **kwargs: [[[0], [0]], [[3], [3]]]
        partners[15, 0], normal[15, 0] = 10, [1, 0, 0]
        example.state_0.vbd.cosserat_friction_partners.assign(partners.ravel())
        example.state_0.vbd.cosserat_friction_normal.assign(normal.reshape(-1, 3))
        test.assertEqual(example._accessory_contact_segments(), [[], [3]])
        example._verify_extraction_grasp()
        partners[12, 0], normal[12, 0] = 10, [1, 0, 0]
        example.state_0.vbd.cosserat_friction_partners.assign(partners.ravel())
        example.state_0.vbd.cosserat_friction_normal.assign(normal.reshape(-1, 3))
        with test.assertRaisesRegex(AssertionError, "unrelated strand"):
            example._verify_extraction_grasp()


def test_open_pad_rope_obstruction(test, device):
    """Reject a strand under an open free pad; ignore intentional held contact."""
    with wp.ScopedDevice(device):
        example = Example.__new__(Example)
        example.args = SimpleNamespace(segments=1)
        example.closing_sides = (0,)
        example.cable_begin, example.radius, example.table_top = 0, 0.003, -0.1
        example.finger_indices = wp.array([0, 1, 2, 3], dtype=int)
        example.pad_offsets = wp.array([wp.transform_identity()] * 4, dtype=wp.transform)
        example.pad_scales = wp.array([wp.vec3(0.005)] * 4, dtype=wp.vec3)
        example.lengths = wp.array([0.02], dtype=float)
        robot = SimpleNamespace(
            body_q=wp.array(
                [wp.transform(wp.vec3(x, y, 0), wp.quat_identity()) for x, y in ((0, 0), (0, 0.04), (1, 0), (1, 0.04))],
                dtype=wp.transform,
            )
        )
        example.state_0 = SimpleNamespace(
            body_q=wp.array([wp.transform(wp.vec3(1, 0, 0), wp.quat_identity())], dtype=wp.transform)
        )
        test.assertTrue(example._open_pads_clear(robot))
        example.state_0.body_q.assign([wp.transform_identity()])
        poses = example.state_0.body_q.numpy().copy()
        test.assertFalse(example._open_pads_clear(robot))
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), poses)


def test_regrasp_ik_seeds(test, device):
    """Reach a central grasp from a bad IK basin without changing rope poses."""
    args = Example.create_parser().parse_args(
        ["--segments", "48", "--iterations", "4", "--coupling-iterations", "2", "--no-graph"]
    )
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        example = Example(ViewerNull(), args)
        initial = example.state_0.body_q.numpy().copy()
        bad = example.joint_command.numpy()
        bad[:7] = [-2.7437, -1.7837, 0.45425743, -2.0959008, 0.93413687, 0.5445, 3.0159]
        example.joint_command.assign(bad)
        example.closing_sides = (0, 1)
        example.purpose = "loosen"
        target = np.array([[0.01221196, -0.522636, 0.35021199], [0.36703655, -0.4993574, 0.33199282]])
        target[:, 2] += 0.06  # Wrist posture changes happen above the tabletop.
        rotation = np.array([[0.54405415, 0.83905011, 0, 0], [0.19849797, 0.98010141, 0, 0]])
        # This is a kinematic fixture, independent of the initialized rope.
        example._grasp_target = lambda _poses, side: target[side] - np.array([0, 0, 0.06])
        example._open_pads_clear = lambda _state: True
        example._set_phase("approach_loosen", np.float32(10), target, 0.04, rotation)
        example._plan_joint_approach()
        state = example.robot_model.state()
        newton.eval_fk(
            example.robot_model, wp.array(example.approach_q_to, dtype=float), example.robot_model.joint_qd, state
        )
        np.testing.assert_allclose(example._tips(state.body_q.numpy()), target, atol=0.002)
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), initial)
        np.testing.assert_array_equal(example.joint_command.numpy(), bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "approach.checkpoint.npz"
            example._save_checkpoint(path)
            with np.load(path) as checkpoint:
                metadata = json.loads(str(checkpoint["metadata"]))
                test.assertEqual(metadata["phase_duration"], 10.0)
                test.assertEqual(metadata["pull_end"], "last")

        # The open hand can be clear even though closing would collect a
        # second branch. Check the actual URDF pads through hypothetical FK.
        example.robot_state.joint_q.assign(example.approach_q_to)
        example.closing_sides, example.grasp_indices = (0,), np.array([1, 17])
        closed = example.robot_state.joint_q.numpy()
        closed[7:9] = args.closed_finger_position
        newton.eval_fk(example.robot_model, wp.array(closed, dtype=float), example.robot_model.joint_qd, state)
        pads = [
            wp.transform_multiply(
                wp.transform(*state.body_q.numpy()[body]), wp.transform(*example.pad_offsets.numpy()[j])
            )
            for j, body in enumerate(example.fingers[0])
        ]
        center = np.mean([np.asarray(wp.transform_get_translation(pad)) for pad in pads], axis=0)
        tangent = np.asarray(wp.quat_rotate(wp.transform_get_rotation(pads[0]), wp.vec3(1, 0, 0)))
        starts = np.tile(center + np.array([10, 0, 0]), (args.segments, 1))
        starts[1] = center - 0.01 * tangent
        ends = starts + 0.02 * tangent
        example.lengths_host = np.full(args.segments, 0.02)
        example._geometry = lambda: ((starts + ends) / 2, starts, ends)
        before = example.robot_state.joint_q.numpy().copy()
        test.assertTrue(example._closed_grasp_clear())
        starts[4] = np.asarray(wp.transform_get_translation(pads[0])) - 0.01 * tangent
        ends[4] = starts[4] + 0.02 * tangent
        test.assertFalse(example._closed_grasp_clear())
        np.testing.assert_array_equal(example.robot_state.joint_q.numpy(), before)


def test_joint_approach_rope_sweep(test, device):
    """Clear start/end pads can sweep a strand midway through joint travel."""
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        args = Example.create_parser().parse_args(
            ["--segments", "48", "--iterations", "4", "--finger-mode", "kinematic", "--no-graph"]
        )
        example = Example(ViewerNull(), args)
        example.closing_sides = (0,)
        start = example.robot_state.joint_q.numpy()
        end = start.copy()
        end[0] += 0.4
        state = example.robot_model.state()
        newton.eval_fk(
            example.robot_model, wp.array((start + end) / 2, dtype=float), example.robot_model.joint_qd, state
        )
        pad = wp.transform(*state.body_q.numpy()[example.fingers[0, 0]]) * wp.transform(*example.pad_offsets.numpy()[0])
        rope = example.state_0.body_q.numpy()
        rope[example.cable_begin, :3] = np.asarray(wp.transform_get_translation(pad))
        example.state_0.body_q.assign(rope)
        test.assertFalse(example._open_pads_clear(state))
        newton.eval_fk(example.robot_model, wp.array(start, dtype=float), example.robot_model.joint_qd, state)
        test.assertTrue(example._open_pads_clear(state))
        newton.eval_fk(example.robot_model, wp.array(end, dtype=float), example.robot_model.joint_qd, state)
        test.assertTrue(example._open_pads_clear(state))
        with patch.object(example, "_check_robot"):
            test.assertFalse(example._robot_path_clear(start, end))
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), rope)
        np.testing.assert_array_equal(example.robot_state.joint_q.numpy(), start)


def test_descent_redundancy(test, device):
    """Reject a close descent, then plan a reachable grasp with space for both wrists."""
    args = Example.create_parser().parse_args(
        ["--segments", "48", "--iterations", "4", "--coupling-iterations", "2", "--no-graph"]
    )
    with wp.ScopedDevice(device), redirect_stdout(StringIO()):
        example = Example(ViewerNull(), args)
        q = np.array(
            [
                -0.07908552,
                0.43253058,
                -0.00208059,
                -1.41653085,
                0.000907,
                1.84906042,
                1.04770064,
                0.016,
                0.016,
                0.19091474,
                -0.09861259,
                -0.09968328,
                -2.04590511,
                -0.01053787,
                1.94775975,
                0.75499874,
                0.0025,
                0.0025,
            ],
            dtype=np.float32,
        )
        low = np.array([[0.03501292, -0.50541425, 0.33851430], [0.12546341, -0.49604717, 0.43024999]])
        high = low.copy()
        high[0, 2] += 0.06
        rotations = np.array([[0.98528504, -0.17091978, 0, 0], [-0.06295398, 0.99801642, 0, 0]])
        actual = q.copy()
        actual[:7] = [-0.26172367, -0.92137402, 0.0398432, -2.78845286, 0.03321752, 1.86932158, 0.81069559]
        example.robot_state.joint_q.assign(actual)
        newton.eval_fk(
            example.robot_model, example.robot_state.joint_q, example.robot_state.joint_qd, example.robot_state
        )
        example.joint_command.assign(actual)
        example.hand_targets, example.hand_rotations = high.copy(), rotations.copy()
        example.opening = np.array([0.016, 0.0025])
        example.closing_sides = (0,)
        example._grasp_target = lambda _poses, side: low[side]
        example.purpose = "pull"
        example._open_pads_clear = lambda _state: True
        example._set_phase("travel_pull", 2.0, high, example.opening, rotations)
        for side in range(2):
            example.positions[side].set_target_position(0, wp.vec3(high[side]))
            example.rotations[side].set_target_rotation(0, wp.vec4(rotations[side]))
        rope, robot = example.state_0.body_q.numpy(), example.robot_state.body_q.numpy()
        test.assertFalse(example._descent_path_clear(q))
        with test.assertRaisesRegex(AssertionError, "No separated, reachable IK approach"):
            example._plan_joint_approach()
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), rope)
        np.testing.assert_array_equal(example.robot_state.body_q.numpy(), robot)
        np.testing.assert_array_equal(example.joint_command.numpy(), actual)
        # Move the held-hand fixture away; no integration or rope reset is used
        # to manufacture success. This second fixture tests the kinematic plan.
        low[1, 0] += 0.075
        high[1, 0] += 0.075
        example.hand_targets = high.copy()
        example.ik_q.assign(actual.reshape(1, -1))
        example._solve_ik(100)
        actual[9:] = example.joint_command.numpy()[9:]
        example.joint_command.assign(actual)
        example.robot_state.joint_q.assign(actual)
        newton.eval_fk(
            example.robot_model, example.robot_state.joint_q, example.robot_state.joint_qd, example.robot_state
        )
        example._set_phase("travel_pull", 2.0, high, example.opening, rotations)
        robot = example.robot_state.body_q.numpy()
        example._plan_joint_approach()
        for side in range(2):
            example.rotations[side].set_target_rotation(0, wp.vec4(example.phase_rotations[side]))
        test.assertTrue(example._descent_path_clear(example.approach_q_to))
        np.testing.assert_array_equal(example.state_0.body_q.numpy(), rope)
        np.testing.assert_array_equal(example.robot_state.body_q.numpy(), robot)
        np.testing.assert_array_equal(example.joint_command.numpy(), actual)


def test_traversal_checkpoint(test, device):
    """Resume a traversal choice while preserving an explicit user override."""
    common = ["--segments", "48", "--iterations", "4", "--coupling-iterations", "2", "--no-graph"]
    with wp.ScopedDevice(device), redirect_stdout(StringIO()), tempfile.TemporaryDirectory() as directory:
        example = Example(ViewerNull(), Example.create_parser().parse_args([*common, "--pull-end", "first"]))
        poses = example.state_0.body_q.numpy().copy()
        path = Path(directory) / "initial.checkpoint.npz"
        example._save_checkpoint(path)
        for extra, expected in (([], "first"), (["--pull-end", "last"], "last")):
            resumed = Example(
                ViewerNull(), Example.create_parser().parse_args([*common, "--resume", str(path), *extra])
            )
            test.assertEqual(resumed.args.pull_end, expected)
            np.testing.assert_array_equal(resumed.state_0.body_q.numpy(), poses)


class TestFrankaUntie(unittest.TestCase):
    pass


for device in get_test_devices():
    add_function_test(TestFrankaUntie, "test_arm_interpolation", test_arm_interpolation, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_accessory_material_contacts", test_accessory_material_contacts, devices=[device]
    )
    add_function_test(TestFrankaUntie, "test_independent_grip_forces", test_independent_grip_forces, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_continuous_sliding_and_crossing", test_continuous_sliding_and_crossing, devices=[device]
    )
    add_function_test(
        TestFrankaUntie, "test_inter_gripper_pad_overlap", test_inter_gripper_pad_overlap, devices=[device]
    )
    add_function_test(TestFrankaUntie, "test_pad_floor_clearance", test_pad_floor_clearance, devices=[device])
    add_function_test(TestFrankaUntie, "test_robot_contact_gap", test_robot_contact_gap, devices=[device])
    add_function_test(TestFrankaUntie, "test_active_grasp_materials", test_active_grasp_materials, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_open_pad_rope_obstruction", test_open_pad_rope_obstruction, devices=[device]
    )
for device in get_cuda_test_devices():
    add_function_test(TestFrankaUntie, "test_all_kinematic_robot", test_all_kinematic_robot, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_kinematic_arms_dynamic_fingers", test_kinematic_arms_dynamic_fingers, devices=[device]
    )
    add_function_test(
        TestFrankaUntie, "test_kinematic_frame_and_replay", test_kinematic_frame_and_replay, devices=[device]
    )
    add_function_test(TestFrankaUntie, "test_slender_model_geometry", test_slender_model_geometry, devices=[device])
    add_function_test(TestFrankaUntie, "test_traversal_checkpoint", test_traversal_checkpoint, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_dynamic_rope_and_ik_commands", test_dynamic_rope_and_ik_commands, devices=[device]
    )
    add_function_test(
        TestFrankaUntie, "test_contact_capacity_equivalence", test_contact_capacity_equivalence, devices=[device]
    )
    add_function_test(TestFrankaUntie, "test_free_frame_and_replay", test_free_frame_and_replay, devices=[device])
    add_function_test(TestFrankaUntie, "test_regrasp_ik_seeds", test_regrasp_ik_seeds, devices=[device])
    add_function_test(
        TestFrankaUntie, "test_joint_approach_rope_sweep", test_joint_approach_rope_sweep, devices=[device]
    )
    add_function_test(TestFrankaUntie, "test_descent_redundancy", test_descent_redundancy, devices=[device])


if __name__ == "__main__":
    unittest.main(verbosity=2)
