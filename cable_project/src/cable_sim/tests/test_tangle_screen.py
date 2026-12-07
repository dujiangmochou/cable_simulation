# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check bounded force probes, branch restoration and screening decisions."""

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim._tangle_screen import (
    Checkpoint,
    Piece,
    PullProbe,
    PullSettings,
    ScreenRuntime,
    _controlled_pull,
    _holding_forces,
    _pull_force,
    _stall_modes,
    test_orders,
)
from cable_sim.episodes import EpisodeGenerator
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


class TestPullPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.config.log_level = wp.LOG_WARNING
        path = Path(__file__).parents[1] / "configs/episodes/tangle_screen_five.json"
        cls.generator = EpisodeGenerator(path)

    def runtime(self):
        record = self.generator.generate("removal", 101)
        for i, wire in enumerate(record.data["wires"]):
            cable = wire["config"]["cable"]
            cable["segments"] = 8
            length = cable["length_m"]
            wire["initial_points_m"] = np.c_[
                np.linspace(-length / 2, length / 2, 9), np.full(9, (i - 2) * 0.2), np.full(9, 1.0)
            ].tolist()
        runtime = EpisodeRuntime(record, device="cpu", initialize=False)
        runtime.asset._graph_targets.assign(runtime.asset.state.body_q)
        return runtime

    def test_profile_has_five_free_cables_and_no_robot(self):
        """Keep the search profile robot-free with five unconstrained targets."""
        record = self.generator.generate("removal", 101)
        self.assertEqual(len(record.data["wires"]), 5)
        self.assertEqual(len(record.data["task"]["target_ids"]), 5)
        self.assertFalse(record.data["robots"])
        self.assertEqual(record.data["task"]["constraints"], [])

    def test_probe_caps_force_without_kinematic_attachment_or_cut(self):
        """Limit an endpoint load while retaining dynamic bodies and topology."""
        runtime = self.runtime()
        asset = runtime.asset
        body = runtime.views[0].plug_bodies[0]
        flags = asset.model.body_flags.numpy().copy()
        initial = asset.state.body_q.numpy().copy()
        measured = wp.zeros(1, dtype=wp.vec3, device="cpu")

        def apply_force(a):
            wp.launch(
                _pull_force,
                1,
                inputs=[a.state.body_q, a.state.body_qd, body, wp.vec3(100, 100, 100), 40.0, 1.0, 0.2],
                outputs=[a.state.body_f, measured],
                device="cpu",
            )

        runtime.step(1 / 1440, detect=False, forces=apply_force)
        self.assertAlmostEqual(float(np.linalg.norm(measured.numpy()[0])), 0.2, places=6)
        np.testing.assert_array_equal(asset.model.body_flags.numpy(), flags)
        self.assertFalse(flags[body] & int(newton.BodyFlags.KINEMATIC))
        self.assertLess(np.linalg.norm(asset.state.body_q.numpy()[body, :3] - initial[body, :3]), 0.01)
        self.assertEqual(runtime.events, [])

    def test_virtual_grip_caps_orientation_torque(self):
        """Bound the connector holding torque without changing body flags."""
        runtime = self.runtime()
        asset = runtime.asset
        body = runtime.views[0].plug_bodies[0]
        pose = asset.state.body_q.numpy()[body]
        orientation = np.asarray(wp.mul(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 1.0), wp.quat(*pose[3:])))
        control = wp.array(
            np.r_[body, pose[:3], 40.0, 0.0, 2.0, orientation, 0.2, 0.0, 1e-4, 1 / 1440], dtype=float, device="cpu"
        )
        measured = wp.zeros(1, dtype=wp.vec3, device="cpu")
        asset.state.clear_forces()
        wp.launch(
            _controlled_pull,
            1,
            inputs=[asset.state.body_q, asset.state.body_qd, asset.model.body_com, control, asset.model.body_inertia],
            outputs=[asset.state.body_f, measured],
            device="cpu",
        )
        self.assertAlmostEqual(float(np.linalg.norm(asset.state.body_f.numpy()[body, 3:])), 1e-4, places=8)
        self.assertFalse(asset.model.body_flags.numpy()[body] & int(newton.BodyFlags.KINEMATIC))

    def test_temporary_holds_are_bounded_and_leave_bodies_dynamic(self):
        """Cap temporary point-grip forces and ignore inactive control rows."""
        runtime = self.runtime()
        asset = runtime.asset
        body = runtime.views[1].plug_bodies[0]
        goal = asset.state.body_q.numpy()[body, :3] + [1, 0, 0]
        controls = wp.array([np.r_[body, goal, 40, 0, 1.25], [-1, 0, 0, 0, 40, 0, 2]], dtype=float, device="cpu")
        flags = asset.model.body_flags.numpy().copy()
        asset.state.clear_forces()
        wp.launch(
            _holding_forces,
            2,
            inputs=[asset.state.body_q, asset.state.body_qd, asset.model.body_com, controls],
            outputs=[asset.state.body_f],
            device="cpu",
        )
        force = asset.state.body_f.numpy()
        np.testing.assert_allclose(force[body, :3], [1.25, 0, 0])
        self.assertEqual(np.count_nonzero(force), 1)
        np.testing.assert_array_equal(asset.model.body_flags.numpy(), flags)
        self.assertFalse(flags[body] & int(newton.BodyFlags.KINEMATIC))
        with self.assertRaises(ValueError):
            PullSettings(holding_force_n=-1)

    def test_gripper_position_control_uses_the_force_reference_point(self):
        """Apply no positional load when the connector COM is at its goal."""
        runtime = self.runtime()
        asset = runtime.asset
        body = runtime.views[0].plug_bodies[0]
        pose = asset.state.body_q.numpy()[body]
        center = np.asarray(
            wp.transform_point(
                wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])), wp.vec3(*asset.model.body_com.numpy()[body])
            )
        )
        self.assertGreater(np.linalg.norm(center - pose[:3]), 1e-4)
        control = wp.array(np.r_[body, center, 40, 0, 2], dtype=float, device="cpu")
        measured = wp.zeros(1, dtype=wp.vec3, device="cpu")
        asset.state.clear_forces()
        wp.launch(
            _controlled_pull,
            1,
            inputs=[asset.state.body_q, asset.state.body_qd, asset.model.body_com, control, asset.model.body_inertia],
            outputs=[asset.state.body_f, measured],
            device="cpu",
        )
        np.testing.assert_allclose(measured.numpy(), 0, atol=1e-6)

    def test_checkpoint_restores_material_history_flags_and_motion(self):
        """Restore all branch state after withdrawing a separated cable."""
        runtime = self.runtime()
        checkpoint = Checkpoint(runtime)
        probe = PullProbe(runtime, PullSettings())
        probe.withdraw(probe.pieces()[0])
        runtime.time += 1
        for name in _HISTORY_FIELDS:
            getattr(runtime.asset.state.vbd, f"cosserat_{name}").zero_()
        checkpoint.restore(runtime)
        for state in (runtime.asset.state, runtime.asset.output):
            np.testing.assert_array_equal(state.body_q.numpy(), checkpoint.poses)
            np.testing.assert_array_equal(state.body_qd.numpy(), checkpoint.velocities)
            for name, values in checkpoint.history.items():
                np.testing.assert_array_equal(getattr(state.vbd, f"cosserat_{name}").numpy(), values)
        np.testing.assert_array_equal(runtime.asset.model.body_flags.numpy(), checkpoint.flags)
        np.testing.assert_array_equal(runtime.asset._graph_targets.numpy(), checkpoint.poses)
        self.assertEqual(runtime.time, checkpoint.time)

    def test_separation_checks_tail_and_both_plugs(self):
        """Reject a lifted endpoint when any remaining material overlaps the pile."""
        runtime = self.runtime()
        probe = PullProbe(runtime, PullSettings())
        piece, other = probe.pieces()[:2]
        poses = runtime.asset.state.body_q.numpy().copy()
        self.assertTrue(probe.separated(piece, [other], poses))
        poses[runtime.views[0].plug_bodies[1]] = poses[runtime.views[1].plug_bodies[0]]
        self.assertFalse(probe.separated(piece, [other], poses))
        poses = runtime.asset.state.body_q.numpy().copy()
        poses[runtime.views[0].rod_bodies[-1]] = poses[runtime.views[1].rod_bodies[0]]
        self.assertFalse(probe.separated(piece, [other], poses))

    def test_checkpoint_refuses_to_undo_cut(self):
        """Require a fresh runtime after a material topology change."""
        runtime = self.runtime()
        checkpoint = Checkpoint(runtime)
        runtime.cut_connection(0, runtime.controllers[0].topology.cells[3].hi)
        with self.assertRaisesRegex(ValueError, "topology"):
            checkpoint.restore(runtime)

    def test_batched_solver_matches_individual_force_steps(self):
        """Preserve the physical trajectory when replaying a group of substeps."""
        baseline = self.runtime()
        batched = ScreenRuntime(baseline.record, device="cpu", initialize=False)
        body = baseline.views[0].plug_bodies[0]
        position = baseline.asset.state.body_q.numpy()[body, :3] + [0, 0, 0.1]
        control = wp.array(np.r_[body, position, 40.0, 1.0, 0.2], dtype=float, device="cpu")
        measured = wp.zeros(1, dtype=wp.vec3, device="cpu")

        def force(asset):
            wp.launch(
                _controlled_pull,
                1,
                inputs=[
                    asset.state.body_q,
                    asset.state.body_qd,
                    asset.model.body_com,
                    control,
                    asset.model.body_inertia,
                ],
                outputs=[asset.state.body_f, measured],
                device="cpu",
            )

        for _ in range(12):
            baseline.step(1 / 1440, detect=False, forces=force)
        batched.batch(1 / 1440, 12, forces=force, force_key=control.ptr)
        np.testing.assert_allclose(batched.asset.state.body_q.numpy(), baseline.asset.state.body_q.numpy(), atol=1e-6)
        np.testing.assert_allclose(batched.asset.state.body_qd.numpy(), baseline.asset.state.body_qd.numpy(), atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(measured.numpy()[0])), 0.2, places=6)

    def free_runtime(self, segments=8):
        source = self.runtime()
        for wire in source.record.data["wires"]:
            cable = wire["config"]["cable"]
            cable["plasticity"]["mode"] = "off"
            cable["plasticity"]["initial_plastic_curvature_per_m"] = [0, 0, 0]
            cable["plasticity"].pop("initial_plastic_curvature_profile", None)
            cable["reference"]["natural_curvature_per_m"] = [0, 0, 0]
            wire["initial_twist_rad"] = 0
        wire = source.record.data["wires"][0]
        wire["config"]["cable"]["segments"] = segments
        length = wire["config"]["cable"]["length_m"]
        wire["initial_points_m"] = np.c_[
            np.zeros(segments + 1), np.zeros(segments + 1), np.linspace(0.95, 0.95 + length, segments + 1)
        ].tolist()
        source.record.data["wires"] = [wire]
        source.record.data["task"]["target_ids"] = [wire["id"]]
        source.record.data["placement_order"] = [0]
        return ScreenRuntime(source.record, device="cpu", initialize=False)

    def test_free_cable_can_be_removed_by_the_probe(self):
        """Avoid reporting a free cable as jammed by the probe's own controller."""
        runtime = self.free_runtime()
        probe = PullProbe(runtime, PullSettings(maximum_pull_seconds=2.0, stall_seconds=0.3))
        piece, *others = probe.pieces()
        result = probe.pull(piece, others, 1, 0)
        self.assertEqual(result["status"], "removed", result)
        self.assertEqual(runtime.events, [])

    def test_force_step_initializes_targets_before_graph_warmup(self):
        """Prepare valid targets when ordinary steps precede a batched advance."""
        runtime = self.free_runtime()
        runtime.asset._graph_targets.zero_()
        runtime.step(1 / 1440, detect=False)
        targets = runtime.asset._graph_targets.numpy()
        np.testing.assert_allclose(np.linalg.norm(targets[:, 3:], axis=1), 1, atol=1e-6)
        runtime.batch(1 / 1440, 2)
        runtime.asset.solver.check_cosserat_status()

    def test_free_cable_lifts_from_table(self):
        """Lift a settled unentangled cable without a connector turning into its jacket."""
        source = self.free_runtime(48)
        wire = source.record.data["wires"][0]
        length = wire["config"]["cable"]["length_m"]
        wire["initial_points_m"] = np.c_[
            np.linspace(-length / 2, length / 2, 49), np.zeros(49), np.full(49, 0.77)
        ].tolist()
        runtime = ScreenRuntime(source.record, device="cpu", initialize=False)
        runtime.advance(0.3, detect=False, monitor=False)
        probe = PullProbe(runtime, PullSettings())
        result = probe.pull(probe.pieces()[0], [], 0, 0)
        self.assertEqual(result["status"], "removed", result)

    def test_cut_fragment_retains_connector_and_force_budget(self):
        """Extract a cut fragment by its connector with the original force budget."""
        runtime = self.free_runtime(segments=48)
        checkpoint = Checkpoint(runtime)
        settings = PullSettings(maximum_pull_seconds=2.0, stall_seconds=0.3)
        before = PullProbe(runtime, settings)
        intact = before.pull(before.pieces()[0], [], 1, 0)
        self.assertEqual(intact["status"], "removed", intact)
        checkpoint.restore(runtime)
        runtime.cut_connection(0, runtime.controllers[0].topology.cells[23].hi)
        probe = PullProbe(runtime, settings)
        lower, upper = probe.pieces()
        # Isolate the free fragment; this test does not model an entangled pile.
        probe.withdraw(lower)
        with self.assertRaisesRegex(ValueError, "bare-end"):
            probe.pull(upper, [], 0, 0)
        result = probe.pull(upper, [], 1, 0)
        self.assertEqual(result["status"], "removed", result)
        self.assertEqual(result["force_limit_n"], intact["force_limit_n"])
        self.assertGreater(float(probe.measured.numpy()[0, 2]), 0)


class _FakeCheckpoint:
    def __init__(self, runtime):
        self.retired = copy.copy(runtime.retired)
        self.poses = np.zeros((3, 7))

    def restore(self, runtime):
        runtime.retired = copy.copy(self.retired)


class _FakeProbe:
    def __init__(self, status, *, maximum_trials=100):
        self.runtime = SimpleNamespace(retired=set())
        self.settings = PullSettings(orders=2, maximum_trials=maximum_trials)
        self.deadline = float("inf")
        self.trials = []
        self.status = status

    def pieces(self):
        return [Piece(i, 0, 1) for i in range(3)]

    def bodies(self, piece):
        return [SimpleNamespace(body=piece.wire)], [(0, 0), (1, 1)]

    def pull(self, piece, others, end, direction):
        status = self.status(piece, self.runtime.retired)
        self.trials.append({"status": status, "wire": piece.wire})
        return self.trials[-1]

    def withdraw(self, piece):
        self.runtime.retired.add(piece.wire)


class TestScreenDecisions(unittest.TestCase):
    def test_common_translation_is_not_disentanglement_progress(self):
        """Detect a loaded pair translating together without relative progress."""
        window = [(t, t, 1.0, np.array([0.0, t])) for t in (0.0, 0.1, 0.2)]
        absolute, relative = _stall_modes(window, 0.004)
        self.assertFalse(absolute)
        np.testing.assert_array_equal(relative, [True, False])

    @patch("cable_sim._tangle_screen.Checkpoint", _FakeCheckpoint)
    def test_retry_remaining_wire_after_another_is_removed(self):
        """Find a complete no-cut route when removal order changes accessibility."""

        def status(piece, retired):
            return "removed" if piece.wire != 0 or 1 in retired else "stalled"

        probe = _FakeProbe(status)
        result, blocked = test_orders(probe)
        self.assertEqual(result["status"], "all_removed")
        self.assertIsNone(blocked)
        self.assertEqual([p["wire"] for p in result["policies"][0]["removed"]], [1, 0, 2])

    @patch("cable_sim._tangle_screen.Checkpoint", _FakeCheckpoint)
    def test_start_with_reverse_policy(self):
        """Select the existing reverse policy without repeating the first policy."""
        probe = _FakeProbe(lambda p, retired: "removed")
        probe.settings = PullSettings(orders=1)
        result, blocked = test_orders(probe, policy_start=1)
        self.assertEqual(result["status"], "all_removed")
        self.assertEqual(result["policies"][0]["order"], 1)
        self.assertEqual([p["wire"] for p in result["policies"][0]["removed"]], [2, 1, 0])
        self.assertIsNone(blocked)

    @patch("cable_sim._tangle_screen.Checkpoint", _FakeCheckpoint)
    def test_timeout_never_counts_as_a_blocked_candidate(self):
        """Keep a trial timeout distinct from an observed load plateau."""
        result, blocked = test_orders(_FakeProbe(lambda p, retired: "time_limit"))
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(blocked)

    @patch("cable_sim._tangle_screen.Checkpoint", _FakeCheckpoint)
    def test_budget_never_counts_as_a_blocked_candidate(self):
        """Reject incomplete endpoint/order coverage when its budget runs out."""
        result, blocked = test_orders(_FakeProbe(lambda p, retired: "stalled", maximum_trials=1))
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertIsNone(blocked)

    @patch("cable_sim._tangle_screen.Checkpoint", _FakeCheckpoint)
    def test_all_configured_orders_must_stall(self):
        """Save a blocked branch only after every configured policy completes."""
        probe = _FakeProbe(lambda p, retired: "stalled")
        result, blocked = test_orders(probe)
        self.assertEqual(result["status"], "screened_blocked")
        self.assertEqual(len(result["policies"]), 2)
        self.assertEqual(len(probe.trials), 2 * 3 * 2 * 3)
        self.assertIsNotNone(blocked)


if __name__ == "__main__":
    unittest.main()
