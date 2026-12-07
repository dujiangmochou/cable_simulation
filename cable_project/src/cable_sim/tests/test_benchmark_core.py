# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Synthetic predicate cases, kept separate from real Core execution evidence."""

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cable_sim._benchmark_task import BenchmarkTaskMonitor, _surface_bounds
from cable_sim._episode_runtime import EpisodeRuntime, TaskMonitor
from cable_sim.episodes import EpisodeGenerator

_CONFIGS = Path(__file__).parents[1] / "configs/episodes"


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def numpy(self):
        return self.values.copy()


class TestCoreProfiles(unittest.TestCase):
    def test_all_templates_and_spline_plastic_history_are_enabled(self):
        """Draw from all 44 IDs and keep spline plastic history independent of loaded nodes."""
        generator = EpisodeGenerator(_CONFIGS / "template_randomization.json")
        self.assertEqual(set(generator.settings["cable"]["product"]["values"]), set(generator.library.names))
        self.assertEqual(len(generator.library.names), 44)
        record = generator.generate("removal", 101)
        for wire in record.data["wires"]:
            residual = wire["plastic_history"]["template"]
            self.assertEqual(residual["kind"], "helical")
            self.assertEqual(residual["variation"]["degree"], 3)
            self.assertGreater(np.ptp(residual["variation"]["radius_controls"]), 0)
            self.assertEqual(wire["config"]["cable"]["reference"]["natural_curvature_per_m"], [0, 0, 0])
            base = generator.library.load(wire["product_id"]).data["cable"]
            np.testing.assert_allclose(
                wire["config"]["cable"]["plasticity"]["hardening"],
                np.asarray(base["plasticity"]["hardening"]) * wire["derived"]["plastic_parameter_scale"],
            )
        alternative = generator.generate("removal", 101, sub_seeds={"plastic_history": 17})
        for first, second in zip(record.data["wires"], alternative.data["wires"], strict=True):
            self.assertEqual(first["initial_points_m"], second["initial_points_m"])
            self.assertNotEqual(first["plastic_history"], second["plastic_history"])

    def test_harness_order_and_physical_bin_fingerprints(self):
        """Keep peg/clip order explicit and reject incompatible bin snapshot fingerprints."""
        generator = EpisodeGenerator(_CONFIGS / "harness_core.json")
        record = generator.generate("routing", 101)
        self.assertEqual([c["fixture_id"] for c in record.data["task"]["constraints"]], ["PEG", "CLIP"])
        self.assertEqual([f["type"] for f in record.data["layout"]["fixtures"]], ["peg", "y"])
        self.assertTrue(record.data["task"]["constraints"][1]["force_aware"])
        self.assertEqual(record.fingerprint, generator.generate("routing", 101).fingerprint)
        removal = EpisodeGenerator(_CONFIGS / "removal_core_reference.json").generate("removal", 101)
        self.assertEqual(len(removal.data["wires"]), 3)
        self.assertEqual(removal.data["task"]["cut_budget"], 0)
        before = removal.physics_fingerprint
        removal.data["task"]["collection_bin"]["wall_m"] *= 2
        self.assertNotEqual(before, removal.physics_fingerprint)


class TestRoutingGeometry(unittest.TestCase):
    def test_wrong_side_and_reverse_wrap_do_not_pass(self):
        """Distinguish the required left arc from equal sweeps around the wrong side."""
        angles = np.linspace(np.deg2rad(70), np.deg2rad(290), 32)
        points = np.c_[0.025 * np.cos(angles), 0.025 * np.sin(angles), np.full(len(angles), 0.012)]
        cells = [SimpleNamespace(lo=i / 31, hi=(i + 1) / 31) for i in range(31)]
        task = {
            "target_ids": ["wire"],
            "hold_seconds": 0.5,
            "hold_max_speed_m_s": 0.1,
            "start_region_m": [points[0].tolist(), 0.001],
            "goal_region_m": [points[-1].tolist(), 0.001],
            "constraints": [
                {
                    "fixture_id": "PEG",
                    "kind": "wrap",
                    "pose_m_xyzw": [0, 0, 0, 0, 0, 0, 1],
                    "radius_m": 0.025,
                    "height_m": 0.012,
                    "direction": 1,
                    "minimum_sweep_rad": 2.5,
                    "arc_midpoint_rad": float(np.pi),
                    "arc_midpoint_tolerance_rad": 0.35,
                }
            ],
        }
        record = SimpleNamespace(data={"scene": "routing", "wires": [{"id": "wire"}], "task": task})
        segments = np.stack((points[:-1], points[1:]), axis=1)
        runtime = SimpleNamespace(
            controllers=[SimpleNamespace(topology=SimpleNamespace(cells=cells, fragments=[cells]))],
            views=[SimpleNamespace(rod_bodies=[0])],
            asset=SimpleNamespace(state=SimpleNamespace(body_qd=_Array([[0] * 6]))),
            cell_segments=lambda i: segments,
        )
        monitor = TaskMonitor(record)
        monitor.update(runtime, 0.5)
        self.assertTrue(monitor.result["success"])
        task["constraints"][0]["radial_bounds_m"] = [0.006, 0.033]
        segments[:, :, :2] *= 0.28
        monitor.update(runtime, 0.5)
        self.assertTrue(monitor.result["fixture_visits"][0]["passed"])
        segments[:, :, :2] /= 0.28
        segments[:, :, :2] *= -1
        monitor.update(runtime, 0.5)
        self.assertFalse(monitor.result["fixture_visits"][0]["passed"])
        segments = np.stack((points[1:], points[:-1]), axis=1)[::-1]
        monitor.update(runtime, 0.5)
        self.assertFalse(monitor.result["fixture_visits"][0]["passed"])


class TestCoreMonitor(unittest.TestCase):
    def test_removal_checks_identity_full_extraction_and_released_whole_cable(self):
        """Reject partial placement, wrong grasps and held material inside the bin."""
        record = EpisodeGenerator(_CONFIGS / "removal_core_reference.json").generate("removal", 101)
        record.data["robots"] = None
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        monitor = BenchmarkTaskMonitor(runtime)
        target = record.data["task"]["target_ids"][0]
        index = next(i for i, wire in enumerate(record.data["wires"]) if wire["id"] == target)
        material_s = runtime.controllers[index].topology.length / 2
        point = runtime.section(index, material_s)[0]
        runtime.holding = (index, material_s, point)
        monitor.action({"action": "select", "cable_id": target})

        def measure():
            runtime.time += 1 / 30
            with patch("cable_sim._benchmark_task._contact_measurements", return_value=({}, False, [], {})):
                return monitor.update()

        measure()
        lower, upper = _surface_bounds(runtime, index)
        # This is a constructed predicate positive, not a physical bin run.
        # Allow the unsolved loading volume to fit without deforming material.
        record.data["task"]["collection_bounds_m"][0][0] -= 0.3
        lo, hi = np.asarray(record.data["task"]["collection_bounds_m"])
        shift = (lo + hi - lower - upper) / 2
        poses = runtime.asset.state.body_q.numpy().copy()
        bodies = runtime.views[index].rod_bodies + runtime.views[index].plug_bodies
        poses[bodies, :3] += shift
        runtime.asset.state.body_q.assign(poses)
        runtime.holding = (index, material_s, runtime.section(index, material_s)[0])
        self.assertTrue(measure()["extracted"])
        self.assertFalse(measure()["success"])
        runtime.holding = None
        # One cell or connector outside the placement bounds prevents success.
        escaped = poses.copy()
        escaped[runtime.views[index].plug_bodies[0], 0] = hi[0] + 0.1
        runtime.asset.state.body_q.assign(escaped)
        self.assertFalse(measure()["all_material_placed"])
        self.assertFalse(measure()["success"])
        runtime.asset.state.body_q.assign(poses)
        for _ in range(33):
            result = measure()
        self.assertTrue(result["success"], result)
        monitor = BenchmarkTaskMonitor(runtime)
        other = next(i for i in range(len(runtime.views)) if i != index)
        monitor.action({"action": "grasp", "wire_index": other, "s_m": 0.1})
        self.assertIn("wrong_cable_grasped", measure()["failures"])

    def harness(self):
        record = EpisodeGenerator(_CONFIGS / "harness_core.json").generate("routing", 101)
        task = record.data["task"]
        task["constraints"][1]["pose_m_xyzw"] = [0, 0, 0.75, 0, 0, 0, 1]
        # A real straight-slot positive, plus an independently supplied peg
        # gate. These constructed tests do not claim a physical task execution.
        segments = np.array([[[0, -0.03, 0.76], [0, 0.03, 0.76]]])
        geometry = {
            "failures": [],
            "failure": False,
            "fixture_visits": [
                {"fixture_id": "PEG", "passed": True, "material_s_m": 0.1},
                {"fixture_id": "CLIP", "passed": True, "material_s_m": 0.25},
            ],
            "goal_reached": True,
            "start_retained": True,
        }
        runtime = SimpleNamespace(
            record=record,
            time=0.0,
            holding=(0, 0.2, np.array([0, 0, 0.76])),
            _placement_target=None,
            _placement_force=None,
            robots=None,
            views=[SimpleNamespace(rod_bodies=[0], plug_bodies=[])],
            asset=SimpleNamespace(
                state=SimpleNamespace(body_q=_Array([[0, 0, 0.76, 0, 0, 0, 1]]), body_qd=_Array([[0] * 6]))
            ),
            monitor=SimpleNamespace(update=lambda *a: None, result=geometry),
            cell_segments=lambda i: segments,
            controllers=[
                SimpleNamespace(topology=SimpleNamespace(cells=[SimpleNamespace(lo=0.0, hi=0.5, length=0.5)]))
            ],
            section=lambda *a: (np.array([0, 0, 0.76]), None),
        )
        return runtime, segments

    def measure(self, monitor, *, load=0.02, supported=False):
        monitor.runtime.time += 1 / 30
        with patch("cable_sim._benchmark_task._contact_measurements", return_value=({"CLIP": load}, supported, [], {})):
            return monitor.update()

    def test_clip_requires_force_regrasp_and_released_retention(self):
        """Reject pressing on top, missing contact force and a clip lost after release."""
        runtime, segments = self.harness()
        monitor = BenchmarkTaskMonitor(runtime)
        monitor.action({"action": "grasp", "wire_index": 0, "s_m": 0.2})
        self.measure(monitor)
        self.assertEqual(monitor.completed, ["grasp", "route"])
        monitor.action({"action": "grasp", "wire_index": 0, "s_m": 0.4})
        runtime.holding = (0, 0.4, np.array([0, 0, 0.76]))
        segments[:, :, 2] += 0.02
        self.measure(monitor)
        self.assertNotIn("clip", monitor.completed)
        segments[:, :, 2] -= 0.02
        self.measure(monitor, load=0)
        self.assertNotIn("clip", monitor.completed)
        runtime.monitor.result["fixture_visits"][0]["material_s_m"] = 0.4
        self.assertFalse(self.measure(monitor)["clip_seated"])
        runtime.monitor.result["fixture_visits"][0]["material_s_m"] = 0.1
        self.measure(monitor)
        self.assertIn("clip", monitor.completed)
        runtime.holding = None
        for _ in range(10):
            self.assertFalse(self.measure(monitor)["success"])
        segments[:, :, 0] += 0.03
        self.assertEqual(self.measure(monitor)["hold_seconds"], 0)
        segments[:, :, 0] -= 0.03
        for _ in range(32):
            result = self.measure(monitor)
        self.assertTrue(result["success"])
        same_time = copy.deepcopy(result)
        self.assertEqual(monitor.update(), same_time)

    def test_wrong_identity_force_limit_and_observation_gaps(self):
        """Make wrong-target and overload failures sticky and reject sparse hold evidence."""
        runtime, _ = self.harness()
        monitor = BenchmarkTaskMonitor(runtime)
        result = self.measure(monitor, load=20)
        self.assertIn("clip_force_limit_exceeded", result["failures"])
        self.assertTrue(self.measure(monitor, load=0)["failure"])
        monitor = BenchmarkTaskMonitor(runtime)
        monitor.completed = list(monitor.stages)
        runtime.holding = None
        for _ in range(25):
            self.measure(monitor)
        runtime.time += 1
        self.assertFalse(self.measure(monitor)["success"])
        self.assertEqual(monitor.hold, 0)
        monitor.action({"action": "select", "cable_id": "wrong"})
        self.assertIn("wrong_target_selected", self.measure(monitor)["failures"])


if __name__ == "__main__":
    unittest.main()
