# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check randomization reporting, held-out membership and bounded workspace screening."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cable_sim._episode_config import evaluation_split
from cable_sim._episode_diagnostics import (
    episode_observation,
    execution_feasibility,
    initialization_attempt,
    summarize_randomization,
)
from cable_sim._episode_feasibility import check_workspace
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import CableCountSchedule, EpisodeGenerator

_ROOT = Path(__file__).parents[1]
_PROFILES = _ROOT / "configs/episodes"


def _script(name):
    path = _ROOT.parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRandomizationDiagnostics(unittest.TestCase):
    def test_unmeasured_rates_stay_null(self):
        """Keep geometry-only candidates out of physics and execution denominators."""
        generator = EpisodeGenerator(_PROFILES / "removal_train.json")
        record = generator.generate("removal", 101)
        row = {
            "scene": "removal",
            "difficulty": "simple",
            "seed": 101,
            "accepted": True,
            "status": "geometry_candidate",
            **episode_observation(record),
        }
        report = summarize_randomization([row], [], [generator.resolve_config("removal")])
        group = report["groups"][0]
        self.assertEqual(group["accepted_physical_episodes"], 0)
        for key in ("first_initialization_pass_rate", "penetration_above_limit_rate", "execution_success_rate"):
            self.assertIsNone(group[key]["value"])
        self.assertEqual(report["held_out"]["membership_failures"], 0)
        self.assertEqual(report["held_out"]["membership_measured"], 1)

    def test_failures_retries_and_replays_have_separate_denominators(self):
        """Count failed attempts and missing diagnostics without counting snapshot reuse as a new trial."""
        base = {
            "scene": "removal",
            "difficulty": "simple",
            "source": "simulation",
            "penetration_limit_m": 0.002,
            "rejection_reasons": [],
        }
        attempts = [
            {**base, "seed": 1, "attempt": 0, "passed": False, "diagnostics": {"max_penetration_m": 0.003}},
            {**base, "seed": 1, "attempt": 1, "passed": True, "diagnostics": {"max_penetration_m": 0.001}},
            {**base, "seed": 2, "attempt": 0, "passed": False, "diagnostics": {}},
            {
                **base,
                "seed": 3,
                "attempt": 0,
                "passed": True,
                "source": "snapshot_replay",
                "diagnostics": {"max_penetration_m": 0},
            },
        ]
        group = summarize_randomization([], attempts, [{"scene": "removal", "difficulty": "simple"}])["groups"][0]
        self.assertEqual(group["initialization_attempts"], 3)
        self.assertEqual(group["snapshot_replays"], 1)
        self.assertEqual(group["first_initialization_pass_rate"]["value"], 0)
        self.assertEqual(group["eventual_initialization_pass_rate"]["value"], 0.5)
        self.assertEqual(group["penetration_above_limit_rate"]["value"], 0.5)
        self.assertEqual(group["attempts_without_penetration_measurement"], 1)

    def test_failed_policy_does_not_certify_infeasibility(self):
        """Only promote a successful execution to verified feasibility."""
        for status in ("not_run", "failed", "incomplete"):
            self.assertEqual(execution_feasibility({"reference_execution": status})["status"], "unknown")
        self.assertEqual(execution_feasibility({"reference_execution": "passed"})["status"], "verified_feasible")

    def test_nonfinite_failure_measurements_remain_serializable_and_unmeasured(self):
        """Retain an exploding initialization failure without converting NaN into zero penetration."""
        record = EpisodeGenerator(_PROFILES / "removal_core.json").generate("removal", 101)
        record.data["validation"].update(
            initialization={"finite": False, "max_penetration_m": float("nan"), "max_speed_m_s": float("inf")}
        )
        attempt = initialization_attempt(record, 0, passed=False, error="nonfinite_state")
        json.dumps(attempt, allow_nan=False)
        self.assertIsNone(attempt["diagnostics"]["max_penetration_m"])
        report = summarize_randomization([], [attempt], [{"scene": "removal", "difficulty": "simple"}])
        self.assertIsNone(report["groups"][0]["penetration_above_limit_rate"]["value"])
        self.assertEqual(report["groups"][0]["attempts_without_penetration_measurement"], 1)

    def test_cli_reports_workspace_rejection_and_initialization_retries(self):
        """Preserve rejected initialization measurements when a later workspace screen rejects the candidate."""
        module = _script("generate_cable_episodes.py")
        calls = []

        def initialize(record, **kwargs):
            calls.append(record.data["seed"])
            if len(calls) == 1:
                record.data["validation"].update(
                    initialization={"max_penetration_m": 0.003},
                    rejection_reasons=["max_penetration_m=0.003 exceeds 0.002"],
                )
                raise ValueError("penetration rejected")
            record.data["validation"].update(status="physics_initialized", initialization={"max_penetration_m": 0.0005})
            return SimpleNamespace(record=record, save_state=lambda *args: None)

        def workspace(runtime):
            return {"status": "failed_screen" if runtime.record.data["seed"] == 101 else "passed_screen"}

        with tempfile.TemporaryDirectory() as directory:
            argv = [
                "generate",
                "--config",
                str(_PROFILES / "removal_core.json"),
                "--count",
                "2",
                "--initialization-attempts",
                "2",
                "--require-workspace-check",
                "--output",
                directory,
            ]
            with (
                patch("sys.argv", argv),
                patch.object(module, "EpisodeRuntime", side_effect=initialize),
                patch.object(module, "check_workspace", side_effect=workspace),
            ):
                with self.assertRaises(SystemExit) as result:
                    module.main()
                self.assertEqual(result.exception.code, 2)
            report = json.loads((Path(directory) / "diagnostics.json").read_text())
            group = report["groups"][0]
            self.assertEqual(group["initialization_attempts"], 3)
            self.assertEqual(group["first_initialization_pass_rate"]["value"], 0.5)
            self.assertEqual(group["accepted_physical_episodes"], 1)
            self.assertEqual(group["workspace_screen_pass_rate"]["value"], 0.5)
            self.assertEqual(group["penetration_above_limit_rate"]["denominator"], 3)
            self.assertEqual(group["verified_feasible_episodes"], 0)
            self.assertTrue((Path(directory) / "removal_simple_101/rejected_000.json").exists())


class TestRandomizationProfiles(unittest.TestCase):
    def test_authored_count_bands_and_mixing_requirements_are_effective(self):
        """Keep benchmark counts within their authored bands and use level-specific mixing gates."""
        generator = EpisodeGenerator(_PROFILES / "removal_benchmark.json")
        for index, (level, bounds) in enumerate((("simple", (3, 4)), ("medium", (5, 7)), ("complex", (8, 10))), 1):
            counts = [generator.sample_wire_count("removal", seed, difficulty=level) for seed in range(100)]
            self.assertEqual((min(counts), max(counts)), bounds)
            plan = generator.resolve_config("removal", difficulty=level)
            self.assertEqual(plan["wire_count"]["distribution"]["range"], list(bounds))
            self.assertEqual(plan["difficulty_validation"]["status"], "uncalibrated")
            self.assertFalse(plan["plasticity"]["hardening_randomized"])
            self.assertFalse(CableCountSchedule(generator.settings, 10, difficulty=level).bands)
            record = generator.generate("removal", 101, difficulty=level)
            self.assertEqual(record.data["initialization_process"]["settings"]["minimum_mixed_pairs"], index)
            for wire in record.data["wires"]:
                self.assertEqual(wire["config"]["cable"]["plasticity"]["hardening"], [0.05] * 3)
                self.assertNotIn("local_variation", wire.get("plastic_history", {}))

    def test_train_and_heldout_products_are_disjoint_for_both_tasks(self):
        """Sample only the declared split and retain the same manifest hash across inherited profiles."""
        for scene in ("routing", "removal"):
            plans = []
            for split in ("train", "heldout"):
                generator = EpisodeGenerator(_PROFILES / f"{scene}_{split}.json")
                plan = generator.resolve_config(scene)
                plans.append(plan)
                record = generator.generate(scene, 101)
                self.assertTrue(episode_observation(record)["evaluation"]["sampled_membership_passed"])
                self.assertTrue({w["product_id"] for w in record.data["wires"]} <= set(plan["catalog"]["allowed_ids"]))
            self.assertFalse(set(plans[0]["catalog"]["allowed_ids"]) & set(plans[1]["catalog"]["allowed_ids"]))
            self.assertEqual(plans[0]["evaluation"]["manifest_sha256"], plans[1]["evaluation"]["manifest_sha256"])

    def test_manifest_rejects_overlap_and_products_from_the_other_split(self):
        """Reject leakage before generating any geometry or physics."""
        generator = EpisodeGenerator(_PROFILES / "removal_train.json")
        plan = generator.resolve_config("removal")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            manifest = copy.deepcopy(plan["evaluation"]["manifest"])
            manifest["splits"]["held_out"].append(manifest["splits"]["train"][0])
            path.write_text(json.dumps(manifest))
            settings = {**generator.settings, "evaluation": {"split": "train", "manifest": str(path)}}
            with self.assertRaisesRegex(ValueError, "overlap"):
                evaluation_split(settings, generator.library, plan["catalog"]["allowed_ids"])
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluation_split(generator.settings, generator.library, ["cat6_utp_2m_yellow"])

    def test_audit_keeps_train_and_heldout_denominators_separate(self):
        """Keep identical seed numbers in different splits as distinct experiments."""
        plans, rows = [], []
        for split in ("train", "heldout"):
            generator = EpisodeGenerator(_PROFILES / f"removal_{split}.json")
            plans.append(generator.resolve_config("removal"))
            record = generator.generate("removal", 101)
            rows.append(
                {
                    "scene": "removal",
                    "difficulty": "simple",
                    "seed": 101,
                    "status": "geometry_candidate",
                    "accepted": True,
                    **episode_observation(record),
                }
            )
        report = summarize_randomization(rows, [], plans)
        self.assertEqual(len(report["groups"]), 2)
        self.assertEqual([g["candidates_attempted"] for g in report["groups"]], [1, 1])
        self.assertEqual(report["held_out"]["cross_split_physics_duplicates"], [])

    def test_audit_exposes_cross_split_product_leakage(self):
        """Report saved records that claim held_out membership while selecting a training product."""
        plans, rows = [], []
        for split in ("train", "heldout"):
            generator = EpisodeGenerator(_PROFILES / f"removal_{split}.json")
            plans.append(generator.resolve_config("removal"))
            record = generator.generate("removal", 101)
            if split == "heldout":
                record.data["wires"][0]["product_id"] = "usb_ac_usb2_1m_white"
            rows.append(
                {
                    "scene": "removal",
                    "difficulty": "simple",
                    "seed": 101,
                    "status": "geometry_candidate",
                    "accepted": True,
                    **episode_observation(record),
                }
            )
        report = summarize_randomization(rows, [], plans)
        self.assertEqual(report["held_out"]["status"], "violations_detected")
        self.assertEqual(report["held_out"]["membership_failures"], 1)
        self.assertIn("usb_ac_usb2_1m_white", report["held_out"]["cross_split_products"])


class TestWorkspaceScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build one small robot scene without performing a physical initialization."""
        generator = EpisodeGenerator(_PROFILES / "removal_core.json")
        generator.settings["simulation"]["segments_per_m"] = 12
        generator.settings["simulation"]["iterations"] = 2
        cls.record = generator.generate("removal", 101)
        cls.runtime = EpisodeRuntime(cls.record, device="cpu", initialize=False)

    def test_unreachable_point_fails_and_restores_robot_and_cable_state(self):
        """Reject an out-of-workspace target while retaining exact simulation inputs."""
        runtime = self.runtime
        bodies = runtime.asset.state.body_q.numpy().copy()
        velocities = runtime.asset.state.body_qd.numpy().copy()
        robots = runtime.robots.snapshot()
        objectives = [
            (a.position.target_positions.numpy().copy(), a.rotation.target_rotations.numpy().copy())
            for a in runtime.robots.arms
        ]
        groups = [({"stage": "unreachable"}, np.array([[10.0, 10.0, 10.0]]), [0])]
        with patch("cable_sim._episode_feasibility._target_groups", return_value=groups):
            result = check_workspace(runtime)
        self.assertEqual(result["status"], "failed_screen")
        self.assertEqual(result["task_execution"], "not_run")
        self.assertEqual(runtime.robots.snapshot(), robots)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), bodies)
        np.testing.assert_array_equal(runtime.asset.state.body_qd.numpy(), velocities)
        for arm, (position, rotation) in zip(runtime.robots.arms, objectives, strict=True):
            np.testing.assert_array_equal(arm.position.target_positions.numpy(), position)
            np.testing.assert_array_equal(arm.rotation.target_rotations.numpy(), rotation)

    def test_path_collision_rejects_an_ik_reachable_point(self):
        """Keep IK success from bypassing robot-path collision checks."""
        runtime = self.runtime
        point = runtime.robots.arms[0].tcp()[:3].copy()
        groups = [({"stage": "home"}, point[None], [0])]
        with (
            patch("cable_sim._episode_feasibility._target_groups", return_value=groups),
            patch("cable_sim._episode_feasibility._RobotProbe.penetration", return_value=0.01),
        ):
            result = check_workspace(runtime)
        self.assertEqual(result["status"], "failed_screen")
        self.assertTrue(all(t["reason"] == "path_collision" for t in result["groups"][0]["trials"]))

    def test_home_pose_passes_bounded_screen(self):
        """Accept an existing safe TCP pose without advancing the physical scene."""
        runtime = self.runtime
        point = runtime.robots.arms[0].tcp()[:3].copy()
        groups = [({"stage": "home"}, point[None], [0])]
        with patch("cable_sim._episode_feasibility._target_groups", return_value=groups):
            result = check_workspace(runtime)
        self.assertEqual(result["status"], "passed_screen", result)

    def test_rejected_removal_snapshot_is_not_promoted_to_initialized(self):
        """Preserve a saved rejection marker when restoring a removal state."""
        runtime = self.runtime
        original = copy.deepcopy(runtime.record.data["validation"])
        try:
            runtime.record.data["validation"]["status"] = "initialization_rejected"
            with tempfile.TemporaryDirectory() as directory:
                runtime.save_state(directory, "initial")
                runtime.restore_initial(Path(directory) / "initial.npz")
            self.assertEqual(runtime.record.data["validation"]["status"], "initialization_rejected")
        finally:
            runtime.record.data["validation"] = original

    def test_disabled_robots_are_not_reported_as_a_success(self):
        """Keep workspace coverage unmeasured when no robot is present."""
        result = check_workspace(SimpleNamespace(robots=None))
        self.assertEqual(result["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
