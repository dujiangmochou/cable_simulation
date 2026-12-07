# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check explicit catalog, count and material configuration contracts."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cable_sim._episode_config import load_settings
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.cable_library import CableLibrary
from cable_sim.episodes import CableCountSchedule, EpisodeGenerator, EpisodeRecord

_ROOT = Path(__file__).parents[1]
_PROFILES = _ROOT / "configs/episodes"


class TestEpisodeConfig(unittest.TestCase):
    def setUp(self):
        """Keep temporary profile files separate from shipped configurations."""
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write(self, settings, name="config.json"):
        """Persist a complete config in the temporary directory."""
        path = self.root / name
        path.write_text(json.dumps(settings))
        return path

    def core(self):
        """Return the flattened explicit three-to-five cable profile."""
        return load_settings(_PROFILES / "removal_core.json")

    def test_legacy_resolution_keeps_settings_and_random_sequence(self):
        """Report legacy overrides without rewriting saved inputs or consuming RNG."""
        generator = EpisodeGenerator()
        before = copy.deepcopy(generator.settings)
        plan = generator.resolve_config("removal")
        self.assertEqual(generator.settings, before)
        self.assertEqual(plan["config_schema_version"], 1)
        self.assertEqual(plan["wire_count"]["distribution"]["range"], [3, 40])
        self.assertEqual(plan["plasticity"]["base_mode"], "off")
        self.assertEqual(plan["plasticity"]["mode"], "bend")
        self.assertEqual(len(plan["compatibility_overrides"]), 2)
        # Resolution returns an independent snapshot, not mutable live settings.
        plan["generator_config"]["plasticity"]["mode"] = "off"
        plan["generator_config"]["removal"]["wire_count"]["range"] = [3, 3]
        self.assertEqual(generator.settings, before)
        a = generator.generate("removal", 101)
        b = EpisodeGenerator().generate("removal", 101)
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.physics_fingerprint, b.physics_fingerprint)
        self.assertNotIn("resolved_config", a.data)

    def test_core_count_has_one_source_at_every_difficulty(self):
        """Keep all Core levels within three to five cables with cutting disallowed."""
        generator = EpisodeGenerator(_PROFILES / "removal_core.json")
        seen = set()
        for difficulty in ("simple", "medium", "complex"):
            plan = generator.resolve_config("removal", difficulty=difficulty)
            self.assertEqual(plan["wire_count"]["distribution"]["range"], [3, 5])
            self.assertEqual(plan["plasticity"]["mode"], "bend")
            self.assertEqual(plan["compatibility_overrides"], [])
            self.assertEqual(generator.settings["difficulty"][difficulty]["cut_budget"], 0)
            for seed in range(50):
                count = generator.sample_wire_count("removal", seed, difficulty=difficulty)
                self.assertIn(count, (3, 4, 5))
                seen.add(count)
        self.assertEqual(seen, {3, 4, 5})
        self.assertFalse(generator.settings["reference_controller"]["auto_extract"])
        with self.assertRaisesRegex(ValueError, "for scene"):
            generator.generate("routing", 101)

    def test_extended_retains_distribution_and_batch_bands(self):
        """Retain the legacy Gaussian and quotas in the strict extended profile."""
        generator = EpisodeGenerator(_PROFILES / "removal_extended.json")
        legacy = EpisodeGenerator()
        actual = generator.settings["removal"]["wire_count"]
        expected = legacy.settings["removal"]["wire_count"]
        for key in ("distribution", "range", "mean", "standard_deviation", "batch_bands"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(CableCountSchedule(generator.settings, 10).quotas, [3, 5, 2])
        self.assertTrue(generator.settings["reference_controller"]["auto_extract"])

    def test_strict_rejects_shadow_counts_and_invalid_distributions(self):
        """Reject duplicate sources and noninteger or undersized count distributions."""
        settings = self.core()
        settings["difficulty"]["simple"]["wire_count"] = 3
        with self.assertRaisesRegex(ValueError, "Conflicting count sources"):
            EpisodeGenerator(self.write(settings))
        for spec in (
            {"distribution": "constant", "value": 2},
            {"distribution": "uniform_integer", "range": [3, 4.5]},
            {"distribution": "uniform", "range": [3, 5]},
        ):
            with self.subTest(spec=spec):
                settings = self.core()
                settings["removal"]["wire_count"] = spec
                with self.assertRaises(ValueError):
                    EpisodeGenerator(self.write(settings))

    def test_strict_rejects_implicit_plasticity_changes(self):
        """Reject history under off mode and disagreement between explicit modes."""
        for mode in ("off", "bend-twist"):
            settings = self.core()
            settings["plasticity"]["mode"] = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "conflicts"):
                EpisodeGenerator(self.write(settings))
        settings = self.core()
        settings["plastic_history"]["enabled"] = False
        settings["plasticity"]["mode"] = "off"
        generator = EpisodeGenerator(self.write(settings))
        self.assertEqual(generator.resolve_config("removal")["plasticity"]["mode"], "off")
        generator.settings["plasticity"]["initial_plastic_curvature_per_m"] = [1, 0, 0]
        with self.assertRaisesRegex(ValueError, "Nonzero initial plastic history"):
            generator.sample_wire_count("removal", 101)

    def test_templates_generate_only_selected_assets_and_replay_without_catalog(self):
        """Persist resolved template configs so replay does not resample their source."""
        generator = EpisodeGenerator(_PROFILES / "removal_core_templates.json")
        allowed = generator.resolve_config("removal")["catalog"]["allowed_ids"]
        self.assertEqual(len(generator.library.names), 44)
        record = generator.generate("removal", 101)
        self.assertTrue({w["product_id"] for w in record.data["wires"]} <= set(allowed))
        self.assertEqual(record.data["resolved_config"]["sampled_wire_count"], len(record.data["wires"]))
        self.assertEqual(record.data["generator_config"]["schema_version"], 2)
        self.assertNotIn("extends", record.data["generator_config"])
        path = self.root / "episode.json"
        record.save(path)
        with patch.object(CableLibrary, "load", side_effect=AssertionError("Replay must use saved configs")):
            restored = EpisodeRecord.load(path)
            for wire in restored.data["wires"]:
                restored.config(wire).validate()
        self.assertEqual(restored.fingerprint, record.fingerprint)
        self.assertEqual(restored.physics_fingerprint, record.physics_fingerprint)

    def test_template_record_builds_a_shared_physical_model(self):
        """Preserve template masses and history through shared assembly and a physical step."""
        generator = EpisodeGenerator(_PROFILES / "removal_core_templates.json")
        generator.settings["simulation"]["segments_per_m"] = 12
        generator.settings["simulation"]["iterations"] = 2
        generator.settings["robots"]["enabled"] = False
        record = generator.generate("removal", 101)
        with patch.object(CableLibrary, "load", side_effect=AssertionError("Use recorded configs")):
            runtime = EpisodeRuntime(record, device="cpu", initialize=False)
        expected_mass = 0.0
        for wire in record.data["wires"]:
            config = record.config(wire)
            c = config.data["cable"]
            expected_mass += c["length_m"] * c["linear_density_kg_m"]
            expected_mass += sum(config.connector(end)["mass_kg"] for end in (0, 1))
        material_bodies = [body for view in runtime.views for body in (*view.rod_bodies, *view.plug_bodies)]
        # Removal also contains a massive scissors tool; compare cable material only.
        self.assertAlmostEqual(
            float(runtime.asset.model.body_mass.numpy()[material_bodies].sum()), expected_mass, places=5
        )
        self.assertTrue(all(view.model is runtime.asset.model for view in runtime.views))
        self.assertTrue(np.any(runtime.asset.state.vbd.cosserat_plastic.numpy()))
        runtime.step(1 / 6000, monitor=False)
        self.assertTrue(np.isfinite(runtime.asset.state.body_q.numpy()).all())

    def test_strict_rejects_ambiguous_history_flags_and_initial_twist(self):
        """Reject string switches and twist history under bend-only material mode."""
        for value in ("false", 0):
            settings = self.core()
            settings["plastic_history"]["enabled"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "JSON boolean"):
                EpisodeGenerator(self.write(settings))
        settings = self.core()
        settings["plasticity"]["initial_plastic_curvature_per_m"] = [0, 0, 1]
        with self.assertRaisesRegex(ValueError, "plastic twist"):
            EpisodeGenerator(self.write(settings))

    def test_catalog_override_requires_matching_asset_ids(self):
        """Reject a mismatched catalog before drawing any cable geometries."""
        invalid = self.core()
        invalid["cable"]["product"] = {"distribution": "constant", "value": "not_in_catalog"}
        with self.assertRaisesRegex(ValueError, "Unknown cable.product IDs"):
            EpisodeGenerator(self.write(invalid), catalog="cable_templates")
        settings = self.core()
        settings["cable"]["product"] = {"distribution": "constant", "value": "usb_cc_60w_pvc_1m_white"}
        generator = EpisodeGenerator(self.write(settings), catalog="cable_templates")
        self.assertEqual(generator.resolve_config("removal")["catalog"]["allowed_ids"], ["usb_cc_60w_pvc_1m_white"])

    def test_mutated_catalog_is_not_silently_ignored(self):
        """Reject a changed catalog setting when the loaded library still uses the old catalog."""
        generator = EpisodeGenerator(_PROFILES / "removal_core.json")
        generator.settings["catalog"] = str(self.root)
        with self.assertRaisesRegex(ValueError, "catalog changed"):
            generator.generate("removal", 101)

    def test_legacy_explicit_catalog_is_recorded(self):
        """Record an opt-in catalog without changing default version-one records."""
        settings = json.loads((_PROFILES / "default.json").read_text())
        settings["cable"]["product"] = {"distribution": "constant", "value": "usb_cc_60w_pvc_1m_white"}
        settings["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
        generator = EpisodeGenerator(self.write(settings), catalog="cable_templates")
        record = generator.generate("removal", 101)
        self.assertEqual(record.data["resolved_config"]["catalog"]["allowed_ids"], ["usb_cc_60w_pvc_1m_white"])
        self.assertEqual(record.data["generator_config"]["schema_version"], 1)

    def test_relative_inheritance_preserves_catalog_origin_and_replaces_distribution(self):
        """Resolve inherited catalog paths beside their declaring file and detect cycles."""
        settings = self.core()
        settings["catalog"] = "external_catalog"
        parent = self.write(settings, "parent.json")
        child_dir = self.root / "child"
        child_dir.mkdir()
        child = child_dir / "profile.json"
        child.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "extends": "../parent.json",
                    "removal": {"wire_count": {"distribution": "constant", "value": 4}},
                }
            )
        )
        resolved = load_settings(child)
        self.assertEqual(resolved["catalog"], str(self.root / "external_catalog"))
        self.assertEqual(resolved["removal"]["wire_count"], {"distribution": "constant", "value": 4})
        parent.write_text(json.dumps({"schema_version": 2, "extends": "child/profile.json"}))
        with self.assertRaisesRegex(ValueError, "cycle"):
            load_settings(child)

    def test_resolve_only_cli_never_samples_or_initializes(self):
        """Write an effective plan from the CLI while forbidding generation and physics."""
        script = _ROOT.parents[1] / "scripts/generate_cable_episodes.py"
        spec = importlib.util.spec_from_file_location("generate_cable_episodes", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        argv = [
            str(script),
            "--config",
            str(_PROFILES / "removal_core.json"),
            "--resolve-only",
            "--output",
            str(self.root),
        ]
        with (
            patch("sys.argv", argv),
            patch.object(EpisodeGenerator, "generate", side_effect=AssertionError("Must not sample")),
            patch.object(module, "EpisodeRuntime", side_effect=AssertionError("Must not initialize physics")),
        ):
            module.main()
        report = json.loads((self.root / "resolved_config.json").read_text())
        self.assertEqual(len(report["plans"]), 1)
        self.assertEqual(report["plans"][0]["scene"], "removal")
        self.assertEqual(report["plans"][0]["wire_count"]["distribution"]["range"], [3, 5])
        self.assertFalse(list(self.root.rglob("episode.json")))


if __name__ == "__main__":
    unittest.main()
