# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify that the Z task consumes resolved episode material samples."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cable_sim._harness_randomization import apply_intrinsic_config, uses_independent_reference
from cable_sim._residual_shape import sample_template
from cable_sim.data_cable import CableAssetConfig
from cable_sim.episodes import EpisodeGenerator, _sample
from cable_sim.examples.cable._routing_initialization import sample_random_placement

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from _harness_state import _snapshot, _state  # noqa: E402
from _harness_scene import Experiment  # noqa: E402


class TestHarnessMaterialSample(unittest.TestCase):
    @staticmethod
    def sample(seed):
        generator = EpisodeGenerator(ROOT / "src/cable_sim/configs/episodes/harness_core_randomized.json")
        # Exercise one USB-C profile; the authored uncertainty scales remain unchanged.
        generator.settings["cable"]["product"] = {"distribution": "constant", "value": "usb_cc_60w_pvc_1m_white"}
        generator.settings["plastic_history"]["enabled"] = False
        generator.settings["plasticity"]["mode"] = "bend"
        _, rng, _ = generator._sampling_context("routing", seed, "simple", None)
        return generator._wire(rng, 0, scene="routing")

    def test_sampling_is_seeded(self):
        """Reproduce a sample and vary material with its seed."""
        sample = self.sample(101)
        self.assertEqual(sample, self.sample(101))
        self.assertNotEqual(
            sample["config"]["cable"]["section_rigidities"], self.sample(102)["config"]["cable"]["section_rigidities"]
        )

    def test_invalid_intrinsic_options_do_not_silently_fall_back(self):
        """Reject incompatible reference settings and misspelled intrinsic fields."""
        cable = CableAssetConfig.load()
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            apply_intrinsic_config(cable, {"reference": {"natural_curve": [0, 0, 0]}})
        apply_intrinsic_config(cable, {"reference": {"natural_curvature_per_m": [1, 0, 0]}})
        self.assertTrue(uses_independent_reference(cable, "auto"))
        with self.assertRaisesRegex(ValueError, "Legacy"):
            uses_independent_reference(cable, "legacy")
        cable = CableAssetConfig.load()
        cable.data["cable"]["plasticity"].pop("yield_curvature_per_m", None)
        cable.data["cable"]["plasticity"].pop("hardening", None)
        apply_intrinsic_config(
            cable, {"plasticity": {"mode": "bend", "initial_plastic_curvature_per_m": [1.0, 0.0, 0.0]}}
        )
        with self.assertRaisesRegex(ValueError, "explicit material fields"):
            uses_independent_reference(cable, "auto")

    def test_prestrain_generator_preserves_material_yield_and_hardening(self):
        """Keep sampled constitutive values and save the independent history template."""
        sample = self.sample(101)
        scene = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        scene["cable_material_sample"] = sample
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.json", Path(directory) / "resolved.json"
            source.write_text(json.dumps(scene))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/sample_z_harness_prestrain.py"),
                    "--scene",
                    str(source),
                    "--seed",
                    "31",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(output.read_text())
            original, resolved = sample["config"]["cable"]["plasticity"], result["cable_intrinsic"]["plasticity"]
            self.assertEqual(resolved["yield_curvature_per_m"], original["yield_curvature_per_m"])
            self.assertEqual(resolved["hardening"], original["hardening"])
            self.assertEqual(resolved["mode"], "bend")
            self.assertEqual(resolved["initial_residual_shape"]["variation"]["degree"], 3)
            self.assertTrue(output.with_suffix(".json.attempts.jsonl").is_file())

    def test_explicit_natural_curvature_and_plastic_profile(self):
        """Apply intrinsic reference and initial history independently of loaded placement."""
        scene = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        scene["cable_intrinsic"] = {
            "reference": {"natural_curvature_per_m": [1.0, 0.0, 0.0]},
            "plasticity": {
                "mode": "bend",
                "yield_curvature_per_m": [20.0, 20.0, 20.0],
                "hardening": [0.05, 0.05, 0.05],
                "initial_plastic_curvature_profile": {
                    "s_fraction": [0.0, 1.0],
                    "curvature_per_m": [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]],
                },
            },
        }
        args = SimpleNamespace(
            segments=192,
            iterations=32,
            substeps=32,
            device="cpu",
            video=False,
            no_graph=True,
            pad_model="stock",
            joint_linear_stiffness=1e6,
            rigid_block_dim=32,
            control_file=None,
            replay_controls=None,
            settle_only=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            experiment = Experiment(scene, args)
            asset = experiment.asset
            self.assertEqual(experiment.initialization_info["reference_mode"], "independent")
            reference = asset.model.body_q.numpy()[asset.rod_bodies]
            self.assertLess(abs(float(np.dot(reference[0, 3:], reference[-1, 3:]))), 0.99)
            self.assertFalse(np.allclose(reference, asset.state.body_q.numpy()[asset.rod_bodies]))
            plastic = asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints]
            self.assertGreater(float(plastic[-2, 1]), float(plastic[1, 1]))
            self.assertGreater(float(plastic[1, 1]), 0)
            np.testing.assert_array_equal(
                _state(experiment)["rod_plastic_strain"], asset.state.vbd.cosserat_plastic.numpy()
            )
            snapshot = Path(directory) / "prestrain_snapshot.npz"
            _snapshot(experiment, snapshot)
            with np.load(snapshot) as recorded:
                np.testing.assert_array_equal(recorded["cosserat_plastic"], asset.state.vbd.cosserat_plastic.numpy())
            experiment.history_stream.close()
            experiment.viewer.close()

    def test_bspline_history_reaches_z_solver_without_moving_loaded_geometry(self):
        """Preserve the Z reset state while loading a resolved residual history."""
        sample = self.sample(101)
        settings = json.loads((ROOT / "src/cable_sim/configs/episodes/removal_helical.json").read_text())[
            "plastic_history"
        ]
        settings["radius_m"] = {"distribution": "constant", "value": 0.14}
        settings["pitch_m"] = {"distribution": "constant", "value": 0.04}
        settings["handedness"] = {"distribution": "constant", "value": 1}
        for key in ("radius_ratio", "pitch_ratio", "axis_ratio"):
            settings["local_variation"][key] = {"distribution": "constant", "value": 0.05}
        scene = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        scene["cable_material_sample"] = copy.deepcopy(sample)
        residual_sample = copy.deepcopy(sample)
        residual_sample["config"]["cable"]["plasticity"]["initial_residual_shape"] = sample_template(
            np.random.default_rng(137), scene["initialization"]["length_m"], settings, _sample
        )
        args = SimpleNamespace(
            segments=192,
            iterations=32,
            substeps=32,
            device="cpu",
            video=False,
            no_graph=True,
            pad_model="stock",
            joint_linear_stiffness=1e6,
            rigid_block_dim=32,
            control_file=None,
            replay_controls=None,
            settle_only=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory) / "legacy"
            baseline = Experiment(copy.deepcopy(scene), args)
            loaded = baseline.asset.state.body_q.numpy().copy()
            baseline.history_stream.close()
            baseline.viewer.close()
            scene["cable_material_sample"] = residual_sample
            args.output = Path(directory) / "residual"
            experiment = Experiment(scene, args)
            asset = experiment.asset
            np.testing.assert_allclose(asset.state.body_q.numpy(), loaded, atol=1e-6)
            self.assertFalse(np.allclose(asset.model.body_q.numpy()[asset.rod_bodies], loaded[asset.rod_bodies]))
            residual = asset._initial_residual_shape
            self.assertIsNotNone(residual)
            expected = np.asarray(residual["plastic_angles_rad"])
            self.assertGreater(float(np.max(np.abs(expected))), 0.001)
            np.testing.assert_allclose(
                asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints], expected, atol=1e-7
            )
            np.testing.assert_array_equal(
                asset.output.vbd.cosserat_plastic.numpy(), asset.state.vbd.cosserat_plastic.numpy()
            )
            np.testing.assert_array_equal(
                _state(experiment)["rod_plastic_strain"], asset.state.vbd.cosserat_plastic.numpy()
            )
            reference = asset.model.body_q.numpy().copy()
            prestrain = asset.state.vbd.cosserat_plastic.numpy().copy()
            for _ in range(3):
                experiment.substep()
            self.assertTrue(np.isfinite(asset.state.body_q.numpy()).all())
            self.assertTrue(np.isfinite(asset.state.body_qd.numpy()).all())
            np.testing.assert_array_equal(
                _state(experiment)["rod_plastic_strain"], asset.state.vbd.cosserat_plastic.numpy()
            )
            experiment.history_stream.close()
            experiment.viewer.close()
            flat = copy.deepcopy(residual_sample)
            variation = flat["config"]["cable"]["plasticity"]["initial_residual_shape"]["variation"]
            variation.update(radius_ratio=0.0, pitch_ratio=0.0, axis_ratio=0.0)
            scene["cable_material_sample"] = flat
            args.output = Path(directory) / "without_local_variation"
            comparison = Experiment(scene, args)
            np.testing.assert_allclose(comparison.asset.state.body_q.numpy(), loaded, atol=1e-6)
            np.testing.assert_allclose(comparison.asset.model.body_q.numpy(), reference, atol=1e-6)
            self.assertGreater(
                float(np.max(np.abs(comparison.asset.state.vbd.cosserat_plastic.numpy() - prestrain))), 1e-5
            )
            comparison.history_stream.close()
            comparison.viewer.close()

    def test_initial_shape_trace_preserves_sampling(self):
        """Record every rejection without changing the sampled curve or RNG."""
        scene = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        cable = CableAssetConfig.load()
        cable.data["cable"].update(length_m=scene["initialization"]["length_m"], segments=96)
        attempts = []
        traced, traced_info = sample_random_placement(
            cable, scene["initialization"], seed=202611110004, board_top_m=0.76, diagnostics=attempts
        )
        plain, plain_info = sample_random_placement(cable, scene["initialization"], seed=202611110004, board_top_m=0.76)
        np.testing.assert_array_equal(traced, plain)
        self.assertEqual(traced_info, plain_info)
        self.assertEqual(len(attempts), traced_info["sampled_shape"]["sampling_attempt"] + 1)
        self.assertGreater(len(attempts), 1)
        self.assertNotEqual(attempts[0]["reason"], "accepted")
        self.assertEqual(attempts[-1]["reason"], "accepted")
        self.assertEqual(len(attempts[0]["points_local_m"]), 97)

    def test_sample_reaches_z_model_and_solver(self):
        """Read sampled mass, friction and constitutive values from the model."""
        sample = self.sample(101)
        scene = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        scene["cable_material_sample"] = copy.deepcopy(sample)
        args = SimpleNamespace(
            segments=192,
            iterations=32,
            substeps=32,
            device="cpu",
            video=False,
            no_graph=True,
            pad_model="stock",
            joint_linear_stiffness=1e6,
            rigid_block_dim=32,
            control_file=None,
            replay_controls=None,
            settle_only=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            experiment = Experiment(scene, args)
            asset, source = experiment.asset, sample["config"]
            index = len(asset.rod_bodies) // 2
            rod, shape, joint = asset.rod_bodies[index], asset.rod_shapes[index], asset.material_joints[index]
            self.assertAlmostEqual(
                float(asset.model.body_mass.numpy()[rod]),
                source["cable"]["linear_density_kg_m"] * asset.lengths[index],
                delta=1e-8,
            )
            self.assertAlmostEqual(
                float(asset.model.shape_material_mu.numpy()[shape]), source["simulation"]["friction"], delta=1e-6
            )
            angular = asset.solver._cosserat.angular_stiffness.numpy()[joint]
            h = (asset.lengths[index - 1] + asset.lengths[index]) / 2
            expected = source["cable"]["section_rigidities"]["bend_axes_Nm2"][0] / h
            self.assertAlmostEqual(float(angular[0]), expected, delta=1e-6)
            np.testing.assert_allclose(
                asset.solver._cosserat.hardening.numpy()[joint], source["cable"]["plasticity"]["hardening"], atol=1e-7
            )
            self.assertEqual(asset.solver.cosserat_plasticity_mode.value, source["cable"]["plasticity"]["mode"])
            self.assertEqual(experiment.initialization_info["seed"], scene["seed"])
            experiment.history_stream.close()
            experiment.viewer.close()


if __name__ == "__main__":
    unittest.main()
