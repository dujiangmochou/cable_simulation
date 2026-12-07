# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify helical residual geometry, constitutive consistency and saved-state transfer."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._episode_diagnostics import episode_observation, summarize_randomization
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim._residual_response import measure_strain
from cable_sim._residual_shape import bspline, resolve_shape, sample_template
from cable_sim.cable_library import CableLibrary, _loaded_frames
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord, _sample

_PROFILE = Path(__file__).parents[1] / "configs/episodes/removal_helical_train.json"


def residual_config(*, segments=48, variation=0.0):
    """Build a deterministic two-metre helix without changing legacy material presets."""
    generator = EpisodeGenerator(_PROFILE)
    config = generator.library.load("usb_cc_60w_pvc_1m_white")
    c = config.data["cable"]
    c.update(length_m=2.0, segments=segments)
    c["reference"]["natural_curvature_per_m"] = [0, 0, 0]
    c["plasticity"].update(copy.deepcopy(generator.settings["plasticity"]))
    c["plasticity"].update(mode="bend", initial_plastic_curvature_per_m=[0, 0, 0])
    settings = copy.deepcopy(generator.settings["plastic_history"])
    settings["radius_m"] = {"distribution": "constant", "value": 0.14}
    settings["pitch_m"] = {"distribution": "constant", "value": 0.04}
    settings["handedness"] = {"distribution": "constant", "value": 1}
    for key in ("radius_ratio", "pitch_ratio", "axis_ratio"):
        settings["local_variation"][key] = {"distribution": "constant", "value": variation}
    c["plasticity"]["initial_residual_shape"] = sample_template(np.random.default_rng(137), 2.0, settings, _sample)
    # Isolate the prescribed residual state from frictional resistance in free-space tests.
    c["internal_friction"] = {"curvature_envelope_per_m": 0, "transition_curvature_per_m": 0}
    config.validate()
    return config


def fitted_coil(points):
    """Fit a cylinder radius and per-turn axial rise for regular-helix convergence checks."""
    points = np.asarray(points)
    x, y = points[:, 0], points[:, 1]
    fit = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)[0]
    center = fit[:2]
    radius = float(np.sqrt(fit[2] + center @ center))
    phase = np.unwrap(np.arctan2(y - center[1], x - center[0]))
    rise = np.linalg.lstsq(np.c_[phase, np.ones(len(phase))], points[:, 2], rcond=None)[0][0]
    return radius, float(2 * np.pi * rise)


class TestResidualShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Keep physical probes on CPU and suppress routine module loading messages."""
        wp.config.log_level = wp.LOG_WARNING

    def test_bspline_preserves_constants_endpoints_and_bounds(self):
        """Preserve the convex envelope and reproduce a cubic Bezier segment with four controls."""
        u = np.linspace(0, 1, 101)
        np.testing.assert_allclose(bspline(np.ones(7), u), 1, atol=1e-14)
        controls = np.array([0.2, -0.3, 0.8, 0.4])
        expected = (
            (1 - u) ** 3 * controls[0]
            + 3 * (1 - u) ** 2 * u * controls[1]
            + 3 * (1 - u) * u * u * controls[2]
            + u**3 * controls[3]
        )
        values = bspline(controls, u)
        np.testing.assert_allclose(values, expected, atol=1e-14)
        self.assertEqual(values[0], controls[0])
        self.assertEqual(values[-1], controls[-1])
        self.assertGreaterEqual(values.min(), controls.min())
        self.assertLessEqual(values.max(), controls.max())

    def test_regular_coil_has_pitch_zero_material_twist_and_exact_segment_lengths(self):
        """Recover a three-dimensional helix while retaining zero plastic twist and free endpoint anchors."""
        config = residual_config()
        result = resolve_shape(config, _loaded_frames)
        radius, pitch = fitted_coil(result["points_m"])
        self.assertAlmostEqual(radius, 0.14, delta=0.001)
        self.assertAlmostEqual(pitch, 0.04, delta=0.001)
        self.assertGreater(np.ptp(np.asarray(result["points_m"])[:, 2]), 0.08)
        angles = np.asarray(result["plastic_angles_rad"])
        np.testing.assert_array_equal(angles[:, 2], 0)
        np.testing.assert_array_equal(angles[[0, -1]], 0)
        self.assertGreater(float(np.std(angles[1:-1, :2])), 0.01)
        self.assertLess(result["diagnostics"]["maximum_segment_length_error_m"], 1e-12)
        expected_turns = 2.0 / np.hypot(2 * np.pi * 0.14, 0.04)
        self.assertAlmostEqual(result["diagnostics"]["nominal_turns"], expected_turns)

    def test_actual_solver_strain_matches_prescribed_plastic_angles(self):
        """Check angular and linear consistency against the production finite-rotation kernel."""
        config = residual_config(segments=24, variation=0.05)
        target = resolve_shape(config, _loaded_frames)
        asset = CableLibrary().create(config, initial_points=target["points_m"], ground=False, gravity=0, device="cpu")
        error = measure_strain(asset)
        self.assertLess(error["maximum_elastic_angle_rad"], 3e-6, error)
        self.assertLess(error["maximum_anchor_gap_m"], 3e-7, error)
        self.assertLess(error["maximum_elastic_moment_Nm"], 1e-7, error)
        np.testing.assert_allclose(
            asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints], target["plastic_angles_rad"], atol=1e-7
        )
        initial = asset.state.body_q.numpy().copy()
        for _ in range(60):
            asset.state.clear_forces()
            asset.step(1 / 2400)
        self.assertLess(float(np.max(np.linalg.norm(asset.state.body_q.numpy()[:, :3] - initial[:, :3], axis=1))), 5e-5)

    def test_coil_geometry_converges_when_resampling_the_template(self):
        """Reduce regular-helix radius and pitch error when refining the rod discretization."""
        errors = []
        for n in (24, 48, 96):
            result = resolve_shape(residual_config(segments=n), _loaded_frames)
            radius, pitch = fitted_coil(result["points_m"])
            errors.append(abs(radius - 0.14) + abs(pitch - 0.04))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])

    def test_invalid_reference_and_conflicting_plastic_profiles_are_rejected(self):
        """Reject double-counted rest curvature, extra plastic sources and unsupported twist mode."""
        for change in ("reference", "profile", "mode"):
            config = residual_config()
            if change == "reference":
                config.data["cable"]["reference"]["natural_curvature_per_m"] = [0.1, 0, 0]
            elif change == "profile":
                config.data["cable"]["plasticity"]["initial_plastic_curvature_profile"] = {
                    "s_fraction": [0, 1],
                    "curvature_per_m": [[0, 1, 0]] * 2,
                }
            else:
                config.data["cable"]["plasticity"]["mode"] = "bend-twist"
            with self.subTest(change=change), self.assertRaises(ValueError):
                config.validate()

    def test_overlapping_turns_and_underresolved_bends_are_rejected(self):
        """Reject crossing cable tubes and bends exceeding the finite-angle sampling envelope."""
        config = residual_config()
        config.data["cable"]["plasticity"]["initial_residual_shape"]["pitch_m"] = 0.001
        with self.assertRaisesRegex(ValueError, "clearance"):
            resolve_shape(config, _loaded_frames)
        config = residual_config(segments=12)
        with self.assertRaisesRegex(ValueError, "joint-angle"):
            resolve_shape(config, _loaded_frames)

    def test_randomization_does_not_change_placement_or_hardening(self):
        """Keep loaded poses and fixed hardening when only the residual stream changes."""
        generator = EpisodeGenerator(_PROFILE)
        a = generator.generate("removal", 101)
        b = generator.generate("removal", 101, sub_seeds={"plastic_history": 847})
        self.assertEqual(a.data["placement_order"], b.data["placement_order"])
        for x, y in zip(a.data["wires"], b.data["wires"], strict=True):
            self.assertEqual(x["initial_points_m"], y["initial_points_m"])
            self.assertEqual(x["initial_twist_rad"], y["initial_twist_rad"])
            self.assertEqual(x["config"]["cable"]["plasticity"]["hardening"], [0.05] * 3)
            self.assertNotEqual(x["plastic_history"]["template"], y["plastic_history"]["template"])

    def test_snapshot_and_cut_preserve_residual_state(self):
        """Retain prescribed plastic offsets across shared assembly, cutting and saved-state replay."""
        generator = EpisodeGenerator(_PROFILE)
        generator.settings["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
        generator.settings["difficulty"]["simple"]["cut_budget"] = 1
        generator.settings["simulation"]["segments_per_m"] = 24
        generator.settings["robots"]["enabled"] = False
        record = generator.generate("removal", 101)
        runtime = EpisodeRuntime(record, device="cpu", initialize=False)
        plastic = runtime.asset.state.vbd.cosserat_plastic.numpy().copy()
        diagnostics = runtime.diagnostics()["residual_shapes"]
        self.assertEqual(len(diagnostics), 3)
        self.assertTrue(all(d["maximum_added_plastic_angle_rad"] == 0 for d in diagnostics))
        with tempfile.TemporaryDirectory() as directory:
            record.save(Path(directory) / "episode.json")
            runtime.save_state(directory, "initial")
            loaded = EpisodeRecord.load(Path(directory) / "episode.json")
            restored = EpisodeRuntime(loaded, device="cpu", initial_state=Path(directory) / "initial.npz")
            np.testing.assert_array_equal(restored.asset.state.vbd.cosserat_plastic.numpy(), plastic)
            self.assertEqual(loaded.physics_fingerprint, record.physics_fingerprint)
        length = runtime.controllers[0].topology.length
        runtime.cut_connection(0, 0.5 * length)
        after = runtime.asset.state.vbd.cosserat_plastic.numpy()
        np.testing.assert_array_equal(after[: len(plastic)], plastic)
        runtime.diagnostics()

    def test_sampled_templates_do_not_count_as_physics_initializations(self):
        """Report valid sampled shapes while leaving unmeasured physical acceptance rates undefined."""
        record = EpisodeGenerator(_PROFILE).generate("removal", 101)
        observation = {
            "scene": "removal",
            "difficulty": "simple",
            "status": "geometry_candidate",
            **episode_observation(record),
        }
        group = summarize_randomization([observation], [], [record.data["resolved_config"]])["groups"][0]
        self.assertEqual(group["residual_shapes"]["valid_templates"], len(record.data["wires"]))
        self.assertEqual(group["residual_shapes"]["measured"], 0)


if __name__ == "__main__":
    unittest.main()
