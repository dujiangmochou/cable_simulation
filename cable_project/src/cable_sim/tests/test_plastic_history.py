# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check residual bend sampling, material transfer and free release response."""

import copy
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import rotate
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.cable_library import CableLibrary
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord, _plastic_history


class TestPlasticHistory(unittest.TestCase):
    def setUp(self):
        """Use short CPU rods and deterministic three-cable records."""
        wp.config.log_level = wp.LOG_WARNING
        self.library = CableLibrary()

    def config(self):
        """Return a straight natural reference with a spatial bend history."""
        config = self.library.load("usb_cc_60w_pvc_1m_white")
        config.data["cable"]["segments"] = 12
        config.data["cable"]["reference"]["natural_curvature_per_m"] = [0, 0, 0]
        config.data["cable"]["internal_friction"] = {"curvature_envelope_per_m": 0, "transition_curvature_per_m": 0}
        config.data["cable"]["plasticity"].update(
            mode="bend",
            yield_curvature_per_m=[100, 100, 100],
            initial_plastic_curvature_per_m=[0, 0, 0],
            initial_plastic_curvature_profile={
                "s_fraction": [0, 0.25, 0.75, 1],
                "curvature_per_m": [[0, 6, 0], [0, 3, 0], [0, -3, 0], [0, -6, 0]],
            },
        )
        return config

    def record(self):
        """Generate a small removal without altering the production default count."""
        generator = EpisodeGenerator()
        generator.settings["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
        generator.settings["robots"]["enabled"] = False
        return generator.generate("removal", 101)

    def test_profile_interpolates_by_material_coordinate(self):
        """Preserve bend density when changing cell count and adding constant history."""
        for count in (12, 20):
            config = self.config()
            config.data["cable"]["segments"] = count
            config.data["cable"]["plasticity"]["initial_plastic_curvature_per_m"] = [1, 0, 0]
            asset = self.library.create(config, device="cpu", ground=False, gravity=0)
            dual = np.r_[asset.lengths[0] / 2, (asset.lengths[:-1] + asset.lengths[1:]) / 2, asset.lengths[-1] / 2]
            profile = config.data["cable"]["plasticity"]["initial_plastic_curvature_profile"]
            expected = np.c_[
                np.ones(count + 1),
                np.interp(
                    np.linspace(0, 1, count + 1), profile["s_fraction"], np.array(profile["curvature_per_m"])[:, 1]
                ),
                np.zeros(count + 1),
            ]
            for state in (asset.state, asset.output):
                np.testing.assert_allclose(
                    state.vbd.cosserat_plastic.numpy()[asset.material_joints], dual[:, None] * expected, atol=1e-7
                )
            self.assertLess(float(np.ptp(asset.model.body_q.numpy()[asset.rod_bodies, 1])), 1e-7)

    def test_invalid_profiles_rejected(self):
        """Reject malformed coordinates, nonfinite bends and incompatible solver modes."""
        config = self.config()
        for profile in (
            {"s_fraction": [0.1, 1], "curvature_per_m": [[0, 1, 0]] * 2},
            {"s_fraction": [0, 0, 1], "curvature_per_m": [[0, 1, 0]] * 3},
            {"s_fraction": [0, 1], "curvature_per_m": [[0, np.nan, 0]] * 2},
            {"s_fraction": [0, 1], "curvature_per_m": [[0, 1]] * 2},
            {"s_fraction": [0, 1], "curvature_per_m": [[0, 0, 1]] * 2},
        ):
            with self.subTest(profile=profile):
                config.data["cable"]["plasticity"]["initial_plastic_curvature_profile"] = profile
                with self.assertRaises(ValueError):
                    config.validate()
        config = self.config()
        config.data["cable"]["plasticity"]["mode"] = "off"
        with self.assertRaisesRegex(ValueError, "enabled plasticity"):
            config.validate()

    def test_sampling_is_reproducible_and_separate_from_placement(self):
        """Retain sampled memory when only the placement stream changes."""
        generator = EpisodeGenerator()
        generator.settings["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
        original = generator.generate("removal", 101)
        repeated = generator.generate("removal", 101)
        moved = generator.generate("removal", 101, sub_seeds={"initialization": 321})
        rebent = generator.generate("removal", 101, sub_seeds={"plastic_history": 555})
        self.assertEqual(original.fingerprint, repeated.fingerprint)
        for a, b, c in zip(original.data["wires"], moved.data["wires"], rebent.data["wires"], strict=True):
            self.assertEqual(a["config"]["cable"]["plasticity"], b["config"]["cable"]["plasticity"])
            self.assertNotEqual(a["initial_points_m"], b["initial_points_m"])
            self.assertEqual(a["initial_points_m"], c["initial_points_m"])
            self.assertEqual(a["config"]["cable"]["length_m"], c["config"]["cable"]["length_m"])
            self.assertNotEqual(a["config"]["cable"]["plasticity"], c["config"]["cable"]["plasticity"])
            self.assertEqual(a["config"]["cable"]["plasticity"]["mode"], "bend")
            profile = np.array(
                a["config"]["cable"]["plasticity"]["initial_plastic_curvature_profile"]["curvature_per_m"]
            )
            self.assertGreater(float(np.linalg.norm(profile[:, :2], axis=1).max()), 0)
        generator.settings["plastic_history"]["enabled"] = False
        legacy = generator.generate("removal", 101)
        self.assertTrue(all("plastic_history" not in w for w in legacy.data["wires"]))
        self.assertTrue(all(w["config"]["cable"]["plasticity"]["mode"] == "off" for w in legacy.data["wires"]))
        routing = EpisodeGenerator().generate("routing", 101)
        self.assertTrue(all("plastic_history" not in w for w in routing.data["wires"]))

    def test_three_modes_have_distinct_material_profiles(self):
        """Distinguish unstructured bends, constant coiling and isolated bend zones."""
        settings = EpisodeGenerator().settings["plastic_history"]
        for kind in ("irregular", "coil", "kinked"):
            settings["shape"] = {"distribution": "constant", "value": kind}
            profile, details = _plastic_history(np.random.default_rng(2718), 2.0, settings)
            repeated = _plastic_history(np.random.default_rng(2718), 2.0, settings)
            self.assertEqual((profile, details), repeated)
            s = np.asarray(profile["s_fraction"])
            bends = np.asarray(profile["curvature_per_m"])
            self.assertEqual((s[0], s[-1]), (0, 1))
            self.assertTrue(np.all(np.diff(s) > 0))
            np.testing.assert_array_equal(bends[:, 2], 0)
            magnitude = np.linalg.norm(bends[:, :2], axis=1)
            if kind == "coil":
                np.testing.assert_allclose(magnitude, 1 / details["bend_radius_m"])
                np.testing.assert_allclose(bends, np.tile(bends[0], (len(bends), 1)))
            elif kind == "irregular":
                self.assertGreater(float(np.std(magnitude)), 0.1)
                directions = np.unwrap(np.arctan2(bends[:, 1], bends[:, 0]))
                self.assertGreater(float(np.ptp(directions)), 1.0)
            else:
                self.assertGreater(float(np.mean(magnitude < 1e-8)), 0.15)
                for center, angle, direction in zip(
                    details["bend_positions_m"], details["bend_angles_rad"], details["bend_directions_rad"], strict=True
                ):
                    inside = np.abs(s * 2 - center) <= details["bend_width_m"] / 2 + 1e-12
                    # The integrated curvature should give the requested local
                    # residual bend angle, with straight material between zones.
                    local_s = s[inside] * 2
                    local_bends = bends[inside, :2]
                    rotation = np.sum(np.diff(local_s)[:, None] * (local_bends[1:] + local_bends[:-1]) / 2, axis=0)
                    np.testing.assert_allclose(
                        rotation, angle * np.array([np.cos(direction), np.sin(direction)]), atol=0.01
                    )

    def test_calls_sample_all_three_modes(self):
        """Choose all three modes with the configured equal probability."""
        settings = EpisodeGenerator().settings["plastic_history"]
        rng = np.random.default_rng(9173)
        counts = dict.fromkeys(("irregular", "coil", "kinked"), 0)
        for _ in range(600):
            _, details = _plastic_history(rng, 2.0, settings)
            counts[details["shape"]] += 1
        for count in counts.values():
            self.assertAlmostEqual(count / 600, 1 / 3, delta=0.06)

    def test_each_mode_accepts_only_its_own_parameters(self):
        """Sample current modes without requiring the legacy wave parameters."""
        settings = EpisodeGenerator().settings["plastic_history"]
        for kind, parameters in (
            ("irregular", ("bend_radius_m", "correlation_length_m")),
            ("coil", ("bend_radius_m",)),
            ("kinked", ("bend_spacing_m", "bend_width_m", "bend_angle_rad")),
        ):
            minimal = {name: settings[name] for name in parameters}
            minimal["shape"] = {"distribution": "constant", "value": kind}
            profile, details = _plastic_history(np.random.default_rng(2718), 2.0, minimal)
            self.assertEqual(details["shape"], kind)
            self.assertTrue(np.isfinite(profile["curvature_per_m"]).all())

    def test_modes_leave_sampled_positions_and_material_frames_identical(self):
        """Change only material history when selecting a mode or disabling it."""
        generator = EpisodeGenerator()
        generator.settings["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
        generator.settings["robots"]["enabled"] = False
        records, poses, histories = [], [], []
        for kind in ("irregular", "coil", "kinked", "off"):
            generator.settings["plastic_history"]["enabled"] = kind != "off"
            if kind != "off":
                generator.settings["plastic_history"]["shape"] = {"distribution": "constant", "value": kind}
            record = generator.generate("removal", 101)
            runtime = EpisodeRuntime(record, device="cpu", initialize=False)
            records.append(record)
            poses.append(runtime.asset.state.body_q.numpy().copy())
            histories.append(runtime.asset.state.vbd.cosserat_plastic.numpy().copy())
        for record, positions in zip(records[1:], poses[1:], strict=True):
            np.testing.assert_array_equal(positions, poses[0])
            self.assertEqual(record.data["placement_order"], records[0].data["placement_order"])
            self.assertEqual(record.data.get("initialization_process"), records[0].data.get("initialization_process"))
            for a, b in zip(record.data["wires"], records[0].data["wires"], strict=True):
                self.assertEqual(a["initial_points_m"], b["initial_points_m"])
                self.assertEqual(a["initial_twist_rad"], b["initial_twist_rad"])
        for left, right in pairwise(histories):
            self.assertGreater(float(np.max(np.abs(left - right))), 0.01)

    def test_saved_profiles_change_physics_fingerprint(self):
        """Persist resolved memory and reject snapshots with different residual bends."""
        record = self.record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            record.save(path)
            self.assertEqual(record.fingerprint, EpisodeRecord.load(path).fingerprint)
        changed = EpisodeRecord(record.data)
        changed.data["wires"][0]["config"]["cable"]["plasticity"]["initial_plastic_curvature_profile"][
            "curvature_per_m"
        ][0][0] += 1
        self.assertNotEqual(record.physics_fingerprint, changed.physics_fingerprint)

    def test_shared_runtime_and_snapshot_preserve_profile(self):
        """Carry every cable's residual history into the shared solver and exact replay."""
        record = self.record()
        runtime = EpisodeRuntime(record, device="cpu", initialize=False)
        for wire, view in zip(record.data["wires"], runtime.views, strict=True):
            profile = wire["config"]["cable"]["plasticity"]["initial_plastic_curvature_profile"]
            dual = np.r_[view.lengths[0] / 2, (view.lengths[:-1] + view.lengths[1:]) / 2, view.lengths[-1] / 2]
            values = np.array(profile["curvature_per_m"])
            expected = np.column_stack(
                [np.interp(view.rest_s / view.rest_s[-1], profile["s_fraction"], values[:, axis]) for axis in range(3)]
            )
            np.testing.assert_allclose(
                runtime.asset.state.vbd.cosserat_plastic.numpy()[view.material_joints],
                dual[:, None] * expected,
                atol=1e-7,
            )
        with tempfile.TemporaryDirectory() as directory:
            runtime.save_state(directory, "initial")
            expected = runtime.asset.state.vbd.cosserat_plastic.numpy().copy()
            runtime.asset.state.vbd.cosserat_plastic.zero_()
            runtime.restore_initial(Path(directory) / "initial.npz")
            np.testing.assert_array_equal(runtime.asset.state.vbd.cosserat_plastic.numpy(), expected)

    def test_cut_preserves_spatial_history_on_every_cable(self):
        """Keep sampled residual strains when a shared cable model is split."""
        record = self.record()
        for index, wire in enumerate(record.data["wires"]):
            cable = wire["config"]["cable"]
            cable["segments"] = 12
            wire["initial_points_m"] = np.c_[
                np.linspace(-cable["length_m"] / 2, cable["length_m"] / 2, 13),
                np.full(13, index * 0.2),
                np.full(13, 1.2 + index * 0.15),
            ].tolist()
        runtime = EpisodeRuntime(record, device="cpu", initialize=False)
        before = runtime.asset.state.vbd.cosserat_plastic.numpy().copy()
        self.assertGreater(float(np.std(before[:, :2])), 0.01)
        controller = runtime.controllers[1]
        runtime.aim_scissors(1, controller.topology.length * 0.4)
        poses = runtime.asset.state.body_q.numpy()
        controller._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), runtime.tool.angle)
        controller._previous_cable = poses.copy()
        runtime.tool.command(angle=-0.2)
        events = controller._detect(poses)
        self.assertEqual(len(events), 1)
        self.assertTrue(controller.topology.apply(events[0]))
        runtime._sync(controller.asset)
        self.assertEqual(len(runtime.fragments(1)), 2)
        for state in (runtime.asset.state, runtime.asset.output):
            np.testing.assert_array_equal(state.vbd.cosserat_plastic.numpy(), before)

    def test_same_straight_placement_releases_to_different_shapes(self):
        """Make residual bends affect free dynamics with identical initial poses."""
        config = self.config()
        config.data["cable"]["plasticity"]["initial_plastic_curvature_profile"]["curvature_per_m"] = [[0, 6, 0]] * 4
        control = copy.deepcopy(config)
        control.data["cable"]["plasticity"].pop("initial_plastic_curvature_profile")
        assets = [
            self.library.create(c, device="cpu", ground=False, gravity=0, use_graph=True) for c in (control, config)
        ]
        np.testing.assert_array_equal(assets[0].state.body_q.numpy(), assets[1].state.body_q.numpy())
        initial_history = assets[1].state.vbd.cosserat_plastic.numpy().copy()
        changes = []
        for asset in assets:
            initial = asset.state.body_q.numpy()[asset.rod_bodies, :3].copy()
            for _ in range(1200):
                asset.state.clear_forces()
                asset.step(1 / 2400)
            asset.solver.check_cosserat_status()
            final = asset.state.body_q.numpy()[asset.rod_bodies, :3]
            self.assertTrue(np.isfinite(final).all())
            changes.append(float(np.linalg.norm(final - initial, axis=1).mean()))
        self.assertLess(changes[0], 1e-6)
        self.assertGreater(changes[1], 1e-3)
        np.testing.assert_array_equal(assets[1].state.vbd.cosserat_plastic.numpy(), initial_history)
        # Tangents must actually rotate, beyond a rigid-body translation.
        tangent = rotate(assets[1].state.body_q.numpy()[assets[1].rod_bodies, 3:], [0, 0, 1])
        self.assertGreater(float(np.linalg.norm(tangent - tangent.mean(0), axis=1).mean()), 0.01)
