# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Z fixture and insertion-target randomization end to end."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cable_sim._harness_geometry_randomization import sample_geometry, validate_geometry

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from _harness_scene import Experiment  # noqa: E402


class TestHarnessGeometryRandomization(unittest.TestCase):
    def setUp(self):
        self.stock = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        self.options = {
            "seed": 123,
            "fixture_translation_m": 0.005,
            "fixture_yaw_deg": 5.0,
            "target_translation_m": 0.005,
        }

    def scene(self, **changes):
        options = self.options | changes
        geometry = sample_geometry(self.stock, **options)
        scene = copy.deepcopy(self.stock)
        scene["return_to_initial_pose"] = True
        scene.update({key: value for key, value in geometry.items() if key != "subseeds"})
        return scene, geometry

    def test_seed_ranges_and_independent_streams(self):
        scene, geometry = self.scene()
        self.assertEqual(geometry, self.scene()[1])
        self.assertNotEqual(geometry, self.scene(seed=124)[1])
        self.assertEqual(scene["layout"], self.scene(target_translation_m=0)[0]["layout"])
        self.assertEqual(
            scene["socket_position_m"], self.scene(fixture_translation_m=0, fixture_yaw_deg=0)[0]["socket_position_m"]
        )
        self.assertNotEqual(scene["socket_position_m"], self.stock["socket_position_m"])
        for actual, original in zip(scene["layout"]["fixtures"], self.stock["layout"]["fixtures"], strict=True):
            self.assertLessEqual(np.max(np.abs(np.subtract(actual["local_xy_m"], original["local_xy_m"]))), 0.005)
            self.assertLessEqual(abs(actual["yaw_deg"] - original["yaw_deg"]), 5)
        self.assertEqual(validate_geometry(scene, self.stock), geometry["subseeds"])


    def test_outside_board_is_not_silently_resampled(self):
        scene, _ = self.scene(fixture_translation_m=3, fixture_yaw_deg=0, target_translation_m=0)
        with self.assertRaisesRegex(ValueError, "Fixture leaves board boundary"):
            validate_geometry(scene, self.stock)
        scene, _ = self.scene(fixture_translation_m=0, fixture_yaw_deg=0, target_translation_m=3)
        with self.assertRaisesRegex(ValueError, "HARNESS_TARGET_CENTER_OUTSIDE_BOARD"):
            validate_geometry(scene, self.stock)

    def test_sampled_poses_reach_physical_model(self):
        scene, _ = self.scene()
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
            try:
                for fixture in scene["layout"]["fixtures"]:
                    name = fixture["id"]
                    pose = experiment.bench.fixture_pose(fixture)
                    np.testing.assert_allclose(experiment.bench.fixture_poses[name], pose, atol=1e-7)
                    index = experiment.bench.shapes[name]
                    np.testing.assert_allclose(experiment.asset.model.shape_transform.numpy()[index], pose, atol=1e-6)
                np.testing.assert_allclose(experiment.socket.pose[:3], scene["socket_position_m"], atol=1e-7)
                np.testing.assert_allclose(
                    experiment.asset.model.body_q.numpy()[experiment.socket.body], experiment.socket.pose, atol=1e-6
                )
            finally:
                experiment.history_stream.close()
                experiment.viewer.close()

