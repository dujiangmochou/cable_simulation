# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check calibrated camera frames, measured attachment and synchronized records."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cable_sim._harness_cameras import HarnessCameraRecorder, load_rig, look_at_transform, world_transform

CONFIG = Path(__file__).parents[1] / "configs/skills/harness_cameras_v1.json"


class TestHarnessCameras(unittest.TestCase):
    def test_30_hz_routing_camera_frame_alignment(self):
        """Capture every 30 Hz control interval without changing its timestamp."""
        config = Path(__file__).parents[1] / "configs/skills/routing_bc_camera_30hz.json"
        self.assertEqual(load_rig(config)["stride"], 1)
        with tempfile.TemporaryDirectory() as directory:
            poses = np.array([[0, 0, 1, 0, 0, 0, 1]], dtype=float)
            experiment = SimpleNamespace(
                frame=3,
                time=3 / 30,
                args=SimpleNamespace(output=Path(directory)),
                asset=SimpleNamespace(state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: poses))),
                arms=SimpleNamespace(tcp=lambda i, state, poses: poses[0]),
            )

            class Renderer:
                def __call__(self, camera, transform, poses, time_s):
                    return np.zeros((224, 224, 3), dtype=np.uint8)

                def close(self):
                    pass

            recorder = HarnessCameraRecorder(experiment, config, renderer=Renderer())
            row = recorder.capture()
            self.assertEqual((row["control_frame"], row["time_s"]), (3, 3 / 30))
            recorder.close()

    def test_optical_frame_and_parent_composition(self):
        """Preserve optical handedness and roll under a moving measured TCP."""
        transform = look_at_transform([0, 0, -1], [0, 0, 0], [0, -1, 0])
        np.testing.assert_allclose(transform[:3, :3], np.eye(3))
        rig = load_rig(CONFIG)
        wrist = rig["cameras"][1]
        tcp = [[1, 2, 3, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]]
        result = world_transform(wrist, tcp)
        np.testing.assert_allclose(result[:3, 3], [0.90, 2, 2.94])
        np.testing.assert_allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(result[:3, :3]), 1)
        target = np.linalg.inv(result) @ np.r_[tcp[0][:3], 1]
        np.testing.assert_allclose(target[:2], 0, atol=1e-12)
        self.assertGreater(target[2], 0)

    def test_horizontal_intrinsics_and_board_coverage(self):
        """Project every board corner inside the configured external image."""
        camera = load_rig(CONFIG)["cameras"][0]
        inverse = np.linalg.inv(np.array(camera["T_parent_camera"]))
        intrinsic = np.array(camera["K"])
        for x in [-0.3001, 0.3001]:
            for y in [-0.3701, 0.1101]:
                point = (inverse @ [x, y, 0.76635, 1])[:3]
                pixel = intrinsic @ point / point[2]
                self.assertGreater(point[2], camera["near_m"])
                self.assertTrue(0 <= pixel[0] < camera["width"])
                self.assertTrue(0 <= pixel[1] < camera["height"])
        self.assertAlmostEqual(intrinsic[0, 0], intrinsic[1, 1])
        self.assertLess(camera["vertical_fov_deg"], camera["horizontal_fov_deg"])

    def test_reject_degenerate_camera_and_invalid_cadence(self):
        """Reject undefined orientations and capture rates that require interpolation."""
        with self.assertRaises(ValueError):
            look_at_transform([0, 0, 0], [0, 0, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            look_at_transform([0, 0, 0], [0, 0, 1], [0, 0, 1])
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(CONFIG.read_text())
            config["capture_hz"] = 24
            path = Path(directory) / "rig.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "divide"):
                load_rig(path)

    def test_capture_pairing_and_state_preservation(self):
        """Journal only complete synchronized views and preserve the measured state."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = json.loads(CONFIG.read_text())
            for camera in config["cameras"]:
                camera.update(width=32, height=18)
            path = root / "config.json"
            path.write_text(json.dumps(config))
            poses = np.array([[0, 0, 1, 0, 0, 0, 1]], dtype=float)
            original = poses.copy()
            experiment = SimpleNamespace(
                frame=1,
                time=1 / 60,
                args=SimpleNamespace(output=root),
                asset=SimpleNamespace(state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: poses))),
                arms=SimpleNamespace(tcp=lambda i, state, poses: poses[0]),
            )

            class Renderer:
                def __call__(self, camera, transform, poses, time_s):
                    return np.full((18, 32, 3), 123, dtype=np.uint8)

                def close(self):
                    pass

            recorder = HarnessCameraRecorder(experiment, path, renderer=Renderer())
            self.assertIsNone(recorder.capture())
            experiment.frame, experiment.time = 2, 2 / 60
            row = recorder.capture(phase="test")
            self.assertEqual(set(row["views"]), {"external", "wrist0", "wrist1"})
            self.assertEqual(row["control_frame"], 2)
            self.assertEqual(row["time_s"], 2 / 60)
            self.assertTrue(all((root / v["path"]).is_file() for v in row["views"].values()))
            np.testing.assert_array_equal(poses, original)
            with self.assertRaisesRegex(ValueError, "non-increasing"):
                recorder.capture()
            experiment.frame, experiment.time = 4, 0.5
            with self.assertRaisesRegex(ValueError, "disagree"):
                recorder.capture()
            recorder.close()
            recorder.close()
            self.assertEqual(len((root / "cameras/frames.jsonl").read_text().splitlines()), 1)
            malformed = copy.deepcopy(config)
            malformed["cameras"][0]["id"] = "../outside"
            path.write_text(json.dumps(malformed))
            with self.assertRaisesRegex(ValueError, "id"):
                load_rig(path)


if __name__ == "__main__":
    unittest.main()
