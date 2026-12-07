# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record synchronized diagnostic grasp attempts without advancing physics.

These files are not a success-filtered training dataset.  In particular,
the terminal result of the grasp skill alone is not a dataset success check.
"""

import json
from pathlib import Path

import numpy as np


class GraspAttemptRecorder:
    """Save measured inputs and the controller's applied targets each cycle."""

    def __init__(self, output, *, control_hz=60, capture_hz=None):
        capture_hz = control_hz if capture_hz is None else capture_hz
        if (
            not isinstance(control_hz, int)
            or not isinstance(capture_hz, int)
            or control_hz <= 0
            or capture_hz <= 0
            or control_hz % capture_hz
        ):
            raise ValueError("Capture rate must be a positive divisor of control_hz")
        self.control_hz = control_hz
        self.capture_hz = capture_hz
        self.output = Path(output) / "bc_attempt"
        self.output.mkdir(parents=True, exist_ok=False)
        self.states, self.actions, self.times, self.phases, self.frames = [], [], [], [], []
        self.near_frames = []
        self.wrist_frames = {"wrist0": [], "wrist1": []}

    def append(self, observation, command, phase, camera_row):
        if camera_row is None or camera_row["control_frame"] != observation["step_count"]:
            raise ValueError("Missing synchronized camera frame")
        if abs(camera_row["time_s"] - observation["time_s"]) > 1e-7:
            raise ValueError("Camera and observation timestamps disagree")
        q = np.asarray(observation["joint_q"][1], dtype=np.float32)
        action = np.asarray(
            [
                *command["joint_targets"][1],
                command["finger_bias_N"][1],
                *command["cartesian_forces_N"][1],
                *command["load_compensation_N"][1],
            ],
            dtype=np.float32,
        )
        if q.shape != (9,) or action.shape != (16,) or not np.isfinite(q).all() or not np.isfinite(action).all():
            raise ValueError("Invalid robot state or applied command")
        if self.times and observation["time_s"] <= self.times[-1]:
            raise ValueError("Non-increasing observation timestamp")
        self.states.append(q)
        self.actions.append(action)
        self.times.append(float(observation["time_s"]))
        self.phases.append(phase)
        self.frames.append(camera_row["views"]["external"]["path"])
        if "near" in camera_row["views"]:
            self.near_frames.append(camera_row["views"]["near"]["path"])
        elif self.near_frames:
            raise ValueError("Missing synchronized near camera frame")
        for camera_id, paths in self.wrist_frames.items():
            if camera_id in camera_row["views"]:
                paths.append(camera_row["views"][camera_id]["path"])
            elif paths:
                raise ValueError(f"Missing synchronized {camera_id} camera frame")

    def close(self):
        np.save(self.output / "robot_state.npy", np.asarray(self.states, dtype=np.float32).reshape(-1, 9))
        np.save(self.output / "expert_action.npy", np.asarray(self.actions, dtype=np.float32).reshape(-1, 16))
        np.save(self.output / "timestamps.npy", np.asarray(self.times, dtype=np.float64))
        if self.near_frames and len(self.near_frames) != len(self.frames):
            raise ValueError("Inconsistent near camera frame count")
        frames = {"rgb_paths": self.frames, "phases": self.phases}
        if self.near_frames:
            frames["near_rgb_paths"] = self.near_frames
        for camera_id, paths in self.wrist_frames.items():
            if paths:
                if len(paths) != len(self.frames):
                    raise ValueError(f"Inconsistent {camera_id} camera frame count")
                frames[f"{camera_id}_rgb_paths"] = paths
        (self.output / "frames.json").write_text(json.dumps(frames) + "\n")
        (self.output / "schema.json").write_text(
            json.dumps(
                {
                    "status": "diagnostic_attempt_not_success_filtered",
                    "control_hz": self.control_hz,
                    "capture_hz": self.capture_hz,
                    "state": "seven arm joint angles [rad], two finger joint positions [m]",
                    "action": "seven arm position targets [rad], two finger position targets [m], "
                    "finger closing bias [N], Cartesian force [N, world xyz], "
                    "load compensation [N, world xyz]",
                    "alignment": "observation and RGB before skill tick; command after apply and before physics advance",
                },
                indent=2,
            )
            + "\n"
        )
