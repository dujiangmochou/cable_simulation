# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Logged changes to motion targets while every physical body keeps stepping."""

import hashlib
import json
from pathlib import Path


class RoutingSupervisor:
    """Hold a completed controller stage or revise a subsequent motion plan."""

    control_keys = frozenset(
        {
            "y1_grip_distances_m",
            "y1_press_main_tail_pitch_deg",
            "y1_press_main_tcp_height_m",
            "y1_press_tension_relaxation_speed_m_s",
            "y2_helper_before_head_m",
            "y2_grip_distances_m",
            "y2_main_hand_rotation_xyzw",
            "y2_main_outward_limit_m",
            "socket_slack_feed",
            "socket_partial_depth_m",
            "socket_board_place_xy_m",
            "socket_board_grasp_z_m",
            "socket_board_lift_m",
        }
    )
    recovery_states = frozenset(
        {
            "Y1_transfer",
            "Y1_mouth",
            "Y1_tension",
            "Y1_press",
            "Y2_main_clear",
            "Y2_main_pass",
            "Y2_mouth",
            "Y2_tension",
            "Y2_press",
            "socket_align",
            "socket_insert",
            "socket_regrasp_open",
            "socket_slack_draw",
            "socket_board_place",
            "socket_board_clear",
            "socket_board_move",
            "socket_board_descend",
            "socket_board_close",
            "socket_final_align",
            "socket_final_insert",
        }
    )

    def __init__(self, experiment):
        self.e = experiment
        self.path = getattr(experiment.args, "control_file", None)
        replay = getattr(experiment.args, "replay_controls", None)
        if self.path and replay:
            raise ValueError("Live control and recorded control replay are mutually exclusive")
        self.replay = json.loads(Path(replay).read_text()) if replay else None
        self.cursor = 0
        self.revision = None
        self.hold_after = None
        self.waiting = False
        self.history = []

    def poll(self, task):
        """Change only controller goals, never the physical state or solver."""
        expected_frame = None
        if self.replay is not None:
            if self.cursor == len(self.replay):
                return
            record = self.replay[self.cursor]
            expected_frame = record["applied_frame"]
            if self.e.frame < expected_frame:
                return
            if self.e.frame != expected_frame:
                raise RuntimeError("Missed the recorded control update frame")
            command = record["command"]
            encoded = json.dumps(command, sort_keys=True).encode()
        elif self.path:
            try:
                encoded = Path(self.path).read_bytes()
                command = json.loads(encoded)
            except (FileNotFoundError, json.JSONDecodeError):
                return
        else:
            return
        revision = command["revision"]
        if revision == self.revision:
            return
        condition = command.get("when_state")
        if condition and condition != task.state:
            if expected_frame is not None:
                raise RuntimeError("Recorded control phase differs from the physical execution")
            return
        updates = command.get("targets", {})
        json.dumps(command, allow_nan=False)
        if not set(updates) <= self.control_keys:
            raise ValueError("Supervisor updates are restricted to motion planning parameters")
        destination = command.get("request_state")
        hold = command.get("hold_after_phase", self.hold_after)
        if destination is not None and (destination not in task.sequence or destination not in self.recovery_states):
            raise ValueError("A recovery must select an existing physical controller stage")
        if hold is not None and hold not in task.sequence:
            raise ValueError("Select an existing completed stage to wait at")
        for key, value in updates.items():
            if value is None:
                self.e.config.pop(key, None)
            else:
                self.e.config[key] = value
        self.hold_after = hold
        if destination is not None:
            task.state = destination
            task.age = 0.0
            task.starts = None
            task.streak = 0
            task.entered = task.last_progress = self.e.time
            task.integral[:] = 0
            task.angular_integral[:] = 0
            task.angular_error[:] = 0
        self.revision = revision
        self.waiting = False
        self.history.append(
            {
                "applied_frame": self.e.frame,
                "applied_time_s": self.e.time,
                "command": command,
                "source_sha256": hashlib.sha256(encoded).hexdigest(),
                "physical_state_written": False,
            }
        )
        self.cursor += int(self.replay is not None)
        path = self.e.args.output / "supervisor_commands.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.history, indent=2) + "\n")
        temporary.replace(path)

    def wait_at(self, state):
        """Wait using the existing finite joint drives and frictional grips."""
        self.waiting = state == self.hold_after
        return self.waiting
