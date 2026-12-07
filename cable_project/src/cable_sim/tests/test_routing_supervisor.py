# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check restricted target updates and frame-exact replay of controller waits."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cable_sim.examples.cable._routing_supervisor import RoutingSupervisor


class TestRoutingSupervisor(unittest.TestCase):
    def test_live_update_and_frame_exact_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / "control.json"
            control.write_text(
                json.dumps(
                    {
                        "revision": 1,
                        "when_state": "Y2_hold",
                        "hold_after_phase": "Y2_hold",
                        "targets": {"y2_helper_before_head_m": 0.164},
                    }
                )
            )
            task = SimpleNamespace(state="Y2_hold", sequence=["Y2_hold", "socket_align"])
            experiment = SimpleNamespace(
                args=SimpleNamespace(control_file=control, output=root), config={}, frame=30, time=0.5
            )
            supervisor = RoutingSupervisor(experiment)
            supervisor.poll(task)
            self.assertTrue(supervisor.wait_at(task.state))
            self.assertEqual(experiment.config["y2_helper_before_head_m"], 0.164)
            supervisor.poll(task)
            self.assertEqual(len(supervisor.history), 1)
            replay = root / "supervisor_commands.json"
            experiment2 = SimpleNamespace(
                args=SimpleNamespace(replay_controls=replay, output=root), config={}, frame=29, time=29 / 60
            )
            repeated = RoutingSupervisor(experiment2)
            repeated.poll(task)
            self.assertEqual(experiment2.config, {})
            experiment2.frame, experiment2.time = 30, 0.5
            repeated.poll(task)
            self.assertEqual(experiment2.config, experiment.config)
            self.assertTrue(repeated.wait_at(task.state))
            self.assertFalse(repeated.history[0]["physical_state_written"])

    def test_reject_physics_parameter_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / "control.json"
            control.write_text(json.dumps({"revision": 1, "targets": {"friction": 100}}))
            experiment = SimpleNamespace(
                args=SimpleNamespace(control_file=control, output=root), config={}, frame=0, time=0
            )
            task = SimpleNamespace(state="Y2_hold", sequence=["Y2_hold"])
            with self.assertRaisesRegex(ValueError, "motion planning"):
                RoutingSupervisor(experiment).poll(task)
            self.assertEqual(experiment.config, {})

    def test_cannot_skip_to_successful_hold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / "control.json"
            control.write_text(json.dumps({"revision": 1, "request_state": "hold"}))
            experiment = SimpleNamespace(
                args=SimpleNamespace(control_file=control, output=root), config={}, frame=0, time=0
            )
            task = SimpleNamespace(state="Y2_press", sequence=["Y2_press", "hold"])
            with self.assertRaisesRegex(ValueError, "physical controller"):
                RoutingSupervisor(experiment).poll(task)


if __name__ == "__main__":
    unittest.main()
