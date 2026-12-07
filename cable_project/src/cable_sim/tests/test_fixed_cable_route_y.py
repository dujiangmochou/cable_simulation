# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the control order of the retained fixed-end peg-to-Y workflow."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import fixed_cable_route_y_controller as controller  # noqa: E402
from cable_sim.skills import SkillStatus  # noqa: E402


class TestFixedCableRouteY(unittest.TestCase):
    def test_peg_must_succeed_before_y_insertion(self):
        """Start insertion only after the peg action reports success."""
        for route_status in (SkillStatus.DONE, SkillStatus.FAILED):
            with self.subTest(route_status=route_status), tempfile.TemporaryDirectory() as tmp:
                events = []

                class Action:
                    def __init__(self, name):
                        self.name = name

                    def start(self, _context, goal):
                        events.append((self.name, goal))
                        return self

                    def tick(self, _context, _observation, _dt):
                        status = route_status if self.name == "route" else SkillStatus.DONE
                        return SimpleNamespace(status=status, reason="blocked" if status == SkillStatus.FAILED else "",
                                               phase_id=self.name, metrics={})

                context = SimpleNamespace(grasps={}, observe=lambda: {})
                runner = SimpleNamespace(asset=SimpleNamespace(lengths=[1.0]), grasp_local=[0, 0, 0], time=0, frame=1)
                result_value = {"stage": "y", "success": True}
                with (patch.object(controller, "FixedEndContext", return_value=context),
                      patch.object(controller, "GraspCable", side_effect=lambda: Action("grasp")),
                      patch.object(controller, "GripperOperation", side_effect=lambda: Action("tighten")),
                      patch.object(controller, "RouteCable", side_effect=lambda: Action("route")),
                      patch("fixed_cable_y_insert.execute_insert", return_value=result_value) as insert):
                    result = controller.execute(runner, lambda _: None, Path(tmp))
                self.assertEqual([name for name, _ in events], ["grasp", "tighten", "route"])
                self.assertEqual(events[-1][1]["fixture_id"], "PEG")
                self.assertEqual(events[-1][1]["y_fixture_id"], "Y1")
                if route_status == SkillStatus.DONE:
                    insert.assert_called_once()
                    self.assertEqual(result, result_value)
                else:
                    insert.assert_not_called()
                    self.assertEqual(result["stage"], "route")


if __name__ == "__main__":
    unittest.main()
