# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify resumable action ownership and physical-boundary pairing."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cable_sim.skills import GraspCable, GraspHandle, RegraspCable, SkillStatus
from cable_sim.skills._actions import _ReverseCurve
from cable_sim.skills._checkpoint import restore_task_controller, save_task_controller
from cable_sim.tests import test_removal_task_fsm


class TestRemovalCheckpoint(unittest.TestCase):
    def _fixture(self):
        c, fsm = test_removal_task_fsm.TestRemovalTaskFSM()._fsm(budget=1)
        c.servo = SimpleNamespace(paths=[[np.arange(9)], []], material_guard=None)
        c.material_probe = object()
        h = GraspHandle("wire", 0, 0, "connector", 0)
        c.grasps = {h: np.array([0.01, 0.02, 0.03])}
        c.contact_grasps = {h: [{"pad_body": 2, "material_body": 7, "material_local_point_m": [0.01, 0, 0]}]}
        c.contact_grasp_uncertainty = {h: 0.000004}
        fsm.executor.action = root = RegraspCable()
        root._root, root._context = root, c
        root.child = child = GraspCable()
        child._root, child._context, child._parent = root, c, root
        child.phase, child.entered, child.handle = "LIFT_VERIFY", 0.2, h
        child.reference = np.array([0.01, 0.02, 0.03])
        child.pending = (SkillStatus.CANCELLED, None, "test")
        return c, fsm

    def test_restore_active_child_and_handle_ownership(self):
        """Preserve action progress and rebind ownership to the resumed context."""
        c, fsm = self._fixture()
        # Geometric solver caches contain module/native references. Rebuild
        # them against the restored robot instead of serializing them.
        c.servo._geometric_candidates = {1: object()}
        c.servo.ik_backend = "frankik"
        c.time = 0.4
        fsm.monitor.hold = 0.3
        with tempfile.TemporaryDirectory() as directory:
            snapshot, controller = Path(directory) / "state.npz", Path(directory) / "controller.json"
            np.savez(snapshot, body_q=np.zeros((2, 7)))
            save_task_controller(fsm, controller, snapshot)
            resumed, new_fsm = self._fixture()
            resumed.contact_grasps = {}
            resumed.contact_grasp_uncertainty = {}
            resumed.time = 0.4
            restore_task_controller(new_fsm, controller, snapshot)
        root = new_fsm.executor.action
        self.assertIs(root._context, resumed)
        self.assertIs(root.child._context, resumed)
        self.assertIs(root.child._root, root)
        self.assertIs(root.child._parent, root)
        self.assertIs(resumed._skill_owner, root)
        self.assertEqual(root.child.phase, "LIFT_VERIFY")
        self.assertEqual(root.child.entered, 0.2)
        self.assertEqual(root.child.pending[0], SkillStatus.CANCELLED)
        np.testing.assert_array_equal(resumed.grasps[root.child.handle], root.child.reference)
        self.assertEqual(resumed.contact_grasps, c.contact_grasps)
        self.assertEqual(resumed.contact_grasp_uncertainty, c.contact_grasp_uncertainty)
        np.testing.assert_array_equal(resumed.servo.paths[0][0], np.arange(9))
        self.assertEqual(new_fsm.monitor.hold, 0)
        self.assertEqual(resumed.servo.ik_backend, "frankik")
        self.assertEqual(resumed.servo._geometric_candidates, {})

    def test_reject_mismatched_physics_boundary(self):
        """Reject a controller paired with a different physical state or time."""
        c, fsm = self._fixture()
        with tempfile.TemporaryDirectory() as directory:
            snapshot, controller = Path(directory) / "state.npz", Path(directory) / "controller.json"
            snapshot.write_bytes(b"first")
            save_task_controller(fsm, controller, snapshot)
            snapshot.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "PHYSICS_HASH_MISMATCH"):
                restore_task_controller(fsm, controller, snapshot)
            c.time = 1.0
            with self.assertRaisesRegex(ValueError, "PHYSICS_TIME_MISMATCH"):
                restore_task_controller(fsm, controller, snapshot)

    def test_restore_exact_reverse_insertion_curve(self):
        """Keep the reverse cutter path callable across a controller restore."""
        from scipy.interpolate import CubicSpline

        _c, fsm = self._fixture()
        curve = CubicSpline([0, 0.3, 1], [[0, 1], [0.2, 0.4], [1, 0]], bc_type="clamped")
        fsm.executor.action.withdrawal = {"curve": _ReverseCurve(curve), "elapsed": 0.2}
        with tempfile.TemporaryDirectory() as directory:
            snapshot, controller = Path(directory) / "state.npz", Path(directory) / "controller.json"
            snapshot.write_bytes(b"state")
            save_task_controller(fsm, controller, snapshot)
            _, restored = self._fixture()
            restore_task_controller(restored, controller, snapshot)
        parameter = np.linspace(0, 1, 101)
        np.testing.assert_array_equal(restored.executor.action.withdrawal["curve"](parameter), curve(1 - parameter))


if __name__ == "__main__":
    unittest.main()
