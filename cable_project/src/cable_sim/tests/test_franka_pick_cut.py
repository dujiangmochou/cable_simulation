# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the robot installation frame and unbound dynamic plug in pick/cut."""

import unittest

import numpy as np

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim._scissor_geometry import MOUNT_LENGTH
from cable_sim.data_cable import _cpu_graphs_available
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable.example_dual_franka_cable_cut import Example


class TestFrankaPickCut(unittest.TestCase):
    @unittest.skipUnless(_cpu_graphs_available(), "Warp CPU graph support is unavailable")
    def test_odd_substep_batch_matches_eager_motion_and_material_history(self):
        """Catch state-alias and target-offset errors when replaying an odd-sized frame."""
        examples = []
        for extra in (["--no-graph"], []):
            args = Example.create_parser().parse_args(
                [
                    "--viewer",
                    "null",
                    "--device",
                    "cpu",
                    "--segments",
                    "8",
                    "--substeps",
                    "3",
                    "--iterations",
                    "8",
                    "--settle-seconds",
                    "0.02",
                    *extra,
                ]
            )
            examples.append(Example(newton.viewer.ViewerNull(num_frames=12), args))
        eager, captured = examples
        for _ in range(12):
            eager.step()
            captured.step()
            np.testing.assert_allclose(eager.asset.state.body_q.numpy(), captured.asset.state.body_q.numpy(), atol=2e-7)
            np.testing.assert_allclose(
                eager.asset.state.body_qd.numpy(), captured.asset.state.body_qd.numpy(), atol=2e-6
            )
            np.testing.assert_allclose(eager.cutting._previous_cable, captured.cutting._previous_cable, atol=2e-7)
            for name in ("cosserat_plastic", "cosserat_dahl_stress", "cosserat_dahl_increment", "cosserat_rotation"):
                np.testing.assert_allclose(
                    getattr(eager.asset.state.vbd, name).numpy(),
                    getattr(captured.asset.state.vbd, name).numpy(),
                    atol=2e-7,
                )
        self.assertGreater(captured.stepper.frames, 0)
        self.assertEqual(eager.stepper.frames, 0)

    def test_scissors_collar_meets_real_franka_flange(self):
        """Keep the knife collar on the URDF flange as the arm changes configuration."""
        arm = FrankaFixture(base=(0.58, 0.28, 0), yaw=np.pi, gripper=False, label="test", device="cpu")
        # The longer actuator needs more wrist clearance than the former palm.
        for point in ((0.22, -0.05, 0.34), (-0.12, -0.12, 0.28)):
            arm.solve(np.r_[point, [0, 1, 0, 0]], iterations=150)
            mount = arm.tcp()
            parent = arm.state.body_q.numpy()[arm.link]
            flange = parent[:3] + rotate(parent[3:], [0, 0, 0.107])
            collar = mount[:3] + rotate(mount[3:], [-MOUNT_LENGTH, 0, 0])
            np.testing.assert_allclose(flange, collar, atol=2e-7)
            np.testing.assert_allclose(mount[:3], point, atol=5e-5)

    def test_plugs_are_dynamic_and_have_no_robot_attachment(self):
        """Keep grasping outside material topology so an open hand cannot carry the plug."""
        args = Example.create_parser().parse_args(["--viewer", "null", "--settle-seconds", "0", "--device", "cpu"])
        viewer = newton.viewer.ViewerNull(num_frames=1)
        example = Example(viewer, args)
        model = example.model
        flags = model.body_flags.numpy()[example.asset.plug_bodies]
        self.assertTrue(np.all((flags & int(newton.BodyFlags.KINEMATIC)) == 0))
        robot = set(example.left.bodies + example.right.bodies + example.tool.bodies)
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        self.assertFalse(any(p in robot or c in robot for p, c in zip(parent, child, strict=True)))
        self.assertEqual(len(example.left.pads), 2)
        self.assertEqual(example.cutting.tools, (example.tool,))


if __name__ == "__main__":
    unittest.main()
