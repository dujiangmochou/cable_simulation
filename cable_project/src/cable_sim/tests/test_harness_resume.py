# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check physical joint-coordinate continuity at a Harness cold restore."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.connectors import SocketAsset
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._routing_resume import _restore_joint_history
from cable_sim.examples.cable._routing_task import _board_regrasp_path
from cable_sim.solvers import SolverVBD


class TestHarnessResume(unittest.TestCase):
    def test_board_grasp_checks_the_subsequent_socket_approach(self):
        """Select a regrasp path with room for the subsequent socket alignment."""
        seed = np.array([1.0140817, 1.3623868, -1.2780252, -2.2342787, 1.5707700, 1.9069959, 3.0158999, 0.0007, 0.0007])
        arm = FrankaFixture(
            base=(0.3, 0.35, 0.77), yaw=0, gripper=True, device="cpu", label="resume_ik", initial_joints=seed
        )
        upper = arm.model.joint_limit_upper.numpy()
        upper[3] = -0.5
        arm.model.joint_limit_upper.assign(upper)
        start = np.array(
            [0.1434432744, -0.1211763444, 0.7961043658, -0.7973092198, -0.6034337282, -0.0124090146, 0.0032311687]
        )
        plug = np.array(
            [0.1420534104, -0.1263697743, 0.7896467447, -0.6996722817, 0.0939662308, 0.0938157663, -0.7020168900]
        )
        rotation = np.array([0.5, -0.5, -0.5, 0.5])
        socket = SocketAsset("usb_c", pose=[0.23, -0.205, 0.78935, *rotation], resistance_scale=0)
        e = SimpleNamespace(arms=SimpleNamespace(arms=[None, arm]), config={}, plug_rotation=rotation, socket=socket)
        point = plug[:3] + rotate(plug[3:], [0, 0, -0.006])
        point[2] = max(point[2] + 0.00675, 0.77610) + 0.035
        before = arm.state.body_q.numpy()
        _, _, _, _, plan = _board_regrasp_path(e, start, plug, point)
        self.assertLess(plan["candidate_scores_m"][plan["selected"]], 0.004)
        self.assertGreater(plan["socket_joint_limit_margins"][plan["selected"]], 0.05)
        np.testing.assert_array_equal(arm.q, seed)
        np.testing.assert_array_equal(arm.state.body_q.numpy(), before)

    def test_restore_preserves_the_recorded_hinge_branch(self):
        """Hold a restored positive wrist angle authored near the negative limit."""
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        SolverVBD.register_custom_attributes(builder)
        initial, restored = -2.55, 3.015
        wrist = builder.add_link(
            xform=wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), initial)),
            mass=0.02,
            inertia=wp.diag(wp.vec3(1e-4)),
        )
        hinge = builder.add_joint_revolute(
            -1,
            wrist,
            axis=(0, 0, 1),
            target_ke=1000,
            target_kd=10,
            target_pos=initial,
            limit_lower=-3.1,
            limit_upper=3.1,
        )
        builder.joint_q[0] = initial
        builder.add_articulation([hinge])
        rod = builder.add_link(mass=0.02, inertia=wp.diag(wp.vec3(1e-4)))
        joint = builder.add_joint_rod(
            -1,
            rod,
            stretch_stiffness=0,
            shear_stiffness=0,
            bend_stiffness=0,
            twist_stiffness=0,
            custom_attributes={"vbd:cosserat_enabled": True},
        )
        builder.add_articulation([joint])
        builder.color()
        model = builder.finalize(device="cpu")
        solver = SolverVBD(
            model,
            iterations=32,
            rigid_compliant_alm=True,
            cosserat_contact_mode="newton",
            cosserat_gradient_mode="off",
        )
        state, output = model.state(), model.state()
        poses = state.body_q.numpy()
        poses[wrist, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), restored))
        state.body_q.assign(poses)
        solver.reset(state, flags=0)
        context = SimpleNamespace(
            asset=SimpleNamespace(solver=solver),
            arms=SimpleNamespace(dofs=[0]),
        )
        _restore_joint_history(context, np.array([restored]), poses)
        control = model.control()
        targets = control.joint_target_q.numpy()
        targets[0] = restored
        control.joint_target_q.assign(targets)
        solver.step(state, output, control, None, 1 / 1920)
        self.assertAlmostEqual(float(solver.joint_angle_prev.numpy()[0]), restored, places=4)
        self.assertLess(float(np.linalg.norm(output.body_qd.numpy()[wrist])), 0.02)
        np.testing.assert_array_equal(state.body_q.numpy(), poses)


if __name__ == "__main__":
    unittest.main()
