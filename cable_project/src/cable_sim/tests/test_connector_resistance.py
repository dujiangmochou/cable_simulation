# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check force thresholds and connector lifecycle independently of wall contact."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim._connector_resistance import SocketResistance
from cable_sim._data_cable_geometry import rotate
from cable_sim.connectors import SocketAsset, SocketState
from cable_sim.data_cable import CableAsset, CableAssetConfig
from newton.solvers import SolverSemiImplicit


class TestConnectorResistance(unittest.TestCase):
    def make_runtime(self, device="cpu", *, scale=1, quaternion=(0, 0, 0, 1)):
        """Build two free plugs and a kinematic socket without geometric contact."""
        socket = SocketAsset("usb_c", resistance_scale=scale)
        spec = socket.spec
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for z in (spec["mating"]["seat_origin_z_m"], 0.2):
            builder.add_link(
                xform=wp.transform(wp.vec3(rotate(quaternion, [0, 0, z])), wp.quat(quaternion)),
                mass=0.01,
                inertia=wp.mat33(np.eye(3) * 1e-5),
                lock_inertia=True,
            )
        socket.body = builder.add_link(
            xform=wp.transform(wp.vec3(0), wp.quat(quaternion)),
            mass=0.1,
            inertia=wp.mat33(np.eye(3) * 1e-4),
            lock_inertia=True,
            is_kinematic=True,
        )
        model = builder.finalize(device=device)
        runtime = SocketResistance(socket, model, [0, 1], [spec, spec])
        return socket, model, runtime

    def test_hold_release_and_resistance_sign(self):
        """Hold below breakaway, release above it, and oppose both motion directions."""
        for device in wp.get_devices():
            with self.subTest(device=str(device)):
                socket, model, runtime = self.make_runtime(device)
                state, output = model.state(), model.state()
                solver = SolverSemiImplicit(model)
                dt = 0.001
                initial_z = float(state.body_q.numpy()[0, 2])
                for _ in range(40):
                    f = np.zeros((3, 6), dtype=np.float32)
                    f[0, 2] = 8  # Below the 10 N seated breakaway threshold.
                    state.body_f.assign(f)
                    runtime.apply(socket, model, state, dt, state.body_f)
                    solver.step(state, output, None, None, dt)
                    state, output = output, state
                self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.SEATED)
                self.assertAlmostEqual(float(state.body_q.numpy()[0, 2]), initial_z, places=6)
                self.assertAlmostEqual(float(socket.resistance_forces.numpy()[0]), -8, places=5)

                f[0, 2] = 12
                state.body_f.assign(f)
                runtime.apply(socket, model, state, dt, state.body_f)
                self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.WITHDRAWING)
                self.assertAlmostEqual(float(socket.resistance_forces.numpy()[0]), -6, places=5)
                solver.step(state, output, None, None, dt)
                self.assertGreater(float(output.body_q.numpy()[0, 2]), initial_z)
                np.testing.assert_allclose(state.body_f.numpy()[:, :3].sum(axis=0), [0, 0, 12], atol=1e-5)

                # A partial insertion also resists inward motion, with its own limit.
                poses = state.body_q.numpy()
                poses[0, 2] = -socket.mating["tip_z_m"] - 0.003
                state.body_q.assign(poses)
                state.body_qd.zero_()
                socket.resistance_states.zero_()
                f[0, 2] = -12
                state.body_f.assign(f)
                runtime.apply(socket, model, state, dt, state.body_f)
                self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.INSERTING)
                self.assertAlmostEqual(float(socket.resistance_forces.numpy()[0]), 8, places=5)
                solver.step(state, output, None, None, dt)
                self.assertLess(float(output.body_q.numpy()[0, 2]), float(poses[0, 2]))

    def test_detach_reinsert_and_reject_wrong_alignment(self):
        """Reset after separation and reject lateral or reversed approaches."""
        socket, model, runtime = self.make_runtime()
        state = model.state()
        original = state.body_q.numpy().copy()
        for offset, quaternion in ((0.01, (0, 0, 0, 1)), (0, (0, 1, 0, 0))):
            poses = original.copy()
            poses[0, 0] += offset
            poses[0, 3:] = quaternion
            state.body_q.assign(poses)
            runtime.apply(socket, model, state, 0.001, state.body_f)
            self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.FREE)
            self.assertEqual(float(socket.resistance_forces.numpy()[0]), 0)
        state.body_q.assign(original)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.SEATED)
        poses = original.copy()
        poses[0, 2] = 0.1
        state.body_q.assign(poses)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.FREE)
        state.body_q.assign(original)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.SEATED)
        self.assertEqual(int(socket.resistance_states.numpy()[1]), SocketState.FREE)

    def test_rotated_axis_and_disabled_model(self):
        """Rotate resistance with the socket and let scale zero disable all forces."""
        q = (0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4))
        for scale in (0, 1):
            socket, model, runtime = self.make_runtime(scale=scale, quaternion=q)
            state = model.state()
            f = np.zeros((3, 6), dtype=np.float32)
            f[0, 0] = 8
            state.body_f.assign(f)
            runtime.apply(socket, model, state, 0.001, state.body_f)
            expected = [8, 0, 0] if scale == 0 else [0, 0, 0]
            np.testing.assert_allclose(state.body_f.numpy()[0, :3], expected, atol=1e-5)
            self.assertEqual(
                int(socket.resistance_states.numpy()[0]), SocketState.FREE if scale == 0 else SocketState.SEATED
            )

    def test_incompatible_end_has_no_resistance(self):
        """Leave a geometrically colocated but incompatible cable end free."""
        socket, model, _ = self.make_runtime()
        runtime = SocketResistance(socket, model, [0, 1], [socket.spec, {"type": "hdmi"}])
        state = model.state()
        poses = state.body_q.numpy()
        poses[1] = poses[0]
        state.body_q.assign(poses)
        forces = np.zeros((3, 6), dtype=np.float32)
        forces[1, 2] = 8
        state.body_f.assign(forces)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[1]), SocketState.FREE)
        self.assertEqual(float(socket.resistance_forces.numpy()[1]), 0)
        np.testing.assert_array_equal(state.body_f.numpy()[1], forces[1])

    def test_rear_stop_overtravel_does_not_release_the_connector(self):
        """Unload a compressed rear stop before interpreting force as withdrawal."""
        socket, model, runtime = self.make_runtime()
        state = model.state()
        poses = state.body_q.numpy()
        poses[0, 2] -= 0.0003
        state.body_q.assign(poses)
        forces = np.zeros((3, 6), dtype=np.float32)
        forces[0, 2] = 12
        state.body_f.assign(forces)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.SEATED)
        self.assertAlmostEqual(float(socket.resistance_forces.numpy()[0]), -10, places=5)
        poses[0, 2] += 0.0003
        state.body_q.assign(poses)
        state.body_f.assign(forces)
        runtime.apply(socket, model, state, 0.001, state.body_f)
        self.assertEqual(int(socket.resistance_states.numpy()[0]), SocketState.WITHDRAWING)

    def test_cable_step_preserves_external_forces(self):
        """Keep caller forces unchanged across eager and captured cable steps."""
        for graph in (False, True):
            with self.subTest(graph=graph):
                config = CableAssetConfig.load()
                config.data["cable"]["segments"] = 8
                socket = SocketAsset("usb_c")
                config.data["connector_library"] = socket._library.data["connectors"]
                position = socket.mating["seat_origin_z_m"] + socket.spec["mount"]["position_m"][2]
                points = np.zeros((9, 3))
                points[:, 2] = position + np.linspace(0, config.data["cable"]["length_m"], 9)
                asset = CableAsset(
                    config, points, sockets=[socket], ground=False, gravity=0, device="cpu", use_graph=graph
                )
                external = np.zeros((asset.model.body_count, 6), dtype=np.float32)
                external[0, 2] = 2
                for _ in range(3):
                    source = asset.state
                    source.body_f.assign(external)
                    asset.step(1 / 2880)
                    np.testing.assert_array_equal(source.body_f.numpy(), external)
                self.assertGreater(abs(float(socket.resistance_forces.numpy()[0])), 0)

    def test_parameter_validation(self):
        """Reject invalid scales, depth hysteresis and force thresholds."""
        for overrides in (
            {"scale": -1},
            {"insert_force_N": np.nan},
            {"release_depth_m": 1},
            {"breakaway_force_N": 1},
            {"unknown": 1},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                SocketAsset("usb_c", resistance=overrides)


if __name__ == "__main__":
    unittest.main()
