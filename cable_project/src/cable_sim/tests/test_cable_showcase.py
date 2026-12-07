# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify gallery sleeping, real picking and shared collision behaviour."""

import unittest

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._data_cable_geometry import rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAsset, CableAssetConfig
from cable_sim.examples.cable._showcase_dynamics import ShowcaseDynamics
from cable_sim.examples.cable.example_cable_showcase import PRESETS
from newton._src.viewer.picking import Picking


class _Viewer(newton.viewer.ViewerNull):
    def set_model(self, model):
        super().set_model(model)
        self.picking = Picking(model)

    def apply_forces(self, state):
        self.picking._apply_picking_force(state)


class TestShowcase(unittest.TestCase):
    def setUp(self):
        """Create two small cable assets with genuine VBD and mouse forces."""
        self.viewer = _Viewer(num_frames=1)
        self.items = []
        for index in range(2):
            config = CableAssetConfig.load()
            config.data["cable"]["segments"] = 4
            points = np.zeros((5, 3))
            points[:, 0] = np.linspace(0, config.data["cable"]["length_m"], 5)
            points[:, 1], points[:, 2] = index, 0.03
            asset = CableAsset(config, points, device="cpu")
            self.items.append((asset, None, asset.state.body_q.numpy().copy()))
        self.scene = ShowcaseDynamics(self.viewer, self.items, substeps=4, iterations=16, interaction="responsive")

    def tearDown(self):
        """Release viewer-owned resources."""
        self.viewer.close()

    def test_drag_wakes_full_cable_and_preserves_sleeping_neighbour(self):
        """Move a ray-selected plug while the unrelated cable stays fixed."""
        scene = self.scene
        initial = scene.state.body_q.numpy().copy()
        self.assertEqual(scene.step(), set())
        np.testing.assert_array_equal(initial, scene.state.body_q.numpy())
        first = initial[0]
        point = first[:3] + rotate(first[3:], self.items[0][0].specs[0]["com_m"])
        scene.pick(scene.state, wp.vec3(point + np.array([0, 0, 0.5])), wp.vec3(0, 0, -1))
        self.assertEqual(int(scene.picking.pick_body.numpy()[0]), 0)
        np.testing.assert_array_equal(scene.awake, [True, False])
        settings = scene.picking.pick_state.numpy()
        settings["picking_target_world"] += [0.02, 0, 0.04]
        scene.picking.pick_state.assign(settings)
        mass = scene.model.body_mass.numpy().copy()
        for _ in range(8):
            scene.step()
        current = scene.state.body_q.numpy()
        self.assertGreater(np.linalg.norm(current[0, :3] - initial[0, :3]), 0.003)
        np.testing.assert_allclose(current[scene.spans[1]], initial[scene.spans[1]], atol=2e-7)
        np.testing.assert_array_equal(scene.model.body_mass.numpy(), mass)
        scene.reset()
        self.assertFalse(scene.picking.is_picking())
        self.assertFalse(scene.awake.any())
        np.testing.assert_array_equal(scene.state.body_q.numpy(), initial)

    def test_gallery_uses_ten_distinct_catalog_templates(self):
        """Select ten distinct entries from the default 44-template catalog."""
        names = [name for name, _ in PRESETS]
        library = CableLibrary()
        self.assertEqual(len(library.names), 44)
        self.assertEqual(len(set(names)), 10)
        self.assertTrue(set(names) <= set(library.names))

    def test_sleeping_rod_is_pickable_and_restores_original_inertia(self):
        """Wake the correct row when raycasting a sleeping cable's jacket."""
        scene = self.scene
        body = scene.spans[1].start + self.items[1][0].rod_bodies[1]
        point = scene.initial_poses[body, :3]
        scene.pick(scene.state, wp.vec3(point + np.array([0, 0, 0.5])), wp.vec3(0, 0, -1))
        self.assertEqual(int(scene.picking.pick_body.numpy()[0]), body)
        np.testing.assert_array_equal(scene.awake, [False, True])
        span = scene.spans[1]
        np.testing.assert_array_equal(scene.model.body_inv_mass.numpy()[span], scene.inverse_mass[span])
        np.testing.assert_array_equal(scene.model.body_inv_inertia.numpy()[span], scene.inverse_inertia[span])

    def test_contact_wakes_another_cable(self):
        """Wake a sleeping row when a held cable contacts its real proxies."""
        scene = self.scene
        poses = scene.state.body_q.numpy().copy()
        poses[scene.spans[0], :3] += [0, 1, 0.003]
        scene.state.body_q.assign(poses)
        scene.output.assign(scene.state)
        scene.targets.assign(poses)
        point = poses[0, :3] + rotate(poses[0, 3:], self.items[0][0].specs[0]["com_m"])
        scene.pick(scene.state, wp.vec3(point + np.array([0, 0, 0.5])), wp.vec3(0, 0, -1))
        self.assertEqual(int(scene.picking.pick_body.numpy()[0]), 0)
        scene.step()
        self.assertTrue(scene.awake[1])

    def test_cursor_jump_limits_target_speed_and_force(self):
        """Bound a large mouse jump before it can accelerate the light cable."""
        scene = self.scene
        pose = scene.state.body_q.numpy()[0]
        point = pose[:3] + rotate(pose[3:], self.items[0][0].specs[0]["com_m"])
        scene.pick(scene.state, wp.vec3(point + np.array([0, 0, 0.5])), wp.vec3(0, 0, -1))
        initial_target = scene.drag_target.numpy().copy()
        settings = scene.picking.pick_state.numpy()
        settings["picking_target_world"] = [100, 100, 100]
        scene.picking.pick_state.assign(settings)
        scene.step()
        speed_limit = scene.drag_controls.numpy()[2]
        self.assertLessEqual(np.linalg.norm(scene.drag_target.numpy() - initial_target), speed_limit / 60 + 1e-5)
        self.assertLessEqual(np.linalg.norm(scene.drag_velocity.numpy()), scene.drag_controls.numpy()[5] / 60 + 1e-5)
        for _ in range(30):
            scene.step()
        pose = scene.state.body_q.numpy()
        self.assertTrue(np.isfinite(pose).all())
        self.assertLess(pose[scene.spans[0], 2].max(), 0.6)
        body = int(scene.picking.pick_body.numpy()[0])
        scene.state.body_f.zero_()
        scene._apply_pick_force(scene.state)
        applied = scene.state.body_f.numpy()[body, :3]
        self.assertLessEqual(
            np.linalg.norm(applied), scene.drag_mass.numpy()[body] * scene.drag_controls.numpy()[3] * 9.81 * 1.00001
        )
        before = scene.state.body_qd.numpy().copy()
        scene.picking.release()
        scene.state.body_f.zero_()
        scene._apply_pick_force(scene.state)
        np.testing.assert_array_equal(scene.state.body_f.numpy(), 0)
        np.testing.assert_array_equal(scene.state.body_qd.numpy(), before)


if __name__ == "__main__":
    unittest.main()
