# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validate data-cable mass, material visuals, mount wrenches and dynamics."""

import unittest
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import multiply, normals, rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface
from cable_sim.solvers.vbd.rigid_vbd_kernels import evaluate_cosserat_rod_force_hessian
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial


@wp.kernel(enable_backward=False)
def pair_wrenches(
    poses: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    enabled: wp.array[bool],
    parent: wp.array[int],
    child: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    result: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    body = parent[0] if i == 0 else child[0]
    f, t, _ll, _al, _aa = evaluate_cosserat_rod_force_hessian(
        body, 0, poses, poses, rest, com, enabled, parent, child, xp, xc, material, 0.001
    )
    result[i] = wp.spatial_vector(f, t)


def config():
    c = CableAssetConfig.load()
    c.data["cable"]["segments"] = 8
    c.data["simulation"]["iterations"] = 24
    return c


def straight(c):
    points = np.zeros((c.data["cable"]["segments"] + 1, 3))
    points[:, 2] = np.linspace(0.08, 0.08 + c.data["cable"]["length_m"], len(points))
    return points


class TestDataCable(unittest.TestCase):
    def test_area_weighted_normals_join_uv_seams_and_keep_isolated_vertices_finite(self):
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 3], [2, 0, 0], [4, 4, 4]])
        triangles = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        joined = np.array([0, 3, 1]) / np.sqrt(10)
        for dtype in (np.float32, np.float64):
            result = normals(points.astype(dtype), triangles, seam=(np.array([0, 1]), np.array([3, 5])))
            np.testing.assert_allclose(result[[0, 1, 3, 5]], np.tile(joined, (4, 1)), atol=1e-7)
            np.testing.assert_array_equal(result[2], [0, 0, 1])
            np.testing.assert_array_equal(result[4], [0, 1, 0])
            np.testing.assert_array_equal(result[6], 0)

    def test_material_rotation_broadcast_matches_warp(self):
        rng = np.random.default_rng(42)
        quaternions = rng.normal(size=(5, 4))
        quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
        vectors = rng.normal(size=(9, 3))
        expected = np.array([[wp.quat_rotate(wp.quat(q), wp.vec3(v)) for v in vectors] for q in quaternions])
        result = rotate(quaternions[:, None], vectors[None])
        np.testing.assert_allclose(result, expected, atol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(result, axis=-1), np.broadcast_to(np.linalg.norm(vectors, axis=-1), (5, 9))
        )

    def test_render_cache_keeps_rigid_motion_and_cut_topology(self):
        """Cache fixed geometry while retaining moving plugs and changed faces."""
        from cable_sim.examples.cable._data_cable_render import CableRenderer, mapped_normals  # noqa: PLC0415

        class Viewer:
            def __init__(self):
                self.calls = []

            def log_mesh(self, name, points, indices, **kwargs):
                self.calls.append((name, points.numpy().copy(), indices.numpy().copy(), kwargs))

        c = config()
        asset = CableAsset(c, straight(c), device="cpu")
        viewer = Viewer()
        renderer = CableRenderer(viewer, asset, CableSurface(asset))
        poses = asset.state.body_q.numpy().copy()
        renderer.render(poses)
        viewer.calls.clear()
        renderer.render(poses)
        self.assertEqual([call[0] for call in viewer.calls], ["cable/jacket"])
        poses[asset.plug_bodies[0], 0] += 1e-6
        viewer.calls.clear()
        renderer.render(poses)
        self.assertEqual([call[0] for call in viewer.calls], ["cable/jacket"])
        poses[asset.plug_bodies[0], 0] += 0.01
        viewer.calls.clear()
        renderer.render(poses)
        self.assertTrue(any(call[0].startswith("plug_0/") for call in viewer.calls))
        self.assertFalse(any(call[0].startswith(("plug_1/", "scene/")) for call in viewer.calls))

        # Material coordinates and normal strength can change without changing
        # vertex count. Cached texture samples must follow those edits.
        for strength, shift in ((0.25, 0.125), (0.8, 0.19)):
            renderer.surface.settings["normal_strength"] = strength
            renderer.surface.uv[:, 1] += shift
            renderer.render(poses)
            jacket = next(call for call in reversed(viewer.calls) if call[0] == "cable/jacket")
            np.testing.assert_allclose(
                jacket[3]["normals"].numpy(), mapped_normals(renderer.surface, renderer.normal_map), atol=1e-7
            )

        asset._build_runtime("cpu")
        viewer.calls.clear()
        renderer.render(poses)
        self.assertTrue(any(call[0] == "scene/table" for call in viewer.calls))
        self.assertTrue(any(call[0].startswith("plug_1/") for call in viewer.calls))

        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        normal = np.tile([0, 0, 1], (3, 1))
        material = {"color": [0.1, 0.2, 0.3], "roughness": 0.6}
        renderer._mesh("cable/caps", points, np.array([[0, 1, 2]]), normal, material)
        renderer._mesh("cable/caps", points, np.array([[0, 2, 1]]), normal, material)
        np.testing.assert_array_equal(viewer.calls[-1][2], [0, 2, 1])
        self.assertTrue(viewer.calls[-1][3]["dynamic"])

    def test_authored_material_frame_and_rigid_fixture(self):
        """Keep an authored plug roll and append a fixture without enabling cuts."""
        c = config()
        q = np.array([0, 0, np.sin(0.35), np.cos(0.35)])
        frames = np.tile(q, (c.data["cable"]["segments"], 1))

        class Fixture:
            def build(self, builder, cfg):
                self.body = builder.add_link(is_kinematic=True, label="fixture")
                builder.add_shape_box(self.body, hx=0.01, hy=0.01, hz=0.01, cfg=cfg)

        fixture = Fixture()
        asset = CableAsset(
            c, straight(c), material_frames=frames, fixtures=[fixture], ground=False, gravity=0, device="cpu"
        )
        np.testing.assert_allclose(asset.initial_poses[0, 3:], q, atol=1e-6)
        self.assertEqual(fixture.body, len(asset.rod_bodies) + 2)
        self.assertEqual(asset.tools, ())
        initial = asset.state.body_q.numpy().copy()
        for _ in range(8):
            asset.step(0.0005)
        np.testing.assert_allclose(asset.state.body_q.numpy(), initial, atol=2e-6)
        for invalid in (frames * 2, frames[:, :3], np.tile([1, 0, 0, 0], (len(frames), 1))):
            with self.assertRaises(ValueError):
                CableAsset(c, straight(c), material_frames=invalid, device="cpu")

    def test_all_connector_combinations_and_explicit_mass(self):
        """Build each combination without counting proxy or render mass twice."""
        root = Path(__file__).parents[1] / "configs/cable_templates"
        for filename in ("usb_cc_60w_pvc_1m_white.json", "usb_ac_usb2_1m_white.json", "hdmi_18gbps_1m_black.json"):
            with self.subTest(filename=filename):
                c = CableAssetConfig.load(root / filename)
                c.data["cable"]["segments"] = 8
                a = CableAsset(c, straight(c), device="cpu")
                expected = c.data["cable"]["length_m"] * c.data["cable"]["linear_density_kg_m"] + sum(
                    c.connector(i)["mass_kg"] for i in range(2)
                )
                self.assertAlmostEqual(a.model.body_mass.numpy().sum(), expected, places=7)
                np.testing.assert_allclose(
                    a.model.body_com.numpy()[:2], [c.connector(i)["com_m"] for i in range(2)], atol=1e-8
                )
                self.assertEqual(a.model.joint_count, c.data["cable"]["segments"] + 1)
                filters = set(a.model.shape_collision_filter_pairs)
                self.assertIn(tuple(sorted(a.excluded_mount_pairs[0])), filters)
                self.assertNotIn(tuple(sorted((a.plug_shapes[0][0], a.rod_shapes[-1]))), filters)

    def test_validate_physical_inputs(self):
        """Reject invalid inertia, masses, modes and discretizations before building."""
        for key, value in (("mass_kg", -1), ("mode", "pinned"), ("inertia_kg_m2", np.diag([1, 1, 3]).tolist())):
            with self.subTest(key=key):
                c = config()
                c.data["ends"][0][key] = value
                with self.assertRaises(ValueError):
                    c.validate()
        c = config()
        c.data["cable"]["segments"] = 0
        with self.assertRaises(ValueError):
            c.validate()
        for key, value in (
            ("rigid_contact_max", 0),
            ("rigid_contact_max", True),
            ("rigid_body_contact_buffer_size", 1.5),
            ("rigid_joint_linear_ke", float("nan")),
            ("rigid_joint_angular_ke", -1),
        ):
            with self.subTest(key=key, value=value):
                c = config()
                c.data["simulation"][key] = value
                with self.assertRaises(ValueError):
                    c.validate()

    def test_damping_inputs_and_legacy_scalar(self):
        """Accept legacy scalar losses and reject invalid directional material settings."""
        for value in ({"bend": 0.1}, {"stretch": 0, "shear": 0, "bend": -0.1, "twist": 0}, float("nan")):
            c = config()
            c.data["cable"]["damping_time_s"] = value
            with self.assertRaises(ValueError):
                c.validate()
        c = config()
        c.data["cable"]["internal_friction"] = {"curvature_envelope_per_m": 1}
        with self.assertRaises(ValueError):
            c.validate()
        c.data["cable"].pop("internal_friction")
        c.data["cable"]["damping_time_s"] = 0.002
        a = CableAsset(c, straight(c), ground=False, gravity=0, device="cpu")
        self.assertFalse(a.solver._cosserat.dahl_enabled)

    def test_friction_moment_envelope_is_resolution_independent(self):
        """Preserve the section friction moment when changing physical segmentation."""
        envelopes = []
        for count in (8, 16):
            c = config()
            c.data["cable"]["segments"] = count
            a = CableAsset(c, straight(c), ground=False, gravity=0, device="cpu")
            material = a.solver._cosserat
            self.assertTrue(material.dahl_enabled)
            joint = a.material_joints[count // 2]
            envelopes.append(material.angular_stiffness.numpy()[joint] * material.dahl_eps_max.numpy()[joint])
        np.testing.assert_allclose(envelopes[0], envelopes[1], rtol=1e-6, atol=1e-12)

    def test_material_losses_preserve_uniform_free_translation(self):
        """Dissipate deformation without damping rigid translation in free space."""
        c = config()
        a = CableAsset(c, straight(c), ground=False, gravity=0, device="cpu")
        v = a.state.body_qd.numpy()
        v[:, :3] = [0.2, -0.1, 0]
        a.state.body_qd.assign(v)
        mass = a.model.body_mass.numpy()
        for _ in range(40):
            a.step(0.0005)
        v = a.state.body_qd.numpy()
        mean = np.sum(v[:, :3] * mass[:, None], axis=0) / mass.sum()
        np.testing.assert_allclose(mean, [0.2, -0.1, 0], atol=2e-5)

    def test_material_surface_twist_and_uv(self):
        """Rotate the jacket with material twist while keeping material UVs fixed."""
        c = config()
        a = CableAsset(c, straight(c), device="cpu")
        s = CableSurface(a)
        before, n = s.update(a.initial_poses)
        before = before.copy()
        uv = s.uv.copy()
        poses = a.initial_poses.copy()
        rotation = np.array([0, 0, np.sin(0.4), np.cos(0.4)])
        poses[:, 3:] = np.array([multiply(rotation, q) for q in poses[:, 3:]])
        after, n = s.update(poses)
        np.testing.assert_allclose(after, rotate(rotation, before), atol=1e-6)
        np.testing.assert_array_equal(s.uv, uv)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(n[s.seam[0]], n[s.seam[1]], atol=1e-6)
        poses[::2, 3:] *= -1
        sign_invariant, _ = s.update(poses)
        np.testing.assert_allclose(sign_invariant, after, atol=1e-6)

    def test_mount_frames_with_nonzero_com(self):
        """Initialize local mounts consistently at both cable end faces."""
        c = config()
        c.data["ends"][0]["com_m"] = [0.002, -0.001, -0.009]
        a = CableAsset(c, straight(c), device="cpu")
        for j in a.endpoint_joints:
            m = a.model
            parent, child = int(m.joint_parent.numpy()[j]), int(m.joint_child.numpy()[j])
            xp, xc = m.joint_X_p.numpy()[j], m.joint_X_c.numpy()[j]
            pp, pc = a.initial_poses[parent], a.initial_poses[child]
            np.testing.assert_allclose(pp[:3] + rotate(pp[3:], xp[:3]), pc[:3] + rotate(pc[3:], xc[:3]), atol=1e-7)
            q1, q2 = multiply(pp[3:], xp[3:]), multiply(pc[3:], xc[3:])
            self.assertAlmostEqual(abs(np.dot(q1, q2)), 1, places=6)

    def test_bidirectional_force_and_com_lever_arm(self):
        """Transmit opposing forces and the offset mount moment to the plug COM."""
        c = config()
        c.data["ends"][0]["com_m"] = [0.001, -0.0004, -0.01]
        a = CableAsset(c, straight(c), ground=False, gravity=0, device="cpu")
        m = a.model
        pose = a.state.body_q.numpy()
        pose[0, 0] += 0.0003
        a.state.body_q.assign(pose)
        out = wp.empty(2, dtype=wp.spatial_vector, device=m.device)
        wp.launch(
            pair_wrenches,
            2,
            inputs=[
                a.state.body_q,
                m.body_q,
                m.body_com,
                m.joint_enabled,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                a.solver._cosserat,
            ],
            outputs=[out],
            device=m.device,
        )
        wrench = out.numpy()
        np.testing.assert_allclose(wrench[0, :3], -wrench[1, :3], atol=1e-7)
        arm = rotate(pose[0, 3:], m.joint_X_p.numpy()[0, :3] - m.body_com.numpy()[0])
        np.testing.assert_allclose(wrench[0, 3:], np.cross(arm, wrench[0, :3]), rtol=1e-5, atol=1e-8)
        self.assertGreater(np.linalg.norm(wrench[0, 3:]), 1e-5)
        # Pure relative twist must apply equal and opposite material moments.
        pose = a.initial_poses.copy()
        pose[0, 3:] = multiply(pose[0, 3:], np.array([0, 0, np.sin(0.05), np.cos(0.05)]))
        a.state.body_q.assign(pose)
        wp.launch(
            pair_wrenches,
            2,
            inputs=[
                a.state.body_q,
                m.body_q,
                m.body_com,
                m.joint_enabled,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                a.solver._cosserat,
            ],
            outputs=[out],
            device=m.device,
        )
        wrench = out.numpy()
        self.assertGreater(abs(wrench[0, 5]), 1e-6)
        np.testing.assert_allclose(wrench[0, 5], -wrench[1, 5], rtol=1e-5, atol=1e-8)

    def test_kinematic_both_ends_and_dynamic_feedback(self):
        """Hold both plug targets, then verify a cable impulse drives free plugs."""
        c = config()
        a = CableAsset(c, straight(c), modes=["kinematic", "kinematic"], ground=False, device="cpu")
        targets = wp.array(a.initial_poses, dtype=wp.transform, device=a.model.device)
        for _ in range(15):
            a.step(0.001, targets=targets)
        np.testing.assert_allclose(a.state.body_q.numpy()[:2], a.initial_poses[:2], atol=1e-7)
        a = CableAsset(c, straight(c), ground=False, gravity=0, device="cpu")
        velocity = a.state.body_qd.numpy()
        velocity[5, 0] = 0.3
        a.state.body_qd.assign(velocity)
        for _ in range(240):
            a.step(0.001)
        velocity = a.state.body_qd.numpy()[:2]
        self.assertTrue(np.all(np.linalg.norm(velocity[:, :3], axis=1) > 0.001))
        self.assertTrue(np.isfinite(a.state.body_q.numpy()).all())


if __name__ == "__main__":
    unittest.main()
