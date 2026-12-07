# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify mating bores, explicit mass and shared connector asset registration."""

import unittest
from pathlib import Path

import numpy as np

from cable_sim._connector_shapes import profile, proxy_samples
from cable_sim._data_cable_geometry import connector_meshes, rotate
from cable_sim.connectors import ConnectorLibrary, SocketAsset
from cable_sim.data_cable import CableAsset, CableAssetConfig


def contains(point, proxy):
    vertices = np.asarray(proxy["vertices_m"])
    face = np.asarray(proxy["triangles"])
    a, b, c = vertices[face[:, 0]], vertices[face[:, 1]], vertices[face[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    return bool(np.all(np.sum(normal * (np.asarray(point) - a), axis=1) <= 1e-8))


class TestConnectors(unittest.TestCase):
    def test_precision_contact_counts_and_separate_audio_segments(self):
        """Retain the chosen interface's contact count and discrete TRS conductors."""
        library = ConnectorLibrary.load()
        for kind, count in (("usb_c", 24), ("usb_a", 4), ("usb_b", 4), ("hdmi", 19), ("displayport", 20)):
            with self.subTest(kind=kind):
                parts = connector_meshes(library.connector(kind))
                contacts = [name for name, *_ in parts if name.startswith(("contact_1_", "contact_-1_"))]
                self.assertEqual(len(contacts), count)
                socket = SocketAsset(kind, library=library)
                contacts = [name for name, *_ in socket.parts if name.startswith(("contact_1_", "contact_-1_"))]
                self.assertEqual(len(contacts), count)
        names = {name for name, *_ in connector_meshes(library.connector("audio_trs"))}
        self.assertTrue({"tip", "ring", "sleeve", "insulator_0", "insulator_1"} <= names)

    def test_usb_shells_have_open_channels_and_real_retention_windows(self):
        """Keep mating channels and USB-A retention holes empty in collision geometry."""
        library = ConnectorLibrary.load()
        for kind in ("usb_c", "usb_a", "usb_b", "hdmi", "displayport"):
            spec = library.connector(kind)
            back = -spec["dimensions_m"]["housing"][2]
            length = spec["dimensions_m"]["metal"][2]
            point = [0, 0, back - length * 0.6]
            for item in spec["collision"]:
                if item["shape"] == "convex":
                    self.assertFalse(contains(point, item), kind)
        spec = library.connector("usb_a")
        width, height, length = spec["dimensions_m"]["metal"]
        front = -spec["dimensions_m"]["housing"][2] - length
        for side in (-1, 1):
            for x in (-width / 4, width / 4):
                window = [x, side * (height / 2 - 0.000125), front + length * 0.35]
                solid = [x, window[1], front + length * 0.1]
                proxies = [p for p in spec["collision"] if p["shape"] == "convex"]
                self.assertFalse(any(contains(window, p) for p in proxies))
                self.assertTrue(any(contains(solid, p) for p in proxies))

    def test_rj45_uses_newton_mesh_and_preserves_tip_and_mount(self):
        """Align the imported Newton head, latch and cable boot to the mating frame."""
        spec = ConnectorLibrary.load().connector("rj45")
        parts = connector_meshes(spec)
        names = {name for name, *_ in parts}
        self.assertTrue({"newton_rj45_head", "newton_rj45_housing", "newton_rj45_latch"} <= names)
        self.assertEqual(sum(name.startswith("rj45_contact_") for name in names), 8)
        body = next(p for name, p, *_ in parts if name == "newton_rj45_housing")
        self.assertAlmostEqual(float(body[:, 2].min()), spec["mating"]["tip_z_m"], places=7)
        self.assertAlmostEqual(float(body[:, 2].max()), spec["mount"]["position_m"][2], places=7)
        self.assertEqual(sum(p.get("component") == "latch" for p in spec["collision"]), 1)
        socket = SocketAsset("rj45")
        # The latch has its own upper clearance, separated from the body width.
        self.assertFalse(any(contains([0, 0.008, -0.008], p) for p in socket.collision))
        self.assertTrue(any(contains([0.0055, 0.008, -0.008], p) for p in socket.collision))

    def test_entry_chamfers_widen_only_the_front_of_each_socket(self):
        """Give the mouth a physical lead-in while retaining deeper alignment walls."""
        for kind in ("usb_a", "usb_b", "hdmi", "displayport", "rj45"):
            socket = SocketAsset(kind)
            half = socket.mating["width_m"] / 2 + socket.mating["clearance_m"]
            mouth = [half * 1.02, 0, -0.00005]
            deep = [mouth[0], 0, -0.002]
            self.assertFalse(any(contains(mouth, p) for p in socket.collision), kind)
            self.assertTrue(any(contains(deep, p) for p in socket.collision), kind)

    def test_seated_plug_surfaces_clear_physical_socket_internals(self):
        """Fit each plug into its real socket without overlapping tongues or walls."""
        library = ConnectorLibrary.load()
        for kind in library.socket_names:
            with self.subTest(kind=kind):
                spec = library.connector(kind)
                socket = SocketAsset(kind, library=library)
                points = []
                for item in spec["collision"]:
                    if item["shape"] == "capsule":
                        continue  # The boot remains outside the receptacle.
                    p, _ = proxy_samples(item)
                    points.extend(p)
                    if item["shape"] == "convex":
                        faces = np.asarray(item["triangles"])
                        points.extend(p[faces].mean(axis=1))
                points = np.asarray(points) + np.array([0, 0, spec["mating"]["seat_origin_z_m"]])
                for proxy in socket.collision:
                    p, t = np.asarray(proxy["vertices_m"]), np.asarray(proxy["triangles"])
                    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
                    n = np.cross(b - a, c - a)
                    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
                    distances = np.einsum("vfi,fi->vf", points[:, None] - a, n)
                    self.assertFalse(np.any(np.all(distances < -5e-6, axis=1)), kind)

    def test_all_requested_heads_and_legacy_ports(self):
        """Cover all requested heads, existing USB/HDMI ports and EU variants."""
        lib = ConnectorLibrary.load()
        expected = {
            "rj45",
            "displayport",
            "audio_trs",
            "dc_barrel",
            "usb_b",
            "xlr",
            "schuko",
            "europlug",
            "usb_c",
            "usb_a",
            "hdmi",
        }
        self.assertEqual(set(lib.socket_names), expected)
        for name in lib.names:
            with self.subTest(name=name):
                spec = lib.connector(name)
                for _, p, t, _ in connector_meshes(spec):
                    self.assertTrue(np.isfinite(p).all())
                    self.assertEqual(t.shape[1], 3)
                    self.assertLess(t.max(), len(p))
                for item in spec["collision"]:
                    samples, radius = proxy_samples(item)
                    self.assertTrue(np.isfinite(samples).all())
                    self.assertEqual(len(radius), len(samples))

    def test_real_openings_and_separate_pin_holes(self):
        """Keep the insertion passages empty and the surrounding material solid."""
        lib = ConnectorLibrary.load()
        for name in lib.socket_names:
            with self.subTest(name=name):
                socket = SocketAsset(name, library=lib)
                m = socket.mating
                if name in ("schuko", "europlug"):
                    free = [[x, 0, -0.025] for x in (-0.0095, 0.0095)]
                    solid = [[0, 0, -0.025]]
                elif name == "xlr":
                    free = [[x, y, -0.012] for x, y in socket.spec["pin_centers_m"]]
                    solid = [[0, 0, -0.012]]
                elif name == "dc_barrel":
                    free = [[0.002, 0, -0.004]]
                    solid = [[0, 0, -0.004]]
                elif name == "hdmi":
                    free = [[0.006, 0, -m["depth_m"] * 0.5]]
                    solid = [[0, 0, -m["depth_m"] * 0.5]]
                elif name in ("usb_c", "usb_a", "usb_b", "displayport"):
                    free = [[m["width_m"] * 0.43, 0, -m["depth_m"] * 0.5]]
                    solid = [[0, 0, -m["depth_m"] * 0.5]]
                else:
                    free = [[0, 0, -m["depth_m"] * 0.5]]
                    solid = [[0, 0, -m["depth_m"] - 0.001]]
                for p in free:
                    self.assertFalse(any(contains(p, s) for s in socket.collision), f"Blocked bore at {p}")
                for p in solid:
                    self.assertTrue(any(contains(p, s) for s in socket.collision), f"Missing solid at {p}")

    def test_hdmi_keyed_shell_and_nineteen_contacts(self):
        """Match the hollow six-sided plug to a keyed socket with 19 contacts."""
        lib = ConnectorLibrary.load()
        spec = lib.connector("hdmi")
        outline = profile("hdmi", *spec["dimensions_m"]["metal"][:2])
        self.assertEqual(len(outline), 6)
        np.testing.assert_allclose(outline[2, 0], outline[3, 0])
        self.assertLess(abs(outline[0, 0]), abs(outline[5, 0]))
        parts = connector_meshes(spec)
        self.assertEqual(sum(name.startswith("contact_") and "liner" not in name for name, *_ in parts), 19)
        row = [p[:, 0].mean() for name, p, *_ in parts if name.startswith("contact_1_")]
        np.testing.assert_allclose(np.diff(sorted(row)), 0.001, atol=1e-8)
        socket = SocketAsset("hdmi", library=lib)
        self.assertEqual(len(socket.opening), 6)
        self.assertEqual(sum(name.startswith("contact_") and name != "contact_tongue" for name, *_ in socket.parts), 19)
        # The socket tongue enters the plug's actual empty channel.
        point = np.array([0, 0, -0.033])
        for proxy in spec["collision"]:
            if proxy["shape"] == "convex":
                self.assertFalse(contains(point, proxy))
        for filename in ("usb_cc_60w_pvc_1m_white", "usb_ac_usb2_1m_white", "hdmi_18gbps_1m_black"):
            config = CableAssetConfig.load(Path(__file__).parents[1] / f"configs/cable_templates/{filename}.json")
            self.assertEqual(config.data["connector_library"]["hdmi"]["collision"], spec["collision"])

    def test_convex_socket_parts_have_outward_faces(self):
        """Keep compound collision pieces convex with positive oriented volume."""
        for name in ConnectorLibrary.load().socket_names:
            socket = SocketAsset(name)
            for item in socket.collision:
                p = np.asarray(item["vertices_m"])
                t = np.asarray(item["triangles"])
                a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
                n = np.cross(b - a, c - a)
                signed = np.einsum("fvi,fi->fv", p[None, :, :] - a[:, None, :], n)
                self.assertTrue(np.all(signed <= 1e-12))
                volume = np.sum(np.sum(a * np.cross(b, c), axis=1)) / 6
                self.assertGreater(volume, 0)

    def test_world_mating_frames_and_no_false_compatibility(self):
        """Measure seating consistently under a rotated socket mounting frame."""
        q = np.array([np.sin(0.3), 0, 0, np.cos(0.3)])
        for name in ConnectorLibrary.load().socket_names:
            socket = SocketAsset(name, pose=[0.1, -0.2, 0.3, *q])
            position = socket.pose[:3] + rotate(q, [0, 0, socket.mating["seat_origin_z_m"]])
            pose = np.r_[position, q]
            self.assertTrue(socket.measure(pose)["seated"])
            self.assertFalse(socket.measure(pose, connector_type="invalid")["compatible"])
            pose[:3] += rotate(q, [0.005, 0, 0])
            self.assertFalse(socket.measure(pose)["aligned"])
        with self.assertRaises(ValueError):
            SocketAsset("usb_c", clearance_m=-0.001)
        schuko = SocketAsset("schuko")
        euro = ConnectorLibrary.load().connector("europlug")["mating"]
        pose = [0, 0, euro["seat_origin_z_m"], 0, 0, 0, 1]
        result = schuko.measure(pose, connector_type="europlug")
        self.assertTrue(result["seated"])
        self.assertAlmostEqual(result["insertion_depth_m"], -euro["tip_z_m"] - euro["seat_origin_z_m"])

    def test_mass_and_material_joint_count_with_sockets(self):
        """Preserve cable mass and add sockets without extra attachment joints."""
        lib = ConnectorLibrary.load()
        for name in lib.socket_names:
            with self.subTest(name=name):
                c = CableAssetConfig.load()
                c.data["connector_library"] = lib.data["connectors"]
                c.data["ends"] = [{"type": name}, {"type": name}]
                c.data["cable"]["segments"] = 8
                c.data["cable"]["length_m"] = 0.6
                p = np.zeros((9, 3))
                p[:, 2] = np.linspace(0.15, 0.75, 9)
                socket = SocketAsset(name)
                a = CableAsset(c, p, sockets=[socket], ground=False, gravity=0, device="cpu")
                expected = 0.6 * c.data["cable"]["linear_density_kg_m"] + 2 * lib.connector(name)["mass_kg"] + 0.1
                self.assertAlmostEqual(float(a.model.body_mass.numpy().sum()), expected, places=6)
                self.assertEqual(a.model.joint_count, 9)
                self.assertEqual(a.model.body_count, 11)
                np.testing.assert_allclose(a.model.body_com.numpy()[0], lib.connector(name)["com_m"], atol=1e-8)
                self.assertIsNotNone(a.model.bvh_shapes)
                self.assertGreater(a.model.bvh_shape_count_enabled, 0)
                self.assertTrue(np.isfinite(a.model.bvh_shape_world_transforms.numpy()).all())

    def test_new_configuration_files_use_shared_library(self):
        """Load every new cable preset through the shared library reference."""
        root = Path(__file__).parents[1] / "configs/cable_templates"
        presets = {
            "rj45": "cat6_utp_1m_blue", "displayport": "dp12_1m_black",
            "audio_trs": "audio_trs35_1m_white", "dc_barrel": "usb_a_dc5521_1m_black",
            "usb_b": "usb_ab_printer_1m_black", "xlr": "xlr_mf_1m_black",
            "schuko": "schuko_c13_1m_black", "europlug": "europlug_c7_1m_black",
        }
        for name, preset in presets.items():
            c = CableAssetConfig.load(root / f"{preset}.json")
            self.assertIn(name, [c.connector(i)["type"] for i in (0, 1)])
            c.validate()


if __name__ == "__main__":
    unittest.main()
