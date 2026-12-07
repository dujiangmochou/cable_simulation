# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify eight reused RJ45 ports, hollow CAD-case proxies and assembly contacts."""

import unittest
from pathlib import Path

import numpy as np

from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._ethernet_switch import EthernetSwitch
from cable_sim.connectors import ConnectorLibrary, SocketAsset, SocketState
from cable_sim.data_cable import CableAsset, CableAssetConfig

ASSETS = Path(__file__).resolve().parents[4] / "runs/ethernet_switch/assets"


def strictly_inside(points, proxy):
    """Test surface samples against the interior of a convex collision piece."""
    if proxy["shape"] == "box":
        half = np.asarray(proxy["half_extents_m"])
        return np.all(np.abs(points - proxy["center_m"]) < half - 5e-6, axis=1)
    p, t = np.asarray(proxy["vertices_m"]), np.asarray(proxy["triangles"])
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return np.all(np.einsum("vfi,fi->vf", points[:, None] - a, n) < -5e-6, axis=1)


@unittest.skipUnless(
    (ASSETS / "sw008.npz").exists(), "Prepare the optional manufacturer CAD with scripts/prepare_ethernet_switch.py."
)
class TestEthernetSwitch(unittest.TestCase):
    def test_eight_independent_existing_sockets_and_original_cad_pitch(self):
        """Reuse SocketAsset at all eight CAD mounting frames without shared mutation."""
        switch = EthernetSwitch(ASSETS)
        self.assertEqual(len(switch.sockets), 8)
        for socket in switch.sockets:
            self.assertIsInstance(socket, SocketAsset)
            self.assertEqual(socket.connector_type, "rj45")
            self.assertEqual(socket.mating["depth_m"], ConnectorLibrary.load().connector("rj45")["mating"]["depth_m"])
        for bank in (switch.sockets[:4], switch.sockets[4:]):
            np.testing.assert_allclose(np.diff([s.pose[0] for s in bank]), 0.01397, atol=1e-9)
        switch.sockets[0].mating["clearance_m"] = 0.123
        self.assertNotEqual(switch.sockets[1].mating["clearance_m"], 0.123)

    def test_mating_frame_selects_only_the_intended_port_under_rigid_rotation(self):
        """Keep each port's seating measure correct when the whole switch is rotated."""
        q = np.array([0, 0, np.sin(0.35), np.cos(0.35)])
        switch = EthernetSwitch(ASSETS, pose=[0.15, -0.1, 0.04, *q])
        for i, socket in enumerate(switch.sockets):
            p = socket.pose[:3] + rotate(socket.pose[3:], [0, 0, socket.mating["seat_origin_z_m"]])
            result = switch.measure(np.r_[p, socket.pose[3:]])
            self.assertEqual([j for j, row in enumerate(result) if row["seated"]], [i])

    def test_each_insertion_path_clears_case_and_neighboring_ports(self):
        """Keep all eight complete plug paths open through the case and adjacent cells."""
        switch = EthernetSwitch(ASSETS)
        spec = ConnectorLibrary.load().connector("rj45")
        local = []
        for item in spec["collision"]:
            if item["shape"] != "capsule":
                p, _ = proxy_samples(item)
                local.extend(p)
        local = np.asarray(local)
        for i, socket in enumerate(switch.sockets):
            for z in np.linspace(-spec["mating"]["tip_z_m"] + 0.016, socket.mating["seat_origin_z_m"], 9):
                points = socket.pose[:3] + rotate(socket.pose[3:], local + np.array([0, 0, z]))
                for proxy in switch.collision:
                    self.assertFalse(np.any(strictly_inside(points, proxy)), f"Case blocks port {i + 1}")
                for j, other in enumerate(switch.sockets):
                    if i == j:
                        continue
                    transformed = rotate(inverse(other.pose[3:]), points - other.pose[:3])
                    for proxy in other.collision:
                        self.assertFalse(
                            np.any(strictly_inside(transformed, proxy)), f"Port {j + 1} blocks port {i + 1}"
                        )

    def test_case_is_hollow_and_static_members_do_not_generate_self_contacts(self):
        """Preserve the case cavity and suppress contacts within the fixed assembly."""
        switch = EthernetSwitch(ASSETS)
        self.assertFalse(any(strictly_inside(np.array([[0, 0, 0.015]]), p)[0] for p in switch.collision))
        c = CableAssetConfig.load(Path(__file__).parents[1] / "configs/cable_templates/cat6_utp_1m_blue.json")
        c.data["cable"]["segments"] = 4
        socket = switch.sockets[0]
        z0 = socket.mating["seat_origin_z_m"] + c.connector(0)["mount"]["position_m"][2]
        local = np.zeros((5, 3))
        local[:, 2] = z0 + np.linspace(0, c.data["cable"]["length_m"], 5)
        points = socket.pose[:3] + rotate(socket.pose[3:], local)
        asset = CableAsset(c, points, sockets=switch.sockets, fixtures=[switch], ground=False, gravity=0, device="cpu")
        self.assertEqual(asset.model.body_count, 15)
        asset.step(1 / 2880)
        self.assertTrue(np.isfinite(asset.state.body_q.numpy()).all())
        self.assertEqual(int(switch.sockets[0].resistance_states.numpy()[0]), SocketState.SEATED)
        self.assertTrue(all(int(s.resistance_states.numpy()[0]) == SocketState.FREE for s in switch.sockets[1:]))
        count = int(asset.contacts.rigid_contact_count.numpy()[0])
        shape_body = asset.model.shape_body.numpy()
        a = shape_body[asset.contacts.rigid_contact_shape0.numpy()[:count]]
        b = shape_body[asset.contacts.rigid_contact_shape1.numpy()[:count]]
        fixed = [s.body for s in switch.sockets] + [switch.body]
        self.assertFalse(np.any(np.isin(a, fixed) & np.isin(b, fixed)))


if __name__ == "__main__":
    unittest.main()
