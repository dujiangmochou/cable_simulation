# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check actual shell engagement separately from exterior-origin alignment."""

import unittest

import numpy as np

from cable_sim.connectors import SocketAsset
from cable_sim.examples.cable._routing_socket import measure_shell_engagement


class TestRoutingSocket(unittest.TestCase):
    def setUp(self):
        self.socket = SocketAsset("usb_c", resistance_scale=0)

    def test_nominal_shell_requires_real_support_load(self):
        pose = [0, 0, self.socket.mating["seat_origin_z_m"], 0, 0, 0, 1]
        unloaded = measure_shell_engagement(self.socket, pose, 0)
        self.assertTrue(unloaded["geometry_valid"])
        self.assertFalse(unloaded["loaded_mechanical_engagement"])
        self.assertTrue(measure_shell_engagement(self.socket, pose, 1)["loaded_mechanical_engagement"])

    def test_tilted_shell_can_fit_while_external_origin_is_displaced(self):
        angle = 0.10
        pose = [0, -np.sin(angle) * 0.0215, 0.0188, np.sin(angle / 2), 0, 0, np.cos(angle / 2)]
        self.assertFalse(self.socket.measure(pose)["aligned"])
        check = measure_shell_engagement(self.socket, pose, 1)
        self.assertTrue(check["geometry_valid"], check)

    def test_lateral_collision_is_rejected_even_with_large_load(self):
        pose = [0.003, 0, 0.0188, 0, 0, 0, 1]
        check = measure_shell_engagement(self.socket, pose, 10000)
        self.assertFalse(check["geometry_valid"])
        self.assertFalse(check["checks"]["inserted_shell_within_aperture"])

    def test_shallow_and_overinserted_shells_are_rejected(self):
        for z in (0.023, 0.04, 0.01):
            check = measure_shell_engagement(self.socket, [0, 0, z, 0, 0, 0, 1], 1)
            self.assertFalse(check["geometry_valid"], (z, check))


if __name__ == "__main__":
    unittest.main()
