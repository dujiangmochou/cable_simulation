# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the FR3 asset needed by harness scenes is usable without a download."""

import unittest
from unittest.mock import patch

from cable_sim.examples.cable._franka_fixture import FrankaFixture


class TestHarnessAsset(unittest.TestCase):
    def test_local_fr3_loads_with_no_network(self):
        with patch("newton.utils.download_asset", side_effect=AssertionError("Unexpected asset download")):
            for gripper in (True, False):
                with self.subTest(gripper=gripper):
                    arm = FrankaFixture(base=[0, 0, 0], gripper=gripper, label="local-asset", device="cpu")
                    self.assertGreater(arm.model.body_count, 0)


if __name__ == "__main__":
    unittest.main()
