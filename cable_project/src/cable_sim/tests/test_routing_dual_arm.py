# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check small-segment assembly, unchanged fixture interfaces and arm mounts."""

import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np

import newton
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._routing_geometry import cad_mesh, fixture_asset, fixture_spec, mesh_clearance
from cable_sim.cable_library import CableLibrary
from cable_sim.examples.cable._routing_arms import RoutingArms
from cable_sim.routing import RoutingBench, RoutingLayout

LAYOUT = Path(__file__).parents[1] / "configs/routing/compact_dual_arm.json"


class TestCompactRouting(unittest.TestCase):
    def setUp(self):
        """Load the nine-segment station with the two rear-mounted arms."""
        self.layout = RoutingLayout.load(LAYOUT)
        self.bench = RoutingBench(self.layout)

    def test_nine_original_segments_fit_one_meter_table(self):
        """Count nine CAD instances, retaining the lower row's engraved border."""
        parts = [part for part in self.bench.visuals if part[0].startswith("M")]
        self.assertEqual(len(parts), 9)
        np.testing.assert_allclose(self.bench.size, [0.6002, 0.4802], atol=1e-9)
        np.testing.assert_array_equal(self.bench.table_size, [1, 1])
        self.assertEqual(sum(name.startswith("board_segment_bottom") for _, name, *_ in parts), 3)
        for _, name, pose, _, _ in parts:
            vertices = cad_mesh(name).vertices + pose[:3]
            self.assertLessEqual(float(np.abs(vertices[:, :2]).max()), 0.5)
            self.assertAlmostEqual(float(vertices[:, 2].max()), self.bench.top, places=7)

    def test_seams_and_original_alignment_holes(self):
        """Keep coplanar seams and the original four-hole intersection pattern."""
        clips = [part for part in self.bench.visuals if part[0].startswith("alignment/")]
        self.assertEqual(len(clips), 4)
        origins = np.array([[self.bench.module_origin([r, c]) for c in range(3)] for r in range(3)])
        np.testing.assert_allclose(np.diff(origins[:, :, 0], axis=1), 0.2001, atol=1e-9)
        np.testing.assert_allclose(np.diff(origins[:, :, 1], axis=0), [[0.1801] * 3, [0.1501] * 3], atol=1e-9)
        all_holes = []
        for label, name, pose, _, _ in self.bench.visuals:
            if label.startswith("M"):
                all_holes.extend(pose[:2] + np.array(self.bench.manifest["assets"][name]["mount_holes_m"]))
        for _, _, pose, _, _ in clips:
            pins = pose[:2] + np.array([[-0.015, -0.015], [0.015, -0.015], [-0.015, 0.015], [0.015, 0.015]])
            distance = np.linalg.norm(pins[:, None] - np.array(all_holes)[None], axis=2).min(1)
            self.assertLess(float(distance.max()), 0.0001)

    def test_fixture_mounts_keep_the_ten_mm_grid(self):
        """Match all screw locations to real holes without scaling the fixtures."""
        types = {"peg": "round_peg", "c": "C-Clip", "y": "Y-Clip", "base": "base_connector"}
        for item in self.layout.data["fixtures"]:
            if fixture_asset(item) == "STEP-Clip" or fixture_spec(item):
                self.assertNotIn("hole", item)
                self.assertIn("local_xy_m", item)
                continue
            pose = self.bench.fixture_poses[item["id"]]
            holes = np.array([self.bench.hole_position(item["module"], [x, y]) for y in range(15) for x in range(20)])
            if item["type"] == "u":
                local = np.array([[-0.015, 0, 0], [0.015, 0, 0]])
            else:
                xy = self.bench.manifest["assets"][types[item["type"]]]["mount_holes_m"]
                local = np.c_[xy, np.zeros(len(xy))]
            positions = pose[:3] + rotate(pose[3:], local)
            distance = np.linalg.norm(positions[:, None, :2] - holes[None, :, :2], axis=2).min(1)
            self.assertLess(float(distance.max()), 2e-6, item["id"])

    def test_route_clearance_and_tail_fit(self):
        """Check all guides and alignment caps, including the compact free tail."""
        config = CableLibrary().load("schuko_c13_2m_black")
        config.data["cable"]["segments"] = 256
        points = self.bench.route_points(config)
        dense = np.concatenate([a + (b - a) * np.linspace(0, 1, 9)[:, None] for a, b in pairwise(points)])
        self.assertGreater(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), 1.98)
        self.assertLess(float(np.abs(points[:, :2]).max()), 0.48)
        for label, name, pose, _, _ in self.bench.visuals:
            if label.startswith("M"):
                continue
            gap = mesh_clearance(name, rotate(inverse(pose[3:]), dense - pose[:3])) - config.data["cable"]["radius_m"]
            self.assertGreater(float(gap.min()), 0.00015 if name == "STEP-Clip" else 0.0005, label)

    def test_large_board_and_invalid_segment_holes_are_rejected(self):
        """Reject fitting the legacy board by accident or using full-board hole indices."""
        data = RoutingLayout.load().data
        data["board"]["tile_mode"] = "four_part_module"
        data["table"]["size_m"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "fit inside"):
            RoutingBench(RoutingLayout(data))
        item = next(f for f in self.layout.data["fixtures"] if f["type"] == "u")
        item["hole"] = [20, 0]
        with self.assertRaisesRegex(ValueError, "20 x 15"):
            self.layout.validate()
        data = RoutingLayout.load(LAYOUT).data
        data["board"]["segments"][1] = ["board_segment_bottom_left"] * 3
        with self.assertRaisesRegex(ValueError, "outer front row"):
            RoutingLayout(data)

    def test_rear_mounts_leave_board_space(self):
        """Reserve the rear strip for the two real-size arm mounting plates."""
        for spec in self.layout.data["arms"]:
            base = np.array(spec["base_xy_m"])
            self.assertTrue(np.all(np.abs(base) + 0.095 <= 0.5))
            self.assertGreater(base[1] - 0.095, self.bench.offset[1] + self.bench.size[1] / 2)


class TestRoutingArms(unittest.TestCase):
    def test_home_pose_and_bounded_tcp_command(self):
        """Reach both photo-style home poses and move targets without teleportation."""
        layout = RoutingLayout.load(LAYOUT)
        bench = RoutingBench(layout)
        station = RoutingArms(bench, layout.data["arms"])
        builder = newton.ModelBuilder()
        station.build(builder, builder.ShapeConfig())
        poses = np.array(builder.body_q)
        before = station.arms[0].q.copy()
        goal = station.goals[0] + [0.025, 0, 0.015]
        station.command_tcp(0, goal)
        np.testing.assert_array_equal(station.arms[0].q, before)
        station.targets(poses, 1 / 60)
        delta = np.abs(station.arms[0].q - before)
        self.assertLessEqual(float(delta[:7].max()), 0.8 / 60 + 1e-7)
        self.assertGreater(float(delta[:7].max()), 1e-4)
        self.assertEqual(len(set(station.arms[0].bodies) & set(station.arms[1].bodies)), 0)
        for index, arm in enumerate(station.arms):
            self.assertEqual(len(arm.pads), 2)
            if index == 1:
                expected = np.array(layout.data["arms"][index]["home_tcp_above_table_m"]) + np.array(
                    [0, 0, bench.height]
                )
                np.testing.assert_allclose(arm.tcp()[:3], expected, atol=5e-5)


if __name__ == "__main__":
    unittest.main()
