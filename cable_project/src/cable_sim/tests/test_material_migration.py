# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check material identity matching independently of model row numbering."""

import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim.skills import GraspHandle
from cable_sim.skills._context import EpisodeSkillContext
from cable_sim.skills._migration import _install_record, _pair_rows
from cable_sim.skills._profiles import _make_profile


class TestMaterialMigration(unittest.TestCase):
    def test_open_cut_approach_checks_material_and_restores_preview_guard(self):
        """Keep the live material query for the whole approach, including errors."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        original = object()
        c.servo = SimpleNamespace(material_guard=original)
        c.material_probe = object()
        c.runtime = SimpleNamespace(record=SimpleNamespace(data={"removal_installation": {"version": 1}}))

        def move(*_args, **_kwargs):
            self.assertIs(c.servo.material_guard, c.material_probe)
            raise ValueError("path blocked by material")

        c.move = move
        with self.assertRaisesRegex(ValueError, "path blocked"):
            c.move_cut_approach({}, {"joint_target": [0] * 7}, 1 / 60)
        self.assertIs(c.servo.material_guard, original)

    def test_mount_changes_preserve_material_inputs_and_park_frame(self):
        """Move only the installation and keep the cutter's relative park pose."""
        source = _make_profile("core", 101)
        source.data["robots"] = None
        before = source.fingerprint
        baseline = _install_record(source, {})
        wider = _install_record(source, {"arm_base_spacing_m": 0.8, "scissor_mount_clock_deg": 150})
        self.assertEqual(source.fingerprint, before)
        self.assertEqual(wider.data["wires"], source.data["wires"])
        rig = wider.data["robots"]["rig"]
        self.assertAlmostEqual(rig["scissor_arm"]["base_m"][0] - rig["grasp_arm"]["base_m"][0], 0.8)
        self.assertNotEqual(wider.physics_fingerprint, baseline.physics_fingerprint)

        def local_park(record):
            rig = record.data["robots"]["rig"]
            mount = rig["scissor_arm"]
            return rotate(inverse(mount["rotation_xyzw"]), np.array(rig["scissor_park_pose"][:3]) - mount["base_m"])

        np.testing.assert_allclose(local_park(wider), local_park(baseline), atol=1e-12)

    def test_reject_mount_outside_retained_beam(self):
        """Reject wider bases whose existing plates would overhang the beam."""
        source = _make_profile("core", 101)
        source.data["robots"] = None
        with self.assertRaisesRegex(ValueError, "ARM_BASE_SPACING_EXCEEDS_EXISTING_BEAM"):
            _install_record(source, {"arm_base_spacing_m": 0.9})

    def test_match_reordered_cells_and_connectors(self):
        """Match original identities even when robot insertion reorders rows."""
        old = {("wire_0", "cell", 0.0, 0.5): 2, ("wire_0", "connector", 0): 0}
        new = {("wire_0", "connector", 0): 18, ("wire_0", "cell", 0.0, 0.5): 20}
        source, target = _pair_rows(old, new)
        np.testing.assert_array_equal(source, [2, 0])
        np.testing.assert_array_equal(target, [20, 18])

    def test_reject_changed_material_interval(self):
        """Reject a resampled cable instead of partially copying its state."""
        with self.assertRaisesRegex(ValueError, "MATERIAL_IDENTITIES_DIFFER"):
            _pair_rows({("wire", "cell", 0.0, 0.5): 2}, {("wire", "cell", 0.0, 0.25): 2})

    def test_reject_lost_connector(self):
        """Require all original connector identities before assigning state."""
        with self.assertRaisesRegex(ValueError, "MATERIAL_IDENTITIES_DIFFER"):
            _pair_rows({("wire", "connector", 0): 0, ("wire", "connector", 1): 1}, {("wire", "connector", 0): 0})

    def test_pad_coverage_rejects_a_grazing_pickup(self):
        """Permit closure on finite cable coverage while rejecting a top graze."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        radius = 0.0019385
        point = np.array([0, 0, 0.75 + radius])
        c.runtime = SimpleNamespace(views=[SimpleNamespace(radius_at=lambda _: np.array([radius]))])
        c._wire = lambda _: 0
        c.measure = lambda _, o: {"point_m": point, "relative_point_m": point - np.asarray(o["tcp"][0])[:3]}
        h = GraspHandle("wire", 0.01, 0)
        o = {"tcp": [[0, 0, 0.760, 1, 0, 0, 0]], "arm_speed_m_s": [0]}
        self.assertTrue(c.grasp_capture(h, o)["ready_to_close"])
        o["tcp"][0][2] = 0.763
        self.assertFalse(c.grasp_capture(h, o)["ready_to_close"])

    def test_closing_sweep_catches_a_crossing_strand(self):
        """Reject a nonlocal strand crossing a pad even when its ends lie outside."""
        c = EpisodeSkillContext.__new__(EpisodeSkillContext)
        own = SimpleNamespace(body=0, lo=0, hi=0.02, length=0.02, radius=0.001)
        other = SimpleNamespace(body=1, lo=0.5, hi=0.54, length=0.04, radius=0.001)
        c.runtime = SimpleNamespace(
            controllers=[
                SimpleNamespace(topology=SimpleNamespace(cells=[own])),
                SimpleNamespace(topology=SimpleNamespace(cells=[other])),
            ],
            record=SimpleNamespace(data={"wires": [{"id": "own"}, {"id": "other"}]}),
        )
        c._resolve = lambda _: (0, {}, [])
        c._poses = np.array([[0, 0, 0.8, 0, 0, 0, 1], [0, 0.02, 0.8, 0, np.sqrt(0.5), 0, np.sqrt(0.5)]])
        plan = {"pose": [0, 0, 0.8, 0, 0, 0, 1], "open_m": 0.02, "closed_m": 0.01}
        h = GraspHandle("own", 0, 0)
        result = c.grasp_clearance(h, plan)
        self.assertFalse(result["clear"])
        self.assertEqual(result["nonlocal_strands"][0]["cable_id"], "other")
        c._poses[1, 1] = 0.1
        self.assertTrue(c.grasp_clearance(h, plan)["clear"])


if __name__ == "__main__":
    unittest.main()
