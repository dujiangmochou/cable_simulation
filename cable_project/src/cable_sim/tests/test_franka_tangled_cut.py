# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material provenance, loaded strain and bundle preservation across a real cut."""

import unittest
from types import SimpleNamespace

import numpy as np

from cable_sim._data_cable_geometry import rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.examples.cable._franka_clearance import ArmClearance
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._tangled_workcell import SCENE_PATH, BundleFixture, load_scene, loaded_curve, wire_config
from cable_sim.examples.cable.example_dual_franka_tangled_cut import Example
from cable_sim.scissors import CableScissors, ScissorTool
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


class TestFrankaTangledCut(unittest.TestCase):
    def test_scene_has_dynamic_product_connectors_and_explicit_loaded_strain(self):
        library = CableLibrary()
        scenes = [(SCENE_PATH, 3, 3), (SCENE_PATH.with_name("dual_franka_tangled_cut_12_wires.json"), 12, 6)]
        for path, count, minimum_unique in scenes:
            with self.subTest(scene=path.name):
                scene = load_scene(path)
                types, lengths, masses, rigidities = set(), set(), set(), set()
                self.assertEqual(len(scene["wires"]), count)
                for index, wire in enumerate(scene["wires"]):
                    config = wire_config(library, wire, segments_per_m=24, substeps=4, iterations=8)
                    types.update(config.connector(i)["type"] for i in (0, 1))
                    self.assertTrue(all(config.connector(i)["mode"] == "dynamic" for i in (0, 1)))
                    self.assertEqual(config.data["variant"]["base_id"], wire["product_id"])
                    self.assertTrue(config.data["product"]["sources"])
                    points = loaded_curve(wire, config, index, scene["table_top_m"], target=index == 0)
                    h = wire["length_m"] / config.data["cable"]["segments"]
                    np.testing.assert_allclose(
                        np.linalg.norm(np.diff(points, axis=0), axis=1),
                        h * (1 + wire["initial_axial_prestrain"]),
                        atol=1e-12,
                    )
                    self.assertEqual(config.data["cable"]["reference"]["rest_shear_stretch"], [0, 0, 1])
                    self.assertEqual(config.data["cable"]["plasticity"]["mode"], "off")
                    lengths.add(wire["length_m"])
                    masses.add(config.data["cable"]["linear_density_kg_m"])
                    rigidities.add(config.data["cable"]["section_rigidities"]["bend_Nm2"])
                self.assertGreaterEqual(len(types), minimum_unique)
                self.assertGreaterEqual(min(map(len, (lengths, masses, rigidities))), minimum_unique)

    def test_front_beam_mounts_and_table_reaching_ik_branch(self):
        """Reach the mat and raised grasp from the front-mounted IK branch."""
        rig = load_scene()["rig"]
        for name in ("grasp_arm", "scissor_arm"):
            mount = rig[name]
            np.testing.assert_allclose(rotate(mount["rotation_xyzw"], [0, 0, 1]), [0, -1, 0], atol=1e-12)
            beam_front = rig["beam_center_m"][1] - rig["beam_size_m"][1] / 2
            self.assertAlmostEqual(mount["base_m"][1] + 0.04, beam_front)
            self.assertAlmostEqual(mount["base_m"][2], rig["beam_center_m"][2])
        arm = FrankaFixture(
            base=rig["grasp_arm"]["base_m"],
            base_rotation=rig["grasp_arm"]["rotation_xyzw"],
            gripper=True,
            label="front_arm",
            device="cpu",
        )
        for xyz in ((-0.28, -0.22, 0.75925), (-0.28, -0.22, 0.86925), (-0.38, -0.245, 1.04925), (-0.44, -0.26, 0.88)):
            arm.solve([*xyz, 1, 0, 0, 0], iterations=200)
            np.testing.assert_allclose(arm.tcp()[:3], xyz, atol=1e-4)

    def test_opposite_connector_uses_a_reachable_equivalent_shear_plane(self):
        """Reversing material direction must not force an unreachable wrist flip."""
        demo = Example.__new__(Example)
        demo.args = SimpleNamespace(cut_s=1.64)
        demo.scene = load_scene()
        demo.ik_iterations = 24
        demo.grasp_end_index, demo.cut_roll, demo.cycles = 1, None, [{}]
        demo._section = lambda s: (np.array([-0.27709, -0.11413, 0.93871]), np.array([-0.587357, -0.120730, 0.800272]))
        rig = load_scene()["rig"]
        demo.right = FrankaFixture(
            base=rig["scissor_arm"]["base_m"],
            base_rotation=rig["scissor_arm"]["rotation_xyzw"],
            initial_joints=rig["scissor_arm"]["initial_joints_rad"],
            gripper=False,
            label="scissor",
            device="cpu",
        )
        demo.left = FrankaFixture(
            base=rig["grasp_arm"]["base_m"],
            base_rotation=rig["grasp_arm"]["rotation_xyzw"],
            gripper=True,
            label="gripper",
            device="cpu",
        )
        demo.left.solve([-0.28, -0.22, 0.75925, 1, 0, 0, 0], iterations=200)
        demo.left.solve([-0.38, -0.245, 1.04925, 1, 0, 0, 0], iterations=160)
        demo.arm_clearance = ArmClearance(demo.left, demo.right)
        demo.park = np.asarray(rig["scissor_park_pose"])
        demo.right.q = np.asarray(rig["scissor_ready_joints_rad"])
        demo.right.ik_q.assign(demo.right.q[None])
        demo.right.fk(demo.right.q)
        demo.ready = demo.right.tcp().copy()
        goal = demo._aim_cut()
        self.assertLess(demo.cycles[-1]["planned_ik_error_m"], 0.004)
        demo.right.fk(demo.scissor_paths[0][len(demo.scissor_paths[0]) // 2])
        approach = demo.right.tcp()
        np.testing.assert_allclose(goal[:3] - approach[:3], 0.065 * rotate(goal[3:], [1, 0, 0]), atol=1e-4)
        for joints in demo.scissor_paths[0]:
            demo.right.fk(joints)
            self.assertLessEqual(demo.arm_clearance.penetration()[0], 0.001)
        np.testing.assert_allclose(demo.right.tcp()[:3], goal[:3], atol=1e-4)
        self.assertLessEqual(demo.arm_clearance.penetration()[0], 0.001)
        reference = demo.scissor_paths[0][-1]
        demo.scissor_offset = np.zeros_like(reference)
        shifted = goal.copy()
        shifted[1] += 0.01
        for _ in range(20):
            joints = demo._track_scissor(reference, shifted)
            self.assertLessEqual(np.max(np.abs(joints - reference - demo.scissor_offset)), 0.03001)
            demo.scissor_offset = joints - reference
            demo.right.fk(joints)
            self.assertLessEqual(demo.arm_clearance.penetration()[0], 0.001)
        center = demo.right.tcp()[:3] + rotate(demo.right.tcp()[3:], [0.065, 0, 0])
        desired = shifted[:3] + rotate(shifted[3:], [0.065, 0, 0])
        np.testing.assert_allclose(center, desired, atol=0.004)

    def test_separated_bases_and_neutral_scissor_wrist(self):
        """Keep the wider installation and initialize the cutter away from joint limits."""
        rig = load_scene()["rig"]
        spacing = rig["scissor_arm"]["base_m"][0] - rig["grasp_arm"]["base_m"][0]
        self.assertAlmostEqual(spacing, 0.64)
        right = FrankaFixture(
            base=rig["scissor_arm"]["base_m"],
            base_rotation=rig["scissor_arm"]["rotation_xyzw"],
            initial_joints=rig["scissor_arm"]["initial_joints_rad"],
            gripper=False,
            label="right",
            device="cpu",
        )
        lower = right.model.joint_limit_lower.numpy()
        upper = right.model.joint_limit_upper.numpy()
        self.assertGreater(float(np.minimum(right.q - lower, upper - right.q).min()), 0.15)
        np.testing.assert_allclose(right.tcp(), rig["scissor_park_pose"], atol=1e-5)
        np.testing.assert_allclose(right.q, rig["scissor_ready_joints_rad"], atol=1e-7)

    def test_cross_arm_collision_checker_detects_overlapping_urdf_meshes(self):
        """Detect mesh overlap and clear it when the second robot moves away."""
        left = FrankaFixture(base=(0, 0, 0), gripper=True, label="left", device="cpu")
        right = FrankaFixture(base=(0.01, 0, 0), gripper=False, label="right", device="cpu")
        check = ArmClearance(left, right)
        self.assertGreater(check.penetration()[0], 0.01)
        right._poses[:, 0] += 2
        self.assertEqual(check.penetration()[0], 0.0)

    def test_cut_preserves_other_strands_and_all_their_material_history(self):
        library = CableLibrary()
        config = library.load("usb_cc_60w_pvc_1m_white")
        config.data["cable"]["segments"] = 12
        config.data["simulation"]["iterations"] = 8
        background = library.create(config, origin=(0.6, 0, 0.5), ground=False, gravity=0, device="cpu")
        bundle, tool = BundleFixture([background]), ScissorTool(angle=0.8)
        primary = library.create(
            config,
            origin=(0.065, 0, -0.47),
            direction=(0, 0, 1),
            ground=False,
            gravity=0,
            tools=[tool],
            fixtures=[bundle],
            device="cpu",
        )
        bundle.initialize(primary)
        cut = CableScissors(primary, [tool])
        bodies, joints = bundle.bodies[0], bundle.joints[0]
        initial_poses = primary.state.body_q.numpy()[bodies].copy()
        velocity = primary.state.body_qd.numpy()
        velocity[bodies, :3] = [0.2, -0.1, 0.05]
        primary.state.body_qd.assign(velocity)
        memories = {}
        for name in _HISTORY_FIELDS:
            field = getattr(primary.state.vbd, f"cosserat_{name}")
            data = field.numpy()
            data[joints] = 0.012
            field.assign(data)
            memories[name] = data[joints].copy()
        coefficients = primary.model.vbd.cosserat_linear_stiffness.numpy()[joints].copy()
        total_mass = primary.model.body_mass.numpy().sum()
        tool.command(angle=-0.16)
        events = cut._detect(primary.state.body_q.numpy())
        self.assertEqual(len(events), 1)
        self.assertTrue(cut.topology.apply(events[0]))
        self.assertEqual(len(cut.topology.fragments), 2)
        np.testing.assert_array_equal(primary.state.body_q.numpy()[bodies], initial_poses)
        np.testing.assert_array_equal(primary.state.body_qd.numpy()[bodies], velocity[bodies])
        np.testing.assert_array_equal(primary.model.vbd.cosserat_linear_stiffness.numpy()[joints], coefficients)
        for name, expected in memories.items():
            np.testing.assert_array_equal(getattr(primary.state.vbd, f"cosserat_{name}").numpy()[joints], expected)
        self.assertAlmostEqual(float(primary.model.body_mass.numpy().sum()), float(total_mass), delta=1e-7)
        # The standalone source remains an independent instance.
        np.testing.assert_array_equal(background.state.body_qd.numpy(), 0)

    def test_tension_uses_axial_energy_and_excludes_disabled_joints(self):
        library = CableLibrary()
        config = library.load("usb_cc_60w_pvc_1m_white")
        config.data["cable"]["segments"] = 12
        tool = ScissorTool(mount_pose=(2, 0, 0, 0, 0, 0, 1))
        asset = library.create(
            config, origin=(0.06, -0.01, 0.8), direction=(0, 0, 1), ground=False, gravity=0, tools=[tool], device="cpu"
        )
        demo = Example.__new__(Example)
        demo.asset, demo.cutting = asset, CableScissors(asset, [tool])
        demo.parameter_model, demo.grasp_s, demo.table_z = None, 0.0, 0.75
        demo.grasp_end_index = 0
        force, _ = demo._resistance()
        self.assertLess(force, 0.002)
        poses = asset.state.body_q.numpy()
        poses[asset.rod_bodies[0], 2] += 0.001
        asset.state.body_q.assign(poses)
        force, _ = demo._resistance()
        expected = 900 / (1 / 12 / 2) * 0.001
        self.assertAlmostEqual(force, expected, delta=0.002)
        flags = asset.model.joint_enabled.numpy()
        flags[asset.material_joints[0]] = False
        asset.model.joint_enabled.assign(flags)
        demo.parameter_model = None
        self.assertEqual(demo._resistance()[0], 0.0)


if __name__ == "__main__":
    unittest.main()
