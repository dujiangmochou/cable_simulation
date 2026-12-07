# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Episode reproducibility, shared cutting, state transfer and task predicates."""

import json
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import rotate
from cable_sim._episode_geometry import _segment_distances, crossing_order
from cable_sim._episode_runtime import EpisodeRuntime, TaskMonitor
from cable_sim.cable_library import CableLibrary
from cable_sim.episodes import CableCountSchedule, EpisodeGenerator, EpisodeRecord, _sample
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


class TestEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.config.log_level = wp.LOG_WARNING
        cls.generator = EpisodeGenerator()
        # Material/cutter tests use the small difficulty-specific fixtures.
        # Exercise the production count distribution separately below.
        cls.generator.settings["removal"].pop("wire_count")

    def test_gaussian_count_probabilities_bounds_and_seed(self):
        generator = EpisodeGenerator()
        spec = generator.settings["removal"]["wire_count"]
        rng = np.random.default_rng(9173)
        counts = np.array([_sample(rng, spec) for _ in range(20000)])
        self.assertEqual((counts.min(), counts.max()), (3, 40))
        for band in spec["batch_bands"]:
            lo, hi = band["range"]
            self.assertAlmostEqual(float(np.mean((counts >= lo) & (counts <= hi))), band["probability"], delta=0.012)
        for seed in range(100, 110):
            count = generator.sample_wire_count("removal", seed)
            self.assertEqual(count, generator.sample_wire_count("removal", seed, sub_seeds={"camera": 5}))
            self.assertEqual(count, generator.sample_wire_count("removal", seed, sub_seeds={"initialization": 7}))
        record = generator.generate("removal", 101)
        self.assertEqual(len(record.data["wires"]), generator.sample_wire_count("removal", 101))
        generator.settings["removal"]["wire_count"] = {"distribution": "constant", "value": 7}
        self.assertEqual(generator.sample_wire_count("removal", 101), 7)
        generator.settings["removal"]["wire_count"]["value"] = 2
        with self.assertRaisesRegex(ValueError, "at least 3 cables"):
            generator.sample_wire_count("removal", 101)

    def test_count_batch_quotas_preserve_individual_seeds(self):
        generator = EpisodeGenerator()
        schedule = CableCountSchedule(generator.settings, 10)
        self.assertEqual(schedule.quotas, [3, 5, 2])
        accepted = []
        for seed in range(101, 301):
            count = generator.sample_wire_count("removal", seed)
            if schedule.can_accept(count):
                schedule.accept(count)
                accepted.append((seed, count))
            if len(accepted) == 10:
                break
        self.assertEqual(schedule.counts, [3, 5, 2])
        for seed, count in accepted:
            self.assertEqual(generator.sample_wire_count("removal", seed), count)
            self.assertFalse(schedule.can_accept(count))
        self.assertFalse(CableCountSchedule(generator.settings, 9).bands)
        self.assertFalse(CableCountSchedule(generator.settings, 10, enabled=False).bands)
        self.assertEqual(sum(CableCountSchedule(generator.settings, 17).quotas), 17)

    def test_snapshot_only_never_falls_back_to_generation(self):
        from cable_sim.examples.cable._episode_demo import EpisodeDemo  # noqa: PLC0415

        args = SimpleNamespace(initialization_attempts=1, snapshot_only=True, episode=None)
        with patch.object(EpisodeGenerator, "generate", side_effect=AssertionError("Sampler must not run")):
            with self.assertRaisesRegex(ValueError, "requires --episode"):
                EpisodeDemo(None, args)

    def test_seed_roundtrip_and_camera_stream(self):
        a = self.generator.generate("removal", 101)
        b = self.generator.generate("removal", 101)
        self.assertEqual(a.fingerprint, b.fingerprint)
        camera = self.generator.generate("removal", 101, sub_seeds={"camera": 888})
        self.assertEqual(a.data["wires"], camera.data["wires"])
        self.assertEqual(a.data["task"], camera.data["task"])
        self.assertNotEqual(a.data["camera"], camera.data["camera"])
        self.assertEqual(a.physics_fingerprint, camera.physics_fingerprint)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            a.save(path)
            self.assertEqual(a.fingerprint, EpisodeRecord.load(path).fingerprint)

    def test_appearance_does_not_change_mechanics_or_initialization(self):
        a = self.generator.generate("removal", 101)
        b = self.generator.generate("removal", 101, sub_seeds={"appearance": 222})
        self.assertEqual(a.physics_fingerprint, b.physics_fingerprint)
        for wa, wb in zip(a.data["wires"], b.data["wires"], strict=True):
            self.assertEqual(wa["initial_points_m"], wb["initial_points_m"])
            ca, cb = wa["config"]["cable"], wb["config"]["cable"]
            for key in ("length_m", "radius_m", "linear_density_kg_m", "section_rigidities", "damping_time_s"):
                self.assertEqual(ca[key], cb[key])
            self.assertNotEqual(ca["surface"], cb["surface"])

    def test_random_endpoints_have_no_added_straight_leaders(self):
        record = self.generator.generate("removal", 101)
        variant = self.generator.generate("removal", 101, sub_seeds={"initialization": 321})
        for wire, other in zip(record.data["wires"], variant.data["wires"], strict=True):
            self.assertEqual(wire["initialization"]["endpoint_policy"], "random_pose_without_straight_leaders")
            p = np.asarray(wire["initial_points_m"])
            edges = np.diff(p, axis=0)
            edges /= np.linalg.norm(edges, axis=1)[:, None]
            for first, second in ((0, 1), (-1, -2)):
                self.assertLess(float(edges[first] @ edges[second]), 0.9999)
            self.assertFalse(np.allclose(p[[0, -1]], np.asarray(other["initial_points_m"])[[0, -1]]))
        retargeted = self.generator.generate("removal", 101, sub_seeds={"task": 777})
        self.assertEqual(record.data["initialization_process"], retargeted.data["initialization_process"])
        for wire, other in zip(record.data["wires"], retargeted.data["wires"], strict=True):
            self.assertEqual(wire["initial_points_m"], other["initial_points_m"])
            self.assertEqual(wire["initial_twist_rad"], other["initial_twist_rad"])

    def test_robot_rigs_are_resolved_and_mounts_clear_complete_board(self):
        from cable_sim.examples.cable._tangled_workcell import load_scene  # noqa: PLC0415
        from cable_sim.routing import RoutingBench, RoutingLayout  # noqa: PLC0415

        routing = self.generator.generate("routing", 101)
        bench = RoutingBench(RoutingLayout(routing.data["layout"]))
        self.assertEqual(len(routing.data["robots"]["arms"]), 2)
        for arm in routing.data["robots"]["arms"]:
            self.assertGreater(arm["base_xy_m"][1] - 0.095, bench.size[1] / 2)
            self.assertLess(arm["base_xy_m"][1] + 0.095, bench.table_size[1] / 2)
        removal = self.generator.generate("removal", 101)
        self.assertEqual(removal.data["robots"]["rig"], load_scene()["rig"])

    def test_removal_minimum_count_and_irregular_shape(self):
        for difficulty in ("simple", "medium", "complex"):
            record = self.generator.generate("removal", 101, difficulty=difficulty)
            self.assertGreaterEqual(len(record.data["wires"]), 3)
            for wire in record.data["wires"]:
                shape = wire["initialization"]["coil_shape"]
                self.assertEqual(shape["kind"], "random_spatial_bights")
                self.assertGreater(shape["turns"], 1)
                self.assertGreaterEqual(shape["bend_direction_reversals"], 2)
                points = np.asarray(wire["initial_points_m"])
                segments = np.stack((points[:-1], points[1:]), axis=1)
                distance = _segment_distances(segments, segments)
                mask = np.abs(np.arange(len(segments))[:, None] - np.arange(len(segments))[None]) > 2
                diameter = 2 * wire["config"]["cable"]["radius_m"]
                self.assertGreater(float(distance[mask].min()) - diameter, 0.002)
                self.assertGreater(np.ptp(points[:, 2]), 0.05)
            order = record.data["placement_order"]
            for lower, upper in pairwise(order):
                below = np.asarray(record.data["wires"][lower]["initial_points_m"])
                above = np.asarray(record.data["wires"][upper]["initial_points_m"])
                self.assertGreater(above[:, 2].min() - below[:, 2].max(), 0.05)
        generator = EpisodeGenerator()
        generator.settings["removal"].pop("wire_count")
        generator.settings["difficulty"]["simple"]["wire_count_range"] = [2, 2]
        with self.assertRaisesRegex(ValueError, "at least 3 cables"):
            generator.generate("removal", 101)

    def test_layered_coils_are_distinguished_from_mixed_crossings(self):
        # Identical projected crossings can be either one complete top layer or
        # alternating physical over/under relationships. Do not count them alike.
        a = np.array([[[-1, 0, 0], [1, 0, 0]]], dtype=float)
        b = np.array([[[-0.5, -1, 0.01], [-0.5, 1, 0.01]], [[0.5, -1, 0.01], [0.5, 1, 0.01]]])
        self.assertFalse(crossing_order(a, b, 0.002)["mixed"])
        b[1, :, 2] = -0.01
        order = crossing_order(a, b, 0.002)
        self.assertEqual((order["over"], order["under"]), (1, 1))
        self.assertTrue(order["mixed"])
        record = self.generator.generate("removal", 101)
        self.assertEqual(record.data["initialization_process"]["kind"], "physical_bight_pick_place")
        self.assertEqual(len(record.data["initialization_process"]["actions"]), 2 * len(record.data["wires"]))

    def test_routing_uses_nine_segments_and_separate_loaded_state(self):
        """Keep random demo tiling at 3 x 3 individual board segments."""
        from cable_sim.routing import RoutingBench, RoutingLayout  # noqa: PLC0415

        for difficulty in ("simple", "medium", "complex"):
            self.assertEqual(self.generator.sample_wire_count("routing", 101, difficulty=difficulty), 1)
        record = self.generator.generate("routing", 101)
        bench = RoutingBench(RoutingLayout(record.data["layout"]))
        parts = [v for v in bench.visuals if "board_segment" in v[1]]
        self.assertEqual(len(parts), 9)
        self.assertEqual(bench.tile_mode, "segment")
        np.testing.assert_allclose(bench.size, [0.6002, 0.4802])
        target = np.asarray(record.data["task"]["target_polyline_m"])
        initial = np.asarray(record.data["wires"][0]["initial_points_m"])
        self.assertGreater(float(np.linalg.norm(initial[:, None] - target[None], axis=-1).min(axis=1).mean()), 0.05)
        self.assertEqual(record.data["validation"]["reference_execution"], "not_run")

    def test_routing_release_footprint_stays_on_flat_board(self):
        """Include real plug proxies when placing the coil before physical release."""
        from cable_sim.routing import RoutingBench, RoutingLayout  # noqa: PLC0415

        library = CableLibrary()
        for seed in (101, 102, 103):
            record = self.generator.generate("routing", seed)
            bench = RoutingBench(RoutingLayout(record.data["layout"]))
            wire = record.data["wires"][0]
            config = record.config(wire)
            asset = library.create(
                config,
                initial_points=wire["initial_points_m"],
                initial_twist_rad=wire["initial_twist_rad"],
                initial_roll_rad=wire.get("initial_roll_rad", 0.0),
                ground=False,
                device="cpu",
            )
            poses = asset.state.body_q.numpy()
            points = np.asarray(wire["initial_points_m"])
            lower, upper = (
                points[:, :2].min(0) - config.data["cable"]["radius_m"],
                points[:, :2].max(0) + config.data["cable"]["radius_m"],
            )
            for end in (0, 1):
                pose = poses[asset.plug_bodies[end]]
                for proxy in config.connector(end)["collision"]:
                    local, radius = proxy_samples(proxy)
                    world = pose[:3] + rotate(pose[3:], local)
                    lower = np.minimum(lower, (world[:, :2] - radius[:, None]).min(0))
                    upper = np.maximum(upper, (world[:, :2] + radius[:, None]).max(0))
            self.assertTrue(np.all(lower > bench.offset - bench.size / 2))
            self.assertTrue(np.all(upper < bench.offset + bench.size / 2))
            unloaded = library.create(config, ground=False, device="cpu")
            np.testing.assert_array_equal(asset.model.body_q.numpy(), unloaded.model.body_q.numpy())
            np.testing.assert_array_equal(asset.model.body_mass.numpy(), unloaded.model.body_mass.numpy())

    def test_random_fixture_models_cover_five_types_and_supplied_replacements(self):
        """Sample five fixture types with the supplied C, peg and base meshes."""
        from cable_sim.routing import RoutingBench, RoutingLayout  # noqa: PLC0415

        seen, layouts = set(), []
        for seed in range(101, 121):
            _, rng, level = self.generator._sampling_context("routing", seed, "simple", None)
            layout, _ = self.generator._layout(rng, level)
            bench = RoutingBench(RoutingLayout(layout))
            seen.update(f["type"] for f in layout["fixtures"])
            layouts.append([f["type"] for f in layout["fixtures"]])
            for f in layout["fixtures"]:
                replacements = {"c": "clip_Xiaolong_v1", "peg": "round_clip_v1", "base": "clip_support_v1"}
                if f["type"] in replacements:
                    self.assertEqual(f["asset"], replacements[f["type"]])
                    self.assertNotIn("hole", f)
                    self.assertEqual(len(f["local_xy_m"]), 2)
                else:
                    self.assertNotIn("asset", f)
                    self.assertTrue(0 <= f["hole"][0] < 20 and 0 <= f["hole"][1] < 15)
            for label, name, pose, _, _ in bench.visuals:
                if label.startswith(("M", "alignment/")):
                    continue
                self.assertGreaterEqual(float(pose[2]), bench.top - 1e-9, label)
                self.assertNotEqual(name, "U-Clip-wide")
        self.assertEqual(seen, {"peg", "c", "u", "y", "base"})
        self.assertGreater(len({tuple(kinds) for kinds in layouts}), 1)
        _, rng, level = self.generator._sampling_context("routing", 101, "simple", None)
        again, _ = self.generator._layout(rng, level)
        self.assertEqual(layouts[0], [f["type"] for f in again["fixtures"]])

    def test_five_type_routing_records_save_and_reload(self):
        """Serialize original guide centers and F5 hover constraints as JSON."""
        with tempfile.TemporaryDirectory() as directory:
            for seed in (101, 102, 106):
                record = self.generator.generate("routing", seed)
                path = Path(directory) / f"{seed}.json"
                record.save(path)
                self.assertEqual(EpisodeRecord.load(path).fingerprint, record.fingerprint)
            _, rng, level = self.generator._sampling_context("routing", 104, "medium", None)
            layout, _ = self.generator._layout(rng, level)
            self.assertGreater(len(layout["fixtures"]), 2)

    def _runtime(self, *, robots=False, isolated=True):
        record = self.generator.generate("removal", 101)
        # These material-level tests isolate the cutter from robot IK.
        if not robots:
            record.data["robots"] = None
        for wire in record.data["wires"]:
            wire["config"]["cable"]["segments"] = 12
            p = np.asarray(wire["initial_points_m"])
            s = np.linspace(0, 1, len(p))
            wire["initial_points_m"] = np.stack(
                [np.interp(np.linspace(0, 1, 13), s, p[:, i]) for i in range(3)], axis=-1
            ).tolist()
            if isolated:
                # Topology-transfer tests need one section in the blade region;
                # dense random coils may legitimately yield several simultaneous cuts.
                length = wire["config"]["cable"]["length_m"]
                index = int(wire["id"].split("_")[-1])
                wire["initial_points_m"] = np.c_[
                    np.linspace(-length / 2, length / 2, 13),
                    np.full(13, index * 0.2),
                    np.full(13, 1.2 + index * 0.15),
                ].tolist()
        return EpisodeRuntime(record, device="cpu", initialize=False)

    def test_scissor_scene_measurement_preserves_solver_contact_rows(self):
        """Keep diagnostic and checkpoint queries out of the live contact pipeline."""
        runtime = self._runtime()
        self.assertIsNotNone(runtime.tool)
        runtime.asset.pipeline.collide(runtime.asset.state, runtime.asset.contacts)
        names = (
            "rigid_contact_count",
            "rigid_contact_shape0",
            "rigid_contact_shape1",
            "rigid_contact_point0",
            "rigid_contact_point1",
            "rigid_contact_normal",
        )
        before = {name: getattr(runtime.asset.contacts, name).numpy().copy() for name in names}
        poses = runtime.asset.state.body_q.numpy().copy()
        with patch.object(runtime.asset.pipeline, "collide", side_effect=AssertionError("Live query advanced")):
            runtime.diagnostics()
            with tempfile.TemporaryDirectory() as directory:
                runtime.save_state(directory, "diagnostic")
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(runtime.asset.contacts, name).numpy(), values)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), poses)

    def test_robot_command_wrist_attachment_snapshot_and_cut_rebuild(self):
        from cable_sim._data_cable_geometry import inverse, multiply, rotate  # noqa: PLC0415

        runtime = self._runtime(robots=True)
        robots = runtime.robots
        self.assertEqual([len(a.pads) for a in robots.arms], [2, 0])
        arm = robots.arms[0]
        original = arm.q.copy()
        goal = arm.tcp().copy()
        goal[2] += 0.02
        robots.command_pose(0, goal)
        np.testing.assert_array_equal(arm.q, original)
        robots.advance(0.02)
        self.assertLessEqual(float(np.abs(arm.q[:7] - original[:7]).max()), 0.0160001)
        np.testing.assert_allclose(runtime.tool.mount_pose, robots.arms[1].tcp(), atol=1e-7)
        self.assertTrue(
            all(
                runtime.asset.model.body_flags.numpy()[a.bodies].min() & int(newton.BodyFlags.KINEMATIC)
                for a in robots.arms
            )
        )
        poses = runtime.asset.state.body_q.numpy().copy()
        robots.write_targets(poses)
        poses[runtime.tool.bodies] = runtime.tool.poses()
        for state in (runtime.asset.state, runtime.asset.output):
            state.body_q.assign(poses)
        with tempfile.TemporaryDirectory() as directory:
            runtime.save_state(directory, "initial")
            joints = [a.q.copy() for a in robots.arms]
            robots.advance(0.02)
            runtime.restore_initial(Path(directory) / "initial.npz")
            np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), poses)
            for a, q in zip(robots.arms, joints, strict=True):
                np.testing.assert_array_equal(a.q, q)
        # Put a test section inside the actual wrist-mounted blade region;
        # only its subsequent open-to-closed stroke authorizes the topology edit.
        controller = runtime.controllers[1]
        cell = controller.topology.cells[5]
        poses = runtime.asset.state.body_q.numpy().copy()
        origin = poses[cell.body].copy()
        cutter = runtime.tool.mount_pose
        rotation = multiply(cutter[3:], inverse(origin[3:]))
        center = cutter[:3] + rotate(cutter[3:], [0.065, 0, 0])
        bodies = runtime.views[1].rod_bodies + runtime.views[1].plug_bodies
        poses[bodies, :3] = center + rotate(rotation, poses[bodies, :3] - origin[:3])
        poses[bodies, 3:] = np.array([multiply(rotation, q) for q in poses[bodies, 3:]])
        runtime.asset.state.body_q.assign(poses)
        controller._previous_cable = poses.copy()
        controller._previous[runtime.tool] = (cutter.copy(), 0.8)
        runtime.tool.command(angle=-0.2)
        events = controller._detect(poses)
        self.assertEqual(len(events), 1)
        self.assertTrue(controller.topology.apply(events[0]))
        runtime._sync(controller.asset)
        for a in robots.arms:
            np.testing.assert_array_equal(runtime.asset.state.body_q.numpy()[a.bodies], poses[a.bodies])
        self.assertEqual(len(runtime.fragments(1)), 2)

    def test_initialization_spring_limits_force_and_keeps_material_dynamic(self):
        runtime = self._runtime()
        body = runtime.views[0].rod_bodies[5]
        before = runtime.asset.state.body_q.numpy().copy()
        flags = runtime.asset.model.body_flags.numpy().copy()
        target = before[body, :3] + [0, 0, 0.15]
        runtime._placement_force = (body, target, 15.0, 0.1, 0.02)
        runtime.step(1 / 1440, detect=False)
        np.testing.assert_array_equal(runtime.asset.model.body_flags.numpy(), flags)
        self.assertFalse(flags[body] & int(newton.BodyFlags.KINEMATIC))
        applied = runtime.asset.output.body_f.numpy()[body, :3]
        self.assertLessEqual(float(np.linalg.norm(applied)), 0.020001)
        self.assertGreater(float(applied[2]), 0)
        self.assertGreater(float(np.linalg.norm(runtime.asset.state.body_q.numpy()[body, :3] - target)), 0.1)

    def test_robot_reference_does_not_reposition_sampled_endpoints(self):
        from cable_sim.examples.cable._episode_removal_sequence import EpisodeRemovalSequence  # noqa: PLC0415

        runtime = self._runtime(robots=True, isolated=False)
        poses = runtime.asset.state.body_q.numpy().copy()
        sequence = EpisodeRemovalSequence(runtime)
        self.assertFalse(sequence.attempted)
        self.assertIsNone(runtime.holding)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), poses)
        sequence.plan_frame()
        self.assertTrue(sequence.attempted)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), poses)

    def _cut(self, runtime, i, fraction):
        controller = runtime.controllers[i]
        runtime.aim_scissors(i, controller.topology.length * fraction)
        # Synchronize the previous open pose without advancing the dynamics.
        for c in runtime.controllers:
            c._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), runtime.tool.angle)
            c._previous_cable = runtime.asset.state.body_q.numpy().copy()
        runtime.tool.command(angle=-0.2)
        events = controller._detect(runtime.asset.state.body_q.numpy())
        self.assertEqual(len(events), 1)
        self.assertTrue(controller.topology.apply(events[0]))
        runtime._sync(controller.asset)
        return events[0]

    def test_callable_cut_connection_updates_the_shared_runtime(self):
        runtime = self._runtime()
        for controller in runtime.controllers:
            controller.automatic_cutting = False
        before = runtime.asset.state.body_q.numpy().copy()
        velocities = runtime.asset.state.body_qd.numpy().copy()
        masses = runtime.asset.model.body_mass.numpy().copy()
        histories = {
            name: getattr(runtime.asset.state.vbd, f"cosserat_{name}").numpy().copy() for name in _HISTORY_FIELDS
        }
        body_count = runtime.asset.model.body_count
        s = runtime.controllers[1].topology.cells[5].hi
        event = runtime.cut_connection(1, s)
        self.assertEqual(event["trigger"], "command")
        self.assertEqual(event["cable_id"], runtime.record.data["wires"][1]["id"])
        self.assertEqual(len(runtime.fragments(1)), 2)
        self.assertTrue(all(view.model is runtime.asset.model for view in runtime.views))
        self.assertEqual(runtime.asset.model.body_count, body_count)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), before)
        np.testing.assert_array_equal(runtime.asset.state.body_qd.numpy(), velocities)
        np.testing.assert_array_equal(runtime.asset.model.body_mass.numpy(), masses)
        for name, values in histories.items():
            np.testing.assert_array_equal(getattr(runtime.asset.state.vbd, f"cosserat_{name}").numpy(), values)
        self.assertIsNone(runtime.cut_connection(1, s))
        self.assertEqual(len(runtime.events), 1)
        self.assertEqual(runtime.actions[-1]["action"], "cut_connection")

    def test_restore_commanded_cut_preserves_full_state_and_shared_topology(self):
        """Restore cuts, velocity and every material-history field together."""
        original = self._runtime()
        original.time = 0.7
        original.cut_connection(1, original.controllers[1].topology.cells[5].hi)
        original.time = 0.8
        original.cut_connection(0, original.controllers[0].topology.cells[3].hi)
        values = np.arange(original.asset.model.body_count * 6, dtype=np.float32).reshape(-1, 6) * 1e-5
        original.asset.state.body_qd.assign(values)
        for index, name in enumerate(_HISTORY_FIELDS):
            field = getattr(original.asset.state.vbd, f"cosserat_{name}")
            field.assign(np.full(field.numpy().shape, 0.01 * (index + 1), dtype=np.float32))
        with tempfile.TemporaryDirectory() as directory:
            original.save_state(directory, "checkpoint")
            restored = self._runtime()
            restored.restore_state(Path(directory) / "checkpoint.npz")
        self.assertEqual(restored.time, original.time)
        self.assertEqual(restored.events, original.events)
        for name in ("body_q", "body_qd"):
            np.testing.assert_array_equal(
                getattr(restored.asset.state, name).numpy(), getattr(original.asset.state, name).numpy()
            )
        for name in _HISTORY_FIELDS:
            np.testing.assert_array_equal(
                getattr(restored.asset.state.vbd, f"cosserat_{name}").numpy(),
                getattr(original.asset.state.vbd, f"cosserat_{name}").numpy(),
            )
        for name in ("joint_enabled", "body_q", "joint_X_p", "joint_X_c", "body_mass", "body_inertia"):
            np.testing.assert_array_equal(
                getattr(restored.asset.model, name).numpy(), getattr(original.asset.model, name).numpy()
            )
        self.assertTrue(all(view.model is restored.asset.model for view in restored.views))
        for i in range(len(original.views)):
            self.assertEqual(restored.fragments(i), original.fragments(i))

    def test_every_wire_cuts_and_shared_material_is_conserved(self):
        runtime = self._runtime()
        before = [c.topology.invariants() for c in runtime.controllers]
        original_mass = float(runtime.asset.model.body_mass.numpy().sum())
        self._cut(runtime, 1, 0.4)
        self._cut(runtime, 0, 0.5)
        self._cut(runtime, 1, 0.7)
        self.assertEqual(
            [len(c.topology.fragments) for c in runtime.controllers], [2, 3] + [1] * (len(runtime.views) - 2)
        )
        np.testing.assert_allclose(float(runtime.asset.model.body_mass.numpy().sum()), original_mass, rtol=5e-7)
        for i, controller in enumerate(runtime.controllers):
            after = controller.topology.invariants()
            self.assertAlmostEqual(before[i]["reference_length_m"], after["reference_length_m"])
            self.assertAlmostEqual(before[i]["cable_mass_kg"], after["cable_mass_kg"], places=7)
            fragments = runtime.fragments(i)
            if len(fragments) == 1:
                self.assertEqual(fragments[0]["plug_ends"], [0, 1])
            else:
                self.assertEqual(fragments[0]["plug_ends"], [0])
                self.assertEqual(fragments[-1]["plug_ends"], [1])
            self.assertTrue(all(f["cable_id"] == runtime.record.data["wires"][i]["id"] for f in fragments))

    def test_cross_cable_cut_preserves_other_velocity_and_history(self):
        runtime = self._runtime()
        n = runtime.asset.model.body_count
        velocity = np.zeros((n, 6), dtype=np.float32)
        velocity[:, :3] = [0.01, 0.02, 0.03]
        velocity[:, 3:] = [0.1, 0.2, 0.3]
        runtime.asset.state.body_qd.assign(velocity)
        histories = {}
        for field in _HISTORY_FIELDS:
            a = getattr(runtime.asset.state.vbd, f"cosserat_{field}")
            values = np.ones_like(a.numpy()) * 0.003
            a.assign(values)
            histories[field] = values
        untouched = runtime.views[0].rod_bodies + runtime.views[0].plug_bodies
        positions = runtime.asset.state.body_q.numpy()[untouched].copy()
        self._cut(runtime, 1, 0.4)
        np.testing.assert_array_equal(runtime.asset.state.body_qd.numpy()[untouched], velocity[untouched])
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy()[untouched], positions)
        for field, values in histories.items():
            np.testing.assert_array_equal(getattr(runtime.asset.state.vbd, f"cosserat_{field}").numpy(), values)

    def test_open_scissors_and_rigid_translation_never_cut(self):
        runtime = self._runtime()
        runtime.aim_scissors(1, runtime.controllers[1].topology.length * 0.4)
        controller = runtime.controllers[1]
        state = runtime.asset.state.body_q.numpy()
        controller._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), 0.8)
        self.assertEqual(controller._detect(state), [])
        runtime.tool.command(angle=1.0)
        self.assertEqual(controller._detect(state), [])
        runtime.tool.command(angle=-0.2)
        controller._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), -0.2)
        runtime.tool.command(mount_pose=runtime.tool.mount_pose + np.array([0.01, 0, 0, 0, 0, 0, 0]))
        self.assertEqual(controller._detect(state), [])

    def test_physical_properties_reach_shared_model(self):
        runtime = self._runtime()
        model = runtime.asset.model
        for i, wire in enumerate(runtime.record.data["wires"]):
            config = wire["config"]
            view = runtime.views[i]
            mass = model.body_mass.numpy()[view.rod_bodies].sum()
            expected = config["cable"]["length_m"] * config["cable"]["linear_density_kg_m"]
            self.assertAlmostEqual(float(mass), expected, places=7)
            for end, body in enumerate(view.plug_bodies):
                plug = view.specs[end]
                self.assertAlmostEqual(float(model.body_mass.numpy()[body]), plug["mass_kg"], places=7)
                np.testing.assert_allclose(model.body_com.numpy()[body], plug["com_m"], atol=1e-8)
            self.assertTrue(
                np.all(model.shape_material_mu.numpy()[view.rod_shapes] == np.float32(config["simulation"]["friction"]))
            )
            self.assertTrue(np.all(model.vbd.cosserat_linear_stiffness.numpy()[view.material_joints, 0] > 0))
            cable = config["cable"]
            h = cable["length_m"] / cable["segments"]
            rigidities = cable["section_rigidities"]
            joint = view.material_joints[2]
            linear = np.r_[rigidities["stretch_N"], rigidities["shear_axes_N"]] / h
            angular = np.r_[rigidities["bend_axes_Nm2"], rigidities["twist_Nm2"]] / h
            np.testing.assert_allclose(model.vbd.cosserat_linear_stiffness.numpy()[joint], linear, rtol=1e-6)
            np.testing.assert_allclose(model.vbd.cosserat_angular_stiffness.numpy()[joint], angular, rtol=1e-6)
            times = cable["damping_time_s"]
            np.testing.assert_allclose(
                model.vbd.cosserat_linear_damping.numpy()[joint],
                linear * [times["stretch"], times["shear"], times["shear"]],
                rtol=1e-6,
            )

    def test_cut_is_not_removal_and_mistake_is_permanent_failure(self):
        runtime = self._runtime()
        monitor = runtime.monitor
        target = runtime.record.data["task"]["target_ids"][0]
        length = runtime.controllers[0].topology.length
        monitor.cut({"cable_id": target, "material_s_m": length * 0.5}, length)
        monitor.update(runtime, 1.0)
        self.assertFalse(monitor.result["success"])
        other = next(w["id"] for w in runtime.record.data["wires"] if w["id"] != target)
        monitor.cut({"cable_id": other, "material_s_m": length * 0.5}, length)
        monitor.update(runtime, 1.0)
        self.assertTrue(monitor.result["failure"])
        self.assertIn("non_target_cut", monitor.result["failures"])

    def test_collection_requires_all_material_and_hold(self):
        runtime = self._runtime()
        task = runtime.record.data["task"]
        task["collection_bounds_m"] = [[-10, -10, -10], [10, 10, 10]]
        monitor = TaskMonitor(runtime.record)
        monitor.update(runtime, task["hold_seconds"] * 0.5)
        self.assertFalse(monitor.result["success"])
        monitor.update(runtime, task["hold_seconds"] * 0.5)
        self.assertTrue(monitor.result["success"])
        self.assertAlmostEqual(monitor.result["removed_fraction"], 1.0)
        task["collection_bounds_m"] = [[0, 0, 0], [0.001, 0.001, 0.001]]
        monitor.update(runtime, 1.0)
        self.assertFalse(monitor.result["success"])

    def test_unsupported_reference_and_section_rejected(self):
        generator = EpisodeGenerator()
        generator.settings["reference"]["base_shear_stretch"] = [0, 0, 1.1]
        with self.assertRaisesRegex(ValueError, "reference strain"):
            generator.generate("removal", 101)
        generator.settings["reference"]["base_shear_stretch"] = [0, 0, 1]
        generator.settings["cable"]["cross_section"] = "rectangular"
        with self.assertRaisesRegex(ValueError, "circular"):
            generator.generate("removal", 101)

    def test_short_fixed_remnant_requires_prior_configuration(self):
        runtime = self._runtime()
        task = runtime.record.data["task"]
        i = next(i for i, w in enumerate(runtime.record.data["wires"]) if w["id"] == task["target_ids"][0])
        self._cut(runtime, i, 0.1)
        length = runtime.controllers[i].topology.length
        task["collection_bounds_m"] = [[-10, -10, -10], [10, 10, 10]]
        task["constraints"] = [{"type": "fixed_endpoint", "cable_id": task["target_ids"][0], "end": 0}]
        task["allowed_fixed_remnant_m"] = 0.11 * length
        runtime.monitor.update(runtime, 1.0)
        self.assertTrue(runtime.monitor.result["fragments"][0]["allowed_fixed_remnant"])
        task["allowed_fixed_remnant_m"] = 0.0
        runtime.monitor.update(runtime, 1.0)
        self.assertNotIn("allowed_fixed_remnant", runtime.monitor.result["fragments"][0])

    def test_routing_near_fixture_is_not_a_passage(self):
        record = self.generator.generate("routing", 101)
        for wire in record.data["wires"]:
            wire["config"]["cable"]["segments"] = 12
            wire["initial_points_m"] = np.linspace([0, 0, 1.0], [1.0, 0, 1.0], 13).tolist()
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        runtime.monitor.update(runtime, 1.0)
        self.assertFalse(runtime.monitor.result["success"])
        self.assertFalse(runtime.monitor.result["fixture_visits"][0]["passed"])

    def test_f5_hover_checks_segment_interior_without_claiming_insertion(self):
        """Detect cable crossing an F5 hover region, then reject a lower cable."""
        record = self.generator.generate("routing", 101)
        record.data["robots"] = None
        wire = record.data["wires"][0]
        wire["config"]["cable"]["segments"] = 12
        wire["initial_points_m"] = np.linspace([-0.5, 0, 1.0], [0.5, 0, 1.0], 13).tolist()
        task = record.data["task"]
        task["constraints"] = [
            {
                "fixture_id": "F5",
                "type": "base",
                "kind": "hover",
                "pose_m_xyzw": [0.025, 0, 0.96, 0, 0, 0, 1],
                "center_local_m": [0, 0, 0.04],
                "tolerance_m": 0.012,
            }
        ]
        task["start_region_m"], task["goal_region_m"] = [[-0.5, 0, 1], 0.08], [[0.5, 0, 1], 0.08]
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        runtime.monitor.update(runtime, task["hold_seconds"])
        self.assertTrue(runtime.monitor.result["fixture_visits"][0]["passed"])
        self.assertTrue(runtime.monitor.result["success"])
        poses = runtime.asset.state.body_q.numpy()
        poses[runtime.views[0].rod_bodies, 2] -= 0.04
        runtime.asset.state.body_q.assign(poses)
        runtime.monitor.update(runtime, task["hold_seconds"])
        self.assertFalse(runtime.monitor.result["fixture_visits"][0]["passed"])
        self.assertFalse(runtime.monitor.result["success"])

    def test_routing_applies_dissipative_product_drag_to_cable_bodies(self):
        """Apply configured drag in both world and material inertia frames."""
        record = self.generator.generate("routing", 101)
        record.data["robots"] = None
        wire = record.data["wires"][0]
        wire["config"]["cable"]["segments"] = 12
        wire["initial_points_m"] = np.linspace([-0.5, 0, 1], [0.5, 0, 1], 13).tolist()
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        asset, body = runtime.asset, runtime.views[0].rod_bodies[4]
        velocity = np.zeros((asset.model.body_count, 6), dtype=np.float32)
        velocity[body] = [0.2, -0.3, 0.1, 0.4, -0.2, 0.6]
        asset.state.body_qd.assign(velocity)
        asset.state.clear_forces()
        runtime._apply_drag()
        force = asset.state.body_f.numpy()
        mass = asset.model.body_mass.numpy()[body]
        rate = wire["config"]["simulation"]["linear_drag_per_s"]
        np.testing.assert_allclose(force[body, :3], -rate * mass * velocity[body, :3], rtol=1e-6)
        self.assertLess(float(force[body] @ velocity[body]), 0)
        self.assertIsNone(runtime.tool)

    def test_routing_continues_physical_integration_without_tools_or_sleep(self):
        """Keep gravity active even when a legacy record requests sleeping."""
        record = self.generator.generate("routing", 101)
        record.data["robots"] = None
        record.data["generator_config"]["simulation"]["routing_rest"]["sleep"] = True
        wire = record.data["wires"][0]
        wire["config"]["cable"]["segments"] = 12
        wire["initial_points_m"] = np.linspace([-0.5, 0, 1], [0.5, 0, 1], 13).tolist()
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        asset = runtime.asset
        before = asset.state.body_q.numpy().copy()
        mass = asset.model.body_mass.numpy().copy()
        flags = asset.model.body_flags.numpy().copy()
        runtime.step(1 / 2400)
        self.assertIsNone(runtime.tool)
        self.assertFalse(asset.tools)
        self.assertFalse(hasattr(asset, "cutting"))
        self.assertFalse(hasattr(runtime, "sleep"))
        self.assertFalse(np.array_equal(asset.state.body_q.numpy(), before))
        velocity = asset.state.body_qd.numpy()
        self.assertLess(float(np.sum(mass * velocity[:, 2])), 0)
        np.testing.assert_array_equal(asset.model.body_mass.numpy(), mass)
        np.testing.assert_array_equal(asset.model.body_flags.numpy(), flags)

    def test_rest_check_rejects_motion_between_equal_window_endpoints(self):
        """A rest predicate must observe excursions, even with equal endpoints."""
        record = self.generator.generate("routing", 101)
        record.data["robots"] = None
        record.data["generator_config"]["simulation"]["routing_rest"] = {
            "window_s": 0.1,
            "max_seconds": 0.2,
            "max_displacement_m": 1e-5,
            "max_rotation_rad": 0.01,
            "max_frame_speed_m_s": 0.01,
            "max_speed_m_s": 0.01,
            "consecutive_windows": 2,
        }
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        origin = runtime.asset.state.body_q.numpy().copy()
        body = runtime.views[0].rod_bodies[0]

        def sample_motion(seconds, *, observer=None, **kwargs):
            for frame in range(1, round(60 * seconds) + 1):
                poses = origin.copy()
                poses[body, 0] += 0.001 * np.sin(2 * np.pi * frame / (60 * seconds))
                runtime.asset.state.body_q.assign(poses)
                if observer is not None:
                    observer(runtime)

        # This supplies a deterministic trajectory to test only the predicate.
        # Physical integration and force response have separate regression tests.
        runtime.advance = sample_motion
        result = runtime._settle_routing_rest()
        self.assertFalse(result["passed"])
        self.assertGreater(result["max_displacement_m"], 0.0008)
        np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), origin)

    def test_routing_diagnostics_preserve_contact_history_and_snapshot_replays(self):
        """Observation must preserve friction rows; replay includes their forces."""
        record = self.generator.generate("routing", 101)
        record.data["robots"] = None
        # Keep the product resolution when exercising contact with the new supports.
        runtime = EpisodeRuntime(record, initialize=False, device="cpu")
        runtime.advance(0.08, detect=False, monitor=False)
        native = runtime.asset.solver._cosserat_native
        before = native.snapshot_contact_history()
        self.assertGreater(int(before["contact_count"][0]), 0)
        runtime.diagnostics()
        for key, value in before.items():
            np.testing.assert_array_equal(native.snapshot_contact_history()[key], value)
        with tempfile.TemporaryDirectory() as directory:
            runtime.save_state(directory, "initial")
            restored = EpisodeRuntime(record, device="cpu", initial_state=Path(directory) / "initial.npz")
            self.assertNotEqual(restored.record.data["validation"]["status"], "physics_initialized")
            after = restored.asset.solver._cosserat_native.snapshot_contact_history()
            for key, value in before.items():
                np.testing.assert_array_equal(after[key], value)
            resumed = EpisodeRuntime(record, initialize=False, device="cpu")
            resumed.restore_state(Path(directory) / "initial.npz")
            np.testing.assert_array_equal(resumed.asset.state.body_q.numpy(), runtime.asset.state.body_q.numpy())
            for key, value in before.items():
                np.testing.assert_array_equal(
                    resumed.asset.solver._cosserat_native.snapshot_contact_history()[key], value
                )
            runtime.step(1 / 1440, detect=False)
            restored.step(1 / 1440, detect=False)
            np.testing.assert_allclose(
                restored.asset.state.body_q.numpy(), runtime.asset.state.body_q.numpy(), atol=2e-7
            )
            np.testing.assert_allclose(
                restored.asset.state.body_qd.numpy(), runtime.asset.state.body_qd.numpy(), atol=3e-4
            )
            path = Path(directory) / "initial.json"
            meta = json.loads(path.read_text())
            meta["initialization_status"] = "physics_initialized"
            meta["routing_rest"] = {"passed": False}
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "passed continuous rest"):
                restored.restore_initial(path.with_suffix(".npz"))
            meta.pop("routing_dynamics_version")
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "obsolete dynamics"):
                restored.restore_initial(path.with_suffix(".npz"))

    def test_initial_snapshot_restores_exact_state_and_rejects_wrong_episode(self):
        runtime = self._runtime()
        with tempfile.TemporaryDirectory() as directory:
            runtime.save_state(directory, "initial")
            expected = runtime.asset.state.body_q.numpy().copy()
            changed = expected.copy()
            changed[:, 0] += 0.01
            runtime.asset.state.body_q.assign(changed)
            runtime.restore_initial(Path(directory) / "initial.npz")
            np.testing.assert_array_equal(runtime.asset.state.body_q.numpy(), expected)
            np.testing.assert_array_equal(runtime.asset._graph_targets.numpy(), expected)
            self.assertTrue(runtime.record.data["validation"]["initial_state_replay"]["body_poses_bitwise_equal"])
            runtime.record.data["wires"][0]["config"]["cable"]["linear_density_kg_m"] *= 1.01
            with self.assertRaisesRegex(ValueError, "different resolved episode"):
                runtime.restore_initial(Path(directory) / "initial.npz")
