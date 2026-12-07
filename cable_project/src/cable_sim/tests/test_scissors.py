# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check scissors authorization, swept geometry and material topology transfer."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig, _cpu_graphs_available
from cable_sim.examples.cable.example_cable_scissors import Example
from cable_sim.scissors import CableCutSurface, CableScissors, ScissorTool
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


def scene(*, x=0.07, y=0.0, angle=0.8, device="cpu", ground=False, gravity=0, other_tools=()):
    c = CableAssetConfig.load()
    c.data["cable"]["segments"] = 8
    c.data["simulation"]["iterations"] = 16
    c.data["cable"]["surface"]["sides"] = 12
    p = np.zeros((9, 3))
    p[:, 0] = x
    p[:, 1] = y
    p[:, 2] = np.linspace(-0.32, 0.28, 9)
    tool = ScissorTool(angle=angle)
    a = CableAsset(c, p, tools=[tool, *other_tools], ground=ground, gravity=gravity, device=device)
    return a, tool, CableScissors(a, [tool])


def separate(cutting, tool, *, angle=-0.16):
    """Apply only actual detector-produced events, without advancing physical time."""
    tool.command(angle=angle)
    events = cutting._detect(cutting.asset.state.body_q.numpy())
    for event in events:
        cutting.topology.apply(event)
    return events


class TestScissors(unittest.TestCase):
    @unittest.skipUnless(_cpu_graphs_available(), "Warp CPU graph support is unavailable")
    def test_graph_targets_and_caches_follow_an_interior_cut(self):
        """An interior cut changes body count; old graphs must never be replayed."""
        a, tool, cutting = scene()
        a.use_graph = True
        for _ in range(4):
            cutting.step(0.0003)
        a.solver.check_cosserat_status()
        self.assertTrue(a._step_graphs)
        old_count, old_graphs = a.model.body_count, a._step_graphs
        before = cutting.topology.invariants()
        tool.command(angle=-0.16)
        cutting.step(0.0003)
        self.assertEqual(len(cutting.events), 1)
        self.assertEqual(a.model.body_count, old_count + 1)
        self.assertIsNot(a._step_graphs, old_graphs)
        self.assertEqual(a._graph_targets.shape, (a.model.body_count,))
        for _ in range(4):
            cutting.step(0.0003)
        a.solver.check_cosserat_status()
        self.assertEqual(len(cutting.events), 1)
        self.assertEqual(len(cutting.topology.fragments), 2)
        after = cutting.topology.invariants()
        self.assertAlmostEqual(before["reference_length_m"], after["reference_length_m"])
        self.assertAlmostEqual(before["cable_mass_kg"], after["cable_mass_kg"])
        self.assertTrue(np.isfinite(a.state.body_q.numpy()).all())
        tool.command(mount_pose=(0, 0, 0.15, 0, 0, 0, 1), angle=0.8)
        cutting.step(0.0003)
        tool.command(angle=-0.16)
        cutting.step(0.0003)
        for _ in range(3):
            cutting.step(0.0003)
        a.solver.check_cosserat_status()
        self.assertEqual(len(cutting.events), 2)
        self.assertEqual(len(cutting.topology.fragments), 3)
        self.assertEqual(a._graph_targets.shape, (a.model.body_count,))
        self.assertAlmostEqual(before["cable_mass_kg"], cutting.topology.invariants()["cable_mass_kg"])

    def test_demo_camera_stays_in_world_when_tool_moves(self):
        """Preserve both fixed demo views when the wrist translates or rotates."""
        for mode in ("overview", "tool"):
            calls = []
            ignore = lambda *args, **kwargs: None  # noqa: E731
            viewer = SimpleNamespace(
                camera=SimpleNamespace(look_at=ignore),
                set_camera=lambda calls=calls, **kwargs: calls.append(kwargs),
                begin_frame=ignore,
                end_frame=ignore,
                log_state=ignore,
                log_lines=ignore,
                log_points=ignore,
            )
            demo = Example.__new__(Example)
            demo.viewer, demo.args = viewer, SimpleNamespace(camera=mode)
            demo.tool = ScissorTool()
            demo.asset = SimpleNamespace(state=None)
            demo.renderer, demo.video = None, None
            demo.cutting = SimpleNamespace(events=[])
            demo.sim_time, demo.show_cut_debug = 0.0, False
            demo._set_camera()
            demo.render()
            demo.tool.command(mount_pose=(0.2, 0.1, 0.4, 0, np.sqrt(0.5), 0, np.sqrt(0.5)))
            demo.render()
            self.assertEqual(len(calls), 1, mode)

    def test_fixture_stays_prescribed_after_cut_under_gravity(self):
        """Keep the registered base and blades fixed across a rebuild and external forces."""
        a, tool, cutting = scene(gravity=-9.81)
        self.assertEqual(len(separate(cutting, tool)), 1)
        self.assertEqual(cutting.topology.revision, 1)
        tool.command(mount_pose=(1, 0, 0, 0, 0, 0, 1))
        poses = a.state.body_q.numpy()
        poses[tool.bodies] = tool.poses()
        a.state.body_q.assign(poses)
        cutting._previous[tool] = (tool.mount_pose.copy(), tool.angle)
        cutting._previous_cable = poses.copy()
        for _ in range(40):
            force = a.state.body_f.numpy()
            force[tool.bodies] = [0, 0, -100, 0.3, 0.5, 0.7]
            a.state.body_f.assign(force)
            cutting.step(0.0003)
            np.testing.assert_allclose(a.state.body_q.numpy()[tool.bodies], tool.poses(), atol=1e-7)
        flags = a.model.body_flags.numpy()[tool.bodies]
        self.assertTrue(np.all((flags & int(newton.BodyFlags.KINEMATIC)) != 0))

    def test_existing_clamp_follows_its_material_half(self):
        """Retain a pre-existing clamp joint on the positive half of a split cell."""

        class Clamp:
            def build(self, builder, _cfg):
                cable = builder.body_label.index("cable_segment_4")
                pose = np.asarray(builder.body_q[cable]).copy()
                pose[2] += 0.0375
                self.body = builder.add_link(
                    xform=wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:])),
                    mass=0.01,
                    inertia=wp.mat33(np.eye(3) * 1e-5),
                    lock_inertia=True,
                    is_kinematic=True,
                )
                self.joint = builder.add_joint_rod(
                    self.body,
                    cable,
                    child_xform=wp.transform(wp.vec3(0, 0, 0.0375)),
                    stretch_stiffness=1000.0,
                    shear_stiffness=1000.0,
                    bend_stiffness=1.0,
                    twist_stiffness=1.0,
                    custom_attributes={"vbd:cosserat_enabled": True},
                )

        fixture = Clamp()
        a, t, c = scene(other_tools=[fixture])
        before = a.state.body_q.numpy().copy()
        self.assertEqual(len(separate(c, t)), 1)
        child = int(a.model.joint_child.numpy()[fixture.joint])
        self.assertEqual(child, a.model.body_count - 1)
        self.assertTrue(a.model.joint_enabled.numpy()[fixture.joint])
        np.testing.assert_allclose(a.state.body_q.numpy()[fixture.body], before[fixture.body], atol=1e-8)
        point = a.state.body_q.numpy()[child, :3] + a.model.joint_X_c.numpy()[fixture.joint, :3]
        np.testing.assert_allclose(point, before[fixture.body, :3], atol=1e-7)

    def test_valid_cutting_strip_routes_edge_contacts_only(self):
        """Suppress a captured cutting bevel while retaining stationary and back contacts."""
        a, t, c = scene()
        t.command(angle=0.04)
        poses = a.state.body_q.numpy().copy()
        poses[t.bodies] = t.poses()
        a.state.body_q.assign(poses)
        pipeline = a.pipeline
        pipeline.configure([t], c.topology.cells, {t: []}, {t: False})
        pipeline.collide(a.state, a.contacts)
        full = int(a.contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(full, 0)
        pipeline.configure([t], c.topology.cells, {t: [0.32]}, {t: True})
        pipeline.collide(a.state, a.contacts)
        self.assertGreater(int(pipeline.removed.numpy()[0]), 0)
        self.assertLess(int(a.contacts.rigid_contact_count.numpy()[0]), full)
        # The same capture capability cannot suppress a contact at the blade back.
        poses[a.rod_bodies, 1] = 0.0176
        a.state.body_q.assign(poses)
        pipeline.collide(a.state, a.contacts)
        self.assertGreater(int(a.contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertEqual(int(pipeline.removed.numpy()[0]), 0)

    def test_stretched_joint_gap_is_connected_cuttable_material(self):
        """Cut a material joint even when elastic stretch puts the plane between proxies."""
        a, t, c = scene()
        poses = a.state.body_q.numpy().copy()
        left, right = c.topology.cells[3:5]
        # Put the shear plane through their stretched material face at s=.3.
        shift = -0.5 * (poses[left.body, 2] + left.length / 2 + poses[right.body, 2] - right.length / 2)
        poses[a.rod_bodies, 2] += shift
        poses[[v.body for v in c.topology.cells[4:]], 2] += 0.003
        poses[[v.body for v in c.topology.cells[:4]], 2] -= 0.003
        a.state.body_q.assign(poses)
        c._previous_cable = poses.copy()
        self.assertEqual(len(separate(c, t)), 1)
        self.assertEqual(len(c.topology.cells), 8)
        self.assertAlmostEqual(c.topology.cuts[0], 0.3, places=7)

    def test_ordinary_gripper_contact_never_authorizes_cutting(self):
        """Generate real finger/rod contacts without issuing a cutting event."""

        class Gripper:
            def build(self, builder, cfg):
                for x in (0.0668, 0.0732):
                    builder.add_shape_box(
                        -1, xform=wp.transform(wp.vec3(x, 0, 0)), hx=0.002, hy=0.008, hz=0.018, cfg=cfg
                    )

        gripper = Gripper()
        a, _t, c = scene(other_tools=[gripper])
        observed = 0
        for _ in range(12):
            c.step(0.0003)
            observed = max(observed, int(a.contacts.rigid_contact_count.numpy()[0]))
        self.assertGreater(observed, 0)
        self.assertEqual(c.topology.revision, 0)
        with self.assertRaises(ValueError):
            CableScissors(a, [gripper])

    def test_full_swept_coverage_and_fast_close(self):
        """Require both edges to pass the complete radius, including a one-step closure."""
        _a, t, c = scene()
        events = separate(c, t, angle=-0.04)
        self.assertEqual(events, [])
        events = separate(c, t)
        self.assertEqual(len(events), 1)
        self.assertTrue(np.all(np.array(events[0].clearance) <= -np.array(events[0].support)))
        self.assertEqual(len(c.topology.fragments), 2)
        self.assertEqual(len(c.topology.cells), 9)
        self.assertGreater(events[0].fraction, 0)
        self.assertLess(events[0].fraction, 1)

    def test_open_stationary_closed_translation_side_and_back(self):
        """Reject opening, rigid translation, side grazing and the inactive heel/back."""
        for x, y, angle, target in (
            (-0.10, 0, 0.8, -0.16),
            (0.07, 0, -0.16, 0.8),
            (0.07, 0, -0.16, -0.16),
            (0.07, 0.034, 0.8, -0.16),
            (0.008, 0, 0.8, -0.16),
            (0.14, 0, 0.8, -0.16),
        ):
            with self.subTest(x=x, y=y, angle=angle):
                a, t, c = scene(x=x, y=y, angle=angle)
                if angle == target:
                    t.command(mount_pose=(0, 0.02, 0, 0, 0, 0, 1))
                self.assertEqual(separate(c, t, angle=target), [])
                self.assertEqual(c.topology.revision, 0)
        a, t, c = scene()
        poses = a.state.body_q.numpy()
        # Rotate the rod tangent into the blade side plane.
        poses[a.rod_bodies, 3:] = [0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]
        a.state.body_q.assign(poses)
        c._previous_cable = poses.copy()
        self.assertEqual(separate(c, t), [])

    def test_only_registered_tools_authorize_topology(self):
        """Reject unregistered tools and direct synthetic topology requests."""
        a, t, c = scene()
        with self.assertRaises(ValueError):
            CableScissors(a, [ScissorTool()])
        with self.assertRaises(PermissionError):
            c.topology.apply(SimpleNamespace(authority=object(), tool=t, clearance=(-1, -1), support=(0.002, 0.002)))
        self.assertFalse(hasattr(a, "cut"))
        self.assertFalse(hasattr(c, "cut"))

    def test_callable_connection_cut_preserves_material_without_a_blade_sweep(self):
        """The explicit port cuts exactly one existing connection with the tool parked."""
        a, tool, cutting = scene(x=0.4)
        cutting.automatic_cutting = False
        tool.command(mount_pose=(10, 0, 0, 0, 0, 0, 1), angle=0.8)
        poses = a.state.body_q.numpy().copy()
        velocities = np.random.default_rng(17).normal(0, 0.02, a.state.body_qd.numpy().shape).astype(np.float32)
        a.state.body_qd.assign(velocities)
        masses = a.model.body_mass.numpy().copy()
        history = {name: getattr(a.state.vbd, f"cosserat_{name}").numpy().copy() for name in _HISTORY_FIELDS}
        enabled = a.model.joint_enabled.numpy().copy()
        body_count = a.model.body_count
        s = cutting.topology.cells[3].hi
        self.assertTrue(cutting.cut_connection(s))
        self.assertEqual(a.model.body_count, body_count)
        self.assertEqual(int(np.count_nonzero(enabled & ~a.model.joint_enabled.numpy())), 1)
        np.testing.assert_array_equal(a.state.body_q.numpy(), poses)
        np.testing.assert_array_equal(a.state.body_qd.numpy(), velocities)
        np.testing.assert_array_equal(a.model.body_mass.numpy(), masses)
        for name, values in history.items():
            np.testing.assert_array_equal(getattr(a.state.vbd, f"cosserat_{name}").numpy(), values)
        self.assertEqual(len(cutting.topology.fragments), 2)
        self.assertEqual(cutting.events[-1]["trigger"], "command")
        self.assertFalse(cutting.cut_connection(s))
        self.assertEqual(len(cutting.events), 1)
        for invalid in (0, cutting.topology.length, s + 0.001, np.nan, np.inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cutting.cut_connection(invalid)

    def test_explicit_mode_disables_automatic_sweep_cuts(self):
        _asset, tool, cutting = scene()
        cutting.automatic_cutting = False
        tool.command(angle=-0.16)
        cutting.step(0.00001)
        self.assertEqual(cutting.events, [])
        self.assertEqual(len(cutting.topology.fragments), 1)
        self.assertTrue(cutting.cut_connection(cutting.topology.cells[3].hi))

    def test_split_preserves_reference_history_mass_momentum_and_inertia(self):
        """Conserve split-cell inertia and momentum while retaining strained references/history."""
        a, t, c = scene()
        old = c.topology.cells[4].body
        p = a.state.body_q.numpy()
        p[a.rod_bodies, 0] += np.linspace(-0.002, 0.002, 8)
        a.state.body_q.assign(p)
        v = a.state.body_qd.numpy()
        v[old] = [0.1, -0.2, 0.3, 2.0, -1.0, 0.5]
        a.state.body_qd.assign(v)
        ref = a.model.body_q.numpy().copy()
        m = float(a.model.body_mass.numpy()[old])
        i = a.model.body_inertia.numpy()[old].copy()
        histories = {}
        for k, name in enumerate(_HISTORY_FIELDS):
            field = getattr(a.state.vbd, f"cosserat_{name}")
            values = np.full(field.numpy().shape, 0.001 * (k + 1), dtype=np.float32)
            field.assign(values)
            histories[name] = values
        before = c.topology.invariants()
        self.assertEqual(len(separate(c, t)), 1)
        after = c.topology.invariants()
        self.assertAlmostEqual(before["reference_length_m"], after["reference_length_m"], places=12)
        self.assertAlmostEqual(before["cable_mass_kg"], after["cable_mass_kg"], places=8)
        ids = [old, a.model.body_count - 1]
        mass = a.model.body_mass.numpy()[ids].astype(float)
        pos = a.state.body_q.numpy()[ids, :3].astype(float)
        vel = a.state.body_qd.numpy()[ids].astype(float)
        np.testing.assert_allclose((mass[:, None] * vel[:, :3]).sum(axis=0), m * v[old, :3], atol=1e-9)
        np.testing.assert_allclose((mass[:, None] * pos).sum(axis=0), m * p[old, :3], atol=1e-9)
        split_i = a.model.body_inertia.numpy()[ids].astype(float)
        offset = a.model.body_q.numpy()[ids, :3] - ref[old, :3]
        merged = sum(
            inertia + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
            for inertia, mm, d in zip(split_i, mass, offset, strict=True)
        )
        np.testing.assert_allclose(merged, i, atol=1e-11)
        np.testing.assert_allclose(a.state.body_q.numpy()[ids, 3:], np.tile(p[old, 3:], (2, 1)), atol=1e-7)
        self.assertGreater(np.linalg.norm(a.state.body_q.numpy()[ids, :3] - a.model.body_q.numpy()[ids, :3]), 1e-4)
        for name, values in histories.items():
            np.testing.assert_array_equal(getattr(a.state.vbd, f"cosserat_{name}").numpy(), values)
            np.testing.assert_array_equal(getattr(a.output.vbd, f"cosserat_{name}").numpy(), values)
        parent, child, active = a.model.joint_parent.numpy(), a.model.joint_child.numpy(), a.model.joint_enabled.numpy()
        fragment = c.topology.body_fragment | dict(zip(a.plug_bodies, c.topology.plug_fragment, strict=True))
        self.assertTrue(
            all(fragment[int(p)] == fragment[int(k)] for p, k, en in zip(parent, child, active, strict=True) if en)
        )
        self.assertEqual(c.topology.plug_fragment, [0, 1])

    def test_exact_existing_face_and_repeat_suppression(self):
        """Disable an existing face's entire joint and suppress recutting its new ends."""
        a, t, c = scene()
        t.command(mount_pose=(0, 0, -0.02, 0, 0, 0, 1))
        # Align both previous and current base so this is an angular-only sweep.
        c._previous[t] = (t.mount_pose.copy(), t.angle)
        self.assertEqual(len(separate(c, t)), 1)
        self.assertEqual(len(c.topology.cells), 8)
        self.assertEqual(int(np.count_nonzero(~a.model.joint_enabled.numpy())), 1)
        self.assertEqual(separate(c, t), [])
        t.command(angle=0.8)
        c._previous[t] = (t.mount_pose.copy(), 0.8)
        c._closing[t] = False
        self.assertEqual(separate(c, t), [])
        self.assertEqual(c.topology.revision, 1)

    def test_capsule_cut_exposes_flat_faces_without_a_contact_kick(self):
        """A newly freed face must not inherit overlapping capsule hemispheres."""
        for plane_z, appended in ((-0.02, 0), (0.0, 1)):
            with self.subTest(plane_z=plane_z):
                a, t, c = scene()
                for shape in a.rod_shapes:
                    a.builder.shape_type[shape] = newton.GeoType.CAPSULE
                a._build_runtime("cpu")
                c._previous_cable = a.state.body_q.numpy()
                before_poses = a.state.body_q.numpy().copy()
                before_count = a.model.body_count
                t.command(mount_pose=(0, 0, plane_z, 0, 0, 0, 1))
                c._previous[t] = (t.mount_pose.copy(), t.angle)
                self.assertEqual(len(separate(c, t)), 1)
                left, right = c.topology.fragments[0][-1], c.topology.fragments[1][0]
                np.testing.assert_array_equal(
                    a.model.shape_type.numpy()[[left.shape, right.shape]], int(newton.GeoType.CYLINDER)
                )
                self.assertEqual(a.model.body_count, before_count + appended)
                if appended == 0:
                    np.testing.assert_array_equal(a.state.body_q.numpy(), before_poses)
                a.pipeline.collide(a.state, a.contacts)
                n = int(a.contacts.rigid_contact_count.numpy()[0])
                sa = a.contacts.rigid_contact_shape0.numpy()[:n]
                sb = a.contacts.rigid_contact_shape1.numpy()[:n]
                selected = np.flatnonzero(
                    ((sa == left.shape) & (sb == right.shape)) | ((sa == right.shape) & (sb == left.shape))
                )
                poses, bodies = a.state.body_q.numpy(), a.model.shape_body.numpy()
                points = []
                for shapes, field in ((sa, a.contacts.rigid_contact_point0), (sb, a.contacts.rigid_contact_point1)):
                    ids = bodies[shapes[selected]]
                    points.append(poses[ids, :3] + rotate(poses[ids, 3:], field.numpy()[selected]))
                normal = a.contacts.rigid_contact_normal.numpy()[selected]
                margin = (
                    a.contacts.rigid_contact_margin0.numpy()[selected]
                    + a.contacts.rigid_contact_margin1.numpy()[selected]
                )
                depth = margin - np.sum((points[1] - points[0]) * normal, axis=1)
                self.assertLess(float(np.max(depth, initial=0)), 0.00001)

    def test_multiple_cuts_and_surface_caps(self):
        """Split again at another material coordinate and isolate skin and cap topology."""
        a, t, c = scene()
        self.assertEqual(len(separate(c, t)), 1)
        # Cut the positive child of the very same original cell a second time.
        t.command(mount_pose=(0, 0, 0.03, 0, 0, 0, 1), angle=0.8)
        c._previous[t] = (t.mount_pose.copy(), 0.8)
        c._closing[t] = False
        c._armed[t] = []
        c._previous_cable = a.state.body_q.numpy()
        self.assertEqual(len(separate(c, t)), 1)
        self.assertEqual(len(c.topology.fragments), 3)
        skin = CableCutSurface(c)
        skin.update(a.state.body_q.numpy())
        ids = skin.vertex_fragment[skin.triangles]
        self.assertTrue(np.all(ids == ids[:, 0:1]))
        self.assertEqual(len(skin.cap_triangles), 6 * skin.settings["sides"])
        np.testing.assert_allclose(np.linalg.norm(skin.normals, axis=1), 1, atol=1e-5)
        tri = skin.cap_points[skin.cap_triangles]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue(np.all((normal * skin.cap_normals[skin.cap_triangles[:, 0]]).sum(axis=1) > 0))
        np.testing.assert_allclose(
            skin.uv[:, 1].reshape(-1, len(skin.angle))[:, 0], skin.s / skin.settings["repeat_length_m"], atol=2e-6
        )

    def test_second_cut_inside_last_cell_preserves_plug_root(self):
        """Register the detached plug attachment when splitting the final material cell."""
        a, tool, cutting = scene()
        self.assertEqual(len(separate(cutting, tool)), 1)
        tool.command(mount_pose=(0, 0, 0.25, 0, 0, 0, 1), angle=0.8)
        cutting._previous[tool] = (tool.mount_pose.copy(), tool.angle)
        cutting._previous_cable = a.state.body_q.numpy()
        cutting._closing[tool] = False
        cutting._armed[tool] = []
        self.assertEqual(len(separate(cutting, tool)), 1)
        self.assertEqual(len(cutting.topology.fragments), 3)
        joint = a.endpoint_joints[1]
        self.assertEqual(int(a.model.joint_child.numpy()[joint]), a.model.body_count - 1)
        self.assertGreaterEqual(a.builder.joint_articulation[joint], 0)
        self.assertTrue(a.model.joint_enabled.numpy()[joint])

    def test_cut_pieces_move_independently_without_overlap_impulse(self):
        """Separate free fragments with opposing velocities and no new-end collision impulse."""
        a, t, c = scene()
        separate(c, t)
        poses = a.state.body_q.numpy()
        t.command(mount_pose=(5, 0, 0, 0, 0, 0, 1))
        poses[t.bodies] = t.poses()
        a.state.body_q.assign(poses)
        c._previous_cable = poses.copy()
        c._previous[t] = (t.mount_pose.copy(), t.angle)
        v = a.state.body_qd.numpy()
        v[:] = 0
        for fi, fragment in enumerate(c.topology.fragments):
            ids = [cell.body for cell in fragment] + [a.plug_bodies[fi]]
            v[ids, 2] = -0.1 if fi == 0 else 0.1
        a.state.body_qd.assign(v)
        before = a.state.body_q.numpy().copy()
        for _ in range(30):
            c.step(0.0005)
        after = a.state.body_q.numpy()
        velocity = a.state.body_qd.numpy()
        self.assertTrue(np.isfinite(after).all())
        self.assertLess(float(velocity[:, :3].max()), 0.101)
        for fi, fragment in enumerate(c.topology.fragments):
            displacement = (
                after[[cell.body for cell in fragment], 2] - before[[cell.body for cell in fragment], 2]
            ).mean()
            self.assertLess(displacement, -0.001) if fi == 0 else self.assertGreater(displacement, 0.001)
        self.assertEqual(c.topology.revision, 1)

    def test_tension_and_obstacle_do_not_cut(self):
        """Keep topology connected under stretching and ordinary rigid contact."""
        a, t, c = scene()
        poses = a.state.body_q.numpy()
        poses[a.rod_bodies, 2] *= 1.1
        # Put a blade side against the strand without changing its opening angle.
        t.command(mount_pose=(0, 0.04, 0, 0, 0, 0, 1))
        poses[t.bodies] = t.poses()
        a.state.body_q.assign(poses)
        for _ in range(8):
            c.step(0.0002)
        self.assertEqual(c.events, [])
        self.assertEqual(c.topology.revision, 0)
        self.assertTrue(np.isfinite(a.state.body_q.numpy()).all())


if __name__ == "__main__":
    unittest.main()
