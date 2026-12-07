# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Extract and cut a dynamic strand from a heterogeneous contacting cable pile.

Reuse the product library, prescribed Franka IK, friction fingers and registered
scissors. All strands share one VBD/contact model. Robot joints are kinematic;
the wires, plugs and cut pieces remain dynamic, without grasp attachments.

The CLI uses seeded episodes by default. The Example class retains the fixed
reference API for --preset, existing recordings and the shared controller.
"""

import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image
from scipy.optimize import lsq_linear

from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._franka_clearance import ArmClearance
from cable_sim.examples.cable._franka_cut_stepper import FrankaCutStepper
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._tangled_workcell import BundleFixture, Workcell, load_scene, loaded_curve, wire_config
from cable_sim.examples.cable.example_dual_franka_cable_cut import Example as PickCutExample
from cable_sim.examples.cable.example_dual_franka_cable_cut import _smooth
from cable_sim.scissors import CableCutSurface, CableScissors, ScissorTool


def _hand_rotation(tangent):
    axis = np.asarray(tangent, dtype=float).copy()
    axis[2] = 0
    axis /= max(np.linalg.norm(axis), 1e-12)
    if np.linalg.norm(axis) < 0.5:
        axis = np.array([1.0, 0, 0])
    return np.asarray(wp.quat_from_matrix(wp.mat33(np.column_stack((axis, np.cross([0, 0, -1], axis), [0, 0, -1])))))


class Example(PickCutExample):
    """Experimental two-arm extract/cut workcell with editable scene presets."""

    cycle_seconds = 9.5
    travel_end, descend_end, grasp_end, extract_end = 0.45, 1.15, 1.75, 3.75
    aim_start, aim_end, cut_end = 3.95, 5.55, 6.15
    deposit_start, deposit_end, release_end = 6.55, 7.55, 8.15

    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        if min(args.substeps, args.iterations, args.cycles) < 1 or args.segments_per_m < 12:
            raise ValueError("Require positive substeps, iterations and cycles, and at least 12 cells/m.")
        self.scene = load_scene(args.scene)
        self.table_z = self.scene["table_top_m"]
        self.frame_dt, self.sim_time, self.motion_time = 1 / 60, 0.0, 0.0
        self.dt = self.frame_dt / args.substeps
        self.interactive = args.viewer == "gl" and not args.headless
        self.playing = not args.start_paused
        self.manual_finger = self.manual_blade = None
        self.show_debug = args.cut_debug
        self.cycle, self.cycle_start = 0, 0.0
        self.failure = None
        self.step_seconds, self.render_seconds, self.rendered_frames = [], [], 0
        self.ik_iterations = 24
        self.parameter_model = None
        self.cycles, self.last_phase = [], None
        self.cut_pose = self.open_from = self.open_angle = None
        rig = self.scene["rig"]
        self._loading("Loading front-mounted grasping Franka...")
        self.left = FrankaFixture(
            base=rig["grasp_arm"]["base_m"],
            base_rotation=rig["grasp_arm"]["rotation_xyzw"],
            gripper=True,
            label="grasp_arm",
            device="cpu",
            use_graph=not args.no_graph,
        )
        self._loading("Loading front-mounted scissor Franka...")
        self.right = FrankaFixture(
            base=rig["scissor_arm"]["base_m"],
            base_rotation=rig["scissor_arm"]["rotation_xyzw"],
            initial_joints=rig["scissor_arm"].get("initial_joints_rad"),
            gripper=False,
            label="scissor_arm",
            device="cpu",
            use_graph=not args.no_graph,
        )
        self.park = np.asarray(rig["scissor_park_pose"], dtype=float)
        # Seed the table-reaching IK branch before raising the hand. Starting
        # from an overhead pose can trap this wall mount at a joint limit.
        self.left.solve([-0.28, -0.22, self.table_z + 0.00925, 1, 0, 0, 0], iterations=200)
        self.left.solve([-0.28, -0.22, self.table_z + 0.11925, 1, 0, 0, 0], iterations=160)
        self.right.solve(self.park, iterations=160)
        self.home_joints = self.right.q.copy()
        self.ready_joints = np.asarray(rig.get("scissor_ready_joints_rad", self.home_joints), dtype=float)
        if self.ready_joints.shape != self.home_joints.shape or not np.isfinite(self.ready_joints).all():
            raise ValueError("Scissor ready joints must match the robot's finite joint coordinates.")
        self.right.fk(self.ready_joints)
        self.ready = self.right.tcp().copy()
        self.right.fk(self.home_joints)
        self.tool = ScissorTool(mount_pose=self.right.tcp(), angle=0.8)
        library = CableLibrary()
        self.wires = sorted(self.scene["wires"], key=lambda w: w["id"] != self.scene["target_id"])
        self.configs, self.curves, backgrounds = [], [], []
        for index, wire in enumerate(self.wires):
            self._loading(f"Preparing cable {index + 1}/{len(self.wires)}: {wire['id']}...")
            config = wire_config(
                library,
                wire,
                segments_per_m=args.segments_per_m,
                substeps=args.substeps,
                iterations=args.iterations,
                surface_sides=args.surface_sides,
                surface_rings=args.surface_rings,
            )
            points = loaded_curve(wire, config, index, self.table_z, target=index == 0)
            self.configs.append(config)
            self.curves.append(points)
            if index:
                backgrounds.append(
                    library.create(
                        config,
                        origin=points[0],
                        direction=points[1] - points[0],
                        initial_points=points,
                        initial_twist_rad=wire["initial_twist_rad"],
                        ground=False,
                        device=args.device,
                    )
                )
        if args.cycles * args.cut_spacing + 0.05 >= self.wires[0]["length_m"]:
            raise ValueError("Cut cycles exceed the target cable length.")
        self.bundle = BundleFixture(backgrounds)
        self.workcell = Workcell(self.table_z, rig=rig)
        points = self.curves[0]
        self._loading("Building shared rod/contact model...")
        self.asset = library.create(
            self.configs[0],
            origin=points[0],
            direction=points[1] - points[0],
            initial_points=points,
            initial_twist_rad=self.wires[0]["initial_twist_rad"],
            ground=False,
            tools=[self.left, self.right, self.tool],
            fixtures=[self.workcell, self.bundle],
            device=args.device,
            use_graph=not args.no_graph,
        )
        self.bundle.initialize(self.asset)
        self.stepper = FrankaCutStepper(self.asset, viewer, self.dt, args.substeps)
        self.cutting = CableScissors(self.asset, [self.tool])
        self.skin = CableCutSurface(self.cutting)
        self.renderer = (
            None
            if args.viewer == "null"
            else CableRenderer(viewer, self.asset, self.skin, prefix="target", render_table=False)
        )
        self.background_renderers = (
            []
            if self.renderer is None
            else [
                CableRenderer(viewer, a, CableSurface(a), prefix=f"pile/{w['id']}", render_table=False)
                for a, w in zip(backgrounds, self.wires[1:], strict=True)
            ]
        )
        self.revision, self.history, self.poses, self.topologies = 0, [], [], {}
        self.initial = self.cutting.topology.invariants()
        self.initial_mass = float(self.asset.model.body_mass.numpy().sum())
        self.initial_background_positions = None
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        if self.video and args.viewer != "gl":
            raise ValueError("--video requires --viewer gl.")
        viewer.set_model(self.model)
        viewer.show_collision = args.collision_proxies
        self._camera()
        self._loading("Settling the contacting cable pile...", show_scene=True)
        self._settle(args.settle_seconds)
        self.initial_background_positions = self.asset.state.body_q.numpy().copy()
        self.initial_plug_height = float(self.asset.state.body_q.numpy()[0, 2])
        self._begin_cycle()
        self.left.solve(np.r_[self.pickup, self.hand_rotation], iterations=160)
        self.left.solve(np.r_[self.pickup + np.array([0, 0, 0.11]), self.hand_rotation], iterations=160)
        self._place_initial_robots()
        self.arm_clearance = ArmClearance(self.left, self.right, device=self.asset.model.device)
        self.approach_from = self.left.tcp().copy()
        self.stepper.prepare()
        self._record()
        if hasattr(viewer, "register_ui_callback"):
            viewer._tangled_active = self
            if not getattr(viewer, "_tangled_panel_installed", False):

                def panel(ui):
                    active = viewer._tangled_active
                    if active is not None and active.model is viewer.model:
                        active._panel(ui)

                viewer.register_ui_callback(panel, position="panel")
                viewer._tangled_panel_installed = True
        if self.interactive:
            viewer.hide_loading_splash()
            self._preview()

    def _camera(self):
        if self.args.camera == "overhead":
            camera = self.scene["rig"].get("overhead_camera")
            if camera is None:
                raise ValueError("This scene has no overhead_camera configuration.")
            self.viewer.set_camera(pos=wp.vec3(camera["position_m"]), pitch=0, yaw=-90)
            if hasattr(self.viewer, "camera"):
                # Y-up makes a precisely vertical optical axis well-defined.
                self.viewer.camera.up_axis = 1
                self.viewer.camera.look_at(camera["target_m"])
                self.viewer.camera.fov = camera["vertical_fov_deg"]
                self.viewer.camera.near = camera["near_m"]
            return
        eye, target = (0.45, -2.95, 1.65), (0, 0.03, 0.90)
        if self.args.camera == "work":
            eye, target = (0.60, -0.85, 1.30), (-0.03, -0.12, 0.88)
        self.viewer.set_camera(pos=wp.vec3(eye), pitch=-22, yaw=120)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.up_axis = 2
            self.viewer.camera.look_at(target)
            self.viewer.camera.fov, self.viewer.camera.near = 43, 0.005

    def _settle(self, seconds):
        # The initial elevated loops fall onto each other. Resolve that impact
        # with small steps even when the subsequent manipulation uses fewer.
        count = max(32, self.args.substeps)
        dt = self.frame_dt / count
        stepper = FrankaCutStepper(self.asset, self.viewer, dt, count)
        poses = self.asset.state.body_q.numpy()
        steps = int(np.ceil(seconds / dt))
        refreshed = time.perf_counter()
        for i in range(0, steps, count):
            batch = min(count, steps - i)
            stepper.advance(np.repeat(poses[None], batch, axis=0), rate=15.0, apply_forces=False)
            if self.interactive and time.perf_counter() - refreshed >= 0.1:
                self._loading(f"Settling cable pile: {100 * (i + batch) / steps:.0f}%", show_scene=True)
                refreshed = time.perf_counter()

    def _begin_cycle(self):
        self.grasp_end_index = self.cycle
        length = self.wires[0]["length_m"]
        self.grasp_s = 0.0 if self.grasp_end_index == 0 else length
        p = self.asset.state.body_q.numpy()[self.asset.plug_bodies[self.grasp_end_index]]
        self.pickup = p[:3] + rotate(p[3:], [0, 0, -0.009])
        material_point = self.pickup.copy()
        self.pickup[2] = max(self.pickup[2], self.table_z + 0.00925)
        tangent = rotate(p[3:], [0, 0, 1])
        self.hand_rotation = _hand_rotation(tangent)
        jaw = rotate(self.hand_rotation, [0, 1, 0])
        axes = rotate(p[3:], np.eye(3))
        half_width = float(
            np.abs(axes @ jaw) @ (np.asarray(self.asset.specs[self.grasp_end_index]["dimensions_m"]["housing"]) / 2)
        )
        self.closed_finger = (
            max(0.0005, half_width - self.scene["rig"].get("grip_pad_compression_m", 0.0001))
            if self.args.closed_finger is None
            else self.args.closed_finger
        )
        self.grasp_offset = rotate(inverse(self.hand_rotation), material_point - self.pickup)
        self.initial_grasp_height = float(material_point[2])
        self.approach_from = self.left.tcp().copy()
        self.grasp_confirmed = False
        offset = np.asarray(self.scene["rig"].get("extract_offset_xy_m", [-0.10, -0.025]))
        if offset.ndim == 2:
            offset = offset[self.grasp_end_index]
        self.raised = self.pickup + np.r_[offset, self.args.lift_height]
        self.deposit = np.array([-0.44, -0.26, self.table_z + 0.13])
        self.args.cut_s = self.args.cut_spacing if self.grasp_end_index == 0 else length - self.args.cut_spacing
        self.cut_pose, self.open_from, self.open_angle = None, None, None
        self.cut_roll = None
        self.cut_normal_sign = 1
        self.scissor_paths = None
        self.scissor_offset = np.zeros_like(self.right.q)
        self.cut_closing, self.phase_delay = False, 0.0
        self.blocked_since = None
        self.cycle_start = self.motion_time
        self.cycle_events_start = len(self.cutting.events)
        self.cycles.append(
            {
                "cycle": self.cycle + 1,
                "grasp_s_m": self.grasp_s,
                "grasp_connector": self.asset.specs[self.grasp_end_index]["type"],
                "closed_finger_m": float(self.closed_finger),
                "planned_cut_s_m": self.args.cut_s,
                "pickup_m": self.pickup.tolist(),
                "start_s": self.motion_time,
            }
        )

    def _aim_cut(self):
        """Choose a transverse blade roll that the front-mounted wrist can reach."""
        point, z = self._section(self.args.cut_s)
        # A transverse shear plane has two equivalent normals. Keep the wrist
        # facing from the gripped connector into the remaining strand at either end.
        if self.grasp_end_index == 1:
            z = -z
        seed = np.array([-1.0, 0, 0])
        seed -= z * np.dot(seed, z)
        if np.linalg.norm(seed) < 0.2:
            seed = np.array([0.0, -1, 0])
            seed -= z * np.dot(seed, z)
        seed /= np.linalg.norm(seed)

        def pose(angle, sign=1):
            x = np.cos(angle) * seed + np.sin(angle) * np.cross(z, seed)
            normal = sign * z
            q = np.asarray(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(normal, x), normal)))))
            return np.r_[point - 0.065 * x, q]

        if self.cut_roll is None:
            original = self.right.q.copy()
            candidates = []
            for angle, sign in [(a, s) for s in (1, -1) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]:
                self.right.q = original.copy()
                self.right.ik_q.assign(original[None])
                self.right.fk(original)
                target = pose(angle, sign)
                insertion = target.copy()
                insertion[:3] -= 0.065 * rotate(target[3:], [1, 0, 0])
                error, penetration = 0.0, 0.0
                paths = []
                # Check approach and withdrawal against the other arm and its
                # gripper, using the original URDF meshes and cutter shapes.
                for waypoints in ((self.ready, insertion, target), (target, insertion, self.ready)):
                    path = [self.right.q.copy()]
                    for start, end in pairwise(waypoints):
                        for fraction in np.linspace(1 / 24, 1, 24):
                            waypoint = np.r_[
                                (1 - fraction) * start[:3] + fraction * end[:3],
                                slerp(start[3:], end[3:], fraction),
                            ]
                            self.right.solve(waypoint, iterations=self.ik_iterations)
                            path.append(self.right.q.copy())
                            actual = self.right.tcp()
                            error = max(
                                error,
                                np.linalg.norm(actual[:3] - waypoint[:3]) + 0.1 * (1 - abs(actual[3:] @ waypoint[3:])),
                            )
                            penetration = max(penetration, self.arm_clearance.penetration()[0])
                            if error > 0.003 or penetration > 0.001:
                                break
                        if error > 0.003 or penetration > 0.001:
                            break
                    if error > 0.003 or penetration > 0.001:
                        break
                    paths.append(np.asarray(path))
                if len(paths) == 2:
                    # Reversing the accepted joint path restores the exact
                    # ready posture before the photographed home transition.
                    paths[1] = paths[0][::-1].copy()
                candidates.append((error, penetration, angle, paths, sign))
            feasible = [value for value in candidates if value[0] <= 0.003 and value[1] <= 0.001]
            preferred = self.scene["rig"].get("preferred_cut_roll_rad", 0.0)
            if isinstance(preferred, list):
                preferred = preferred[self.grasp_end_index]
            selected = (
                min(
                    feasible,
                    key=lambda value: (
                        abs(np.arctan2(np.sin(value[2] - preferred), np.cos(value[2] - preferred)))
                        + (0.05 if value[4] < 0 else 0)
                    ),
                )
                if feasible
                else None
            )
            self.right.q = original
            self.right.ik_q.assign(original[None])
            self.right.fk(original)
            self.cycles[-1]["path_candidates"] = [
                {"roll_rad": float(v[2]), "normal_sign": v[4], "ik_error_m": float(v[0]), "penetration_m": float(v[1])}
                for v in candidates
            ]
            if selected is None:
                self.failure = "No collision-free scissor approach and withdrawal; sequence paused."
                self.playing = False
                return None
            self.cut_roll = selected[2]
            self.cut_normal_sign = selected[4]
            self.scissor_paths = selected[3]
            self.planned_cut_pose = pose(self.cut_roll, self.cut_normal_sign)
            self.failure = None
            self.cycles[-1]["cut_roll_rad"] = float(self.cut_roll)
            self.cycles[-1]["cut_normal_sign"] = self.cut_normal_sign
            self.cycles[-1]["planned_ik_error_m"] = float(selected[0])
            self.cycles[-1]["planned_arm_penetration_m"] = float(selected[1])
        return pose(self.cut_roll, self.cut_normal_sign)

    def _solve_arm_goals(self, left_pose, right_pose, opening):
        previous_left, previous_right = self.left.q.copy(), self.right.q.copy()
        left = self._solve_grasp_goal(left_pose, opening)
        u = self._cycle_time() + (self.frame_dt if self.playing else 0)
        offset = None
        if self.scissor_paths is None or u < self.aim_start:
            fraction = _smooth((u - self.descend_end) / (self.extract_end - self.descend_end))
            right = (1 - fraction) * self.home_joints + fraction * self.ready_joints
        elif len(self.cutting.events) > self.cycle_events_start and u >= self.cut_end + 0.8:
            fraction = _smooth((u - self.cut_end - 0.8) / 2.3)
            right = (1 - fraction) * self.ready_joints + fraction * self.home_joints
        else:
            # Execute the checked joint path. Re-solving moving Cartesian
            # targets each frame can choose another elbow branch mid-motion.
            withdrawing = len(self.cutting.events) > self.cycle_events_start and u >= self.cut_end
            if withdrawing:
                path = self.scissor_paths[1]
                fraction = _smooth((u - self.cut_end) / 0.8)
            else:
                path = self.scissor_paths[0]
                fraction = _smooth((u - self.aim_start) / (self.aim_end - self.aim_start))
            index = float(fraction) * (len(path) - 1)
            lo = min(int(index), len(path) - 2)
            weight = index - lo
            reference = (1 - weight) * path[lo] + weight * path[lo + 1]
            if self.playing and len(self.cutting.events) == self.cycle_events_start:
                self.right.fk(reference)
                tracking_target = self.right.tcp().copy()
                tracking_target[:3] += fraction**4 * (self.cut_pose[:3] - self.planned_cut_pose[:3])
                offset = self._track_scissor(reference, tracking_target) - reference
            else:
                offset = self.scissor_offset * (1 - fraction if withdrawing else 1)
            right = reference + offset
        safe = True
        command_time = self.motion_time + (self.frame_dt if self.playing else 0)
        target_angle = self._commands(command_time)[3]
        for joints, angle in (
            ((previous_right + right) / 2, (self.tool.angle + target_angle) / 2),
            (right, target_angle),
        ):
            self.right.fk(joints)
            depth, pair = self.arm_clearance.penetration(angle=angle)
            if depth > 0.001:
                safe = False
                break
        if not safe:
            self.failure = f"Tracking paused before {depth:.4f} m overlap between {pair}."
            self.playing = False
            left, right = previous_left, previous_right
            self.left.q = left.copy()
            self.left.ik_q.assign(left[None])
            self.left.fk(left)
        elif offset is not None and len(self.cutting.events) == self.cycle_events_start:
            self.scissor_offset = offset
        self.right.q = right.copy()
        self.right.ik_q.assign(right[None])
        self.right.fk(right)
        if self.cut_pose is not None and u >= self.aim_end and self._scissor_alignment() < 0.004:
            self.cut_closing = True
        return left, right

    def _solve_grasp_goal(self, pose, opening):
        return self.left.solve(pose, opening=opening, iterations=self.ik_iterations)

    def _track_scissor(self, reference, target):
        """Track the blade centre and orientation within the checked IK branch."""
        lower = self.right.model.joint_limit_lower.numpy()
        upper = self.right.model.joint_limit_upper.numpy()
        seed = np.clip(reference + self.scissor_offset, lower, upper)
        self.right.fk(seed)
        origin = self.right.tcp()
        center = origin[:3] + rotate(origin[3:], [0.065, 0, 0])
        jacobian = np.zeros((6, len(seed)))
        for i in range(len(seed)):
            delta = 0.001 if seed[i] + 0.001 <= upper[i] else -0.001
            probe = seed.copy()
            probe[i] += delta
            self.right.fk(probe)
            pose = self.right.tcp()
            rotation = multiply(pose[3:], inverse(origin[3:]))
            point = pose[:3] + rotate(pose[3:], [0.065, 0, 0])
            jacobian[:3, i] = (point - center) / delta
            jacobian[3:, i] = 0.04 * np.sign(rotation[3]) * rotation[:3] / delta
        desired = target[:3] + rotate(target[3:], [0.065, 0, 0])
        rotation = multiply(target[3:], inverse(origin[3:]))
        residual = np.r_[desired - center, 0.04 * np.sign(rotation[3]) * rotation[:3]]
        damping = 1e-6
        minimum = np.maximum.reduce((lower - seed, reference - 0.5 - seed, np.full(len(seed), -0.03)))
        maximum = np.minimum.reduce((upper - seed, reference + 0.5 - seed, np.full(len(seed), 0.03)))
        delta = lsq_linear(
            np.vstack((jacobian, np.sqrt(damping) * np.eye(len(seed)))),
            np.r_[residual, -np.sqrt(damping) * (seed - reference)],
            bounds=(minimum, maximum),
            tol=1e-8,
        )
        return seed + delta.x

    def _scissor_alignment(self):
        actual = self.right.tcp()
        center = actual[:3] + rotate(actual[3:], [0.065, 0, 0])
        desired = self.cut_pose[:3] + rotate(self.cut_pose[3:], [0.065, 0, 0])
        return float(np.linalg.norm(center - desired))

    def _resistance(self):
        """Elastic axial force from the solver's anchor-gap energy; excludes damping."""
        model, p = self.model, self.asset.state.body_q.numpy()
        if self.parameter_model is not model:
            self.parameter_model = model
            self.parents, self.children = model.joint_parent.numpy(), model.joint_child.numpy()
            self.xp, self.xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
            self.linear_k = model.vbd.cosserat_linear_stiffness.numpy()
            self.enabled = model.joint_enabled.numpy()
        cells = self.cutting.topology.cells
        # Sample just behind the pinch; never count a disabled cut-face joint.
        sample_s = 0.035 if self.grasp_end_index == 0 else self.grasp_s - 0.035
        body = next(c.body for c in cells if c.lo <= sample_s <= c.hi)
        matches = np.flatnonzero((self.children == body) & self.enabled)
        tension = 0.0
        if len(matches):
            j = matches[0]
            a, b = p[self.parents[j]], p[self.children[j]]
            gap = (b[:3] - a[:3]) + rotate(b[3:], self.xc[j, :3]) - rotate(a[3:], self.xp[j, :3])
            axis = rotate(multiply(a[3:], self.xp[j, 3:]), [0, 0, 1])
            tension = max(0.0, float(self.linear_k[j, 0] * (gap @ axis)))
        remaining = sum(
            c.length
            for c in cells
            if (c.hi > self.grasp_s if self.grasp_end_index == 0 else c.lo < self.grasp_s)
            and np.linalg.norm(p[c.body, :2] - [0.06, -0.01]) < 0.23
            and p[c.body, 2] < self.table_z + 0.15
        )
        return tension, float(remaining)

    def _cycle_time(self, t=None):
        return (self.motion_time if t is None else t) - self.cycle_start - self.phase_delay

    def _commands(self, t, *, lifted=None):
        u = self._cycle_time(t)
        closed = self.closed_finger
        hover = self.pickup + np.array([0, 0, 0.11])
        travel = _smooth(u / self.travel_end)
        point = (1 - travel) * self.approach_from[:3] + travel * hover
        rotation = slerp(self.approach_from[3:], self.hand_rotation, travel)
        point -= np.array([0, 0, 0.11 * _smooth((u - self.travel_end) / (self.descend_end - self.travel_end))])
        lift = _smooth((u - self.grasp_end) / (self.extract_end - self.grasp_end)) if self.grasp_confirmed else 0.0
        point += lift * (self.raised - self.pickup)
        opening = 0.035 + _smooth((u - self.descend_end) / (self.grasp_end - self.descend_end)) * (closed - 0.035)
        right, angle = self.ready.copy(), 0.8
        if self.cut_pose is not None:
            f = _smooth((u - self.aim_start) / (self.aim_end - self.aim_start))
            right[:3] = (1 - f) * self.ready[:3] + f * self.cut_pose[:3]
            right[3:] = slerp(self.ready[3:], self.cut_pose[3:], f)
            if not self.args.no_cut and self.cut_closing:
                angle = 0.8 - 1.02 * _smooth((u - self.aim_end) / (self.cut_end - self.aim_end))
        if len(self.cutting.events) > self.cycle_events_start:
            f = _smooth((u - self.cut_end) / 0.8)
            right[:3] = (1 - f) * right[:3] + f * self.ready[:3]
            right[3:] = slerp(right[3:], self.ready[3:], f)
            angle = -0.22 + 1.02 * _smooth((u - self.cut_end) / 0.5)
            d = _smooth((u - self.deposit_start) / (self.deposit_end - self.deposit_start))
            point = (1 - d) * point + d * self.deposit
            opening += _smooth((u - self.deposit_end) / (self.release_end - self.deposit_end)) * (0.035 - opening)
            point += [0, 0, 0.12 * _smooth((u - self.release_end) / 0.7)]
        if self.args.no_grasp:
            opening = 0.035
        if self.manual_finger is not None:
            opening = self.manual_finger
        if self.manual_blade is not None:
            angle = self.manual_blade
        return np.r_[point, rotation], right, opening, angle

    def step(self):
        started = time.perf_counter()
        u = self._cycle_time()
        if (
            u >= self.cycle_seconds
            and self.cycle + 1 < self.args.cycles
            and len(self.cutting.events) > self.cycle_events_start
        ):
            self.last_cut_s = self.cutting.events[-1]["material_s_m"]
            self.cycle += 1
            self._begin_cycle()
        u = self._cycle_time()
        if u >= self.grasp_end and not self.grasp_confirmed:
            row = self.history[-1]
            self.grasp_confirmed = self.args.no_grasp or (
                row["grasp_pad_contacts"] == 2 and row["grasp_error_m"] < 0.012
            )
            if not self.grasp_confirmed:
                self.failure = "No stable two-pad grasp; motion paused before pulling."
                self.playing = False
            else:
                self.failure = None
        if self.extract_end - 0.1 <= u <= self.aim_end and not (self.failure and not self.playing):
            point = self._grasp_point()
            lifted = point[2] >= self.initial_grasp_height + 0.6 * self.args.lift_height
            tension, remaining = self._resistance()
            held = self.history[-1]["grasp_pad_contacts"] == 2 and self._grasp_error(point) < 0.025
            if lifted and held and tension >= self.args.resistance_threshold and remaining >= 0.35:
                if self.blocked_since is None:
                    self.blocked_since = self.motion_time
                if self.motion_time - self.blocked_since >= 0.25:
                    self.cycles[-1].setdefault(
                        "cut_trigger",
                        {
                            "reason": "resisted_partial_extraction",
                            "time_s": self.motion_time,
                            "elastic_tension_N": tension,
                            "remaining_in_pile_m": remaining,
                        },
                    )
                    if self.cut_pose is None:
                        self.cut_pose = self._aim_cut()
            elif self.cut_pose is None:
                self.blocked_since = None
        if (
            self.cut_pose is not None
            and self.playing
            and self.aim_start <= u <= self.cut_end
            and len(self.cutting.events) == self.cycle_events_start
        ):
            point, _ = self._section(self.args.cut_s)
            self.cut_pose[:3] = point - 0.065 * rotate(self.cut_pose[3:], [1, 0, 0])
        if (
            self.playing
            and not self.args.no_cut
            and self.cut_pose is not None
            and u >= self.aim_end
            and not self.cut_closing
        ):
            # Hold the phase clock until aligned, then execute one continuous
            # closing stroke instead of reopening on transient tracking error.
            self.phase_delay += self.frame_dt
        super().step()
        if self.history[-1]["arm_penetration_m"] > 0.001:
            self.failure = "Cross-arm collision detected; sequence paused. Reset before continuing."
            self.playing = False
        if self.cycle + 1 == self.args.cycles and self._cycle_time() >= self.cycle_seconds:
            self.playing = False
        self.step_seconds.append(time.perf_counter() - started)

    def _grasp_error(self, point):
        tcp = self.left.tcp()
        return float(np.linalg.norm(point - (tcp[:3] + rotate(tcp[3:], self.grasp_offset))))

    def _grasp_point(self):
        p = self.asset.state.body_q.numpy()[self.asset.plug_bodies[self.grasp_end_index]]
        return p[:3] + rotate(p[3:], [0, 0, -0.009])

    def _phase(self):
        u = self._cycle_time()
        if self.cycle + 1 >= self.args.cycles and u >= self.cycle_seconds:
            return "complete" if len(self.cutting.events) == self.args.cycles else "grasp/cut incomplete"
        return next(
            (
                name
                for end, name in (
                    (self.descend_end, "approach"),
                    (self.grasp_end, "grasp"),
                    (self.aim_start, "extract"),
                    (self.aim_end, "position scissors"),
                    (self.cut_end, "cut"),
                    (self.deposit_start, "withdraw"),
                    (self.deposit_end, "deposit"),
                    (self.release_end, "release"),
                    (self.cycle_seconds, "retract"),
                )
                if u < end
            ),
            "hold",
        )

    def _record(self):
        p, v = self.asset.state.body_q.numpy(), self.asset.state.body_qd.numpy()
        n = int(self.asset.contacts.rigid_contact_count.numpy()[0])
        s0 = self.asset.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = self.asset.contacts.rigid_contact_shape1.numpy()[:n]
        grasp_shapes = set(self.asset.plug_shapes[self.grasp_end_index])
        touches = [
            any(
                (a == pad and b in grasp_shapes) or (b == pad and a in grasp_shapes)
                for a, b in zip(s0, s1, strict=True)
            )
            for pad in self.left.pads
        ]
        # Count contacts across different wire identities, including plugs.
        owners = np.full(self.model.shape_count, -1, dtype=int)
        owners[[*self.asset.rod_shapes, *self.asset.plug_shapes[0], *self.asset.plug_shapes[1]]] = 0
        for i, shapes in enumerate(self.bundle.shapes, 1):
            owners[shapes] = i
        cross = sum(owners[a] >= 0 and owners[b] >= 0 and owners[a] != owners[b] for a, b in zip(s0, s1, strict=True))
        background_motion = []
        if self.initial_background_positions is not None:
            background_motion = [
                float(np.max(np.linalg.norm(p[b, :3] - self.initial_background_positions[b, :3], axis=1)))
                for b in self.bundle.bodies
            ]
        point = self._grasp_point()
        tension, remaining = self._resistance()
        arm_depth, arm_pair = self.arm_clearance.penetration(
            poses=np.concatenate((p[self.left.bodies], p[self.right.bodies], p[self.tool.bodies]))
        )
        row = {
            "time_s": self.sim_time,
            "motion_time_s": self.motion_time,
            "cycle": self.cycle + 1,
            "cycle_time_s": self._cycle_time(),
            "phase": self._phase(),
            "grasp_lift_m": float(point[2] - self.initial_grasp_height),
            "grasp_error_m": self._grasp_error(point),
            "grasp_pad_contacts": sum(touches),
            "elastic_tension_estimate_N": tension,
            "remaining_in_pile_m": remaining,
            "cut_triggered": "cut_trigger" in self.cycles[-1],
            "scissor_tracking_error_m": None if self.cut_pose is None else self._scissor_alignment(),
            "cross_wire_contacts": int(cross),
            "background_displacement_m": background_motion,
            "left_tcp": self.left.tcp().tolist(),
            "right_tcp": self.right.tcp().tolist(),
            "right_joints_rad": self.right.q.tolist(),
            "tracked_cut_pose": None if self.cut_pose is None else self.cut_pose.tolist(),
            "tool_mount_error_m": float(np.linalg.norm(p[self.tool.bodies[0], :3] - self.right.tcp()[:3])),
            "arm_penetration_m": arm_depth,
            "arm_contact_pair": arm_pair,
            "finger_position_m": float(self.left.q[-1]),
            "blade_opening_rad": self.tool.angle,
            "finite": bool(np.isfinite(p).all() and np.isfinite(v).all()),
            "total_mass_kg": float(self.model.body_mass.numpy().sum()),
            "max_linear_speed_m_s": float(np.max(np.linalg.norm(v[:, :3], axis=1))),
            **self.cutting.topology.invariants(),
        }
        # Keep a visible completed workcell alive without growing recordings forever.
        if self.history and self.history[-1]["phase"] in ("complete", "grasp/cut incomplete"):
            self.history[-1], self.poses[-1] = row, p.copy()
        else:
            self.history.append(row)
            self.poses.append(p.copy())
        self.topologies.setdefault(
            str(self.revision),
            {
                "cells": [[c.body, c.lo, c.hi] for c in self.cutting.topology.cells],
                "fragments": [[c.body for c in f] for f in self.cutting.topology.fragments],
            },
        )
        key = (row["cycle"], row["phase"])
        if key != self.last_phase:
            self.last_phase = key
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "time_s",
                            "cycle",
                            "phase",
                            "grasp_lift_m",
                            "grasp_error_m",
                            "grasp_pad_contacts",
                            "cross_wire_contacts",
                        )
                    }
                ),
                flush=True,
            )

    def _render_scene(self):
        p = self.asset.state.body_q.numpy()
        self.viewer.log_state(self.asset.state)
        if self.renderer:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(p)
            self.workcell.render(self.renderer, self.model)
            for renderer, bodies in zip(self.background_renderers, self.bundle.bodies, strict=True):
                if getattr(renderer, "workcell_model", None) is not self.model:
                    renderer.rigid_poses.clear()
                    renderer.workcell_model = self.model
                renderer.show_proxies = bool(self.viewer.show_collision)
                renderer.render(p[bodies])

    def _preview(self, *, show_scene=True):
        self.viewer.begin_frame(self.sim_time)
        if show_scene:
            self._render_scene()
        self.viewer.end_frame()
        if not self.viewer.is_running():
            raise SystemExit(0)

    def render(self):
        started = time.perf_counter()
        self.viewer.begin_frame(self.sim_time)
        self._render_scene()
        edges = self.tool.edge_lines()
        self.viewer.log_lines(
            "workcell/cutting_edges",
            wp.array(edges[:, 0], dtype=wp.vec3) if self.show_debug else None,
            wp.array(edges[:, 1], dtype=wp.vec3) if self.show_debug else None,
            (0.2, 1, 0.4),
        )
        self.viewer.end_frame()
        self.rendered_frames += 1
        if self.video:
            frame = self.viewer.get_frame().numpy()
            self.video.write(frame)
            if self.rendered_frames in (1, 225, 350, 570, 800, 925, self.args.num_frames):
                Image.fromarray(frame).save(self.video.path.with_name(f"frame_{self.rendered_frames:04d}.jpg"))
        self.render_seconds.append(time.perf_counter() - started)

    def gui(self, ui):
        # The useful controls are registered in the persistent top-level panel.
        pass

    def _panel(self, ui):
        _, self.playing = ui.checkbox("Run extract / cut / deposit", self.playing)
        _, self.show_debug = ui.checkbox("Show cutting edges", self.show_debug)
        label_width = ui.calc_text_size("Scissors [rad]").x + ui.get_style().item_inner_spacing.x
        ui.push_item_width(max(80, ui.get_content_region_avail().x - label_width))
        changed, value = ui.slider_float("Gripper [m]", float(self.left.q[-1]), 0.0005, 0.04)
        if changed:
            self.playing, self.manual_finger = False, value
        changed, value = ui.slider_float("Scissors [rad]", float(self.tool.angle), -0.3, 0.9)
        if changed:
            self.playing, self.manual_blade = False, value
        ui.pop_item_width()
        if ui.button("Resume automatic sequence"):
            self.playing, self.manual_finger, self.manual_blade = True, None, None
        if ui.button("Workcell camera"):
            self.args.camera = "overview"
            self._camera()
        ui.same_line()
        if ui.button("Cable close-up"):
            self.args.camera = "work"
            self._camera()
        if self.scene["rig"].get("overhead_camera") and ui.button("Overhead RGB camera"):
            self.args.camera = "overhead"
            self._camera()
        if self.history:
            row = self.history[-1]
            ui.text(f"Cycle {row['cycle']}/{self.args.cycles}: {row['phase']}")
            ui.text(f"Grip contacts {row['grasp_pad_contacts']}/2; slip {1000 * row['grasp_error_m']:.1f} mm")
            ui.text(f"Cuts {self.revision}; cross-wire contacts {row['cross_wire_contacts']}")
            ui.text(
                f"Elastic tension {row['elastic_tension_estimate_N']:.2f} N; in pile {row['remaining_in_pile_m']:.2f} m"
            )
        if self.failure:
            ui.text_wrapped(self.failure)
        if ui.collapsing_header("Wire types and loaded prestrain"):
            for wire, config in zip(self.wires, self.configs, strict=True):
                cable = config.data["cable"]
                ui.text(f"{wire['id']}: {wire['length_m']:.2f} m, {cable['linear_density_kg_m']:.3f} kg/m")
                ui.text(
                    f"  prestrain {100 * wire['initial_axial_prestrain']:.2f}%; EI {cable['section_rigidities']['bend_Nm2']:.2g} Nm2"
                )
                ui.text(f"  {config.connector(0)['type']} -> {config.connector(1)['type']}")
            ui.text_wrapped("Initial strain relaxes during settling. Effective mechanics are qualitative estimates.")

    def test_final(self):
        if self.failure:
            raise AssertionError(self.failure)
        if not all(row["finite"] for row in self.history):
            raise AssertionError("Nonfinite wire state.")
        for row in self.history:
            if (
                abs(row["total_mass_kg"] - self.initial_mass) > 2e-6
                or abs(row["reference_length_m"] - self.initial["reference_length_m"]) > 1e-9
            ):
                raise AssertionError("Cut changed mass or material length.")
            if row["tool_mount_error_m"] > 2e-6:
                raise AssertionError("Scissors left the wrist mount.")
            if row["arm_penetration_m"] > 0.001:
                raise AssertionError("Robot links or cutter intersected the other arm.")
        if self.motion_time < self.args.cycles * self.cycle_seconds:
            return
        expected = 0 if self.args.no_cut or self.args.no_grasp else self.args.cycles
        if len(self.cutting.events) != expected:
            raise AssertionError(f"Expected {expected} physical scissor cuts, got {len(self.cutting.events)}.")
        if not self.args.no_grasp:
            for cycle in range(1, (1 if self.args.no_cut else self.args.cycles) + 1):
                held = [
                    r
                    for r in self.history
                    if r["cycle"] == cycle and self.extract_end - 0.1 <= r["cycle_time_s"] <= self.aim_end
                ]
                if (
                    not held
                    or min(r["grasp_lift_m"] for r in held) < 0.6 * self.args.lift_height
                    or max(r["grasp_error_m"] for r in held) > 0.025
                ):
                    raise AssertionError(f"Cycle {cycle} did not maintain a contact grasp during extraction.")
        if max(r["cross_wire_contacts"] for r in self.history) < 1:
            raise AssertionError("The pile never generated inter-wire contact.")
        if not self.args.no_cut and not self.args.no_grasp and any("cut_trigger" not in cycle for cycle in self.cycles):
            raise AssertionError("A cut was scheduled without resisted partial extraction.")

    def save_report(self):
        super().save_report()
        if not self.args.report:
            return
        path = Path(self.args.report)
        data = json.loads(path.read_text())
        data.update(
            failure=self.failure,
            scene=self.scene,
            cycles=self.cycles,
            resolved_variants=[c.data for c in self.configs],
            background_body_maps=[b.tolist() for b in self.bundle.bodies],
            performance={
                "physics_mean_ms": float(1000 * np.mean(self.step_seconds)) if self.step_seconds else None,
                "render_mean_ms": float(1000 * np.mean(self.render_seconds)) if self.render_seconds else None,
            },
            limitations=[
                "Prescribed IK robots; no joint torque dynamics. Candidate paths use cross-arm collision checks, not a general motion planner.",
                "Friction-only grasp; registered geometric cutting, without a cutting-force law.",
                "Only the selected target strand is registered for cutting; other strands retain full contact.",
                "Photo layout and effective mechanics are estimates, not measured robot installation or material identification.",
            ],
        )
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        for wire, config in zip(self.wires, self.configs, strict=True):
            CableLibrary.save(config, path.parent / "variants" / f"{wire['id']}.json")

    @staticmethod
    def create_parser():
        parser = PickCutExample.create_parser(single_cable=False, camera_choices=("overview", "work", "overhead"))
        parser.set_defaults(
            num_frames=1320,
            device=None,
            substeps=16,
            iterations=12,
            settle_seconds=1.0,
            lift_height=0.29,
            cut_s=0.175,
            closed_finger=None,
        )
        parser.add_argument("--scene", help="Versioned workcell JSON with heterogeneous wire instances.")
        parser.add_argument("--segments-per-m", type=float, default=48)
        parser.add_argument("--surface-sides", type=int, default=16, help="Visual tube cross-section resolution.")
        parser.add_argument("--surface-rings", type=int, default=2, help="Visual rings per physics cell.")
        parser.add_argument("--cycles", type=int, choices=(1, 2), default=2)
        parser.add_argument("--cut-spacing", type=float, default=0.175)
        parser.add_argument("--start-paused", action="store_true")
        parser.add_argument(
            "--resistance-threshold",
            type=float,
            default=0.4,
            help="Elastic axial-force threshold [N] with material remaining in the pile; qualitative, not a force sensor.",
        )
        return parser


if __name__ == "__main__":
    from cable_sim.examples.cable._episode_demo import run_dual_arm_demo

    run_dual_arm_demo(Example, "removal")
