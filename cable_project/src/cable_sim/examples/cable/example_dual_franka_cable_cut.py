# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pick up a dynamic USB-C plug with contact fingers, then cut with a second arm.

Robot joints follow IK position commands. The plug and cable are fully dynamic;
grasping uses the stock rubber-pad contact and friction, without an attachment.
The second wrist carries the registered scissors and its blade collision bodies.
Robot joint dynamics, reaction feedback and arm/environment collision planning
are outside this visual demonstration.
"""

import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton
import newton.examples
from cable_sim._data_cable_geometry import rotate, slerp
from cable_sim.data_cable import CableAsset, CableAssetConfig
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._franka_cut_stepper import FrankaCutStepper
from cable_sim.examples.cable._franka_fixture import FrankaFixture, PlugRest
from cable_sim.examples.cable.example_cable_scissors import _drag
from cable_sim.scissors import CableCutSurface, CableScissors, ScissorTool


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10 + t * (-15 + 6 * t))


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        if min(args.substeps, args.iterations) < 1 or args.segments < 8:
            raise ValueError("Require at least 8 cable segments and positive substeps/iterations.")
        if (
            not np.isfinite([args.lift_height, args.closed_finger, args.cut_s, args.settle_seconds]).all()
            or args.lift_height <= 0
            or not 0 <= args.closed_finger <= 0.04
            or args.settle_seconds < 0
        ):
            raise ValueError("Require a positive lift, finger position in [0, 0.04] m and nonnegative settling time.")
        self.frame_dt, self.sim_time, self.motion_time = 1 / 60, 0.0, 0.0
        self.dt = self.frame_dt / args.substeps
        self.interactive = args.viewer == "gl" and not args.headless
        self.playing = True
        self.manual_finger, self.manual_blade = None, None
        self.show_debug = args.cut_debug
        self._loading("Loading grasping arm...")
        self.left = FrankaFixture(
            base=(-0.58, 0.28, 0), yaw=0, gripper=True, label="grasp_arm", device="cpu", use_graph=not args.no_graph
        )
        self._loading("Loading scissor arm...")
        self.right = FrankaFixture(
            base=(0.58, 0.28, 0),
            yaw=np.pi,
            gripper=False,
            label="scissor_arm",
            device="cpu",
            use_graph=not args.no_graph,
        )
        self.hand_rotation = np.array([1.0, 0, 0, 0])
        self.pickup = np.array([-0.256, -0.12, 0.028])
        self.raised = self.pickup + np.array([0.05, 0, args.lift_height])
        self.park = np.array([0.22, -0.05, 0.34, 0, 1, 0, 0], dtype=float)
        self.left.solve(np.r_[self.pickup + np.array([0, 0, 0.11]), self.hand_rotation], iterations=160)
        self.right.solve(self.park, iterations=160)
        self._loading("Building USB-C cable and contacts...")
        self.tool = ScissorTool(mount_pose=self.right.tcp(), angle=0.8)
        config = CableAssetConfig.load(args.asset_config)
        if not 0 < args.cut_s < config.data["cable"]["length_m"]:
            raise ValueError("cut-s must lie inside the cable's reference length.")
        config.data["cable"]["segments"] = args.segments
        config.data["simulation"].update(iterations=args.iterations, substeps=args.substeps)
        config.data["cable"]["surface"]["sides"] = 24
        u = np.linspace(0, 1, args.segments + 1)
        points = np.column_stack((0.6 * u, np.zeros_like(u), 0.025 * np.exp(-((u / 0.12) ** 2))))
        points *= config.data["cable"]["length_m"] / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points += [-0.24, -0.12, 0.003]
        self.asset = CableAsset(
            config,
            points,
            modes=["dynamic", "dynamic"],
            tools=[PlugRest(), self.left, self.right, self.tool],
            device=args.device,
            use_graph=not args.no_graph,
        )
        self.stepper = FrankaCutStepper(self.asset, viewer, self.dt, args.substeps)
        self.cutting = CableScissors(self.asset, [self.tool])
        self.skin = CableCutSurface(self.cutting)
        self.renderer = None if args.viewer == "null" else CableRenderer(viewer, self.asset, self.skin)
        self.sim_time, self.motion_time, self.revision = 0.0, 0.0, 0
        self.history, self.poses, self.topologies = [], [], {}
        self.cut_pose = None
        self.open_from, self.open_angle = None, None
        self.last_phase = None
        self.initial = self.cutting.topology.invariants()
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        if self.video and args.viewer != "gl":
            raise ValueError("--video requires --viewer gl.")
        viewer.set_model(self.asset.model)
        viewer.show_collision = args.collision_proxies
        self._camera()
        self._loading("Settling USB-C cable: 0%", show_scene=True)
        self._settle(args.settle_seconds)
        plug = self.asset.state.body_q.numpy()[0]
        self.pickup = plug[:3] + rotate(plug[3:], [0, 0, -0.009])
        self.raised = self.pickup + np.array([0.05, 0, args.lift_height])
        self.initial_plug_height = float(plug[2])
        self.left.solve(np.r_[self.pickup + np.array([0, 0, 0.11]), self.hand_rotation], iterations=100)
        self._place_initial_robots()
        self._loading("Preparing physics playback...", show_scene=True)
        self.stepper.prepare()
        self._record()
        if self.interactive:
            viewer.hide_loading_splash()
            self._preview()

    @property
    def model(self):
        return self.asset.model

    @property
    def state_0(self):
        return self.asset.state

    def _drag(self, rate=None):
        a = self.asset
        sim = a.config.data["simulation"]
        wp.launch(
            _drag,
            a.model.body_count,
            inputs=[
                a.state.body_qd,
                a.state.body_q,
                a.model.body_mass,
                a.model.body_inertia,
                sim["linear_drag_per_s"] if rate is None else rate,
                sim["angular_drag_per_s"] if rate is None else rate,
            ],
            outputs=[a.state.body_f],
            device=a.model.device,
        )

    def _preview(self, *, show_scene=True):
        """Pump the visible window without recording video or advancing motion."""
        self.viewer.begin_frame(self.sim_time)
        if show_scene:
            self.viewer.log_state(self.asset.state)
            if self.renderer:
                self.renderer.render(self.asset.state.body_q.numpy())
        self.viewer.end_frame()
        if not self.viewer.is_running():
            raise SystemExit(0)

    def _loading(self, message, *, show_scene=False):
        if self.interactive:
            self.viewer.show_loading_splash(message)
            self._preview(show_scene=show_scene)

    def _settle(self, seconds):
        a = self.asset
        poses = a.state.body_q.numpy()
        steps = int(np.ceil(seconds / self.dt))
        last_refresh = time.perf_counter()
        for i in range(0, steps, self.args.substeps):
            count = min(self.args.substeps, steps - i)
            self.stepper.advance(np.repeat(poses[None], count, axis=0), rate=15.0, apply_forces=False)
            if self.interactive and time.perf_counter() - last_refresh >= 0.1:
                self._loading(f"Settling USB-C cable: {100 * (i + count) / steps:.0f}%", show_scene=True)
                last_refresh = time.perf_counter()

    def _place_initial_robots(self):
        p = self.asset.state.body_q.numpy().copy()
        p[self.left.bodies] = self.left.fk(self.left.q)
        p[self.right.bodies] = self.right.fk(self.right.q)
        self.tool.command(mount_pose=self.right.tcp())
        p[self.tool.bodies] = self.tool.poses()
        for state in (self.asset.state, self.asset.output):
            state.body_q.assign(p)
        self.cutting._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
        self.cutting._previous_cable = p.copy()

    def _camera(self):
        eye, target = (0.95, -1.55, 1.05), (0, 0.02, 0.34)
        if self.args.camera == "work":
            eye, target = (0.48, -0.88, 0.66), (-0.08, -0.10, 0.19)
        self.viewer.set_camera(pos=wp.vec3(eye), pitch=-22, yaw=120)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(target)
            self.viewer.camera.fov, self.viewer.camera.near = 42, 0.001

    def _section(self, s):
        cell = next(c for c in self.cutting.topology.cells if c.lo <= s <= c.hi)
        p = self.asset.state.body_q.numpy()[cell.body]
        tangent = rotate(p[3:], [0, 0, 1])
        point = p[:3] + rotate(p[3:], [0, 0, s - (cell.lo + cell.hi) / 2])
        return point, tangent

    def _aim_cut(self):
        point, z = self._section(self.args.cut_s)
        x = np.array([-1.0, 0, 0])
        x -= z * np.dot(x, z)
        if np.linalg.norm(x) < 0.2:
            x = np.array([0.0, -1, 0])
            x -= z * np.dot(x, z)
        x /= np.linalg.norm(x)
        q = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
        return np.r_[point - 0.07 * x, q]

    def _commands(self, t, *, lifted=None):
        descend = _smooth(t / 0.8)
        lift = _smooth((t - 1.4) / 2.0)
        point = self.pickup + np.array([0, 0, 0.11 * (1 - descend)])
        point += lift * (self.raised - self.pickup)
        opening = 0.035 + _smooth((t - 0.8) / 0.6) * (self.args.closed_finger - 0.035)
        if self.args.no_grasp:
            opening = 0.035
        if self.manual_finger is not None:
            opening = self.manual_finger
        right = self.park.copy()
        if lifted is None:
            lifted = self.asset.state.body_q.numpy()[0, 2] > self.initial_plug_height + 0.65 * self.args.lift_height
        if t >= 3.4 and lifted and self.cut_pose is None:
            self.cut_pose = self._aim_cut()
        if self.cut_pose is not None:
            f = _smooth((t - 3.4) / 1.8)
            right[:3] = (1 - f) * self.park[:3] + f * self.cut_pose[:3]
            right[3:] = slerp(self.park[3:], self.cut_pose[3:], f)
        angle = 0.8 if self.args.no_cut else 0.8 - 1.02 * _smooth((t - 5.2) / 0.6)
        if not lifted or self.cut_pose is None:
            angle = 0.8
        if self.cutting.events:
            if self.open_from is None:
                self.open_from, self.open_angle = t, self.tool.angle
            f = _smooth((t - self.open_from) / 1.1)
            right[:3] += f * np.array([0.06, 0.06, 0.12])
            angle = self.open_angle + (0.8 - self.open_angle) * _smooth((t - self.open_from) / 0.35)
        if self.manual_blade is not None:
            angle = self.manual_blade
        return np.r_[point, self.hand_rotation], right, opening, angle

    def _solve_arm_goals(self, left_pose, right_pose, opening):
        iterations = getattr(self, "ik_iterations", 12)
        return (
            self.left.solve(left_pose, opening=opening, iterations=iterations),
            self.right.solve(right_pose, iterations=iterations),
        )

    def step(self):
        lifted = self.asset.state.body_q.numpy()[0, 2] > self.initial_plug_height + 0.65 * self.args.lift_height
        next_t = self.motion_time + (self.frame_dt if self.playing else 0)
        left_pose, right_pose, opening, _ = self._commands(next_t, lifted=lifted)
        q0_left, q0_right = self.left.q.copy(), self.right.q.copy()
        q1_left, q1_right = self._solve_arm_goals(left_pose, right_pose, opening)
        # Check every prescribed angle before batching. Moving a stationary or
        # opening tool cannot authorize a cut, including manual slider commands.
        times = self.motion_time + (np.arange(1, self.args.substeps + 1) * self.dt if self.playing else 0)
        times = np.broadcast_to(times, (self.args.substeps,))
        angles = [self._commands(t, lifted=lifted)[3] for t in times]
        nonclosing = np.all(np.diff([self.cutting._previous[self.tool][1], *angles]) >= -1e-10)
        if nonclosing:
            trajectory = np.repeat(self.asset.state.body_q.numpy()[None], self.args.substeps, axis=0)
            for i, angle in enumerate(angles):
                f = (i + 1) / self.args.substeps
                trajectory[i, self.left.bodies] = self.left.fk((1 - f) * q0_left + f * q1_left)
                trajectory[i, self.right.bodies] = self.right.fk((1 - f) * q0_right + f * q1_right)
                self.tool.command(mount_pose=self.right.tcp(), angle=angle)
                trajectory[i, self.tool.bodies] = self.tool.poses()
            self._advance_nonclosing(trajectory)
        else:
            self._advance_closing(q0_left, q1_left, q0_right, q1_right, lifted)
        self.asset.solver.check_cosserat_status()
        self.motion_time = next_t
        if self.revision != self.cutting.topology.revision:
            self.revision = self.cutting.topology.revision
            self.viewer.set_model(self.asset.model)
            print(json.dumps(self.cutting.events[-1]), flush=True)
        self._record()

    def _advance_nonclosing(self, trajectory):
        # The complete command sequence was verified nonclosing above. Keep the
        # detector's entry state at the last pre-solve substep for the next sweep.
        if self.cutting._detect(self.asset.state.body_q.numpy()):
            raise RuntimeError("A nonclosing tool unexpectedly issued a cut.")
        self.asset.pipeline.configure(
            self.cutting.tools, self.cutting.topology.cells, self.cutting._armed, self.cutting._closing
        )
        self.cutting._previous_cable = self.stepper.advance(trajectory)
        self.cutting._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
        self.cutting.time += self.frame_dt
        self.sim_time += self.frame_dt

    def _advance_closing(self, q0_left, q1_left, q0_right, q1_right, lifted):
        for i in range(self.args.substeps):
            f = (i + 1) / self.args.substeps
            p_left = self.left.fk((1 - f) * q0_left + f * q1_left)
            p_right = self.right.fk((1 - f) * q0_right + f * q1_right)
            t = self.motion_time + (f * self.frame_dt if self.playing else 0)
            _, _, _, angle = self._commands(t, lifted=lifted)
            self.tool.command(mount_pose=self.right.tcp(), angle=angle)
            a = self.asset
            target = a.state.body_q.numpy().copy()
            target[self.left.bodies], target[self.right.bodies] = p_left, p_right
            self._drag()
            self.viewer.apply_forces(a.state)
            self.cutting.step(self.dt, targets=wp.array(target, dtype=wp.transform, device=a.model.device))
            self.sim_time += self.dt

    def _phase(self):
        t = self.motion_time
        for end, name in (
            (0.8, "approach"),
            (1.4, "grasp"),
            (3.4, "lift"),
            (5.2, "position scissors"),
            (5.8, "cut"),
            (6.8, "withdraw"),
        ):
            if t < end:
                return name
        return "hold"

    def _record(self):
        a = self.asset
        p = a.state.body_q.numpy()
        v = a.state.body_qd.numpy()
        n = int(a.contacts.rigid_contact_count.numpy()[0])
        s0, s1 = a.contacts.rigid_contact_shape0.numpy()[:n], a.contacts.rigid_contact_shape1.numpy()[:n]
        plug_shapes = set(a.plug_shapes[0])
        touches = [
            any((x == pad and y in plug_shapes) or (y == pad and x in plug_shapes) for x, y in zip(s0, s1, strict=True))
            for pad in self.left.pads
        ]
        housing = p[0, :3] + rotate(p[0, 3:], [0, 0, -0.009])
        row = {
            "time_s": self.sim_time,
            "motion_time_s": self.motion_time,
            "phase": self._phase(),
            "plug_height_m": float(p[0, 2]),
            "plug_lift_m": float(p[0, 2] - self.initial_plug_height),
            "grasp_error_m": float(np.linalg.norm(housing - self.left.tcp()[:3])),
            "grasp_pad_contacts": sum(touches),
            "left_tcp": self.left.tcp().tolist(),
            "right_tcp": self.right.tcp().tolist(),
            "tool_mount_error_m": float(np.linalg.norm(p[self.tool.bodies[0], :3] - self.right.tcp()[:3])),
            "finger_position_m": float(self.left.q[-1]),
            "blade_opening_rad": self.tool.angle,
            "left_joint_q": self.left.q.tolist(),
            "right_joint_q": self.right.q.tolist(),
            "finite": bool(np.isfinite(p).all() and np.isfinite(v).all()),
            **self.cutting.topology.invariants(),
        }
        self.history.append(row)
        self.poses.append(p.copy())
        self.topologies.setdefault(
            str(self.revision),
            {
                "cells": [[c.body, c.lo, c.hi] for c in self.cutting.topology.cells],
                "fragments": [[c.body for c in f] for f in self.cutting.topology.fragments],
            },
        )
        if row["phase"] != self.last_phase:
            self.last_phase = row["phase"]
            print(
                json.dumps(
                    {k: row[k] for k in ("time_s", "phase", "plug_lift_m", "grasp_error_m", "grasp_pad_contacts")}
                ),
                flush=True,
            )

    def gui(self, ui):
        _, self.playing = ui.checkbox("Run pick / lift / cut sequence", self.playing)
        _, self.show_debug = ui.checkbox("Cut geometry overlay", self.show_debug)
        changed, value = ui.slider_float("Gripper position [m]", float(self.left.q[-1]), 0.0025, 0.04)
        if changed:
            self.playing, self.manual_finger = False, value
        changed, value = ui.slider_float("Scissors opening [rad]", float(self.tool.angle), -0.3, 0.9)
        if changed:
            self.playing, self.manual_blade = False, value
        if ui.button("Resume automatic sequence"):
            self.playing, self.manual_finger, self.manual_blade = True, None, None
        row = self.history[-1]
        ui.text(f"Phase: {row['phase']}")
        ui.text(f"Plug lift: {1000 * row['plug_lift_m']:.1f} mm; grip contacts: {row['grasp_pad_contacts']}/2")
        ui.text(f"Cuts: {self.revision}; fragments: {len(self.cutting.topology.fragments)}")
        mode = "captured launches" if self.asset.use_graph else "eager launches"
        ui.text(
            f"Physics: {self.model.device}, {mode}; {self.args.substeps} substeps x {self.args.iterations} iterations"
        )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.asset.state)
        if self.renderer:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(self.asset.state.body_q.numpy())
        e = self.tool.edge_lines()
        self.viewer.log_lines(
            "pick_cut/edges",
            wp.array(e[:, 0], dtype=wp.vec3, device=self.model.device) if self.show_debug else None,
            wp.array(e[:, 1], dtype=wp.vec3, device=self.model.device) if self.show_debug else None,
            (0.15, 1.0, 0.25),
        )
        points = [e["world_point_m"] for e in self.cutting.events] if self.show_debug else []
        self.viewer.log_points(
            "pick_cut/events", wp.array(points, dtype=wp.vec3, device=self.model.device) if points else None, 0.005
        )
        self.viewer.end_frame()
        if self.video:
            frame = self.viewer.get_frame().numpy()
            self.video.write(frame)
            if len(self.history) in (61, 181, 331, self.args.num_frames + 1):
                Image.fromarray(frame).save(
                    self.video.path.with_name(f"{self.video.path.stem}_{len(self.history) - 1:04d}.jpg")
                )

    def test_final(self):
        if not all(r["finite"] for r in self.history):
            raise AssertionError("Nonfinite state.")
        for r in self.history:
            if (
                abs(r["reference_length_m"] - self.initial["reference_length_m"]) > 1e-10
                or abs(r["cable_mass_kg"] - self.initial["cable_mass_kg"]) > 1e-8
            ):
                raise AssertionError("Cut changed reference length or mass.")
            if r["tool_mount_error_m"] > 1e-6:
                raise AssertionError("Scissors detached from the second robot wrist.")
        if self.motion_time >= 3.5:
            lift = max(r["plug_lift_m"] for r in self.history)
            if self.args.no_grasp:
                if lift > 0.05 or self.cutting.events:
                    raise AssertionError("An open gripper lifted or cut the cable.")
            else:
                held = [r for r in self.history if r["motion_time_s"] >= 3.3]
                if lift < 0.65 * self.args.lift_height or max(r["grasp_error_m"] for r in held) > 0.008:
                    raise AssertionError(
                        f"Contact grasp failed: lift={lift:.4f} m, slip={max(r['grasp_error_m'] for r in held):.4f} m."
                    )
                if np.mean([r["grasp_pad_contacts"] == 2 for r in held]) < 0.8:
                    raise AssertionError("The grasp did not maintain two-sided finger contact.")
        if self.motion_time >= 6.0:
            expected = 0 if self.args.no_grasp or self.args.no_cut else 1
            if len(self.cutting.events) != expected:
                raise AssertionError(f"Expected {expected} registered-scissor cuts; got {len(self.cutting.events)}.")
        if np.any((self.model.body_flags.numpy()[self.asset.plug_bodies] & int(newton.BodyFlags.KINEMATIC)) != 0):
            raise AssertionError("A plug became kinematic.")

    def save_report(self):
        if self.video:
            self.video.close()
        if self.args.report:
            path = Path(self.args.report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "events": self.cutting.events,
                        "history": self.history,
                        "topologies": self.topologies,
                        "initial": self.initial,
                        "final": self.cutting.topology.invariants(),
                        "settings": vars(self.args),
                    },
                    indent=2,
                )
                + "\n"
            )
            np.savez_compressed(path.with_suffix(".npz"), **{f"poses_{i:05d}": p for i, p in enumerate(self.poses)})

    @staticmethod
    def create_parser(*, single_cable=True, camera_choices=("overview", "work")):
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=480, device="cpu")
        if single_cable:
            parser.add_argument("--asset-config")
            parser.add_argument("--segments", type=int, default=24)
            parser.add_argument("--cut-s", type=float, default=0.12)
        parser.add_argument("--substeps", type=int, default=12)
        parser.add_argument("--iterations", type=int, default=16)
        parser.add_argument("--settle-seconds", type=float, default=0.75)
        parser.add_argument("--lift-height", type=float, default=0.31)
        parser.add_argument("--closed-finger", type=float, default=0.0029)
        parser.add_argument("--no-grasp", action="store_true")
        parser.add_argument("--no-cut", action="store_true")
        parser.add_argument("--cut-debug", action="store_true")
        parser.add_argument("--collision-proxies", action="store_true")
        parser.add_argument("--no-graph", action="store_true", help="Disable captured physics launches for comparison.")
        parser.add_argument("--camera", choices=camera_choices, default="overview")
        parser.add_argument("--report")
        parser.add_argument("--video")
        parser.add_argument("--ffmpeg")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
