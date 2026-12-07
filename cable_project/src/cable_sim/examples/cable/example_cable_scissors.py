# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Operate a prescribed scissor fixture on the existing Cosserat/VBD cable."""

import json
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton.examples
from cable_sim._data_cable_geometry import multiply, rotate, slerp
from cable_sim.data_cable import CableAsset, CableAssetConfig
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.scissors import CableCutSurface, CableScissors, ScissorTool


@wp.kernel
def _drag(
    velocity: wp.array[wp.spatial_vector],
    poses: wp.array[wp.transform],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    linear: float,
    angular: float,
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    v, w = wp.spatial_top(velocity[i]), wp.spatial_bottom(velocity[i])
    forces[i] = wp.spatial_vector(
        -linear * mass[i] * v, -angular * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, w))
    )


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        if min(args.substeps, args.iterations, args.cuts) < 1 or args.cycle_seconds <= 0 or args.settle_seconds < 0:
            raise ValueError("Require positive substeps, iterations, cuts and cycle duration.")
        if not np.isfinite(args.prestrain) or not 0 <= args.prestrain <= 0.05:
            raise ValueError("prestrain must be a finite extension ratio in [0, 0.05].")
        config = CableAssetConfig.load(args.asset_config)
        config.data["cable"]["segments"] = args.segments
        config.data["simulation"]["iterations"] = args.iterations
        config.data["cable"]["surface"]["sides"] = 24
        u = np.linspace(0, 1, args.segments + 1)
        points = np.column_stack(
            (u - 0.5, np.zeros_like(u), -0.10 * np.sin(np.pi * u) if args.scenario == "slack" else np.zeros_like(u))
        )
        points *= config.data["cable"]["length_m"] / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points[:, 2] += 0.24
        # Local X points downwards, with the spindle along the cable's world X.
        self.orientation = np.array([0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)])
        self.tool = ScissorTool(mount_pose=np.r_[0, 0, 0.45, self.orientation], angle=args.open_angle)
        modes = ["kinematic", "dynamic" if args.scenario == "plug" else "kinematic"]
        self.asset = CableAsset(config, points, modes=modes, tools=[self.tool])
        self.cutting = CableScissors(self.asset, [self.tool])
        if args.scenario == "taut":
            p = self.asset.state.body_q.numpy().copy()
            p[:, 0] *= 1 + args.prestrain
            # Keep the fixture at its requested mount rather than stretching it.
            p[self.tool.bodies] = self.tool.poses()
            self.asset.state.body_q.assign(p)
        self.plug_targets = self.asset.state.body_q.numpy()[self.asset.plug_bodies].copy()
        self.skin = CableCutSurface(self.cutting)
        self.renderer = None if args.viewer == "null" else CableRenderer(viewer, self.asset, self.skin)
        viewer.set_model(self.asset.model)
        viewer.show_collision = args.collision_proxies
        self.sim_time = 0.0
        self.frame_dt = 1 / 60
        self.sim_dt = self.frame_dt / args.substeps
        self.history = []
        self.snapshots = []
        self.topology_records = {}
        self.auto = not args.manual
        self.show_cut_debug = args.cut_debug
        self.last_revision = 0
        self.original = self.cutting.topology.invariants()
        self.video = None if not args.video else VideoWriter(args.video, 60)
        if self.video and args.viewer != "gl":
            raise ValueError("--video requires --viewer gl.")
        self.aimed_cycle = -1
        self.target_s = 0.0
        self.wrist_roll = 0.0
        self.stroke_orientation = None
        self.park_height = 0.42
        self._settle()
        if self.auto:
            self._plan_cycle(0)
            self._choose_approach(self.target_s)
        else:
            self._choose_approach(self.cutting.topology.length / 2)
        poses = self.asset.state.body_q.numpy().copy()
        poses[self.tool.bodies] = self.tool.poses()
        for state in (self.asset.state, self.asset.output):
            state.body_q.assign(poses)
        self.cutting._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
        self.cutting._previous_cable = poses.copy()
        self._set_camera()
        self._record()

    @property
    def state_0(self):
        return self.asset.state

    @property
    def model(self):
        return self.asset.model

    def _apply_drag(self, linear, angular):
        a = self.asset
        wp.launch(
            _drag,
            a.model.body_count,
            inputs=[a.state.body_qd, a.state.body_q, a.model.body_mass, a.model.body_inertia, linear, angular],
            outputs=[a.state.body_f],
            device=a.model.device,
        )

    def _settle(self):
        """Relax assembly transients under gravity without changing material references."""
        if self.args.settle_seconds <= 0:
            return
        a = self.asset
        flags = a.model.body_flags.numpy().copy()
        held = flags.copy()
        held[a.plug_bodies] |= int(newton.BodyFlags.KINEMATIC)
        a.model.body_flags.assign(held)
        a.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        targets = wp.array(a.state.body_q.numpy(), dtype=wp.transform, device=a.model.device)
        try:
            for _ in range(int(np.ceil(self.args.settle_seconds / self.sim_dt))):
                self._apply_drag(20.0, 20.0)
                a.step(self.sim_dt, targets=targets)
        finally:
            a.model.body_flags.assign(flags)
            a.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def _aim(self, s):
        for cell in self.cutting.topology.cells:
            if cell.lo <= s <= cell.hi:
                p = self.asset.state.body_q.numpy()[cell.body]
                point = p[:3] + rotate(p[3:], [0, 0, s - (cell.lo + cell.hi) / 2])
                # Aim through the transverse section while keeping the tips down.
                # Planning excludes low or near-vertical strands at the table.
                z = rotate(p[3:], np.array([0.0, 0, 1]))
                x = np.array([0.0, 0, -1])
                x -= z * np.dot(x, z)
                x /= max(np.linalg.norm(x), 1e-12)
                self.orientation = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
                if self.args.scenario == "plug" and self.cutting.topology.revision == 0:
                    # The released end rotates faster than the wrist servo;
                    # retain the installation direction during this first stroke.
                    self.orientation = np.array([0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)])
                if self.wrist_roll:
                    r = self.wrist_roll / 2
                    self.orientation = multiply(self.orientation, np.array([0, 0, np.sin(r), np.cos(r)]))
                if self.stroke_orientation is not None:
                    self.orientation = self.stroke_orientation.copy()
                x = rotate(self.orientation, np.array([1.0, 0, 0]))
                mount = np.r_[point - 0.07 * x, self.orientation]
                mount[2] = max(mount[2], 0.18)
                self.tool.command(mount_pose=mount)
                return

    def _choose_approach(self, s):
        """Avoid placing an open finger carrier through a folded neighbouring strand."""
        self.wrist_roll = 0.0
        self.stroke_orientation = None
        self._aim(s)
        a, tool = self.asset, self.tool
        nominal = tool.mount_pose.copy()
        point = nominal[:3] + rotate(nominal[3:], np.array([0.07, 0, 0]))
        probe = a.model.state()
        contacts = a.pipeline.contacts()
        poses = a.state.body_q.numpy().copy()
        shape_body = a.model.shape_body.numpy()
        cable_bodies = set(a.rod_bodies + a.plug_bodies)
        best = (float("inf"), 0.0)
        for degrees in (0, 25, -25):
            roll = np.deg2rad(degrees)
            q = multiply(nominal[3:], np.array([0, 0, np.sin(roll / 2), np.cos(roll / 2)]))
            mount = np.r_[point - rotate(q, np.array([0.07, 0, 0])), q]
            poses[tool.bodies] = tool.poses(mount_pose=mount, angle=self.args.open_angle)
            probe.body_q.assign(poses)
            a.pipeline.collide(probe, contacts)
            n = int(contacts.rigid_contact_count.numpy()[0])
            b0 = shape_body[contacts.rigid_contact_shape0.numpy()[:n]]
            b1 = shape_body[contacts.rigid_contact_shape1.numpy()[:n]]
            count = sum(
                (i in tool.bodies and j in cable_bodies) or (j in tool.bodies and i in cable_bodies)
                for i, j in zip(b0, b1, strict=True)
            )
            if count < best[0]:
                best = (count, roll)
            if count == 0:
                break
        self.wrist_roll = best[1]
        self._aim(s)
        self.stroke_orientation = self.tool.mount_pose[3:].copy()

    def _plan_cycle(self, cycle):
        desired = self.cutting.topology.length * (cycle + 1) / (self.args.cuts + 1)
        if cycle == 0 and self.args.scenario == "plug":
            desired = self.cutting.topology.length * 0.18
        poses = self.asset.state.body_q.numpy()
        candidates = [
            cell
            for cell in self.cutting.topology.cells
            if poses[cell.body, 2] > 0.15
            and abs(rotate(poses[cell.body, 3:], [0, 0, 1])[0]) > 0.65
            and all(abs((cell.lo + cell.hi) / 2 - cut) > 2 * cell.radius for cut in self.cutting.topology.cuts)
            and min((cell.lo + cell.hi) / 2, self.cutting.topology.length - (cell.lo + cell.hi) / 2) > 0.008
        ]
        if not candidates:
            raise RuntimeError("No elevated cable section is reachable by the upright scissors.")
        if cycle > 0:
            # The clamped ends retain a reliable transverse cutting direction;
            # a dropped middle strand cannot be followed safely by this fixture.
            candidates = [
                cell
                for cell in candidates
                if (self.asset.modes[0] == "kinematic" and cell.lo < 0.06)
                or (self.asset.modes[1] == "kinematic" and self.cutting.topology.length - cell.hi < 0.06)
            ]
            if not candidates:
                raise RuntimeError("No supported cable section remains within the automatic fixture workspace.")
            cell = max(candidates, key=lambda cell: abs(rotate(poses[cell.body, 3:], [0, 0, 1])[0]))
        else:
            cell = min(candidates, key=lambda cell: abs((cell.lo + cell.hi) / 2 - desired))
        self.target_s = (cell.lo + cell.hi) / 2
        self.aimed_cycle = cycle
        self.closing_since = None

    def _move_to(self, pose):
        """Limit wrist translation/rotation instead of teleporting between strands."""
        current = self.tool.mount_pose.copy()
        delta = pose[:3] - current[:3]
        current[:3] += delta * min(1.0, 0.6 * self.sim_dt / max(np.linalg.norm(delta), 1e-12))
        angle = 2 * np.arccos(np.clip(abs(np.dot(current[3:], pose[3:])), 0, 1))
        current[3:] = slerp(current[3:], pose[3:], min(1.0, 1.5 * self.sim_dt / max(angle, 1e-12)))
        self.tool.command(mount_pose=current)

    def _automatic(self):
        duration = self.args.cycle_seconds
        cycle = int(self.sim_time / duration)
        if self.args.cuts == 1 and self.cutting.topology.revision:
            # The main demonstration is a fixed installation: only blades move.
            self.tool.command(angle=min(self.args.open_angle, self.tool.angle + 6 * self.sim_dt))
            return
        if cycle >= self.args.cuts:
            base = self.tool.mount_pose.copy()
            base[2] = self.park_height
            self._move_to(base)
            self.tool.command(angle=self.args.open_angle)
            return
        phase = (self.sim_time / duration) % 1
        if self.cutting.topology.revision > cycle:
            # Slide the cable out through the open end of the feed slot before
            # re-aiming the fixture. Sideways withdrawal would sweep the guides
            # through a strand that has just been released.
            base = self.tool.mount_pose.copy()
            base[2] = self.park_height
            self._move_to(base)
            self.tool.command(angle=min(self.args.open_angle, self.tool.angle + 6 * self.sim_dt))
            return
        if cycle != self.aimed_cycle:
            self._plan_cycle(cycle)
            previous = self.tool.mount_pose.copy()
            self._choose_approach(self.target_s)
            self.tool.command(mount_pose=previous)
        target = self.tool.mount_pose.copy()
        if cycle > 0 or self.args.scenario == "plug":
            previous = self.tool.mount_pose.copy()
            self._aim(self.target_s)
            target = self.tool.mount_pose.copy()
            self.tool.command(mount_pose=previous)
            travel = target.copy()
            if self.closing_since is None and np.linalg.norm(target[:2] - previous[:2]) > 0.005:
                travel[2] = self.park_height
            self._move_to(travel)
        delay = 0.05 if cycle == 0 and self.args.scenario == "plug" else 0.25 * duration
        if (
            self.closing_since is None
            and phase * duration >= delay
            and np.linalg.norm(target[:3] - self.tool.mount_pose[:3]) < 0.001
            and abs(np.dot(target[3:], self.tool.mount_pose[3:])) > np.cos(0.01)
        ):
            self.closing_since = self.sim_time
        f = 0.0
        if self.closing_since is not None:
            closing_time = 0.12 if cycle == 0 and self.args.scenario == "plug" else 0.25 * duration
            f = 1.0 if self.args.fast_close else min(1.0, (self.sim_time - self.closing_since) / closing_time)
        angle = self.args.open_angle + f * (self.args.closed_angle - self.args.open_angle)
        self.tool.command(angle=angle)

    def step(self):
        for _ in range(self.args.substeps):
            if self.auto:
                self._automatic()
            a = self.asset
            target = a.state.body_q.numpy().copy()
            for end, mode in enumerate(a.modes):
                if mode == "kinematic":
                    target[a.plug_bodies[end]] = self.plug_targets[end]
            sim = a.config.data["simulation"]
            self._apply_drag(sim["linear_drag_per_s"], sim["angular_drag_per_s"])
            self.viewer.apply_forces(a.state)
            self.cutting.step(self.sim_dt, targets=wp.array(target, dtype=wp.transform, device=a.model.device))
            self.sim_time += self.sim_dt
        if self.last_revision != self.cutting.topology.revision:
            self.viewer.set_model(self.asset.model)
            self.last_revision = self.cutting.topology.revision
            print(json.dumps(self.cutting.events[-1]), flush=True)
        self._record()

    def _record(self):
        a = self.asset
        poses = a.state.body_q.numpy().copy()
        velocities = a.state.body_qd.numpy()
        dynamic = (a.model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)) == 0
        omega = rotate(poses[:, 3:] * [-1, -1, -1, 1], velocities[:, 3:])
        kinetic = 0.5 * (
            a.model.body_mass.numpy() * np.sum(velocities[:, :3] ** 2, axis=1)
            + np.einsum("ni,nij,nj->n", omega, a.model.body_inertia.numpy(), omega)
        )
        self.skin.update(poses)
        row = {
            "time_s": self.sim_time,
            **self.cutting.topology.invariants(),
            "max_speed_m_s": float(np.linalg.norm(velocities[a.rod_bodies + a.plug_bodies, :3], axis=1).max()),
            "finite": bool(np.isfinite(poses).all() and np.isfinite(velocities).all()),
            "kinetic_energy_J": float(kinetic[dynamic].sum()),
            "rms_speed_m_s": float(np.sqrt(np.mean(np.sum(velocities[dynamic, :3] ** 2, axis=1)))),
            "opening_rad": self.tool.angle,
            "mount_pose": self.tool.mount_pose.tolist(),
            "tool_pose_error_m": float(
                np.max(np.linalg.norm(poses[self.tool.bodies, :3] - self.tool.poses()[:, :3], axis=1))
            ),
            "kinematic_plug_error_m": float(
                max(
                    (
                        np.linalg.norm(poses[a.plug_bodies[i], :3] - self.plug_targets[i, :3])
                        for i, mode in enumerate(a.modes)
                        if mode == "kinematic"
                    ),
                    default=0.0,
                )
            ),
            "min_cable_z_m": float(poses[a.rod_bodies, 2].min()),
            "wrist_roll_rad": float(self.wrist_roll),
            "contact_count": int(a.contacts.rigid_contact_count.numpy()[0]),
            "ideal_edge_contacts_removed": int(a.pipeline.removed.numpy()[0]),
        }
        self.topology_records.setdefault(
            self.cutting.topology.revision,
            {
                "cells": [
                    {"body": cell.body, "shape": cell.shape, "material_interval_m": [cell.lo, cell.hi]}
                    for cell in self.cutting.topology.cells
                ],
                "fragments": [[cell.body for cell in fragment] for fragment in self.cutting.topology.fragments],
                "reference_poses": a.model.body_q.numpy().tolist(),
                "body_mass_kg": a.model.body_mass.numpy().tolist(),
            },
        )
        self.history.append(row)
        if hasattr(self.viewer, "camera"):
            camera = self.viewer.camera
            row["camera"] = [*map(float, camera.pos), float(camera.pitch), float(camera.yaw), float(camera.fov)]
        self.snapshots.append(poses)

    def gui(self, ui):
        _, self.auto = ui.checkbox("Automatic scissors", self.auto)
        _, self.show_cut_debug = ui.checkbox("Cut geometry overlay", self.show_cut_debug)
        changed, angle = ui.slider_float("Opening [rad]", self.tool.angle, -0.3, 1.2)
        if changed:
            self.auto = False
            self.tool.command(angle=angle)
        p = self.tool.mount_pose.copy()
        for i, name in enumerate(("Mount X [m]", "Mount Y [m]", "Mount Z [m]")):
            changed, value = ui.slider_float(name, float(p[i]), -0.5, 0.6)
            if changed:
                self.auto = False
                p[i] = value
                self.tool.command(mount_pose=p)
        changed, q = ui.input_float4("Mount quaternion xyzw", self.tool.mount_pose[3:].tolist())
        if changed and np.linalg.norm(q) > 1e-8:
            self.auto = False
            q = np.asarray(q) / np.linalg.norm(q)
            self.tool.command(mount_pose=np.r_[self.tool.mount_pose[:3], q])
        if ui.button("Open"):
            self.auto = False
            self.tool.command(angle=self.args.open_angle)
        ui.same_line()
        if ui.button("Close fast"):
            self.auto = False
            self.tool.command(angle=self.args.closed_angle)
        ui.text(f"Cuts: {self.cutting.topology.revision}   Fragments: {len(self.cutting.topology.fragments)}")
        ui.text("Green lines: effective edges. Orange markers: accepted cut events.")
        for d in self.cutting.debug[-3:]:
            ui.text(str(d))

    def _set_camera(self):
        # A world-fixed view makes gravity and the stationary tabletop legible.
        # Even the close view is initialized once, not attached to the wrist.
        if self.args.camera in ("tool", "follow"):
            target = np.array([0.0, 0, 0.21])
            eye = np.array([0.28, -0.72, 0.44])
        else:
            target = np.array([0.0, 0, 0.17])
            eye = np.array([0.52, -0.85, 0.50])
        self.viewer.set_camera(pos=wp.vec3(eye), pitch=-22, yaw=127)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(target)
            self.viewer.camera.fov = 38
            self.viewer.camera.near = 0.001

    def render(self):
        if self.args.camera == "follow" and hasattr(self.viewer, "camera"):
            base = self.tool.mount_pose
            target = base[:3] + rotate(base[3:], np.array([0.015, 0, 0]))
            eye = target + rotate(base[3:], np.array([-0.035, -0.18, 0.24]))
            self.viewer.set_camera(pos=wp.vec3(eye), pitch=0, yaw=0)
            self.viewer.camera.look_at(target)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.asset.state)
        if self.renderer:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(self.asset.state.body_q.numpy())
        edges = self.tool.edge_lines()
        self.viewer.log_lines(
            "scissors/effective_edges",
            wp.array(edges[:, 0], dtype=wp.vec3, device=self.model.device) if self.show_cut_debug else None,
            wp.array(edges[:, 1], dtype=wp.vec3, device=self.model.device) if self.show_cut_debug else None,
            (0.1, 1.0, 0.25),
        )
        if self.cutting.events and self.show_cut_debug:
            self.viewer.log_points(
                "scissors/events",
                wp.array([e["world_point_m"] for e in self.cutting.events], dtype=wp.vec3, device=self.model.device),
                0.004,
                wp.array(
                    np.tile([1.0, 0.4, 0.05], (len(self.cutting.events), 1)), dtype=wp.vec3, device=self.model.device
                ),
            )
        else:
            self.viewer.log_points("scissors/events", None)
        self.viewer.end_frame()
        if self.video:
            frame = self.viewer.get_frame().numpy()
            self.video.write(frame)
            if len(self.history) == self.args.num_frames + 1:
                Image.fromarray(frame).save(Path(self.args.video).with_suffix(".jpg"))

    def test_final(self):
        if not all(r["finite"] for r in self.history):
            raise AssertionError("Nonfinite simulation state.")
        for row in self.history:
            if max(row["tool_pose_error_m"], row["kinematic_plug_error_m"]) > 1e-6:
                raise AssertionError("A prescribed fixture or held plug drifted.")
            if self.auto and row["mount_pose"][2] < 0.18 - 1e-6:
                raise AssertionError("The automatic wrist descended into the table workspace.")
            if abs(row["reference_length_m"] - self.original["reference_length_m"]) > 1e-10:
                raise AssertionError("Reference length changed.")
            if abs(row["cable_mass_kg"] - self.original["cable_mass_kg"]) > 1e-8:
                raise AssertionError("Cable mass changed.")
        if self.auto:
            mounts = np.array([r["mount_pose"] for r in self.history])
            displacement = np.diff(mounts[:, :3], axis=0)
            if len(displacement) and np.linalg.norm(displacement, axis=1).max() > 0.6 * self.frame_dt + 1e-6:
                raise AssertionError("The automatic wrist teleported.")
            if self.args.cuts == 1 and self.args.scenario != "plug" and np.max(np.abs(mounts - mounts[0])) > 1e-6:
                raise AssertionError("The fixed single-cut installation moved.")
        if self.args.camera != "follow" and "camera" in self.history[0]:
            cameras = np.array([r["camera"] for r in self.history])
            if np.max(np.abs(cameras - cameras[0])) > 1e-6:
                raise AssertionError("The fixed camera moved.")
        if (
            self.auto
            and self.sim_time >= self.args.cuts * self.args.cycle_seconds
            and len(self.cutting.events) != self.args.cuts
        ):
            raise AssertionError(f"Expected {self.args.cuts} cuts, got {len(self.cutting.events)}.")

    def save_report(self):
        if self.video:
            self.video.close()
        if self.args.report:
            path = Path(self.args.report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "scenario": self.args.scenario,
                        "material": {
                            "section_rigidities": self.asset.config.data["cable"]["section_rigidities"],
                            "damping_time_s": self.asset.config.data["cable"]["damping_time_s"],
                            "internal_friction": self.asset.config.data["cable"].get("internal_friction", {}),
                            "linear_density_kg_m": self.asset.config.data["cable"]["linear_density_kg_m"],
                            "prestrain": self.args.prestrain if self.args.scenario == "taut" else 0.0,
                            "substeps": self.args.substeps,
                            "iterations": self.args.iterations,
                        },
                        "scene": {
                            "tabletop_z_m": 0.0,
                            "table_attached_to_world": True,
                            "camera_mode": self.args.camera,
                            "settle_seconds": self.args.settle_seconds,
                            "tool_bodies": self.tool.bodies,
                            "plug_bodies": self.asset.plug_bodies,
                            "plug_modes": self.asset.modes,
                        },
                        "events": self.cutting.events,
                        "history": self.history,
                        "debug": self.cutting.debug,
                        "initial": self.original,
                        "final": self.cutting.topology.invariants(),
                        "topologies": self.topology_records,
                    },
                    indent=2,
                )
                + "\n"
            )
            np.savez_compressed(
                path.with_suffix(".npz"),
                **{f"poses_{i:05d}": p for i, p in enumerate(self.snapshots)},
                times_s=[r["time_s"] for r in self.history],
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=180)
        parser.add_argument("--asset-config")
        parser.add_argument("--scenario", choices=("slack", "taut", "plug"), default="slack")
        parser.add_argument(
            "--prestrain", type=float, default=0.001, help="Initial extension ratio for --scenario taut."
        )
        parser.add_argument("--segments", type=int, default=24)
        parser.add_argument("--substeps", type=int, default=24)
        parser.add_argument("--iterations", type=int, default=24)
        parser.add_argument("--cuts", type=int, default=1)
        parser.add_argument("--cycle-seconds", type=float, default=2.0)
        parser.add_argument(
            "--settle-seconds", type=float, default=1.5, help="Damped assembly settling before recording."
        )
        parser.add_argument("--open-angle", type=float, default=0.8)
        parser.add_argument("--closed-angle", type=float, default=-0.22)
        parser.add_argument("--manual", action="store_true")
        parser.add_argument("--fast-close", action="store_true", help="Close in a single physical substep.")
        parser.add_argument("--collision-proxies", action="store_true")
        parser.add_argument("--camera", choices=("overview", "tool", "follow"), default="overview")
        parser.add_argument("--cut-debug", action="store_true", help="Show effective edges and accepted cut markers.")
        parser.add_argument("--report")
        parser.add_argument("--video")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
