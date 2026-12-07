# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Automatically pick a USB-C plug with a Franka and insert it into a socket.

The robot follows prescribed IK poses. Its rubber finger pads collide with the
dynamic plug; the cable, plugs and receptacle use the existing VBD contacts.
No plug pose is prescribed and no attachment is added at grasp or insertion.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.ik as ik
import newton.utils
from cable_sim._connector_control import audit_contacts
from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim.connectors import ConnectorLibrary, SocketAsset
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter


def smooth(value):
    u = np.clip(value, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


@wp.kernel
def prepare(
    counter: wp.array[int],
    substeps: int,
    begin: int,
    previous: wp.array[wp.transform],
    following: wp.array[wp.transform],
    initial: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    linear_drag: float,
    angular_drag: float,
    targets: wp.array[wp.transform],
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    f = -linear_drag * mass[i] * wp.spatial_top(velocities[i])
    moment = -angular_drag * wp.quat_rotate(q, inertia[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocities[i])))
    forces[i] = wp.spatial_vector(f, moment)
    targets[i] = initial[i]
    if i >= begin and i < begin + following.shape[0]:
        j = i - begin
        alpha = wp.clamp(float(counter[0] + 1) / float(substeps), 0.0, 1.0)
        p = wp.lerp(wp.transform_get_translation(previous[j]), wp.transform_get_translation(following[j]), alpha)
        r = wp.quat_slerp(wp.transform_get_rotation(previous[j]), wp.transform_get_rotation(following[j]), alpha)
        targets[i] = wp.transform(p, r)


@wp.kernel
def advance(counter: wp.array[int]):
    counter[0] += 1


class RobotFixture:
    """Copy the existing robot visuals and rubber pads into the cable model."""

    def __init__(self, builder, model, state, pickup, socket):
        self.robot_builder, self.model, self.state = builder, model, state
        self.pickup, self.socket = np.asarray(pickup), np.asarray(socket)
        self.pad_shapes = []
        self.pad_groups = []

    def build(self, builder, cfg):
        source = self.robot_builder
        self.begin = builder.body_count
        poses = self.state.body_q.numpy()
        for i, name in enumerate(source.body_label):
            inertia = np.asarray(self.model.body_inertia.numpy()[i])
            if np.trace(inertia) <= 0:
                inertia = np.eye(3) * 1e-6
            builder.add_link(
                xform=wp.transform(*poses[i]),
                mass=max(source.body_mass[i], 0.001),
                com=wp.vec3(source.body_com[i]),
                inertia=wp.mat33(inertia),
                lock_inertia=True,
                is_kinematic=True,
                label=name,
            )
        for shape in range(source.shape_count):
            body = source.shape_body[shape]
            visible = bool(source.shape_flags[shape] & int(newton.ShapeFlags.VISIBLE))
            pad = (
                "finger" in source.body_label[body]
                and source.shape_type[shape] == newton.GeoType.BOX
                and abs(source.shape_transform[shape][2] - 0.04525) < 1e-5
            )
            if not visible and not pad:
                continue
            material = cfg.copy()
            material.is_visible = visible
            material.has_shape_collision = pad
            material.has_particle_collision = False
            material.mu = 1.2
            if pad:
                # Four boxes tile the original pad exactly, supplying a finite
                # contact patch rather than a hinge about two point contacts.
                hx, hy, hz = source.shape_scale[shape]
                original = source.shape_transform[shape]
                group = []
                for sx in (-1, 1):
                    for sz in (-1, 1):
                        center = wp.transform_point(original, wp.vec3(sx * hx / 2, 0, sz * hz / 2))
                        group.append(
                            builder.add_shape_box(
                                self.begin + body,
                                xform=wp.transform(center, wp.transform_get_rotation(original)),
                                hx=hx / 2,
                                hy=hy,
                                hz=hz / 2,
                                cfg=material,
                                label=f"rubber_pad_{body}_{sx}_{sz}",
                            )
                        )
                self.pad_groups.append(group)
                self.pad_shapes.extend(group)
                continue
            builder.add_shape(
                body=self.begin + body,
                type=source.shape_type[shape],
                xform=source.shape_transform[shape],
                scale=source.shape_scale[shape],
                src=source.shape_source[shape],
                color=source.shape_color[shape],
                cfg=material,
                label=source.shape_label[shape],
            )
        if len(self.pad_groups) != 2:
            raise ValueError("Require two rubber pad boxes in the bundled Franka hand.")
        material = cfg.copy()
        material.is_visible = True
        # A narrow support leaves both plug sides accessible to the fingers.
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(self.pickup + np.array([0.009, 0, -0.024]))),
            hx=0.014,
            hy=0.0048,
            hz=0.021,
            cfg=material,
            color=(0.40, 0.46, 0.52),
            label="plug_pickup_support",
        )
        # The socket faces -X and is supported from the back.
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(self.socket + np.array([0.025, 0, -self.socket[2] / 2]))),
            hx=0.012,
            hy=0.024,
            hz=float(self.socket[2] / 2),
            cfg=material,
            color=(0.38, 0.43, 0.49),
            label="socket_stand",
        )


class Example:
    def __init__(self, viewer, args):
        self.playback = None
        if args.recording:
            source = json.loads(Path(args.recording).read_text())
            with np.load(Path(args.recording).with_suffix(".npz"), allow_pickle=False) as recorded:
                self.playback = recorded["poses"]
            self.playback_history = source["history"]
            args.segments = source["asset"]["cable"]["segments"]
            args.settle_seconds, args.no_graph = 0.0, True
        if args.segments < 8 or min(args.substeps, args.iterations) < 1:
            raise ValueError("Require at least eight cable cells and positive solver steps/iterations.")
        if not 0 < args.finger_position < 0.04 or not np.isfinite(args.settle_seconds) or args.settle_seconds < 0:
            raise ValueError("Require finger-position in (0, 0.04) m and finite nonnegative settle-seconds.")
        if args.video and args.viewer != "gl":
            raise ValueError("Video recording requires the GL viewer.")
        self.viewer, self.args = viewer, args
        self.sim_time, self.frame_dt = 0.0, 1 / 60
        self.pickup = np.array([0.44, -0.16, 0.045])
        self.socket_position = np.array([0.64, 0.12, 0.15])
        self.plug_rotation = np.array([0.5, -0.5, -0.5, 0.5])
        self.grasp_offset = np.array([0.004, 0, 0])
        self.pickup_grasp = self.pickup + self.grasp_offset
        self.grasp_rotation = np.array([1.0, 0, 0, 0])
        self.pickup_rotation = self.plug_rotation.copy()
        library = ConnectorLibrary.load()
        self.socket = SocketAsset("usb_c", library=library, pose=[*self.socket_position, *self.plug_rotation])
        config = CableAssetConfig.load()
        config.data["connector_library"] = library.data["connectors"]
        config.data["cable"]["segments"] = args.segments
        config.data["simulation"].update(substeps=args.substeps, iterations=args.iterations)
        self.config = config
        robot = newton.ModelBuilder(gravity=(0, 0, 0))
        robot.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
        )
        robot.joint_q[:] = [0, 0, 0, -2.36, 0, 2.36, 0.785, 0.04, 0.04]
        for joint in range(robot.joint_count):
            robot.set_joint_mimic(joint, None)
        self.robot_model = robot.finalize(device=args.device)
        self.robot_state = self.robot_model.state()
        self.hand = next(i for i, name in enumerate(robot.body_label) if name.endswith("fr3_hand"))
        self.joint_q = wp.clone(self.robot_model.joint_q).reshape((1, 9))
        self.position_objective = ik.IKObjectivePosition(
            link_index=self.hand,
            link_offset=wp.vec3(0, 0, 0.10365),
            target_positions=wp.array([self.command(0)[0]], dtype=wp.vec3, device=args.device),
        )
        self.rotation_objective = ik.IKObjectiveRotation(
            link_index=self.hand,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([[1, 0, 0, 0]], dtype=wp.vec4, device=args.device),
        )
        limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.robot_model.joint_limit_lower,
            joint_limit_upper=self.robot_model.joint_limit_upper,
            weight=10.0,
        )
        self.ik = ik.IKSolver(
            self.robot_model,
            n_problems=1,
            objectives=[self.position_objective, self.rotation_objective, limits],
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self._robot(0, iterations=100)
        self.fixture = RobotFixture(robot, self.robot_model, self.robot_state, self.pickup, self.socket_position)
        points = self._rest_path()
        rod = newton.Rod(points, radius=config.data["cable"]["radius_m"])
        rod.compute_frames()
        base = np.asarray(rod.quaternions)
        roll = multiply(inverse(base[0]), self.plug_rotation)
        frames = np.array([multiply(q, roll) for q in base])
        self.asset = CableAsset(
            config, points, sockets=[self.socket], fixtures=[self.fixture], material_frames=frames, device=args.device
        )
        self.model = self.asset.model
        viewer.set_model(self.model)
        viewer.show_collision = False
        self.renderer = None if args.viewer == "null" else CableRenderer(viewer, self.asset, CableSurface(self.asset))
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        self.counter = wp.zeros(1, dtype=int, device=self.model.device)
        self.previous = wp.clone(self.robot_state.body_q)
        self.following = wp.clone(self.robot_state.body_q)
        self.targets = wp.clone(self.model.body_q)
        self.contact_metrics = wp.zeros(2, dtype=float, device=self.model.device)
        self.dt = self.frame_dt / args.substeps
        self.graph = None
        self.history, self.recorded = [], []
        self._capture()
        for _ in range(round(args.settle_seconds / self.dt)):
            self._substep() if self.graph is None else wp.capture_launch(self.graph)
        # Pick the pose actually supported by the cradle after gravity loading.
        # Align both finger pads to its material sides before closing them.
        plug = self.asset.state.body_q.numpy()[0]
        self.pickup_grasp = plug[:3] + rotate(plug[3:], [0, 0, -0.004])
        self.pickup_rotation = plug[3:].copy()
        self.grasp_rotation = multiply(multiply(plug[3:], inverse(self.plug_rotation)), [1, 0, 0, 0])
        self._robot(0, iterations=100)
        self.previous.assign(self.robot_state.body_q)
        self.following.assign(self.robot_state.body_q)
        for state in (self.asset.state, self.asset.output):
            q = state.body_q.numpy()
            q[self.fixture.begin : self.fixture.begin + self.robot_model.body_count] = self.robot_state.body_q.numpy()
            state.body_q.assign(q)
        self.counter.zero_()
        self.contact_metrics.zero_()
        self._record()
        if self.playback is not None:
            if self.playback.shape[1:] != (self.model.body_count, 7) or len(self.playback) != len(
                self.playback_history
            ):
                raise ValueError("Recording does not match the configured robot/cable scene.")
            self.playback_cursor = 0
            self.asset.state.body_q.assign(self.playback[0])
            self.history, self.recorded = [self.playback_history[0]], [self.playback[0]]

    def _rest_path(self):
        c = self.config.data["cable"]
        u = np.linspace(0, 1, c["segments"] + 1)
        xy = np.column_stack((-np.sin(4.2 * u), np.cos(4.2 * u) - 1))
        xy[:2, 1] = 0
        z = self.pickup[2] + (c["radius_m"] + 0.001 - self.pickup[2]) * smooth((u - 0.06) / 0.20)
        lo, hi = 0.001, 1.0
        for _ in range(60):
            radius = (lo + hi) / 2
            p = np.column_stack((xy * radius, z))
            if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < c["length_m"]:
                lo = radius
            else:
                hi = radius
        p[:, :2] += self.pickup[:2] + np.array([-0.007, 0])
        return p

    def command(self, time):
        start = self.pickup_grasp
        # Keep the fingers behind the socket face throughout the final stroke.
        seated = self.socket_position + rotate(self.plug_rotation, [0, 0, self.socket.mating["seat_origin_z_m"]])
        seated += self.grasp_offset
        approach = seated + np.array([-0.020, 0, 0])
        keys = (
            (0.0, start + np.array([0, 0, 0.16]), 0.04),
            (1.0, start + np.array([0, 0, 0.09]), 0.04),
            (2.2, start, 0.04),
            (3.2, start, self.args.finger_position),
            (4.5, start + np.array([0, 0, 0.15]), self.args.finger_position),
            (6.5, approach + np.array([0, 0, 0.035]), self.args.finger_position),
            (7.5, approach, self.args.finger_position),
            (10.0, seated, self.args.finger_position),
            (12.0, seated, self.args.finger_position),
        )
        for (a, p, w), (b, q, v) in pairwise(keys):
            if time <= b:
                t = smooth((time - a) / (b - a))
                orientation = slerp(self.grasp_rotation, np.array([1, 0, 0, 0]), smooth((time - 3.3) / 1.2))
                return (1 - t) * p + t * q, float((1 - t) * w + t * v), orientation
        return np.array(keys[-1][1]), float(keys[-1][2]), np.array([1, 0, 0, 0])

    def _robot(self, time, *, iterations=20):
        position, opening, orientation = self.command(time)
        if time >= 3.3 and self.history and min(self.history[-1]["pad_contacts"]) > 0:
            # Cartesian feedback uses the measured grasp transform. Slip is
            # corrected by moving the hand, never by driving the plug directly.
            hand = self.robot_state.body_q.numpy()[self.hand]
            plug = self.asset.state.body_q.numpy()[0]
            relative_position = rotate(inverse(hand[3:]), plug[:3] - hand[:3])
            relative_rotation = multiply(inverse(hand[3:]), plug[3:])
            desired_rotation = multiply(multiply(orientation, inverse(self.grasp_rotation)), self.pickup_rotation)
            desired_position = position - rotate(desired_rotation, [0, 0, -0.004])
            orientation = multiply(desired_rotation, inverse(relative_rotation))
            hand_position = desired_position - rotate(orientation, relative_position)
            position = hand_position + rotate(orientation, [0, 0, 0.10365])
        self.position_objective.set_target_position(0, wp.vec3(position))
        self.rotation_objective.set_target_rotation(0, wp.vec4(orientation))
        self.ik.step(self.joint_q, self.joint_q, iterations=iterations)
        q = self.joint_q.numpy()
        q[0, -2:] = opening
        self.joint_q.assign(q)
        newton.eval_fk(self.robot_model, self.joint_q.flatten(), self.robot_model.joint_qd, self.robot_state)
        hand = self.robot_state.body_q.numpy()[self.hand]
        tcp = hand[:3] + rotate(hand[3:], [0, 0, 0.10365])
        self.ik_error = float(np.linalg.norm(tcp - position))

    def _substep(self):
        a, sim = self.asset, self.config.data["simulation"]
        wp.launch(
            prepare,
            self.model.body_count,
            inputs=[
                self.counter,
                self.args.substeps,
                self.fixture.begin,
                self.previous,
                self.following,
                self.model.body_q,
                a.state.body_q,
                a.state.body_qd,
                self.model.body_mass,
                self.model.body_inertia,
                sim["linear_drag_per_s"],
                sim["angular_drag_per_s"],
            ],
            outputs=[self.targets, a.state.body_f],
            device=self.model.device,
        )
        a.step(self.dt, targets=self.targets)
        c = a.contacts
        wp.launch(
            audit_contacts,
            1,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_point0,
                c.rigid_contact_point1,
                c.rigid_contact_normal,
                c.rigid_contact_margin0,
                c.rigid_contact_margin1,
                self.model.shape_body,
                a.state.body_q,
                self.socket.body,
            ],
            outputs=[self.contact_metrics],
            device=self.model.device,
        )
        wp.launch(advance, 1, inputs=[self.counter], device=self.model.device)

    def _capture(self):
        if self.args.no_graph or not self.model.device.is_cuda:
            return
        initial = self.model.state()
        initial.assign(self.asset.state)
        self._substep()
        for state in (self.asset.state, self.asset.output):
            state.assign(initial)
            self.asset.solver.reset(state, flags=0)
        self.asset.pipeline.reset_contact_matching()
        self.counter.zero_()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            self.asset.output.assign(self.asset.state)
            self.asset.state, self.asset.output = self.asset.output, self.asset.state
        self.graph = capture.graph

    def step(self):
        if self.playback is not None:
            self.playback_cursor = min(self.playback_cursor + 1, len(self.playback) - 1)
            row, poses = self.playback_history[self.playback_cursor], self.playback[self.playback_cursor]
            self.asset.state.body_q.assign(poses)
            self.sim_time = row["time_s"]
            self.history.append(row)
            self.recorded.append(poses)
            return
        wp.copy(self.previous, self.following)
        self._robot(self.sim_time + self.frame_dt)
        wp.copy(self.following, self.robot_state.body_q)
        self.counter.zero_()
        self.contact_metrics.zero_()
        for _ in range(self.args.substeps):
            self._substep() if self.graph is None else wp.capture_launch(self.graph)
        self.asset.solver.check_cosserat_status()
        self.sim_time += self.frame_dt
        self._record()
        if len(self.history) % 60 == 1:
            row = self.history[-1]
            print(
                f"t={self.sim_time:.1f} z={row['plug_z_m']:.4f} depth={row['insertion_depth_m'] * 1000:.2f} mm pads={row['pad_contacts']}",
                flush=True,
            )

    def _record(self):
        poses = self.asset.state.body_q.numpy()
        if not np.isfinite(poses).all():
            raise ValueError("Nonfinite robot/cable pose.")
        c = self.asset.contacts
        count = int(c.rigid_contact_count.numpy()[0])
        left, right = c.rigid_contact_shape0.numpy()[:count], c.rigid_contact_shape1.numpy()[:count]
        plug = set(self.asset.plug_shapes[0])
        contact_count = [
            sum(
                (int(a) in group and int(b) in plug) or (int(b) in group and int(a) in plug)
                for a, b in zip(left, right, strict=True)
            )
            for group in self.fixture.pad_groups
        ]
        row = self.socket.measure(poses[self.asset.plug_bodies[0]])
        row.update(
            time_s=self.sim_time,
            plug_z_m=float(poses[0, 2]),
            ik_position_error_m=self.ik_error,
            pad_contacts=contact_count,
            max_socket_penetration_m=float(self.contact_metrics.numpy()[0]),
        )
        self.history.append(row)
        self.recorded.append(poses)

    def render(self):
        # Establish the whole robot, then follow the pickup and insertion closely.
        blend = float(smooth((self.sim_time - 1.0) / 1.2)) if self.args.camera == "auto" else 0.0
        if self.args.camera == "close":
            blend = 1.0
        anchor = self.recorded[-1][0, :3] + np.array([0.018, 0, 0.003])
        eye = (1 - blend) * np.array([1.10, -1.20, 0.92]) + blend * (anchor + np.array([-0.08, -0.30, 0.07]))
        target = (1 - blend) * np.array([0.34, -0.02, 0.28]) + blend * anchor
        self.viewer.set_camera(pos=wp.vec3(eye))
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.fov = 42 - blend * (6 + 8 * float(smooth((self.sim_time - 7.0) / 1.0)))
            self.viewer.camera.near = 0.001
            self.viewer.camera.look_at(target)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.asset.state)
        if self.renderer is not None:
            self.renderer.render(self.recorded[-1])
        self.viewer.end_frame()
        if self.video:
            from PIL import Image  # noqa: PLC0415

            image = self.viewer.get_frame().numpy()
            self.video.write(image)
            if round(self.sim_time * 60) in (1, 150, 240, 450, 600, 720):
                Image.fromarray(image).save(
                    Path(self.args.video).with_name(f"franka_{round(self.sim_time * 60):04d}.png")
                )

    def test_final(self):
        if max(r["ik_position_error_m"] for r in self.history) > 0.001:
            raise AssertionError("Franka IK missed a target by over 1 mm.")
        if self.sim_time < 11:
            return
        lifted = [r for r in self.history if 4.5 <= r["time_s"] <= 6.5]
        if min(r["plug_z_m"] for r in lifted) < self.pickup[2] + 0.07:
            raise AssertionError("Plug was not lifted by the gripper.")
        seated = [r for r in self.history if r["time_s"] >= 10.5]
        if not all(r["seated"] for r in seated):
            raise AssertionError("USB-C plug did not remain seated.")
        carrying = [r for r in self.history if 3.5 <= r["time_s"]]
        if not all(min(r["pad_contacts"]) > 0 for r in carrying):
            raise AssertionError("A finger lost contact during transport/insertion.")
        if max(r["max_socket_penetration_m"] for r in self.history) > 0.001:
            raise AssertionError("Socket contact penetration exceeded 1 mm.")

    def save_report(self):
        if self.video:
            self.video.close()
        if not self.args.report:
            return
        path = Path(self.args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "settings": vars(self.args),
                    "history": self.history,
                    "asset": self.config.data,
                    "render_source_recording": self.args.recording,
                    "robot": "Bundled Franka FR3 with IK, measured plug-pose Cartesian feedback and two colliding URDF rubber pads",
                    "grasp": "Frictional contact only; dynamic plug, no weld, snapping or plug servo",
                    "approximations": [
                        "Robot arm motion is kinematic; contact reactions do not drive its joints.",
                        "Arm visual meshes are not colliders; rubber finger pads, plug, cable, support and socket collide.",
                        "Original approximate cable/connector dimensions and material parameters; no insertion-force calibration.",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        np.savez_compressed(path.with_suffix(".npz"), poses=self.recorded, times=[r["time_s"] for r in self.history])

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=720)
        parser.add_argument("--segments", type=int, default=24)
        parser.add_argument("--substeps", type=int, default=48)
        parser.add_argument("--iterations", type=int, default=32)
        parser.add_argument("--finger-position", type=float, default=0.00535)
        parser.add_argument("--settle-seconds", type=float, default=1.0)
        parser.add_argument("--camera", choices=("auto", "wide", "close"), default="auto")
        parser.add_argument("--no-graph", action="store_true")
        parser.add_argument("--report")
        parser.add_argument("--recording", help="Render unchanged poses from a previously verified JSON/NPZ recording.")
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
