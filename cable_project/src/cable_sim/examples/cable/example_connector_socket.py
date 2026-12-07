# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Insert a dynamic cable plug into a real open, colliding receptacle.

Run ``python -m cable_sim.examples connector_socket --connector schuko``.
All sockets retain their walls, contact-hole guides and rear stops. The moving
plug is dynamic and driven by bounded COM force/torque, not teleported or welded.
Use --blocked for a misaligned insertion, --manual for interactive pose sliders.
"""

import json
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton.examples
from cable_sim import _connector_control as kernels
from cable_sim._data_cable_geometry import rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.connectors import ConnectorLibrary, SocketAsset, SocketState
from cable_sim.data_cable import CableAsset, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        self.library = ConnectorLibrary.load(args.library)
        spec = self.library.connector(args.connector)
        self.socket = self._create_socket(args)
        self.socket.resistance["scale"] = args.resistance_scale
        for key in ("insert_force_N", "withdraw_force_N", "breakaway_force_N"):
            value = getattr(args, key.lower())
            if value is not None:
                self.socket.resistance[key] = value
        presets = {
            "usb_c": "usb_cc_60w_pvc_1m_white",
            "usb_a": "usb_ac_usb2_1m_white",
            "usb_b": "usb_ab_printer_1m_black",
            "hdmi": "hdmi_18gbps_1m_black",
            "displayport": "dp12_1m_black",
            "rj45": "cat6_utp_1m_blue",
            "audio_trs": "audio_trs35_1m_white",
            "dc_barrel": "usb_a_dc5521_1m_black",
            "xlr": "xlr_mf_1m_black",
            "schuko": "schuko_c13_1m_black",
            "europlug": "europlug_c7_1m_black",
        }
        self.config = CableLibrary().load(presets[args.connector])
        self.config.data["connector_library"].update(self.library.data["connectors"])
        self.config.data["ends"][0] = {"type": args.connector}
        self.config.data["cable"]["segments"] = args.segments
        self.config.data["simulation"].update(substeps=args.substeps, iterations=args.iterations)
        self.config.validate()
        self.start_z = -spec["mating"]["tip_z_m"] + 0.016
        self.seat_z = spec["mating"]["seat_origin_z_m"]
        self.offset_x = args.offset_mm * 0.001
        if args.blocked and not args.offset_mm:
            self.offset_x = spec["mating"]["width_m"] * 0.7
        n = args.segments
        u = np.linspace(0, 1, n + 1)
        p = np.column_stack((0.10 * (1 - np.cos(np.pi * u)), 0.04 * np.sin(np.pi * u) ** 2, 0.45 * u))
        p[:2, :2] = 0
        p *= self.config.data["cable"]["length_m"] / np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        p += np.array([self.offset_x, 0, self.start_z + spec["mount"]["position_m"][2]])
        p = self.socket.pose[:3] + rotate(self.socket.pose[3:], p)
        self.asset = CableAsset(
            self.config, p, sockets=self._socket_assets(), fixtures=self._fixture_assets(), device=args.device
        )
        self.model, self.solver = self.asset.model, self.asset.solver
        self.surface = CableSurface(self.asset)
        viewer.set_model(self.model)
        viewer.show_collision = args.collision_proxies
        self.renderer = (
            None
            if args.viewer == "null"
            else CableRenderer(viewer, self.asset, self.surface, show_proxies=args.collision_proxies)
        )
        span = max(spec["mating"]["width_m"], spec["mating"]["height_m"])
        distance = max(0.085, span * 4)
        elevation = 1.0 if span > 0.03 else 0.78
        eye = (-0.65 * distance, -distance, 0.085 + elevation * distance)
        target = (0, 0, 0.100)
        if args.camera == "cable":
            eye, target = (-0.18, -0.26, 0.24), (0, 0, 0.105)
        viewer.set_camera(pos=wp.vec3(eye), pitch=-25, yaw=60)
        if hasattr(viewer, "camera"):
            viewer.camera.fov = 38
            viewer.camera.near = 0.001
            viewer.camera.look_at(target)
        self.counter = wp.zeros(1, dtype=int, device=self.model.device)
        self.controls = wp.array(
            [0, self.offset_x, 0, 0, 0 if args.manual else 1], dtype=float, device=self.model.device
        )
        self.drive = wp.zeros(1, dtype=wp.spatial_vector, device=self.model.device)
        self.target = wp.zeros(1, dtype=wp.transform, device=self.model.device)
        self.contact_metrics = wp.zeros(2, dtype=float, device=self.model.device)
        self.frame_dt, self.dt = 1 / 60, 1 / (60 * args.substeps)
        self.sim_time = 0.0
        self.history, self.poses = [], []
        self.graph = None
        self.manual_fraction = 0.0
        self.manual_offset_y = 0.0
        self.manual_roll = 0.0
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        if args.video and args.viewer != "gl":
            raise ValueError("Video export requires --viewer gl (optionally --headless).")
        self._capture()
        self._settle()
        self._record()

    def _create_socket(self, args):
        return SocketAsset(args.connector, library=self.library, pose=[0, 0, 0.085, 0, 0, 0, 1])

    def _socket_assets(self):
        return [self.socket]

    def _fixture_assets(self):
        return []

    def _render_fixtures(self):
        pass

    def _substep(self):
        a, m = self.asset, self.model
        wp.launch(
            kernels.control,
            m.body_count,
            inputs=[
                self.counter,
                self.dt,
                self.controls,
                self.start_z,
                self.seat_z,
                wp.transform(wp.vec3(self.socket.pose[:3]), wp.quat(self.socket.pose[3:])),
                a.state.body_q,
                a.state.body_qd,
                m.body_mass,
                m.body_inertia,
                m.body_com,
                self.config.data["simulation"]["linear_drag_per_s"],
                self.config.data["simulation"]["angular_drag_per_s"],
            ],
            outputs=[a.state.body_f, self.drive, self.target],
            device=m.device,
        )
        self.viewer.apply_forces(a.state)
        a.step(self.dt)
        c = a.contacts
        wp.launch(
            kernels.audit_contacts,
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
                m.shape_body,
                a.state.body_q,
                self.socket.body,
            ],
            outputs=[self.contact_metrics],
            device=m.device,
        )
        wp.launch(kernels.advance, 1, inputs=[self.counter], device=m.device)

    def _capture(self):
        if self.args.no_graph or not self.model.device.is_cuda:
            return
        initial = self.model.state()
        initial.assign(self.asset.state)
        self._substep()
        self.asset.state.assign(initial)
        self.asset.output.assign(initial)
        self.solver.reset(self.asset.state, flags=0)
        self.solver.reset(self.asset.output, flags=0)
        self.asset.pipeline.reset_contact_matching()
        self.counter.zero_()
        self.contact_metrics.zero_()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            self.asset.output.assign(self.asset.state)
            self.asset.state, self.asset.output = self.asset.output, self.asset.state
        self.graph = capture.graph

    def _settle(self):
        """Load the unsupported assembly under gravity while holding the plug.

        Preserve physical velocities, rest geometry and all material history.
        Only the command clock restarts for the recorded insertion sequence.
        """
        if not np.isfinite(self.args.settle_seconds) or self.args.settle_seconds < 0:
            raise ValueError("settle-seconds must be finite and nonnegative.")
        controls = self.controls.numpy().copy()
        self.controls.assign([0, self.offset_x, 0, 0, 0])
        self.contact_metrics.zero_()
        for _ in range(int(np.ceil(self.args.settle_seconds / self.dt))):
            self._substep() if self.graph is None else wp.capture_launch(self.graph)
        self.solver.check_cosserat_status()
        self.settle_max_penetration_m = float(self.contact_metrics.numpy()[0])
        self.controls.assign(controls)
        self.counter.zero_()
        self.contact_metrics.zero_()

    def step(self):
        self.contact_metrics.zero_()
        if self.args.manual:
            self.controls.assign([self.manual_fraction, self.offset_x, self.manual_offset_y, self.manual_roll, 0])
        for _ in range(self.args.substeps):
            if self.graph is None:
                self._substep()
            else:
                wp.capture_launch(self.graph)
        if self.graph is not None:
            self.solver.check_cosserat_status()
        self.sim_time += self.frame_dt
        self._record()
        if (len(self.history) - 1) % 60 == 0:
            row = self.history[-1]
            print(
                f"t={self.sim_time:.1f}s depth={row['insertion_depth_m'] * 1000:.2f}mm "
                f"seat_error={row['seat_error_m'] * 1000:.2f}mm contacts={row['socket_contacts']}",
                flush=True,
            )

    def _record(self):
        poses = self.asset.state.body_q.numpy()
        velocity = self.asset.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise ValueError("Nonfinite connector state.")
        row = self.socket.measure(poses[0])
        count = int(self.asset.contacts.rigid_contact_count.numpy()[0])
        contacts = self.asset.contacts
        ids = set(self.socket.shapes)
        a, b = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count]
        row.update(
            time_s=self.sim_time,
            socket_contacts=sum(int(x in ids or y in ids) for x, y in zip(a, b, strict=True)),
            drive_wrench_N_Nm=self.drive.numpy()[0].tolist(),
            resistance_state=SocketState(int(self.socket.resistance_states.numpy()[0])).name.lower(),
            resistance_force_N=float(self.socket.resistance_forces.numpy()[0]),
            max_contact_penetration_m=float(self.contact_metrics.numpy()[0]),
        )
        self.history.append(row)
        self.poses.append(poses)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.asset.state)
        if self.renderer is not None:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(self.poses[-1])
        if self.args.debug_frames:
            points = self.socket.pose[:3] + rotate(self.socket.pose[3:], np.array([[0, 0, 0], [0, 0, 0.04]]))
            self.viewer.log_lines(
                "socket_axis",
                wp.array(points[:1], dtype=wp.vec3, device=self.model.device),
                wp.array(points[1:], dtype=wp.vec3, device=self.model.device),
                colors=(0.2, 0.8, 0.3),
                width=0.001,
            )
        self._render_fixtures()
        self.viewer.end_frame()
        if self.video:
            frame = self.viewer.get_frame().numpy()
            self.video.write(frame)
            if len(self.history) in (2, 61, 121, 133, 181, 241):
                Image.fromarray(frame).save(
                    Path(self.args.video).with_name(f"{Path(self.args.video).stem}_{len(self.history) - 1:04d}.png")
                )

    def gui(self, imgui):
        imgui.text(f"Connector: {self.args.connector}")
        changed, manual = imgui.checkbox("Manual insertion", self.args.manual)
        if changed:
            self.args.manual = manual
            self.controls.assign(
                [self.manual_fraction, self.offset_x, self.manual_offset_y, self.manual_roll, 0 if manual else 1]
            )
        if self.args.manual:
            _, self.manual_fraction = imgui.slider_float("Insertion", self.manual_fraction, 0.0, 1.0)
            _, x = imgui.slider_float("Offset X [mm]", self.offset_x * 1000, -30.0, 30.0)
            _, y = imgui.slider_float("Offset Y [mm]", self.manual_offset_y * 1000, -30.0, 30.0)
            _, roll = imgui.slider_float("Roll [deg]", np.degrees(self.manual_roll), -180.0, 180.0)
            self.offset_x, self.manual_offset_y, self.manual_roll = x * 0.001, y * 0.001, float(np.radians(roll))
        if imgui.button("Release plug"):
            self.controls.assign([0, 0, 0, 0, -1])
            self.args.manual = False
        row = self.history[-1]
        imgui.text(f"Depth {row['insertion_depth_m'] * 1000:.2f} mm")
        imgui.text(f"Seated: {row['seated']} | contacts: {row['socket_contacts']}")
        imgui.text(f"Resistance: {row['resistance_state']} | {row['resistance_force_N']:.2f} N")

    def test_final(self):
        maximum = max(r["max_contact_penetration_m"] for r in self.history)
        if max(self.settle_max_penetration_m, maximum) > 0.001:
            raise AssertionError("Socket contact witness penetration exceeded 1 mm.")
        if self.sim_time < 2.0:
            return
        held = [r for r in self.history if 1.8 <= r["time_s"] <= 2.2]
        if not held:
            raise AssertionError("Missing insertion hold interval.")
        if self.args.blocked:
            if any(r["seated"] for r in held) or min(r["seat_error_m"] for r in held) < 0.002:
                raise AssertionError("Misaligned plug passed through the socket wall.")
            if max(r["socket_contacts"] for r in held) == 0:
                raise AssertionError("Blocked insertion did not produce socket contact.")
        elif not self.args.manual and not any(r["seated"] for r in held):
            raise AssertionError(f"Plug did not seat: {min(abs(r['seat_error_m']) for r in held) * 1000:.3f} mm error.")
        if not self.args.blocked and not self.args.manual and self.socket.resistance["scale"] > 0:
            if not all(r["resistance_state"] == "seated" for r in held):
                raise AssertionError("Connector resistance did not remain in the seated state during the hold.")
        if self.sim_time >= 3.9 and not self.args.blocked and not self.args.manual:
            if self.history[-1]["insertion_depth_m"] > 0.001:
                raise AssertionError("Plug did not withdraw.")
            if self.socket.resistance["scale"] > 0:
                states = {r["resistance_state"] for r in self.history}
                if states != {"free", "inserting", "seated", "withdrawing"}:
                    raise AssertionError(f"Incomplete connector resistance cycle: {states}.")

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
                    "connector": self.args.connector,
                    "blocked": self.args.blocked,
                    "asset": self.config.data,
                    "mating": self.socket.mating,
                    "resistance": self.socket.resistance,
                    "settings": vars(self.args),
                    "history": self.history,
                    "socket_proxy_count": len(self.socket.shapes),
                    "model_body_count": self.model.body_count,
                    "cuda_graph": self.graph is not None,
                    "settling_max_contact_penetration_m": self.settle_max_penetration_m,
                    "approximations": [
                        "Original estimated geometry and mass; clearances are simulation choices.",
                        "Dynamic bounded COM servo, no snapping, welding or electrical simulation.",
                        "Four-state axial resistance with adjustable force limits; force presets are task estimates.",
                        "Rigid polygonal contact holes; no flexible latch, contact spring, product force calibration or CCD.",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        np.savez_compressed(path.with_suffix(".npz"), poses=self.poses, times=[r["time_s"] for r in self.history])
        print(f"Saved {path}", flush=True)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=240)
        parser.add_argument("--connector", choices=ConnectorLibrary.load().socket_names, default="usb_c")
        parser.add_argument("--library")
        parser.add_argument("--segments", type=int, default=24)
        parser.add_argument("--substeps", type=int, default=48)
        parser.add_argument("--iterations", type=int, default=32)
        parser.add_argument("--settle-seconds", type=float, default=1.5)
        parser.add_argument("--offset-mm", type=float, default=0)
        parser.add_argument("--blocked", action="store_true")
        parser.add_argument("--resistance-scale", type=float, default=1.0)
        parser.add_argument("--insert-force-n", type=float)
        parser.add_argument("--withdraw-force-n", type=float)
        parser.add_argument("--breakaway-force-n", type=float)
        parser.add_argument("--manual", action="store_true")
        parser.add_argument("--collision-proxies", action="store_true")
        parser.add_argument("--debug-frames", action="store_true")
        parser.add_argument("--camera", choices=("socket", "cable"), default="socket")
        parser.add_argument("--no-graph", action="store_true")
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
