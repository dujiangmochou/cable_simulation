# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Insert a dynamic cable into any of eight ports of the SW-008 CAD assembly."""

import json
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont

import newton.examples
from cable_sim import _connector_control as kernels
from cable_sim._data_cable_geometry import rotate
from cable_sim._ethernet_switch import EthernetSwitch
from cable_sim.connectors import ConnectorLibrary
from cable_sim.examples.cable.example_connector_socket import Example as SocketExample


class Example(SocketExample):
    def __init__(self, viewer, args):
        if not 1 <= args.port <= 8:
            raise ValueError("Port must be between 1 and 8.")
        self.switch = EthernetSwitch(args.switch_assets, library=ConnectorLibrary.load(args.library))
        super().__init__(viewer, args)
        self.switch_buffers = None
        self.switch_visible = None
        self.render_frame = 0
        direction = -1 if args.port <= 4 else 1
        eye = (-0.14 * direction, 0.20 * direction, 0.18)
        if args.camera == "cable":
            eye = (-0.25 * direction, 0.48 * direction, 0.35)
        viewer.set_camera(pos=wp.vec3(eye))
        if hasattr(viewer, "camera"):
            viewer.camera.fov, viewer.camera.near = 38, 0.0005
            viewer.camera.look_at((0, 0, 0.016))
        if hasattr(viewer, "renderer"):
            viewer.renderer.exposure = 1.3

    def _create_socket(self, args):
        return self.switch.sockets[args.port - 1]

    def _socket_assets(self):
        return self.switch.sockets

    def _fixture_assets(self):
        return [self.switch]

    def _substep(self):
        super()._substep()
        a, c, m = self.asset, self.asset.contacts, self.model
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
                self.switch.body,
            ],
            outputs=[self.contact_metrics],
            device=m.device,
        )

    def _labels(self):
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 64)
        except OSError:
            font = ImageFont.load_default()
        image = Image.new("RGB", (1024, 512), (34, 45, 49))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 1024, 18), fill=(111, 172, 45))
        draw.text((512, 122), "ETHERNET SWITCH", font=font, fill=(231, 236, 239), anchor="mm")
        draw.text((512, 256), "SW-008", font=font, fill=(142, 200, 70), anchor="mm")
        draw.text((512, 390), "8 PORT 10/100", font=font, fill=(231, 236, 239), anchor="mm")
        points = np.array(
            [[-0.032, -0.020, 0.02735], [0.032, -0.020, 0.02735], [0.032, 0.020, 0.02735], [-0.032, 0.020, 0.02735]]
        )
        yield "case_label", points, np.asarray(image)
        for i, socket in enumerate(self.switch.sockets):
            image = Image.new("RGB", (128, 128), (35, 43, 48))
            ImageDraw.Draw(image).text((64, 64), str(i + 1), font=font, fill=(225, 231, 236), anchor="mm")
            local = np.array(
                [
                    [-0.002, -0.0105, 0.00025],
                    [0.002, -0.0105, 0.00025],
                    [0.002, -0.0075, 0.00025],
                    [-0.002, -0.0075, 0.00025],
                ]
            )
            yield f"port_number_{i + 1}", socket.pose[:3] + rotate(socket.pose[3:], local), np.asarray(image)

    def _render_fixtures(self):
        if self.renderer is None:
            return
        visible = not self.viewer.show_collision
        if self.switch_buffers is None:
            self.switch_buffers = []
            for name, local_points, t, local_normals, material in self.switch.render_parts:
                p = self.switch.pose[:3] + rotate(self.switch.pose[3:], local_points)
                n = rotate(self.switch.pose[3:], local_normals)
                self.switch_buffers.append(
                    (
                        name,
                        wp.array(p, dtype=wp.vec3, device="cpu"),
                        wp.array(t.reshape(-1), dtype=int, device="cpu"),
                        wp.array(n, dtype=wp.vec3, device="cpu"),
                        material,
                        None,
                    )
                )
            triangles = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
            for name, p, texture in self._labels():
                normal = np.cross(p[1] - p[0], p[2] - p[0])
                normal /= np.linalg.norm(normal)
                self.switch_buffers.append(
                    (
                        name,
                        wp.array(p, dtype=wp.vec3, device="cpu"),
                        wp.array(triangles, dtype=int, device="cpu"),
                        wp.array(np.tile(normal, (4, 1)), dtype=wp.vec3, device="cpu"),
                        {"color": [1, 1, 1], "roughness": 0.72, "metallic": 0},
                        texture,
                    )
                )
        if visible == self.switch_visible:
            return
        for name, p, t, n, mat, texture in self.switch_buffers:
            options = {}
            if texture is not None:
                options = {
                    "texture": texture,
                    "uvs": wp.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=wp.vec2, device="cpu"),
                }
            self.viewer.log_mesh(
                f"switch/{name}",
                p,
                t,
                normals=n,
                color=tuple(mat["color"]),
                roughness=mat["roughness"],
                metallic=mat["metallic"],
                hidden=not visible,
                **options,
            )
        self.switch_visible = visible

    def render(self):
        super().render()
        self.render_frame += 1
        if self.args.snapshot and self.render_frame == self.args.num_frames and self.renderer is not None:
            path = Path(self.args.snapshot)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(self.viewer.get_frame().numpy()).save(path)

    def gui(self, imgui):
        imgui.text(f"SW-008 | selected port {self.args.port} / 8")
        super().gui(imgui)

    def save_report(self):
        super().save_report()
        if self.args.report:
            path = Path(self.args.report)
            report = json.loads(path.read_text())
            report["switch"] = self.switch.manifest
            report["selected_port"] = self.args.port
            report["all_port_measurements"] = self.switch.measure(self.poses[-1][0])
            report["switch_case_proxy_count"] = len(self.switch.shapes)
            path.write_text(json.dumps(report, indent=2) + "\n")

    @staticmethod
    def create_parser():
        parser = SocketExample.create_parser()
        parser.set_defaults(connector="rj45")
        parser.add_argument(
            "--switch-assets", default=str(Path(__file__).resolve().parents[5] / "runs/ethernet_switch/assets")
        )
        parser.add_argument("--port", type=int, default=1)
        parser.add_argument("--snapshot")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
