# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable template catalog in the Newton GL viewer; edit, save and replay."""

import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import box_mesh, normals, rotate
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAssetConfig, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._showcase_controls import ShowcaseControls
from cable_sim.examples.cable._showcase_dynamics import ShowcaseDynamics


def coil_points(config, *, center=(0, 0, 0.06)):
    """Construct a loaded display spiral, never a stress-free reference shape."""
    c = config.data["cable"]
    n = c["segments"]
    length = c["length_m"]
    t = np.linspace(0, max(0.25, (length - 0.187) / 0.125), 4001)
    radius = np.linspace(0.09, 0.16, len(t))
    spiral = np.column_stack((radius * np.cos(t), radius * np.sin(t) + 0.03, np.zeros(len(t))))
    # Put the first plug in the empty centre and the second outside the coil.
    # Large power plugs otherwise intersect a neighbouring turn on activation.
    head = np.column_stack((np.linspace(0, 0.06, 101), np.zeros((101, 2))))
    angle = np.linspace(-np.pi / 2, 0, 101)[1:]
    arc = np.column_stack((0.06 + 0.03 * np.cos(angle), 0.03 + 0.03 * np.sin(angle), np.zeros(len(angle))))
    tangent = spiral[-1] - spiral[-2]
    tangent /= np.linalg.norm(tangent)
    tail = spiral[-1] + np.linspace(0, 0.08, 101)[1:, None] * tangent
    dense = np.vstack((head, arc, spiral[1:], tail))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    samples = np.linspace(0, s[-1], n + 1)
    points = np.column_stack([np.interp(samples, s, dense[:, axis]) for axis in range(3)])
    # Uniform arclength samples have unequal chord lengths on a spiral. The
    # reference rod has equal cell lengths; a global rescale alone preloads EA.
    edges = np.diff(points, axis=0)
    edges *= (length / n) / np.linalg.norm(edges, axis=1)[:, None]
    points = np.vstack((points[0], points[0] + np.cumsum(edges, axis=0)))
    points[:, :2] -= (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
    return points + center


class Example(ShowcaseControls):
    drag_buttons = (1, 4)

    def __init__(self, viewer, args):
        if args.copies < 1 or args.segments < 0:
            raise ValueError("Require positive --copies and nonnegative --segments.")
        self.viewer, self.args = viewer, args
        self.library = CableLibrary(getattr(args, "catalog", None))
        if args.asset and args.asset not in self.library.names:
            raise ValueError(f"Unknown cable asset {args.asset!r} in {self.library.directory}.")
        self.time = 0.0
        self.frame = 0
        self.selected = self.library.names.index(args.asset) if args.asset else 0
        self.save_path = str(Path(args.output) / "custom_cable.json")
        self.message = ""
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        self.replay = None
        self.replay_report = None
        if args.recording:
            self.replay_report = json.loads(Path(args.recording).read_text())
            self.replay = np.load(Path(args.recording).with_suffix(".npz"), allow_pickle=False)["poses"]
        self._editor(self.library.load(self.library.names[self.selected]))
        self._build()
        self._init_interaction()
        if hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(self._draw_controls, position="panel")

    def _editor(self, config):
        c = config.data["cable"]
        r = c["section_rigidities"]
        self.edit_length = c["length_m"]
        self.edit_diameter = 2 * c["radius_m"]
        self.edit_color = c["surface"]["color"].copy()
        self.edit_ea = r["stretch_N"]
        self.edit_ga = r["shear_N"]
        self.edit_ei = r["bend_Nm2"]
        self.edit_gj = r["twist_Nm2"]
        self.edit_ends = [config.data["ends"][i]["type"] for i in (0, 1)]

    def _build(self, override=None):
        self._release_mouse()
        self.items = []
        self.labels = []
        self.metadata = []
        self.uploaded = False
        self.viewer.set_model(newton.ModelBuilder().finalize(device=self.args.device))
        self.viewer.show_collision = False
        if hasattr(self.viewer, "renderer"):
            self.viewer.renderer.exposure = 0.9
        if self.replay is not None:
            configs = [CableAssetConfig(self.replay_report["config"])]
        elif override is not None:
            configs = [override for _ in range(self.args.copies)]
        elif self.args.asset_config:
            configs = [CableAssetConfig.load(self.args.asset_config) for _ in range(self.args.copies)]
        elif self.args.asset or self.args.single:
            configs = [self.library.load(self.library.names[self.selected]) for _ in range(self.args.copies)]
        else:
            names = self.library.names
            if self.args.equipment:
                self.equipment_scene = json.loads((self.library.directory / "scenes/photo_desktop.json").read_text())
                names = self.equipment_scene["cable_ids"]
            configs = [self.library.load(name) for name in names]
        for i, config in enumerate(configs):
            if self.replay is None and self.args.segments:
                cells = max(self.args.segments, int(np.ceil(config.data["cable"]["length_m"] * 24)))
                config.data["cable"]["segments"] = cells
                record = config.data["provenance"]["parameters"]["cable.segments"]
                record.update(
                    value=cells,
                    status="simulation_estimate",
                    confidence="high",
                    basis="Interactive resolution override, at least 24 cells/m; product dimensions and mechanics retained.",
                )
            columns = min(4, len(configs))
            rows = (len(configs) + columns - 1) // columns
            center = np.array([(i % columns - (columns - 1) / 2) * 0.57, ((rows - 1) / 2 - i // columns) * 0.57, 0.065])
            if self.replay is not None:
                case = self.replay_report["case"]
                length = config.data["cable"]["length_m"]
                origin = (-length / 2, 0, length + 0.2 if case == "hanging" else 0.4)
                origin = self.replay_report.get("reference_origin_m", origin)
                asset = self.library.create(
                    config,
                    origin=origin,
                    ground=case == "drop",
                    gravity=-9.81 if case in ("drop", "hanging") else 0,
                    modes=["dynamic", "dynamic"] if case == "drop" else ["kinematic", "dynamic"],
                    device=self.args.device,
                )
                poses = self.replay[0].copy()
                asset.state.body_q.assign(poses)
            else:
                asset = self.library.create(
                    config, origin=center, initial_points=coil_points(config, center=center), device=self.args.device
                )
                poses = asset.state.body_q.numpy().copy()
                self._place_on_table(asset, poses)
            renderer = (
                None
                if self.args.viewer == "null"
                else CableRenderer(self.viewer, asset, CableSurface(asset), prefix=f"products/{i}", render_table=False)
            )
            self.items.append((asset, renderer, poses))
            self.labels.append((center, config))
            self.metadata.append(
                {
                    "id": config.data["id"],
                    "length_m": config.data["cable"]["length_m"],
                    "mass_kg": float(asset.model.body_mass.numpy().sum()),
                    "config": config.data,
                }
            )
        if self.replay is None:
            self.scene = ShowcaseDynamics(
                self.viewer,
                self.items,
                substeps=self.args.substeps,
                iterations=self.args.iterations,
                interaction="responsive",
            )
            self.model = self.scene.model
            if self.args.release_first:
                self.scene.wake(0)
        else:
            self.scene = None
            self.model = self.items[0][0].model
            self.viewer.set_model(self.model)
        self.viewer.show_collision = False
        if hasattr(self.viewer, "camera"):
            if self.replay is not None:
                xyz = self.replay[:, :, :3].reshape(-1, 3)
                lo, hi = xyz.min(axis=0), xyz.max(axis=0)
                target = (lo + hi) / 2
                size = max(hi - lo) + 0.15
                self.viewer.set_camera(pos=wp.vec3(target + np.array([0.1, -size * 1.65, size * 0.6])))
                self.viewer.camera.fov = 40
                self.viewer.camera.look_at(target)
            elif self.args.detail:
                q = self.items[0][2]
                center = q[0, :3]
                self.viewer.set_camera(pos=wp.vec3(center + np.array([0.07, -0.12, 0.085])))
                self.viewer.camera.fov = 30
                self.viewer.camera.look_at(center)
            else:
                size = 1.85 if len(configs) > 1 else 0.54
                self.viewer.set_camera(pos=wp.vec3(0, -size * 0.45, size))
                self.viewer.camera.fov = 52
                self.viewer.camera.look_at((0, 0, 0))
            self.viewer.camera.near = 0.001
        self.dirty = set(range(len(self.items)))
        self.selected_instance = 0
        if self.replay is None:
            self._select_instance(0)

    @staticmethod
    def _place_on_table(asset, poses):
        rod = poses[asset.rod_bodies]
        tangent = rotate(rod[:, 3:], [0, 0, 1])
        lower = (rod[:, 2] - np.abs(tangent[:, 2]) * asset.lengths / 2 - asset.radii).min()
        for end, spec in enumerate(asset.specs):
            for proxy in spec["collision"]:
                samples, radii = proxy_samples(proxy)
                lower = min(lower, (poses[end, 2] + rotate(poses[end, 3:], samples)[:, 2] - radii).min())
        poses[:, 2] += 0.001 - lower
        for state in (asset.state, asset.output):
            state.body_q.assign(poses)

    def _select_instance(self, index):
        self.selected_instance = index
        self.active_config = self.items[index][0].config
        base_id = self.active_config.data.get("variant", {}).get("base_id", self.active_config.data["id"])
        if base_id in self.library.names:
            self.selected = self.library.names.index(base_id)
        if "variant" in self.active_config.data:
            self.custom = self.active_config
        elif hasattr(self, "custom"):
            del self.custom
        self._editor(self.active_config)
        self.message = f"Selected instance {index + 1}: {self.active_config.data['product']['name']}"

    def step(self):
        self.frame += 1
        self.time = self.frame / 60
        if self.replay is not None:
            index = min(self.frame - 1, len(self.replay) - 1)
            self.items[0][2][:] = self.replay[index]
            self.items[0][0].state.body_q.assign(self.replay[index])
            self.dirty = {0}
        else:
            self.dirty.update(self.scene.step())

    def render(self):
        self.viewer.begin_frame(self.time)
        self.viewer.log_state(self.items[0][0].state if self.scene is None else self.scene.state)
        if self.args.viewer != "null":
            for i in self.dirty:
                _, renderer, poses = self.items[i]
                renderer.render(poses)
            if not self.uploaded:
                renderer = self.items[0][1]
                p, t = box_mesh((1.25, 0.64, 0.018))
                p[:, 2] -= 0.019
                renderer._mesh("catalog/table", p, t, normals(p, t), {"color": [0.68, 0.70, 0.73], "roughness": 0.9})
                if self.replay is None and not self.args.detail:
                    self._draw_labels()
                if self.args.equipment:
                    self._equipment()
                self.uploaded = True
        self.dirty.clear()
        self.viewer.end_frame()
        if self.args.viewer != "null" and (self.video or self.frame == 1):
            from PIL import Image  # noqa: PLC0415

            frame = self.viewer.get_frame().numpy()
            if self.replay_report is not None:
                from PIL import ImageDraw, ImageFont  # noqa: PLC0415

                labeled = Image.fromarray(frame)
                draw = ImageDraw.Draw(labeled)
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25)
                draw.rectangle((0, 0, frame.shape[1], 76), fill=(28, 34, 43))
                draw.text(
                    (24, 10),
                    f"{self.replay_report['asset_id']} | {self.replay_report['case']}",
                    font=font,
                    fill="white",
                )
                draw.text(
                    (24, 42),
                    "Raw VBD poses | qualitative mechanics | physical calibration pending",
                    font=font,
                    fill=(190, 201, 216),
                )
                frame = np.asarray(labeled)
            if self.video:
                self.video.write(frame)
            if self.frame == 1:
                directory = Path(self.args.output)
                directory.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(directory / "overview.png")
                if (
                    self.replay is None
                    and len(self.items) == 1
                    and not self.args.detail
                    and not hasattr(self, "custom")
                    and not self.args.asset_config
                    and self.args.save_preview
                ):
                    preview = self.library.directory / f"previews/{self.metadata[0]['id']}.png"
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame).save(preview)
            if self.video and self.frame in (30, 60, 90, 120):
                Image.fromarray(frame).save(Path(self.args.output) / f"frame_{self.frame:04d}.png")

    def _draw_labels(self):
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font = ImageFont.truetype(font_path, 22)
        small = ImageFont.truetype(font_path, 17)
        for i, (center, config) in enumerate(self.labels):
            c = config.data["cable"]
            product = config.data["product"]
            instance_mass = c["length_m"] * c["linear_density_kg_m"] + sum(
                config.connector(end)["mass_kg"] for end in (0, 1)
            )
            image = Image.new("RGB", (700, 116), (230, 233, 237))
            draw = ImageDraw.Draw(image)
            draw.text((350, 21), f"{product['brand']} {product['model']}", font=font, anchor="mm", fill=(25, 35, 47))
            draw.text(
                (350, 51),
                f"{c['length_m']:g} m   OD {c['radius_m'] * 2000:g} mm   {instance_mass * 1000:g} g",
                font=small,
                anchor="mm",
                fill=(25, 35, 47),
            )
            draw.text(
                (350, 80),
                "Dimensions / mass: see sources   |   Mechanics: estimated",
                font=small,
                anchor="mm",
                fill=(90, 62, 35),
            )
            x, y = center[:2] + np.array([0, -0.225])
            w, h = 0.255, 0.043
            p = np.array([[x - w, y - h, 0.001], [x + w, y - h, 0.001], [x + w, y + h, 0.001], [x - w, y + h, 0.001]])
            self.viewer.log_mesh(
                f"product_label/{i}",
                wp.array(p, dtype=wp.vec3),
                wp.array([0, 1, 2, 0, 2, 3], dtype=int),
                normals=wp.array([[0, 0, 1]] * 4, dtype=wp.vec3),
                uvs=wp.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=wp.vec2),
                texture=np.asarray(image),
                color=(1, 1, 1),
                roughness=1.0,
            )

    def _equipment(self):
        from cable_sim.connectors import SocketAsset  # noqa: PLC0415

        renderer = self.items[0][1]
        scene = json.loads((self.library.directory / "scenes/photo_desktop.json").read_text())
        for device in scene["devices"]:
            p, t = box_mesh(device["half_extents_m"])
            p += device["center_m"]
            renderer._mesh(
                f"equipment/{device['id']}", p, t, normals(p, t), {"color": device["color"], "roughness": 0.72}
            )
        for i in range(3):
            socket = SocketAsset("schuko")
            for name, p, t, mat in socket.parts:
                renderer._mesh(
                    f"equipment/socket_{i}/{name}", p + np.array([0.56 + 0.15 * i, 0.30, 0.078]), t, normals(p, t), mat
                )
        p, t = box_mesh([0.023, 0.018, 0.004])
        p += [0.94, 0.30, 0.08]
        renderer._mesh("equipment/switch", p, t, normals(p, t), {"color": [0.03, 0.55, 0.18], "roughness": 0.35})

    def _draw_controls(self, ui):
        ui.text("Drag plug/jacket: left or right")
        ui.text("R: reset | Space: pause")
        ui.text("Middle: orbit | Wheel: zoom")
        ui.text("Shift+middle: pan | H: hide UI")
        changed, index = ui.combo("Cable template", self.selected, list(self.library.names))
        if changed:
            self.selected = index
            self._editor(self.library.load(self.library.names[index]))
            if hasattr(self, "custom"):
                del self.custom
            self._build(self.library.load(self.library.names[index]))
        config = self.items[self.selected_instance][0].config
        p = config.data["product"]
        ui.text(f"{p['brand']} {p['model']}")
        ui.text("Mechanics: qualitative estimate")
        if self.scene is not None:
            ui.text(f"Active cables: {int(self.scene.awake.sum())} / {len(self.items)}")
            if ui.button("Release selected"):
                self.scene.wake(self.selected_instance)
            if ui.button("Release / simulate all"):
                for i in range(len(self.items)):
                    self.scene.wake(i)
            if ui.button("Reset instances"):
                self.reset_instances()
            if ui.button("Show entire catalog"):
                self.args.asset = None
                self.args.asset_config = None
                self.args.single = False
                self._build()
        if ui.collapsing_header("Edit parameters"):
            self._draw_editor(ui, config)
        ui.text(self.message)
        if ui.collapsing_header("Parameter sources"):
            for path, record in config.data["provenance"]["parameters"].items():
                if path.startswith("cable.") and any(
                    x in path for x in ("length_m", "radius_m", "linear_density", "rigidities")
                ):
                    ui.text(f"{path}: {record['value']} [{record['unit']}] / {record['status']}")
            ui.text(p["sources"]["manufacturer_sheet"]["url"])

    def _draw_editor(self, ui, config):
        for title, attribute in [
            ("Length [m]", "edit_length"),
            ("Outer diameter [m]", "edit_diameter"),
            ("EA [N]", "edit_ea"),
            ("GA [N]", "edit_ga"),
            ("EI [N m^2]", "edit_ei"),
            ("GJ [N m^2]", "edit_gj"),
        ]:
            _, value = ui.input_float(title, float(getattr(self, attribute)), format="%.6g")
            setattr(self, attribute, value)
        _, self.edit_color = ui.color_edit3("Jacket RGB", self.edit_color)
        self.edit_color = list(self.edit_color)
        types = list(config.data["connector_library"])
        for end in (0, 1):
            _, index = ui.combo(f"End {end}", types.index(self.edit_ends[end]), types)
            self.edit_ends[end] = types[index]
        _, self.save_path = ui.input_text("Configuration file", self.save_path)
        if ui.button("Apply custom variant"):
            try:
                r = "cable.section_rigidities."
                changes = {
                    "cable.length_m": self.edit_length,
                    "cable.radius_m": self.edit_diameter / 2,
                    "cable.surface.color": self.edit_color,
                    r + "stretch_N": self.edit_ea,
                    r + "shear_N": self.edit_ga,
                    r + "shear_axes_N": [self.edit_ga] * 2,
                    r + "bend_Nm2": self.edit_ei,
                    r + "bend_axes_Nm2": [self.edit_ei] * 2,
                    r + "twist_Nm2": self.edit_gj,
                    "ends.0.type": self.edit_ends[0],
                    "ends.1.type": self.edit_ends[1],
                }
                # Only changed fields count as explicit overrides; diameter-only
                # edits must retain the library's documented similarity scaling.
                base = self.library.load(self.library.names[self.selected]).data
                actual = {}
                for path, value in changes.items():
                    current = base
                    for key in path.split("."):
                        current = current[int(key)] if isinstance(current, list) else current[key]
                    if current != value:
                        actual[path] = value
                self.custom = self.library.variant(
                    self.library.names[self.selected], actual, variant_id="custom_" + self.library.names[self.selected]
                )
                self._editor(self.custom)
                self._build(self.custom)
                self.message = "Applied; see variant.deviations for changed specifications."
            except (ValueError, KeyError) as error:
                self.message = str(error)
        if ui.button("Save configuration"):
            try:
                self.library.save(getattr(self, "custom", config), self.save_path)
                self.message = "Saved " + self.save_path
            except (ValueError, OSError) as error:
                self.message = str(error)
        if ui.button("Reload configuration"):
            try:
                self.custom = CableAssetConfig.load(self.save_path)
                self._editor(self.custom)
                self._build(self.custom)
                self.message = "Reloaded standalone variant"
            except (ValueError, OSError, KeyError) as error:
                self.message = str(error)

    def test_final(self):
        for asset, _, poses in self.items:
            if not np.isfinite(poses).all():
                raise AssertionError("Nonfinite product instance")
            expected = asset.config.data["cable"]["length_m"] * asset.config.data["cable"]["linear_density_kg_m"] + sum(
                asset.config.connector(i)["mass_kg"] for i in (0, 1)
            )
            np.testing.assert_allclose(asset.model.body_mass.numpy().sum(), expected, rtol=1e-6)

    def save_report(self):
        if self.video:
            self.video.close()
        root = Path(self.args.output)
        root.mkdir(parents=True, exist_ok=True)
        (root / "catalog_report.json").write_text(
            json.dumps(
                {
                    "assets": self.metadata,
                    "display": "Loaded spiral presentation; use Release to integrate. Straight natural reference retained.",
                    "equipment": "Optional photo-inspired estimated equipment layout; no identified device CAD found in repository."
                    if self.args.equipment
                    else None,
                },
                indent=2,
            )
            + "\n"
        )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1000000, render_fps=60.0, single=True)
        parser.add_argument("--catalog", help="Directory containing catalog.json; defaults to the template catalog.")
        parser.add_argument("--asset", help="Asset ID in the selected catalog.")
        parser.add_argument("--single", action="store_true")
        parser.add_argument("--all", action="store_false", dest="single", help="Display the entire catalog.")
        parser.add_argument("--asset-config")
        parser.add_argument(
            "--save-preview", action="store_true", help="Update the selected product's bundled preview."
        )
        parser.add_argument("--release-first", action="store_true")
        parser.add_argument("--copies", type=int, default=1)
        parser.add_argument("--detail", action="store_true")
        parser.add_argument("--equipment", action="store_true")
        parser.add_argument("--recording")
        parser.add_argument(
            "--segments",
            type=int,
            default=24,
            help="Minimum interactive rod cells (at least 24/m); 0 keeps product resolution.",
        )
        parser.add_argument("--substeps", type=int, default=12)
        parser.add_argument("--iterations", type=int, default=24)
        parser.add_argument("--video")
        parser.add_argument("--ffmpeg")
        parser.add_argument("--output", default="runs/cable_templates/viewer")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
