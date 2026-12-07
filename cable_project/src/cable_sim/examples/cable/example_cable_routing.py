# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""ManipulationNet CAD bench composed with the existing product cable library.

Initial is a loose tabletop coil. Target is a separately authored loaded pose;
the demo applies a spring drag and releases it under the existing VBD solver.
Neither loading the target nor the video is an autonomous routing policy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim._data_cable_geometry import rotate
from cable_sim._routing_geometry import fixture_guide
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._routing_arms import RoutingArms
from cable_sim.examples.cable._showcase_controls import ShowcaseControls
from cable_sim.examples.cable._showcase_dynamics import drag
from cable_sim.examples.cable.example_cable_library import Example as LibraryExample
from cable_sim.examples.cable.example_cable_library import coil_points
from cable_sim.examples.cable.example_data_cable import initial_path
from cable_sim.routing import RoutingBench, RoutingLayout


@wp.kernel
def _pull(
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    body: int,
    target: wp.vec3,
    forces: wp.array[wp.spatial_vector],
):
    p = wp.transform_get_translation(poses[body])
    f = 2.0 * (target - p) - 0.06 * wp.spatial_top(velocity[body])
    length = wp.length(f)
    if length > 0.12:
        f *= 0.12 / length
    forces[body] += wp.spatial_vector(f, wp.vec3(0.0))


class Example(ShowcaseControls):
    drag_buttons = (4,)

    def __init__(self, viewer, args):
        counts = [args.segments, *[x for x in (args.substeps, args.iterations) if x is not None]]
        if min(counts) < 1 or args.settle_seconds < 0:
            raise ValueError("Require positive simulation counts and nonnegative settle time.")
        self.viewer, self.args = viewer, args
        self.layout = RoutingLayout.load(args.layout)
        if args.hold_plugs is not None:
            self.layout.data["cable"]["hold_plugs"] = args.hold_plugs
        if args.table_height is not None:
            self.layout.data["table"]["height_m"] = args.table_height
            self.layout.validate()
        self.library = CableLibrary()
        self.presets = self.layout.data["cable"]["presets"]
        self.asset_id = args.asset or self.layout.data["cable"]["default_id"]
        self.mode = args.state
        self.frame, self.time, self.message = 0, 0.0, ""
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.layout_path = str(self.output / "layout.json")
        self.show_ids = args.fixture_ids or self.layout.data["display"]["fixture_ids"]
        self.show_frames = self.layout.data["display"]["frames"]
        self.selected_fixture = 0
        self.camera_name = args.camera or self.layout.data["display"]["camera"]
        self.args.collision_proxies = args.collision_proxies or self.layout.data["display"]["collision"]
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        self.history, self.snapshots = [], []
        self._build()
        self._init_interaction()

    @property
    def model(self):
        return self.asset.model

    @property
    def state(self):
        return self.asset.state

    @property
    def state_0(self):
        return self.asset.state

    @property
    def hold_plugs(self):
        return self.layout.data["cable"].get("hold_plugs", False)

    def _build(self):
        self._release_mouse()
        self.bench = RoutingBench(self.layout)
        arm_specs = self.layout.data.get("arms", [])
        self.arms = RoutingArms(self.bench, arm_specs) if arm_specs else None
        config = self.library.load(self.asset_id)
        segments = max(256, self.args.segments) if self.mode == "target" else self.args.segments
        config.data["cable"]["segments"] = segments
        simulation = self.layout.data.get("simulation", {})
        self.substeps = self.args.substeps or (
            simulation.get("target_substeps", 8) if self.mode == "target" else config.data["simulation"]["substeps"]
        )
        self.iterations = self.args.iterations or (
            simulation.get("target_iterations", 16)
            if self.mode == "target"
            else config.data["simulation"]["iterations"]
        )
        config.data["simulation"]["iterations"] = self.iterations
        config.data["simulation"]["contact_matching"] = "sticky"
        config.data["simulation"]["contact_history"] = True
        config.data["simulation"]["contact_history_retention"] = 1.0
        # Resolution affects discretization only; manufacturer and material
        # source records otherwise remain the original library records.
        config.data["provenance"]["parameters"]["cable.segments"].update(
            value=segments,
            status="simulation_estimate",
            basis="Routing demo contact resolution; dimensions and material parameters retained.",
        )
        self.compatibility = self.bench.compatibility(config)
        if self.mode == "target":
            if not all(c["axial_passage"] for c in self.compatibility.values()):
                raise ValueError("Jacket exceeds configured fixture clearance. Use an explicit separate adapter asset.")
            points = self.bench.route_points(config)
        else:
            center = np.array([0, -self.bench.size[1] / 2 - 0.135, 0.02])
            center[:2] = self.layout.data["cable"].get("initial_center_xy_m", center[:2])
            if config.data["cable"]["length_m"] <= 1.2:
                # Reuse the existing shallow path for short, stiff products;
                # a tight loaded coil stores avoidable placement energy.
                points, _, _ = initial_path(config, "feedback")
                points -= points.mean(0)
                angle = np.deg2rad(self.layout.data["cable"].get("short_yaw_deg", 0))
                points = rotate([0, 0, np.sin(angle / 2), np.cos(angle / 2)], points)
                center[:2] = self.layout.data["cable"].get("short_center_xy_m", center[:2])
                points += center
            else:
                points = coil_points(config, center=center)
        self.asset = self.library.create(
            config,
            initial_points=points,
            ground=False,
            modes=["kinematic" if self.hold_plugs else "dynamic"] * 2,
            fixtures=[self.bench, *([self.arms] if self.arms else [])],
            device=self.args.device,
            use_graph=True,
        )
        if self.mode == "initial":
            poses = self.asset.state.body_q.numpy()
            LibraryExample._place_on_table(self.asset, poses)
            surface = (
                self.bench.top if self.layout.data["cable"].get("initial_surface") == "board" else self.bench.height
            )
            poses[:, 2] += surface + self.layout.data["cable"].get("initial_clearance_m", 0)
            if self.arms:
                self.arms.targets(poses, 0)
            self.asset.state.body_q.assign(poses)
            self.asset.output.assign(self.asset.state)
        self.skin = CableSurface(self.asset)
        self.renderer = (
            None
            if self.args.viewer == "null"
            else CableRenderer(self.viewer, self.asset, self.skin, render_table=False)
        )
        self.viewer.set_model(self.model)
        self.viewer.show_collision = self.args.collision_proxies
        self.picking = getattr(self.viewer, "picking", None)
        self.scene = self
        self.owner = np.zeros(self.model.body_count, dtype=int)
        if self.picking:
            settings = self.picking.pick_state.numpy()
            settings["pick_stiffness"], settings["pick_damping"], settings["pick_max_acceleration"] = 4.0, 0.12, 4.0
            self.picking.pick_state.assign(settings)
        if hasattr(self.viewer, "renderer"):
            self.viewer.renderer.exposure = 1.15
        self.model.bvh_build_shapes(self.state, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)
        self.uploaded_labels = False
        self._set_camera(self.camera_name)
        self.targets = wp.clone(self.state.body_q)
        self.pause_physics = False
        self.demo_body = self.asset.rod_bodies[len(self.asset.rod_bodies) // 2]
        self.demo_origin = self.state.body_q.numpy()[self.demo_body, :3].copy()
        self._advance(round(self.args.settle_seconds * 60), record=False)
        self.initial_poses = self.state.body_q.numpy().copy()
        self.initial_state = self.model.state()
        self.initial_state.assign(self.state)
        self.demo_origin = self.initial_poses[self.demo_body, :3].copy()
        print(
            f"Routing bench: {self.mode}, {self.asset_id}, {self.model.body_count} bodies, {self.model.shape_count} shapes",
            flush=True,
        )

    def pick(self, state, ray_start, ray_dir):
        if self.picking:
            self.picking.pick(state, ray_start, ray_dir)
            if self.picking.is_picking():
                body = int(self.picking.pick_body.numpy()[0])
                if body not in self.asset.rod_bodies + self.asset.plug_bodies:
                    self.picking.release()
            elif self.hold_plugs and self.picking.min_body_index is not None:
                body = int(self.picking.min_body_index.numpy()[0])
                if body in self.asset.plug_bodies:
                    self.message = "Plugs are held. Uncheck Hold plugs (reload scene) to drag them."

    def reset_instances(self):
        """Restore the selected scene and original uncut topology."""
        reference = self.initial_state
        self._build()
        self.initial_state.assign(reference)
        self.initial_poses = reference.body_q.numpy().copy()
        for state in (self.asset.state, self.asset.output):
            self.asset.solver.reset(state, flags=0)
            state.assign(reference)
        self.targets.assign(self.initial_poses)
        self.asset.pipeline.reset_contact_matching()

    def _advance(self, count=1, *, record=True):
        for _ in range(count):
            if self.pause_physics:
                return
            a = self.asset
            target = self.targets.numpy()
            if self.arms:
                self.arms.targets(target, 1 / 60)
            self.targets.assign(target)
            for _ in range(self.substeps):
                sim = a.config.data["simulation"]
                linear_drag, angular_drag = sim["linear_drag_per_s"], sim["angular_drag_per_s"]
                wp.launch(
                    drag,
                    self.model.body_count,
                    inputs=[
                        self.state.body_q,
                        self.state.body_qd,
                        self.model.body_mass,
                        self.model.body_inertia,
                        linear_drag,
                        angular_drag,
                    ],
                    outputs=[self.state.body_f],
                    device=self.model.device,
                )
                self.viewer.apply_forces(self.state)
                if self.args.demo and record and 90 <= self.frame < 210:
                    phase = (self.frame - 90) / 120
                    goal = self.demo_origin + np.array(
                        [0.025 * np.sin(np.pi * phase), 0, 0.055 * np.sin(np.pi * phase)]
                    )
                    wp.launch(
                        _pull,
                        1,
                        inputs=[self.state.body_q, self.state.body_qd, self.demo_body, wp.vec3(goal)],
                        outputs=[self.state.body_f],
                        device=self.model.device,
                    )
                a.step(1 / (60 * self.substeps), targets=self.targets)
            a.solver.check_cosserat_status()

    def step(self):
        self.frame += 1
        self.time = self.frame / 60
        self._advance()
        poses = self.state.body_q.numpy()
        self.snapshots.append(poses)
        self.history.append(
            {
                "frame": self.frame,
                "time_s": self.time,
                "contact_count": int(self.asset.contacts.rigid_contact_count.numpy()[0]),
                "demo_body_xyz_m": poses[self.demo_body, :3].tolist(),
            }
        )

    def _set_camera(self, name):
        self.camera_name = name
        if not hasattr(self.viewer, "camera"):
            return
        z = self.bench.top
        if name == "top":
            eye, target, fov = (0, -0.001, z + 2.45), (0, 0, z), 42
        elif name == "contact":
            guides = [f for f in self.layout.data["fixtures"] if f["type"] in ("c", "u", "y")]
            item = next((f for f in guides if f["id"] == "C11"), guides[0] if guides else None)
            if item:
                pose = self.bench.fixture_poses[item["id"]]
                center, _ = fixture_guide(item)
                target = pose[:3] + rotate(pose[3:], center)
            else:
                target = np.array([*self.bench.offset, z])
            eye, fov = target + np.array([-0.070, -0.045, 0.045]), 34
        elif self.arms:
            eye, target, fov = (1.25, -1.60, z + 1.30), (0, 0.02, z + 0.33), 44
        else:
            eye, target, fov = (1.65, -2.05, z + 1.65), (0, -0.05, z - 0.13), 42
        self.viewer.set_camera(pos=wp.vec3(eye))
        self.viewer.camera.look_at(target)
        self.viewer.camera.fov, self.viewer.camera.near = fov, 0.01

    def _label(self, name, text, center, width, height, *, hidden=False):
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

        image = Image.new("RGB", (960, 160), (35, 44, 53))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 45)
        draw.text((480, 80), text, fill=(238, 237, 220), font=font, anchor="mm")
        x, y, z = center
        points = [
            [x - width / 2, y - height / 2, z],
            [x + width / 2, y - height / 2, z],
            [x + width / 2, y + height / 2, z],
            [x - width / 2, y + height / 2, z],
        ]
        self.viewer.log_mesh(
            name,
            wp.array(points, dtype=wp.vec3, device="cpu"),
            wp.array([0, 1, 2, 0, 2, 3], dtype=int, device="cpu"),
            normals=wp.array([[0, 0, 1]] * 4, dtype=wp.vec3, device="cpu"),
            uvs=wp.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=wp.vec2, device="cpu"),
            texture=np.asarray(image),
            color=(1, 1, 1),
            roughness=1,
            hidden=hidden,
        )

    def render(self):
        self.viewer.begin_frame(self.time)
        self.viewer.log_state(self.state)
        if self.renderer:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(self.state.body_q.numpy())
            self.bench.render(self.viewer, show_proxies=bool(self.viewer.show_collision))
            if not self.uploaded_labels:
                for row in range(self.bench.rows):
                    for column in range(self.bench.columns):
                        if not self.layout.data["display"].get("module_labels", True):
                            continue
                        origin = self.bench.module_origin([row, column])
                        segment = self.bench.tile_mode == "segment"
                        self._label(
                            f"labels/M{row}{column}",
                            f"M{row}{column}  |  " + ("1 CAD segment" if segment else "4 CAD parts"),
                            origin + np.array([0.10 if segment else 0.20, 0.014, 0.0066]),
                            0.17 if segment else 0.21,
                            0.014 if segment else 0.021,
                        )
                for item in self.layout.data["fixtures"]:
                    p = self.bench.fixture_poses[item["id"]][:3] + np.array([0, -0.022, 0.0003])
                    self._label("ids/" + item["id"], item["id"], p, 0.040, 0.010, hidden=not self.show_ids)
                if self.layout.data["display"].get("title", True):
                    self._label(
                        "labels/title",
                        f"CABLE ROUTING  /  {self.bench.rows} x {self.bench.columns} TASKBOARD",
                        [0, self.bench.offset[1] + self.bench.size[1] / 2 + 0.09, self.bench.height + 0.0003],
                        min(0.86, self.bench.table_size[0] - 0.10),
                        0.060,
                    )
                self.uploaded_labels = True
            for axis, color in enumerate(((1, 0.2, 0.2), (0.2, 1, 0.3), (0.2, 0.5, 1))):
                starts = np.array([p[:3] for p in self.bench.fixture_poses.values()])
                ends = starts + np.eye(3)[axis] * 0.035
                self.viewer.log_lines(
                    f"frames/{axis}",
                    wp.array(starts, dtype=wp.vec3, device=self.viewer.device) if self.show_frames else None,
                    wp.array(ends, dtype=wp.vec3, device=self.viewer.device) if self.show_frames else None,
                    color,
                )
        self.viewer.end_frame()
        if self.renderer and (self.video or self.frame == 1):
            from PIL import Image  # noqa: PLC0415

            frame = self.viewer.get_frame().numpy()
            if self.video:
                self.video.write(frame)
            if self.frame in (1, 90, 150, 240):
                Image.fromarray(frame).save(self.output / f"{self.mode}_{self.camera_name}_{self.frame:04d}.png")

    def _switch(self, *, asset_id=None, mode=None, hold_plugs=None):
        previous = self.asset_id, self.mode, self.hold_plugs
        self.asset_id, self.mode = asset_id or self.asset_id, mode or self.mode
        if hold_plugs is not None:
            self.layout.data["cable"]["hold_plugs"] = hold_plugs
        try:
            self._build()
            self.message = "Loaded " + self.mode
        except ValueError as error:
            self.asset_id, self.mode, held = previous
            self.layout.data["cable"]["hold_plugs"] = held
            self._build()
            self.message = str(error)

    def gui(self, ui):
        ui.text_wrapped("Left: look | Right: drag cable | Middle: orbit")
        ui.text_wrapped("Shift+middle: pan | Wheel: zoom | R: reset | H: hide panel")
        index = self.presets.index(self.asset_id) if self.asset_id in self.presets else 0
        changed, index = ui.combo("Product cable", index, self.presets)
        if changed:
            self._switch(asset_id=self.presets[index], mode="initial")
        c = self.asset.config.data["cable"]
        ui.text(f"{c['length_m']:g} m | OD {2000 * c['radius_m']:g} mm | library mechanics")
        if ui.button("Natural tabletop state"):
            self._switch(mode="initial")
        if ui.button("Load routed target"):
            self._switch(mode="target")
        changed, held = ui.checkbox("Hold plugs (reload scene)", self.hold_plugs)
        if changed:
            self._switch(hold_plugs=held)
        ui.text_wrapped("Plugs held; drag jacket only." if self.hold_plugs else "Right-drag either plug or the jacket.")
        if ui.button("Reset scene"):
            self.reset_instances()
        _, self.pause_physics = ui.checkbox("Hold simulation", self.pause_physics)
        for camera in ("top", "oblique", "contact"):
            if ui.button("Camera: " + camera):
                self._set_camera(camera)
        changed, self.show_ids = ui.checkbox("Fixture IDs", self.show_ids)
        if changed:
            self.uploaded_labels = False
        _, self.show_frames = ui.checkbox("Mount frames", self.show_frames)
        _, self.viewer.show_collision = ui.checkbox("Collision proxies", self.viewer.show_collision)
        if self.arms:
            try:
                self.arms.gui(ui)
            except ValueError as error:
                self.message = str(error)
        if ui.collapsing_header("Layout editor"):
            items = self.layout.data["fixtures"]
            _, self.selected_fixture = ui.combo(
                "Fixture", min(self.selected_fixture, len(items) - 1), [x["id"] for x in items]
            )
            item = items[self.selected_fixture]
            types = ["peg", "c", "u", "y", "base"]
            changed, kind = ui.combo("Fixture type", types.index(item["type"]), types)
            if changed:
                item["type"] = types[kind]
                item.pop("asset", None)
                replacements = {"c": "clip_Xiaolong_v1", "peg": "round_clip_v1", "base": "clip_support_v1"}
                if item["type"] in replacements:
                    item["asset"] = replacements[item["type"]]
                    if "hole" in item:
                        position = self.bench.hole_position(item["module"], item.pop("hole"))
                        origin = self.bench.module_origin(item["module"])
                        item["local_xy_m"] = (position[:2] - origin[:2]).tolist()
            _, item["yaw_deg"] = ui.input_float("Yaw [deg]", item["yaw_deg"])
            _, item["height_m"] = ui.input_float("Install height [m]", item["height_m"])
            if "hole" in item:
                _, item["hole"][0] = ui.input_int("Hole column", item["hole"][0])
                _, item["hole"][1] = ui.input_int("Hole row", item["hole"][1])
            else:
                _, item["local_xy_m"][0] = ui.input_float("Local X [m]", item["local_xy_m"][0])
                _, item["local_xy_m"][1] = ui.input_float("Local Y [m]", item["local_xy_m"][1])
            _, item["module"][0] = ui.input_int("Module row", item["module"][0])
            _, item["module"][1] = ui.input_int("Module column", item["module"][1])
            _, item["material"]["color"] = ui.color_edit3("Fixture color", item["material"]["color"])
            _, self.layout.data["table"]["height_m"] = ui.input_float(
                "Table height [m]", self.layout.data["table"]["height_m"]
            )
            if ui.button("Duplicate fixture"):
                import copy  # noqa: PLC0415

                new = copy.deepcopy(item)
                new["id"] = item["id"] + "_copy"
                while new["id"] in [f["id"] for f in items]:
                    new["id"] += "_copy"
                items.append(new)
            if ui.button("Delete fixture"):
                route = self.layout.data["route"]["fixture_ids"]
                if item["id"] in route and len(route) <= 2:
                    self.message = "Keep at least two fixtures in the target route."
                else:
                    if item["id"] in route:
                        route.remove(item["id"])
                    items.pop(self.selected_fixture)
                    self.selected_fixture = 0
            if ui.button("Apply layout and reset"):
                try:
                    self.layout.validate()
                    self._switch(mode="initial")
                except ValueError as error:
                    self.message = str(error)
            _, self.layout_path = ui.input_text("Layout file", self.layout_path)
            if ui.button("Save layout"):
                try:
                    self.layout.data["display"].update(
                        fixture_ids=self.show_ids,
                        frames=self.show_frames,
                        collision=bool(self.viewer.show_collision),
                        camera=self.camera_name,
                    )
                    self.layout.save(self.layout_path)
                    self.message = "Saved " + self.layout_path
                except (ValueError, OSError) as error:
                    self.message = str(error)
            if ui.button("Reload layout"):
                try:
                    self.layout = RoutingLayout.load(self.layout_path)
                    display = self.layout.data["display"]
                    self.show_ids, self.show_frames = display["fixture_ids"], display["frames"]
                    self.camera_name = display["camera"]
                    self.args.collision_proxies = display["collision"]
                    self._switch(mode="initial")
                except (ValueError, OSError) as error:
                    self.message = str(error)
        ui.text_wrapped("Target: authored loaded pose. Plugs free by default. No elastic snap-in.")
        ui.text(self.message)

    def test_final(self):
        if not np.isfinite(self.state.body_q.numpy()).all():
            raise AssertionError("Nonfinite routing pose")
        parts = self.bench.rows * self.bench.columns * (1 if self.bench.tile_mode == "segment" else 4)
        if sum(label.startswith("M") and "alignment" not in label for label, *_ in self.bench.visuals) != parts:
            raise AssertionError(f"Require {parts} original manufacturing segments")
        if self.args.demo and self.mode == "target" and self.frame >= 210:
            positions = np.array([row["demo_body_xyz_m"] for row in self.history])
            if np.linalg.norm(np.ptp(positions, axis=0)) < 0.003:
                raise AssertionError("The scripted spring drag must produce measurable dynamic motion")

    def save_report(self):
        if self.video:
            self.video.close()
        self.layout.save(self.output / "layout.json")
        report = {
            "settings": vars(self.args),
            "asset_id": self.asset_id,
            "resolved_segment_count": self.asset.config.data["cable"]["segments"],
            "resolved_substeps": self.substeps,
            "resolved_iterations": self.iterations,
            "initial_preparation_drag_per_s": 20.0 if self.mode == "initial" and self.args.settle_seconds > 0 else None,
            "initial_placement": "Existing shallow path for <=1.2 m; existing library coil for longer products.",
            "state": self.mode,
            "hold_plugs": self.hold_plugs,
            "plug_modes": self.asset.modes,
            "board_size_m": self.bench.size.tolist(),
            "board_tile_mode": self.bench.tile_mode,
            "physical_board_segment_count": self.bench.rows
            * self.bench.columns
            * (1 if self.bench.tile_mode == "segment" else 4),
            "board_offset_xy_m": self.bench.offset.tolist(),
            "board_row_heights_m": self.bench.row_heights.tolist(),
            "module_size_m": self.bench.module_size.tolist(),
            "table_size_m": self.bench.table_size.tolist(),
            "compatibility": self.compatibility,
            "source_manifest": str(Path(__file__).parents[2] / "assets/manipulationnet/manifest.json"),
            "source_manifests": self.bench.source_manifests,
            "fixture_poses": {k: v.tolist() for k, v in self.bench.fixture_poses.items()},
            "arms": [
                {"id": arm.label, "tcp_pose": arm.tcp().tolist(), "body_ids": arm.bodies}
                for arm in (self.arms.arms if self.arms else [])
            ],
            "history": self.history,
            "limitations": [
                "Authored loaded target; no autonomous full-route insertion planner.",
                "Fixed rigid guide meshes; no compliant latch or retention model.",
                "Axial jacket clearance does not imply a plug can thread through a closed channel.",
                "Optional arms use prescribed FK targets and contact fingers; no robot joint dynamics or full arm collisions.",
            ],
        }
        (self.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if self.snapshots:
            np.savez_compressed(
                self.output / "recording.npz", **{f"poses_{i:05d}": q for i, q in enumerate(self.snapshots)}
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1000000, render_fps=60)
        parser.add_argument("--layout")
        parser.add_argument("--asset")
        parser.add_argument("--state", choices=("initial", "target"), default="initial")
        parser.add_argument(
            "--hold-plugs",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Fix both plug poses; default is the layout cable.hold_plugs setting (false).",
        )
        parser.add_argument("--table-height", type=float)
        parser.add_argument(
            "--segments",
            type=int,
            default=96,
            help="Initial-state cells; the routed target uses at least 256 for guide clearance.",
        )
        parser.add_argument(
            "--substeps",
            type=int,
            help="Default: product settings for the loose coil; layout target_substeps (fallback 8) for the target.",
        )
        parser.add_argument(
            "--iterations",
            type=int,
            help="Default: product settings for the loose coil; layout target_iterations (fallback 16) for the target.",
        )
        parser.add_argument("--settle-seconds", type=float, default=0.3)
        parser.add_argument("--camera", choices=("top", "oblique", "contact"), help="Default: saved layout camera.")
        parser.add_argument("--fixture-ids", action="store_true")
        parser.add_argument("--collision-proxies", action="store_true")
        parser.add_argument(
            "--demo", action="store_true", help="Spring drag a midpoint and release it; no pose interpolation."
        )
        parser.add_argument("--video")
        parser.add_argument("--ffmpeg")
        parser.add_argument("--output", default="../runs/cable_routing")
        return parser


if __name__ == "__main__":
    from cable_sim.examples.cable._episode_demo import run_dual_arm_demo

    run_dual_arm_demo(Example, "routing")
