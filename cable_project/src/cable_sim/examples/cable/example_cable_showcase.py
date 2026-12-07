# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Display and mouse-drag ten representative cable templates on a tabletop.

Use --settle-seconds to settle the cables before freezing the display.
The camera stays still until moved manually.
Left- or right-drag a connector or jacket to wake its cable's dynamics.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim._data_cable_geometry import loft, normals
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAsset, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._showcase_controls import ShowcaseControls
from cable_sim.examples.cable._showcase_dynamics import ShowcaseDynamics, drag
from cable_sim.examples.cable.example_cable_library import Example as LibraryExample
from cable_sim.examples.cable.example_data_cable import initial_path

PRESETS = (
    ("usb_cc_60w_braided_1m_black", "USB-C / C braided"),
    ("usb_ac_usb2_1m_white", "USB-A / C"),
    ("usb_ab_printer_1m_black", "USB-A / B"),
    ("hdmi_18gbps_1m_black", "HDMI"),
    ("dp12_1m_black", "DisplayPort"),
    ("cat6_utp_1m_blue", "Cat6 RJ45"),
    ("audio_trs35_1m_white", "3.5 mm TRS"),
    ("xlr_mf_1m_black", "XLR"),
    ("schuko_c13_1m_black", "Schuko / C13"),
    ("europlug_c7_1m_black", "Europlug / C7"),
)


def _config_digest(configs):
    return hashlib.sha256(json.dumps([c.data for c in configs], sort_keys=True).encode()).hexdigest()


def settle(asset, seconds, *, substeps=48):
    """Integrate gravity/contact before freezing the display, preserving rest data."""
    dt = 1 / (60 * substeps)
    model, sim = asset.model, asset.config.data["simulation"]

    def substep():
        wp.launch(
            drag,
            model.body_count,
            inputs=[
                asset.state.body_q,
                asset.state.body_qd,
                model.body_mass,
                model.body_inertia,
                sim["linear_drag_per_s"],
                sim["angular_drag_per_s"],
            ],
            outputs=[asset.state.body_f],
            device=model.device,
        )
        asset.step(dt)

    graph = None
    if model.device.is_cuda and seconds > 0:
        initial = model.state()
        initial.assign(asset.state)
        substep()
        for state in (asset.state, asset.output):
            state.assign(initial)
            asset.solver.reset(state, flags=0)
        asset.pipeline.reset_contact_matching()
        with wp.ScopedCapture(device=model.device) as capture:
            substep()
            asset.output.assign(asset.state)
            asset.state, asset.output = asset.output, asset.state
        graph = capture.graph
    for _ in range(round(seconds / dt)):
        substep() if graph is None else wp.capture_launch(graph)
    asset.solver.check_cosserat_status()
    return asset.state.body_q.numpy()


class Example(ShowcaseControls):
    def __init__(self, viewer, args, *, presets=PRESETS, use_template_segments=False, material_mode="off"):
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

        if not np.isfinite(args.settle_seconds) or args.settle_seconds < 0:
            raise ValueError("settle-seconds must be finite and nonnegative.")
        self.viewer, self.args = viewer, args
        self.sim_time = 0.0
        viewer.set_model(newton.ModelBuilder().finalize(device=args.device))
        viewer.show_collision = False
        if hasattr(viewer, "renderer"):
            viewer.renderer.exposure = 1.8
        self.items, self.labels, self.metadata = [], [], []
        library = CableLibrary()
        configs = []
        for preset, _ in presets:
            config = library.load(preset)
            if not use_template_segments:
                config.data["cable"]["segments"] = 24
            configs.append(config)
        frozen = None
        snapshot = Path(args.recording).with_suffix(".npz") if args.recording and not args.resettle else None
        if snapshot is not None and (args.recording or snapshot.exists()):
            with np.load(snapshot, allow_pickle=False) as recording:
                if args.recording or str(recording["config_digest"]) == _config_digest(configs):
                    frozen = recording["poses"]
            if frozen is None:
                print("Showcase configurations changed; recomputing settled poses.", flush=True)
        if frozen is not None:
            if frozen.shape != (len(presets), 26, 7):
                raise ValueError("Showcase recording requires ten 24-cell cable assets.")
            if not np.isfinite(frozen).all():
                raise ValueError("Showcase poses must be finite.")
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 48)
        except OSError:
            font = ImageFont.load_default()
        for index, (preset, name) in enumerate(presets):
            config = configs[index]
            points, _, _ = initial_path(config, "drop")
            asset = CableAsset(config, points, device=args.device)
            poses = settle(asset, args.settle_seconds) if frozen is None else frozen[index].copy()
            # Four columns; independent placements are separated by clear space.
            if len(presets) == 5:
                center = np.array([(index % 3 - 1) * 1.05, (index // 3 - 0.5) * 0.8, 0])
            else:
                center = np.array([(index % 4 - 1.5) * 0.72, (index // 4 - 1) * 0.62, 0])
            if frozen is None:
                if args.settle_seconds == 0:
                    LibraryExample._place_on_table(asset, poses)
                poses[:, :2] -= (poses[:, :2].min(axis=0) + poses[:, :2].max(axis=0)) / 2
                poses[:, :3] += center
            surface = CableSurface(asset)
            renderer = (
                None
                if args.viewer == "null"
                else CableRenderer(viewer, asset, surface, prefix=f"gallery/{preset}", render_table=False)
            )
            self.items.append((asset, renderer, poses))
            label = Image.new("RGB", (640, 100), (219, 223, 228))
            draw = ImageDraw.Draw(label)
            draw.text((320, 50), name, font=font, anchor="mm", fill=(32, 39, 47))
            x, y = center[:2] + np.array([0, -0.27])
            p = np.array(
                [
                    [x - 0.105, y - 0.016, 0.0002],
                    [x + 0.105, y - 0.016, 0.0002],
                    [x + 0.105, y + 0.016, 0.0002],
                    [x - 0.105, y + 0.016, 0.0002],
                ],
                dtype=np.float32,
            )
            self.labels.append((p, np.asarray(label)))
            self.metadata.append(
                {
                    "name": name,
                    "preset": preset,
                    "ends": [e["type"] for e in config.data["ends"]],
                    "center_m": center.tolist(),
                    "length_m": config.data["cable"]["length_m"],
                }
            )
            print("Loaded" if frozen is not None else "Settled", name, flush=True)
        self.video = VideoWriter(args.video, 60, executable=args.ffmpeg) if args.video else None
        self.uploaded = False
        self.dirty = set(range(len(self.items)))
        self.scene = ShowcaseDynamics(
            viewer, self.items, substeps=args.substeps, iterations=args.iterations, interaction=args.interaction,
            material_mode=material_mode, template_drag=use_template_segments,
        )
        self.model = self.scene.model
        self.viewer.set_camera(pos=wp.vec3(0, -2.55, 2.80))
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.fov, self.viewer.camera.near = 34, 0.001
            self.viewer.camera.look_at((0, 0, 0))
        self._init_interaction()

    def step(self):
        self.dirty.update(self.scene.step())
        self.sim_time += 1 / 60

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        if self.dirty or (self.scene.picking is not None and self.scene.picking.is_picking()):
            self.viewer.log_state(self.scene.state)
        if self.args.viewer != "null":
            for index in self.dirty:
                _, renderer, poses = self.items[index]
                renderer.render(poses)
        self.dirty.clear()
        if not self.uploaded and self.args.viewer != "null":
            renderer = self.items[0][1]
            p, t = loft([(-0.045, 3.2, 2.05), (-0.001, 3.2, 2.05)], shape="box")
            renderer._mesh("gallery/table", p, t, normals(p, t), {"color": [0.52, 0.56, 0.61], "roughness": 0.85})
            triangles = wp.array([0, 1, 2, 0, 2, 3], dtype=int)
            uv = wp.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=wp.vec2)
            normal = wp.array([[0, 0, 1]] * 4, dtype=wp.vec3)
            for index, (p, texture) in enumerate(self.labels):
                self.viewer.log_mesh(
                    f"labels/{index}",
                    wp.array(p, dtype=wp.vec3),
                    triangles,
                    normals=normal,
                    uvs=uv,
                    texture=texture,
                    color=(1, 1, 1),
                    roughness=1.0,
                )
            self.uploaded = True
        self.viewer.end_frame()
        if self.video:
            from PIL import Image  # noqa: PLC0415

            image = self.viewer.get_frame().numpy()
            self.video.write(image)
            if round(self.sim_time * 60) in (1, 120, 240, 480, 780, 1080):
                Image.fromarray(image).save(
                    Path(self.args.video).with_name(f"showcase_{round(self.sim_time * 60):04d}.png")
                )

    def test_final(self):
        if len(self.items) != len(PRESETS):
            raise AssertionError("The gallery must contain all selected templates.")
        for asset, _, poses in self.items:
            if not np.isfinite(poses).all():
                raise AssertionError("Nonfinite showcase pose.")
            surface = CableSurface(asset)
            surface.update(poses)
            if surface.points[:, 2].min() < -0.001:
                raise AssertionError("A displayed cable skin penetrated the tabletop by over 1 mm.")

    def save_report(self):
        if self.video:
            self.video.close()
        if self.args.report:
            path = Path(self.args.report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "settings": vars(self.args),
                        "cables": self.metadata,
                        "display": "Fixed initial camera; mouse-driven VBD cables with shared contacts and sleeping",
                        "awake_cables": np.flatnonzero(self.scene.awake).tolist(),
                    },
                    indent=2,
                )
                + "\n"
            )
            np.savez_compressed(path.with_suffix(".npz"), poses=[poses for _, _, poses in self.items])

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1080, render_fps=60.0)
        parser.add_argument("--settle-seconds", type=float, default=0.0)
        parser.add_argument(
            "--resettle", action="store_true", help="Recompute the display instead of loading a recording."
        )
        parser.add_argument(
            "--camera",
            choices=("overview", "tour"),
            default="overview",
            help="Initial overview; legacy tour also stays still.",
        )
        parser.add_argument("--substeps", type=int, default=12)
        parser.add_argument("--iterations", type=int, default=24)
        parser.add_argument("--interaction", choices=("showcase", "responsive"), default="showcase")
        parser.add_argument("--video")
        parser.add_argument("--report")
        parser.add_argument("--recording", help="Render the unchanged settled poses in an existing JSON/NPZ snapshot.")
        parser.add_argument("--ffmpeg")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
