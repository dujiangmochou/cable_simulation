# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drop, grasp, excite and tighten configurable data cables with VBD.

Run ``python -m cable_sim.examples data_cable --scenario drop``.
Use --scenario grab, feedback or edge for the other acceptance demonstrations.
Use --asset-config for USB-A/USB-C or HDMI, --collision-proxies for debugging,
and --report / --video for reproducible state archives and actual viewer video.
"""

import json
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton.examples
from cable_sim import _data_cable_kernels as kernels
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter

SCENARIOS = ("drop", "grab", "feedback", "edge")


def initial_path(config, scenario):
    """Construct a deterministic rest path of exactly the configured arclength."""
    c = config.data["cable"]
    n, length = c["segments"], c["length_m"]
    u = np.linspace(0, 1, n + 1)
    directions = np.zeros((2, 3))
    cube = None
    if scenario == "edge":
        # Cable begins above the top face, then is drawn around its two edges.
        # The shallow arch has slack. End motion follows outward/down directions.
        points = np.column_stack((u - 0.5, np.zeros(n + 1), 0.12 + 0.1 * np.sin(np.pi * u)))
        points -= points[0]
        points *= length / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points[:, 0] -= 0.5 * (points[-1, 0] + points[0, 0])
        points[:, 2] += 0.105
        side = 0.14
        cube = (np.array([-side / 2, -side / 2, 0.0]), np.array([side / 2, side / 2, side]))
        directions = np.array([[-0.18, 0, -0.98], [0.18, 0, -0.98]])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    elif scenario == "feedback":
        points = np.column_stack((u - 0.5, 0.08 * np.sin(np.pi * u), np.zeros(n + 1)))
        points *= length / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points[:, 2] += 0.15
    else:
        angle = (u - 0.5) * (3.8 if scenario == "drop" else 2.2)
        if scenario == "drop":
            points = np.column_stack((np.sin(angle), np.cos(angle), np.zeros(n + 1)))
        else:
            points = np.column_stack((np.sin(angle), np.zeros(n + 1), -np.cos(angle)))
        points *= length / np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        points -= np.mean(points, axis=0)
        points[:, 2] += 0.17 if scenario == "drop" else 0.16
    return points, directions, cube


class Example:
    def __init__(self, viewer, args):
        self.viewer, self.args = viewer, args
        self.config = CableAssetConfig.load(args.asset_config)
        c, sim = self.config.data["cable"], self.config.data["simulation"]
        for key in ("substeps", "iterations"):
            if getattr(args, key) is not None:
                sim[key] = getattr(args, key)
        if args.finish:
            c["surface"]["finish"] = args.finish
        self.config.validate()
        self.frame_dt = 1 / sim["fps"]
        self.sim_dt = self.frame_dt / sim["substeps"]
        self.sim_time, self.history, self.pose_samples = 0.0, [], []
        self.graph = None
        self.started = time.perf_counter()
        points, directions, self.cube = initial_path(self.config, args.scenario)
        modes = [self.config.connector(i)["mode"] for i in range(2)]
        if args.scenario == "grab":
            modes[0] = "kinematic"
        elif args.scenario == "edge":
            modes = ["kinematic", "kinematic"]
        for i, mode in enumerate((args.start_mode, args.end_mode)):
            if mode:
                modes[i] = mode
        self.has_ground = args.scenario != "feedback"
        self.asset = CableAsset(
            self.config,
            points,
            modes=modes,
            ground=self.has_ground,
            cube=self.cube,
            gravity=-9.81 if self.has_ground else 0,
        )
        self.model, self.solver = self.asset.model, self.asset.solver
        self.surface = CableSurface(self.asset)
        viewer.set_model(self.model)
        viewer.show_collision = args.collision_proxies
        # The render meshes and the physics debug view share world transforms.
        self.renderer = (
            None
            if args.viewer == "null"
            else CableRenderer(viewer, self.asset, self.surface, cube=self.cube, show_proxies=args.collision_proxies)
        )
        viewer.set_camera(pos=wp.vec3(0.48, -0.66, 0.55), pitch=-29, yaw=126)
        if hasattr(viewer, "camera"):
            viewer.camera.fov = 38
            viewer.camera.look_at((0, 0, 0.10))
        self.video = None
        if args.video:
            if args.viewer != "gl":
                raise ValueError("--video requires --viewer gl; use --headless for offscreen GL.")
            self.video = VideoWriter(args.video, sim["fps"], executable=args.ffmpeg)
        device = self.model.device
        self.counter = wp.zeros(1, dtype=int, device=device)
        self.targets = wp.array(self.asset.initial_poses, dtype=wp.transform, device=device)
        self.initial = wp.clone(self.targets)
        self.directions = wp.array(directions, dtype=wp.vec3, device=device)
        self.lengths = wp.array(self.asset.lengths, dtype=float, device=device)
        self.radii = wp.array(self.asset.radii, dtype=float, device=device)
        self.joints = wp.array(self.asset.endpoint_joints, dtype=int, device=device)
        self.reactions = wp.zeros(2, dtype=wp.spatial_vector, device=device)
        self.measurements = wp.zeros(6, dtype=float, device=device)
        self._proxy_samples()
        self._record()
        self._capture()

    @property
    def state_0(self):
        return self.asset.state

    def _proxy_samples(self):
        points, radius = [], []
        for spec in self.asset.specs:
            p, r = [], []
            for proxy in spec["collision"]:
                samples, radii = proxy_samples(proxy)
                p.extend(samples.tolist())
                r.extend(radii.tolist())
            points.append(p)
            radius.append(r)
        width = max(map(len, points))
        p = np.zeros((2, width, 3), dtype=np.float32)
        r = np.zeros((2, width), dtype=np.float32)
        for i in range(2):
            p[i] = np.asarray(points[i] + [points[i][-1]] * (width - len(points[i])))
            r[i] = np.asarray(radius[i] + [radius[i][-1]] * (width - len(radius[i])))
        self.proxy_points = wp.array(p, dtype=wp.vec3, device=self.model.device)
        self.proxy_radius = wp.array(r, dtype=float, device=self.model.device)

    def _substep(self):
        a, m, sim = self.asset, self.model, self.config.data["simulation"]
        wp.launch(
            kernels.prepare,
            m.body_count,
            inputs=[
                self.counter,
                self.sim_dt,
                SCENARIOS.index(self.args.scenario),
                self.initial,
                a.state.body_q,
                a.state.body_qd,
                m.body_mass,
                m.body_inertia,
                sim["linear_drag_per_s"],
                sim["angular_drag_per_s"],
                self.directions,
            ],
            outputs=[self.targets, a.state.body_f],
            device=m.device,
        )
        self.viewer.apply_forces(a.state)
        previous = a.state
        a.step(self.sim_dt, targets=self.targets)
        wp.launch(
            kernels.reactions,
            2,
            inputs=[
                a.state.body_q,
                previous.body_q,
                m.body_q,
                m.body_com,
                m.joint_enabled,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
                self.solver._cosserat,
                self.joints,
                self.sim_dt,
            ],
            outputs=[self.reactions],
            device=m.device,
        )
        lower, upper = (np.zeros(3), np.zeros(3)) if self.cube is None else self.cube
        wp.launch(
            kernels.audit,
            m.body_count,
            inputs=[
                a.state.body_q,
                a.state.body_qd,
                self.lengths,
                self.radii,
                self.has_ground,
                self.cube is not None,
                wp.vec3(lower),
                wp.vec3(upper),
                self.proxy_points,
                self.proxy_radius,
                self.joints,
                m.joint_parent,
                m.joint_child,
                m.joint_X_p,
                m.joint_X_c,
            ],
            outputs=[self.measurements],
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
        self.measurements.zero_()
        self.reactions.zero_()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            self.asset.output.assign(self.asset.state)
            self.asset.state, self.asset.output = self.asset.output, self.asset.state
        self.graph = capture.graph

    def step(self):
        self.measurements.zero_()
        for _ in range(self.config.data["simulation"]["substeps"]):
            if self.graph is None:
                self._substep()
            else:
                wp.capture_launch(self.graph)
        if self.graph is not None:
            self.solver.check_cosserat_status()
        self.sim_time += self.frame_dt
        self._record()
        if (len(self.history) - 1) % self.config.data["simulation"]["fps"] == 0:
            row = self.history[-1]
            print(
                f"t={self.sim_time:.2f}s mount_gap={1000 * row['mount_gap_m']:.3f}mm "
                f"cube_depth={1000 * row['cube_penetration_m']:.3f}mm",
                flush=True,
            )

    def _record(self):
        poses = self.asset.state.body_q.numpy()
        velocity = self.asset.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise ValueError("Nonfinite data-cable state.")
        self.surface.update(poses)
        values = self.measurements.numpy().astype(float)
        reaction = self.reactions.numpy().astype(float)
        visual_depth = 0.0
        if self.cube is not None:
            lo, hi = self.cube
            q = np.abs(self.surface.points - (lo + hi) / 2) - (hi - lo) / 2
            sdf = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
            visual_depth = float(max(0, -sdf.min()))
        centers = poses[:2, :3] + rotate(poses[:2, 3:], self.model.body_com.numpy()[:2])
        self.history.append(
            {
                "time_s": self.sim_time,
                "cable_table_penetration_m": values[0],
                "plug_table_penetration_m": values[1],
                "cube_penetration_m": values[2],
                "mount_gap_m": values[3],
                "max_speed_m_s": values[4],
                "internal_joint_gap_m": values[5],
                "surface_vertex_cube_penetration_m": visual_depth,
                "plug_com_m": centers.tolist(),
                "plug_velocity_m_s": velocity[:2, :3].tolist(),
                "plug_angular_velocity_rad_s": velocity[:2, 3:].tolist(),
                "mount_wrenches_N_Nm": reaction.tolist(),
            }
        )
        self.pose_samples.append(poses)

    def render(self):
        if self.args.camera == "plug" and hasattr(self.viewer, "camera"):
            body = self.pose_samples[-1][0]
            target = body[:3] + rotate(body[3:], np.array([0.0, 0.0, -0.009]))
            eye = target + rotate(body[3:], np.array([0.055, -0.075, -0.065]))
            self.viewer.set_camera(pos=wp.vec3(eye), pitch=0, yaw=0)
            self.viewer.camera.look_at(target)
            self.viewer.camera.near = 0.001
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.asset.state)
        if self.renderer is not None:
            self.renderer.show_proxies = bool(self.viewer.show_collision)
            self.renderer.render(self.pose_samples[-1])
        self.viewer.end_frame()
        if self.video is not None:
            frame = self.viewer.get_frame().numpy()
            self.video.write(frame)
            if len(self.history) in (2, 61, 121, 181, self.args.num_frames + 1):
                Image.fromarray(frame).save(
                    Path(self.args.video).with_name(f"{Path(self.args.video).stem}_{len(self.history) - 1:04d}.png")
                )

    def test_final(self):
        if max(row["mount_gap_m"] for row in self.history) > self.args.max_mount_gap:
            raise AssertionError("Mount separation exceeded --max-mount-gap.")
        table_depth = max(
            max(row["cable_table_penetration_m"], row["plug_table_penetration_m"]) for row in self.history
        )
        if table_depth > self.args.max_penetration:
            raise AssertionError(f"Table penetration {table_depth:.6g} m exceeds --max-penetration.")
        if self.cube is not None and max(row["cube_penetration_m"] for row in self.history) > self.args.max_penetration:
            raise AssertionError("Cube penetration exceeded --max-penetration; see report.")
        q = self.asset.state.body_q.numpy()[:, 3:]
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4)
        if self.args.scenario == "feedback" and self.sim_time >= 0.5:
            speed = np.linalg.norm(np.asarray(self.history[-1]["plug_velocity_m_s"]), axis=1)
            if np.min(speed) < 0.001:
                raise AssertionError("Cable pulse did not reach both dynamic plugs.")

    def save_report(self):
        if self.video is not None:
            self.video.close()
        if not self.args.report:
            return
        path = Path(self.args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        maxima = {
            key: max(row[key] for row in self.history)
            for key in (
                "cable_table_penetration_m",
                "plug_table_penetration_m",
                "cube_penetration_m",
                "mount_gap_m",
                "internal_joint_gap_m",
                "surface_vertex_cube_penetration_m",
                "max_speed_m_s",
            )
        }
        report = {
            "asset": self.config.data,
            "scenario": self.args.scenario,
            "cube_bounds_m": None if self.cube is None else [v.tolist() for v in self.cube],
            "modes": self.asset.modes,
            "device": str(self.model.device),
            "cuda_graph": self.graph is not None,
            "simulation_time_s": self.sim_time,
            "wall_time_s": time.perf_counter() - self.started,
            "dynamic_mass_kg": float(
                self.model.body_mass.numpy()[
                    (self.model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)) == 0
                ].sum()
            ),
            "total_configured_mass_kg": float(self.model.body_mass.numpy().sum()),
            "body_count": self.model.body_count,
            "joint_count": self.model.joint_count,
            "excluded_mount_pairs": self.asset.excluded_mount_pairs,
            "measurements": "Proxy penetration and gaps: maxima across all substeps. Surface vertices: frame samples only.",
            "maxima": maxima,
            "history": self.history,
            "approximations": [
                "Original parametric visual geometry; dimensions, COM, masses and inertias are estimates.",
                "Linear-density cylinder inertia for rod cells; boot cross-section changes do not add separately counted mass.",
                "Capsule rod contacts; solid boxes and capsules for plugs; metal openings are visual only.",
                "Finite-stiffness 6-DOF material joints at mounts and native VBD contact permit finite error and penetration.",
                "No continuous collision detection. Cube audit minimizes sharp-box SDF over full capsule axes every substep.",
                "Hermite surface is not collision geometry. Surface-vertex audit is sampled, not a continuous surface bound.",
                "Normal maps are sampled into vertex normals; no fragment normal-map shader in the existing viewer.",
            ],
        }
        path.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            path.with_suffix(".npz"),
            times=[row["time_s"] for row in self.history],
            poses=self.pose_samples,
            lengths=self.asset.lengths,
            radii=self.asset.radii,
            material_uv=self.surface.uv,
            triangles=self.surface.triangles,
            rod_bodies=self.asset.rod_bodies,
            plug_bodies=self.asset.plug_bodies,
        )
        print(f"Saved {path} and {path.with_suffix('.npz')}", flush=True)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=240)
        parser.add_argument("--asset-config", help="JSON asset file; default: bundled USB-C to USB-C.")
        parser.add_argument("--scenario", choices=SCENARIOS, default="drop")
        parser.add_argument("--start-mode", choices=("dynamic", "kinematic"))
        parser.add_argument("--end-mode", choices=("dynamic", "kinematic"))
        parser.add_argument("--finish", choices=("rubber", "braided"))
        parser.add_argument("--camera", choices=("overview", "plug"), default="overview")
        parser.add_argument("--substeps", type=int)
        parser.add_argument("--iterations", type=int)
        parser.add_argument("--collision-proxies", action="store_true")
        parser.add_argument("--no-graph", action="store_true")
        parser.add_argument("--report", help="Write JSON metrics and NPZ raw poses/material UVs.")
        parser.add_argument("--video", help="Write actual GL viewer frames as an MP4 file.")
        parser.add_argument("--ffmpeg", help="Path to ffmpeg, if not on PATH.")
        parser.add_argument("--max-penetration", type=float, default=0.001, help="Test-mode penetration limit [m].")
        parser.add_argument("--max-mount-gap", type=float, default=0.001, help="Test-mode mount gap limit [m].")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
