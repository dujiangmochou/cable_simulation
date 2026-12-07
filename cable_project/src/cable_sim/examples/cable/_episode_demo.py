# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Interactive episode adapter reusing the GL viewer, mouse forces and skins."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim._data_cable_geometry import box_mesh, normals
from cable_sim._episode_diagnostics import execution_feasibility
from cable_sim._episode_runtime import _ROUTING_DYNAMICS_VERSION, EpisodeRuntime
from cable_sim.data_cable import CableSurface
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord
from cable_sim.examples.cable._data_cable_render import CableRenderer
from cable_sim.examples.cable._endpoint_perception import read_rgbd
from cable_sim.examples.cable._showcase_controls import ShowcaseControls
from cable_sim.scissors import CableCutSurface


class EpisodeDemo(ShowcaseControls):
    """Experimental interactive random task; no automatic success shortcuts."""

    scene_name = "routing"
    drag_buttons = (4,)

    def __init__(self, viewer, args, *, initialization_observer=None):
        if args.initialization_attempts < 1:
            raise ValueError("Initialization attempts must be positive.")
        if args.snapshot_only and not args.episode:
            raise ValueError("--snapshot-only requires --episode with a saved, accepted initial snapshot.")
        self.viewer, self.args = viewer, args
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=True)
        if args.episode and getattr(args, "catalog", None) is not None:
            raise ValueError("--catalog cannot override a saved --episode; replay uses the recorded cable configs.")
        generator = None if args.episode else EpisodeGenerator(args.config, catalog=getattr(args, "catalog", None))
        self.record = (
            EpisodeRecord.load(args.episode)
            if args.episode
            else generator.generate(self.scene_name, args.seed, difficulty=args.difficulty)
        )
        if self.record.data["scene"] != self.scene_name:
            raise ValueError("Episode scene does not match this demo.")
        initial_state = args.initial_state
        if initial_state is None and args.episode:
            saved = Path(args.episode).parent / "initial.npz"
            initial_state = str(saved) if saved.exists() else None
        if args.snapshot_only and (
            initial_state is None
            or not Path(initial_state).is_file()
            or self.record.data["validation"]["status"] != "physics_initialized"
        ):
            raise ValueError(
                "Snapshot-only replay requires an accepted episode and its existing initial.npz; no initialization will run."
            )
        if initial_state is None and (self.output / "initial.npz").exists() and (self.output / "initial.json").exists():
            previous = json.loads((self.output / "initial.json").read_text())
            if (
                previous.get("episode_fingerprint") == self.record.fingerprint
                or previous.get("physics_fingerprint") == self.record.physics_fingerprint
            ) and (
                self.scene_name != "routing"
                or (
                    previous.get("routing_dynamics_version") == _ROUTING_DYNAMICS_VERSION
                    and previous.get("initialization_status") == "physics_initialized"
                    and previous.get("routing_rest", {}).get("passed")
                )
            ):
                initial_state = str(self.output / "initial.npz")
        self.record.save(self.output / "episode.json")
        resolution = (
            generator.resolve_config(self.scene_name, difficulty=args.difficulty)
            if generator is not None
            else self.record.data.get("resolved_config")
        )
        if resolution is not None:
            (self.output / "resolved_config.json").write_text(
                json.dumps({**resolution, "sampled_wire_count": len(self.record.data["wires"])}, indent=2) + "\n"
            )
        for attempt in range(args.initialization_attempts):
            try:
                self.runtime = EpisodeRuntime(
                    self.record,
                    device=args.device,
                    initialize=not args.snapshot_only,
                    initial_state=initial_state,
                    initialization_observer=initialization_observer,
                )
                if self.record.data["validation"]["status"] != "physics_initialized":
                    raise ValueError("Episode demo requires an accepted physical initialization.")
                break
            except (ValueError, RuntimeError) as exc:
                self.record.data["validation"].update(status="initialization_rejected", error=str(exc))
                self.record.save(self.output / f"rejected_{attempt:03d}.json")
                if args.episode or initial_state or attempt + 1 == args.initialization_attempts:
                    self.record.save(self.output / "episode.json")
                    raise
                seeds = self.record.data["sub_seeds"]
                self.record = generator.generate(
                    self.scene_name,
                    args.seed,
                    difficulty=args.difficulty,
                    sub_seeds={**seeds, "initialization": seeds["initialization"] + 1},
                )
        self.record.save(self.output / "episode.json")
        self.selected, self.fraction, self.desired_angle = 0, 0.5, 0.8
        self.frame, self.playing, self.show_goal = 0, True, args.show_goal
        self.last_model, self.last_cuts = None, 0
        self.message = (
            "Right-drag cable/plug." if self.scene_name == "routing" else "Select material coordinate to aim scissors."
        )
        self.replay = json.loads(Path(args.actions).read_text()) if args.actions else []
        self.action_index = 0
        self.start_time = self.runtime.time
        self.picking = None
        self.scene = self
        self._refresh_viewer()
        self._init_interaction()
        self.sequence = None
        auto_extract = args.auto_extract
        if auto_extract is None:
            auto_extract = (
                self.record.data["generator_config"].get("reference_controller", {}).get("auto_extract", True)
            )
        if self.scene_name == "removal" and self.runtime.robots and auto_extract and not args.actions:
            self.start_sequence(playing=not args.start_paused)
        if hasattr(viewer, "register_ui_callback"):
            viewer._episode_active = self
            if not getattr(viewer, "_episode_panel_installed", False):

                def panel(ui):
                    active = viewer._episode_active
                    if active is not None and active.model is viewer.model:
                        active._panel(ui)

                viewer.register_ui_callback(panel, position="panel")
                viewer._episode_panel_installed = True
        self.runtime.save_state(self.output, "initial")
        if self.renderers and args.capture:
            self.render()

    @property
    def model(self):
        return self.runtime.asset.model

    @property
    def state(self):
        return self.runtime.asset.state

    @property
    def state_0(self):
        return self.state

    def _refresh_viewer(self):
        if self.last_model is self.model:
            return
        first_model = self.last_model is None
        self._release_mouse()
        self.model.bvh_build_shapes(self.state, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)
        self.viewer.set_model(self.model)
        self.picking = getattr(self.viewer, "picking", None)
        if self.picking:
            settings = self.picking.pick_state.numpy()
            settings["pick_stiffness"], settings["pick_damping"], settings["pick_max_acceleration"] = 4.0, 0.12, 4.0
            self.picking.pick_state.assign(settings)
        self.owner = np.full(self.model.body_count, -1)
        for i, view in enumerate(self.runtime.views):
            self.owner[view.rod_bodies + view.plug_bodies] = i
        self.renderers = (
            []
            if self.args.viewer == "null"
            else [
                CableRenderer(
                    self.viewer,
                    view,
                    CableCutSurface(controller) if self.runtime.tool else CableSurface(view),
                    prefix=wire["id"],
                    render_table=False,
                )
                for view, controller, wire in zip(
                    self.runtime.views, self.runtime.controllers, self.record.data["wires"], strict=True
                )
            ]
        )
        if self.runtime.bench:
            self.runtime.bench.uploaded = False
        self.last_model = self.model
        self.table_uploaded = False
        if first_model and hasattr(self.viewer, "camera"):
            camera = self.record.data["camera"]
            resolution = camera["resolution_px"]
            self.viewer.renderer.window.set_size(resolution, resolution)
            self.viewer.renderer.resize(resolution, resolution)
            self.viewer.set_camera(pos=wp.vec3(camera["position_m"]))
            self.viewer.camera.look_at(camera["target_m"])
            self.viewer.camera.fov = camera["fov_deg"]
            self.viewer.camera.near = camera["near_m"]
            env, renderer = self.record.data["environment"], self.viewer.renderer
            renderer.exposure = env["exposure"]
            renderer.sky_upper = tuple(env["background"])
            renderer.sky_lower = tuple(env["background"])
            renderer._light_color = tuple(env["light_color"])
            direction = np.asarray(env["light_direction"])
            renderer._sun_direction = direction / np.linalg.norm(direction)
            if self.args.camera != "sampled":
                self.set_camera(self.args.camera)

    def set_camera(self, name):
        if not hasattr(self.viewer, "camera"):
            return
        if name == "sampled":
            camera = self.record.data["camera"]
            position, target, fov = camera["position_m"], camera["target_m"], camera["fov_deg"]
        elif name in ("overview", "oblique"):
            position = (1.25, -1.60, 2.05) if self.scene_name == "routing" else (0.45, -2.95, 1.65)
            target, fov = (0, 0.03, 0.95), 43
        else:
            z = self.record.data["generator_config"]["table_height_m"]
            if name in ("overhead", "top"):
                position, target, fov = (0, -0.01, z + 2.5), (0, -0.01, z), 43
            else:
                position, target, fov = (0.60, -0.85, z + 0.55), (-0.03, -0.12, z + 0.13), 43
        self.viewer.camera.up_axis = 1 if name in ("overhead", "top") else 2
        self.viewer.set_camera(pos=wp.vec3(position))
        self.viewer.camera.look_at(target)
        self.viewer.camera.fov = fov

    def pick(self, state, start, direction):
        self.picking.pick(state, start, direction)
        if self.picking.is_picking():
            body = int(self.picking.pick_body.numpy()[0])
            if self.owner[body] < 0:
                self.picking.release()

    def _select_instance(self, index):
        if index >= 0:
            self.selected = index

    def reset_instances(self):
        self._release_mouse()
        self.runtime = EpisodeRuntime(self.record, device=self.args.device, initial_state=self.output / "initial.npz")
        self.sequence = None
        self.last_cuts, self.captured_initial, self.saved_success, self.action_index = 0, False, False, 0
        self.last_model, self.start_time, self.frame = None, self.runtime.time, 0
        self._refresh_viewer()

    def apply_action(self, action):
        kind = action["action"]
        if self.runtime.tool is None and kind in ("aim_scissors", "scissors", "shear", "tool_pose"):
            raise ValueError("The routing scene has no scissors or cutting actions.")
        if kind == "aim_scissors":
            self.runtime.aim_scissors(action["wire_index"], action["s_m"])
            self.desired_angle = 0.8
        elif kind == "scissors":
            self.desired_angle = float(action["angle_rad"])
        elif kind == "shear":
            self.desired_angle = float(action.get("angle_rad", -0.2))
            self.runtime.tool.command(angle=self.desired_angle)
        elif kind == "tool_pose":
            if self.runtime.robots and self.runtime.robots.wrist_cutter:
                self.runtime.robots.command_pose(1, action["pose_m_xyzw"])
            else:
                self.runtime.tool.command(mount_pose=action["pose_m_xyzw"])
        elif kind == "robot_pose":
            self.runtime.robots.command_pose(action["arm_index"], action["pose_m_xyzw"])
        elif kind == "robot_gripper":
            index = action["arm_index"]
            if not 0 <= index < len(self.runtime.robots.arms) or not 0 <= action["opening_m"] <= 0.04:
                raise ValueError("Require a valid arm index and gripper opening in [0, 0.04] m.")
            if not self.runtime.robots.arms[index].gripper:
                raise ValueError("The selected arm carries scissors, not fingers.")
            self.runtime.robots.commands[index][-2:] = action["opening_m"]
        elif kind == "grasp":
            self.runtime.grasp(action["wire_index"], action["s_m"], action["target_m"])
        elif kind == "release":
            self.runtime.holding = None
        else:
            raise ValueError(f"Unknown action {kind!r}.")

    def start_sequence(self, *, playing=True):
        from cable_sim.examples.cable._episode_removal_sequence import EpisodeRemovalSequence  # noqa: PLC0415

        self.sequence = EpisodeRemovalSequence(self.runtime)
        self.sequence.playing = playing and self.sequence.failure is None

    def step(self):
        if not self.playing:
            return
        if self.sequence and self.sequence.playing:
            previous = [arm.q.copy() for arm in self.runtime.robots.arms]
            try:
                self.sequence.plan_frame()
            except (ValueError, RuntimeError) as exc:
                self.sequence.failure = f"Reference controller paused: {exc}"
                self.sequence.playing = False
                self.desired_angle = 0.8
                self.runtime.robots.commands = [q.copy() for q in previous]
                for arm, q in zip(self.runtime.robots.arms, previous, strict=True):
                    arm.q = q
                    arm.ik_q.assign(q[None])
                    arm.fk(q)
            if self.sequence.playing:
                self.desired_angle = getattr(self.sequence, "desired_angle", 0.8)
        elapsed = self.runtime.time - self.start_time
        while self.action_index < len(self.replay) and self.replay[self.action_index]["time_s"] <= elapsed:
            action = self.replay[self.action_index]
            self.apply_action(action)
            self.runtime.actions.append(action)
            self.action_index += 1
        tool = self.runtime.tool
        if tool:
            tool.command(angle=tool.angle + float(np.clip(self.desired_angle - tool.angle, -0.035, 0.035)))
        count = self.runtime.settings["substeps"]
        if (
            (tool is not None and tool.angle < 0.79 and tool.mount_pose[2] > 0)
            or self.runtime.holding
            or (self.picking and self.picking.is_picking())
        ):
            count = max(count, 128)
        for _ in range(count):
            self.runtime.step(1 / (60 * count), forces=lambda a: self.viewer.apply_forces(a.state))
        self.runtime.monitor.update(self.runtime, 1 / 60)
        self.runtime.asset.solver.check_cosserat_status()
        if self.sequence and self.runtime.robots.message.startswith("Motion stopped"):
            self.sequence.playing = False
            self.sequence.failure = self.runtime.robots.message
        self._refresh_viewer()
        self.frame += 1

    def render(self):
        self.viewer.begin_frame(self.runtime.time)
        self.viewer.log_state(self.state)
        if self.renderers:
            poses = self.state.body_q.numpy()
            for renderer in self.renderers:
                renderer.render(poses)
            if self.runtime.bench:
                self.runtime.bench.render(self.viewer)
            elif self.runtime.robots and self.runtime.robots.workcell:
                self.runtime.robots.workcell.render(self.renderers[0], self.model)
            elif not self.table_uploaded:
                env = self.record.data["environment"]
                points, triangles = box_mesh([0.75, 0.55, 0.02])
                points[:, 2] += self.record.data["generator_config"]["table_height_m"] - 0.02
                self.renderers[0]._mesh(
                    "table",
                    points,
                    triangles,
                    normals(points, triangles),
                    {"color": env["table_color"], "roughness": env["table_roughness"]},
                )
                self.table_uploaded = True
            task = self.record.data["task"]
            if self.record.data["scene"] == "routing":
                p = np.asarray(task["target_polyline_m"])
                if self.show_goal:
                    self.viewer.log_lines(
                        "task/goal",
                        wp.array(p[:-1], dtype=wp.vec3, device=self.viewer.device),
                        wp.array(p[1:], dtype=wp.vec3, device=self.viewer.device),
                        (0.1, 0.9, 0.2),
                    )
                else:
                    self.viewer.log_lines("task/goal", None, None, (0.1, 0.9, 0.2))
            elif self.show_goal:
                lo, hi = np.asarray(task["collection_bounds_m"])
                p = np.array(
                    [
                        [lo[0], lo[1], lo[2] + 0.001],
                        [hi[0], lo[1], lo[2] + 0.001],
                        [hi[0], hi[1], lo[2] + 0.001],
                        [lo[0], hi[1], lo[2] + 0.001],
                    ]
                )
                self.viewer.log_lines(
                    "task/collection",
                    wp.array(p, dtype=wp.vec3, device=self.viewer.device),
                    wp.array(np.roll(p, -1, axis=0), dtype=wp.vec3, device=self.viewer.device),
                    (0.1, 0.9, 0.2),
                )
            else:
                self.viewer.log_lines("task/collection", None, None, (0.1, 0.9, 0.2))
        self.viewer.end_frame()
        if not getattr(self, "captured_initial", False) and self.args.capture and self.renderers:
            self.capture("before")
            self.captured_initial = True
        if len(self.runtime.events) > self.last_cuts:
            self.runtime.save_state(self.output, f"cut_{len(self.runtime.events):03d}")
            if self.args.capture and self.renderers:
                self.capture(f"cut_{len(self.runtime.events):03d}")
            self.last_cuts = len(self.runtime.events)
        if self.runtime.monitor.result["success"] and not getattr(self, "saved_success", False):
            self.runtime.save_state(self.output, "removed" if self.scene_name == "removal" else "routed")
            if self.args.capture and self.renderers:
                self.capture("success")
            self.saved_success = True

    def capture(self, name):
        from PIL import Image  # noqa: PLC0415

        # Data images exclude task overlays. Restore them on the next UI frame.
        goal = self.show_goal
        self.show_goal = False
        if self.scene_name == "routing":
            self.viewer.log_lines("task/goal", None, None, (0.1, 0.9, 0.2))
        else:
            self.viewer.log_lines("task/collection", None, None, (0.1, 0.9, 0.2))
        self.viewer.begin_frame(self.runtime.time)
        self.viewer.end_frame()
        rgb, _, camera = read_rgbd(self.viewer)
        Image.fromarray(rgb).save(self.output / f"{name}_rgb.png")
        (self.output / f"{name}_camera.json").write_text(json.dumps(camera, indent=2) + "\n")
        self.show_goal = goal

    def gui(self, ui):
        # Register task controls as a visible panel, as the original robot demo does.
        pass

    def _panel(self, ui):
        ui.text(f"{self.scene_name} / seed {self.record.data['seed']} / {self.record.data['difficulty']}")
        ui.text("Targets: " + ", ".join(self.record.data["task"]["target_ids"]))
        if self.scene_name == "removal" and self.runtime.robots:
            if self.sequence is None and ui.button("Start extract / cut / deposit"):
                self.start_sequence()
            if self.sequence:
                _, self.sequence.playing = ui.checkbox("Run extract / cut / deposit", self.sequence.playing)
                if ui.button("Resume automatic sequence"):
                    self.sequence.playing = True
                ui.text_wrapped(self.sequence.failure or self.sequence._phase())
                ui.text_wrapped("A completed robot attempt still requires all target fragments in collection.")
        _, self.selected = ui.slider_int("Cable", self.selected, 0, len(self.runtime.views) - 1)
        _, self.fraction = ui.slider_float("Material fraction", self.fraction, 0.04, 0.96)
        material_s = self.fraction * self.runtime.controllers[self.selected].topology.length
        if ui.button("Grab / lift selected point"):
            if self.sequence:
                self.sequence.playing = False
            point, _ = self.runtime.section(self.selected, material_s)
            self.runtime.grasp(self.selected, material_s, point + np.array([0, 0, 0.18]))
        if self.scene_name == "removal" and ui.button("Move grasp to collection"):
            if self.sequence:
                self.sequence.playing = False
            lower, upper = np.asarray(self.record.data["task"]["collection_bounds_m"])
            target = (lower + upper) / 2
            target[2] = lower[2] + 0.03
            self.runtime.grasp(self.selected, material_s, target)
        if ui.button("Release grasp"):
            self.runtime.holding = None
            self.runtime.actions.append({"time_s": self.runtime.time - self.start_time, "action": "release"})
        if self.runtime.tool:
            if ui.button("Aim open scissors"):
                if self.sequence:
                    self.sequence.playing = False
                length = self.runtime.controllers[self.selected].topology.length
                try:
                    self.runtime.aim_scissors(self.selected, self.fraction * length)
                    self.desired_angle = 0.8
                except ValueError as exc:
                    self.message = str(exc)
            if ui.button("Close shear"):
                if self.sequence:
                    self.sequence.playing = False
                self.desired_angle = -0.2
                self.runtime.tool.command(angle=self.desired_angle)
                self.runtime.actions.append(
                    {"time_s": self.runtime.time - self.start_time, "action": "shear", "angle_rad": self.desired_angle}
                )
            changed, self.desired_angle = ui.slider_float("Blade opening (rad)", self.desired_angle, -0.2, 0.8)
            if changed:
                if self.sequence:
                    self.sequence.playing = False
                self.runtime.actions.append(
                    {
                        "time_s": self.runtime.time - self.start_time,
                        "action": "scissors",
                        "angle_rad": self.desired_angle,
                    }
                )
        _, self.playing = ui.checkbox("Advance physics", self.playing)
        _, self.show_goal = ui.checkbox("Show goal", self.show_goal)
        if self.show_goal:
            ui.text_wrapped("Green lines show task goals only; they have no collision or dynamics.")
        if ui.button("Workcell camera"):
            self.set_camera("overview")
        ui.same_line()
        if ui.button("Sampled camera"):
            self.set_camera("sampled")
        if self.runtime.robots:
            previous = [q.copy() for q in self.runtime.robots.commands]
            self.runtime.robots.gui(ui)
            if self.sequence and any(
                not np.array_equal(a, b) for a, b in zip(previous, self.runtime.robots.commands, strict=True)
            ):
                self.sequence.playing = False
        if ui.button("Save state / RGB"):
            self.runtime.save_state(self.output, f"manual_{self.frame:06d}")
            if self.renderers:
                self.capture(f"manual_{self.frame:06d}")
        ui.text(json.dumps(self.runtime.monitor.result, ensure_ascii=False))
        ui.text(self.message)

    def test_final(self):
        diagnostics = self.runtime.diagnostics()
        if not diagnostics["finite"]:
            raise AssertionError("Episode state is not finite.")

    def save_report(self):
        self.runtime.save_state(self.output, "final")
        self.record.data["runtime"] = {
            "result": self.runtime.monitor.result,
            "events": self.runtime.events,
            "actions": self.runtime.actions,
            "fingerprint": self.record.fingerprint,
            "robots": self.runtime.robots.snapshot() if self.runtime.robots else None,
            "reference_controller": self.sequence.report() if self.sequence else None,
        }
        if self.args.actions or (self.sequence and self.sequence.attempted):
            result = self.runtime.monitor.result
            complete = self.action_index == len(self.replay) if self.args.actions else self.sequence.finished
            failed = result["failure"] or (self.sequence and self.sequence.failure)
            self.record.data["validation"]["reference_execution"] = (
                "passed" if result["success"] else ("failed" if failed or complete else "incomplete")
            )
        self.record.data["validation"]["task_feasibility"] = execution_feasibility(self.record.data["validation"])
        self.record.save(self.output / "episode.json")

    @classmethod
    def create_parser(cls):
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=1000000)
        parser.add_argument("--seed", type=int, default=101)
        parser.add_argument("--difficulty", choices=("simple", "medium", "complex"), default="simple")
        parser.add_argument("--config")
        parser.add_argument(
            "--catalog", help="Catalog directory or cable_templates for newly sampled episodes."
        )
        parser.add_argument("--start-paused", action="store_true", help="Pause the robot sequence on startup.")
        parser.add_argument(
            "--auto-extract",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override the profile's automatic extract/cut setting (legacy default: enabled).",
        )
        parser.add_argument("--show-goal", action="store_true", help="Show nonphysical green task overlays.")
        parser.add_argument(
            "--camera", choices=("sampled", "overview", "oblique", "work", "overhead", "top"), default="sampled"
        )
        parser.add_argument("--initialization-attempts", type=int, default=4)
        parser.add_argument("--episode", help="Replay resolved episode JSON.")
        parser.add_argument(
            "--snapshot-only",
            action="store_true",
            help="Require an accepted saved initial state; never initialize a new scene.",
        )
        parser.add_argument(
            "--initial-state", help="Restore a compatible uncut NPZ exactly; --episode also finds sibling initial.npz."
        )
        parser.add_argument("--actions", help="Timed JSON actions; verification uses actual task conditions.")
        parser.add_argument(
            "--capture", action="store_true", help="Capture RGB and camera, without segmentation annotations."
        )
        parser.add_argument("--output", default=f"../runs/episode_{cls.scene_name}")
        return parser


def run_dual_arm_demo(preset, scene_name):
    """Route the original demo commands through episodes; retain explicit presets."""
    if "--preset" in sys.argv:
        sys.argv.remove("--preset")
        example_type = preset
    else:

        class RandomExample(EpisodeDemo):
            pass

        RandomExample.scene_name = scene_name
        example_type = RandomExample
    parser = example_type.create_parser()
    parser.add_argument("--preset", action="store_true", help="Run the original fixed-layout demonstration.")
    viewer, args = newton.examples.init(parser)
    example = example_type(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        active = getattr(viewer, "_tangled_active", example) if example_type is preset else example
        if active is not None:
            active.save_report()
