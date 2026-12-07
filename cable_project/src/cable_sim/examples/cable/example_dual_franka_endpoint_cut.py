# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Find an exposed connector with SAM3, pull with feedback, and cut locally.

Experimental RGB-D workcell integration. SAM3 runs in its existing isolated
environment at acquisition; depth is an ideal simulated sensor. Force and grip
feedback use the contacting physics model as a virtual sensor. The original
workcell's registered target is retained; association is checked, never snapped
to a known grasp position. No full cable segmentation is required.
"""

import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw
from scipy.optimize import lsq_linear

import newton.examples
import newton.viewer
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.examples.cable._endpoint_perception import (
    PullMonitor,
    endpoint_candidates,
    image_digest,
    local_cut_observation,
    project,
    read_rgbd,
)
from cable_sim.examples.cable.example_dual_franka_cable_cut import Example as MotionExample
from cable_sim.examples.cable.example_dual_franka_cable_cut import _smooth
from cable_sim.examples.cable.example_dual_franka_tangled_cut import Example as TangledExample
from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation


class Example(TangledExample):
    """Experimental endpoint acquisition and force-limited extract/cut loop."""

    def __init__(self, viewer, args):
        previous = getattr(viewer, "_tangled_active", None)
        if previous is not None:
            previous.save_report()
            viewer._tangled_active = None
            del previous
            gc.collect()
        if args.viewer != "gl":
            raise ValueError("Endpoint perception requires --viewer gl (headless is supported).")
        if args.cycles != 1:
            raise ValueError("This endpoint observation executes one acquisition; use --cycles 1.")
        values = [
            args.pull_speed,
            args.pull_force_limit,
            args.resistance_threshold,
            args.stall_window,
            args.stall_progress,
            args.minimum_pull,
            args.maximum_pull,
            args.pull_timeout,
        ]
        if not np.isfinite(values).all() or min(values) <= 0 or args.maximum_pull <= args.minimum_pull:
            raise ValueError(
                "Pull parameters must be finite and positive, with maximum pull greater than minimum pull."
            )
        if not 0 < args.endpoint_threshold < 1:
            raise ValueError("Endpoint confidence threshold must be in (0, 1).")
        self.endpoint_active = False
        self.perception = {}
        self.local_observation = None
        self.local_observations = []
        self.pull_monitor = PullMonitor(args.resistance_threshold, args.stall_window, args.stall_progress)
        self.pull_feedback = {"blocked": False, "progress_m": None}
        self.outcome = "acquiring_endpoint"
        self.pull_start_time = None
        self.free_since = None
        self.sensor_count = 0
        self.sensor_dir = Path(args.perception_output)
        self.sensor_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(viewer, args)
        rgb, depth, camera = self._sensor("acquisition")
        self._acquire(rgb, depth, camera)
        self.endpoint_active = True
        self.pull_position = self.pickup.copy()
        self.pull_origin = self.pickup.copy()
        self.pull_direction = self.raised - self.pickup
        self.pull_direction /= np.linalg.norm(self.pull_direction)
        self.outcome = "approach"
        self.left.solve(np.r_[self.pickup + np.array([0, 0, 0.11]), self.hand_rotation], iterations=200)
        self._place_initial_robots()
        self.approach_from = self.left.tcp().copy()
        self.history, self.poses = [], []
        self._record()

    def _begin_cycle(self):
        """Initialize at a fixed robot ready pose before any visual acquisition."""
        self.grasp_end_index, self.grasp_s = 0, 0.0
        self.pickup = np.array([-0.28, -0.22, self.table_z + 0.00925])
        self.hand_rotation = _hand_rotation([1, 0, 0])
        self.closed_finger = 0.003
        self.grasp_offset = np.array([0, 0, -0.004])
        self.initial_grasp_height = self.table_z + 0.00525
        self.approach_from = self.left.tcp().copy()
        self.grasp_confirmed = False
        self.raised = self.pickup + np.array([0.04, -0.12, self.args.lift_height])
        self.deposit = np.array([-0.44, -0.26, self.table_z + 0.13])
        self.cut_pose = self.open_from = self.open_angle = self.cut_roll = None
        self.cut_normal_sign, self.scissor_paths = 1, None
        self.scissor_offset = np.zeros_like(self.right.q)
        self.cut_closing, self.phase_delay = False, 0.0
        self.blocked_since = None
        self.cycle_start = self.motion_time
        self.cycle_events_start = len(self.cutting.events)
        self.cycles.append(
            {
                "cycle": 1,
                "grasp_s_m": None,
                "grasp_connector": "unassigned before vision",
                "closed_finger_m": None,
                "planned_cut_s_m": None,
                "pickup_m": None,
                "start_s": self.motion_time,
            }
        )

    def _sensor(self, name=None):
        previous = self.args.camera
        self.args.camera = "overhead"
        self._camera()
        if self.endpoint_active:
            self.viewer.camera.fov = 65
        self._preview()
        rgb, depth, camera = read_rgbd(self.viewer)
        self.args.camera = previous
        self._camera()
        self.sensor_count += 1
        if name:
            directory = self.sensor_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(directory / "rgb.png")
            np.save(directory / "depth_m.npy", depth)
            camera["image_sha256"] = image_digest(directory / "rgb.png")
            camera["scene"] = self.scene
            camera["settings"] = vars(self.args)
            (directory / "camera.json").write_text(json.dumps(camera, indent=2, ensure_ascii=False) + "\n")
        return rgb, depth, camera

    def _acquire(self, rgb, depth, camera):
        directory = self.sensor_dir / "acquisition"
        result_dir = Path(self.args.sam3_results) if self.args.sam3_results else directory / "sam3"
        if not self.args.sam3_results:
            root = Path(__file__).resolve().parents[4]
            python = Path(os.environ.get("SAM3_PYTHON", root.parent / ".venv-sam3/bin/python"))
            if not python.is_file():
                raise FileNotFoundError("Run scripts/setup_cable_sam3.sh before this example.")
            command = [
                str(python),
                str(root / "scripts/segment_tangled_sam3.py"),
                "--input",
                str(directory / "rgb.png"),
                "--output",
                str(result_dir),
                "--weights-dtype",
                "backbone-bfloat16",
                "--threshold",
                str(self.args.endpoint_threshold),
                "--prompts",
                "cable connector",
                "connector",
                "cable end",
            ]
            bounds = project([[-0.34, 0.08, self.table_z], [-0.07, -0.35, self.table_z]], camera)
            low = np.maximum(np.floor(bounds.min(axis=0)).astype(int), 0)
            high = np.minimum(np.ceil(bounds.max(axis=0)).astype(int), [rgb.shape[1], rgb.shape[0]])
            command.extend(["--crop", *map(str, [*low, *high])])
            with (directory / "sam3.log").open("w") as log:
                environment = os.environ.copy()
                environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
                device = self.model.device
                threshold = wp.get_mempool_release_threshold(device) if device.is_cuda else None
                if threshold is not None:
                    # Let the separate inference process use unused Warp pool
                    # reservations, including allocations from a previous Reset.
                    gc.collect()
                    wp.set_mempool_release_threshold(device, 0)
                    wp.synchronize_device(device)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
                try:
                    while process.poll() is None:
                        self._loading("SAM3: finding exposed connectors...")
                        # Keep window events live while the independent model loads.
                        self._preview()
                        time.sleep(0.05)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
                    if threshold is not None:
                        wp.set_mempool_release_threshold(device, threshold)
                if process.returncode:
                    raise RuntimeError(f"SAM3 acquisition failed; inspect {directory / 'sam3.log'}")
        result = json.loads((result_dir / "results.json").read_text())
        if result["input_sha256"] != camera["image_sha256"]:
            raise ValueError("Cached SAM3 results do not match this acquisition image; rerun without --sam3-results.")
        self.perception = endpoint_candidates(
            result_dir, rgb, depth, camera, table_z=self.table_z, threshold=self.args.endpoint_threshold
        )
        self.perception.update(
            input_sha256=camera["image_sha256"],
            sam3_results=str(result_dir.resolve()),
            model=result["model"],
            checkpoint_sha256=result["checkpoint_sha256"],
            coordinate_source="SAM3 mask + rendered RGB-D; no known connector pose used for the command.",
        )
        (directory / "endpoint_plan.json").write_text(json.dumps(self.perception, indent=2) + "\n")
        selected = self.perception["selected"]
        if selected is None:
            raise RuntimeError("SAM3 found no depth-supported accessible connector; no ground-truth fallback.")
        visual = np.array(selected["grasp_center_m"])
        # Associate the physical grasp site with an existing registered strand.
        # This is a simulator sensor adapter, not an input to visual ranking or
        # a correction of the predicted grasp centre/orientation.
        poses = self.asset.state.body_q.numpy()
        associations = []
        for index, body in enumerate(self.asset.plug_bodies):
            center = poses[body, :3] + rotate(poses[body, 3:], [0, 0, -0.009])
            associations.append((np.linalg.norm(center - visual), 0, index, center))
        for wire, (asset, bodies) in enumerate(zip(self.bundle.assets, self.bundle.bodies, strict=True), 1):
            for end, body in enumerate(bodies[asset.plug_bodies]):
                center = poses[body, :3] + rotate(poses[body, 3:], [0, 0, -0.009])
                associations.append((np.linalg.norm(center - visual), wire, end, center))
        distance, wire, end, _ = min(associations, key=lambda value: value[0])
        if distance > 0.015 or wire != 0:
            raise RuntimeError(
                "Visual endpoint does not associate with the registered cut strand; acquisition rejected."
            )
        self.grasp_end_index = end
        self.grasp_s = 0.0 if end == 0 else self.wires[0]["length_m"]
        self.pickup = visual.copy()
        self.pickup[2] = max(self.pickup[2], self.table_z + 0.00925)
        self.hand_rotation = _hand_rotation(selected["axis_world"])
        # Inflate width for pixel sampling, then allow the soft pads to compress.
        self.closed_finger = max(0.0005, selected["housing_width_m"] * 0.35 - 0.0002)
        self.grasp_offset = rotate(inverse(self.hand_rotation), visual - self.pickup)
        self.initial_grasp_height = visual[2]
        self.raised = self.pickup + np.array([0.04, -0.12, self.args.lift_height])
        self.cycles[-1].update(
            pickup_m=self.pickup.tolist(),
            grasp_s_m=self.grasp_s,
            grasp_connector="visually selected connector (type classification not required)",
            closed_finger_m=self.closed_finger,
            planned_cut_s_m=None,
            visual_binding_error_m=float(distance),
            physical_association_end=end,
        )
        preview = Image.fromarray(rgb)
        draw = ImageDraw.Draw(preview)
        for candidate in self.perception["candidates"]:
            x, y = candidate["pixel_xy"]
            color = "lime" if candidate is selected else "orange"
            draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=color, width=3)
            draw.text((x + 17, y - 12), f"{candidate['score']:.2f}", fill=color)
        draw.text((20, 20), "SAM3 exposed endpoint -> RGB-D grasp (green)", fill="black")
        preview.save(directory / "selected_endpoint.png")
        print(json.dumps({"endpoint_selected": selected, "binding_error_m": float(distance)}), flush=True)

    def _observe_cut(self, *, save=False):
        name = f"local_cut_{len(self.local_observations):03d}" if save else None
        rgb, depth, camera = self._sensor(name)
        # After the contact grasp is confirmed, TCP plus the acquired housing
        # offset serves as a local endpoint tracker. Slip remains independently
        # checked against contact/physical connector feedback.
        tcp = self.left.tcp()
        grasp = tcp[:3] + rotate(tcp[3:], self.grasp_offset)
        observation = local_cut_observation(rgb, depth, camera, grasp, table_z=self.table_z)
        if observation is not None:
            observation["motion_time_s"] = self.motion_time
            self.local_observation = observation
            self.local_observations.append(observation)
            if save:
                directory = self.sensor_dir / name
                (directory / "observation.json").write_text(json.dumps(observation, indent=2) + "\n")
                preview = Image.fromarray(rgb)
                draw = ImageDraw.Draw(preview)
                x, y = project([observation["point_m"]], camera)[0]
                draw.ellipse((x - 12, y - 12, x + 12, y + 12), outline="red", width=3)
                draw.text((20, 20), "Local RGB-D cut site; no cable identity / arclength lookup", fill="black")
                preview.save(directory / "cut_point.png")
        return observation

    def _section(self, s):
        if not self.endpoint_active:
            return super()._section(s)
        if self.local_observation is None:
            raise RuntimeError("No visible isolated strand authorizes a local cut.")
        return np.array(self.local_observation["point_m"]), np.array(self.local_observation["tangent"])

    def _commands(self, t, *, lifted=None):
        left, right, opening, angle = super()._commands(t, lifted=lifted)
        if self.endpoint_active:
            u = self._cycle_time(t)
            if self.grasp_end <= u < self.deposit_start:
                left[:3] = self.pull_position
            elif u >= self.deposit_start:
                f = _smooth((u - self.deposit_start) / (self.deposit_end - self.deposit_start))
                left[:3] = (1 - f) * self.pull_position + f * self.deposit
                left[2] += 0.12 * _smooth((u - self.release_end) / 0.7)
        return left, right, opening, angle

    def _solve_arm_goals(self, left_pose, right_pose, opening):
        previous_left, previous_right = self.left.q.copy(), self.right.q.copy()
        left, right = super()._solve_arm_goals(left_pose, right_pose, opening)
        if np.linalg.norm(self.left.tcp()[:3] - left_pose[:3]) > 0.005 or np.max(np.abs(left - previous_left)) > 0.15:
            self.failure = "Grasp-arm IK tracking limit; motion paused before a discontinuous command."
            self.outcome, self.playing = "workspace_limit", False
            self.left.q, self.right.q = previous_left, previous_right
            self.left.ik_q.assign(previous_left[None])
            self.right.ik_q.assign(previous_right[None])
            self.left.fk(previous_left)
            self.right.fk(previous_right)
            return previous_left, previous_right
        return left, right

    def _solve_grasp_goal(self, pose, opening):
        if not self.grasp_confirmed:
            return super()._solve_grasp_goal(pose, opening)
        # A bounded differential step preserves the elbow branch near a
        # singularity. An unconstrained IK re-solve can flip that branch even
        # when the requested Cartesian pull moves less than a millimetre.
        lower = self.left.model.joint_limit_lower.numpy()[:7]
        upper = self.left.model.joint_limit_upper.numpy()[:7]
        seed = self.left.q.copy()
        seed[:7] = np.clip(seed[:7], lower, upper)
        seed[-2:] = opening
        self.left.fk(seed)
        origin = self.left.tcp()
        jacobian = np.zeros((6, 7))
        for index in range(7):
            delta = 0.001 if seed[index] + 0.001 <= upper[index] else -0.001
            probe = seed.copy()
            probe[index] += delta
            self.left.fk(probe)
            actual = self.left.tcp()
            rotation = multiply(actual[3:], inverse(origin[3:]))
            jacobian[:3, index] = (actual[:3] - origin[:3]) / delta
            jacobian[3:, index] = 0.04 * np.sign(rotation[3]) * rotation[:3] / delta
        rotation = multiply(pose[3:], inverse(origin[3:]))
        residual = np.r_[pose[:3] - origin[:3], 0.04 * np.sign(rotation[3]) * rotation[:3]]
        minimum = np.maximum(lower - seed[:7], -0.035)
        maximum = np.minimum(upper - seed[:7], 0.035)
        result = lsq_linear(
            np.vstack((jacobian, 0.001 * np.eye(7))), np.r_[residual, np.zeros(7)], bounds=(minimum, maximum), tol=1e-8
        )
        seed[:7] += result.x
        self.left.q = seed
        self.left.ik_q.assign(seed[None])
        self.left.fk(seed)
        return seed.copy()

    def _record(self):
        super()._record()
        if self.endpoint_active:
            self.history[-1].update(
                endpoint_outcome=self.outcome,
                pull_progress_m=float((self.left.tcp()[:3] - self.pull_origin) @ self.pull_direction),
                pull_feedback=self.pull_feedback.copy(),
                local_cut_observation=self.local_observation,
            )

    def step(self):
        started = time.perf_counter()
        u = self._cycle_time()
        if not self.playing:
            MotionExample.step(self)
            return
        row = self.history[-1]
        if u >= self.grasp_end and not self.grasp_confirmed:
            self.grasp_confirmed = (
                not self.args.no_grasp and row["grasp_pad_contacts"] == 2 and row["grasp_error_m"] < 0.012
            )
            if not self.grasp_confirmed:
                self.outcome = "grasp_failed"
                self.failure = "Visual grasp did not obtain two-pad contact; no pull or cut authorized."
                self.playing = False
                return
            self.pull_start_time = self.motion_time
            self.initial_grip_error = row["grasp_error_m"]
            self.last_stable_grip = self.motion_time
            self.outcome = "pulling"
        if self.grasp_confirmed and self.outcome == "pulling":
            force, _ = self._resistance()
            held = row["grasp_pad_contacts"] == 2 and row["grasp_error_m"] < 0.015
            if row["grasp_error_m"] > self.initial_grip_error + 0.0008 or not held:
                self.closed_finger = max(0.0005, self.closed_finger - 0.000075)
            if held:
                self.last_stable_grip = self.motion_time
            if not held:
                if row["grasp_error_m"] >= 0.012 or self.motion_time - self.last_stable_grip > 0.15:
                    self.failure = "Grasp slip/contact loss during pulling; cut inhibited."
                    self.outcome, self.playing = "slipped", False
                    return
            # Admittance command retains outward pull intent. At the configured
            # force ceiling, motion slows/stops instead of stretching indefinitely.
            fraction = np.clip((self.args.pull_force_limit - force) / 2.0, 0, 1) if held else 0.0
            self.pull_position += self.args.pull_speed * self.frame_dt * fraction * self.pull_direction
            progress = float((self.left.tcp()[:3] - self.pull_origin) @ self.pull_direction)
            self.pull_feedback = self.pull_monitor.update(self.motion_time, progress, force, held=held, pulling=True)
            if len(self.history) % 60 == 0:
                print(
                    json.dumps(
                        {
                            "pull_time_s": self.motion_time,
                            "force_N": force,
                            "progress_m": progress,
                            "feedback": self.pull_feedback,
                        }
                    ),
                    flush=True,
                )
            # Keep the extraction phase alive until feedback selects an outcome.
            if u >= self.extract_end - self.frame_dt:
                self.phase_delay += self.frame_dt
            if self.pull_feedback["blocked"] and progress >= self.args.minimum_pull:
                if self._observe_cut(save=True) is None:
                    self.failure = "Resistance detected but no isolated visible cut segment; cut inhibited."
                    self.outcome, self.playing = "no_local_cut_site", False
                    return
                self.cycles[-1]["cut_trigger"] = {
                    **self.pull_feedback,
                    "time_s": self.motion_time,
                    "elastic_tension_N": force,
                    "grasp_progress_m": progress,
                    "reason": "sustained_resistance_and_low_progress",
                    "progress_source": "Gripper encoder projection with contact/slip checks; virtual force from physics.",
                }
                self.cut_pose = self._aim_cut()
                if self.cut_pose is None:
                    return
                self.outcome = "positioning_local_cut"
                # Enter the checked scissor approach from its ready posture.
                self.phase_delay = self.motion_time - self.cycle_start - self.aim_start
            elif progress >= self.args.maximum_pull:
                self.outcome = "pull_travel_limit"
                self.failure = "Pull travel limit reached without confirmed blockage or complete extraction."
                self.playing = False
                return
            elif self.motion_time - self.pull_start_time >= self.args.pull_timeout:
                self.outcome = "pull_timeout"
                self.failure = "Pull timeout; no cut without sustained resistance and low progress."
                self.playing = False
                return
        u = self._cycle_time()
        if self.cut_pose is not None and not self.cutting.events:
            # Observe while the knife is still outside the local view. Once it
            # enters, retain the last valid observation of the stationary held wire.
            if u < self.aim_start + 0.7 and len(self.history) % 12 == 0:
                self._observe_cut()
            point, _ = self._section(None)
            self.cut_pose[:3] = point - 0.065 * rotate(self.cut_pose[3:], [1, 0, 0])
            if u >= self.aim_end and not self.cut_closing:
                self.phase_delay += self.frame_dt
        MotionExample.step(self)
        if self.history[-1]["arm_penetration_m"] > 0.001:
            self.failure, self.playing = "Cross-arm collision; motion paused.", False
        if self.cutting.events and self.outcome == "positioning_local_cut":
            self.outcome = "cut_and_deposit"
        if self._cycle_time() >= self.cycle_seconds:
            self.outcome = "complete" if self.cutting.events else "incomplete"
            self.playing = False
        self.history[-1]["endpoint_outcome"] = self.outcome
        self.step_seconds.append(time.perf_counter() - started)

    def _panel(self, ui):
        super()._panel(ui)
        if self.endpoint_active:
            selected = self.perception["selected"]
            ui.text(f"SAM3 endpoint {selected['score']:.2f}; candidates {len(self.perception['candidates'])}")
            ui.text(f"Endpoint feedback: {self.outcome}")
            progress = self.pull_feedback.get("progress_m")
            if progress is not None:
                ui.text(f"Progress in force window: {1000 * progress:.1f} mm")
            ui.text(f"Local depth observations: {len(self.local_observations)}")

    def test_final(self):
        if self.failure:
            raise AssertionError(self.failure)
        if not self.endpoint_active or not self.history:
            raise AssertionError("Missing actual visual acquisition.")
        if not all(row["finite"] for row in self.history):
            raise AssertionError("Nonfinite simulation state.")
        if self.outcome != "complete":
            raise AssertionError(f"Incomplete endpoint loop: {self.outcome}")
        if len(self.cutting.events) != 1 or not self.local_observations:
            raise AssertionError("Require one physically witnessed local cut.")
        if not self.cycles[0]["cut_trigger"]["blocked"]:
            raise AssertionError("Cut without sustained resistance and low progress.")
        if max(row["arm_penetration_m"] for row in self.history) > 0.001:
            raise AssertionError("Cross-arm penetration.")
        if max(abs(row["total_mass_kg"] - self.initial_mass) for row in self.history) > 2e-6:
            raise AssertionError("Cut changed total mass.")

    def save_report(self):
        super().save_report()
        if self.args.report:
            path = Path(self.args.report)
            report = json.loads(path.read_text())
            report["endpoint_perception"] = self.perception
            report["local_cut_observations"] = self.local_observations
            report["endpoint_outcome"] = self.outcome
            report["limitations"].extend(
                [
                    "Ideal rendered depth and simulated grip/axial-force sensors; no physical robot deployment.",
                    "One visual acquisition per run, associated with the existing registered cut strand; unsupported associations fail closed.",
                    "Progress is contact-validated gripper travel, not full cable unthreading length.",
                    "Successful cuts use local visible depth; the last observation is held while the blade occludes it.",
                ]
            )
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    @staticmethod
    def create_parser():
        parser = TangledExample.create_parser()
        parser.set_defaults(cycles=1, num_frames=1800, resistance_threshold=6.0)
        parser.add_argument("--perception-output", default="../runs/endpoint_pull_cut/live")
        parser.add_argument("--sam3-results", help="Replay actual inference only if its RGB SHA256 matches.")
        parser.add_argument("--endpoint-threshold", type=float, default=0.35)
        parser.add_argument("--pull-force-limit", type=float, default=8.0, help="Virtual pull force ceiling [N].")
        parser.add_argument("--pull-speed", type=float, default=0.06, help="Unresisted endpoint speed [m/s].")
        parser.add_argument("--stall-window", type=float, default=0.45)
        parser.add_argument("--stall-progress", type=float, default=0.003)
        parser.add_argument("--minimum-pull", type=float, default=0.10)
        parser.add_argument("--maximum-pull", type=float, default=0.40)
        parser.add_argument("--pull-timeout", type=float, default=15.0)
        parser.add_argument("--resolution", type=int, default=1024)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING if args.quiet else wp.LOG_INFO
    wp.set_device(args.device or ("cuda:0" if wp.is_cuda_available() else "cpu"))
    viewer = newton.viewer.ViewerGL(
        headless=args.headless, width=args.resolution, height=args.resolution, paused=args.paused, vsync=False
    )
    example = None
    try:
        example = Example(viewer, args)
        if args.headless:
            for _ in range(args.num_frames):
                example.step()
                if args.video:
                    example.render()
                if example.failure or example.outcome == "complete":
                    break
            print(
                json.dumps(
                    {"outcome": example.outcome, "failure": example.failure, "cuts": len(example.cutting.events)}
                ),
                flush=True,
            )
            if args.test:
                example.test_final()
        else:
            newton.examples.run(example, args)
    finally:
        active = getattr(viewer, "_tangled_active", example)
        if active is not None:
            active.save_report()
        viewer.close()
