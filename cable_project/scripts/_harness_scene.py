# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared simulation components for cable routing and Y-clip experiments."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.viewer
from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim._harness_cameras import HarnessCameraRecorder
from cable_sim._harness_randomization import apply_intrinsic_config, apply_material_sample, uses_independent_reference
from cable_sim._routing_geometry import rod_channel_span
from cable_sim.cable_library import CableLibrary
from cable_sim.connectors import SocketAsset
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface, _cpu_graphs_available
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable._routing_contact import CableContactCore, fixture_stiffness_for_resolution
from cable_sim.examples.cable._routing_dynamic import DynamicArms
from cable_sim.examples.cable._routing_initialization import (
    helper_grasp_pose,
    sample_random_placement,
    subdivide_placement,
)
from cable_sim.examples.cable._routing_resume import restore_routing_boundary
from cable_sim.examples.cable._routing_socket import measure_shell_engagement
from cable_sim.routing import RoutingBench, RoutingLayout

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "src/cable_sim/configs/routing/z_harness.json"
DEFAULT_CAMERA_CONFIG = ROOT / "src/cable_sim/configs/skills/harness_cameras_v1.json"


@wp.kernel(enable_backward=False)
def audit_integration(
    counts: wp.array[int],
    contacts: wp.array[int],
    flags: wp.array[int],
    body_contacts: wp.array[int],
    body_steps: wp.array[int],
    maximum_contacts: wp.array[int],
    maximum_body_contacts: wp.array[int],
):
    body = wp.tid()
    if (flags[body] & int(newton.BodyFlags.KINEMATIC)) == 0:
        body_steps[body] += 1
    wp.atomic_max(maximum_body_contacts, 0, body_contacts[body])
    if body == 0:
        counts[0] += 1
        wp.atomic_max(maximum_contacts, 0, contacts[0])


def resample(points, segments):
    """Sample a pre-task placement at equal reference arclength."""
    points = np.asarray(points)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.stack(
        [np.interp(np.linspace(0, distance[-1], segments + 1), distance, points[:, d]) for d in range(3)], axis=1
    )


def smooth(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def plug_rod_contact_mask(body0, body1, plug_bodies, rod_bodies):
    """Identify contacts between either connector and the cable rod."""
    return (np.isin(body0, plug_bodies) & np.isin(body1, rod_bodies)) | (
        np.isin(body1, plug_bodies) & np.isin(body0, rod_bodies)
    )


class Station:
    """Build the original taskboard and fixtures without added hardware."""

    def __init__(self, bench, config):
        self.bench, self.config = bench, config
        self.spring_bodies = []
        self.gates = {}

    def build(self, builder, cfg):
        self.bench.build(builder, cfg)


class GraspTable(RoutingBench):
    """A plain tabletop with no routing board, fixtures, or socket."""

    def _assemble(self):
        table = self.layout.data["table"]
        thickness = table["thickness_m"]
        self.top = self.height
        self.boxes.append(
            ("tabletop", [0, 0, self.height - thickness / 2], [*self.table_size / 2, thickness / 2], table["material"])
        )

    def build(self, builder, cfg):
        # RoutingBench.build would also add its solid board collision mesh.
        label, center, half, material = self.boxes[0]
        self.shapes[label] = builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(center)),
            hx=float(half[0]),
            hy=float(half[1]),
            hz=float(half[2]),
            cfg=cfg.copy(),
            color=material["color"],
            label="bench/" + label,
        )


class Experiment:
    """Keep a single physical state from settling through release verification."""

    def __init__(self, config, args):
        self.config, self.args = config, args
        self.routing_only = config.get("scene_mode") == "routing_only"
        self.grasp_only = config.get("scene_mode") in ("grasp_only", "routing_only")
        self.bench = (GraspTable if config.get("scene_mode") == "grasp_only" else RoutingBench)(
            RoutingLayout(config["layout"])
        )
        top = self.bench.top
        material_sample = config.get("cable_material_sample")
        if self.grasp_only and material_sample is not None:
            cable = CableAssetConfig(material_sample["config"], directory=material_sample["resource_directory"])
            sampled_friction = float(cable.data["simulation"]["friction"])
        else:
            cable = CableAssetConfig.load()
            sampled_friction = apply_material_sample(cable, material_sample) if material_sample is not None else None
        if "cable_intrinsic" in config:
            apply_intrinsic_config(cable, config["cable_intrinsic"])
        reference_mode = config.get("cable_reference_mode", "auto")
        if "cable_intrinsic" in config and reference_mode == "auto":
            reference_mode = "independent"
        if reference_mode == "legacy" and "reference" in config.get("cable_intrinsic", {}):
            raise ValueError("Legacy Z reference cannot apply an explicit intrinsic reference.")
        independent_reference = uses_independent_reference(cable, reference_mode)
        initialization = config.get("initialization", {})
        random_initial = initialization.get("kind") == "random_spatial_bights"
        initial_main_grasp = (
            random_initial
            and initialization.get("start_policy") == "settle_with_main_grasp"
            and not getattr(args, "settle_only", False)
        )
        random_preview = random_initial and (
            getattr(args, "settle_only", False)
            or initialization.get("start_policy") in ("settle_then_grasp", "settle_with_main_grasp")
        )
        if random_initial:
            cable.data["cable"].update(
                length_m=initialization["length_m"], segments=initialization.get("sampling_segments", args.segments)
            )
            points, self.initialization_info = sample_random_placement(
                cable, initialization, seed=config["seed"], board_top_m=top
            )
            points, self.initialization_info = subdivide_placement(points, self.initialization_info, args.segments)
        else:
            raw = np.asarray(config["initial_centerline_above_board_m"], dtype=float).copy()
            raw[:, 2] += top
            points = resample(raw, args.segments)
            self.initialization_info = {"kind": "legacy_authored_polyline", "resolved_points_world_m": points.tolist()}
        cable.data["cable"].update(
            length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), segments=args.segments
        )
        if not (self.grasp_only and material_sample is not None):
            cable.data["cable"]["surface"].update(color=[0.9, 0.32, 0.055], sides=16, rings_per_segment=3)
            cable.data["cable"]["internal_friction"].update(curvature_envelope_per_m=0, transition_curvature_per_m=0)
        cable.data["simulation"].update(
            iterations=args.iterations,
            substeps=args.substeps,
            contact_matching="sticky",
            contact_history=True,
            contact_history_retention=1.0,
            rigid_body_contact_buffer_size=512,
            rigid_contact_max=config.get("rigid_contact_max", 4096),
            rigid_joint_linear_ke=args.joint_linear_stiffness,
            rigid_joint_angular_ke=1.0e5,
            contact_stiffness_N_m=18000,
            contact_damping_Ns_m=15,
            friction=0.35,
            collision_gap_m=0.0002,
        )
        if sampled_friction is not None:
            cable.data["simulation"]["friction"] = sampled_friction
        if config.get("separate_grasp_color_domains", False):
            cable.data["simulation"]["contact_color_domains"] = ["dynamic_arm0/", "dynamic_arm1/"]
        tangents = np.diff(points, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        frames = []
        for z in tangents:
            y = np.array([0.0, 0.0, 1.0]) - z * z[2]
            y /= np.linalg.norm(y)
            x = np.cross(y, z)
            frames.append(np.array(wp.quat_from_matrix(wp.mat33(np.stack([x, y, z], axis=1)))))
        frames = np.array(frames)
        self.plug_rotation = np.array([0.5, -0.5, -0.5, 0.5])
        self.active_plug_rotation = self.plug_rotation.copy()
        self.route_hand_rotation = np.array([1, 0, 0, 0], dtype=float)
        if random_initial:
            initial_plug_rotation = multiply(
                multiply(frames[-1], [0, 1, 0, 0]), inverse(cable.connector(1)["mount"]["quaternion_xyzw"])
            )
        else:
            desired_last = multiply(self.plug_rotation, [0, 1, 0, 0])
            roll = multiply(inverse(frames[-1]), desired_last)
            frames = np.array([multiply(q, roll) for q in frames])
            initial_plug_rotation = self.plug_rotation
        self.initial_plug_rotation = initial_plug_rotation.copy()
        plug_p = points[-1] - rotate(initial_plug_rotation, cable.connector(1)["mount"]["position_m"])
        self.route_grasp_local = np.array([0, 0, config.get("main_grasp_local_z_m", -0.009)])
        self.grasp_local = np.array(config.get("main_grasp_local_m", self.route_grasp_local), dtype=float)
        self.initial_grasp = plug_p + rotate(initial_plug_rotation, self.grasp_local)
        config["pickup_grasp_m"] = self.initial_grasp.tolist()
        config["pickup_support_m"] = (plug_p + rotate(initial_plug_rotation, [0, 0, -0.009])).tolist()
        self.helper_home = np.r_[config["helper_initial_above_board_m"], [1, 0, 0, 0]].astype(float)
        self.helper_home[2] += top
        if "helper_initial_yaw_deg" in config:
            yaw = np.deg2rad(config["helper_initial_yaw_deg"])
            self.helper_home[3:] = multiply(
                np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), [1, 0, 0, 0]
            )
        if random_initial and not random_preview:
            self.helper_home, helper_index = helper_grasp_pose(
                points, self.initial_grasp, np.asarray(config["robot_bases_m"][0])
            )
            self.initialization_info["helper_material_index"] = helper_index
        self.pregrasp = bool(config.get("pregrasp_start", True)) and (not random_preview or initial_main_grasp)
        self.main_closed_opening = config.get("main_finger_target_m", 0.0027)
        self.main_home = np.r_[self.initial_grasp + np.array([0, 0, 0 if self.pregrasp else 0.080]), [1, 0, 0, 0]]
        tilt = np.deg2rad(config.get("main_grasp_tilt_deg", 0))
        self.main_home[3:] = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(tilt))), [1, 0, 0, 0])
        yaw = np.deg2rad(config.get("main_grasp_yaw_deg", 0))
        self.main_home[3:] = multiply(
            np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), self.main_home[3:]
        )
        if random_initial:
            self.main_home[3:] = multiply(
                multiply(initial_plug_rotation, inverse(self.plug_rotation)), self.main_home[3:]
            )
        if self.routing_only and self.pregrasp:
            if config.get("routing_grasp_orientation") == "top_down":
                from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation  # noqa: PLC0415

                self.main_home[3:] = _hand_rotation(rotate(initial_plug_rotation, [0, 0, 1]))
            else:
                roll = np.deg2rad(config.get("routing_grasp_roll_deg", 0.0))
                self.main_home[3:] = multiply(self.main_home[3:], [np.sin(roll / 2), 0, 0, np.cos(roll / 2)])
        if random_preview:
            self.helper_home = np.r_[[-0.25, 0.12, top + 0.28], [1, 0, 0, 0]]
            if not initial_main_grasp:
                self.main_home = np.r_[[0.25, 0.12, top + 0.28], [1, 0, 0, 0]]
        main_initial_opening = 0.0056 if self.pregrasp else 0.025
        if self.routing_only and self.pregrasp:
            jaw_world = rotate(self.main_home[3:], [0, 1, 0])
            jaw_in_connector = rotate(inverse(initial_plug_rotation), jaw_world)
            housing_half = np.asarray(cable.connector(1)["dimensions_m"]["housing"], dtype=float) / 2
            main_initial_opening = float(max(0.0005, np.abs(jaw_in_connector) @ housing_half - 0.00015))
            self.initialization_info["main_initial_finger_opening_m"] = main_initial_opening
        self.arms = DynamicArms(
            config["robot_bases_m"],
            [self.helper_home, self.main_home],
            openings=(
                0.035 if random_preview else config.get("helper_initial_opening_m", 0.0025),
                main_initial_opening,
            ),
            pad_model=args.pad_model,
            main_finger_stiffness=config.get("main_finger_stiffness_N_m", 2000),
            helper_finger_stiffness=config.get("helper_finger_stiffness_N_m", 2000),
            main_finger_damping=config.get("main_finger_damping_Ns_m", 5),
            helper_finger_damping=config.get("helper_finger_damping_Ns_m", 5),
            press_tool=config.get("finger_press_tool", False),
            main_finger_closing_bias=config.get("main_finger_closing_bias_N", 0.0),
            main_finger_bias_limit=config.get("main_finger_bias_limit_N", 0.0),
            initial_ik_restarts=12 if self.routing_only else 0,
            main_pad_friction=config.get("main_pad_friction", 0.8) if self.routing_only else 0.8,
        )
        self.station = Station(self.bench, config)
        self.socket = None if self.grasp_only else SocketAsset(
            "usb_c", pose=[*config["socket_position_m"], *self.plug_rotation], resistance_scale=0, label="finish_socket"
        )
        fixtures = [self.station, self.arms]
        self.contact_core = None
        if "cable_contact_core" in config:
            core = config["cable_contact_core"]
            self.contact_core = CableContactCore(core["radius_m"], core["stiffness_N_m"])
            fixtures.append(self.contact_core)
        asset_options = {
            "modes": ["kinematic" if self.routing_only else "dynamic", "dynamic"],
            "ground": False,
            "device": args.device,
            "fixtures": fixtures,
            "sockets": [] if self.grasp_only else [self.socket],
        }
        if independent_reference:
            self.asset = CableLibrary().create(
                cable, initial_points=points, initial_material_frames=frames, **asset_options
            )
        else:
            self.asset = CableAsset(cable, points, material_frames=frames, **asset_options)
        self.initialization_info["reference_mode"] = "independent" if independent_reference else "legacy_loaded_curve"
        residual = getattr(self.asset, "_initial_residual_shape", None)
        if residual is not None:
            self.initialization_info["residual_shape_diagnostics"] = residual["diagnostics"]
        if "rod_contact_stiffness_N_m" in config:
            stiffness = self.asset.model.shape_material_ke.numpy().copy()
            stiffness[self.asset.rod_shapes] = config["rod_contact_stiffness_N_m"]
            if "y_contact_resolution" in config and not self.grasp_only:
                reference = config["y_contact_resolution"]
                fixture_ke, pair_ke = fixture_stiffness_for_resolution(
                    config["rod_contact_stiffness_N_m"],
                    reference["reference_pair_stiffness_N_m"],
                    float(np.mean(self.asset.lengths)),
                    reference["reference_segment_length_m"],
                )
                for identity in ("Y1", "Y2"):
                    stiffness[self.bench.shapes[identity]] = fixture_ke
                config["resolved_y_contact_resolution"] = {
                    "native_fixture_coefficient_N_m": fixture_ke,
                    "jacket_pair_stiffness_N_m": pair_ke,
                    "rod_segment_length_m": float(np.mean(self.asset.lengths)),
                    "reference": reference,
                    "interpretation": "Preserve soft jacket contact stiffness per unit cable length; native arithmetic mixing. No contact or friction disabled.",
                }
            self.asset.model.shape_material_ke.assign(stiffness)
        self.audit_initial_geometry()
        self.arms.bind(self.asset.model)
        colors = self.asset.model.body_colors.numpy()
        material_colors = set(colors[self.asset.rod_bodies + self.asset.plug_bodies].tolist())
        finger_bodies = [arm.bodies[finger] for arm in self.arms.arms for finger in arm.fingers]
        self.solver_coloring = {
            "group_count": len(self.asset.model.body_color_groups),
            "material_colors": sorted(material_colors),
            "finger_colors": colors[finger_bodies].tolist(),
            "grasp_contact_updates_separated": material_colors.isdisjoint(colors[finger_bodies].tolist()),
        }
        if config.get("separate_grasp_color_domains", False):
            assert self.solver_coloring["grasp_contact_updates_separated"]
        self.asset.solver.rigid_body_block_dim = getattr(args, "rigid_block_dim", 256)
        self.shape_body_cpu = self.asset.model.shape_body.numpy()
        assert np.allclose(self.asset.model.gravity.numpy(), [[0, 0, -9.81]])
        self.helper_closed_opening = 0.035 if random_preview else config.get("helper_finger_target_m", 0.0016)
        self.arms.targets[0][-2:] = self.helper_closed_opening
        self.arms.targets[1][-2:] = self.main_closed_opening if self.pregrasp else 0.025
        self.arms.target_array.assign(np.concatenate(self.arms.targets))
        self.control_hz = getattr(args, "control_hz", 60) if self.routing_only else 60
        self.dt = 1 / (self.control_hz * args.substeps)
        self.time, self.frame = 0.0, 0
        self.recording_start_time = 0.0
        self.resume_info = None
        self.task_clock, self.trajectory_time = 2.0, 0.0
        self.last_progress_time = 0.0
        self.passed_gates = set()
        self.blocked_gate = None
        self.regrasp_active = False
        self.regrasp_stages = config.get(
            "regrasp_at_trajectory_s", [44.0] if config.get("insertion_regrasp", False) else []
        )
        self.regrasp_count = 0
        self.regrasp_done = not self.regrasp_stages
        self.regrasp_start = None
        self.regrasp_clock = 0.0
        self.regrasp_pickup = None
        self.graph = None
        self.history, self.recording, self.velocity_recording = [], [], []
        self.helper_y1_pose = np.r_[self.helper_home[0], 0.035, top + 0.023, 1, 0, 0, 0]
        if "helper_y1_entry_local_m" in config and not self.grasp_only:
            fixture = self.bench.fixture_poses["Y1"]
            entry = fixture[:3] + rotate(fixture[3:], config["helper_y1_entry_local_m"])
            yaw = np.arctan2(rotate(fixture[3:], [0, 1, 0])[1], rotate(fixture[3:], [0, 1, 0])[0])
            yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
            orientation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), [1, 0, 0, 0])
            self.helper_y1_pose = np.r_[entry, orientation]
        self.retreat_start = config.get("helper_retreat_start_s", 8.0)
        self.waypoints = [] if self.grasp_only else self.make_waypoints()
        self.servo_integral = np.zeros((2, 3))
        self.main_grasp_relative = None
        self.helper_pickup = None
        self.helper_pickup_start = None
        self.release_poses = None
        self.pickup_reference = None
        self.routing_started = False
        self.pickup_duration = config.get("pickup_duration_s", 5.7) if self.pregrasp else 9.2
        self.task_time_offset = self.pickup_duration - 2.0
        self.retreat_duration = config.get("helper_retreat_duration_s", 7.0)
        self.y2_press_active, self.y2_press_done = False, False
        self.y2_press_clock, self.y2_press_start = 0.0, None
        self.two_end_stages = {}
        self.integration_steps = wp.zeros(1, dtype=int, device=args.device)
        self.body_steps = wp.zeros(self.asset.model.body_count, dtype=int, device=args.device)
        self.maximum_contacts = wp.zeros(1, dtype=int, device=args.device)
        self.maximum_body_contacts = wp.zeros(1, dtype=int, device=args.device)
        flags = self.asset.model.body_flags.numpy()
        dynamic = (
            self.asset.rod_bodies
            + ([self.asset.plug_bodies[1]] if self.routing_only else self.asset.plug_bodies)
            + [body for arm in self.arms.arms for body in arm.bodies]
            + self.station.spring_bodies
        )
        assert np.all((flags[dynamic] & int(newton.BodyFlags.KINEMATIC)) == 0)
        self.initial_body_flags = flags.copy()
        self.initial_body_mass = self.asset.model.body_mass.numpy().copy()
        self.dynamic_bodies = dynamic
        self.initial_tcp = [self.arms.tcp(i, self.asset.state) for i in range(2)]
        self.viewer = (
            newton.viewer.ViewerGL(headless=True, width=args.width, height=args.height)
            if args.video
            else newton.viewer.ViewerNull()
        )
        self.viewer.set_model(self.asset.model)
        self.viewer.show_collision = False
        self.renderer = (
            CableRenderer(self.viewer, self.asset, CableSurface(self.asset), render_table=False) if args.video else None
        )
        self.writer = VideoWriter(args.output / "continuous.mp4", 30, executable=args.ffmpeg) if args.video else None
        if args.video:
            self.viewer.set_camera(pos=wp.vec3(0.02, -0.55, top + 1.15))
            self.viewer.camera.look_at((0, -0.09, top + 0.03))
            self.viewer.camera.fov = 42
            self.viewer.camera.near = 0.003
        args.output.mkdir(parents=True, exist_ok=True)
        self.cameras = None
        if getattr(args, "cameras", None):
            self.cameras = HarnessCameraRecorder(self, args.cameras)
        paths = [
            Path(__file__),
            ROOT / "src/cable_sim/examples/cable/_routing_dynamic.py",
            ROOT / "src/cable_sim/data_cable.py",
            ROOT / "src/cable_sim/solvers/vbd/rod_native.py",
            ROOT / "src/cable_sim/solvers/vbd/solver_vbd.py",
            ROOT / "src/cable_sim/solvers/vbd/rigid_vbd_kernels.py",
        ]
        if getattr(args, "cameras", None) and args.cameras.resolve().is_relative_to(ROOT):
            paths.append(args.cameras.resolve())
        # Include inherited Newton kernels and imported scene/connector code,
        # rather than assuming the current checkout is clean.
        paths += [
            Path(module.__file__).resolve()
            for module in tuple(sys.modules.values())
            if getattr(module, "__file__", None)
            and Path(module.__file__).suffix == ".py"
            and any(Path(module.__file__).resolve().is_relative_to(ROOT / folder) for folder in ("src", "scripts"))
        ]
        self.source_hashes = {}
        for path in sorted(set(paths)):
            relative = path.relative_to(ROOT)
            raw_source = path.read_bytes()
            self.source_hashes[str(relative)] = hashlib.sha256(raw_source).hexdigest()
            copy = args.output / "source" / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(raw_source)
        (args.output / "scene.json").write_text(json.dumps(config, indent=2) + "\n")
        (args.output / "cable.json").write_text(json.dumps(cable.data, indent=2) + "\n")
        (args.output / "initialization.json").write_text(json.dumps(self.initialization_info, indent=2) + "\n")
        self.history_stream = (args.output / "observations.jsonl").open("w")
        self.physical_task = None
        print(
            f"bodies={self.asset.model.body_count} contact_capacity={self.asset.contacts.rigid_contact_max} colors={len(self.asset.model.body_color_groups)} length={cable.data['cable']['length_m']:.4f}m",
            flush=True,
        )

    def audit_initial_geometry(self):
        """Reject intersecting material before the first physical step."""
        a = self.asset
        pipeline = newton.CollisionPipeline(a.model, contact_matching="disabled", rigid_contact_max=4096)
        contacts = pipeline.contacts()
        pipeline.collide(a.state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        s0, s1 = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count]
        shape_body = a.model.shape_body.numpy()
        poses = a.state.body_q.numpy()
        points = []
        for shapes, array in ((s0, contacts.rigid_contact_point0), (s1, contacts.rigid_contact_point1)):
            point = array.numpy()[:count].copy()
            bodies = shape_body[shapes]
            dynamic = bodies >= 0
            point[dynamic] = poses[bodies[dynamic], :3] + rotate(poses[bodies[dynamic], 3:], point[dynamic])
            points.append(point)
        normal = contacts.rigid_contact_normal.numpy()[:count]
        depth = contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
        depth -= np.sum((points[1] - points[0]) * normal, axis=1)
        material = a.rod_bodies + a.plug_bodies
        selected = np.flatnonzero(np.isin(shape_body[s0], material) | np.isin(shape_body[s1], material))
        maximum = float(np.maximum(depth[selected], 0).max(initial=0))
        body0, body1 = shape_body[s0], shape_body[s1]
        plug_rod = plug_rod_contact_mask(body0, body1, a.plug_bodies, a.rod_bodies)
        # The boot and the two adjoining capsule segments can overlap at the
        # cable mount even for a straight cable.  Exclude only those local boot
        # contacts from this audit; retain all other connector/rod contacts.
        for end in range(2):
            boot_shapes = [
                shape
                for shape, proxy in zip(a.plug_shapes[end], a.specs[end]["collision"], strict=True)
                if proxy["shape"] == "capsule"
            ]
            connected = a.rod_bodies[:2] if end == 0 else a.rod_bodies[-2:]
            local_boot = (np.isin(s0, boot_shapes) & np.isin(body1, connected)) | (
                np.isin(s1, boot_shapes) & np.isin(body0, connected)
            )
            plug_rod &= ~local_boot
        plug_rod_penetration = float(np.maximum(depth[plug_rod], 0).max(initial=0))
        owners = np.full(a.model.body_count, -1)
        for index, arm in enumerate(self.arms.arms):
            owners[arm.bodies] = index
        owner0, owner1 = np.full(count, -1), np.full(count, -1)
        owner0[body0 >= 0] = owners[body0[body0 >= 0]]
        owner1[body1 >= 0] = owners[body1[body1 >= 0]]
        cross = (owner0 >= 0) & (owner1 >= 0) & (owner0 != owner1)
        cross_penetration = float(np.maximum(depth[cross], 0).max(initial=0))
        same_arm = (owner0 >= 0) & (owner0 == owner1)
        self_penetration = float(np.maximum(depth[same_arm], 0).max(initial=0))
        selected = np.union1d(selected, np.flatnonzero(cross | same_arm))
        names = {value: key for key, value in self.bench.shapes.items()}
        worst = []
        for index in selected[np.argsort(depth[selected])[-10:][::-1]]:
            worst.append(
                {
                    "shape0": names.get(int(s0[index]), a.model.shape_label[s0[index]]),
                    "shape1": names.get(int(s1[index]), a.model.shape_label[s1[index]]),
                    "depth_m": float(depth[index]),
                }
            )
        material_limit_value = plug_rod_penetration if self.grasp_only else maximum
        self.initial_geometry_audit = {
            "maximum_material_penetration_m": maximum,
            "maximum_plug_rod_penetration_m": plug_rod_penetration,
            "material_check": "plug_rod" if self.grasp_only else "all_material",
            "maximum_interarm_penetration_m": cross_penetration,
            "maximum_robot_self_penetration_m": self_penetration,
            "limit_m": 0.0002,
            "passed": max(material_limit_value, cross_penetration, self_penetration) <= 0.0002,
            "worst_contacts": worst,
        }
        self.args.output.mkdir(parents=True, exist_ok=True)
        (self.args.output / "initial_geometry.json").write_text(
            json.dumps(self.initial_geometry_audit, indent=2) + "\n"
        )
        if max(material_limit_value, cross_penetration, self_penetration) > 0.0002:
            raise ValueError(
                f"Invalid initial intersection: material={material_limit_value:.6f}, arms={cross_penetration:.6f}, self={self_penetration:.6f} m."
            )

    def make_waypoints(self):
        """Author timed TCP goals, never simulated poses or cable control points."""
        z = self.bench.top
        h = self.helper_home[:3].copy()
        m = self.main_home[:3].copy()
        park = [-0.25, 0.12, z + 0.28]
        peg = self.bench.fixture_poses["PEG"][:3]
        y2 = self.bench.fixture_poses["Y2"][:3]
        socket = np.asarray(self.config["socket_position_m"])
        draw_height = self.config.get("lower_draw_height_m", 0.055)
        y2_draw = self.config.get("main_y2_press_offset_m", 0.075)
        y1_main = self.config.get("main_y1_goal_above_board_m", [0.22, -0.095, 0.045])
        y1_main = np.asarray(y1_main) + np.array([0, 0, z])
        # Plug origin + local -9 mm is the physical finger pinch center.
        seat_origin = self.socket.mating["seat_origin_z_m"]
        seat = socket + rotate(self.plug_rotation, [0, 0, seat_origin + self.grasp_local[2]])
        points = [
            (0.0, "settle robot above supported connector", h, m, 0.0016, 0.009),
            (0.7, "settle robot above supported connector", h, m, 0.0016, 0.009),
            (1.7, "close main fingers through contact", h, m, 0.0016, 0.0047),
            (2.0, "verify physical grasps", h, m, 0.0016, 0.0047),
            (
                3.2,
                "lift connector clear of open pickup cradle",
                h,
                (m + np.array([0, 0, 0.025])).tolist(),
                0.0016,
                0.0047,
            ),
            (4.8, "clear pickup stand", h, (m + np.array([0.020, -0.060, 0.025])).tolist(), 0.0016, 0.0047),
            (
                6.0,
                "dual arm: lower upper lead into Y1",
                [h[0], 0.035, z + 0.023],
                y1_main,
                0.0016,
                0.0047,
            ),
            (
                10.0,
                "Y1: draw diagonal while helper supplies lead",
                [h[0], 0.035, z + 0.023],
                [0.12, -0.065, z + 0.030],
                0.0016,
                0.0047,
            ),
            (
                14.0,
                "approach round peg",
                [h[0], 0.035, z + 0.023],
                [peg[0] + 0.015, peg[1] + 0.070, z + 0.028],
                0.0016,
                0.0047,
            ),
            (
                17.0,
                "wrap left side of round peg",
                [h[0], 0.035, z + 0.023],
                [peg[0] - 0.045, peg[1] + 0.020, z + 0.017],
                0.0016,
                0.0047,
            ),
            (
                20.0,
                "continue past left side",
                [h[0], 0.035, z + 0.023],
                [peg[0] - 0.045, peg[1] - 0.020, z + 0.017],
                0.0016,
                0.0047,
            ),
            (
                23.0,
                "wrap below peg",
                [h[0], 0.035, z + 0.023],
                [peg[0] + 0.015, peg[1] - 0.055, z + 0.017],
                0.0016,
                0.0047,
            ),
            (
                26.0,
                "draw lower lead toward Y2",
                [h[0], 0.035, z + 0.023],
                [y2[0] + 0.070, y2[1], z + draw_height],
                0.0016,
                0.0047,
            ),
            (
                27.0,
                "helper releases upper lead",
                [h[0], 0.035, z + 0.023],
                [y2[0] + 0.070, y2[1], z + draw_height],
                0.030,
                0.0047,
            ),
            (29.0, "helper clears upper fixture", park, [y2[0] + 0.070, y2[1], z + draw_height], 0.030, 0.0047),
            (34.0, "helper approaches lower lead", park, [y2[0] + 0.070, y2[1], z + draw_height], 0.030, 0.0047),
            (35.0, "helper grasps lower lead", park, [y2[0] + 0.070, y2[1], z + draw_height], 0.0010, 0.0047),
            (38.0, "dual arm: lift lower lead above Y2", park, [y2[0] + y2_draw, y2[1], z + 0.040], 0.0010, 0.0047),
            (40.0, "dual arm: lower cable into Y2", park, [y2[0] + y2_draw, y2[1], z + 0.023], 0.0010, 0.0047),
            (44.0, "connector alignment", park, (seat + np.array([-0.018, 0, 0])).tolist(), 0.0010, 0.0047),
            (48.0, "connector insertion under contact", park, seat.tolist(), 0.0010, 0.0047),
            (49.0, "helper releases lower lead", park, seat.tolist(), 0.035, 0.0047),
            (50.0, "main releases connector", park, seat.tolist(), 0.035, 0.035),
            (53.0, "both arms withdraw", park, (seat + np.array([-0.025, 0, 0.19])).tolist(), 0.035, 0.035),
            (
                56.0,
                "unassisted dynamic retention verification",
                park,
                (seat + np.array([-0.025, 0, 0.19])).tolist(),
                0.035,
                0.035,
            ),
        ]
        if 6 < self.retreat_start < 10:
            press = next(row for row in points if row[0] == 6)
            points.append((self.retreat_start, "Y1: verify pressure and channel capture", *press[2:]))
            points.sort(key=lambda row: row[0])
        return [
            (
                row[0],
                row[1],
                self.helper_y1_pose[:3] if 6 <= row[0] <= 27 else row[2],
                row[3],
                self.helper_closed_opening if row[4] in (0.0016, 0.0010) else row[4],
                self.main_closed_opening if row[5] == 0.0047 else row[5],
            )
            for row in points
        ]

    def pickup_command(self):
        """Approach the measured physical housing before closing the real jaws."""
        t = self.time
        if self.pregrasp:
            point = self.main_home[:3].copy()
            if t < 2:
                phase = "settle real connector and cable friction grasps"
            elif t < 3.2:
                phase = "lift connector using real finger contact"
                point += np.array([0, 0, 0.035 * smooth((t - 2) / 1.2)])
            else:
                phase = "carry connector clear of open pickup cradle"
                u = smooth((t - 3.2) / 2.5)
                point += np.array([0.02 * u, -0.06 * u, 0.035])
            return phase, [
                self.arms.command(0, self.helper_home, self.helper_closed_opening),
                self.arms.command(1, np.r_[point, self.main_home[3:]], self.main_closed_opening),
            ]
        if 0.7 <= t < 4 or self.pickup_reference is None:
            plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
            point = plug[:3] + rotate(plug[3:], self.grasp_local)
            nose = rotate(plug[3:], [0, 0, -1])
            yaw = (np.arctan2(nose[1], nose[0]) + np.pi / 2) % np.pi - np.pi / 2
            rotation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), [1, 0, 0, 0])
            self.pickup_reference = np.r_[point + np.array([0, 0, 0.006]), rotation]
        grasp = self.pickup_reference
        opening = 0.025
        if t < 0.7:
            phase, point, rotation = "settle connector in open pickup cradle", self.main_home[:3], self.main_home[3:]
        elif t < 2.2:
            u = smooth((t - 0.7) / 1.5)
            phase = "align open gripper to measured housing"
            point = self.main_home[:3] * (1 - u) + (grasp[:3] + np.array([0, 0, 0.045])) * u
            rotation = slerp(self.main_home[3:], grasp[3:], u)
        elif t < 4:
            phase = "descend around measured connector housing"
            point = grasp[:3] + np.array([0, 0, 0.045 * (1 - smooth((t - 2.2) / 1.8))])
            rotation = grasp[3:]
        elif t < 5.5:
            phase, point, rotation = "close real fingers on connector housing", grasp[:3], grasp[3:]
            opening = 0.025 * (1 - smooth(t - 4)) + self.main_closed_opening * smooth(t - 4)
        elif t < 6.7:
            phase = "lift physically grasped connector from cradle"
            point, rotation, opening = (
                grasp[:3] + np.array([0, 0, 0.035 * smooth((t - 5.5) / 1.2)]),
                grasp[3:],
                self.main_closed_opening,
            )
        else:
            phase = "carry connector clear of pickup station"
            u = smooth((t - 6.7) / 2.5)
            point = grasp[:3] + np.array([0.020 * u, -0.060 * u, 0.035])
            rotation, opening = slerp(grasp[3:], np.array([1, 0, 0, 0]), u), self.main_closed_opening
        errors = [
            self.arms.command(0, self.helper_home, self.helper_closed_opening),
            self.arms.command(1, np.r_[point, rotation], opening),
        ]
        return phase, errors

    def command(self):
        """Interpolate control goals on independent IK models."""
        if self.physical_task is not None:
            return self.physical_task.command()
        if self.time < self.pickup_duration:
            return self.pickup_command()
        if not self.routing_started:
            h, m = [self.arms.tcp(i, self.asset.state)[:3] for i in range(2)]
            if self.initialization_info["kind"] == "random_spatial_bights":
                plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
                self.initial_plug_rotation = plug[3:].copy()
                m = plug[:3] + rotate(self.plug_rotation, self.route_grasp_local)
            else:
                m += rotate(self.plug_rotation, self.route_grasp_local - self.grasp_local)
            self.waypoints = [
                (2.0, "begin dual arm routing", h, m, self.helper_closed_opening, self.main_closed_opening)
            ] + [row for row in self.waypoints if row[0] >= 6]
            self.routing_started = True
            self.last_progress_time = self.time
        task_clock = self.task_clock
        t = (
            task_clock
            if task_clock <= self.retreat_start
            else max(self.retreat_start, task_clock - self.retreat_duration)
        )
        self.trajectory_time = t
        press_fit = self.config.get("y_retention_mode") == "press_fit"
        two_end = self.config.get("y_retention_mode") == "tension_lowering"
        if (press_fit or two_end) and t >= 40 and not self.y2_press_done and not self.y2_press_active:
            self.y2_press_active = True
            self.y2_press_start = self.arms.tcp(0, self.asset.state)
            self.y2_press_clock = 0.0
            self.last_progress_time = self.time
        press_clock = self.y2_press_clock if self.y2_press_active else task_clock - self.retreat_start
        pressing = press_fit and (
            self.y2_press_active or self.retreat_start <= task_clock < self.retreat_start + self.retreat_duration
        )
        pressing = pressing and 4.5 <= press_clock <= 7.55
        force = np.zeros((2, 3))
        if pressing and self.history:
            force[0] = -np.asarray(self.history[-1].get("press_tool_reaction_N", [0, 0, 0]))
            length = np.linalg.norm(force[0])
            if length > 18:
                force[0] *= 18 / length
        self.arms.cartesian_forces.assign(force)
        lowering_identity = None
        lowering_clock = None
        if two_end:
            if self.y2_press_active:
                lowering_identity, lowering_clock = "Y2", self.y2_press_clock
            elif self.retreat_start <= task_clock < self.retreat_start + self.retreat_duration:
                lowering_identity, lowering_clock = "Y1", task_clock - self.retreat_start
            if lowering_identity is not None and self.history:
                # Measured reaction compensation acts through joint motors.
                # It never applies forces directly to a cable or connector body.
                force = np.array(self.history[-1]["gripper_material_force_N"])
                if lowering_clock >= 10:
                    force[0] = 0
                length = np.linalg.norm(force, axis=1)
                force *= np.minimum(1, 18 / np.maximum(length, 1e-6))[:, None]
                self.arms.cartesian_forces.assign(force)
        if not self.regrasp_done and not self.regrasp_active and t >= self.regrasp_stages[self.regrasp_count]:
            fixture = "Y1" if t < 20 else "Y2"
            if self.history and self.history[-1]["routing"][fixture]["spans_channel"]:
                self.regrasp_start = self.arms.tcp(1, self.asset.state)
                self.regrasp_clock, self.regrasp_pickup = 0.0, None
                self.regrasp_active = True
                self.last_progress_time = self.time
        i = min(np.searchsorted([p[0] for p in self.waypoints], t, side="right"), len(self.waypoints) - 1)
        a, b = self.waypoints[max(0, i - 1)], self.waypoints[i]
        u = smooth((t - a[0]) / max(b[0] - a[0], 1e-6))
        if self.main_grasp_relative is None and t >= 2:
            tcp = self.arms.tcp(1, self.asset.state)
            plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
            self.main_grasp_relative = np.r_[
                rotate(inverse(tcp[3:]), plug[:3] - tcp[:3]), multiply(inverse(tcp[3:]), plug[3:])
            ]
        if self.helper_pickup is None and t >= 29:
            poses = self.asset.state.body_q.numpy()
            y2 = self.bench.fixture_poses["Y2"][:3]
            points = poses[self.asset.rod_bodies, :3]
            wanted = y2 + np.array([-0.100, 0, 0.012])
            candidates = np.arange(round(len(points) * 0.45), len(points) - 8)
            if self.config.get("finger_press_tool", False):
                elevated = candidates[points[candidates, 2] > self.bench.top + 0.020]
                if len(elevated):
                    candidates = elevated
            index = int(candidates[np.argmin(np.linalg.norm(points[candidates, :2] - wanted[:2], axis=1))])
            point = points[index].copy()
            tangent = rotate(poses[self.asset.rod_bodies[index], 3:], [0, 0, 1])
            yaw = (np.arctan2(tangent[1], tangent[0]) + np.pi / 2) % np.pi - np.pi / 2
            rotation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), [1, 0, 0, 0])
            self.helper_pickup = {
                "index": index,
                "point": point,
                "rotation": rotation,
                "offset": 0.0075 if two_end else max(0, self.bench.top + 0.0105 - point[2]),
            }
            self.helper_pickup_start = self.arms.tcp(0, self.asset.state)
        if self.release_poses is None and t >= 50:
            self.release_poses = [self.arms.tcp(i, self.asset.state) for i in range(2)]
        errors = []
        tracking = []
        for arm in range(2):
            point = np.asarray(a[2 + arm]) * (1 - u) + np.asarray(b[2 + arm]) * u
            opening = a[4 + arm] * (1 - u) + b[4 + arm] * u
            rotation = np.array([1, 0, 0, 0], dtype=float)
            if arm == 0 and t < 29:
                rotation = slerp(self.helper_home[3:], self.helper_y1_pose[3:], smooth((t - 2) / 4))
            if arm == 0 and self.helper_pickup is not None and t < 50:
                pick = self.helper_pickup
                pickup = pick["point"] + np.array([0, 0, pick["offset"]])
                y2 = self.bench.fixture_poses["Y2"][:3]
                lifted = np.array([y2[0] - 0.100, y2[1], self.bench.top + 0.040 + pick["offset"]])
                lowered = lifted.copy()
                lowered[2] -= 0.017
                if t < 31:
                    alpha = smooth((t - 29) / 2)
                    point = self.helper_pickup_start[:3] * (1 - alpha) + (pickup + np.array([0, 0, 0.065])) * alpha
                    rotation = slerp(self.helper_pickup_start[3:], pick["rotation"], alpha)
                elif t < 34:
                    point = pickup + np.array([0, 0, 0.065 * (1 - smooth((t - 31) / 3))])
                    rotation = pick["rotation"]
                elif t < 35:
                    point, rotation = pickup, pick["rotation"]
                elif t < 38:
                    alpha = smooth((t - 35) / 3)
                    point, rotation = pickup * (1 - alpha) + lifted * alpha, pick["rotation"]
                elif t < 40:
                    point = lifted * (1 - smooth((t - 38) / 2)) + lowered * smooth((t - 38) / 2)
                    rotation = pick["rotation"]
                else:
                    point, rotation = lowered, pick["rotation"]
            if arm == 0 and task_clock >= self.retreat_start and t < 29:
                held = self.helper_y1_pose[:3]
                up = held + np.array([0, 0, 0.16])
                park = np.array([-0.25, 0.12, self.bench.top + 0.28])
                elapsed = task_clock - self.retreat_start
                opening = 0.0016 * (1 - smooth(elapsed)) + 0.035 * smooth(elapsed)
                if elapsed < 1:
                    point = held
                elif elapsed < 3:
                    alpha = smooth((elapsed - 1) / 2)
                    point = held * (1 - alpha) + up * alpha
                else:
                    alpha = smooth((elapsed - 3) / 4)
                    point = up * (1 - alpha) + park * alpha
                rotation = slerp(self.helper_y1_pose[3:], np.array([1, 0, 0, 0]), smooth((elapsed - 3) / 4))
                if press_fit:
                    point, rotation, opening = self.fixture_press_goal("Y1", elapsed, self.helper_y1_pose)
            if arm == 0 and self.y2_press_active and press_fit:
                point, rotation, opening = self.fixture_press_goal("Y2", self.y2_press_clock, self.y2_press_start)
            elif arm == 0 and self.y2_press_done:
                point, rotation, opening = np.array([-0.25, 0.12, self.bench.top + 0.28]), np.array([1, 0, 0, 0]), 0.035
            if arm == 1 and t < 40 and self.main_grasp_relative is not None:
                desired_rotation = self.route_plug_rotation(t)
                point += rotate(desired_rotation, self.grasp_local) - rotate(self.plug_rotation, self.route_grasp_local)
                # Fixed grasp calibration is a planning transform, never a weld.
                rotation = multiply(desired_rotation, inverse(self.main_grasp_relative[3:]))
            if (
                arm == 1
                and self.main_grasp_relative is not None
                and (t >= 40 or self.config.get("routing_object_servo", False))
            ):
                tcp = self.arms.tcp(1, self.asset.state)
                plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
                relative_q = multiply(inverse(tcp[3:]), plug[3:])
                relative_p = rotate(inverse(tcp[3:]), plug[:3] - tcp[:3])
                # Object-space feedback changes robot joint targets only.
                # It cannot move the connector without actual pad contact.
                rotation = multiply(self.active_plug_rotation, inverse(relative_q))
                desired_plug = point - rotate(self.plug_rotation, self.route_grasp_local)
                if 44 <= t <= 50:
                    alpha = smooth((t - 44) / 4)
                    local_seat = self.socket.mating["seat_origin_z_m"] + 0.018 * (1 - alpha)
                    desired_plug = self.socket.pose[:3] + rotate(self.plug_rotation, [0, 0, local_seat])
                point = desired_plug - rotate(rotation, relative_p)
            if self.release_poses is not None:
                start = self.release_poses[arm]
                target = (
                    np.array([-0.25, 0.12, self.bench.top + 0.28])
                    if arm == 0
                    else start[:3] + np.array([-0.025, 0, 0.19])
                )
                alpha = smooth((t - 50) / 3)
                point = start[:3] * (1 - alpha) + target * alpha
                rotation = start[3:]
            if arm == 1 and self.regrasp_active:
                point, rotation, opening = self.regrasp_goal()
            if lowering_identity is not None:
                point, rotation, opening = self.two_end_goal(
                    lowering_identity, lowering_clock, arm, np.asarray(point), np.asarray(rotation), opening
                )
            measured = self.arms.tcp(arm, self.asset.state)
            error = point - measured[:3]
            angle = 2 * np.arccos(np.clip(abs(float(np.dot(measured[3:], rotation))), 0, 1))
            tracking.append((float(np.linalg.norm(error)), float(angle)))
            if t >= 40 and arm == 1 and not self.regrasp_active and lowering_identity is None:
                self.servo_integral[arm] = np.clip(self.servo_integral[arm] + error / 60, -0.02, 0.02)
            elif lowering_identity is None and not (
                arm == 0 and pressing and self.config.get("finger_press_tool", False)
            ):
                self.servo_integral[arm] = 0
            correction = (
                np.clip(0.3 * error + 0.3 * self.servo_integral[arm], -0.015, 0.015)
                if t >= 40 and arm == 1 and not self.regrasp_active
                else np.zeros(3)
            )
            if arm == 0 and pressing and self.config.get("finger_press_tool", False):
                identity = "Y2" if self.y2_press_active else "Y1"
                tip_goal = point + rotate(rotation, self.config["finger_press"][identity]["tip_in_tcp_m"])
                tip_error = tip_goal - self.arms.press_tip(self.asset.state)
                self.servo_integral[0][:2] = np.clip(self.servo_integral[0][:2] + tip_error[:2] / 60, -0.020, 0.020)
                correction[:2] = np.clip(0.5 * tip_error[:2] + 0.4 * self.servo_integral[0][:2], -0.010, 0.010)
            if lowering_identity is not None and lowering_clock < 10:
                self.servo_integral[arm] = np.clip(self.servo_integral[arm] + error / 60, -0.020, 0.020)
                correction = np.clip(0.3 * error + 0.3 * self.servo_integral[arm], -0.010, 0.010)
            errors.append(self.arms.command(arm, np.r_[point + correction, rotation], opening))
        # Retiming changes control goals only. Every body keeps integrating
        # while joint speed limits or contact delay the commanded motion.
        self.blocked_gate = None
        if self.history:
            measured_row = self.history[-1]
            gates = [
                (
                    "Y1_pretension",
                    two_end and task_clock >= self.retreat_start + 2.5,
                    self.two_end_stages.get("Y1", {}).get("pretension_verified", False),
                ),
                (
                    "Y1",
                    task_clock >= self.retreat_start + (8.5 if two_end else 7.5 if press_fit else 0),
                    measured_row["routing"]["Y1"]["retained"]
                    and measured_row["routing"]["Y1"].get("gate_closed", True),
                ),
                (
                    "Y2",
                    t >= 44,
                    measured_row["routing"]["Y2"]["retained"]
                    and measured_row["routing"]["Y2"].get("gate_closed", True),
                ),
                (
                    "socket",
                    t >= 48,
                    measured_row["socket"]["seated"] and measured_row["routing"]["socket_normal_load_N"] > 0.01,
                ),
            ]
            for name, due, passed in gates:
                if due and name not in self.passed_gates:
                    if passed:
                        self.passed_gates.add(name)
                    else:
                        self.blocked_gate = name
                        break
        tracking_ready = (
            all(
                distance < (0.020 if pressing and i == 0 else 0.008) and angle < 0.12
                for i, (distance, angle) in enumerate(tracking)
            )
            and max(errors) < 0.008
        )
        if self.y2_press_active:
            holding_for_seat = (
                self.y2_press_clock >= (8.5 if two_end else 7.5)
                and not self.history[-1]["routing"]["Y2"]["in_straight_slot"]
            )
            holding_for_seat |= bool(
                two_end and self.y2_press_clock >= 2.5 and not self.two_end_stages["Y2"]["pretension_verified"]
            )
            if tracking_ready and not holding_for_seat:
                self.y2_press_clock += 1 / 60
                self.last_progress_time = self.time
            if self.y2_press_clock >= (15 if two_end else 12):
                self.y2_press_done, self.y2_press_active = True, False
            if self.time - self.last_progress_time > 10:
                raise RuntimeError("Y2 physical finger-edge press did not seat the cable")
        elif self.regrasp_active:
            loads = self.history[-1]["main_connector_pad_loads_N"]
            grasped = min(loads) > 0.3
            waiting_for_contact = self.regrasp_clock >= 9.5 and not grasped
            if tracking_ready and not waiting_for_contact:
                self.regrasp_clock += 1 / 60
                self.last_progress_time = self.time
            if self.regrasp_clock >= 11.5 and grasped:
                tcp = self.arms.tcp(1, self.asset.state)
                plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
                if plug[2] > self.bench.top + 0.016:
                    # A measurement reference, never an attachment constraint.
                    self.grasp_local = rotate(inverse(plug[3:]), tcp[:3] - plug[:3])
                    alternatives = [self.plug_rotation, multiply(self.plug_rotation, [0, 0, 1, 0])]
                    self.active_plug_rotation = max(alternatives, key=lambda q: abs(float(np.dot(q, plug[3:]))))
                    relative_q = multiply(inverse(tcp[3:]), plug[3:])
                    self.route_hand_rotation = multiply(self.active_plug_rotation, inverse(relative_q))
                    self.main_grasp_relative = np.r_[rotate(inverse(tcp[3:]), plug[:3] - tcp[:3]), relative_q]
                    self.regrasp_count += 1
                    self.regrasp_done = self.regrasp_count >= len(self.regrasp_stages)
                    self.regrasp_active = False
                    self.regrasp_start = None
                    self.last_progress_time = self.time
            if self.time - self.last_progress_time > 10:
                raise RuntimeError(f"Physical regrasp stalled at {self.regrasp_clock:.3f} s; loads={loads}")
        elif self.blocked_gate is None and tracking_ready:
            self.task_clock += 1 / 60
            self.last_progress_time = self.time
        elif self.time - self.last_progress_time > 10:
            raise RuntimeError(
                f"Routing goal not reached at trajectory time {t:.3f}: tracking={tracking}, gate={self.blocked_gate}"
            )
        phase = (
            "Y1 hold while helper opens and withdraws"
            if self.retreat_start <= task_clock < self.retreat_start + self.retreat_duration
            else b[1]
        )
        if self.regrasp_active:
            phase = "physical connector regrasp on board"
        if press_fit and self.retreat_start <= task_clock < self.retreat_start + self.retreat_duration:
            phase = "Y1: physical finger-edge press and withdrawal"
        if self.y2_press_active:
            phase = "Y2: physical finger-edge press and withdrawal"
        if lowering_identity is not None:
            phase = f"{lowering_identity}: two friction grips, tension then lower; no press head"
        return phase, errors

    def two_end_goal(self, identity, clock, arm, fallback_point, fallback_rotation, fallback_opening):
        """Two finite contact grasps lower a taut segment; goals are not constraints."""
        if identity not in self.two_end_stages:
            self.two_end_stages[identity] = {
                "poses": [self.arms.tcp(i, self.asset.state) for i in range(2)],
                "outward_m": np.zeros(2),
                "pretension_verified": False,
            }
        stage = self.two_end_stages[identity]
        channel = rotate(self.bench.fixture_poses[identity][3:], [0, 1, 0])
        poses = stage["poses"]
        signs = np.array(
            [1 if np.dot(p[:3] - self.bench.fixture_poses[identity][:3], channel) > 0 else -1 for p in poses]
        )
        if self.history and clock < 2.6 and arm == 0:
            forces = np.asarray(self.history[-1]["gripper_material_force_N"])
            tensions = forces @ channel * signs
            stage["outward_m"] = np.clip(
                stage["outward_m"] + np.clip(0.001 * (3 - tensions), -0.001, 0.003) / 60, 0, 0.015
            )
            stage["pretension_verified"] |= bool(
                min(tensions) > 1.5 and min(min(x) for x in self.history[-1]["pad_loads_N"]) > 0.3
            )
        start = poses[arm]
        point = start[:3].copy() + channel * signs[arm] * stage["outward_m"][arm]
        target_height = self.bench.top + 0.015
        point[2] = start[2] * (1 - smooth((clock - 2.5) / 6)) + target_height * smooth((clock - 2.5) / 6)
        rotation = start[3:].copy()
        closed = self.helper_closed_opening if arm == 0 else self.main_closed_opening
        opening = closed
        if clock >= 10:
            if arm == 0:
                opening = closed * (1 - smooth(clock - 10)) + 0.035 * smooth(clock - 10)
                point[2] += 0.12 * smooth((clock - 11) / 2.5)
                alpha = smooth((clock - 13.5) / 1.5)
                point = point * (1 - alpha) + np.array([-0.25, 0.12, self.bench.top + 0.28]) * alpha
                rotation = slerp(rotation, np.array([1, 0, 0, 0]), alpha)
            else:
                alpha = smooth((clock - 10) / 5)
                point = point * (1 - alpha) + fallback_point * alpha
                rotation = slerp(rotation, fallback_rotation, alpha)
        return point, rotation, opening

    def fixture_press_goal(self, identity, clock, start):
        """Drive the physical finger edge or its bolted narrow press tongue."""
        spec = self.config["finger_press"][identity]
        pose = self.bench.fixture_poses[identity]
        channel = rotate(pose[3:], [0, 1, 0])
        yaw = np.arctan2(channel[1], channel[0]) - np.pi
        rotation = multiply(
            np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))),
            np.array(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), float(np.deg2rad(spec["roll_deg"])))),
        )
        tip = pose[:3] + np.array([0, 0, spec["tip_height_m"]])
        press = tip - rotate(rotation, spec["tip_in_tcp_m"])
        above = press + np.array([0, 0, 0.025])
        raised = start[:3] + np.array([0, 0, 0.10])
        park = np.array([-0.25, 0.12, self.bench.top + 0.28])
        press_opening = 0.004 if self.config.get("finger_press_tool", False) else 0.035
        if clock < 1:
            return start[:3], start[3:], 0.0016 * (1 - smooth(clock)) + 0.035 * smooth(clock)
        if clock < 2.5:
            u = smooth((clock - 1) / 1.5)
            return start[:3] * (1 - u) + raised * u, start[3:], 0.035
        if clock < 4.5:
            u = smooth((clock - 2.5) / 2)
            return raised * (1 - u) + above * u, slerp(start[3:], rotation, u), 0.035 * (1 - u) + press_opening * u
        if clock < 6.5:
            u = smooth((clock - 4.5) / 2)
            return above * (1 - u) + press * u, rotation, press_opening
        if clock < 7.5:
            return press, rotation, press_opening
        if clock < 9:
            u = smooth((clock - 7.5) / 1.5)
            return press * (1 - u) + above * u, rotation, press_opening
        u = smooth((clock - 9) / 3)
        return (
            above * (1 - u) + park * u,
            slerp(rotation, np.array([1, 0, 0, 0]), u),
            press_opening * (1 - u) + 0.035 * u,
        )

    def route_plug_rotation(self, t):
        """Follow a planned heading so the incoming cable does not fold at the boot."""
        headings = np.asarray(self.config.get("main_route_yaw_deg", [[2, 0], [40, 0]]), dtype=float)
        i = min(np.searchsorted(headings[:, 0], t, side="right"), len(headings) - 1)
        a, b = headings[max(0, i - 1)], headings[i]
        alpha = smooth((t - a[0]) / max(b[0] - a[0], 1e-6))
        yaw = float(np.deg2rad(a[1] * (1 - alpha) + b[1] * alpha))
        if self.config.get("main_peg_radial_heading", False) and 21 < t < 40:
            # Once the lead loads the peg, align the boot with its planned
            # incoming direction. Only robot control goals are affected.
            j = min(np.searchsorted([p[0] for p in self.waypoints], t, side="right"), len(self.waypoints) - 1)
            p, q = self.waypoints[max(0, j - 1)], self.waypoints[j]
            u = smooth((t - p[0]) / max(q[0] - p[0], 1e-6))
            origin = np.asarray(p[3]) * (1 - u) + np.asarray(q[3]) * u
            origin -= rotate(self.plug_rotation, self.route_grasp_local)
            incoming = self.bench.fixture_poses["PEG"][:3] - origin
            radial_yaw = np.arctan2(incoming[1], incoming[0]) - np.pi
            difference = (radial_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            yaw += smooth((t - 21) / 2) * difference
        rotation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), self.active_plug_rotation)
        if self.initialization_info["kind"] == "random_spatial_bights" and t < 6:
            rotation = slerp(self.initial_plug_rotation, rotation, smooth((t - 2) / 4))
        return rotation

    def regrasp_goal(self):
        """Release onto the board, then close actual fingers on the rear housing."""
        clock = self.regrasp_clock
        start = self.regrasp_start
        raised = start[:3] + np.array([0, 0, 0.060])
        if clock < 1.5:
            opening = self.main_closed_opening * (1 - smooth(clock / 1.5)) + 0.035 * smooth(clock / 1.5)
            return start[:3], start[3:], opening
        if clock < 3.5:
            return start[:3] + np.array([0, 0, 0.060 * smooth((clock - 1.5) / 2)]), start[3:], 0.035
        plug = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]]
        axis = rotate(plug[3:], [0, 0, 1])
        yaw = (np.arctan2(axis[1], axis[0]) + np.pi / 2) % np.pi - np.pi / 2
        rotation = multiply(np.array(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(yaw))), [1, 0, 0, 0])
        pickup = plug[:3] + rotate(plug[3:], [0, 0, -0.006]) + np.array([0, 0, 0.0075])
        pickup[2] = max(pickup[2], self.bench.top + 0.0105)
        if clock < 5.5:
            alpha = smooth((clock - 3.5) / 2)
            return (
                raised * (1 - alpha) + (pickup + np.array([0, 0, 0.065])) * alpha,
                slerp(start[3:], rotation, alpha),
                0.035,
            )
        if clock < 8:
            return pickup + np.array([0, 0, 0.065 * (1 - smooth((clock - 5.5) / 2.5))]), rotation, 0.035
        if self.regrasp_pickup is None:
            self.regrasp_pickup = np.r_[pickup, rotation]
        pose = self.regrasp_pickup
        if clock < 9.5:
            alpha = smooth((clock - 8) / 1.5)
            return pose[:3], pose[3:], 0.035 * (1 - alpha) + self.main_closed_opening * alpha
        return pose[:3] + np.array([0, 0, 0.025 * smooth((clock - 9.5) / 2)]), pose[3:], self.main_closed_opening

    def substep(self):
        a = self.asset
        a.state.clear_forces()
        self.arms.actuate(a.state)
        # Two-way contact is solved in the common VBD model. The optional
        # wrench export is diagnostic only and was never consumed here.
        a.solver.step(a.state, a.output, self.arms.control, None, self.dt)
        wp.launch(
            audit_integration,
            a.model.body_count,
            inputs=[
                self.integration_steps,
                a.contacts.rigid_contact_count,
                a.model.body_flags,
                a.solver.body_body_contact_counts,
            ],
            outputs=[self.body_steps, self.maximum_contacts, self.maximum_body_contacts],
            device=a.model.device,
        )
        a.state, a.output = a.output, a.state

    def advance(self):
        if self.graph is None:
            # Warm up kernels and allocations with actual dynamics, never a reset.
            for _ in range(self.args.substeps):
                self.substep()
            if not self.args.no_graph and (self.asset.model.device.is_cuda or _cpu_graphs_available()):
                if self.args.substeps % 2:
                    raise ValueError("Use an even substep count for ping-pong graph capture.")
                with wp.ScopedCapture(device=self.asset.model.device) as capture:
                    for _ in range(self.args.substeps):
                        self.substep()
                self.graph = capture.graph
        else:
            wp.capture_launch(self.graph)
        self.time += 1 / self.control_hz
        self.frame += 1
        self.asset.solver.check_cosserat_status()
        if int(self.maximum_contacts.numpy()[0]) >= self.asset.contacts.rigid_contact_max:
            raise RuntimeError("Contact capacity exhausted; this rollout is invalid.")
        if (
            int(self.maximum_body_contacts.numpy()[0])
            >= self.asset.config.data["simulation"]["rigid_body_contact_buffer_size"]
        ):
            raise RuntimeError("Per-body contact capacity exhausted; this rollout is invalid.")

    def observe(self, phase, ik_errors):
        a = self.asset
        self.arms.measure(a.state)
        poses = a.state.body_q.numpy()
        velocity = a.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise RuntimeError("Nonfinite physical state.")
        self.observed_poses = poses
        contact_data = self.contact_snapshot()
        tcp = [self.arms.tcp(i, a.state, poses) for i in range(2)]
        joint_q = self.arms.measured_q.numpy()[self.arms.coordinates]
        effort = self.arms.control.joint_f.numpy()[self.arms.dofs]
        plug = poses[a.plug_bodies[1]]
        contacts = len(contact_data[0])
        if self.grasp_only:
            row = {
                "frame": self.frame,
                "time_s": self.time,
                "phase": phase,
                "tcp": [x.tolist() for x in tcp],
                "joint_q": joint_q.tolist(),
                "main_plug_pose": plug.tolist(),
                "main_grasp_error_m": float(np.linalg.norm(plug[:3] + rotate(plug[3:], self.grasp_local) - tcp[1][:3])),
                "main_connector_pad_loads_N": self.pad_loads([a.plug_bodies[1]], contact_data=contact_data)[1],
                "max_cable_speed_m_s": float(np.linalg.norm(velocity[a.rod_bodies, :3], axis=1).max()),
            }
            self.history.append(row)
            self.history_stream.write(json.dumps(row, allow_nan=False) + "\n")
            return row
        row = {
            "frame": self.frame,
            "time_s": self.time,
            "trajectory_time_s": self.trajectory_time,
            "blocked_gate": self.blocked_gate,
            "regrasp_clock_s": self.regrasp_clock,
            "regrasp_active": self.regrasp_active,
            "regrasp_count": self.regrasp_count,
            "phase": phase,
            "contact_count": contacts,
            "main_grasp_error_m": float(np.linalg.norm(plug[:3] + rotate(plug[3:], self.grasp_local) - tcp[1][:3])),
            "tcp": [x.tolist() for x in tcp],
            "joint_q": joint_q.tolist(),
            "efforts": effort.tolist(),
            "ik_residual_m": ik_errors,
            "socket": self.socket.measure(plug),
            "max_cable_speed_m_s": float(np.linalg.norm(velocity[a.rod_bodies, :3], axis=1).max()),
            "main_plug_pose": plug.tolist(),
            "helper_pickup": None
            if self.helper_pickup is None
            else {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in self.helper_pickup.items()
            },
        }
        row["target_joints"] = np.concatenate(self.arms.targets).tolist()
        row["joint_qd"] = self.arms.measured_qd.numpy()[self.arms.dofs].tolist()
        row["joint_drive_lambda"] = a.solver.joint_drive_lambda.numpy()[self.arms.dofs].tolist()
        row["robot_joint_constraints"] = self.arms.constraint_errors(a.state, poses)
        row["pad_loads_N"] = self.pad_loads(contact_data=contact_data)
        row["main_connector_pad_loads_N"] = self.pad_loads([a.plug_bodies[1]], contact_data=contact_data)[1]
        row["fixture_distance_m"] = {
            name: float(
                np.linalg.norm(
                    poses[a.rod_bodies, :3] - (self.bench.fixture_poses[name][:3] + np.array([0, 0, 0.023])), axis=1
                ).min()
            )
            for name in ("Y1", "Y2")
        }
        row["routing"] = self.routing_metrics(poses, contact_data)
        row["socket"]["mechanical"] = measure_shell_engagement(
            self.socket, plug, row["routing"]["socket_normal_load_N"]
        )
        s0, s1, _ = contact_data
        tool = np.array([i for i, label in enumerate(a.model.shape_label) if "/press_tool/" in label])
        shape_body = self.shape_body_cpu
        lam = a.solver.body_body_contact_lambda.numpy()[: len(s0)]
        rod0, rod1 = np.isin(shape_body[s0], a.rod_bodies), np.isin(shape_body[s1], a.rod_bodies)
        reaction = -lam[np.isin(s0, tool) & rod1].sum(axis=0) + lam[np.isin(s1, tool) & rod0].sum(axis=0)
        row["press_tool_reaction_N"] = reaction.tolist()
        row["press_force_feedforward_N"] = self.arms.cartesian_forces.numpy()[0].tolist()
        material0 = np.isin(shape_body[s0], a.rod_bodies + a.plug_bodies)
        material1 = np.isin(shape_body[s1], a.rod_bodies + a.plug_bodies)
        row["gripper_material_force_N"] = []
        row["gripper_rod_loads_N"] = []
        for arm in self.arms.arms:
            fingers = np.array(arm.bodies)[arm.fingers]
            j0, j1 = np.isin(shape_body[s0], fingers), np.isin(shape_body[s1], fingers)
            row["gripper_material_force_N"].append(
                (-lam[material0 & j1].sum(axis=0) + lam[material1 & j0].sum(axis=0)).tolist()
            )
            mask0, mask1 = rod0 & j1, rod1 & j0
            wire_bodies = np.r_[shape_body[s0[mask0]], shape_body[s1[mask1]]]
            loads = np.r_[contact_data[2][mask0], contact_data[2][mask1]]
            row["gripper_rod_loads_N"].append(
                {
                    str(a.rod_bodies.index(int(body))): float(loads[wire_bodies == body].sum())
                    for body in np.unique(wire_bodies[loads > 0.05])
                }
            )
        row["task_clock_s"] = self.task_clock
        row["y2_press_clock_s"] = self.y2_press_clock
        row["two_end_pretension_verified"] = {k: bool(v["pretension_verified"]) for k, v in self.two_end_stages.items()}
        if self.physical_task is not None:
            row["physical_task"] = self.physical_task.observation()
        self.history.append(row)
        self.history_stream.write(json.dumps(row) + "\n")
        if self.frame % 60 == 0:
            self.history_stream.flush()
        if self.frame % 2 == 0:
            self.recording.append(poses.copy())
            self.velocity_recording.append(velocity.copy())
        return row

    def contact_snapshot(self):
        """Read solved contact data once per observation, without changing physics."""
        a, c = self.asset, self.asset.contacts
        n = int(c.rigid_contact_count.numpy()[0])
        s0, s1 = c.rigid_contact_shape0.numpy()[:n], c.rigid_contact_shape1.numpy()[:n]
        normal = c.rigid_contact_normal.numpy()[:n]
        multiplier = a.solver.body_body_contact_lambda.numpy()[:n]
        load = np.maximum(0, np.sum(normal * multiplier, axis=1))
        return s0, s1, load

    def routing_metrics(self, poses, contact_data):
        a = self.asset
        centers = poses[a.rod_bodies, :3]
        tangents = rotate(poses[a.rod_bodies, 3:], [0, 0, 1])
        points = np.concatenate([centers + tangents * a.lengths[:, None] * f for f in (-0.5, -0.25, 0, 0.25, 0.5)])
        result = {}
        for identity in ("Y1", "Y2"):
            pose = self.bench.fixture_poses[identity]
            local = rotate(inverse(pose[3:]), points - pose[:3])
            inside = (
                (np.abs(local[:, 0]) < 0.0038)
                & (np.abs(local[:, 1]) < 0.014)
                & (local[:, 2] > 0.012)
                & (local[:, 2] < 0.026)
            )
            spans = bool(np.any(inside & (local[:, 1] < -0.004)) and np.any(inside & (local[:, 1] > 0.004)))
            local_centers = rotate(inverse(pose[3:]), centers - pose[:3])
            local_directions = rotate(inverse(pose[3:]), tangents)
            straight = rod_channel_span(local_centers, local_directions, a.lengths)
            straight_spans = straight is not None
            retained = straight_spans if self.config.get("require_straight_y", False) else spans
            result[identity] = {
                "interior_samples": int(inside.sum()),
                "spans_channel": spans,
                "in_straight_slot": straight_spans,
                "retained": retained,
                "straight_slot_crossings": straight,
            }
            along = -local_centers[:, 1] / np.where(
                np.abs(local_directions[:, 1]) > 0.01, local_directions[:, 1], np.inf
            )
            crossing = local_centers + local_directions * along[:, None]
            valid = (np.abs(local_directions[:, 1]) > 0.01) & (np.abs(along) <= a.lengths / 2)
            valid &= (np.abs(crossing[:, 0]) < 0.030) & (crossing[:, 2] < 0.10)
            hits = crossing[valid]
            result[identity]["cross_section_local_m"] = (
                None if not len(hits) else hits[np.argmin(np.abs(hits[:, 0]))].tolist()
            )
            section = result[identity]["cross_section_local_m"]
            # Entry confirmation lets the helper release and the shoulders
            # settle. Final retention still requires both straight-slot spans.
            result[identity]["center_below_throat"] = bool(
                section is not None
                and abs(section[0]) < 0.0011
                and 0.003 < section[2] < self.config.get("y_entry_center_height_m", 0.0145)
            )
            if identity in self.station.gates:
                gate = self.station.gates[identity]
                displacement = float(np.dot(poses[gate["body"], :3] - gate["closed"], gate["axis"]))
                result[identity].update(gate_displacement_m=displacement, gate_closed=abs(displacement) < 0.0005)
        peg = self.bench.fixture_poses["PEG"][:3]
        # The CAD stem has a 4.0--4.75 mm radius below the 19.7 mm flange.
        # Capsule centerline samples catch a bend between neighboring centers.
        near = points[(np.linalg.norm(points[:, :2] - peg[:2], axis=1) < 0.075) & (points[:, 2] < peg[2] + 0.0197)]
        stem = self.config.get("peg_sleeve_radius_m") or 0.00475
        result["peg_left_and_below"] = bool(
            len(near) and np.any(near[:, 0] < peg[0] - stem) and np.any(near[:, 1] < peg[1] - stem)
        )
        result["free_start_pose"] = poses[a.plug_bodies[0]].tolist()
        # Sum solved normal multipliers only for actual material contacts.
        s0, s1, load = contact_data
        sb = self.shape_body_cpu
        material = a.rod_bodies + a.plug_bodies
        material0, material1 = np.isin(sb[s0], material), np.isin(sb[s1], material)
        for identity in ("Y1", "Y2"):
            fixture_shapes = [self.bench.shapes[identity]]
            fixture_shapes += [i for i, label in enumerate(a.model.shape_label) if label.startswith(identity + "/")]
            pair = (material0 & np.isin(s1, fixture_shapes)) | (material1 & np.isin(s0, fixture_shapes))
            result[identity]["normal_load_N"] = float(load[pair].sum())
        result["PEG"] = {
            "normal_load_N": float(
                load[
                    ((material0 & (s1 == self.bench.shapes["PEG"])) | (material1 & (s0 == self.bench.shapes["PEG"])))
                ].sum()
            )
        }
        arms = [body for arm in self.arms.arms for body in arm.bodies]
        arm_pair = (material0 & np.isin(sb[s1], arms)) | (material1 & np.isin(sb[s0], arms))
        result["arm_material_loaded_contacts"] = int(np.count_nonzero(arm_pair & (load > 0.003)))
        socket_pair = ((sb[s0] == a.plug_bodies[1]) & (sb[s1] == self.socket.body)) | (
            (sb[s1] == a.plug_bodies[1]) & (sb[s0] == self.socket.body)
        )
        spring_shapes = [i for i, label in enumerate(a.model.shape_label) if label.startswith("socket/contact")]
        socket_pair |= ((sb[s0] == a.plug_bodies[1]) & np.isin(s1, spring_shapes)) | (
            (sb[s1] == a.plug_bodies[1]) & np.isin(s0, spring_shapes)
        )
        result["socket_normal_load_N"] = float(load[socket_pair].sum())
        result["arm_socket_normal_loads_N"] = []
        for arm in self.arms.arms:
            pair = (np.isin(sb[s0], arm.bodies) & (sb[s1] == self.socket.body)) | (
                np.isin(sb[s1], arm.bodies) & (sb[s0] == self.socket.body)
            )
            result["arm_socket_normal_loads_N"].append(float(load[pair].sum()))
        return result

    def pad_loads(self, material_bodies=None, *, contact_data=None):
        a = self.asset
        s0, s1, load = self.contact_snapshot() if contact_data is None else contact_data
        sb = self.shape_body_cpu
        material = a.rod_bodies + a.plug_bodies if material_bodies is None else material_bodies
        return [
            [
                float(load[((s0 == pad) & np.isin(sb[s1], material)) | ((s1 == pad) & np.isin(sb[s0], material))].sum())
                for pad in arm.pads
            ]
            for arm in self.arms.arms
        ]

    def render(self, row):
        capture = self.cameras.capture(phase=row.get("phase")) if self.cameras is not None else None
        if self.writer is None or self.frame % 2:
            return capture
        viewer = self.viewer
        # The RGB recorder uses a separate OpenGL context. Restore the video
        # viewer's context before uploading any of its meshes or state.
        if self.cameras is not None:
            viewer.renderer.update()
        viewer.set_camera(pos=wp.vec3(0.02, -0.55, self.bench.top + 1.15))
        viewer.camera.look_at((0, -0.09, self.bench.top + 0.03))
        viewer.camera.fov = 42
        viewer.begin_frame(self.time)
        viewer.log_state(self.asset.state)
        self.bench.render(viewer)
        self.renderer.render(self.observed_poses)
        viewer.end_frame()
        from PIL import Image, ImageDraw, ImageFont

        image = Image.fromarray(viewer.get_frame().numpy()).copy()
        phase = row["phase"].lower()
        detail_offset = np.array([-0.11, -0.12, 0.105])
        if getattr(self.physical_task, "focus_position", None) is not None:
            target = self.physical_task.focus_position
            detail_offset = np.array([0.10, -0.12, 0.075])
        elif "y1" in phase:
            target = self.bench.fixture_poses["Y1"][:3] + np.array([0, 0, 0.023])
            # Look across the channel so the nearer hand does not cover the
            # mouth. This is a camera change only; both views share one state.
            detail_offset = rotate(self.bench.fixture_poses["Y1"][3:], [0.16, 0, 0.055])
        elif "y2" in phase or "lower lead" in phase:
            target = self.bench.fixture_poses["Y2"][:3] + np.array([0, 0, 0.023])
            detail_offset = rotate(self.bench.fixture_poses["Y2"][3:], [-0.16, 0, 0.055])
        elif "peg" in phase or "left side" in phase:
            target = self.bench.fixture_poses["PEG"][:3] + np.array([0, 0, 0.012])
            detail_offset = np.array([0.10, 0.11, 0.085])
        elif "helper" in phase and self.physical_task is not None and self.physical_task.helper_index is not None:
            target = self.observed_poses[self.asset.rod_bodies[self.physical_task.helper_index], :3]
            detail_offset = np.array([0.07, -0.12, 0.065])
        elif "connector" in phase or "main" in phase:
            plug = self.observed_poses[self.asset.plug_bodies[1]]
            target = plug[:3] + rotate(plug[3:], self.grasp_local)
        else:
            target = self.socket.pose[:3]
            detail_offset = np.array([-0.10, -0.10, 0.065])
        viewer.set_camera(pos=wp.vec3(target + detail_offset))
        viewer.camera.look_at(target)
        viewer.camera.fov = 50
        viewer.begin_frame(self.time)
        # The same scene is already uploaded; only the camera has changed.
        viewer.end_frame()
        detail_width = round(self.args.width / 3)
        detail_height = round(detail_width * 9 / 16)
        detail = Image.fromarray(viewer.get_frame().numpy()).resize(
            (detail_width, detail_height), Image.Resampling.LANCZOS
        )
        image.paste(detail, (18, 52))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(16, round(self.args.width / 78))
        )
        draw.rectangle((16, 50, 20 + detail_width, 54 + detail_height), outline=(230, 235, 240), width=2)
        draw.text((20, 23), "Contact view / same physical state", font=font, fill=(230, 235, 240))
        draw.rectangle((0, self.args.height - 45, self.args.width, self.args.height), fill=(22, 29, 38))
        draw.text(
            (18, self.args.height - 32),
            f"{'RESUMED | ' if self.resume_info else ''}{row['phase']} | t={self.time:.2f}s | seed {self.config['seed']}",
            font=font,
            fill=(245, 225, 170),
        )
        self.writer.write(np.asarray(image))
        if self.frame % 120 == 0:
            image.save(self.args.output / f"frame_{self.frame:05d}.jpg")
        return capture

    def save(self, error=None):
        if self.cameras is not None:
            self.cameras.close()
        self.history_stream.close()
        if self.writer:
            self.writer.close()
        np.savez_compressed(
            self.args.output / "states.npz",
            poses=np.asarray(self.recording),
            velocities=np.asarray(self.velocity_recording),
            dt_s=self.dt,
            fps=30,
        )
        # Success is evaluated from measured state; no state machine can assert
        # it merely because a target trajectory finished.
        final = self.history[-1] if self.history else {}
        invariants = {
            "body_flags_unchanged": bool(np.array_equal(self.initial_body_flags, self.asset.model.body_flags.numpy())),
            "body_masses_unchanged": bool(np.array_equal(self.initial_body_mass, self.asset.model.body_mass.numpy())),
            "all_dynamic_bodies_stepped": bool(
                np.all(self.body_steps.numpy()[self.dynamic_bodies] == int(self.integration_steps.numpy()[0]))
            ),
            "step_count_matches_time": int(self.integration_steps.numpy()[0]) == self.frame * self.args.substeps,
            "actual_integration_steps": int(self.integration_steps.numpy()[0]),
            "maximum_contacts": int(self.maximum_contacts.numpy()[0]),
            "contact_capacity": self.asset.contacts.rigid_contact_max,
            "maximum_contacts_per_body": int(self.maximum_body_contacts.numpy()[0]),
            "per_body_contact_capacity": self.asset.config.data["simulation"]["rigid_body_contact_buffer_size"],
            "starting_end_fixed": False,
        }
        checks = {
            "completed_task_sequence": self.trajectory_time >= 56.0,
            "two_Y_channels": bool(final and all(final["routing"][x]["retained"] for x in ("Y1", "Y2"))),
            "no_added_retention_hardware": not self.station.gates
            and not self.station.spring_bodies
            and not self.arms.press_tool,
            "peg_routed": bool(final and final["routing"]["peg_left_and_below"]),
            "connector_seated": bool(final and final["socket"]["mechanical"]["loaded_mechanical_engagement"]),
            "both_arms_released": bool(
                final
                and final["routing"]["arm_material_loaded_contacts"] == 0
                and min(np.array(final["joint_q"])[[7, 8, 16, 17]]) > 0.025
            ),
            "two_seconds_unassisted_stability": False,
            "routing_order": False,
            "fixture_and_peg_contact": False,
            "uninterrupted_dynamics": all(
                invariants[x]
                for x in (
                    "body_flags_unchanged",
                    "body_masses_unchanged",
                    "all_dynamic_bodies_stepped",
                    "step_count_matches_time",
                )
            ),
            "robot_joint_constraints": bool(
                final
                and final["robot_joint_constraints"]["maximum_translation_m"] < 0.001
                and final["robot_joint_constraints"]["maximum_rotation_rad"] < 0.01
            ),
        }
        events = {}
        predicates = {
            "Y1": lambda row: row["routing"]["Y1"]["retained"],
            "PEG": lambda row: row["routing"]["peg_left_and_below"],
            "Y2": lambda row: row["routing"]["Y2"]["retained"],
            "socket": lambda row: row["socket"]["mechanical"]["loaded_mechanical_engagement"],
        }
        for name, predicate in predicates.items():
            streak = 0
            events[name] = None
            for row in self.history:
                streak = streak + 1 if predicate(row) else 0
                if streak >= 5:
                    events[name] = row["time_s"] - 4 / 60
                    break
        if self.resume_info:
            events.update(self.resume_info["source_prefix_event_times_s"])
        times = list(events.values())
        checks["routing_order"] = all(value is not None for value in times) and all(
            left < right for left, right in pairwise(times)
        )
        checks["fixture_and_peg_contact"] = bool(self.history) and all(
            max(row["routing"][name]["normal_load_N"] for row in self.history) > 0.001 for name in ("Y1", "PEG", "Y2")
        )
        stability = {}
        if self.trajectory_time >= 56.0 and len(self.recording) >= 61:
            recent = np.asarray(self.recording[-61:])
            bodies = self.asset.rod_bodies
            connector = self.asset.plug_bodies[1]
            cable_drift = float(np.linalg.norm(recent[:, bodies, :3] - recent[-1:, bodies, :3], axis=-1).max())
            connector_drift = float(
                np.linalg.norm(recent[:, connector, :3] - recent[-1:, connector, :3], axis=-1).max()
            )
            rows = self.history[-121:]
            unassisted = all(row["routing"]["arm_material_loaded_contacts"] == 0 for row in rows)
            seated = all(row["socket"]["mechanical"]["loaded_mechanical_engagement"] for row in rows)
            routed = all(
                all(row["routing"][name]["retained"] for name in ("Y1", "Y2")) and row["routing"]["peg_left_and_below"]
                for row in rows
            )
            stability = {
                "duration_s": 2.0,
                "cable_drift_m": cable_drift,
                "connector_drift_m": connector_drift,
                "all_frames_unassisted": unassisted,
                "all_frames_connector_seated": seated,
                "all_frames_routed": routed,
            }
            checks["two_seconds_unassisted_stability"] = (
                unassisted and seated and routed and cable_drift < 0.005 and connector_drift < 0.0012
            )
        if hasattr(self.physical_task, "final_checks"):
            checks.update(self.physical_task.final_checks())
        success = error is None and all(checks.values())
        report = {
            "success": success,
            "error": error,
            "seed": self.config["seed"],
            "dt_s": self.dt,
            "substeps": self.args.substeps,
            "iterations": self.args.iterations,
            "physics_steps": self.frame * self.args.substeps,
            "frames": self.frame,
            "rod_body_indices": self.asset.rod_bodies,
            "plug_body_indices": self.asset.plug_bodies,
            "simulated_seconds": self.time - self.recording_start_time,
            "recording_start_time_s": self.recording_start_time,
            "end_time_s": self.time,
            "resume": self.resume_info,
            "additional_task": getattr(self.physical_task, "kind", None),
            "original_uninterrupted_task": self.resume_info is None,
            "trajectory_time_s": self.trajectory_time,
            "initial_tcp": [p.tolist() for p in self.initial_tcp],
            "final": final,
            "nominal_socket_pose_aligned": bool(final and final["socket"]["aligned"]),
            "nominal_socket_pose_seated": bool(final and final["socket"]["seated"]),
            "history": self.history,
            "success_checks": checks,
            "stability": stability,
            "first_verified_event_times_s": events,
            "dynamics_audit": invariants,
            "solver_coloring": self.solver_coloring,
            "initial_geometry_audit": self.initial_geometry_audit,
            "initialization": self.initialization_info,
            "source_sha256": self.source_hashes,
            "versions": {"python": sys.version, "warp": wp.__version__, "numpy": np.__version__},
            "reproduction_argv": sys.argv,
            "limitations": [] if success else [name for name, passed in checks.items() if not passed],
            "models": {
                "robot": "FR3 URDF dynamic links; implicit joint PD, gravity and measured-load joint feedforward. Main jaws add a ramped finite closing-force bias. Explicit feedforward is effort-limited; native implicit drives have no built-in total effort saturation.",
                "cable": "VBD Cosserat elasticity with stretch, shear, bending, twist and material damping",
                "contact": "Native rigid contact, compliant augmented Lagrangian normal and Coulomb tangential force projection with contact history",
                "fixtures": "Original rigid Y clips and peg; finite jacket overlap with concentric inner-bundle contact. No added retention hardware.",
                "socket": "Original USB-C socket geometry and Coulomb contact; no added springs or synthetic axial resistance",
            },
        }
        (self.args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        self.final_report = report
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k
                    not in (
                        "history",
                        "initial_tcp",
                        "final",
                        "source_sha256",
                        "initial_geometry_audit",
                        "initialization",
                    )
                }
            ),
            flush=True,
        )
        return report


