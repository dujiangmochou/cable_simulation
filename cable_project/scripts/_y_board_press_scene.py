# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Oracle local press-in experiment; reset directly into two physical grasps.

Reuse Z-harness parameters, actuators and runner integration. No Seat FSM,
attachments, tension command, cable force or post-reset cable-pose writes.
"""

import hashlib
import json
import os
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness_scene import Experiment, Station, smooth

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._fixture_z_profile import apply_profile
from cable_sim._routing_geometry import (
    ASSET_ROOT,
    Y_CLIP_ROOTS,
    cad_mesh,
    fixture_asset,
    mesh_clearance,
    rod_channel_span,
)
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAsset, CableAssetConfig
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._physical_workcell import contact_grasp_references, contact_grasp_slips
from cable_sim.examples.cable._routing_dynamic import DynamicArms
from cable_sim.routing import RoutingBench, RoutingLayout


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_scalar) + "\n")


def set_y_collision_override(bench, extra_m):
    """Keep the original visual mesh while optionally extending Y collision walls."""
    if extra_m:
        from _y_thick_wall_geometry import thickened_y_collision_mesh  # noqa: PLC0415

        bench._collision_mesh_overrides["Y1"] = thickened_y_collision_mesh(cad_mesh("Y-Clip-v1-slot3p0"), extra_m)


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value {type(value)}")


def configured_cable(config, settings):
    """Load the selected library material intact; keep Z contact settings separate."""
    sample = getattr(settings, "cable_material_sample", None)
    identity = getattr(settings, "cable_template_id", None)
    if sample is not None:
        cable = CableAssetConfig(sample["config"], directory=sample["resource_directory"])
    elif identity:
        catalog = Path(__file__).resolve().parents[1] / "src/cable_sim/configs/cable_templates"
        cable = CableLibrary(catalog).load(identity)
    else:
        cable = CableAssetConfig.load()
        cable.data["cable"]["length_m"] = config["initialization"]["length_m"]
        cable.data["cable"]["surface"].update(color=[0.9, 0.32, 0.055], sides=16, rings_per_segment=3)
        cable.data["cable"]["internal_friction"].update(curvature_envelope_per_m=0, transition_curvature_per_m=0)
    if getattr(settings, "cable_length_m", None) is not None:
        cable.data["cable"]["length_m"] = settings.cable_length_m
    cable.data["cable"]["segments"] = settings.segments
    return cable


def measured_slot_parameters(name, cable, config):
    """Fit the target-material gate to the selected CAD and loaded cable radius."""
    if name not in Y_CLIP_ROOTS:
        return {}
    spec = json.loads((Y_CLIP_ROOTS[name] / "manifest.json").read_text())
    radius = cable.data["cable"]["radius_m"]
    return {
        "half_span": spec["axial_length_m"] / 2 - 0.00025,
        "half_width": spec["straight_slot_width_m"] / 2 - radius,
        "z_range": [
            spec["floor_center_height_m"] + radius,
            spec["straight_slot_top_m"] - radius,
        ],
    }


def frame_from_tangent(tangent):
    z = np.asarray(tangent, dtype=float)
    z /= np.linalg.norm(z)
    y = np.array([0.0, 0.0, 1.0]) - z * z[2]
    y /= np.linalg.norm(y)
    return np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((np.cross(y, z), y, z)))))


def hand_rotation(fixture, index, tilt):
    x = rotate(fixture[3:], [0, 1, 0]) * (-1 if index == 0 else 1)
    lateral = rotate(fixture[3:], [1, 0, 0])
    angle = np.deg2rad(tilt)
    z = np.array([0.0, 0.0, -np.cos(angle)]) + lateral * np.sin(angle) * (1 if index == 0 else -1)
    return np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))


def motion_targets(homes, down, fixture, motion="direct_down", angle_deg=10.0):
    """Use one scalar time/displacement for both actuator target trajectories."""
    targets = np.asarray(homes).copy()
    targets[:, 2] -= down
    if motion == "diagonal_down_out":
        channel = rotate(fixture[3:], [0, 1, 0])
        signs = np.sign((targets[:, :3] - fixture[:3]) @ channel)
        targets[:, :3] += signs[:, None] * channel * down * np.tan(np.deg2rad(angle_deg))
    return targets


def horizontal_pull_targets(bottom_targets, outward, fixture):
    """Pull away from the clip along its channel at fixed reached target height."""
    targets = np.asarray(bottom_targets).copy()
    channel = rotate(fixture[3:], [0, 1, 0])
    signs = np.sign((targets[:, :3] - fixture[:3]) @ channel)
    targets[:, :3] += signs[:, None] * channel * outward
    return targets


def contact_geometry(model, poses, contacts):
    """Read actual signed contact gaps, including capsule radii, in metres."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    sb = model.shape_body.numpy()
    world = []
    for shapes, array in ((s0, contacts.rigid_contact_point0), (s1, contacts.rigid_contact_point1)):
        p = array.numpy()[:n].copy()
        ids = sb[shapes]
        moving = ids >= 0
        p[moving] = poses[ids[moving], :3] + rotate(poses[ids[moving], 3:], p[moving])
        world.append(p)
    normal = contacts.rigid_contact_normal.numpy()[:n]
    depth = contacts.rigid_contact_margin0.numpy()[:n] + contacts.rigid_contact_margin1.numpy()[:n]
    depth -= np.sum((world[1] - world[0]) * normal, axis=1)
    return s0, s1, np.maximum(depth, 0)


def worst_contacts(model, s0, s1, depth, mask):
    indices = np.flatnonzero(mask)
    indices = indices[np.argsort(depth[indices])[-6:][::-1]]
    return [
        {"shape0": model.shape_label[s0[i]], "shape1": model.shape_label[s1[i]], "depth_m": float(depth[i])}
        for i in indices
        if depth[i] > 0
    ]


def support_contact_masks(model, s0, s1, normals, support_shapes, finger_bodies):
    """Select upward surface contacts on actual fingers, excluding other links."""
    bodies = model.shape_body.numpy()
    vertical = np.abs(normals[:, 2]) > 0.7
    return [
        vertical
        & (
            (np.isin(s0, support_shapes) & np.isin(bodies[s1], fingers))
            | (np.isin(s1, support_shapes) & np.isin(bodies[s0], fingers))
        )
        for fingers in finger_bodies
    ]


def xiaolong_channel_span(centers, tangents, lengths, radii, *, overlap_tolerance_m):
    """Check the held centerline and jacket clearance through the actual clip CAD."""
    span = rod_channel_span(centers, tangents, lengths, half_span=0.0045, half_width=0.004, z_range=(0.006, 0.014))
    if span is None:
        return None
    lengths, radii = np.asarray(lengths), np.asarray(radii)
    half = np.asarray(tangents) * lengths[:, None] / 2
    points = np.stack((np.asarray(centers) - half, np.asarray(centers) + half), axis=1).reshape(-1, 3)
    left, right = span["material_segment_indices"]
    low, high = sorted((left, right))
    bounds = span["boundary_points_local_m"]
    start, end = (bounds[0], bounds[1]) if left <= right else (bounds[1], bounds[0])
    section = np.vstack((start, points[low + 1 : high + 1], end))
    samples, required = [], []
    for i, (a, b) in enumerate(pairwise(section)):
        segment = low + i
        rod = min(segment // 2, len(radii) - 1)
        radius = radii[rod]
        if segment % 2 and rod + 1 < len(radii):
            radius = max(radius, radii[rod + 1])
        count = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.00025)) + 1)
        samples.extend(a + np.linspace(0, 1, count)[:, None] * (b - a))
        required.extend([radius] * count)
    if not samples:
        return None
    clearance = mesh_clearance("clip_Xiaolong_v1", np.asarray(samples))
    margin = float(np.min(clearance - np.asarray(required)))
    if margin < -overlap_tolerance_m:
        return None
    return {**span, "minimum_jacket_clearance_m": margin, "overlap_tolerance_m": overlap_tolerance_m}


def preflight(
    config,
    bench,
    geometry,
    identity,
    motion="direct_down",
    angle_deg=10.0,
    horizontal_stroke_m=0.006,
    board_contact_bottom=False,
):
    """Check IK and full robot collisions in a separate non-integrated model."""
    fixture = bench.fixture_poses[identity]
    channel = rotate(fixture[3:], [0, 1, 0])
    # Give the left robot the spatially left endpoint.
    signs = [1, -1] if channel[0] < 0 else [-1, 1]
    grips, homes, plans = [], [], []
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    cfg = builder.ShapeConfig(gap=0.00015)
    set_y_collision_override(bench, float(config.get("experiment_y1_collision_wall_extra_m", 0.0)))
    bench.build(builder, cfg)
    for i, base in enumerate(config["robot_bases_m"]):
        distance = geometry.get("main_distance_m", geometry["distance_m"] / 2) if i == 1 else geometry["distance_m"] / 2
        grip = fixture[:3] + signs[i] * distance * channel
        grip[2] += geometry["grip_height_m"]
        rotation = hand_rotation(fixture, i, geometry["tilt_deg"])
        offset = np.array(
            [
                0.0,
                0.0,
                geometry.get("main_grip_offset_tcp_z_m", geometry["grip_offset_tcp_z_m"])
                if i == 1
                else geometry["grip_offset_tcp_z_m"],
            ]
        )
        home = np.r_[grip - rotate(rotation, offset), rotation]
        arm = FrankaFixture(
            base=base,
            yaw=-np.pi / 2,
            gripper=True,
            label=f"preflight{i}",
            device="cpu",
            use_graph=True,
            self_collisions=True,
        )
        arm.solve(home, opening=geometry.get("initial_finger_opening_m", 0.0022), iterations=200)
        homes.append(home)
        grips.append(grip)
        plans.append(arm)
        arm.build(builder, cfg)
    model = builder.finalize(device="cpu")
    state = model.state()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8192)
    contacts = pipeline.contacts()
    rows = []
    support_shapes = [index for name, index in bench.shapes.items() if name in ("board_surface", "tabletop")]
    fingers = [np.asarray(arm.bodies)[arm.fingers] for arm in plans]
    touchdown_depths = [None, None]
    vertical_samples = (
        np.arange(0, geometry["stroke_m"] + 0.00005, 0.0001)
        if board_contact_bottom
        else np.linspace(0, geometry["stroke_m"], 13)
    )
    path = [(float(down), 0.0) for down in vertical_samples]
    if motion == "down_then_out" and not board_contact_bottom:
        path += [(geometry["stroke_m"], float(out)) for out in np.linspace(0, horizontal_stroke_m, 13)[1:]]
    for path_index, (down, outward) in enumerate(path):
        poses = state.body_q.numpy().copy()
        errors, angular, joints = [], [], []
        for i, arm in enumerate(plans):
            goal = motion_targets(homes, down, fixture, motion, angle_deg)[i]
            if motion == "down_then_out":
                bottom = motion_targets(homes, down, fixture)
                if board_contact_bottom:
                    bottom[:, 2] = np.asarray(homes)[:, 2] - np.asarray(
                        [down if depth is None else depth for depth in touchdown_depths]
                    )
                goal = horizontal_pull_targets(bottom, outward, fixture)[i]
            arm.solve(goal, opening=geometry.get("initial_finger_opening_m", 0.0022), iterations=80)
            tcp = arm.tcp()
            errors.append(float(np.linalg.norm(tcp[:3] - goal[:3])))
            angular.append(float(2 * np.arccos(np.clip(abs(tcp[3:] @ goal[3:]), 0, 1))))
            poses[arm.bodies] = arm._poses
            joints.append(arm.q.tolist())
        state.body_q.assign(poses)  # Planning model only.
        pipeline.collide(state, contacts)
        s0, s1, depth = contact_geometry(model, poses, contacts)
        if board_contact_bottom and outward == 0:
            masks = support_contact_masks(
                model, s0, s1, contacts.rigid_contact_normal.numpy()[: len(s0)], support_shapes, fingers
            )
            for side, mask in enumerate(masks):
                if touchdown_depths[side] is None and np.any(depth[mask] > 0.000001):
                    touchdown_depths[side] = down
            if all(value is not None for value in touchdown_depths):
                path[path_index + 1 :] = [(down, float(out)) for out in np.linspace(0, horizontal_stroke_m, 13)[1:]]
        rows.append(
            {
                "down_m": float(down),
                "outward_m_per_arm": outward,
                "ik_error_m": errors,
                "orientation_error_rad": angular,
                "maximum_robot_penetration_m": float(depth.max(initial=0)),
                "joints": joints,
                "worst_contacts": worst_contacts(model, s0, s1, depth, np.ones(len(s0), dtype=bool)),
            }
        )
    # Reconstruct the selected initial joint solution, rather than solving it again.
    initial_joints = rows[0]["joints"]
    for arm, q in zip(plans, initial_joints, strict=True):
        arm.q = np.asarray(q)
        arm.ik_q.assign(arm.q[None])
        arm.fk(arm.q)
    ok = all(
        max(r["ik_error_m"]) < 0.001
        and max(r["orientation_error_rad"]) < 0.01
        and r["maximum_robot_penetration_m"] <= 0.0002
        for r in rows
    )
    if board_contact_bottom:
        ok &= all(value is not None for value in touchdown_depths)
    return {
        "passed": ok,
        "geometry": geometry,
        "rows": rows,
        "homes": [p.tolist() for p in homes],
        "grips": [p.tolist() for p in grips],
        "initial_joints": initial_joints,
        "planned_support_touchdown_depths_m": touchdown_depths,
    }, plans


def initial_nodes(asset, fixture, geometry, sag, *, center_index=None):
    """Bend the unchanged straight reference rod, with exact cell lengths.

    Solve each next point on the preparation curve at the original cell
    length. This changes initial body poses only, never material rest data.
    Tails rest on the board where it exists; free ends may overhang the table.
    """
    distance, height = geometry["distance_m"], geometry["grip_height_m"]

    def point(y):
        if abs(y) <= distance / 2:
            z = height - sag * np.cos(np.pi * y / distance) ** 2
        else:
            u = np.clip((abs(y) - distance / 2 - 0.012) / 0.14, 0, 1)
            z = height * (1 - smooth(u)) + geometry.get("tail_height_m", 0.0033) * smooth(u)
        return np.array([0.0, y, z])

    mid = len(asset.lengths) // 2 if center_index is None else center_index
    nodes = np.zeros((len(asset.lengths) + 1, 3))
    nodes[mid] = point(0)
    for sign in (-1, 1):
        current = mid
        for _k in range(mid if sign == -1 else len(asset.lengths) - mid):
            segment = current if sign == 1 else current - 1
            length = asset.lengths[segment]
            start = nodes[current]
            lo, hi = 0.0, length * 1.01
            for _ in range(45):
                dy = (lo + hi) / 2
                if np.linalg.norm(point(start[1] + sign * dy) - start) > length:
                    hi = dy
                else:
                    lo = dy
            nodes[current + sign] = point(start[1] + sign * (lo + hi) / 2)
            current += sign
    return fixture[:3] + rotate(fixture[3:], nodes)


def curve_tail_on_table(nodes, lengths, fixture, bench, *, radius_m, handedness):
    """Keep the distant free tail on the table while preserving each cell length."""
    if not np.isfinite(radius_m) or radius_m <= 0 or handedness not in (-1, 1):
        raise ValueError("Invalid tail curvature")
    nodes = np.asarray(nodes).copy()
    axis = rotate(fixture[3:], [0, 1, 0])
    coordinates = (nodes - fixture[:3]) @ axis
    far_side = np.sign(coordinates[0])
    candidates = np.flatnonzero(far_side * coordinates >= 0.24)
    if not len(candidates):
        raise ValueError("Tail has no horizontal tabletop section")
    anchor = int(candidates[-1])
    if anchor + 1 >= len(nodes) or abs(nodes[anchor, 2] - nodes[anchor + 1, 2]) > 1e-6:
        raise ValueError("Tail curve must begin on the level tabletop section")
    direction = nodes[anchor] - nodes[anchor + 1]
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    theta = np.arctan2(direction[1], direction[0])
    for i in range(anchor - 1, -1, -1):
        theta += handedness * lengths[i] / radius_m
        nodes[i] = nodes[i + 1] + lengths[i] * np.array([np.cos(theta), np.sin(theta), 0])
    if np.any(np.abs(nodes[:, :2]) > bench.table_size / 2 - 0.01):
        raise ValueError("Curved tail extends outside the tabletop")
    return nodes


class DirectDownRunner(Experiment):
    """Reuse the existing runner's sole physics/actuator submission path."""

    def __init__(self, config, settings, trial, geometry, plan, plans, kind):
        self.config, self.args, self.kind = config, settings, kind
        self.geometry, self.plan = geometry, plan
        self.bench = RoutingBench(RoutingLayout(config["layout"]))
        wall_extra = float(config.get("experiment_y1_collision_wall_extra_m", 0.0))
        if wall_extra:
            set_y_collision_override(self.bench, wall_extra)
            collision_mesh = self.bench._collision_mesh_overrides["Y1"]
            np.savez_compressed(
                trial / "y_collision_mesh.npz", vertices=collision_mesh.vertices, indices=collision_mesh.indices
            )
        self.fixture = self.bench.fixture_poses[settings.fixture]
        item = next(item for item in config["layout"]["fixtures"] if item["id"] == settings.fixture)
        self.fixture_asset_name = fixture_asset(item)
        self.station = Station(self.bench, config)
        self.homes = np.asarray(plan["homes"])
        self.offset = np.array([0.0, 0.0, geometry["grip_offset_tcp_z_m"]])
        self.offsets = [self.offset, np.array([0.0, 0.0, geometry.get("main_grip_offset_tcp_z_m", self.offset[2])])]
        self.arms = DynamicArms(
            config["robot_bases_m"],
            self.homes,
            openings=(geometry.get("initial_finger_opening_m", 0.0022),) * 2,
            pad_model="stock",
            main_finger_stiffness=config["main_finger_stiffness_N_m"],
            helper_finger_stiffness=config["helper_finger_stiffness_N_m"],
            main_finger_damping=config["main_finger_damping_Ns_m"],
            helper_finger_damping=config["helper_finger_damping_Ns_m"],
            main_finger_closing_bias=config["main_finger_closing_bias_N"],
            main_finger_bias_limit=config["main_finger_bias_limit_N"],
        )
        # Transfer the audited IK branch into scene construction, before finalize/reset.
        for i, (arm, q) in enumerate(zip(self.arms.arms, plan["initial_joints"], strict=True)):
            arm.q = np.asarray(q)
            arm.ik_q.assign(arm.q[None])
            arm.fk(arm.q)
            self.arms.targets[i] = arm.q.copy()
        cable = configured_cable(config, settings)
        self.slot_parameters = measured_slot_parameters(self.fixture_asset_name, cable, config)
        cable.data["simulation"].update(
            iterations=settings.iterations,
            substeps=settings.substeps,
            contact_matching="sticky",
            contact_history=True,
            contact_history_retention=1.0,
            rigid_body_contact_buffer_size=512,
            rigid_contact_max=config["rigid_contact_max"],
            rigid_joint_linear_ke=settings.joint_linear_stiffness,
            rigid_joint_angular_ke=1e5,
            contact_stiffness_N_m=18000,
            contact_damping_Ns_m=15,
            friction=(
                cable.data["simulation"]["friction"]
                if getattr(settings, "cable_material_sample", None) is not None
                else 0.35
            ),
            collision_gap_m=0.0002,
            contact_color_domains=["dynamic_arm0/", "dynamic_arm1/"],
        )
        channel = rotate(self.fixture[3:], [0, 1, 0])
        length = cable.data["cable"]["length_m"]
        reference = self.fixture[:3] + np.linspace(-length / 2, length / 2, settings.segments + 1)[:, None] * channel
        reference[:, 2] += geometry["grip_height_m"]
        frames = np.tile(frame_from_tangent(channel), (settings.segments, 1))
        self.core = SimpleNamespace(shapes=[])
        if getattr(settings, "independent_material_reference", False):
            self.asset = a = CableLibrary().create(
                cable,
                origin=reference[0],
                direction=channel,
                modes=["dynamic", "dynamic"],
                ground=False,
                device=settings.device,
                fixtures=[self.station, self.arms],
            )
        else:
            self.asset = a = CableAsset(
                cable,
                reference,
                modes=["dynamic", "dynamic"],
                ground=False,
                device=settings.device,
                fixtures=[self.station, self.arms],
                material_frames=frames,
            )
        profile_ids = getattr(settings, "contact_profile_fixture_ids", None)
        self.profile = apply_profile(
            a,
            config,
            [
                self.bench.shapes[item["id"]]
                for item in config["layout"]["fixtures"]
                if (item["id"] in profile_ids if profile_ids is not None else item["type"] == "y")
            ],
        )
        self.profile.pop("core", None)
        # Explicitly alter only the target clip's normal contact coefficient.
        pair_scale = float(config.get("experiment_y1_pair_stiffness_scale", 1.0))
        if pair_scale != 1.0:
            stiffness = a.model.shape_material_ke.numpy().copy()
            fixture_shape = self.bench.shapes[settings.fixture]
            baseline_pair = self.profile["jacket_fixture_pair_stiffness_N_m"]
            jacket = self.profile["jacket_stiffness_N_m"]
            fixture_ke = 2.0 * baseline_pair * pair_scale - jacket
            if fixture_ke < 0.0:
                raise ValueError("Requested pair stiffness requires negative fixture coefficient.")
            stiffness[fixture_shape] = fixture_ke
            a.model.shape_material_ke.assign(stiffness)
            self.profile["target_fixture_coefficient_N_m"] = fixture_ke
            self.profile["target_jacket_fixture_pair_stiffness_N_m"] = baseline_pair * pair_scale
            self.profile["target_pair_stiffness_scale"] = pair_scale
        self.uncompressed_slot_parameters = self.slot_parameters.copy()
        self.slot_parameters = self.slot_parameters | {"half_width": settings.interference_seating_half_width_m}
        a.solver.rigid_body_block_dim = settings.rigid_block_dim
        self.arms.bind(a.model)
        self.closed = [config["helper_finger_target_m"], config["main_finger_target_m"]]
        for i in range(2):
            self.arms.targets[i][-2:] = self.closed[i]
        self.arms.target_array.assign(np.concatenate(self.arms.targets))
        self.arms.main_finger_bias_command.assign([0.0])
        self.shape_body_cpu = a.model.shape_body.numpy()
        self.initial_body_flags = a.model.body_flags.numpy().copy()
        self.initial_body_mass = a.model.body_mass.numpy().copy()
        self.rest_hash = hashlib.sha256(a.model.body_q.numpy().tobytes()).hexdigest()
        self.main_connector = bool(getattr(settings, "main_connector", False))
        if self.main_connector:
            # End 1 is close to the main hand; the rest of the cable remains
            # dynamic on the opposite side of the fixture.
            main_distance = geometry.get("main_distance_m", geometry["distance_m"] / 2)
            index = max(2, round((main_distance - 0.016) / float(np.mean(a.lengths))))
            nodes = initial_nodes(a, self.fixture, geometry, settings.sag_m[kind], center_index=index)[::-1].copy()
            grip = self.homes[1, :3] + rotate(self.homes[1, 3:], self.offsets[1])
            connector_axis = -rotate(frame_from_tangent(nodes[-1] - nodes[-2]), [0, 0, 1])
            connector_grip = nodes[-1] + connector_axis * (-0.016)
            nodes += grip - connector_grip
        else:
            nodes = initial_nodes(a, self.fixture, geometry, settings.sag_m[kind])
        if getattr(settings, "tail_curve_radius_m", None) is not None:
            nodes = curve_tail_on_table(
                nodes,
                a.lengths,
                self.fixture,
                self.bench,
                radius_m=settings.tail_curve_radius_m,
                handedness=settings.tail_curve_handedness,
            )
        poses = a.state.body_q.numpy().copy()
        frames = np.array([frame_from_tangent(t) for t in np.diff(nodes, axis=0)])
        poses[a.rod_bodies, :3] = (nodes[:-1] + nodes[1:]) / 2
        poses[a.rod_bodies, 3:] = frames
        for i, body in enumerate(a.plug_bodies):
            desired = frames[0] if i == 0 else multiply(frames[-1], [0, 1.0, 0, 0])
            spec = a.specs[i]
            q = multiply(desired, inverse(spec["mount"]["quaternion_xyzw"]))
            poses[body] = np.r_[nodes[0 if i == 0 else -1] - rotate(q, spec["mount"]["position_m"]), q]
        # The only writes to simulated cable poses: the explicitly authorized reset.
        a.state.body_q.assign(poses)
        a.output.body_q.assign(poses)
        a.state.body_qd.zero_()
        a.output.body_qd.zero_()
        self.control_hz = 60
        self.time, self.frame, self.dt, self.graph = 0.0, 0, 1 / (self.control_hz * settings.substeps), None
        self.integration_steps = wp.zeros(1, dtype=int, device=settings.device)
        self.body_steps = wp.zeros(a.model.body_count, dtype=int, device=settings.device)
        self.maximum_contacts = wp.zeros(1, dtype=int, device=settings.device)
        self.maximum_body_contacts = wp.zeros(1, dtype=int, device=settings.device)
        self.load_compensation = np.zeros((2, 3))
        self.board_z_offset = np.zeros(2)
        self.board_controller_active = [False, False]
        self.history, self.recording, self.times, self.phases = [], [], [], []
        self.trial = trial
        self.grasps = self.find_grasps(poses)
        self.material_range = sorted([x[0] for x in self.grasps])
        self.grasp_reference = None
        self.surface_grasp_references = [[], []]
        self.pipeline = newton.CollisionPipeline(a.model, contact_matching="disabled", rigid_contact_max=8192)
        self.audit_contacts = self.pipeline.contacts()
        self.model_metadata = {
            "actual_solver_settings": {
                "segments": len(a.rod_bodies),
                "substeps": settings.substeps,
                "iterations": a.solver.iterations,
                "rigid_block_dim": a.solver.rigid_body_block_dim,
                "dt_s": self.dt,
            },
            "rod_bodies": a.rod_bodies,
            "lengths_m": a.lengths.tolist(),
            "rest_s_m": a.rest_s.tolist(),
            "shape_body": self.shape_body_cpu.tolist(),
            "shape_scale": a.model.shape_scale.numpy().tolist(),
            "shape_transform": a.model.shape_transform.numpy().tolist(),
            "shape_labels": a.model.shape_label,
            "body_labels": a.model.body_label,
            "arm_bodies": [arm.bodies for arm in self.arms.arms],
            "pad_shapes": [arm.pads for arm in self.arms.arms],
            "material_joint_ids": a.material_joints,
            "rest_pose_sha256": self.rest_hash,
            "contact_profile": self.profile,
            "y_collision_wall_extra_m": wall_extra,
            "fixture_asset": self.fixture_asset_name,
            "slot_parameters": self.slot_parameters,
            "shape_material_mu": a.model.shape_material_mu.numpy().tolist(),
            "shape_material_ke": a.model.shape_material_ke.numpy().tolist(),
            "shape_material_kd": a.model.shape_material_kd.numpy().tolist(),
            "shape_flags": a.model.shape_flags.numpy().tolist(),
            "rod_angular_stiffness_Nm_rad": a.model.vbd.cosserat_angular_stiffness.numpy()[a.material_joints].tolist(),
        }
        save_json(trial / "model.json", self.model_metadata)
        save_json(trial / "cable.json", cable.data)
        np.savez_compressed(trial / "reset.npz", body_q=poses, reference_body_q=a.model.body_q.numpy(), nodes=nodes)
        self.stream = (trial / "states.jsonl").open("w")

    def find_grasps(self, poses):
        a = self.asset
        centers = poses[a.rod_bodies, :3]
        directions = rotate(poses[a.rod_bodies, 3:], [0, 0, 1])
        result = []
        for i in range(2):
            tcp = self.arms.tcp(i, a.state, poses)
            grip = tcp[:3] + rotate(tcp[3:], self.offsets[i])
            along = np.clip(np.sum((grip - centers) * directions, axis=1), -a.lengths / 2, a.lengths / 2)
            projected = centers + along[:, None] * directions
            index = int(np.argmin(np.linalg.norm(projected - grip, axis=1)))
            s = a.rest_s[index] + a.lengths[index] / 2 + along[index]
            result.append((float(s), index, float(along[index])))
        return result

    def material_points(self, poses):
        a = self.asset
        return np.array(
            [
                poses[a.rod_bodies[index], :3] + rotate(poses[a.rod_bodies[index], 3:], [0, 0, along])
                for _, index, along in self.grasps
            ]
        )

    def shape_metrics(self, poses):
        a = self.asset
        directions = rotate(poses[a.rod_bodies, 3:], [0, 0, 1])
        centers = poses[a.rod_bodies, :3]
        ends0 = centers - directions * a.lengths[:, None] / 2
        ends1 = centers + directions * a.lengths[:, None] / 2
        ordered = sorted(self.grasps)
        low, high = ordered[0][1], ordered[1][1]
        points = np.vstack(
            (
                self.material_points(poses)[np.argsort([x[0] for x in self.grasps])][0],
                np.stack((ends1[low:high], ends0[low + 1 : high + 1]), axis=1).reshape(-1, 3),
                self.material_points(poses)[np.argsort([x[0] for x in self.grasps])][1],
            )
        )
        reference = ordered[1][0] - ordered[0][0]
        arc = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        chord = float(np.linalg.norm(points[-1] - points[0]))
        unit = (points[-1] - points[0]) / max(chord, 1e-12)
        deviation = points - points[0] - ((points - points[0]) @ unit)[:, None] * unit
        gap = ends0[1:] - ends1[:-1]
        avg = directions[1:] + directions[:-1]
        avg /= np.linalg.norm(avg, axis=1)[:, None]
        axial_gap = np.sum(gap * avg, axis=1)
        dual = (a.lengths[1:] + a.lengths[:-1]) / 2
        strain = axial_gap / dual
        stiffness = a.config.data["cable"]["section_rigidities"]
        # Exact linear elastic energy for interior joints in their parent frames.
        local_gap = rotate(poses[a.rod_bodies[:-1], 3:] * [-1, -1, -1, 1], gap)
        energy_linear = 0.5 * np.sum(
            (
                stiffness["shear_N"] * np.sum(local_gap[:, :2] ** 2, axis=1)
                + stiffness["stretch_N"] * local_gap[:, 2] ** 2
            )
            / dual
        )
        # Planar-bending energy is reported separately; no material history is edited.
        angles = np.arccos(np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1, 1))
        energy_bend = 0.5 * np.sum(stiffness["bend_Nm2"] * angles**2 / dual)
        return {
            "reference_arc_m": float(reference),
            "actual_arc_m": arc,
            "chord_m": chord,
            "arc_over_chord": arc / max(chord, 1e-12),
            "slack_ratio": (arc - chord) / max(chord, 1e-12),
            "axial_extension_m": arc - reference,
            "arc_extension_ratio": arc / reference - 1,
            "max_deviation_m": float(np.linalg.norm(deviation, axis=1).max()),
            "max_abs_joint_axial_strain": float(np.abs(strain).max(initial=0)),
            "target_max_abs_joint_axial_strain": float(np.abs(strain[low:high]).max(initial=0)),
            "interior_linear_elastic_energy_J": float(energy_linear),
            "interior_bending_energy_estimate_J": float(energy_bend),
            "target_joint_axial_force_N": (strain[low:high] * stiffness["stretch_N"]).tolist(),
        }

    def channel_metrics(self, poses):
        a = self.asset
        ordered = sorted(self.grasps)
        low, high = ordered[0][1], ordered[1][1]
        ids = a.rod_bodies[low : high + 1]
        c = rotate(inverse(self.fixture[3:]), poses[ids, :3] - self.fixture[:3])
        d = rotate(inverse(self.fixture[3:]), rotate(poses[ids, 3:], [0, 0, 1]))
        lengths = a.lengths[low : high + 1].copy()
        start = ordered[0][2]
        end = ordered[1][2]
        if low == high:
            c[0] += d[0] * (start + end) / 2
            lengths[0] = end - start
        else:
            first_half, last_half = lengths[0] / 2, lengths[-1] / 2
            c[0] += d[0] * (start + first_half) / 2
            c[-1] += d[-1] * (end - last_half) / 2
            lengths[0], lengths[-1] = first_half - start, last_half + end
        if getattr(self.args, "xiaolong_channel_check", False):
            radii = a.radii[low : high + 1]
            tolerance = self.args.channel_overlap_tolerance_m
            span = xiaolong_channel_span(c, d, lengths, radii, overlap_tolerance_m=tolerance)
            strict = span if span is not None and span["minimum_jacket_clearance_m"] >= 0 else None
        else:
            span = rod_channel_span(c, d, lengths, **getattr(self, "slot_parameters", {}))
            strict = rod_channel_span(c, d, lengths, **self.uncompressed_slot_parameters)
        section = rod_channel_span(c, d, lengths, half_span=1e-6, half_width=0.020, z_range=(-0.02, 0.10))
        center = None if section is None else np.mean(section["boundary_points_local_m"], axis=0).tolist()
        return {
            "uncompressed_jacket_fit": strict is not None,
            "in_straight_slot": span is not None,
            "fixture_asset": getattr(self, "fixture_asset_name", "Y-Clip"),
            "straight_slot_crossings": span,
            "target_rod_index_range": [low, high],
            "center_local_m": center,
            "depth_below_entry_m": None if center is None else self.args.entry_height_m - center[2],
        }

    def observe_direct(self, phase, targets, ik):
        a = self.asset
        poses = a.state.body_q.numpy()
        velocity = a.state.body_qd.numpy()
        self.pipeline.collide(a.state, self.audit_contacts)
        s0, s1, depth = contact_geometry(a.model, poses, self.audit_contacts)
        sb = self.shape_body_cpu
        rod0, rod1 = np.isin(sb[s0], a.rod_bodies), np.isin(sb[s1], a.rod_bodies)
        pair_fixture = (rod0 & (s1 == self.bench.shapes[self.args.fixture])) | (
            rod1 & (s0 == self.bench.shapes[self.args.fixture])
        )
        pair_core = pair_fixture & (np.isin(s0, self.core.shapes) | np.isin(s1, self.core.shapes))
        pad_shapes = [s for arm in self.arms.arms for s in arm.pads]
        pair_pad = (rod0 & np.isin(s1, pad_shapes)) | (rod1 & np.isin(s0, pad_shapes))
        material_pair = rod0 | rod1
        robot_bodies = [b for arm in self.arms.arms for b in arm.bodies]
        robot0, robot1 = np.isin(sb[s0], robot_bodies), np.isin(sb[s1], robot_bodies)
        material0 = np.isin(sb[s0], a.rod_bodies + a.plug_bodies)
        material1 = np.isin(sb[s1], a.rod_bodies + a.plug_bodies)
        robot_collision = (robot0 & ~material1) | (robot1 & ~material0)
        tcp = np.array([self.arms.tcp(i, a.state, poses) for i in range(2)])
        grip = np.array([p[:3] + rotate(p[3:], self.offsets[i]) for i, p in enumerate(tcp)])
        material = self.material_points(poses)
        relative = np.array([rotate(inverse(tcp[i, 3:]), material[i] - tcp[i, :3]) for i in range(2)])
        if self.grasp_reference is None:
            self.grasp_reference = relative.copy()
        slip = np.linalg.norm(relative - self.grasp_reference, axis=1)
        contact_data = self.contact_snapshot()
        forces = []
        ss0, ss1, _load = contact_data
        support_shapes = [index for name, index in self.bench.shapes.items() if name in ("board_surface", "tabletop")]
        finger_bodies = [np.asarray(arm.bodies)[arm.fingers] for arm in self.arms.arms]
        support_masks = support_contact_masks(
            a.model, s0, s1, self.audit_contacts.rigid_contact_normal.numpy()[: len(s0)], support_shapes, finger_bodies
        )
        live_support_masks = support_contact_masks(
            a.model, ss0, ss1, a.contacts.rigid_contact_normal.numpy()[: len(ss0)], support_shapes, finger_bodies
        )
        support_contacts = []
        for mask, live_mask in zip(support_masks, live_support_masks, strict=True):
            penetration = float(depth[mask].max(initial=0))
            load = float(np.sum(_load[live_mask]))
            support_contacts.append(
                {
                    "touching": penetration > 0.000001 and load > 0.03,
                    "maximum_penetration_m": penetration,
                    "load_N": load,
                    "pairs": worst_contacts(a.model, s0, s1, depth, mask),
                }
            )
        lam = a.solver.body_body_contact_lambda.numpy()[: len(ss0)]
        for side, arm in enumerate(self.arms.arms):
            fingers = np.array(arm.bodies)[arm.fingers]
            held_bodies = [a.plug_bodies[1]] if side == 1 and self.main_connector else a.rod_bodies
            f0 = np.isin(sb[ss0], fingers) & np.isin(sb[ss1], held_bodies)
            f1 = np.isin(sb[ss1], fingers) & np.isin(sb[ss0], held_bodies)
            forces.append((-lam[f1].sum(axis=0) + lam[f0].sum(axis=0)).tolist())
        # Existing contact-validity rule: both original pads load > 0.03 N.
        pad_loads = self.pad_loads(a.rod_bodies, contact_data=contact_data)
        if self.main_connector:
            pad_loads[1] = self.pad_loads([a.plug_bodies[1]], contact_data=contact_data)[1]
            point = poses[a.plug_bodies[1], :3] + rotate(poses[a.plug_bodies[1], 3:], [0, 0, -0.009])
            relative_main = rotate(inverse(tcp[1, 3:]), point - tcp[1, :3])
            if not hasattr(self, "connector_reference"):
                self.connector_reference = relative_main.copy()
            slip[1] = np.linalg.norm(relative_main - self.connector_reference)
        live = a.contacts
        count = int(live.rigid_contact_count.numpy()[0])
        surface_rows = {
            key: getattr(live, "rigid_contact_" + key).numpy()[:count]
            for key in ("shape0", "shape1", "point0", "point1", "normal")
        }
        for side in (0, 1):
            surface_rows[f"point{side}"] = (
                surface_rows[f"point{side}"] + getattr(live, f"rigid_contact_offset{side}").numpy()[:count]
            )
        surface_rows["lambda"] = lam
        opposed_contacts, surface_slips = [], []
        for i, arm in enumerate(self.arms.arms):
            material_bodies = [a.plug_bodies[1]] if i == 1 and self.main_connector else a.rod_bodies
            current = contact_grasp_references(a, arm.pads, material_bodies, poses=poses, rows=surface_rows)
            opposed_contacts.append(len(current) == 2)
            if self.time >= self.args.settle_s and not self.surface_grasp_references[i]:
                self.surface_grasp_references[i] = current
                if current:
                    save_json(self.trial / f"arm{i}_surface_grasp.json", current)
            surface_slips.append(contact_grasp_slips(poses, self.surface_grasp_references[i]))
        self.arms.measure(a.state)
        slip_limit = float(getattr(self.args, "grasp_slip_limit_m", 0.008))
        row = {
            "frame": self.frame,
            "time_s": self.time,
            "phase": phase,
            "actual_tcp": tcp.tolist(),
            "target_tcp": np.asarray(targets).tolist(),
            "ik_error_m": ik,
            "actual_grip_points_m": grip.tolist(),
            "actual_grip_distance_m": float(np.linalg.norm(grip[0] - grip[1])),
            "actual_material_points_m": material.tolist(),
            "material_slip_m": slip.tolist(),
            "pad_surface_slip_m": surface_slips,
            "opposed_pad_contacts": opposed_contacts,
            "pad_loads_N": pad_loads,
            "physical_grasp_valid": [
                bool(min(x) > 0.03 and s < slip_limit and inward and max(surf, default=0) < slip_limit)
                for x, s, inward, surf in zip(pad_loads, slip, opposed_contacts, surface_slips, strict=True)
            ],
            "gripper_material_force_N": forces,
            "load_compensation_N": self.load_compensation.tolist(),
            "board_z_offset_m": self.board_z_offset.tolist(),
            "board_controller_active": self.board_controller_active,
            "main_finger_bias_N": float(self.arms.main_finger_bias_command.numpy()[0]),
            "joint_q": self.arms.measured_q.numpy()[self.arms.coordinates].tolist(),
            "joint_qd": self.arms.measured_qd.numpy()[self.arms.dofs].tolist(),
            "robot_joint_constraints": self.arms.constraint_errors(a.state, poses),
            "finger_support_contacts": support_contacts,
            "shape": self.shape_metrics(poses),
            "channel": self.channel_metrics(poses),
            "max_fixture_penetration_m": float(depth[pair_fixture].max(initial=0)),
            "max_core_fixture_penetration_m": float(depth[pair_core].max(initial=0)),
            "max_pad_penetration_m": float(depth[pair_pad].max(initial=0)),
            "max_material_penetration_m": float(depth[material_pair].max(initial=0)),
            "max_robot_obstacle_penetration_m": float(depth[robot_collision].max(initial=0)),
            "worst_contacts": worst_contacts(a.model, s0, s1, depth, robot_collision | pair_fixture),
            "contact_count": len(ss0),
            "max_cable_speed_m_s": float(np.linalg.norm(velocity[a.rod_bodies, :3], axis=1).max()),
            "finite": bool(np.isfinite(poses).all() and np.isfinite(velocity).all()),
        }
        self.history.append(row)
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        if self.frame % 2 == 0 or phase != (self.phases[-1] if self.phases else None):
            self.recording.append(poses.copy())
            self.times.append(self.time)
            self.phases.append(phase)
        if self.frame % 60 == 0:
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "time_s",
                            "phase",
                            "physical_grasp_valid",
                            "material_slip_m",
                            "channel",
                            "max_fixture_penetration_m",
                        )
                    }
                ),
                flush=True,
            )
        return row

    def command_direct(self, targets, openings, helper_released=False):
        self.load_compensation[:] = 0.0
        self.arms.load_compensation.assign(self.load_compensation)
        self.arms.main_finger_bias_command.assign(
            [self.config["main_finger_closing_bias_N"] * smooth(self.time / self.config["main_finger_bias_ramp_s"])]
        )
        return [
            self.arms.command(i, target, opening, iterations=12)
            for i, (target, opening) in enumerate(zip(targets, openings, strict=True))
        ]


def render_trial(r, output, ffmpeg):
    """Render synchronized wide and near 3D views of recorded physical states."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("LP_NUM_THREADS", "2")
    from PIL import Image, ImageDraw

    import newton.viewer  # noqa: PLC0415
    from cable_sim.data_cable import CableSurface  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter  # noqa: PLC0415

    viewer = newton.viewer.ViewerGL(headless=True, width=720, height=540)
    viewer.set_model(r.asset.model)
    viewer.camera.near = 0.001
    viewer.camera.fov = 42
    renderer = CableRenderer(viewer, r.asset, CableSurface(r.asset), render_table=False)
    state = r.asset.model.state()
    writer = VideoWriter(output / "wide_close_3d.mp4", 10, executable=ffmpeg)
    next_time = 0.0
    indices = []
    try:
        for i, (poses, t, phase) in enumerate(zip(r.recording, r.times, r.phases, strict=True)):
            if t + 1e-8 < next_time and i != len(r.times) - 1:
                continue
            next_time = t + 0.09999
            indices.append(i)
            state.body_q.assign(poses)  # Render state only; the solver never steps.
            center = r.fixture[:3] + np.array([0, 0, 0.012])
            frames = []
            for offset in ([0.22, 0, 0.035], [0.052, -0.035, 0.03]):
                viewer.set_camera(pos=wp.vec3(center + rotate(r.fixture[3:], offset)))
                viewer.camera.look_at(center)
                viewer.begin_frame(float(t))
                viewer.log_state(state)
                r.bench.render(viewer)
                renderer.render(poses)
                viewer.end_frame()
                frames.append(Image.fromarray(viewer.get_frame().numpy()).copy())
            combined = Image.new("RGB", (1440, 590), (22, 29, 38))
            combined.paste(frames[0], (0, 50))
            combined.paste(frames[1], (720, 50))
            draw = ImageDraw.Draw(combined)
            draw.text((12, 8), f"t={t:.3f}s | {phase} | recorded physical state", fill="white")
            draw.text((730, 8), "Close view of slot / same state", fill="white")
            writer.write(np.asarray(combined))
            if i == len(r.times) - 1:
                combined.save(output / "final_wide_close.png")
    finally:
        writer.close()
        viewer.close()
    save_json(output / "wide_close_render.json", {"physics_steps": 0, "frame_indices": indices, "fps": 10})


def geometry_metadata(config, bench, args):
    item = next(item for item in config["layout"]["fixtures"] if item["id"] == args.fixture)
    name = fixture_asset(item)
    mesh = cad_mesh(name)
    vertices = np.asarray(mesh.vertices)
    heights = np.linspace(0.002, 0.030, 281)
    # Distances across the real finite throat, not the overall mesh bounds.
    x = np.linspace(0, 0.012, 601)
    samples = np.column_stack((x, np.zeros_like(x), np.full_like(x, 0.012)))
    signed = mesh_clearance(name, samples)
    wall = float(x[np.flatnonzero(signed <= 0)[0]])
    clearance = mesh_clearance(name, np.column_stack((np.zeros_like(heights), np.zeros_like(heights), heights)))
    width_profile = {"height_m": heights.tolist(), "center_surface_distance_m": clearance.tolist()}
    manifest = (
        json.loads((Y_CLIP_ROOTS[name] / "manifest.json").read_text())
        if name in Y_CLIP_ROOTS
        else json.loads((ASSET_ROOT / "manifest.json").read_text())["assets"]["Y-Clip"]
    )
    slot = manifest.get(
        "slot_centerline_predicate", {"half_width": 0.0012, "half_span": 0.005, "z_range": [0.003, 0.0165]}
    )
    cable = configured_cable(config, args)
    actual_slot = measured_slot_parameters(name, cable, config)
    if actual_slot:
        slot = actual_slot
    return {
        "table_height_m": bench.height,
        "fixture_asset": name,
        "board_top_m": bench.top,
        "y_total_height_m": float(np.ptp(vertices[:, 2])),
        "y_local_mesh_bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "y_effective_straight_slot_width_m": manifest.get("straight_slot_width_m", wall * 2),
        "slot_centerline_predicate": {
            "half_width_m": slot["half_width"],
            "y_planes_m": [-slot["half_span"], slot["half_span"]],
            "z_range_m": slot["z_range"],
        },
        "entry_diagnostic_plane_height_m": args.entry_height_m,
        "entry_interpretation": "SDF throat-to-flare transition, not AABB top; profile saved for inspection.",
        "fixture_world_poses": {k: v.tolist() for k, v in bench.fixture_poses.items()},
        "down_direction_world": [0, 0, -1],
        "cable_diameter_m": 2 * cable.data["cable"]["radius_m"],
        "cable_template_id": getattr(args, "cable_template_id", None),
        "cable_section_rigidities": cable.data["cable"]["section_rigidities"],
        "core_diameter_m": None,
        "cad_manifest": manifest,
        "actual_collision_scale": [1, 1, 1],
        "throat_profile": width_profile,
        "parameters_source": str(args.config.resolve()),
        "parameters_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "scope": "oracle_press_in_feasibility; direct prepared grasps only; no complete routing or hardware claim",
    }
