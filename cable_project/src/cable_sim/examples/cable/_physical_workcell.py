# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Physical workcell construction and a bounded online Cartesian servo."""

import copy
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import newton
from cable_sim._connector_bounds import ConnectorBounds
from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim._episode_geometry import _segment_distances
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim._scissor_contact import ScissorCollisionPipeline
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.examples.cable._franka_analytic_ik import _GeometricCandidates
from cable_sim.examples.cable._tangled_workcell import load_scene
from cable_sim.examples.cable._workcell_clearance import WorkcellClearance
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


def set_joints(arm, joints):
    arm.q = np.asarray(joints, dtype=float).copy()
    arm.ik_q.assign(arm.q[None])
    arm.fk(arm.q)


def load_physical_workcell(source, *, device="cuda:0", spacing=0.64, basket_config=None):
    """Restore material state only; rebuild the authorized robot installation."""
    source = Path(source)
    original = EpisodeRecord.load(source / "episode.json")
    record = EpisodeRecord(copy.deepcopy(original.data))
    rig = copy.deepcopy(load_scene()["rig"])
    rig["scissor_park_pose"][0] += spacing / 2 - rig["scissor_arm"]["base_m"][0]
    rig["grasp_arm"]["base_m"][0] = -spacing / 2
    rig["scissor_arm"]["base_m"][0] = spacing / 2
    record.data["robots"]["rig"] = rig
    record.data["generator_config"]["robots"].update(joint_speed_rad_s=0.5, finger_speed_m_s=0.012)
    record.data["task"]["target_ids"] = [wire["id"] for wire in record.data["wires"]]
    record.data["task"]["cut_budget"] = 100
    runtime = EpisodeRuntime(record, device=device, initialize=False)
    basket = CollectionBasket()
    for name, value in (basket_config or {}).items():
        if name in ("center", "size", "drop_xy"):
            setattr(basket, name, np.asarray(value, dtype=float))
        elif name in ("floor", "rim", "wall"):
            setattr(basket, name, float(value))
    cfg = runtime.asset.builder.ShapeConfig(is_visible=False, mu=0.65)
    basket.build(runtime.asset.builder, cfg)
    runtime.asset._build_runtime(device)
    runtime._sync(runtime.asset)
    material = np.unique(np.concatenate([view.rod_bodies + view.plug_bodies for view in runtime.views]))
    with np.load(source / "initial.npz", allow_pickle=False) as saved:
        poses = saved["body_q"].copy()
        velocities = saved["body_qd"].copy()
        if len(poses) != runtime.asset.model.body_count:
            raise ValueError("Material snapshot topology does not match the rebuilt workcell.")
        for arm in runtime.robots.arms:
            poses[arm.bodies] = arm._poses
            velocities[arm.bodies] = 0
        runtime.tool.command(mount_pose=runtime.robots.arms[1].tcp(), angle=0.8)
        poses[runtime.tool.bodies] = runtime.tool.poses()
        velocities[runtime.tool.bodies] = 0
        for state in (runtime.asset.state, runtime.asset.output):
            state.body_q.assign(poses)
            state.body_qd.assign(velocities)
            for name in _HISTORY_FIELDS:
                values = saved[f"cosserat_{name}"]
                getattr(state.vbd, f"cosserat_{name}").assign(values)
                getattr(runtime.asset.solver._cosserat, name).assign(values)
        exact = bool(np.array_equal(poses[material], saved["body_q"][material]))
    runtime.time = 0
    runtime.control_start_time = 0
    for controller in runtime.controllers:
        controller._previous_cable = poses.copy()
        controller._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), runtime.tool.angle)
    runtime.holding = None
    runtime._placement_target = runtime._placement_force = None
    # Full arm contacts are enabled by FrankaFixture. Ignore only the cutter's
    # bolted flange assembly; every cable retains contacts with these shapes.
    builder = runtime.asset.builder
    right = runtime.robots.arms[1]
    wrist = set(right.bodies[5:])
    tool_shapes = [i for i, b in enumerate(builder.shape_body) if b in runtime.tool.bodies]
    wrist_shapes = [i for i, b in enumerate(builder.shape_body) if b in wrist]
    for a in wrist_shapes:
        for b in tool_shapes:
            builder.add_shape_collision_filter_pair(a, b)
    # Filters changed after initialization; transfer state without editing any
    # material pose, velocity, strain or history.
    histories = {name: getattr(runtime.asset.state.vbd, f"cosserat_{name}").numpy() for name in _HISTORY_FIELDS}
    runtime.asset._build_runtime(device)
    runtime._sync(runtime.asset)
    for state in (runtime.asset.state, runtime.asset.output):
        state.body_q.assign(poses)
        state.body_qd.assign(velocities)
        for name, values in histories.items():
            getattr(state.vbd, f"cosserat_{name}").assign(values)
            getattr(runtime.asset.solver._cosserat, name).assign(values)
    guard = WorkcellClearance(*runtime.robots.arms, rig, basket=basket, table_bounds_m=basket.table_bounds)
    metadata = {
        "source": str(source.resolve()),
        "source_fingerprint": original.physics_fingerprint,
        "material_poses_bitwise_equal_at_restore": exact,
        "arm_spacing_m": spacing,
        "basket": {
            "center": basket.center.tolist(),
            "size": basket.size.tolist(),
            "floor": basket.floor,
            "rim": basket.rim,
            "wall": basket.wall,
            "drop_xy": basket.drop_xy.tolist(),
            "mounting": "left_table_edge",
        },
        "gravity_m_s2": runtime.asset.model.gravity.numpy().tolist(),
        "no_material_pose_edits_after_restore": True,
        "robot_control": "Online bounded Cartesian servo; kinematic robot links, no joint torque dynamics.",
        "wire_physics": "Coupled VBD Cosserat rods, gravity, elastic bending/stretch/twist, damping and Coulomb contacts; existing rod connections are disabled by explicit cut commands.",
    }
    return runtime, basket, guard, metadata


def query_workcell_contacts(runtime):
    """Observe current surfaces without advancing the solver's contact matching."""
    asset = runtime.asset
    observation = getattr(runtime, "_contact_observation", None)
    if observation is None or observation.model is not asset.model:
        pipeline = newton.CollisionPipeline(asset.model, contact_matching="disabled")
        observation = SimpleNamespace(model=asset.model, pipeline=pipeline, contacts=pipeline.contacts())
        runtime._contact_observation = observation
    observation.state = asset.state
    observation.pipeline.collide(observation.state, observation.contacts)
    return observation


def arm_wire_contacts(runtime, *, grasp_shapes=None):
    """Measure resolved arm/wire overlap from current collision surfaces [m]."""
    asset = query_workcell_contacts(runtime)
    contacts = asset.contacts
    count = int(contacts.rigid_contact_count.numpy()[0])
    if count == 0:
        return {"count": 0, "link_depth_m": 0.0, "pad_depth_m": 0.0, "pair": None}
    shape_body = asset.model.shape_body.numpy()
    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    s1 = contacts.rigid_contact_shape1.numpy()[:count]
    arms = np.concatenate([arm.bodies for arm in runtime.robots.arms])
    material = np.array(
        [cell.body for controller in runtime.controllers for cell in controller.topology.cells]
        + [body for view in runtime.views for body in view.plug_bodies]
    )
    selected = np.flatnonzero(
        (np.isin(shape_body[s0], arms) & np.isin(shape_body[s1], material))
        | (np.isin(shape_body[s1], arms) & np.isin(shape_body[s0], material))
    )
    if not len(selected):
        return {"count": 0, "link_depth_m": 0.0, "pad_depth_m": 0.0, "pair": None}
    poses = asset.state.body_q.numpy()
    points = []
    for shapes, field in ((s0, contacts.rigid_contact_point0), (s1, contacts.rigid_contact_point1)):
        local = field.numpy()[selected]
        bodies = shape_body[shapes[selected]]
        points.append(poses[bodies, :3] + rotate(poses[bodies, 3:], local))
    normal = contacts.rigid_contact_normal.numpy()[selected]
    margin = contacts.rigid_contact_margin0.numpy()[selected] + contacts.rigid_contact_margin1.numpy()[selected]
    depth = np.maximum(0, margin - np.sum((points[1] - points[0]) * normal, axis=1))
    pads = runtime.robots.arms[0].pads
    pad_mask = np.isin(s0[selected], pads) | np.isin(s1[selected], pads)
    targets = [] if grasp_shapes is None else grasp_shapes
    grasp_mask = np.isin(s0[selected], targets) | np.isin(s1[selected], targets)
    other_pad = pad_mask & ~grasp_mask
    worst = selected[int(np.argmax(depth))]
    other_worst = selected[np.flatnonzero(other_pad)[int(np.argmax(depth[other_pad]))]] if np.any(other_pad) else None
    return {
        "count": len(selected),
        "link_depth_m": float(np.max(depth[~pad_mask], initial=0)),
        "pad_depth_m": float(np.max(depth[pad_mask], initial=0)),
        "other_pad_depth_m": float(np.max(depth[other_pad], initial=0)),
        "other_pad_pair": None if other_worst is None else [int(s0[other_worst]), int(s1[other_worst])],
        "pair": [int(s0[worst]), int(s1[worst])],
    }


def pad_contacts(asset, pads, grasp_shapes, *, jaw_axis=None):
    """Distinguish compressive pad contacts from positive-gap candidates [m]."""
    contacts = asset.contacts
    count = int(contacts.rigid_contact_count.numpy()[0])
    a = contacts.rigid_contact_shape0.numpy()[:count]
    b = contacts.rigid_contact_shape1.numpy()[:count]
    selected = np.flatnonzero(
        (np.isin(a, pads) & np.isin(b, grasp_shapes)) | (np.isin(b, pads) & np.isin(a, grasp_shapes))
    )
    if not len(selected):
        return 0, np.full(len(pads), -np.inf)
    poses = asset.state.body_q.numpy()
    shape_body = asset.model.shape_body.numpy()
    world = []
    for shapes, field in ((a, contacts.rigid_contact_point0), (b, contacts.rigid_contact_point1)):
        bodies = shape_body[shapes[selected]]
        local = field.numpy()[selected]
        world.append(poses[bodies, :3] + rotate(poses[bodies, 3:], local))
    normal = contacts.rigid_contact_normal.numpy()[selected]
    margin = contacts.rigid_contact_margin0.numpy()[selected] + contacts.rigid_contact_margin1.numpy()[selected]
    depth = margin - np.sum((world[1] - world[0]) * normal, axis=1)
    masks = [(a[selected] == pad) | (b[selected] == pad) for pad in pads]
    if jaw_axis is not None:
        transforms = asset.model.shape_transform.numpy()
        centers = np.array(
            [poses[shape_body[pad], :3] + rotate(poses[shape_body[pad], 3:], transforms[pad, :3]) for pad in pads]
        )
        midpoint = centers.mean(axis=0)
        axis = np.asarray(jaw_axis, dtype=float)
        for i, pad in enumerate(pads):
            inward = np.sign((midpoint - centers[i]) @ axis)
            from_pad = np.where(a[selected] == pad, 1.0, -1.0)
            masks[i] &= (normal @ axis) * from_pad * inward > 0.65
    depths = np.array([np.max(depth[mask], initial=-np.inf) for mask in masks])
    return int(np.sum(depths >= 0.00005)), depths


def contact_grasp_references(asset, pads, material_bodies, *, poses=None, rows=None):
    """Observe fixed material points at loaded pads; never add constraints."""
    if poses is None:
        poses = asset.state.body_q.numpy()
    if rows is None:
        contact = asset.contacts
        count = int(contact.rigid_contact_count.numpy()[0])
        rows = {
            key: getattr(contact, "rigid_contact_" + key).numpy()[:count]
            for key in ("shape0", "shape1", "point0", "point1", "normal")
        }
        rows["lambda"] = asset.solver.body_body_contact_lambda.numpy()[:count]
    a, b = rows["shape0"], rows["shape1"]
    sb = asset.model.shape_body.numpy()
    load = np.maximum(0, np.sum(rows["normal"] * rows["lambda"], axis=1))
    references = []
    for pad in pads:
        pad_body = sb[pad]
        other_pads = [sb[other] for other in pads if other != pad]
        if not other_pads:
            return []
        inward = poses[other_pads, :3].mean(axis=0) - poses[pad_body, :3]
        inward /= max(float(np.linalg.norm(inward)), 1e-12)
        from_pad = np.where(a == pad, 1.0, -1.0)
        selected = np.flatnonzero(
            (load > 0.03)
            & ((rows["normal"] @ inward) * from_pad > 0.65)
            & (((a == pad) & np.isin(sb[b], material_bodies)) | ((b == pad) & np.isin(sb[a], material_bodies)))
        )
        if not len(selected):
            return []
        bodies = np.where(a[selected] == pad, sb[b[selected]], sb[a[selected]])
        body = max(np.unique(bodies), key=lambda body: load[selected[bodies == body]].sum())
        selected = selected[bodies == body]
        points = np.where((a[selected] == pad)[:, None], rows["point1"][selected], rows["point0"][selected])
        local = np.average(points, axis=0, weights=load[selected])
        world = poses[body, :3] + rotate(poses[body, 3:], local)
        relative = rotate(inverse(poses[pad_body, 3:]), world - poses[pad_body, :3])
        references.append(
            {
                "pad_shape": int(pad),
                "pad_body": int(pad_body),
                "material_body": int(body),
                "material_local_point_m": local.tolist(),
                "reference_in_pad_body_m": relative.tolist(),
            }
        )
    return references


def contact_grasp_slips(poses, references):
    """Return displacement [m] of each original material contact in its pad frame."""
    slips = []
    for reference in references:
        body, pad = reference["material_body"], reference["pad_body"]
        point = poses[body, :3] + rotate(poses[body, 3:], reference["material_local_point_m"])
        relative = rotate(inverse(poses[pad, 3:]), point - poses[pad, :3])
        slips.append(float(np.linalg.norm(relative - reference["reference_in_pad_body_m"])))
    return slips


def contact_between(asset, bodies, *, other_bodies=None, other_shape_prefix=None):
    """Check native contact candidates, including rigid connector surfaces."""
    count = int(asset.contacts.rigid_contact_count.numpy()[0])
    a = asset.contacts.rigid_contact_shape0.numpy()[:count]
    b = asset.contacts.rigid_contact_shape1.numpy()[:count]
    shape_body = asset.model.shape_body.numpy()
    first, second = np.isin(shape_body[a], bodies), np.isin(shape_body[b], bodies)
    if other_bodies is not None:
        return bool(
            np.any((first & np.isin(shape_body[b], other_bodies)) | (second & np.isin(shape_body[a], other_bodies)))
        )
    if other_shape_prefix is not None:
        shapes = np.array(
            [i for i, label in enumerate(asset.model.shape_label) if label.startswith(other_shape_prefix)]
        )
        return bool(np.any((first & np.isin(b, shapes)) | (second & np.isin(a, shapes))))
    raise ValueError("Specify the other bodies or the other shape-label prefix.")


def cell_axes(cells, poses):
    """Return the actual two rod-face centers for each material cell [m]."""
    return np.array(
        [
            poses[c.body, :3] + np.outer([-c.length / 2, c.length / 2], rotate(poses[c.body, 3:], [0, 0, 1]))
            for c in cells
        ]
    )


def _connector_support_bounds(runtime, poses):
    probe = getattr(runtime, "_connector_bounds", None)
    model = runtime.asset.model
    if probe is None or probe.model is not model or probe.poses.shape[0] != model.body_count:
        shapes = [shape for view in runtime.views for end in view.plug_shapes for shape in end]
        runtime._connector_bounds = probe = ConnectorBounds(model, shapes)
    return probe.measure(poses)


def collection_containment(runtime, basket, wire, fragment, *, poses=None, connector_bounds=None):
    """Check actual rod and connector surfaces without moving them."""
    model = runtime.asset.model
    poses = runtime.asset.state.body_q.numpy() if poses is None else poses
    shapes = [c.shape for c in fragment]
    capsules = model.shape_type.numpy()[shapes] == int(newton.GeoType.CAPSULE)
    rods = basket.contains_rods(cell_axes(fragment, poses), [c.radius for c in fragment], capsules=capsules)
    if connector_bounds is None:
        connector_bounds = _connector_support_bounds(runtime, poses)
    plugs = True
    for end, present in (
        (0, fragment[0].lo < 1e-8),
        (1, fragment[-1].hi > runtime.controllers[wire].topology.length - 1e-8),
    ):
        if not present:
            continue
        for shape in runtime.views[wire].plug_shapes[end]:
            plugs &= basket.contains(connector_bounds[shape], tolerance=0.0005)
    return {
        "inside": bool(rods and plugs),
        "rod_surfaces_inside": rods,
        "connector_envelopes_inside": bool(plugs),
        "tolerance_m": 0.0005,
    }


def collection_inventory(runtime, basket):
    """Measure every target material interval against the actual basket surfaces."""
    poses = runtime.asset.state.body_q.numpy()
    connector_bounds = _connector_support_bounds(runtime, poses)
    wires = []
    for wire, controller in enumerate(runtime.controllers):
        fragments = []
        collected = 0.0
        for fragment in controller.topology.fragments:
            measurement = collection_containment(
                runtime, basket, wire, fragment, poses=poses, connector_bounds=connector_bounds
            )
            length = fragment[-1].hi - fragment[0].lo
            if measurement["inside"]:
                collected += length
            fragments.append(
                {"interval_m": [fragment[0].lo, fragment[-1].hi], "body_ids": [c.body for c in fragment], **measurement}
            )
        wires.append(
            {
                "wire": wire,
                "cable_id": runtime.record.data["wires"][wire]["id"],
                "length_m": controller.topology.length,
                "collected_length_m": collected,
                "fully_collected": all(x["inside"] for x in fragments),
                "fragments": fragments,
            }
        )
    return {
        "wires": wires,
        "fully_collected_count": sum(x["fully_collected"] for x in wires),
        "target_count": len(wires),
        "all_target_material_inside": all(x["fully_collected"] for x in wires),
        "collected_length_m": sum(x["collected_length_m"] for x in wires),
        "total_length_m": sum(x["length_m"] for x in wires),
    }


def pile_exit_connections(fragment, poses, obstacles, grasp_s, *, contact_gap=0.002):
    """Return the pile-edge joint, then only its neighbor toward the held end.

    Follow material order from the held end to the first cell touching
    nonlocal material. The boundary entering that cell is the pile
    exit. No height or minimum collected-length preference moves the cut.
    ``obstacles`` contains (wire_index, cell) pairs; local neighbors are omitted
    by body identity, including the two adjacent cells on either side.
    """
    cells = list(fragment)
    if len(cells) < 2:
        return []

    other = [c for _i, c in obstacles]
    segments = cell_axes(cells, poses)
    touching = np.zeros(len(cells), dtype=bool)
    if other:
        distance = _segment_distances(segments, cell_axes(other, poses))
        gap = distance - np.array([c.radius for c in cells])[:, None] - np.array([c.radius for c in other])[None, :]
        own_index = {c.body: i for i, c in enumerate(cells)}
        for i in range(len(cells)):
            for j, c in enumerate(other):
                if c.body in own_index and abs(own_index[c.body] - i) <= 2:
                    gap[i, j] = np.inf
        touching |= np.any(gap <= contact_gap, axis=1)
    order = list(range(len(cells)))
    if abs(grasp_s - cells[-1].hi) < abs(grasp_s - cells[0].lo):
        order.reverse()
    first = next((k for k, i in enumerate(order) if touching[i]), None)
    if first is None or first == 0:
        return []
    result = []
    for k in (first - 1, first - 2):
        if k < 0:
            break
        result.append(cells[min(order[k], order[k + 1])].hi)
    return result


class MaterialClearance:
    """Query hypothetical cutter motion against unchanged live material poses.

    This scratch state never enters the solver. Ideal edge filtering uses the
    same armed sections as the physical collision pipeline; side/back/housing
    contacts and contacts with other cables remain active.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        self.model = None
        self.time = None

    def _refresh(self):
        r = self.runtime
        if self.model is not r.asset.model:
            self.model = r.asset.model
            self.state = self.model.state()
            self.pipeline = ScissorCollisionPipeline(self.model)
            self.contacts = self.pipeline.contacts()
            self.shape_body = self.model.shape_body.numpy()
            self.time = None
        if self.time == r.time:
            return
        self.time = r.time
        self.poses = r.asset.state.body_q.numpy()
        self.material = np.array(
            [c.body for controller in r.controllers for c in controller.topology.cells]
            + [b for view in r.views for b in view.plug_bodies]
        )
        cells, armed, closing, offset = [], {r.tool: []}, {r.tool: False}, 0.0
        for controller in r.controllers:
            for cell in controller.topology.cells:
                c = copy.copy(cell)
                c.lo, c.hi = c.lo + offset, c.hi + offset
                cells.append(c)
            armed[r.tool].extend(s + offset for s in controller._armed[r.tool])
            closing[r.tool] |= controller._closing[r.tool]
            offset += controller.topology.length + 1.0
        self.pipeline.configure([r.tool], cells, armed, closing)

    def penetration(
        self,
        *,
        tool_pose=None,
        arm_index=None,
        ignored_pad_shapes=(),
        minimum_gap=0.0,
        tool_angle=None,
        ignored_material_bodies=(),
        moving_shapes=None,
    ):
        """Return instantaneous approach overlap [m] without advancing material."""
        self._refresh()
        r = self.runtime
        poses = self.poses.copy()
        if arm_index == 0:
            arm = r.robots.arms[0]
            poses[arm.bodies] = arm._poses
            moving = arm.bodies
        elif tool_pose is None:
            arm = r.robots.arms[1]
            poses[arm.bodies] = arm.state.body_q.numpy()
            tool_pose = arm.tcp()
            moving = np.r_[arm.bodies, r.tool.bodies]
        else:
            moving = r.tool.bodies
        if arm_index != 0:
            poses[r.tool.bodies] = r.tool.poses(mount_pose=tool_pose, angle=tool_angle)
        self.state.body_q.assign(poses)
        self.pipeline.collide(self.state, self.contacts)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        a = self.contacts.rigid_contact_shape0.numpy()[:count]
        b = self.contacts.rigid_contact_shape1.numpy()[:count]
        ba, bb = self.shape_body[a], self.shape_body[b]
        selected = np.flatnonzero(
            (np.isin(ba, moving) & np.isin(bb, self.material)) | (np.isin(bb, moving) & np.isin(ba, self.material))
        )
        if moving_shapes is not None:
            selected = selected[np.isin(a[selected], moving_shapes) | np.isin(b[selected], moving_shapes)]
        if ignored_material_bodies:
            selected = selected[
                ~np.isin(ba[selected], ignored_material_bodies) & ~np.isin(bb[selected], ignored_material_bodies)
            ]
        if ignored_pad_shapes and arm_index == 0:
            pads = r.robots.arms[0].pads
            selected = selected[
                ~(
                    (np.isin(a[selected], pads) & np.isin(b[selected], ignored_pad_shapes))
                    | (np.isin(b[selected], pads) & np.isin(a[selected], ignored_pad_shapes))
                )
            ]
        if not len(selected):
            return 0.0, None
        world = []
        for bodies, field in ((ba, self.contacts.rigid_contact_point0), (bb, self.contacts.rigid_contact_point1)):
            body = bodies[selected]
            local = field.numpy()[selected]
            world.append(poses[body, :3] + rotate(poses[body, 3:], local))
        normal = self.contacts.rigid_contact_normal.numpy()[selected]
        margin = (
            self.contacts.rigid_contact_margin0.numpy()[selected]
            + self.contacts.rigid_contact_margin1.numpy()[selected]
        )
        depth = margin - np.sum((world[1] - world[0]) * normal, axis=1) + minimum_gap
        j = int(np.argmax(depth))
        pair = (self.model.shape_label[a[selected[j]]], self.model.shape_label[b[selected[j]]])
        return max(0.0, float(depth[j])), pair


class CartesianServo:
    """Track live goals with continuous bounded joints and collision checks."""

    def __init__(self, arms, guard, *, dt=1 / 60, speed=0.45, acceleration=0.8, tool=None):
        self.arms, self.guard = arms, guard
        self.home = [arm.q.copy() for arm in arms]
        self.dt, self.speed, self.acceleration = dt, speed, acceleration
        self.velocity = [np.zeros(7), np.zeros(7)]
        self.last_errors = [0.0, 0.0]
        self.collision_stop = None
        self.tool = tool
        self.last_configuration_checks = []
        self.last_path_searches = []
        self.paths = [[], []]
        self.joint_segments = [None, None]
        self.minimum_heights = [None, None]
        self.material_guard = None
        self.path_resolution = [0.02, 0.02]
        self.clearance_limit = 0.00018
        self.ik_backend = "newton"
        self._geometric_candidates = {}

    def interval_clearance(self, index, start, target):
        """Check the same joint fractions as the outer guard and restore preview FK."""
        arm = self.arms[index]
        worst = (0.0, None)
        try:
            for fraction in np.linspace(0, 1, 5):
                arm.fk(start + fraction * (target - start))
                depth, pair = self.clearance(index)
                if depth > worst[0]:
                    worst = depth, pair
        finally:
            arm.fk(start)
        return worst

    def clearance(self, index=None):
        result = self.guard.penetration(angle=0.8 if self.tool is None else self.tool.angle)
        if index == 1 and self.material_guard is not None:
            material = self.material_guard.penetration()
            if material[0] > result[0]:
                result = material
        return result

    def brake_command(self, index):
        """Brake the actual joint motion before holding a fixed configuration."""
        arm = self.arms[index]
        previous = arm.q.copy()
        velocity = self.velocity[index]
        velocity = velocity - np.clip(velocity, -self.acceleration * self.dt, self.acceleration * self.dt)
        command = previous.copy()
        command[:7] += velocity * self.dt
        command = np.clip(command, arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy())
        accepted = False
        for fraction in (1, 0.5, 0.25, 0):
            candidate = previous + fraction * (command - previous)
            if self.interval_clearance(index, previous, candidate)[0] <= self.clearance_limit:
                command = candidate
                accepted = True
                break
        if not accepted:
            command = previous
        arm.fk(previous)
        self.velocity[index] = (command[:7] - previous[:7]) / self.dt
        return command

    def command(
        self,
        index,
        goal,
        *,
        opening=None,
        cartesian_speed=0.035,
        posture_gain=0.10,
        rotation_weight=0.08,
        free_rotation_axis=None,
    ):
        """Track a pose, dropping orientation when rotation_weight [m/rad] is zero.

        Omit twist about free_rotation_axis, when provided in the current TCP frame.
        """
        from scipy.optimize import lsq_linear  # noqa: PLC0415

        arm = self.arms[index]
        previous = arm.q.copy()
        origin = arm.tcp().copy()
        lower = arm.model.joint_limit_lower.numpy()[:7]
        upper = arm.model.joint_limit_upper.numpy()[:7]
        jacobian = np.empty((6, 7))
        for j in range(7):
            probe = previous.copy()
            probe[j] += 0.0005
            arm.fk(probe)
            actual = arm.tcp()
            rotation = multiply(actual[3:], inverse(origin[3:]))
            jacobian[:3, j] = (actual[:3] - origin[:3]) / 0.0005
            jacobian[3:, j] = 2 * rotation_weight * (1 if rotation[3] >= 0 else -1) * rotation[:3] / 0.0005
        position = goal[:3] - origin[:3]
        self.last_errors[index] = float(np.linalg.norm(position))
        position *= min(1, cartesian_speed * self.dt / max(np.linalg.norm(position), 1e-12))
        rotation = multiply(goal[3:], inverse(origin[3:]))
        angular = 2 * (1 if rotation[3] >= 0 else -1) * rotation[:3]
        angular *= min(1, 0.45 * self.dt / max(np.linalg.norm(angular), 1e-12))
        if free_rotation_axis is not None:
            direction = rotate(origin[3:], free_rotation_axis)
            direction /= np.linalg.norm(direction)
            projector = np.eye(3) - np.outer(direction, direction)
            jacobian[3:] = projector @ jacobian[3:]
            angular = projector @ angular
        minimum = np.maximum.reduce(
            (
                lower - previous[:7],
                np.full(7, -self.speed * self.dt),
                (self.velocity[index] - self.acceleration * self.dt) * self.dt,
            )
        )
        maximum = np.minimum.reduce(
            (
                upper - previous[:7],
                np.full(7, self.speed * self.dt),
                (self.velocity[index] + self.acceleration * self.dt) * self.dt,
            )
        )
        infeasible = minimum >= maximum
        if np.any(infeasible):
            # Hard joint bounds take precedence over a nominal acceleration
            # request when the previous command reaches a limit.
            minimum[infeasible] = np.maximum(lower - previous[:7], -self.speed * self.dt)[infeasible]
            maximum[infeasible] = np.minimum(upper - previous[:7], self.speed * self.dt)[infeasible]
        middle = (lower + upper) / 2
        nullspace = np.eye(7) - np.linalg.pinv(jacobian, rcond=0.01) @ jacobian
        posture = nullspace @ (posture_gain * np.tanh(middle - previous[:7]) * self.dt)
        result = lsq_linear(
            np.vstack((jacobian, 0.003 * np.eye(7))),
            np.r_[position, rotation_weight * angular, 0.003 * posture],
            bounds=(minimum - 1e-10, maximum + 1e-10),
            # At 60 Hz the bound-scaled gradient can be tiny before the
            # Cartesian task is solved. Use the dense active-set solution.
            method="bvls",
            tol=1e-12,
        )
        command = previous.copy()
        command[:7] += result.x
        if arm.gripper and opening is not None:
            command[-2:] += np.clip(opening - command[-2:], -0.012 * self.dt, 0.012 * self.dt)
        accepted = False
        first_collision = None
        for fraction in (1, 0.5, 0.25, 0.125, 0):
            candidate = previous + fraction * (command - previous)
            depth, pair = self.interval_clearance(index, previous, candidate)
            if depth > self.clearance_limit and first_collision is None:
                first_collision = {"depth_m": depth, "pair": pair}
            if depth <= self.clearance_limit:
                accepted = True
                command = candidate
                break
        arm.fk(previous)
        if not accepted:
            command = previous
        self.velocity[index] = (command[:7] - previous[:7]) / self.dt
        self.collision_stop = first_collision
        return command

    def pose_configuration(
        self,
        index,
        pose,
        *,
        opening=0.035,
        minimum_tcp_z=None,
        search_redundancy=False,
        continuous_tcp=False,
        prefer_nearby=False,
        endpoint_only=False,
        minimum_joint_margin=0.0,
        path_search_seconds=15.0,
        preferred_configuration=None,
        preferred_path=None,
        retarget_path_endpoint=False,
    ):
        """Find a reachable configuration and, unless endpoint_only, check its path."""
        if endpoint_only and (continuous_tcp or preferred_path is not None or retarget_path_endpoint):
            raise ValueError("ENDPOINT_ONLY_CONFLICTS_WITH_PATH_OPTIONS")
        arm = self.arms[index]
        original = arm.q.copy()
        original_tcp = arm.tcp().copy()
        lower = arm.model.joint_limit_lower.numpy()
        upper = arm.model.joint_limit_upper.numpy()
        seeds = [original.copy(), self.home[index].copy(), 0.5 * (original + self.home[index])]
        if preferred_configuration is not None:
            preferred = np.asarray(preferred_configuration, dtype=float)
            if preferred.shape != original.shape or not np.isfinite(preferred).all():
                raise ValueError("INVALID_PREFERRED_JOINT_CONFIGURATION")
            seeds.insert(0, preferred.copy())
        for joint in (1, 2, 3, 4):
            for amount in (-0.6, 0.6):
                seed = original.copy()
                seed[joint] = np.clip(seed[joint] + amount, lower[joint], upper[joint])
                seeds.append(seed)
        if search_redundancy:
            rng = np.random.default_rng(719)
            for _ in range(32):
                seed = lower + (upper - lower) * rng.uniform(0.05, 0.95, len(lower))
                if arm.gripper:
                    seed[-2:] = opening
                seeds.append(seed)
        candidates = []
        endpoints = []
        self.paths[index] = []
        self.joint_segments[index] = None
        self.minimum_heights[index] = minimum_tcp_z
        self.last_configuration_checks = []
        self.last_path_searches = []
        if self.ik_backend not in ("newton", "frankik"):
            raise ValueError("UNKNOWN_IK_BACKEND")
        if preferred_path is not None:
            if index != 1 or arm.gripper or continuous_tcp:
                raise ValueError("SAVED_PATH_REQUIRES_EMPTY_CUTTER")
            path = np.asarray(preferred_path, dtype=float)
            if path.ndim != 2 or path.shape[0] < 2 or path.shape[1:] != original.shape or not np.isfinite(path).all():
                raise ValueError("INVALID_SAVED_JOINT_PATH")
            diagnostic = {"ik_backend": "checked_saved_joint_path", "saved_path_valid": False}
            self.last_configuration_checks.append(diagnostic)
            try:
                if np.max(np.abs(path[0] - original)) > 0.05:
                    diagnostic["start_mismatch"] = True
                    return None
                if np.any(path < lower) or np.any(path > upper):
                    diagnostic["joint_limit_violation"] = True
                    return None
                goal = path[-1]
                if preferred_configuration is not None and np.max(np.abs(goal - preferred)) > 1e-4:
                    diagnostic["endpoint_mismatch"] = True
                    return None
                set_joints(arm, goal)
                error = float(np.linalg.norm(arm.tcp()[:3] - pose[:3]))
                angle = float(2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ pose[3:]), 0, 1)))
                if retarget_path_endpoint and (error > 0.0015 or angle > 0.035):
                    diagnostic.update(source_endpoint_error_m=error, source_endpoint_angle_rad=angle)
                    if error > 0.04 or angle > 0.35:
                        diagnostic["retarget_distance_rejected"] = True
                        return None
                    goal = np.clip(arm.solve(pose, opening=opening, iterations=160), lower, upper)
                    if np.max(np.abs(goal - path[-1])) > 0.35:
                        diagnostic["retarget_joint_change_rejected"] = True
                        return None
                    diagnostic["source_endpoint_q"] = path[-1].tolist()
                    diagnostic["resolved_endpoint_q"] = goal.tolist()
                    diagnostic["ik_backend"] = "checked_saved_joint_path_single_seed_retarget"
                    path = path.copy()
                    path[-1] = goal
                    set_joints(arm, goal)
                    error = float(np.linalg.norm(arm.tcp()[:3] - pose[:3]))
                    angle = float(2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ pose[3:]), 0, 1)))
                margin = float(np.minimum(goal[:7] - lower[:7], upper[:7] - goal[:7]).min())
                diagnostic.update(position_error_m=error, angle_error_rad=angle, minimum_joint_margin_rad=margin)
                if error > 0.0015 or angle > 0.035 or margin < minimum_joint_margin:
                    return None
                # Include the small measured displacement from the recorded start.
                for start, end in zip(np.vstack((original, path)), path, strict=False):
                    count = 1 + max(3, int(np.ceil(np.max(np.abs(end - start)) / self.path_resolution[index])))
                    for fraction in np.linspace(0, 1, count):
                        arm.fk(start + fraction * (end - start))
                        depth, pair = self.clearance(index)
                        if depth > self.clearance_limit:
                            diagnostic.update(collision_depth_m=depth, collision_pair=pair)
                            return None
                        if minimum_tcp_z is not None and arm.tcp()[2] < minimum_tcp_z:
                            diagnostic["payload_height_violation"] = True
                            return None
                first = 0 if np.max(np.abs(path[0] - original)) > 1e-7 else 1
                self.paths[index] = [q.copy() for q in path[first:]]
                diagnostic["saved_path_valid"] = True
                return goal.copy()
            finally:
                set_joints(arm, original)

        def options():
            if preferred_configuration is not None:
                yield seeds.pop(0), "newton_lm", True
            if self.ik_backend == "frankik":
                set_joints(arm, original)
                if index not in self._geometric_candidates:
                    self._geometric_candidates[index] = _GeometricCandidates(arm)
                for q in self._geometric_candidates[index].solve(pose, original, opening=opening, gripper=arm.gripper):
                    yield q, "frankik_geometric", True
                if candidates:
                    return
            for seed_index, seed in enumerate(seeds):
                yield seed, "newton_lm", seed_index == 0

        for seed, backend, nearby in options():
            if backend == "frankik_geometric":
                goal = seed.copy()
            else:
                set_joints(arm, seed)
                goal = np.clip(arm.solve(pose, opening=opening, iterations=160), lower, upper)
            set_joints(arm, goal)
            error = np.linalg.norm(arm.tcp()[:3] - pose[:3])
            angle = 2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ pose[3:]), 0, 1))
            diagnostic = {"position_error_m": float(error), "angle_error_rad": float(angle)}
            diagnostic["ik_backend"] = backend
            self.last_configuration_checks.append(diagnostic)
            if error > 0.0015 or angle > 0.035:
                continue
            margin = np.minimum(goal[:7] - lower[:7], upper[:7] - goal[:7])
            diagnostic["minimum_joint_margin_rad"] = float(margin.min())
            if margin.min() < minimum_joint_margin:
                diagnostic["joint_margin_rejected"] = True
                continue
            depth, pair = self.clearance(index)
            if depth > self.clearance_limit:
                diagnostic.update(endpoint_collision_depth_m=depth, endpoint_collision_pair=pair)
                continue
            if endpoint_only:
                if minimum_tcp_z is not None and arm.tcp()[2] < minimum_tcp_z:
                    diagnostic["payload_height_violation"] = True
                    continue
                set_joints(arm, original)
                return goal.copy()
            endpoints.append(goal.copy())
            safe = True
            for t in np.linspace(
                0, 1, 1 + max(3, int(np.ceil(np.max(np.abs(goal - original)) / self.path_resolution[index])))
            ):
                arm.fk(original + t * (goal - original))
                if continuous_tcp:
                    expected = original_tcp[:3] + t * (pose[:3] - original_tcp[:3])
                    angle = 2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ original_tcp[3:]), 0, 1))
                    if np.linalg.norm(arm.tcp()[:3] - expected) > 0.015 or angle > 0.12:
                        diagnostic["held_tcp_excursion"] = True
                        safe = False
                        break
                depth, pair = self.clearance(index)
                if minimum_tcp_z is not None and arm.tcp()[2] < minimum_tcp_z:
                    diagnostic["payload_height_violation"] = True
                    safe = False
                    break
                if depth > self.clearance_limit:
                    diagnostic.update(path_fraction=float(t), collision_depth_m=depth, collision_pair=pair)
                    safe = False
                    break
            if safe:
                score = np.linalg.norm(goal[:7] - original[:7]) + 0.02 * np.sum(1 / np.maximum(margin, 0.03))
                candidates.append((score, goal.copy()))
                if prefer_nearby and nearby:
                    break
        set_joints(arm, original)
        if candidates:
            return min(candidates, key=lambda v: v[0])[1]
        # The cut-site IK can be accurate while its direct joint connection
        # sweeps the cutter through the upper arm. Search a geometric path for
        # the empty cutter; all cable evolution still comes from the solver.
        if not continuous_tcp and (index == 1 or minimum_tcp_z is not None or search_redundancy):
            for goal in sorted(endpoints, key=lambda q: np.linalg.norm(q[:7] - original[:7]))[:3]:
                path = self._joint_path(index, original, goal, seconds=path_search_seconds)
                self.last_path_searches.append(dict(getattr(self, "last_path_search", {})))
                if path:
                    self.paths[index] = path[1:]
                    return goal
        return None

    def insertion_clearance(self, index, start, pose, *, closing_angle, opening=None):
        """Preview a straight TCP insertion and blade closure, restoring robot FK.

        Seed each IK solve from the preceding insertion sample to retain the
        approach branch. Check the intervening joint segments against the full
        workcell; soft cable motion is resolved only during physical execution.
        """
        arm = self.arms[index]
        original = arm.q.copy()
        lower = arm.model.joint_limit_lower.numpy()
        upper = arm.model.joint_limit_upper.numpy()
        try:
            set_joints(arm, start)
            origin = arm.tcp().copy()
            rotation_distance = 2 * np.arccos(np.clip(abs(origin[3:] @ pose[3:]), 0, 1))
            count = max(
                2,
                1 + int(np.ceil(np.linalg.norm(pose[:3] - origin[:3]) / 0.008)),
                1 + int(np.ceil(rotation_distance / 0.08)),
            )
            previous = start.copy()
            waypoints = [previous.tolist()]
            for fraction in np.linspace(0, 1, count)[1:]:
                target = np.r_[
                    origin[:3] + fraction * (pose[:3] - origin[:3]),
                    slerp(origin[3:], pose[3:], fraction),
                ]
                kwargs = {"iterations": 100}
                if opening is not None:
                    kwargs["opening"] = opening
                goal = np.clip(arm.solve(target, **kwargs), lower, upper)
                set_joints(arm, goal)
                error = float(np.linalg.norm(arm.tcp()[:3] - target[:3]))
                angle = float(2 * np.arccos(np.clip(abs(arm.tcp()[3:] @ target[3:]), 0, 1)))
                if error > 0.0015 or angle > 0.035:
                    return {"clear": False, "position_error_m": error, "angle_error_rad": angle}
                samples = max(2, 1 + int(np.ceil(np.max(np.abs(goal - previous)) / 0.02)))
                for joint_fraction in np.linspace(0, 1, samples):
                    arm.fk(previous + joint_fraction * (goal - previous))
                    depth, pair = self.clearance(index)
                    if depth > self.clearance_limit:
                        return {"clear": False, "collision_depth_m": depth, "collision_pair": pair}
                set_joints(arm, goal)
                previous = goal
                waypoints.append(goal.tolist())
            start_angle = 0.8 if self.tool is None else self.tool.angle
            for angle in np.linspace(start_angle, closing_angle, 9):
                depth, pair = self.guard.penetration(angle=float(angle))
                if depth > self.clearance_limit:
                    return {"clear": False, "collision_depth_m": depth, "collision_pair": pair}
            return {"clear": True, "joint_waypoints": waypoints}
        finally:
            set_joints(arm, original)

    def pickup_clearance(self, index, pose, *, opening, closing_angle):
        """Rotate the open hand above the head before descending with fixed orientation."""
        arm = self.arms[index]
        start = arm.q.copy()
        origin = arm.tcp().copy()
        lifted = origin.copy()
        lifted[2] = max(origin[2], pose[2] + 0.05)
        aligned = lifted.copy()
        aligned[3:] = pose[3:]
        waypoints = [start.tolist()]
        for target in (lifted, aligned, pose):
            preview = self.insertion_clearance(index, start, target, opening=opening, closing_angle=closing_angle)
            if not preview["clear"]:
                return preview
            waypoints.extend(preview["joint_waypoints"][1:])
            start = np.asarray(waypoints[-1])
        return {"clear": True, "joint_waypoints": waypoints}

    def insertion_spline(self, index, waypoints, *, cartesian_speed=0.015):
        """Retain the checked IK branch with a smooth, bounded joint trajectory."""
        from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator  # noqa: PLC0415

        arm = self.arms[index]
        self.last_insertion_spline_check = {"valid": False}
        original = arm.q.copy()
        waypoints = np.asarray(waypoints)
        lower = arm.model.joint_limit_lower.numpy()
        upper = arm.model.joint_limit_upper.numpy()
        projected = np.clip(waypoints, lower, upper)
        change = np.max(np.abs(projected - waypoints), axis=0)
        tolerance = np.full(len(lower), 1e-4)
        if getattr(arm, "gripper", False):
            tolerance[7:] = 1e-6
        self.last_insertion_spline_check["command_projection_rad_m"] = change.tolist()
        if np.any(change > tolerance):
            self.last_insertion_spline_check["reason"] = "JOINT_WAYPOINT_OUTSIDE_LIMITS"
            return None
        # Soft dynamic joint limits can leave the measured start a few
        # microradians outside its limit. Project commands, never physical poses.
        waypoints = projected
        keep = np.r_[True, np.max(np.abs(np.diff(waypoints, axis=0)), axis=1) > 1e-9]
        waypoints = waypoints[keep]
        if len(waypoints) == 1:
            waypoints = np.repeat(waypoints, 2, axis=0)
        try:
            waypoint_tcp = []
            for q in waypoints:
                arm.fk(q)
                waypoint_tcp.append(arm.tcp()[:3])
        finally:
            set_joints(arm, original)
        difference = np.abs(np.diff(waypoints, axis=0))
        costs = np.maximum(
            np.max(difference[:, :7], axis=1) / self.speed,
            np.linalg.norm(np.diff(waypoint_tcp, axis=0), axis=1) / cartesian_speed,
        )
        if getattr(arm, "gripper", False):
            costs = np.maximum(costs, np.max(difference[:, 7:], axis=1) / 0.012)
        # Allocate parameter intervals by actual actuator/TCP travel. A large
        # finger opening in the first knot must not slow all later knots.
        knots = np.r_[0.0, np.cumsum(np.maximum(costs, self.dt))]
        knots /= knots[-1]
        curve = CubicSpline(knots, waypoints, bc_type="clamped")
        samples = np.linspace(0, 1, 1001)
        configurations = curve(samples)
        if np.any(configurations < lower) or np.any(configurations > upper):
            # A C2 interpolant can overshoot a valid joint-limit plateau.
            # Shape-preserving cubic slopes retain the checked joint range;
            # zero endpoint slopes also retain rest-to-rest execution.
            slopes = PchipInterpolator(knots, np.asarray(waypoints))(knots, 1)
            slopes[[0, -1]] = 0
            curve = CubicHermiteSpline(knots, np.asarray(waypoints), slopes)
            configurations = curve(samples)
            if np.any(configurations < lower) or np.any(configurations > upper):
                self.last_insertion_spline_check["reason"] = "JOINT_LIMIT_INTERPOLATION"
                return None
        velocity = float(np.abs(curve(samples, 1)[:, :7]).max())
        acceleration = float(np.abs(curve(samples, 2)[:, :7]).max())
        duration = max(velocity / self.speed, np.sqrt(acceleration / self.acceleration), self.dt)
        if getattr(arm, "gripper", False):
            duration = max(duration, float(np.abs(curve(samples, 1)[:, 7:]).max()) / 0.012)
        # Sample the spline in joint space, including its curvature between IK
        # knots. The checked 60 Hz intervals remain guarded during execution.
        points = []
        try:
            for sample, q in zip(samples, configurations, strict=True):
                arm.fk(q)
                depth, pair = self.clearance(index)
                if depth > self.clearance_limit:
                    self.last_insertion_spline_check.update(
                        reason="SPLINE_COLLISION", parameter=float(sample), depth_m=depth, pair=pair
                    )
                    return None
                points.append(arm.tcp()[:3])
        finally:
            set_joints(arm, original)
        cartesian_rate = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max()) * (len(samples) - 1)
        duration = 1.02 * max(duration, cartesian_rate / cartesian_speed)
        self.last_insertion_spline_check.update(valid=True, duration_s=duration)
        return {"curve": curve, "duration": duration, "elapsed": 0.0}

    def insertion_command(self, index, plan):
        """Advance a checked insertion without re-solving velocity IK."""
        arm = self.arms[index]
        previous = arm.q.copy()
        next_time = min(plan["duration"], plan["elapsed"] + self.dt)
        command = np.asarray(plan["curve"](next_time / plan["duration"]))
        depth, pair = self.interval_clearance(index, previous, command)
        self.collision_stop = None
        if depth > self.clearance_limit:
            command = previous
            self.collision_stop = {"depth_m": depth, "pair": pair}
        else:
            plan["elapsed"] = next_time
        arm.fk(previous)
        self.velocity[index] = (command[:7] - previous[:7]) / self.dt
        return command

    def _joint_path(self, index, start, goal, *, seconds=15):
        """Search a collision-checked joint connection using RRT-Connect."""
        arm = self.arms[index]
        rng = np.random.default_rng(731)
        lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
        started = time.monotonic()
        budget = seconds * (2 if self.path_resolution[index] < 0.01 else 1)
        deadline = started + budget

        def safe(a, b):
            count = max(2, 1 + int(np.ceil(np.max(np.abs(b - a)) / self.path_resolution[index])))
            for t in np.linspace(0, 1, count):
                arm.fk(a + t * (b - a))
                if self.minimum_heights[index] is not None and arm.tcp()[2] < self.minimum_heights[index]:
                    return False
                if self.clearance(index)[0] > self.clearance_limit:
                    return False
            return True

        trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]

        def extend(tree, target):
            qs, parents = tree
            near = int(np.argmin([np.linalg.norm(q - target) for q in qs]))
            previous = qs[near]
            candidate = previous + (target - previous) * min(1, 0.30 / max(np.linalg.norm(target - previous), 1e-12))
            if not safe(previous, candidate):
                return None
            qs.append(candidate)
            parents.append(near)
            return len(qs) - 1

        def trace(tree, i):
            path = []
            while i >= 0:
                path.append(tree[0][i])
                i = tree[1][i]
            return path

        result = None
        try:
            for iteration in range(900):
                if time.monotonic() > deadline:
                    break
                side = iteration % 2
                first, second = trees[side], trees[1 - side]
                target = second[0][0] if rng.random() < 0.2 else rng.uniform(lower, upper)
                a = extend(first, target)
                if a is None:
                    continue
                for _ in range(80):
                    if time.monotonic() > deadline:
                        break
                    b = extend(second, first[0][a])
                    if b is None:
                        break
                    if np.linalg.norm(second[0][b] - first[0][a]) < 1e-8:
                        result = trace(first, a)[::-1] + trace(second, b)[1:]
                        if side == 1:
                            result.reverse()
                        break
                if result is not None:
                    break
            if result:
                for _ in range(30):
                    if len(result) < 3:
                        break
                    a, b = sorted(rng.choice(len(result), 2, replace=False))
                    if b > a + 1 and safe(result[a], result[b]):
                        result = result[: a + 1] + result[b:]
        finally:
            arm.fk(start)
        ended = time.monotonic()
        self.last_path_search = {
            "requested_budget_s": float(seconds),
            "effective_budget_s": float(budget),
            "elapsed_wall_s": ended - started,
            "iterations_attempted": iteration + 1,
            "nodes_per_tree": [len(tree[0]) for tree in trees],
            "found": result is not None,
            "budget_exhausted": result is None and ended >= deadline,
        }
        return result

    def joint_arrived(self, index, goal):
        """Require the rate profile to finish before advancing to another segment."""
        segment = self.joint_segments[index]
        return (
            segment is not None
            and segment["elapsed"] >= segment["duration"]
            and np.max(np.abs(segment["goal"][:7] - goal[:7])) < 1e-7
            and np.max(np.abs(self.arms[index].q[:7] - goal[:7])) < 0.0002
        )

    def transfer_duration(self, index, goal):
        path = self.paths[index]
        if not path or np.max(np.abs(path[-1] - goal)) >= 1e-7:
            path = [goal]
        points = [self.arms[index].q, *path]
        duration = 0.0
        for start, end in pairwise(points):
            distance = float(np.max(np.abs(end[:7] - start[:7])))
            ramp = min(self.speed / self.acceleration, np.sqrt(distance / self.acceleration))
            duration += 2 * ramp + max(0, distance / self.speed - ramp)
        return duration

    def joint_command(self, index, goal, *, opening=None):
        """Execute each checked joint segment with synchronized trapezoidal rates."""
        arm = self.arms[index]
        previous = arm.q.copy()
        path = self.paths[index]
        segment = self.joint_segments[index]
        if path and np.max(np.abs(path[-1] - goal)) < 1e-7:
            if len(path) > 1 and self.joint_arrived(index, path[0]):
                path.pop(0)
            goal = path[0]
        if segment is None or np.max(np.abs(segment["goal"][:7] - goal[:7])) > 1e-7:
            distance = float(np.max(np.abs(goal[:7] - previous[:7])))
            ramp = min(self.speed / self.acceleration, np.sqrt(distance / self.acceleration))
            cruise = max(0.0, distance / self.speed - ramp)
            segment = {
                "start": previous.copy(),
                "goal": goal.copy(),
                "distance": distance,
                "ramp": ramp,
                "duration": 2 * ramp + cruise,
                "elapsed": 0.0,
            }
            self.joint_segments[index] = segment
        next_time = min(segment["duration"], segment["elapsed"] + self.dt)
        ramp, duration, distance = segment["ramp"], segment["duration"], segment["distance"]
        if next_time <= ramp:
            travelled = 0.5 * self.acceleration * next_time**2
        elif next_time >= duration - ramp:
            travelled = distance - 0.5 * self.acceleration * (duration - next_time) ** 2
        else:
            travelled = 0.5 * self.acceleration * ramp**2 + self.acceleration * ramp * (next_time - ramp)
        fraction = 1.0 if distance < 1e-12 else float(np.clip(travelled / distance, 0, 1))
        command = previous.copy()
        command[:7] = segment["start"][:7] + fraction * (goal[:7] - segment["start"][:7])
        if arm.gripper:
            target = goal[-1] if opening is None else opening
            command[-2:] += np.clip(target - command[-2:], -0.012 * self.dt, 0.012 * self.dt)
        self.collision_stop = None
        for joint_fraction in np.linspace(0, 1, 5):
            arm.fk(previous + joint_fraction * (command - previous))
            depth, pair = self.clearance(index)
            too_low = self.minimum_heights[index] is not None and arm.tcp()[2] < self.minimum_heights[index] - 1e-5
            if depth > self.clearance_limit or too_low:
                self.collision_stop = {"depth_m": depth, "pair": pair, "interval_fraction": float(joint_fraction)}
                self.path_resolution[index] = 0.002
                break
        if self.collision_stop is not None:
            command = previous
        else:
            segment["elapsed"] = next_time
        arm.fk(previous)
        self.velocity[index] = (command[:7] - previous[:7]) / self.dt
        return command
