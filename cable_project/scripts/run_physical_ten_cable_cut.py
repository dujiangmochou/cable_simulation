# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the random ten-cable workcell with physics and live contact feedback.

No cable centerlines, rigid poses, velocities or material histories are edited
after restoring the accepted initial or continuation state. No grasp attachments, mouse forces,
scripted cut coordinates or geometric drop/packing functions are used.
"""

import argparse
import faulthandler
import hashlib
import json
import signal
import time
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._episode_geometry import _segment_distances
from cable_sim.data_cable import _cpu_graphs_available
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.examples.cable._physical_checkpoint import restore_controller, save_controller, topology_changes
from cable_sim.examples.cable._physical_workcell import (
    CartesianServo,
    MaterialClearance,
    _connector_support_bounds,
    arm_wire_contacts,
    cell_axes,
    collection_containment,
    collection_inventory,
    contact_between,
    load_physical_workcell,
    pad_contacts,
    pile_exit_connections,
    query_workcell_contacts,
    set_joints,
)
from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

_GRIPPING_PHASES = (
    "close_gripper",
    "pull",
    "plan_pull_reposition",
    "move_pull_reposition",
    "settle_pull",
    "settle_free_fragment",
    "settle_cutter_retry",
    "align_cutter",
    "insert_cutter",
    "close_cutter",
    "wait_cut_relaxation",
    "withdraw_cutter",
    "lift_for_basket",
    "plan_basket",
    "move_above_basket",
    "orient_above_basket",
    "reconfigure_payload",
    "carry_front_payload",
    "settle_front_payload",
    "settle_above_basket",
    "lower_into_basket",
)
_PAYLOAD_ROTATION_LIMIT = np.pi / 2


def _downward_exit_orientation(quaternion, local_exit):
    """Align the carried material axis with gravity while leaving its yaw free."""
    direction = rotate(quaternion, local_exit)
    direction /= np.linalg.norm(direction)
    angle = float(np.arccos(np.clip(-direction[2], -1, 1)))
    if angle < 1e-7:
        return quaternion.copy()
    axis = np.cross(direction, [0.0, 0.0, -1.0])
    if np.linalg.norm(axis) < 1e-7:
        axis = np.array([1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    return multiply(np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)], quaternion)


def _set_control_iterations(controller, iterations, *, block_dim=None):
    """Keep the solve budget and launch geometry current, invalidating stale graphs."""
    asset = controller.r.asset
    if iterations != asset.solver.iterations or (
        block_dim is not None and block_dim != getattr(asset.solver, "rigid_body_block_dim", 256)
    ):
        asset.solver.iterations = iterations
        if block_dim is not None:
            asset.solver.rigid_body_block_dim = block_dim
        asset._step_graphs.clear()
    return iterations


def _slow_single_joint_posture(plan):
    """Recognize clamped one-joint cubics with a bounded angular speed [rad/s]."""
    curve, duration = plan.get("curve"), plan.get("duration", 0)
    if (
        curve is None
        or duration <= 0
        or len(curve.x) != 2
        or not np.array_equal(curve.x, [0.0, 1.0])
        or curve.c.shape[0] > 4
    ):
        return False
    endpoint_rate = np.asarray(curve([0.0, 1.0], 1))[:, :7] / duration
    if np.max(np.abs(endpoint_rate)) > 1e-7:
        return False
    # A cubic clamped at both ends has its sole speed maximum at the midpoint.
    rate = np.abs(np.asarray(curve(0.5, 1))[:7]) / duration
    return bool(np.count_nonzero(rate > 1e-7) <= 1 and rate.max() <= 0.35)


def _material_motion_bounds(runtime):
    """Bound surface motion about either body-origin or center-of-mass velocities."""
    radii = np.zeros(runtime.asset.model.body_count)
    selected = np.zeros(len(radii), dtype=bool)
    com_offset = np.linalg.norm(runtime.asset.model.body_com.numpy(), axis=1)
    for controller in runtime.controllers:
        for cell in controller.topology.cells:
            selected[cell.body] = True
            radii[cell.body] = cell.length / 2 + cell.radius + com_offset[cell.body]
    poses = runtime.asset.state.body_q.numpy()
    bounds = _connector_support_bounds(runtime, poses)
    for view in runtime.views:
        for body, shapes in zip(view.plug_bodies, view.plug_shapes, strict=True):
            selected[body] = True
            for shape in shapes:
                extent = np.max(np.abs(bounds[shape] - poses[body, :3]), axis=0)
                radii[body] = max(radii[body], float(np.linalg.norm(extent)) + com_offset[body])
    ids = np.flatnonzero(selected)
    return ids, radii[ids]


def _contact_motion_bound(poses, velocities, com, body0, body1, point0, point1, radii, gap=0.02):
    """Bound relative witness motion using Newton's COM-based spatial velocities."""
    if not len(body0):
        return 0.0
    radius0, radius1 = np.zeros(len(body0)), np.zeros(len(body1))
    valid0, valid1 = body0 >= 0, body1 >= 0
    radius0[valid0], radius1[valid1] = radii[body0[valid0]], radii[body1[valid1]]
    selected = radius0 + radius1 > 0
    if not np.any(selected):
        return 0.0
    com_world = poses[:, :3] + rotate(poses[:, 3:], com)

    def witness_velocity(bodies, points):
        linear, angular = np.zeros((len(bodies), 3)), np.zeros((len(bodies), 3))
        valid = bodies >= 0
        body = bodies[valid]
        world = poses[body, :3] + rotate(poses[body, 3:], points[valid])
        angular[valid] = velocities[body, 3:]
        linear[valid] = velocities[body, :3] + np.cross(angular[valid], world - com_world[body])
        return linear, angular

    linear0, angular0 = witness_velocity(body0, point0)
    linear1, angular1 = witness_velocity(body1, point1)
    bound = (
        np.linalg.norm(linear0 - linear1, axis=1)
        + 2 * (radius0 + radius1) * np.linalg.norm(angular0 - angular1, axis=1)
        + gap * (np.linalg.norm(angular0, axis=1) + np.linalg.norm(angular1, axis=1))
    )
    return float(bound[selected].max())


def _relative_contact_motion(runtime, material_ids, material_radii):
    """Query approaching contacts for timestep selection, separately from force contacts."""
    asset = runtime.asset
    revisions = tuple(controller.topology.revision for controller in runtime.controllers)
    probe = getattr(runtime, "_motion_budget_probe", None)
    if probe is None or probe["model"] is not asset.model or probe["revisions"] != revisions:
        pipeline = newton.CollisionPipeline(asset.model, contact_matching="disabled", speculative_contact_gap_max=0.02)
        radii = np.zeros(asset.model.body_count)
        radii[material_ids] = material_radii
        probe = {
            "model": asset.model,
            "revisions": revisions,
            "pipeline": pipeline,
            "contacts": pipeline.contacts(),
            "shape_body": asset.model.shape_body.numpy(),
            "com": asset.model.body_com.numpy(),
            "radii": radii,
        }
        runtime._motion_budget_probe = probe
    probe["pipeline"].collide(asset.state, probe["contacts"], dt=1 / 60)
    poses, velocities = asset.state.body_q.numpy(), asset.state.body_qd.numpy()
    maximum = 0.0
    for contacts in (probe["contacts"], asset.contacts):
        count = int(contacts.rigid_contact_count.numpy()[0])
        if count > contacts.rigid_contact_shape0.shape[0]:
            return 1e6
        a = contacts.rigid_contact_shape0.numpy()[:count]
        b = contacts.rigid_contact_shape1.numpy()[:count]
        maximum = max(
            maximum,
            _contact_motion_bound(
                poses,
                velocities,
                probe["com"],
                probe["shape_body"][a],
                probe["shape_body"][b],
                contacts.rigid_contact_point0.numpy()[:count],
                contacts.rigid_contact_point1.numpy()[:count],
                probe["radii"],
            ),
        )
    return maximum


class Controller:
    def __init__(self, runtime, basket, guard):
        self.r, self.basket, self.guard = runtime, basket, guard
        self.left, self.right = runtime.robots.arms
        for arm in runtime.robots.arms:
            arm.use_graph = arm.model.device.is_cuda or _cpu_graphs_available()
        self.servo = CartesianServo(runtime.robots.arms, guard, tool=runtime.tool)
        self.material_probe = MaterialClearance(runtime)
        self.pad_half_extents = runtime.asset.model.shape_scale.numpy()[self.left.pads[0]].copy()
        for cutter in runtime.controllers:
            cutter.automatic_cutting = False
        self.phase = "settle_material"
        self.entered = 0.0
        self.failure = None
        self.attempted = set()
        self.attempt_points = {}
        self.selections = []
        self.goal = self.left.tcp().copy()
        self.right_home = self.right.tcp().copy()
        self.opening = 0.035
        self.stable = 0.0
        self.progress = []
        self.cut_s = None
        self.cut_direction = None
        self.cut_roll = 0.0
        self.cut_feed = 0.065
        self.skip_after_withdrawal = False
        self.cut_count = 0
        self.desired_angle = runtime.tool.angle
        self.collected = []
        self.collected_bodies = set()
        self.logs = []
        self.slip_seconds = 0.0
        self.drop_target_xy = basket.drop_xy.copy()
        self.basket_adjustments = 0
        self.basket_debug = None
        self.cut_window = []
        self.pull_replans = 0
        self.pull_direction_changes = 0
        self.prefer_inward_pull = False
        self.rejected_cut_poses = set()
        self.cut_contact_conflicts = {}
        self.recovering_empty_gripper = False
        self.pickup_tracking_replans = 0
        self.pickup_pad_contact_limit = 0.0001
        self.pickup_failures = []
        self.cut_authorized = False
        self.resume_pull_after_withdrawal = False
        self.withdrawal_started = None
        self.withdrawal_replans = 0
        self.withdrawal_budget = 25.0
        self.retreat_replans = 0

    def transition(self, phase):
        previous = getattr(self, "phase", None)
        withdrawal = ("settle_free_fragment", "withdraw_cutter")
        if phase in withdrawal and (previous not in withdrawal or getattr(self, "withdrawal_started", None) is None):
            self.withdrawal_started = self.r.time
            self.withdrawal_replans = 0
            self.withdrawal_budget = 25.0
        elif phase not in withdrawal:
            self.withdrawal_started = None
        if phase == "release_failed_grasp":
            self.goal = self.left.tcp().copy()
            self.pregrasp_opening = self.opening = 0.035
        if phase == "retreat_failed_grasp" and previous != phase:
            self.retreat_replans = 0
            self.retreat_move_budget = 18.0
        self.phase, self.entered, self.stable = phase, self.r.time, 0.0
        if phase == "stopped":
            self.r.robots.commands = [arm.q.copy() for arm in self.r.robots.arms]
        if phase == "lift_for_basket":
            self.basket_lift_start_z = float(self.left.tcp()[2])
            self.basket_lift_budget = 18.0
            self.drop_target_xy = self.basket.center + np.array([0.06, 0.0])
            self.basket_adjustments = 0
            self.minimum_basket_height = 0.0
            self.basket_lifts = 0
            self.basket_orientations = 0
            self.basket_orientation_before_clearance = False
            self.payload_reconfiguration_before_clearance = False
            self.clearance_posture_reconfigurations = 0
            self.clearance_recovery_pending = False
            self.payload_reconfigurations = 0
            self.payload_settle_delay = 0.4
            self.payload_front_prepared = False
            self.wrist_workspace_pending = False
            self.basket_deposit_started = False
            self.basket_cartesian_plan = None
            self.basket_lowered = False
            self.basket_withdrawal_attempts = 0
        if phase == "plan_basket":
            self.basket_lowered = False
        if phase == "settle_pull":
            self.cut_window = []
        print(json.dumps({"time_s": round(self.r.time, 3), "phase": phase, "failure": self.failure}), flush=True)

    def point(self):
        poses = self.r.asset.state.body_q.numpy()
        if self.body is not None:
            pose = poses[self.body]
            return pose[:3] + rotate(pose[3:], getattr(self, "grasp_local", [0, 0, -0.009]))
        return self.r.section(self.wire, self.grasp_s)[0]

    def contacts(self):
        return pad_contacts(
            getattr(self.r, "_contact_observation", self.r.asset),
            self.left.pads,
            self.grasp_shapes,
            jaw_axis=rotate(self.left.tcp()[3:], [0, 1, 0]),
        )

    def held_brake_command(self):
        """Brake the arm while retaining the live finger-compression feedback."""
        command = self.servo.brake_command(0)
        command[-2:] += np.clip(self.closed - command[-2:], -0.012 / 60, 0.012 / 60)
        return command

    def tension(self):
        """Estimate elastic material reaction opposing the current pull direction.

        The legacy log name is retained, but transverse loading must not be
        discarded when the held connector is not aligned with the pull.
        Damping and contact forces acting directly on the held body are excluded.
        """
        asset = self.r.asset
        model = asset.model
        p = asset.state.body_q.numpy().astype(float)
        body = self.body
        if body is None:
            cell = min(self.fragment(), key=lambda c: abs((c.lo + c.hi) / 2 - self.grasp_s))
            body = cell.body
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        enabled = model.joint_enabled.numpy() & model.vbd.cosserat_enabled.numpy()
        xp, xc = model.joint_X_p.numpy().astype(float), model.joint_X_c.numpy().astype(float)
        stiffness = model.vbd.cosserat_linear_stiffness.numpy()
        candidates = np.flatnonzero(((parents == body) | (children == body)) & enabled)
        reaction = np.zeros(3)
        for j in candidates:
            a = p[parents[j]] if parents[j] >= 0 else np.array([0, 0, 0, 0, 0, 0, 1.0])
            b = p[children[j]]
            # Match the native elastic force K*gap and avoid subtracting two
            # large world-anchor positions to recover a micrometre strain.
            gap = (b[:3] - a[:3]) + (rotate(b[3:], xc[j, :3]) - rotate(a[3:], xp[j, :3]))
            rotation = multiply(a[3:], xp[j, 3:])
            local = rotate(inverse(rotation), gap)
            k = stiffness[j]
            force = rotate(rotation, np.array([k[1], k[2], k[0]]) * local)
            reaction += force if parents[j] == body else -force
        direction = np.asarray(getattr(self, "direction", [0, 0, 1]), dtype=float)
        direction = direction / max(np.linalg.norm(direction), 1e-12)
        resistance = max(0.0, float(-reaction @ direction))
        self.load_debug = {
            "body": int(body),
            "material_joints": candidates.tolist(),
            "elastic_reaction_N": reaction.tolist(),
            "pull_direction": direction.tolist(),
            "opposing_load_N": resistance,
        }
        return resistance

    def grip_width(self, rotation=None):
        if self.body is None:
            return max(0.0005, float(self.r.views[self.wire].radius_at(np.array([self.grasp_s]))[0]) - 0.00015)
        pose = self.r.asset.state.body_q.numpy()[self.body]
        jaw = rotate(self.left.tcp()[3:] if rotation is None else rotation, [0, 1, 0])
        half = np.asarray(self.r.views[self.wire].specs[self.end]["dimensions_m"]["housing"]) / 2
        return max(0.0005, float(np.abs(rotate(pose[3:], np.eye(3)) @ jaw) @ half) - 0.0003)

    def pregrasp_width(self, rotation, *, margin):
        """Clear every real connector proxy about the selected grasp point."""
        if self.body is None:
            return self.grip_width(rotation) + margin
        pose = self.r.asset.state.body_q.numpy()[self.body]
        inverse_rotation = pose[3:].copy()
        inverse_rotation[:3] *= -1
        jaw = rotate(inverse_rotation, rotate(rotation, [0, 1, 0]))
        point = rotate(inverse_rotation, self.point() - pose[:3])
        spec = self.r.views[self.wire].specs[self.end]
        half = np.asarray(spec["dimensions_m"]["housing"]) / 2
        proxies = spec.get("collision", [{"shape": "box", "center_m": [0, 0, -half[2]], "half_extents_m": half}])
        width = 0.0
        for proxy in proxies:
            inverse_proxy = np.asarray(proxy.get("quaternion_xyzw", [0, 0, 0, 1]), dtype=float).copy()
            inverse_proxy[:3] *= -1
            direction = rotate(inverse_proxy, jaw)
            offset = float((np.asarray(proxy["center_m"]) - point) @ jaw)
            kind = proxy["shape"]
            if kind == "box":
                extent = float(np.abs(direction) @ np.asarray(proxy["half_extents_m"]))
            elif kind in ("cylinder", "capsule"):
                radial = np.linalg.norm(direction[:2]) if kind == "cylinder" else 1.0
                extent = proxy["half_length_m"] * abs(direction[2]) + proxy["radius_m"] * radial
            else:
                projected = np.asarray(proxy["vertices_m"]) @ direction + offset
                width = max(width, float(np.max(np.abs(projected))))
                continue
            width = max(width, abs(offset) + extent)
        return width + margin

    def plan_pickup(self, point):
        """Find open-finger clearance and a two-sided capture at the real head."""
        original = self.left.q.copy()
        tangent = (
            self.r.section(self.wire, self.grasp_s)[1]
            if self.body is None
            else rotate(self.r.asset.state.body_q.numpy()[self.body, 3:], [0, 0, 1])
        )
        nominal = _hand_rotation(tangent)
        equivalent = multiply(nominal, [0, 0, 1, 0])
        if abs(equivalent @ self.left.tcp()[3:]) > abs(nominal @ self.left.tcp()[3:]):
            nominal = equivalent
        alternatives = []
        yaws = (0, -np.pi / 12, np.pi / 12, -np.pi / 6, np.pi / 6)
        if self.body is not None:
            yaws += (-np.pi / 4, np.pi / 4, -np.pi / 3, np.pi / 3, -np.pi / 2, np.pi / 2)
        pitches = (0.0,) if self.body is None else (0.0, np.pi / 12, -np.pi / 12, np.pi / 6, -np.pi / 6)
        for lift in (0.0, 0.001, 0.002, 0.003, 0.0045, 0.006, 0.009):
            for yaw, pitch, offset_x in product(yaws, pitches, (0.0, -0.004, 0.004, -0.007, 0.007)):
                rotation = multiply(nominal, [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)])
                rotation = multiply(rotation, [0, np.sin(pitch / 2), 0, np.cos(pitch / 2)])
                closed = self.grip_width(rotation)
                target = np.r_[point, rotation]
                target[:3] += offset_x * rotate(rotation, [1, 0, 0])
                half_z = float(np.abs(rotate(rotation, np.eye(3))[:, 2]) @ self.pad_half_extents)
                target[2] = max(point[2], 0.760, self.basket.table_bounds[1][2] + half_z + 0.0005) + lift
                required_opening = self.pregrasp_width(rotation, margin=0.003)
                if required_opening > 0.035 or self.pickup_path_blocked(point, target, required_opening):
                    continue
                goal = self.servo.pose_configuration(0, target, opening=required_opening, prefer_nearby=True)
                if goal is None:
                    continue
                try:
                    capture = goal.copy()
                    capture[-2:] = 0.0005
                    self.left.fk(capture)
                    self.material_probe.penetration(arm_index=0)
                    count, _depths = pad_contacts(
                        self.material_probe, self.left.pads, self.grasp_shapes, jaw_axis=rotate(rotation, [0, 1, 0])
                    )
                finally:
                    self.left.fk(original)
                if count != 2:
                    continue
                for margin in (0.003, 0.0015, 0.008, 0.016, 0.026):
                    opening = self.pregrasp_width(rotation, margin=margin)
                    if opening > 0.035 or self.pickup_path_blocked(point, target, opening):
                        continue
                    candidate = goal.copy()
                    candidate[-2:] = opening
                    safe = True
                    predicted_overlap = 0.0
                    try:
                        for fraction in np.linspace(0, 1, 10):
                            probe = original + fraction * (candidate - original)
                            self.left.fk(probe)
                            depth, _pair = self.material_probe.penetration(arm_index=0, minimum_gap=0.0003)
                            predicted_overlap = max(predicted_overlap, depth)
                            if self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002:
                                safe = False
                                break
                    finally:
                        self.left.fk(original)
                    if safe:
                        coverage = self.vertical_capture_fraction(point, target[2], rotation=rotation)
                        values = (predicted_overlap, target.copy(), closed, opening, yaw, lift, coverage)
                        if coverage >= 0.5 and predicted_overlap < 0.00035 and self.prepare_pickup(values):
                            return True
                        alternatives.append(values)
        for values in sorted(alternatives, key=lambda v: (v[6] < 0.5, v[0] + 0.01 * (1 - v[6])))[:12]:
            if self.prepare_pickup(values):
                return True
        return False

    def vertical_capture_fraction(self, point, tcp_height, *, rotation=None):
        """Rank finite pad coverage instead of accepting a grazing top edge."""
        if self.body is None:
            radius = float(self.r.views[self.wire].radius_at(np.array([self.grasp_s]))[0])
            low, high = point[2] - radius, point[2] + radius
        else:
            pose = self.r.asset.state.body_q.numpy()[self.body]
            width, height, length = self.r.views[self.wire].specs[self.end]["dimensions_m"]["housing"]
            corners = np.array(
                [[x, y, z] for x in (-width / 2, width / 2) for y in (-height / 2, height / 2) for z in (-length, 0)]
            )
            vertical = pose[2] + rotate(pose[3:], corners)[:, 2]
            low, high = vertical.min(), vertical.max()
        if rotation is None and hasattr(self, "left"):
            rotation = self.left.tcp()[3:]
        half_z = (
            0.00925
            if rotation is None
            else float(
                np.abs(rotate(rotation, np.eye(3))[:, 2])
                @ np.asarray(getattr(self, "pad_half_extents", [0.00875, 0.0076, 0.00925]))
            )
        )
        overlap = max(0.0, min(high, tcp_height + half_z) - max(low, tcp_height - half_z))
        return float(overlap / max(1e-9, min(high - low, 2 * half_z)))

    def prepare_pickup(self, values):
        """Check a continuous robot path; let live soft contacts move the wires."""
        predicted_overlap, target, closed, opening, yaw, lift, coverage = values
        insertion = self.servo.pickup_clearance(0, target, closing_angle=self.r.tool.angle, opening=opening)
        if not insertion["clear"]:
            return False
        plan = self.servo.insertion_spline(0, insertion["joint_waypoints"], cartesian_speed=0.008)
        if plan is None:
            return False
        self.pickup_plan = plan
        self.pickup_tracking = False
        self.pickup_target_point = self.point().copy()
        self.rotation, self.goal = target[3:].copy(), target.copy()
        self.pickup_move_budget = max(18, plan["duration"] + 5)
        self.closed = closed
        self.pregrasp_opening = self.opening = opening
        self.selections[-1]["pickup"] = {
            "tcp_z_m": float(target[2]),
            "height_adjustment_m": lift,
            "vertical_capture_fraction": coverage,
            "target_tcp_pose": target.tolist(),
            "head_offset_hand_x_m": float((target[:3] - self.point()) @ rotate(target[3:], [1, 0, 0])),
            "finger_opening_m": opening,
            "yaw_adjustment_rad": yaw,
            "tool_tilt_rad": float(np.arccos(np.clip(-rotate(target[3:], [0, 0, 1])[2], -1, 1))),
            "predicted_soft_overlap_m": predicted_overlap,
            "workcell_corridor_clear": True,
            "align_before_descent": True,
            "two_sided_capture_geometry": True,
            "maximum_tcp_speed_m_s": 0.008,
            "soft_contacts": "Resolved by the unchanged solver during descent; abort on measured overlap.",
            "head_tracking": "Follow the live head after opening and aligning above it.",
        }
        return True

    def tracking_pickup_command(self, point):
        """Follow a moving head with the real, bounded robot servo."""
        pose = self.left.tcp()
        angle = 2 * np.arccos(np.clip(abs(pose[3:] @ self.rotation), 0, 1))
        if not getattr(self, "pickup_tracking", False):
            if angle > 0.035 or np.max(np.abs(self.left.q[-2:] - self.pregrasp_opening)) > 0.0001:
                return None
            self.pickup_tracking = True
        target = self.goal.copy()
        target[:3] += point - self.pickup_target_point
        half_z = float(np.abs(rotate(target[3:], np.eye(3))[:, 2]) @ self.pad_half_extents)
        target[2] = max(target[2], 0.760, self.basket.table_bounds[1][2] + half_z + 0.0005)
        command = self.servo.command(0, target, opening=self.pregrasp_opening, cartesian_speed=0.008, posture_gain=0.0)
        arrived = np.linalg.norm(target[:3] - pose[:3]) < 0.0007 and angle < 0.035
        return command, arrived

    def retarget_pickup(self, point, contact):
        """Lift real fingers clear of a moving tip before replanning its pickup."""
        failure = self.remember_pickup_failure(point, contact)
        self.pickup_tracking_replans = getattr(self, "pickup_tracking_replans", 0) + 1
        pose = self.left.tcp()
        inverse_rotation = pose[3:].copy()
        inverse_rotation[:3] *= -1
        record = {
            "time_s": self.r.time,
            "point_m": point.tolist(),
            "measured_contact": contact,
            "tcp_pose": pose.tolist(),
            "point_hand_m": rotate(inverse_rotation, point - pose[:3]).tolist(),
            "target_pad_contacts": self.contacts()[0],
            "vertical_capture_fraction": self.vertical_capture_fraction(point, pose[2]),
            "finger_opening_m": float(self.left.q[-1]),
        }
        self.selections[-1].setdefault("pickup_retargets", []).append(record)
        print(json.dumps({"pickup_retarget": record}), flush=True)
        self.goal = self.left.tcp().copy()
        self.r.robots.commands[0] = self.left.q.copy()
        self.servo.velocity[0][:] = 0
        repeated_obstacle = sum(
            old["pair"] == failure["pair"] and np.linalg.norm(old["point"] - point) < 0.003
            for old in self.pickup_failures
            if old["wire"] == self.wire and old["body"] == self.body
        )
        if self.pickup_tracking_replans > 4 or (failure["pair"] and repeated_obstacle >= 2):
            self.pregrasp_opening = self.opening = 0.035
            self.selections[-1]["outcome"] = "pickup_blocked_without_progress"
            self.failure = "Pickup paths remain obstructed without head progress; open and try another endpoint."
            self.transition("release_failed_grasp")
        else:
            self.goal[2] += 0.008
            self.pickup_retract_q = self.pickup_retraction_configuration()
            if self.pickup_retract_q is None:
                self.failure = "No checked joint path to clear the moving tip."
                self.transition("release_failed_grasp")
                return
            self.transition("retarget_pickup")

    def remember_pickup_failure(self, point, contact):
        """Retain the blocked approach relative to the live target and obstacle."""
        if not hasattr(self, "pickup_failures"):
            self.pickup_failures = []
        pair = tuple(sorted(contact.get("other_pad_pair") or contact.get("pair") or ()))
        poses = self.r.asset.state.body_q.numpy()
        shape_body = self.r.asset.model.shape_body.numpy()
        blockers = {
            str(int(shape_body[shape])): poses[shape_body[shape]].copy()
            for shape in pair
            if shape_body[shape] >= 0 and shape not in self.left.pads and shape not in self.grasp_shapes
        }
        failure = {
            "wire": self.wire,
            "body": self.body,
            "material_s": self.grasp_s,
            "point": point.copy(),
            "offset": self.goal[:3] - getattr(self, "pickup_target_point", point),
            "rotation": self.goal[3:].copy(),
            "opening": self.pregrasp_opening,
            "pair": pair,
            "blockers": blockers,
        }
        self.pickup_failures.append(failure)
        self.pickup_failures = self.pickup_failures[-64:]
        return failure

    def pickup_path_blocked(self, point, target, opening):
        """Exclude a failed approach until its target or obstacle has moved."""
        for failure in getattr(self, "pickup_failures", []):
            if (
                failure["wire"] != self.wire
                or failure["body"] != self.body
                or abs(failure["material_s"] - self.grasp_s) > 0.02
                or np.linalg.norm(failure["point"] - point) > 0.03
            ):
                continue
            poses = self.r.asset.state.body_q.numpy()
            if any(
                np.linalg.norm(poses[int(body), :3] - pose[:3]) > 0.015
                or abs(poses[int(body), 3:] @ pose[3:]) < np.cos(0.175)
                for body, pose in failure["blockers"].items()
            ):
                continue
            if (
                np.linalg.norm(target[:3] - point - failure["offset"]) < 0.006
                and abs(target[3:] @ failure["rotation"]) > np.cos(0.10)
                and abs(opening - failure["opening"]) < 0.003
            ):
                return True
        return False

    def close_on_reached_head(self, point, pads, contact):
        """Start physical closure when the real head reaches an open pad."""
        if pads < 1 or contact.get("link_depth_m", 0) > 0.0001 or contact.get("pad_depth_m", 0) > 0.0005:
            return False
        pose = self.left.tcp()
        inverse_rotation = pose[3:].copy()
        inverse_rotation[:3] *= -1
        local = rotate(inverse_rotation, point - pose[:3])
        if (
            abs(local[0]) > 0.00875
            or abs(local[1]) > self.left.q[-1] + 0.001
            or self.vertical_capture_fraction(point, pose[2]) < 0.5
        ):
            return False
        self.goal = pose.copy()
        self.closed = self.grip_width()
        self.selections[-1]["closure_started_on_contact"] = {"time_s": self.r.time, "pads": pads}
        self.transition("close_gripper")
        return True

    def pickup_retraction_configuration(self):
        """Backtrack the already executed empty-finger insertion branch."""
        original = self.left.q.copy()
        initial_height = self.left.tcp()[2]
        chosen = None
        if getattr(self, "pickup_tracking", False):
            return self.servo.pose_configuration(
                0,
                self.goal,
                opening=self.pregrasp_opening,
                minimum_tcp_z=initial_height - 0.0001,
                continuous_tcp=True,
                prefer_nearby=True,
            )
        if hasattr(self, "pickup_plan"):
            plan = self.pickup_plan
            parameter = plan["elapsed"] / plan["duration"]
            try:
                for value in np.linspace(parameter, 0, 81)[1:]:
                    candidate = np.asarray(plan["curve"](value)).copy()
                    candidate[-2:] = self.pregrasp_opening
                    self.left.fk(candidate)
                    if self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002:
                        break
                    if self.left.tcp()[2] > initial_height + 0.0001:
                        chosen = candidate
                    if self.left.tcp()[2] >= self.goal[2]:
                        break
                if chosen is not None:
                    for fraction in np.linspace(0, 1, 21):
                        self.left.fk(original + fraction * (chosen - original))
                        if (
                            self.left.tcp()[2] < initial_height - 0.0001
                            or self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002
                        ):
                            chosen = None
                            break
                    if chosen is not None:
                        self.left.fk(chosen)
                        self.goal = self.left.tcp().copy()
            finally:
                self.left.fk(original)
        return chosen

    def fragment(self):
        return next(
            fragment
            for fragment in self.r.controllers[self.wire].topology.fragments
            if fragment[0].lo - 1e-8 <= self.grasp_s <= fragment[-1].hi + 1e-8
        )

    def pile_cells(self):
        return [
            (i, cell)
            for i, controller in enumerate(self.r.controllers)
            for cell in controller.topology.cells
            if cell.body not in self.collected_bodies
        ]

    def select(self):
        inventory = collection_inventory(self.r, self.basket)
        recorded = {tuple(sorted(event["body_ids"])) for event in self.collected if event["inside"]}
        for wire in inventory["wires"]:
            for fragment in wire["fragments"]:
                if fragment["inside"] and tuple(sorted(fragment["body_ids"])) not in recorded:
                    event = {
                        "time_s": self.r.time,
                        "wire": wire["wire"],
                        "inside": True,
                        "body_ids": fragment["body_ids"],
                        "containment": {
                            key: value for key, value in fragment.items() if key not in ("body_ids", "interval_m")
                        },
                        "trigger": "observed_in_basket",
                    }
                    self.collected.append(event)
                    print(json.dumps({"collection": event}), flush=True)
        print(
            json.dumps(
                {
                    "inventory": {
                        "time_s": self.r.time,
                        "fully_collected_count": inventory["fully_collected_count"],
                        "fully_collected_wires": [w["wire"] for w in inventory["wires"] if w["fully_collected"]],
                        "collected_length_m": inventory["collected_length_m"],
                        "total_length_m": inventory["total_length_m"],
                    }
                }
            ),
            flush=True,
        )
        self.collected_bodies = {
            body
            for wire in inventory["wires"]
            for fragment in wire["fragments"]
            if fragment["inside"]
            for body in fragment["body_ids"]
        }
        if inventory["all_target_material_inside"]:
            self.failure = None
            self.transition("verify_collection")
            return False
        poses = self.r.asset.state.body_q.numpy()
        all_cells = [(i, cell) for i, controller in enumerate(self.r.controllers) for cell in controller.topology.cells]
        segments = np.array([[self.r.section(i, c.lo)[0], self.r.section(i, c.hi)[0]] for i, c in all_cells])
        options = []
        for i, (view, controller) in enumerate(zip(self.r.views, self.r.controllers, strict=True)):
            endpoints = []
            for end, body in enumerate(view.plug_bodies):
                s = 0.0 if end == 0 else controller.topology.length
                pose = poses[body]
                length = view.specs[end]["dimensions_m"]["housing"][2]
                for axial in sorted({-min(0.009, length / 2), -length / 2, -0.75 * length, -0.25 * length}):
                    local = np.array([0, 0, axial])
                    endpoints.append(
                        (end, body, s, pose[:3] + rotate(pose[3:], local), rotate(pose[3:], [0, 0, 1]), local)
                    )
            for fragment in controller.topology.fragments:
                fragment_length = fragment[-1].hi - fragment[0].lo
                if fragment_length < 0.014:
                    continue
                for end, face in ((0, fragment[0].lo), (1, fragment[-1].hi)):
                    if face < 1e-7 or face > controller.topology.length - 1e-7:
                        continue
                    for inset in sorted({min(value, 0.4 * fragment_length) for value in (0.002, 0.005, 0.008, 0.012)}):
                        s = face + (inset if end == 0 else -inset)
                        point, tangent = self.r.section(i, s)
                        # Preview actual existing material near the free face.
                        radius = float(view.radius_at(np.array([s]))[0])
                        if point[2] + radius > 0.7515:
                            endpoints.append((end, None, s, point, tangent, np.zeros(3)))
            for end, body, s, point, tangent, local in endpoints:
                key = (i, round(s, 7), round(float(local[2]), 6))
                previous = self.attempt_points.get(str(key))
                unchanged_attempt = key in self.attempted and (
                    previous is None or np.linalg.norm(point - previous) < 0.03
                )
                material_inside = any(
                    cell.body in self.collected_bodies and cell.lo - 1e-8 <= s <= cell.hi + 1e-8
                    for cell in controller.topology.cells
                )
                if unchanged_attempt or material_inside:
                    continue
                other = segments[[j != i or abs((cell.lo + cell.hi) / 2 - s) > 0.05 for j, cell in all_cells]]
                clearance = float(_segment_distances(np.array([[point, point]]), other).min())
                covered = np.any(
                    (np.linalg.norm(other[:, :, :2] - point[:2], axis=2) < 0.012) & (other[:, :, 2] > point[2] + 0.012)
                )
                # Rank roomier heads first. A fixed 20 mm exclusion also
                # rejected visible plugs that the stock fingers can grasp.
                # Marginal approaches must still establish real two-pad
                # compression and pass the live penetration checks.
                if clearance > 0.006 and not covered:
                    options.append((clearance, i, end, body, s, point, tangent, local))
        if not options:
            self.transition("no_exposed_graspable_endpoint")
            return False
        attempts_by_wire = [sum(key[0] == i for key in self.attempted) for i in range(len(self.r.views))]

        def rank(option):
            clearance, wire, end, body, _s, _point, _tangent, local = option
            center_offset = (
                0.0
                if body is None
                else abs(float(local[2]) + self.r.views[wire].specs[end]["dimensions_m"]["housing"][2] / 2)
            )
            # Prefer a balanced housing grip when both points are exposed.
            # Clearance alone always favors the outermost housing edge.
            return -attempts_by_wire[wire], clearance - 1.5 * center_offset

        clearance, self.wire, self.end, self.body, self.grasp_s, point, tangent, self.grasp_local = max(
            options, key=rank
        )
        key = (self.wire, round(self.grasp_s, 7), round(float(self.grasp_local[2]), 6))
        self.attempted.add(key)
        self.attempt_points[str(key)] = point.copy()
        view = self.r.views[self.wire]
        self.rotation = _hand_rotation(tangent)
        equivalent = multiply(self.rotation, np.array([0, 0, 1.0, 0]))
        if abs(equivalent @ self.left.tcp()[3:]) > abs(self.rotation @ self.left.tcp()[3:]):
            self.rotation = equivalent
        if self.body is None:
            bodies = [cell.body for cell in self.fragment() if cell.lo - 0.02 <= self.grasp_s <= cell.hi + 0.02]
            self.grasp_shapes = np.flatnonzero(np.isin(self.r.asset.model.shape_body.numpy(), bodies)).tolist()
        else:
            self.grasp_shapes = view.plug_shapes[self.end]
        self.closed = self.grip_width(self.rotation)
        self.pregrasp_opening = min(
            0.035, self.pregrasp_width(self.rotation, margin=0.003 if self.body is None else 0.006)
        )
        self.goal = np.r_[np.add(point, [0, 0, 0.09]), self.rotation]
        nominal_rotation = self.rotation.copy()
        self.joint_goal = None
        for yaw in (0, np.pi, -np.pi / 12, np.pi / 12, -np.pi / 6, np.pi / 6):
            self.rotation = multiply(nominal_rotation, [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)])
            self.closed = self.grip_width(self.rotation)
            self.pregrasp_opening = min(
                0.035, self.pregrasp_width(self.rotation, margin=0.003 if self.body is None else 0.006)
            )
            self.goal[3:] = self.rotation
            self.joint_goal = self.servo.pose_configuration(
                0, self.goal, opening=self.pregrasp_opening, search_redundancy=True
            )
            if self.joint_goal is not None:
                break
        if self.joint_goal is None:
            self.failure = "No reachable collision-free hover at this exposed endpoint."
            self.phase = "select"
            return self.select()
        self.opening = self.pregrasp_opening
        self.approach_move_budget = max(18, self.servo.transfer_duration(0, self.joint_goal) + 3)
        self.pull_replans = 0
        self.pull_direction_changes = 0
        self.prefer_inward_pull = False
        self.rejected_cut_poses = set()
        self.cut_contact_conflicts = {}
        self.recovering_empty_gripper = False
        self.pickup_tracking_replans = 0
        self.pickup_started = self.r.time
        self.cut_authorized = False
        self.resume_pull_after_withdrawal = False
        self.__dict__.pop("grip_offset", None)
        self.basket_debug = None
        self.failure = None
        self.selections.append(
            {
                "wire": self.wire,
                "end": self.end,
                "bare_end": self.body is None,
                "material_s_m": self.grasp_s,
                "clearance_m": clearance,
                "prior_attempts_on_wire": attempts_by_wire[self.wire],
                "grasp_candidate_visibility": "uncovered; contact-confirmed execution",
                "time_s": self.r.time,
                "initial_grasp_point_m": point.tolist(),
                "housing_local_grasp_point_m": self.grasp_local.tolist() if self.body is not None else None,
            }
        )
        print(json.dumps({"selection": self.selections[-1], "point_m": point.tolist()}), flush=True)
        self.transition("approach")
        return True

    def cut_sites(self):
        return pile_exit_connections(
            self.fragment(),
            self.r.asset.state.body_q.numpy(),
            self.pile_cells(),
            self.grasp_s,
        )

    def inward_pull_direction(self):
        """Gain height while reducing horizontal extension from the mounted base."""
        base = np.asarray(self.r.record.data["robots"]["rig"]["grasp_arm"]["base_m"])
        direction = base - self.left.tcp()[:3]
        direction[2] = max(0.2, 2 * np.linalg.norm(direction[:2]))
        return direction / np.linalg.norm(direction)

    def alternative_pull(self):
        """Continue drawing the real held cable through checked free workspace."""
        origin = self.left.tcp().copy()
        directions = (
            self.inward_pull_direction(),
            [0, 0, 1],
            [0, 1, 0.5],
            [-1, 0, 0.5],
            [1, 0, 0.5],
            [0, -1, 0.5],
            [0, 1, 0],
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
        )
        for value in directions:
            direction = np.asarray(value, dtype=float)
            direction /= np.linalg.norm(direction)
            if direction @ self.direction > 0.95:
                continue
            target = origin.copy()
            target[:3] += 0.03 * direction
            goal = self.servo.pose_configuration(
                0,
                target,
                opening=self.closed,
                minimum_tcp_z=max(0.760, origin[2] - 0.005),
                continuous_tcp=True,
                prefer_nearby=True,
            )
            if goal is None:
                continue
            plan = self.servo.insertion_spline(0, [self.left.q.copy(), goal], cartesian_speed=0.03)
            if plan is None:
                continue
            self.direction = direction
            self.pull_joint_goal = goal
            self.pull_reposition_plan = plan
            self.pull_origin = self.point().copy()
            self.progress = []
            self.goal = origin
            self.pull_direction_changes += 1
            self.selections[-1].setdefault("workspace_direction_changes", []).append(
                {"time_s": self.r.time, "direction": direction.tolist(), "checked_joint_path": True}
            )
            self.pull_move_budget = plan["duration"] + 3
            self.transition("move_pull_reposition")
            return True
        return False

    def payload_exit_direction(self):
        """Measure the actual cable tangent leaving the held end, including boot bending."""
        cell = self.fragment()[0 if self.end == 0 else -1]
        pose = self.r.asset.state.body_q.numpy()[cell.body]
        return rotate(pose[3:], [0, 0, 1]) * (1 if self.end == 0 else -1)

    def reconfigure_for_clearance(self):
        """Move the redundant elbow away from a limit without moving the held tip."""
        attempts = getattr(self, "clearance_posture_reconfigurations", 0)
        if attempts >= 2:
            return False
        arm = self.left
        original, origin = arm.q.copy(), arm.tcp().copy()
        lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
        minimum_height = max(origin[2] - 0.005, self.r.record.data["generator_config"]["table_height_m"] + 0.08)
        diagnostics = []
        self.selections[-1].setdefault("clearance_posture_searches", []).append(
            {"time_s": self.r.time, "attempts": diagnostics}
        )
        try:
            for joint, amount in product((2, 4, 0, 1, 3), (0.3, -0.3, 0.6, -0.6)):
                seed = original.copy()
                seed[joint] = np.clip(seed[joint] + amount, lower[joint], upper[joint])
                set_joints(arm, seed)
                goal = np.clip(arm.solve(origin, opening=self.closed, iterations=160), lower, upper)
                set_joints(arm, goal)
                diagnostic = {"seed_joint": joint, "seed_change_rad": amount}
                diagnostics.append(diagnostic)
                if np.max(np.abs(goal[:7] - original[:7])) < 0.005:
                    diagnostic["reason"] = "same_posture"
                    continue
                previous_starts = [
                    move["joint_start"]
                    for move in self.selections[-1].get("clearance_posture_moves", [])
                    if "joint_start" in move
                ]
                if any(np.max(np.abs(goal[:7] - np.asarray(start)[:7])) < 0.03 for start in previous_starts):
                    diagnostic["reason"] = "previous_posture"
                    continue
                pose = arm.tcp()
                if (
                    np.linalg.norm(pose[:3] - origin[:3]) > 0.0015
                    or 2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1)) > 0.035
                ):
                    diagnostic["reason"] = "tip_pose_error"
                    continue
                set_joints(arm, original)
                plan = self.servo.insertion_spline(0, [original, goal], cartesian_speed=0.015)
                if plan is None:
                    diagnostic["reason"] = "joint_or_rigid_clearance"
                    continue
                valid = True
                for parameter in np.linspace(0, 1, 301):
                    arm.fk(np.asarray(plan["curve"](parameter)))
                    pose = arm.tcp()
                    if (
                        np.linalg.norm(pose[:3] - origin[:3]) > 0.015
                        or pose[2] < minimum_height
                        or pose[0] < self.basket.table_bounds[0][0] + 0.08
                        or 2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1)) > 0.12
                    ):
                        valid = False
                        break
                if not valid:
                    diagnostic["reason"] = "held_tip_excursion"
                    continue
                diagnostic["accepted"] = True
                self.payload_reconfiguration_plan = plan
                self.payload_reconfiguration_budget = plan["duration"] + 3
                self.payload_reconfiguration_before_clearance = True
                self.clearance_posture_reconfigurations = attempts + 1
                self.selections[-1].setdefault("clearance_posture_moves", []).append(
                    {
                        "time_s": self.r.time,
                        "joint_start": original.tolist(),
                        "joint_goal": goal.tolist(),
                        "duration_s": plan["duration"],
                    }
                )
                self.transition("reconfigure_payload")
                return True
        finally:
            set_joints(arm, original)
        return False

    def orient_basket_payload(self, *, before_clearance=False):
        """Turn the real held connector toward gravity along a checked robot path."""
        original = self.left.q.copy()
        origin = self.left.tcp().copy()
        tangent = self.payload_exit_direction()
        tangent /= np.linalg.norm(tangent)
        down = np.array([0.0, 0.0, -1.0])
        angle = float(np.arccos(np.clip(tangent @ down, -1, 1)))
        axis = np.cross(tangent, down)
        if angle < 0.1:
            return False
        if np.linalg.norm(axis) < 1e-5:
            axis = np.array([1.0, 0, 0])
        axis /= np.linalg.norm(axis)
        minimum_height = self.payload_floor + 0.05
        if before_clearance:
            # The full contour-length height is a prerequisite for crossing
            # the edge, not for turning on the table side of that edge.
            minimum_height = max(origin[2] - 0.005, self.r.record.data["generator_config"]["table_height_m"] + 0.08)
        elif not getattr(self, "basket_deposit_started", False):
            minimum_height = max(minimum_height, self.payload_clearance_height - 0.015)
        # Every candidate validates its first sample against this height.
        # Gain workspace first instead of repeating IK for an invalid start.
        if origin[2] < minimum_height - 1e-6:
            return False
        orientation_failures = []
        if before_clearance:
            self.selections[-1].setdefault("clearance_orientation_searches", []).append(
                {"time_s": self.r.time, "attempts": orientation_failures}
            )
        # A small move toward the base can provide rotation room without
        # lowering the hanging material back toward the table-edge slot.
        baseward = self.left.state.body_q.numpy()[0, :2] - origin[:2]
        baseward /= max(float(np.linalg.norm(baseward)), 1e-8)
        offsets = (
            ([0.0, 0.0], *(distance * baseward for distance in (0.03, 0.05, 0.08, 0.10, 0.12, 0.14)))
            if before_clearance
            else (
                [0.0, 0.0],
                [0.03, 0.0],
                [0.05, 0.0],
                [0.03, 0.03],
                [0.05, 0.05],
                [0.08, 0.0],
                [0.10, 0.0],
                [0.10, 0.05],
            )
        )
        for turn, descent, offset in product(
            np.deg2rad([30, 45, 60, 15]),
            (0.0,) if before_clearance else (0.0, 0.025, 0.05, 0.10),
            offsets,
        ):
            amount = min(float(turn), angle)
            target = origin.copy()
            target[:2] += offset
            target[2] = max(minimum_height + 0.002, origin[2] - descent)
            target[3:] = multiply(np.r_[axis * np.sin(amount / 2), np.cos(amount / 2)], origin[3:])
            preview = self.servo.insertion_clearance(
                0, self.left.q.copy(), target, opening=self.closed, closing_angle=self.r.tool.angle
            )
            if not preview["clear"]:
                orientation_failures.append({"target_tcp_pose": target.tolist(), "failure": preview})
                continue
            plan = self.servo.insertion_spline(0, preview["joint_waypoints"], cartesian_speed=0.015)
            if plan is None:
                continue
            valid, rotations = True, []
            try:
                for parameter in np.linspace(0, 1, 301):
                    self.left.fk(np.asarray(plan["curve"](parameter)))
                    actual = self.left.tcp()
                    rotations.append(actual[3:].copy() / np.linalg.norm(actual[3:]))
                    if (
                        actual[2] < minimum_height
                        or (not before_clearance and actual[1] < origin[1] - 0.02)
                        or (before_clearance and actual[0] < self.basket.table_bounds[0][0] + 0.08)
                        or np.linalg.norm(actual[:2] - origin[:2]) > 0.15
                    ):
                        valid = False
                        break
            finally:
                set_joints(self.left, original)
            if not valid:
                continue
            rotations = np.asarray(rotations)
            turn_steps = 2 * np.arccos(np.clip(np.abs(np.sum(rotations[:-1] * rotations[1:], axis=1)), 0, 1))
            angular_rate = float(turn_steps.max()) * 300 / plan["duration"]
            plan["duration"] *= max(1.0, angular_rate / 0.4)
            plan["checked_payload_rotation"] = True
            self.basket_orientation_plan = plan
            self.basket_orientation_budget = plan["duration"] + 3
            self.basket_orientation_before_clearance = before_clearance
            self.basket_orientations = getattr(self, "basket_orientations", 0) + 1
            self.goal, self.rotation = target, target[3:].copy()
            self.selections[-1].setdefault("basket_wrist_turns", []).append(
                {
                    "time_s": self.r.time,
                    "turn_rad": amount,
                    "material_exit_direction_before": tangent.tolist(),
                    "target_tcp_pose": target.tolist(),
                    "duration_s": plan["duration"],
                    "before_table_edge_clearance": before_clearance,
                }
            )
            self.transition("orient_above_basket")
            return True
        return False

    def recover_basket_payload(self):
        """Try bounded posture recovery before repeating an unreachable XY correction."""
        if getattr(self, "basket_orientations", 0) < 3 and self.orient_basket_payload():
            self.basket_adjustments = 0
            self.payload_settle_delay = 2.5
            return True
        if getattr(self, "payload_reconfigurations", 0) < 2 and self.release_arm_support():
            self.basket_adjustments = 0
            self.payload_settle_delay = 2.5
            return True
        if getattr(self, "basket_orientations", 0) < 3 and self.prepare_wrist_workspace():
            return True
        return False

    def prepare_wrist_workspace(self):
        """Gain rotation room through a checked loaded move, retaining payload clearance."""
        lifts = getattr(self, "basket_lifts", 0)
        if lifts >= 3:
            return False
        origin = self.left.tcp().copy()
        original_minimum = self.minimum_basket_height
        original_target = self.drop_target_xy.copy()
        self.basket_lifts = lifts + 1
        for increase, offset in ((0.05, [0, 0]), (0.05, [0.05, 0.05]), (0.0, [0.10, 0.10])):
            self.minimum_basket_height = max(original_minimum, origin[2] + increase)
            self.drop_target_xy = origin[:2] + offset
            if not self.plan_basket_transfer(guide_exit=False):
                continue
            self.wrist_workspace_pending = True
            self.basket_adjustments = 0
            self.basket_move_budget = self.basket_cartesian_plan["duration"] + 3
            self.selections[-1].setdefault("wrist_workspace_preparations", []).append(
                {"time_s": self.r.time, "checked_plan": self.selections[-1]["basket_plan"]}
            )
            self.transition("move_above_basket")
            return True
        self.minimum_basket_height, self.drop_target_xy, self.basket_lifts = original_minimum, original_target, lifts
        return False

    def release_arm_support(self):
        """Move a redundant arm posture away from a physically snagged payload."""
        minimum_height = self.payload_floor + 0.05
        if not getattr(self, "basket_deposit_started", False):
            minimum_height = max(minimum_height, self.payload_clearance_height - 0.015)
        if self.left.tcp()[2] < minimum_height - 1e-6:
            return False
        current_depth, current_pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
        if current_pair is None:
            return False
        self.selections[-1]["robot_support_hint"] = {"depth_m": current_depth, "pair": current_pair}
        arm = self.left
        original, origin = arm.q.copy(), arm.tcp().copy()
        lower, upper = arm.model.joint_limit_lower.numpy(), arm.model.joint_limit_upper.numpy()
        seeds = []
        for joint in (0, 2, 4, 1, 3):
            for amount in (-0.3, 0.3, -0.6, 0.6):
                seed = original.copy()
                seed[joint] = np.clip(seed[joint] + amount, lower[joint], upper[joint])
                seeds.append(seed)
        try:
            for seed in seeds:
                set_joints(arm, seed)
                goal = np.clip(arm.solve(origin, opening=self.closed, iterations=160), lower, upper)
                arm.fk(goal)
                if np.max(np.abs(goal[:7] - original[:7])) < 0.005:
                    continue
                if np.linalg.norm(arm.tcp()[:3] - origin[:3]) > 0.0015:
                    continue
                if self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002:
                    continue
                depth, pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
                if pair is not None:
                    continue
                safe = True
                for fraction in np.linspace(0, 1, 41):
                    arm.fk(original + fraction * (goal - original))
                    pose = arm.tcp()
                    angle = 2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1))
                    if (
                        np.linalg.norm(pose[:3] - origin[:3]) > 0.015
                        or pose[2] < minimum_height
                        or angle > 0.12
                        or self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002
                    ):
                        safe = False
                        break
                    depth, _pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
                    if depth > max(0.0002, current_depth + 0.0001):
                        safe = False
                        break
                if not safe:
                    continue
                set_joints(arm, original)
                plan = self.servo.insertion_spline(0, [original, goal], cartesian_speed=0.015)
                if plan is None:
                    continue
                self.payload_reconfiguration_plan = plan
                self.payload_reconfiguration_budget = plan["duration"] + 3
                self.payload_reconfigurations = getattr(self, "payload_reconfigurations", 0) + 1
                self.selections[-1].setdefault("payload_arm_reconfigurations", []).append(
                    {"time_s": self.r.time, "joint_goal": goal.tolist(), "duration_s": plan["duration"]}
                )
                self.transition("reconfigure_payload")
                return True
        finally:
            set_joints(arm, original)
        for joint in (0, 1, 2):
            for amount in (-0.10, 0.10, -0.20, 0.20, -0.30, 0.30):
                goal = original.copy()
                goal[joint] += amount
                if np.any(goal < lower) or np.any(goal > upper):
                    continue
                safe = True
                try:
                    arm.fk(goal)
                    endpoint = arm.tcp()
                    reach = max(self.grasp_s - self.fragment()[0].lo, self.fragment()[-1].hi - self.grasp_s)
                    if (
                        endpoint[2] < max(minimum_height, self.basket.floor + reach + 0.05)
                        or np.any(np.abs(endpoint[:2] - self.basket.center) > self.basket.size / 2 + 0.25)
                        or np.linalg.norm(endpoint[:3] - origin[:3]) > 0.25
                    ):
                        continue
                    depth, _pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
                    if depth > 0.2 * current_depth:
                        continue
                    for fraction in np.linspace(0, 1, 41):
                        arm.fk(original + fraction * (goal - original))
                        if self.guard.penetration(angle=self.r.tool.angle)[0] > 0.0002 or arm.tcp()[2] < minimum_height:
                            safe = False
                            break
                finally:
                    set_joints(arm, original)
                if not safe:
                    continue
                plan = self.servo.insertion_spline(0, [original, goal], cartesian_speed=0.035)
                if plan is None:
                    continue
                self.payload_reconfiguration_plan = plan
                self.payload_reconfiguration_budget = plan["duration"] + 3
                self.payload_reconfigurations = getattr(self, "payload_reconfigurations", 0) + 1
                self.selections[-1].setdefault("payload_arm_reconfigurations", []).append(
                    {
                        "time_s": self.r.time,
                        "joint": joint,
                        "angle_change_rad": amount,
                        "duration_s": plan["duration"],
                        "soft_contact_execution": "Live physical contact response; no fixed cable obstacle.",
                    }
                )
                self.transition("reconfigure_payload")
                return True
        for offset in ([0, -0.15, -0.10], [0, -0.10, -0.05], [0.05, -0.15, -0.10], [0.10, -0.20, -0.15]):
            target = origin.copy()
            target[:3] += offset
            preview = self.servo.insertion_clearance(
                0, original, target, opening=self.closed, closing_angle=self.r.tool.angle
            )
            if not preview["clear"]:
                continue
            goal = np.asarray(preview["joint_waypoints"][-1])
            safe = True
            try:
                arm.fk(goal)
                _depth, pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
                if pair is not None:
                    continue
                for waypoint in preview["joint_waypoints"]:
                    arm.fk(waypoint)
                    depth, _pair = self.material_probe.penetration(arm_index=0, ignored_pad_shapes=self.grasp_shapes)
                    if depth > max(0.0002, current_depth + 0.0001) or arm.tcp()[2] < minimum_height:
                        safe = False
                        break
            finally:
                set_joints(arm, original)
            if not safe:
                continue
            plan = self.servo.insertion_spline(0, preview["joint_waypoints"], cartesian_speed=0.035)
            if plan is None:
                continue
            self.payload_reconfiguration_plan = plan
            self.payload_reconfiguration_budget = plan["duration"] + 3
            self.payload_reconfigurations = getattr(self, "payload_reconfigurations", 0) + 1
            self.selections[-1].setdefault("payload_arm_reconfigurations", []).append(
                {"time_s": self.r.time, "target_tcp_pose": target.tolist(), "duration_s": plan["duration"]}
            )
            self.transition("reconfigure_payload")
            return True
        return False

    def payload_insertion_plan(self, waypoints, *, cartesian_speed=0.10):
        """Smooth robot IK samples while checking the actual rigid workcell."""
        original = self.left.q.copy()
        origin = self.left.tcp()[:3].copy()
        best = None
        try:
            self.left.fk(waypoints[-1])
            delta = self.left.tcp()[:3] - origin
            self.left.fk(original)
            for stride in (1, 2, 4, 8, 12):
                knots = waypoints[::stride]
                if knots[-1] != waypoints[-1]:
                    knots = [*knots, waypoints[-1]]
                plan = self.servo.insertion_spline(0, knots, cartesian_speed=cartesian_speed)
                if plan is None:
                    continue
                deviation = 0.0
                for parameter in np.linspace(0, 1, 101):
                    self.left.fk(np.asarray(plan["curve"](parameter)))
                    point = self.left.tcp()[:3]
                    fraction = np.clip((point - origin) @ delta / max(delta @ delta, 1e-12), 0, 1)
                    deviation = max(deviation, float(np.linalg.norm(point - origin - fraction * delta)))
                self.left.fk(original)
                if deviation < 0.01 and (best is None or plan["duration"] < best["duration"]):
                    best = plan
        finally:
            set_joints(self.left, original)
        return best

    def retime_basket_path(
        self,
        waypoints,
        origin,
        lower,
        upper,
        *,
        local_exit=None,
        exit_limit=None,
        cartesian_speed=0.055,
        rotation_limit=_PAYLOAD_ROTATION_LIMIT,
    ):
        """Shorten checked joint connections and apply bounded rest-to-rest rates."""
        arm, original = self.left, self.left.q.copy()
        cache = {}

        def pose_valid(pose):
            if np.any(pose[:3] < lower) or np.any(pose[:3] > upper):
                return False
            if local_exit is None:
                angle = 2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1))
                return bool(rotation_limit is None or angle <= rotation_limit)
            return bool(exit_limit is None or rotate(pose[3:], local_exit)[2] <= exit_limit)

        def segment(a, b):
            if (a, b) in cache:
                return cache[a, b]
            distance = float(np.max(np.abs(waypoints[b][:7] - waypoints[a][:7])))
            count = max(5, 1 + int(np.ceil(distance / 0.01)))
            points, rotations = [], []
            for fraction in np.linspace(0, 1, count):
                arm.fk(waypoints[a] + fraction * (waypoints[b] - waypoints[a]))
                pose = arm.tcp()
                if not pose_valid(pose) or self.servo.clearance(0)[0] > self.servo.clearance_limit:
                    cache[a, b] = None
                    return None
                points.append(pose[:3].copy())
                quaternion = np.asarray(pose[3:], dtype=float)
                rotations.append(quaternion / np.linalg.norm(quaternion))
            ratio = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max()) * (count - 1) / max(distance, 1e-12)
            rotations = np.asarray(rotations)
            turn = 2 * np.arccos(np.clip(np.abs(np.sum(rotations[:-1] * rotations[1:], axis=1)), 0, 1))
            rotation_ratio = float(turn.max()) * (count - 1) / max(distance, 1e-12)
            cache[a, b] = ratio, rotation_ratio
            return cache[a, b]

        def simplify(a, b):
            ratio = segment(a, b)
            if ratio is not None:
                return [(b, ratio)]
            if b - a <= 1:
                return None
            middle = (a + b) // 2
            first, second = simplify(a, middle), simplify(middle, b)
            return None if first is None or second is None else first + second

        commands, points, angles = [], [], []
        try:
            route = simplify(0, len(waypoints) - 1)
            if route is None:
                return None
            set_joints(arm, waypoints[0])
            planner = CartesianServo(self.r.robots.arms, self.guard, dt=self.servo.dt, tool=self.r.tool)
            planner.acceleration = self.servo.acceleration
            for index, (ratio, rotation_ratio) in route:
                planner.speed = min(
                    self.servo.speed, cartesian_speed / max(ratio, 1e-6), 0.40 / max(rotation_ratio, 1e-6)
                )
                goal = waypoints[index]
                planner.joint_segments[0] = None
                limit = int(np.ceil(planner.transfer_duration(0, goal) / planner.dt)) + 120
                for _ in range(limit):
                    command = planner.joint_command(0, goal, opening=self.closed)
                    if planner.collision_stop is not None:
                        return None
                    set_joints(arm, command)
                    pose = arm.tcp().copy()
                    commands.append(command.copy())
                    points.append(pose[:3].copy())
                    angles.append(float(2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1))))
                    if not pose_valid(pose):
                        return None
                    if planner.joint_arrived(0, goal):
                        break
                else:
                    return None
                commands.append(command.copy())
                points.append(pose[:3].copy())
                angles.append(angles[-1])
                planner.velocity[0][:] = 0
            return commands, points, angles, len(route)
        finally:
            set_joints(arm, original)

    def plan_basket_transfer(self, *, clearance_stage=False, guide_exit=True):
        """Plan a bounded held-hand path; do not use the empty-hand joint search."""
        original = self.left.q.copy()
        origin = self.left.tcp().copy()
        material_axis = self.payload_exit_direction() if guide_exit else None
        local_exit = rotate(inverse(origin[3:]), material_axis) if guide_exit else None
        exit_limit = -0.5 if guide_exit and not clearance_stage else None
        fragment = self.fragment()
        reach = max(self.grasp_s - fragment[0].lo, fragment[-1].hi - self.grasp_s)
        support_height = max(self.r.record.data["generator_config"]["table_height_m"], self.basket.rim)
        self.payload_clearance_height = support_height + reach + 0.07
        minimum = (
            self.payload_clearance_height
            if clearance_stage or not getattr(self, "basket_deposit_started", False)
            else max(self.payload_floor + 0.05, self.basket.floor + reach + 0.08)
        )
        minimum = max(minimum, getattr(self, "minimum_basket_height", 0.0))
        attempts = []
        choices = (
            product((0.0, 0.10, 0.20), (-0.35, -0.40, -0.45))
            if clearance_stage
            else ((height, None) for height in (0.10, 0.0, 0.20))
        )
        try:
            for extra_height, clearance_y in choices:
                set_joints(self.left, original)
                planner = CartesianServo(
                    self.r.robots.arms,
                    self.guard,
                    dt=self.servo.dt,
                    speed=self.servo.speed,
                    acceleration=self.servo.acceleration,
                    tool=self.r.tool,
                )
                target = origin.copy()
                target[:2] = self.drop_target_xy
                if (
                    not clearance_stage
                    and self.basket_adjustments == 0
                    and getattr(self, "basket_lifts", 0) == 0
                    and not getattr(self, "basket_deposit_started", False)
                ):
                    target[:2] = [self.basket.drop_xy[0], self.basket.center[1]]
                if clearance_stage:
                    target[:2] = [origin[0], clearance_y]
                    if guide_exit and material_axis[2] > -0.7:
                        base_x = float(self.left.state.body_q.numpy()[0, 0])
                        target[0] += np.clip(base_x - origin[0], -0.25, 0.25)
                target[2] = minimum + extra_height
                tolerance = np.minimum([0.06, 0.06, 0.07], np.maximum(0.003, 0.4 * np.abs(target[:3] - origin[:3])))
                correction = not clearance_stage and (
                    self.basket_adjustments > 0 or getattr(self, "basket_lifts", 0) > 0
                )
                hover_lower = np.r_[self.basket.center - [0.16, 0.12], minimum - 0.005]
                hover_upper = np.r_[self.basket.center + np.array([0.16, 0.12]), target[2] + 0.12]
                if clearance_stage:
                    hover_lower = target[:3] - [0.05, 0.05, 0.005]
                    hover_upper = target[:3] + np.array([0.05, 0.05, 0.08])
                lower = np.minimum(origin[:3], target[:3]) - [0.04, 0.02, 0.015]
                if not clearance_stage:
                    lower[0] = min(lower[0], self.basket.center[0] - self.basket.size[0] / 2 + self.basket.wall + 0.03)
                    if not getattr(self, "basket_deposit_started", False):
                        lower[2] = max(lower[2], self.payload_clearance_height - 0.015)
                upper = np.maximum(origin[:3], target[:3]) + np.array([0.04, 0.04, 0.04])
                commands, points, angles = [], [], []
                reached, reason = False, "planning_duration"

                def record(command, commands=commands, points=points, angles=angles, lower=lower, upper=upper):
                    command = np.clip(
                        command, self.left.model.joint_limit_lower.numpy(), self.left.model.joint_limit_upper.numpy()
                    )
                    set_joints(self.left, command)
                    pose = self.left.tcp().copy()
                    angle = float(2 * np.arccos(np.clip(abs(pose[3:] @ origin[3:]), 0, 1)))
                    commands.append(command.copy())
                    points.append(pose[:3].copy())
                    angles.append(angle)
                    orientation_valid = (
                        exit_limit is None or rotate(pose[3:], local_exit)[2] <= exit_limit
                        if guide_exit
                        else angle <= _PAYLOAD_ROTATION_LIMIT
                    )
                    return pose, bool(np.all(pose[:3] >= lower) and np.all(pose[:3] <= upper) and orientation_valid)

                for frame in range(1800):
                    guide = target.copy()
                    if guide_exit:
                        guide[3:] = _downward_exit_orientation(self.left.tcp()[3:], local_exit)
                    command = planner.command(0, guide, opening=self.closed, cartesian_speed=0.06, posture_gain=0.2)
                    pose, valid = record(command)
                    if not valid:
                        reason = "held_hand_corridor"
                        break
                    if (
                        np.all(np.abs(pose[:3] - target[:3]) <= tolerance)
                        if correction
                        else np.all(pose[:3] >= hover_lower) and np.all(pose[:3] <= hover_upper)
                    ):
                        reached = bool(not guide_exit or not clearance_stage or rotate(pose[3:], local_exit)[2] <= -0.7)
                        if reached:
                            break
                    if frame > 120 and np.linalg.norm(points[-1] - points[-61]) < 0.001:
                        reason = "no_checked_progress"
                        break
                if reached:
                    for _ in range(120):
                        _pose, valid = record(planner.brake_command(0))
                        if not valid:
                            reached, reason = False, "braking_left_corridor"
                            break
                        if np.max(np.abs(planner.velocity[0])) < 1e-6:
                            break
                    else:
                        reached, reason = False, "braking_duration"
                attempts.append(
                    {
                        "time_s": self.r.time,
                        "target": target.tolist(),
                        "accepted": reached,
                        "reason": None if reached else reason,
                    }
                )
                if not reached:
                    attempts[-1]["partial_tcp_bbox_m"] = [
                        np.min(points, axis=0).tolist(),
                        np.max(points, axis=0).tolist(),
                    ]
                    attempts[-1]["maximum_orientation_change_rad"] = max(angles)
                    continue
                waypoints = np.asarray([original, *commands])
                set_joints(self.left, original)
                retimed = self.retime_basket_path(
                    waypoints, origin, lower, upper, local_exit=local_exit, exit_limit=exit_limit
                )
                if retimed is None:
                    attempts[-1].update(accepted=False, reason="checked_time_parameterization")
                    continue
                commands, points, angles, segment_count = retimed
                q = np.asarray([original, *commands])
                velocity = np.diff(q[:, :7], axis=0) / self.servo.dt
                acceleration = np.diff(np.vstack((np.zeros(7), velocity)), axis=0) / self.servo.dt
                if (
                    np.abs(velocity).max() > self.servo.speed + 1e-6
                    or np.abs(acceleration).max() > self.servo.acceleration + 1e-5
                ):
                    attempts[-1].update(accepted=False, reason="actuator_limits")
                    continue
                set_joints(self.left, commands[-1])
                endpoint = self.left.tcp().copy()
                if guide_exit and clearance_stage and rotate(endpoint[3:], local_exit)[2] > -0.7:
                    attempts[-1].update(accepted=False, reason="material_exit_alignment")
                    continue
                self.basket_cartesian_plan = {
                    "commands": np.asarray(commands),
                    "index": 0,
                    "duration": len(commands) * self.servo.dt,
                    "elapsed": 0.0,
                }
                self.basket_joint_goal = commands[-1].copy()
                self.goal, self.rotation = endpoint.copy(), endpoint[3:].copy()
                self.selections[-1]["basket_plan"] = {
                    "time_s": self.r.time,
                    "mode": "Checked held-hand Cartesian servo samples; no joint-search detour.",
                    "target": target.tolist(),
                    "actual_endpoint": endpoint.tolist(),
                    "hover_tolerance_m": tolerance.tolist(),
                    "hover_bounds_m": None if correction else [hover_lower.tolist(), hover_upper.tolist()],
                    "contour_reach_m": reach,
                    "clearance_stage": clearance_stage,
                    "clearance_head_height_m": self.payload_clearance_height,
                    "tcp_bounds_m": [lower.tolist(), upper.tolist()],
                    "planned_tcp_bbox_m": [np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()],
                    "maximum_orientation_change_rad": max(angles),
                    "material_exit_guided": guide_exit,
                    "predicted_exit_direction_at_end": None
                    if local_exit is None
                    else rotate(endpoint[3:], local_exit).tolist(),
                    "duration_s": self.basket_cartesian_plan["duration"],
                    "checked_joint_segments": segment_count,
                    "attempts": attempts,
                }
                self.selections[-1].pop("basket_transfer_failures", None)
                return True
        finally:
            set_joints(self.left, original)
        self.selections[-1]["basket_transfer_failures"] = attempts
        return False

    def plan_basket_lowering(self):
        """Lay the hanging cable into the basket before opening the real pads."""
        origin = self.left.tcp().copy()

        def accept(plan, target, **details):
            self.basket_lowering_plan = plan
            self.goal, self.rotation = target.copy(), target[3:].copy()
            self.basket_lowering_budget = plan["duration"] + 3
            self.selections[-1]["basket_lowering"] = {
                "time_s": self.r.time,
                "target_tcp_pose": target.tolist(),
                "duration_s": plan["duration"],
                **details,
            }
            self.transition("lower_into_basket")
            return True

        corrected = any(
            getattr(self, name, 0) > 0
            for name in ("basket_adjustments", "basket_lifts", "basket_orientations", "payload_reconfigurations")
        )
        placement = self.basket_debug or {}
        if corrected and placement.get("inside_footprint") and placement.get("inside_freefall_projection"):
            # Moving back to the fixed center can undo a successful footprint
            # correction and sweep the cable over the arm again.
            for rotation_weight in (0.08, 0.02):
                plan = self.checked_lowering_samples(
                    origin,
                    rotation_weight=rotation_weight,
                    guide_exit=True,
                    free_exit_twist=True,
                    target_xy=origin[:2],
                    xy_tolerance=0.10,
                )
                if plan is not None:
                    return accept(
                        plan,
                        self.goal,
                        mode="Checked descent within the corrected release region.",
                        rotation_weight_m_per_rad=rotation_weight,
                        material_exit_guided=True,
                        free_material_axis_rotation=True,
                        preferred_xy_m=origin[:2].tolist(),
                        xy_tolerance_m=0.10,
                    )
        for clearance, offset in product((0.115, 0.165, 0.215, 0.265), (0.0, 0.04)):
            target = origin.copy()
            target[:2] = self.basket.center + np.array([offset, 0])
            target[2] = self.basket.rim + clearance
            preview = self.servo.insertion_clearance(
                0,
                self.left.q.copy(),
                target,
                opening=self.closed,
                closing_angle=self.r.tool.angle,
            )
            if not preview["clear"]:
                continue
            plan = self.payload_insertion_plan(preview["joint_waypoints"], cartesian_speed=0.04)
            if plan is None:
                continue
            return accept(plan, target)
        for rotation_weight, guide_exit in ((0.08, False), (0.001, True)):
            plan = self.checked_lowering_samples(origin, rotation_weight=rotation_weight, guide_exit=guide_exit)
            if plan is not None:
                return accept(
                    plan,
                    self.goal,
                    mode="Bounded Cartesian descent with slow wrist adaptation.",
                    rotation_weight_m_per_rad=rotation_weight,
                    material_exit_guided=guide_exit,
                )
        self.failure = "No checked path for lowering the held cable into the basket."
        self.transition("stopped")
        return False

    def basket_release_projection(self):
        """Check rod surfaces and real connector bounds before a direct release."""
        poses = self.r.asset.state.body_q.numpy()
        velocities = self.r.asset.state.body_qd.numpy()
        fragment = self.fragment()
        points = list(cell_axes(fragment, poses).reshape(-1, 3))
        bodies = [cell.body for cell in fragment for _ in range(2)]
        padding = [cell.radius for cell in fragment for _ in range(2)]
        present = (
            fragment[0].lo < 1e-8,
            fragment[-1].hi > self.r.controllers[self.wire].topology.length - 1e-8,
        )
        if any(present):
            bounds = _connector_support_bounds(self.r, poses)
            view = self.r.views[self.wire]
            for end, attached in enumerate(present):
                if not attached:
                    continue
                for shape in view.plug_shapes[end]:
                    lower, upper = bounds[shape]
                    points.extend(np.array(list(product(*zip(lower, upper, strict=True)))))
                    bodies.extend([view.plug_bodies[end]] * 8)
                    padding.extend([0.0] * 8)
        points, bodies, padding = np.asarray(points), np.asarray(bodies), np.asarray(padding)
        center_of_mass = poses[bodies, :3] + rotate(poses[bodies, 3:], self.r.asset.model.body_com.numpy()[bodies])
        velocity = velocities[bodies, :3] + np.cross(velocities[bodies, 3:], points - center_of_mass)
        fall_time = (
            velocity[:, 2]
            + np.sqrt(velocity[:, 2] ** 2 + 2 * 9.81 * np.maximum(0, points[:, 2] + padding - self.basket.rim))
        ) / 9.81
        projected = points[:, :2] + velocity[:, :2] * fall_time[:, None]
        half = self.basket.size / 2 - self.basket.wall - 0.02
        footprint = bool(np.all(np.abs(points[:, :2] - self.basket.center) + padding[:, None] < half))
        return {
            "inside_footprint": footprint,
            "inside_freefall_projection": bool(
                footprint and np.all(np.abs(projected - self.basket.center) + padding[:, None] < half)
            ),
            "bbox_xy": [
                (points[:, :2] - padding[:, None]).min(axis=0).tolist(),
                (points[:, :2] + padding[:, None]).max(axis=0).tolist(),
            ],
            "maximum_surface_height_m": float(np.max(points[:, 2] + padding)),
            "maximum_planar_speed_m_s": float(np.linalg.norm(velocity[:, :2], axis=1).max()),
            "adjustments": self.basket_adjustments,
        }

    def checked_lowering_samples(
        self,
        origin,
        *,
        rotation_weight=0.08,
        guide_exit=False,
        target_xy=None,
        xy_tolerance=0.015,
        free_exit_twist=False,
    ):
        """Allow the loaded wrist to adapt where fixed-orientation insertion cannot."""
        original = self.left.q.copy()
        target = origin.copy()
        target[:2], target[2] = self.basket.center if target_xy is None else target_xy, self.basket.rim + 0.115
        lower = np.r_[np.minimum(origin[:2], target[:2]) - 0.10, target[2] - 0.03]
        upper = np.r_[np.maximum(origin[:2], target[:2]) + 0.10, origin[2] + 0.04]
        if target_xy is not None:
            lower[:2] = np.maximum(lower[:2], self.basket.center - self.basket.size / 2 + self.basket.wall + 0.03)
            upper[:2] = np.minimum(upper[:2], self.basket.center + self.basket.size / 2 - self.basket.wall - 0.03)
        planner = CartesianServo(self.r.robots.arms, self.guard, dt=self.servo.dt, tool=self.r.tool)
        commands, points = [original.copy()], [origin[:3].copy()]
        local_exit = rotate(inverse(origin[3:]), self.payload_exit_direction()) if guide_exit else None
        fragment = self.fragment() if guide_exit else None
        floor_reach_height = (
            self.basket.floor + max(self.grasp_s - fragment[0].lo, fragment[-1].hi - self.grasp_s) + 0.03
            if guide_exit
            else 0.0
        )

        def pose_valid(pose):
            if np.any(pose[:3] < lower) or np.any(pose[:3] > upper):
                return False
            # Before a freely hanging tail can reach the floor, an upward
            # exit can fold the material over the wrist instead of depositing it.
            return bool(
                not guide_exit
                or (not free_exit_twist and pose[2] <= floor_reach_height)
                or rotate(pose[3:], local_exit)[2] <= -0.3
            )

        try:
            for frame in range(3000):
                guide = target.copy()
                if guide_exit:
                    guide[3:] = _downward_exit_orientation(self.left.tcp()[3:], local_exit)
                command = planner.command(
                    0,
                    guide,
                    opening=self.closed,
                    cartesian_speed=0.04,
                    posture_gain=0.2,
                    rotation_weight=rotation_weight,
                    free_rotation_axis=local_exit if free_exit_twist else None,
                )
                command = np.clip(
                    command, self.left.model.joint_limit_lower.numpy(), self.left.model.joint_limit_upper.numpy()
                )
                set_joints(self.left, command)
                pose = self.left.tcp().copy()
                commands.append(command.copy())
                points.append(pose[:3].copy())
                if not pose_valid(pose):
                    return None
                reached = (
                    np.linalg.norm(pose[:3] - target[:3]) < 0.015
                    if target_xy is None
                    else np.linalg.norm(pose[:2] - target[:2]) < xy_tolerance and abs(pose[2] - target[2]) < 0.015
                )
                if reached:
                    break
                if frame > 120 and np.linalg.norm(points[-1] - points[-61]) < 0.001:
                    return None
            else:
                return None
            for _ in range(120):
                command = planner.brake_command(0)
                set_joints(self.left, command)
                commands.append(command.copy())
                if np.max(np.abs(planner.velocity[0])) < 1e-6:
                    break
            else:
                return None
            if free_exit_twist:
                # Reuse checked rest-to-rest segments. A spline near a joint
                # plateau can otherwise stretch the entire descent to satisfy
                # a brief acceleration peak.
                retimed = self.retime_basket_path(
                    commands, origin, lower, upper, local_exit=local_exit, exit_limit=-0.3, cartesian_speed=0.039
                )
                if retimed is not None:
                    q = np.asarray([original, *retimed[0]])
                    velocity = np.diff(q[:, :7], axis=0) / planner.dt
                    acceleration = np.diff(np.vstack((np.zeros(7), velocity)), axis=0) / planner.dt
                    if (
                        np.abs(velocity).max() <= self.servo.speed + 1e-6
                        and np.abs(acceleration).max() <= self.servo.acceleration + 1e-5
                    ):
                        set_joints(self.left, q[-1])
                        pose = self.left.tcp().copy()
                        self.goal, self.rotation = pose.copy(), pose[3:].copy()
                        return {"commands": q[1:], "index": 0, "duration": (len(q) - 1) * planner.dt, "elapsed": 0.0}
            # A shape-preserving spline removes stops introduced when the QP
            # reaches a joint bound. It retains the checked geometric branch.
            for stride in (64, 32, 16, 8):
                knots = commands[::stride]
                if not np.array_equal(knots[-1], commands[-1]):
                    knots.append(commands[-1])
                plan = self.servo.insertion_spline(0, knots, cartesian_speed=0.04)
                if plan is None:
                    continue
                count = int(np.ceil(plan["duration"] / planner.dt))
                q = plan["curve"](np.linspace(0, 1, count + 1))
                rotations = []
                for command in q:
                    set_joints(self.left, command)
                    quaternion = self.left.tcp()[3:].copy()
                    rotations.append(quaternion / np.linalg.norm(quaternion))
                rotations = np.asarray(rotations)
                turn = 2 * np.arccos(np.clip(np.abs(np.sum(rotations[:-1] * rotations[1:], axis=1)), 0, 1))
                slowdown = max(1.0, float(turn.max()) / (0.40 * planner.dt))
                count = int(np.ceil(count * slowdown))
                q = plan["curve"](np.linspace(0, 1, count + 1))
                velocity = np.diff(q[:, :7], axis=0) / planner.dt
                acceleration = np.diff(np.vstack((np.zeros(7), velocity)), axis=0) / planner.dt
                if (
                    np.abs(velocity).max() > self.servo.speed + 1e-6
                    or np.abs(acceleration).max() > self.servo.acceleration + 1e-5
                ):
                    continue
                valid = True
                for previous, command in pairwise(q):
                    if self.servo.interval_clearance(0, previous, command)[0] > self.servo.clearance_limit:
                        valid = False
                        break
                    set_joints(self.left, command)
                    pose = self.left.tcp().copy()
                    if not pose_valid(pose):
                        valid = False
                        break
                if valid:
                    self.goal, self.rotation = pose.copy(), pose[3:].copy()
                    return {"commands": q[1:], "index": 0, "duration": count * planner.dt, "elapsed": 0.0}
            return None
        finally:
            set_joints(self.left, original)

    def plan_front_payload_route(self):
        """Retract and lift while the held cable is still on the table side."""
        if not self.plan_basket_transfer(clearance_stage=True):
            return False
        plan = self.basket_cartesian_plan
        self.front_payload_plans = [plan]
        self.front_payload_stage = 0
        self.front_payload_budget = plan["duration"] + 3
        self.selections[-1]["front_payload_route"] = [self.selections[-1].pop("basket_plan")]
        self.transition("carry_front_payload")
        return True

    def plan_basket_withdrawal(self):
        """Withdraw an open hand so released material can slide off the arm."""
        original = self.left.q.copy()
        origin = self.left.tcp().copy()
        attempts = getattr(self, "basket_withdrawal_attempts", 0)
        if attempts >= 2 or self.contacts()[0] != 0 or np.min(original[-2:]) < 0.0347:
            return False
        self.closed = self.opening = 0.035
        target_x = max(
            origin[0] + 0.12,
            self.basket.center[0] + self.basket.size[0] / 2 - self.basket.wall - 0.032 + attempts * 0.10,
        )
        lower = np.r_[origin[0] - 0.02, origin[1] - 0.12, max(0.80, origin[2] - 0.02)]
        upper = np.r_[target_x + 0.04, origin[1] + 0.12, origin[2] + 0.15]

        def valid(pose):
            return bool(np.all(pose[:3] >= lower) and np.all(pose[:3] <= upper))

        try:
            for dz, dy in ((0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.05, 0.05), (0.05, -0.05)):
                set_joints(self.left, original)
                planner = CartesianServo(self.r.robots.arms, self.guard, dt=self.servo.dt, tool=self.r.tool)
                target = origin.copy()
                target[0], target[1], target[2] = target_x, origin[1] + dy, origin[2] + dz
                commands, points, reached = [original.copy()], [origin[:3].copy()], False
                for frame in range(1800):
                    command = planner.command(
                        0, target, opening=0.035, cartesian_speed=0.05, rotation_weight=0.0, posture_gain=0.2
                    )
                    set_joints(self.left, command)
                    pose = self.left.tcp().copy()
                    commands.append(command.copy())
                    points.append(pose[:3].copy())
                    if not valid(pose):
                        break
                    if np.linalg.norm(pose[:3] - target[:3]) < 0.015:
                        reached = True
                        break
                    if frame > 120 and np.linalg.norm(points[-1] - points[-61]) < 0.001:
                        break
                if not reached:
                    continue
                for _ in range(120):
                    command = planner.brake_command(0)
                    set_joints(self.left, command)
                    commands.append(command.copy())
                    if not valid(self.left.tcp()):
                        reached = False
                        break
                    if np.max(np.abs(planner.velocity[0])) < 1e-6:
                        break
                else:
                    reached = False
                if not reached:
                    continue
                # The hand is empty. Cable sliding is resolved by live VBD
                # contacts and the unchanged measured penetration guards.
                retimed = self.retime_basket_path(
                    commands, origin, lower, upper, cartesian_speed=0.049, rotation_limit=None
                )
                if retimed is None:
                    continue
                q = np.asarray([original, *retimed[0]])
                velocity = np.diff(q[:, :7], axis=0) / planner.dt
                acceleration = np.diff(np.vstack((np.zeros(7), velocity)), axis=0) / planner.dt
                if (
                    np.abs(velocity).max() > self.servo.speed + 1e-6
                    or np.abs(acceleration).max() > self.servo.acceleration + 1e-5
                ):
                    continue
                self.basket_withdrawal_plan = {
                    "commands": q[1:],
                    "index": 0,
                    "duration": (len(q) - 1) * planner.dt,
                    "elapsed": 0.0,
                }
                self.basket_withdrawal_budget = self.basket_withdrawal_plan["duration"] + 3
                self.basket_withdrawal_attempts = attempts + 1
                self.selections[-1].setdefault("basket_withdrawals", []).append(
                    {
                        "time_s": self.r.time,
                        "duration_s": self.basket_withdrawal_plan["duration"],
                        "target": target.tolist(),
                    }
                )
                self.transition("withdraw_basket_hand")
                return True
        finally:
            set_joints(self.left, original)
        return False

    def record_basket_collection(self, measurement):
        """Record the actual whole-fragment containment after release."""
        event = {
            "time_s": self.r.time,
            "wire": self.wire,
            "inside": measurement["inside"],
            "body_ids": self.fragment_bodies,
            "containment": measurement,
        }
        self.collected.append(event)
        print(json.dumps({"time_s": self.r.time, "collection": event}), flush=True)
        if event["inside"]:
            self.collected_bodies.update(self.fragment_bodies)
        self.attempted.clear()
        self.pickup_failures = []
        self.transition("select")

    def payload_plan_command(self, plan, *, opening=None):
        """Execute a checked plan with bounded finger motion and live collision checks."""
        dt = 1 / 60
        opening = self.closed if opening is None else opening
        if "commands" in plan:
            command = plan["commands"][min(plan["index"], len(plan["commands"]) - 1)].copy()
            command[-2:] = self.left.q[-2:] + np.clip(opening - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            depth, pair = self.servo.interval_clearance(0, self.left.q.copy(), command)
            if depth > self.servo.clearance_limit:
                self.servo.collision_stop = {"depth_m": depth, "pair": pair}
                self.failure = "The checked held-hand basket path became blocked."
                self.transition("stopped")
                return None
            self.servo.velocity[0] = (command[:7] - self.left.q[:7]) / dt
            self.servo.collision_stop = None
            plan["index"] += 1
            plan["elapsed"] = plan["index"] * dt
            arrived = plan["index"] >= len(plan["commands"])
        else:
            command = self.servo.insertion_command(0, plan)
            command[-2:] = self.left.q[-2:] + np.clip(opening - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            arrived = plan["elapsed"] >= plan["duration"]
        self.r.robots.commands[0] = command
        return command, arrived

    def fragment_is_free(self):
        """Once separated from other fragments, collect the whole held piece."""
        poses = self.r.asset.state.body_q.numpy()
        held = self.fragment()
        axes = cell_axes(held, poses)
        radii = np.array([c.radius for c in held])
        bodies = {c.body for c in held}
        if held[0].lo < 1e-8:
            bodies.add(self.r.views[self.wire].plug_bodies[0])
        if held[-1].hi > self.r.controllers[self.wire].topology.length - 1e-8:
            bodies.add(self.r.views[self.wire].plug_bodies[1])
        others = [c for _, c in self.pile_cells() if c.body not in bodies]
        other_bodies = self.active_material_bodies() - bodies
        observation = getattr(self.r, "_contact_observation", self.r.asset)
        if contact_between(observation, list(bodies), other_bodies=list(other_bodies)):
            return False
        if not others:
            return True
        gap = (
            _segment_distances(axes, cell_axes(others, poses))
            - radii[:, None]
            - np.array([c.radius for c in others])[None, :]
        )
        return bool(np.min(gap) > 0.005)

    def active_material_bodies(self):
        bodies = {c.body for _, c in self.pile_cells()}
        for view, controller in zip(self.r.views, self.r.controllers, strict=True):
            if controller.topology.cells[0].body in bodies:
                bodies.add(view.plug_bodies[0])
            if controller.topology.cells[-1].body in bodies:
                bodies.add(view.plug_bodies[1])
        return bodies

    def collect_intact(self, outcome):
        self.fragment_bodies = [c.body for c in self.fragment()]
        self.goal = self.left.tcp().copy()
        self.rotation = self.goal[3:].copy()
        self.selections[-1]["outcome"] = outcome
        self.transition("lift_for_basket")

    def plan_cut(self, reason=None):
        """Try the pile-edge joint, with at most one contact-driven fallback."""
        while self.cut_candidate_index < len(self.cut_candidates):
            self.cut_s = self.cut_candidates[self.cut_candidate_index]
            row = {"material_s_m": self.cut_s, "time_s": self.r.time, "fallback_reason": reason}
            self.selections[-1].setdefault("cut_attempts", []).append(row)
            collision = getattr(self, "cut_contact_conflicts", {}).get(str(round(self.cut_s, 8)))
            rolls = []
            feeds = (0.065, self.r.tool.tip - 0.008)
            for feed in feeds:
                self.cut_feed = float(feed)
                for roll in np.linspace(-np.pi, np.pi, 24, endpoint=False):
                    self.cut_roll = float(roll)
                    pose_key = (round(self.cut_s, 8), round(self.cut_feed, 7), round(self.cut_roll, 7))
                    if pose_key in getattr(self, "rejected_cut_poses", set()):
                        continue
                    inserted = self.cutter_pose()
                    depth, _pair = self.material_probe.penetration(tool_pose=inserted)
                    rolls.append(
                        (depth, 1 - abs(inserted[3:] @ self.right.tcp()[3:]), abs(feed - 0.065), feed, float(roll))
                    )
            row["orientations"] = []
            for _, _, _, self.cut_feed, self.cut_roll in sorted(rolls):
                approach, inserted = self.cutter_pose(insertion=True), self.cutter_pose()
                attempt = {"roll_rad": self.cut_roll, "blade_position_m": self.cut_feed}
                row["orientations"].append(attempt)
                depth, pair = self.material_probe.penetration(tool_pose=inserted)
                attempt["predicted_soft_contact"] = {"depth_m": depth, "pair": pair}
                self.cutter_joint_goal = self.servo.pose_configuration(1, approach)
                if self.cutter_joint_goal is not None:
                    insertion = self.servo.insertion_clearance(1, self.cutter_joint_goal, inserted, closing_angle=-0.22)
                    attempt["insertion_check"] = insertion
                    if not insertion["clear"]:
                        if "collision_pair" in insertion:
                            collision = insertion
                        continue
                    attempt["insertion_spline_clear"] = (
                        self.servo.insertion_spline(1, insertion["joint_waypoints"]) is not None
                    )
                    if not attempt["insertion_spline_clear"]:
                        collision = {"reason": "The smooth insertion crosses a joint limit or workcell obstacle."}
                        continue
                    row["selected_roll_rad"] = self.cut_roll
                    row["selected_blade_position_m"] = self.cut_feed
                    self.cutter_approach_budget = max(18, self.servo.transfer_duration(1, self.cutter_joint_goal) + 3)
                    self.cutter_joint_arrived = False
                    self.servo.velocity[1][:] = 0
                    self.transition("align_cutter")
                    return
                checks = self.servo.last_configuration_checks
                local_collision = next((c for c in checks if any("collision" in key for key in c)), None)
                attempt["IK_checks"] = checks
                if local_collision is not None:
                    attempt["contact_problem"] = local_collision
                    collision = local_collision
            if collision is None:
                row["outcome"] = "unreachable_IK"
                self.skip_cut("No reachable cutter orientation at the pile-edge connection.")
                return
            row["contact_problem"] = collision
            reason = collision
            self.cut_candidate_index += 1
        self.skip_cut("Both permitted connections are obstructed; try another exposed head.")

    def prepare_insertion(self):
        check = self.servo.insertion_clearance(1, self.right.q.copy(), self.cutter_pose(), closing_angle=-0.22)
        self.selections[-1]["cut_attempts"][-1].setdefault("live_insertions", []).append(check)
        self.insertion_plan = self.servo.insertion_spline(1, check["joint_waypoints"]) if check["clear"] else None
        if self.insertion_plan is None:
            self.retry_cut_contact({"reason": "The live insertion path is obstructed or unreachable.", "check": check})
        else:
            self.transition("insert_cutter")

    def recover_empty_gripper(self):
        """Withdraw the real cutter after a slip; leave dropped material free."""
        self.resume_pull_after_withdrawal = False
        self.selections[-1]["outcome"] = "physical_grasp_slip"
        self.selections[-1]["slip_time_s"] = self.r.time
        self.recovering_empty_gripper = True
        self.goal = self.left.tcp().copy()
        self.rotation = self.goal[3:].copy()
        self.hold_q = self.left.q.copy()
        self.closed = self.pregrasp_opening = self.opening = 0.035
        self.servo.paths[0] = []
        self.servo.joint_segments[0] = None
        self.slip_seconds = 0.0
        if np.linalg.norm(self.right.tcp()[:3] - self.right_home[:3]) < 0.005:
            self.transition("release_failed_grasp")
        else:
            self.skip_after_withdrawal = True
            self.transition("settle_free_fragment")

    def skip_cut(self, reason):
        self.resume_pull_after_withdrawal = False
        self.selections[-1]["outcome"] = "cut_sites_obstructed"
        self.selections[-1]["skip_reason"] = reason
        if np.linalg.norm(self.right.tcp()[:3] - self.right_home[:3]) < 0.002:
            self.transition("release_failed_grasp")
        else:
            self.skip_after_withdrawal = True
            self.transition("settle_free_fragment")

    def retry_cut_contact(self, reason):
        self.selections[-1]["cut_attempts"][-1]["contact_problem"] = reason
        if not hasattr(self, "rejected_cut_poses"):
            self.rejected_cut_poses = set()
        if not hasattr(self, "cut_contact_conflicts"):
            self.cut_contact_conflicts = {}
        self.rejected_cut_poses.add((round(self.cut_s, 8), round(self.cut_feed, 7), round(self.cut_roll, 7)))
        check = reason.get("check", reason)
        if check.get("collision_depth_m", check.get("depth_m", 0)) > 0:
            self.cut_contact_conflicts[str(round(self.cut_s, 8))] = reason
        self.cut_retry_reason = reason
        self.transition("settle_cutter_retry")

    @staticmethod
    def joint_section(left, right, poses):
        a, b = poses[[left.body, right.body]]
        ta, tb = rotate(a[3:], [0, 0, 1]), rotate(b[3:], [0, 0, 1])
        pa, pb = a[:3] + ta * left.length / 2, b[:3] - tb * right.length / 2
        tangent = ta + tb
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        return (pa + pb) / 2, tangent

    def cutter_pose(self, insertion=False):
        # Keep the same two material faces available after the joint is cut.
        cells = self.r.controllers[self.wire].topology.cells
        left, right = next((a, b) for a, b in pairwise(cells) if abs(a.hi - self.cut_s) < 1e-8)
        point, z = self.joint_section(left, right, self.r.asset.state.body_q.numpy())
        z = z if self.end == 0 else -z
        x = np.array([-1.0, 0, 0])
        x -= z * (x @ z)
        x /= np.linalg.norm(x)
        x = x * np.cos(self.cut_roll) + np.cross(z, x) * np.sin(self.cut_roll)
        q = np.asarray(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
        return np.r_[point - (self.cut_feed + (0.065 if insertion else 0)) * x, q]

    def update(self):
        dt = 1 / 60
        if self.phase in ("settle_free_fragment", "withdraw_cutter"):
            started = getattr(self, "withdrawal_started", None)
            if started is None:
                self.withdrawal_started = started = self.entered
            if self.r.time - started > getattr(self, "withdrawal_budget", 25.0):
                self.failure = "Cutter withdrawal exceeded its cumulative execution budget."
                self.transition("stopped")
                return
        if self.phase == "retreat_failed_grasp" and (
            self.r.time - self.entered > getattr(self, "retreat_move_budget", 18.0)
        ):
            self.failure = "Empty-gripper retreat exceeded its execution budget."
            self.transition("stopped")
            return
        if self.phase == "withdraw_basket_hand" and self.r.time - self.entered > self.basket_withdrawal_budget:
            self.failure = "Open-hand basket withdrawal exceeded its execution budget."
            self.transition("stopped")
            return
        if self.phase == "verify_collection":
            command = self.left.q.copy()
            command[-2:] += np.clip(0.035 - command[-2:], -0.012 * dt, 0.012 * dt)
            self.r.robots.commands[0] = command
            inventory = collection_inventory(self.r, self.basket)
            material = [body for view in self.r.views for body in (*view.rod_bodies, *view.plug_bodies)]
            moving = float(np.linalg.norm(self.r.asset.state.body_qd.numpy()[material, :3], axis=1).max())
            self.stable = self.stable + dt if inventory["all_target_material_inside"] and moving < 0.05 else 0.0
            if not inventory["all_target_material_inside"]:
                self.transition("select")
            elif self.stable >= 3.0:
                self.transition("complete")
            return
        if self.phase == "settle_material":
            material = [c.body for _, c in self.pile_cells()]
            moving = float(np.linalg.norm(self.r.asset.state.body_qd.numpy()[material, :3], axis=1).max())
            self.stable = self.stable + dt if moving < 0.05 else 0.0
            if self.r.time > 0.5 and self.stable > 0.3:
                self.transition("select")
            elif self.r.time > 8:
                self.failure = "The material profile did not physically settle before manipulation."
                self.transition("stopped")
            self.logs.append(
                {
                    "time_s": self.r.time,
                    "phase": self.phase,
                    "pads": 0,
                    "pad_depths_m": [None, None],
                    "tension_N": 0.0,
                    "left_tcp_m": self.left.tcp()[:3].tolist(),
                    "right_tcp_m": self.right.tcp()[:3].tolist(),
                    "blade_angle_rad": self.r.tool.angle,
                    "desired_blade_angle_rad": self.desired_angle,
                    "failure": self.failure,
                }
            )
            return
        if self.phase == "select":
            released = self.collected[-1] if getattr(self, "collected", None) else None
            if (
                released
                and not released["inside"]
                and released["body_ids"] == getattr(self, "fragment_bodies", None)
                and getattr(self, "basket_withdrawal_attempts", 0) == 0
            ):
                # Resume an older, fully saved failed release before selecting
                # another head. The material and actuator state stay intact.
                self.drop_hold_q = self.left.q.copy()
                self.transition("release_into_basket")
            elif not self.select():
                return
        if self.phase in ("no_exposed_graspable_endpoint", "stopped", "complete"):
            return
        elapsed = self.r.time - self.entered
        point = self.point()
        pads, depths = self.contacts()
        force = self.tension()
        speed = 0.06
        rotation_error = 2 * np.arccos(np.clip(abs(self.left.tcp()[3:] @ self.rotation), 0, 1))
        cancellable = self.phase in ("align_cutter", "insert_cutter", "settle_cutter_retry") or (
            self.phase == "close_cutter" and len(self.r.events) == self.cut_count
        )
        if cancellable and self.fragment_is_free():
            self.selections[-1]["outcome"] = "whole_fragment_released_from_pile_before_cut"
            self.transition("settle_free_fragment")
            elapsed = 0.0
        if self.phase in _GRIPPING_PHASES and not getattr(self, "recovering_empty_gripper", False):
            adjustment = 0.0001 if max(depths) > 0.00065 else (-0.0001 if min(depths) < 0.00035 else 0.0)
            self.closed = float(np.clip(self.left.q[-1] + adjustment, 0.0005, 0.035))
            self.opening = self.closed
        if (
            not getattr(self, "recovering_empty_gripper", False)
            and self.phase in _GRIPPING_PHASES
            and self.phase not in ("close_gripper", "pull")
        ):
            self.slip_seconds = self.slip_seconds + dt if pads != 2 else 0.0
            if self.slip_seconds > 0.15:
                self.failure = "Grasp contact lost while positioning the cutter or carrying the fragment."
                self.recover_empty_gripper()
                return
        if self.phase == "approach":
            self.r.robots.commands[0] = self.servo.joint_command(0, self.joint_goal, opening=self.pregrasp_opening)
            if self.servo.joint_arrived(0, self.joint_goal):
                if not self.plan_pickup(point):
                    self.failure = "No reachable collision-free grasp pose; release and skip."
                    self.transition("release_failed_grasp")
                else:
                    self.transition("descend")
        elif self.phase == "descend":
            if self.r.time - getattr(self, "pickup_started", self.entered) > 45.0:
                self.failure = "Pickup exceeded its cumulative execution budget."
                self.selections[-1]["outcome"] = "pickup_without_progress"
                self.transition("release_failed_grasp")
                return
            contact = getattr(self, "observed_arm_contact", {})
            head_offset = point - getattr(self, "pickup_target_point", self.goal[:3])
            tracking_error = float(np.linalg.norm(self.goal[:2] + head_offset[:2] - self.left.tcp()[:2]))
            if self.close_on_reached_head(point, pads, contact):
                pass
            elif (
                (tracking_error > 0.02 and self.left.tcp()[2] < self.goal[2] + 0.03)
                or contact.get("link_depth_m", 0) > 0.0001
                or contact.get("pad_depth_m", 0) > getattr(self, "pickup_pad_contact_limit", 0.0001)
            ):
                self.retarget_pickup(point, contact)
                return
            elif hasattr(self, "pickup_plan"):
                tracking = self.tracking_pickup_command(point)
                if tracking is None:
                    self.r.robots.commands[0] = self.servo.insertion_command(0, self.pickup_plan)
                    arrived = False
                else:
                    self.r.robots.commands[0], arrived = tracking
            else:
                self.r.robots.commands[0] = self.servo.joint_command(0, self.joint_goal, opening=self.pregrasp_opening)
                arrived = self.servo.joint_arrived(0, self.joint_goal)
            if self.phase == "descend" and arrived:
                self.goal = self.left.tcp().copy()
                self.closed = self.grip_width()
                self.transition("close_gripper")
        elif self.phase == "retarget_pickup":
            self.r.robots.commands[0] = self.servo.joint_command(
                0, self.pickup_retract_q, opening=self.pregrasp_opening
            )
            if self.servo.joint_arrived(0, self.pickup_retract_q):
                if self.plan_pickup(point):
                    self.transition("descend")
                else:
                    self.failure = "No checked pickup path at the tip's updated physical position."
                    self.transition("release_failed_grasp")
            elif elapsed > 5:
                self.failure = "The fingers could not safely clear the moving tip."
                self.transition("release_failed_grasp")
        elif self.phase == "close_gripper":
            self.opening = self.closed
            self.stable = self.stable + dt if pads == 2 else 0
            if self.stable > 0.15:
                self.grip_offset = point - self.left.tcp()[:3]
                self.pull_origin = point.copy()
                self.grasp_start_point = point.copy()
                self.progress = []
                direction = self.inward_pull_direction()
                self.direction = direction
                self.selections[-1]["pull_start"] = {"time_s": self.r.time, "direction": direction.tolist()}
                self.transition("pull")
            elif elapsed > 5.0:
                self.failure = "No stable two-pad contact after full closure; release and skip."
                self.transition("release_failed_grasp")
        elif self.phase == "pull":
            # A plug may roll or slide within two compressive pad contacts.
            # Fixed-point drift alone does not establish contact loss.
            if pads != 2:
                self.stable += dt
                if self.stable > 0.15:
                    self.failure = "Contact lost during pull; no cut authorized."
                    self.transition("release_failed_grasp")
                    self.opening = self.pregrasp_opening
                    self.r.robots.commands[0] = self.servo.command(0, self.left.tcp(), opening=self.opening)
                    return
            else:
                self.stable = 0
                self.goal[:3] += 0.03 * dt * np.clip((8 - force) / 2, 0, 1) * self.direction
            progress = float((point - self.pull_origin) @ self.direction)
            self.progress.append((self.r.time, progress, force))
            self.progress = [v for v in self.progress if self.r.time - v[0] <= 0.5]
            blocked = (
                len(self.progress) > 20
                and self.progress[-1][1] - self.progress[0][1] < 0.003
                and min(v[2] for v in self.progress) > 4
                and progress > 0.02
            )
            # Force-contact buffers can be empty immediately after restoring
            # a checkpoint. Use the current geometry observation, also used
            # by pad sensing, rather than inferring lift from an empty buffer.
            observation = getattr(self.r, "_contact_observation", self.r.asset)
            supported = contact_between(observation, list(self.active_material_bodies()), other_shape_prefix="table/")
            pile_lifted = not supported and progress > 0.10
            fully_extracted = progress > 0.02 and self.fragment_is_free()
            observed = getattr(self, "observed_arm_contact", {})
            contact_blocked = observed.get("other_pad_depth_m", 0) > 0.0003 or observed.get("link_depth_m", 0) > 0.00015
            if fully_extracted:
                self.collect_intact("whole_fragment_physically_extracted")
            elif (
                contact_blocked
                or self.servo.collision_stop is not None
                or rotation_error > 0.08
                or self.servo.last_errors[0] > 0.012
            ):
                self.selections[-1].setdefault("robot_pull_obstructions", []).append(
                    {
                        "time_s": self.r.time,
                        "actual_arm_contact": observed if contact_blocked else None,
                        "collision_guard": self.servo.collision_stop,
                        "orientation_error_rad": float(rotation_error),
                        "position_error_m": float(self.servo.last_errors[0]),
                    }
                )
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.prefer_inward_pull = rotation_error > 0.08 or self.servo.last_errors[0] > 0.012
                self.r.robots.commands[0] = self.held_brake_command()
                self.transition("plan_pull_reposition")
            elif blocked or pile_lifted:
                self.cut_authorized = True
                self.selections[-1]["pull_stop"] = {
                    "time_s": self.r.time,
                    "progress_m": progress,
                    "tension_estimate_N": force,
                    "reason": "pile_lifted" if pile_lifted else "material_resistance",
                    "force_window_min_N": min(v[2] for v in self.progress),
                    "force_window_duration_s": self.progress[-1][0] - self.progress[0][0],
                    "material_load_estimate": getattr(self, "load_debug", None),
                }
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.transition("settle_pull")
            elif elapsed > 45:
                self.failure = "Diagnostic duration exceeded without a physical pull-stop trigger."
                self.transition("stopped")
        elif self.phase == "plan_pull_reposition":
            self.r.robots.commands[0] = self.held_brake_command()
            if elapsed > 0.3 and np.max(np.abs(self.servo.velocity[0])) < 0.01:
                if getattr(self, "prefer_inward_pull", False):
                    self.prefer_inward_pull = False
                    if self.pull_direction_changes < 4 and self.alternative_pull():
                        return
                target = self.left.tcp().copy()
                target[:3] += 0.03 * self.direction
                self.pull_joint_goal = self.servo.pose_configuration(
                    0,
                    target,
                    opening=self.closed,
                    minimum_tcp_z=max(0.760, self.left.tcp()[2] - 0.005),
                    search_redundancy=True,
                    continuous_tcp=True,
                )
                self.pull_replans += 1
                if self.pull_joint_goal is None and self.pull_direction_changes < 4 and self.alternative_pull():
                    return
                if self.pull_joint_goal is None:
                    self.cut_authorized = False
                    self.selections[-1]["outcome"] = "robot_workspace_limited_without_physical_cut"
                    self.selections[-1]["workspace_stop"] = {
                        "time_s": self.r.time,
                        "reposition_attempts": self.pull_replans,
                        "collision_guard": self.servo.collision_stop,
                    }
                    self.failure = "No further safe robot pull path; release and try another endpoint."
                    self.transition("release_failed_grasp")
                else:
                    self.__dict__.pop("pull_reposition_plan", None)
                    self.pull_move_budget = self.servo.transfer_duration(0, self.pull_joint_goal) + 3
                    self.transition("move_pull_reposition")
        elif self.phase == "move_pull_reposition":
            plan = getattr(self, "pull_reposition_plan", None)
            if plan is None:
                self.r.robots.commands[0] = self.servo.joint_command(0, self.pull_joint_goal, opening=self.closed)
                arrived = self.servo.joint_arrived(0, self.pull_joint_goal)
            else:
                command = self.servo.insertion_command(0, plan)
                command[-2:] = self.left.q[-2:] + np.clip(self.closed - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
                self.r.robots.commands[0] = command
                arrived = plan["elapsed"] >= plan["duration"]
            observed = getattr(self, "observed_arm_contact", {})
            contact_blocked = observed.get("other_pad_depth_m", 0) > 0.0003 or observed.get("link_depth_m", 0) > 0.00015
            if force > 8 or contact_blocked:
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.selections[-1].setdefault("reposition_stops", []).append(
                    {
                        "time_s": self.r.time,
                        "progress_m": float((point - self.pull_origin) @ self.direction),
                        "tension_estimate_N": force,
                        "reason": "unintended_arm_cable_contact"
                        if contact_blocked
                        else "physical_load_during_reposition",
                        "actual_arm_contact": observed if contact_blocked else None,
                    }
                )
                # Re-enter the feedback pull to measure sustained resistance;
                # a single force sample or robot contact cannot authorize a cut.
                self.progress = []
                self.r.robots.commands[0] = self.held_brake_command()
                self.transition("plan_pull_reposition" if contact_blocked else "pull")
            elif arrived:
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.grip_offset = point - self.goal[:3]
                self.progress = []
                self.transition("pull")
            elif elapsed > self.pull_move_budget:
                self.failure = "Held-cable repositioning did not reach its checked goal."
                self.transition("release_failed_grasp")
        elif self.phase == "settle_pull":
            self.r.robots.commands[0] = self.held_brake_command()
            if not getattr(self, "cut_authorized", False) and not self.fragment_is_free():
                self.failure = "No observed material resistance or pile lift authorizes cutting."
                self.transition("release_failed_grasp")
                return
            sites = self.cut_sites()
            cut_stable = False
            if sites:
                if self.cut_window and self.cut_window[-1][1] != sites[0]:
                    self.cut_window = []
                a, b = next((a, b) for a, b in pairwise(self.fragment()) if abs(a.hi - sites[0]) < 1e-8)
                cut_point, tangent = self.joint_section(a, b, self.r.asset.state.body_q.numpy())
                self.cut_window.append((self.r.time, sites[0], cut_point, tangent))
                self.cut_window = [v for v in self.cut_window if self.r.time - v[0] <= 0.35]
                cut_stable = (
                    self.r.time - self.cut_window[0][0] > 0.25
                    and max(np.linalg.norm(v[2] - cut_point) for v in self.cut_window) < 0.001
                    and min(abs(v[3] @ tangent) for v in self.cut_window) > np.cos(0.035)
                )
            robot_settled = elapsed > 0.3 and np.max(np.abs(self.servo.velocity[0])) < 0.01
            if robot_settled and self.fragment_is_free():
                self.collect_intact("whole_fragment_released_while_settling")
            elif elapsed > 0.5 and cut_stable and robot_settled:
                self.hold_q = self.left.q.copy()
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.cut_candidates = sites
                self.cut_candidate_index = 0
                if not self.cut_candidates:
                    self.failure = "Resistance without an exposed connection before the pile."
                    self.transition("release_failed_grasp")
                else:
                    self.cut_count = len(self.r.events)
                    self.plan_cut()
            elif elapsed > 8:
                self.skip_cut("The live pile-exit connection did not settle; try another exposed head.")
        elif self.phase == "settle_free_fragment":
            self.desired_angle = 0.8
            self.r.robots.commands[1] = self.servo.brake_command(1)
            if elapsed > 0.3 and np.max(np.abs(self.servo.velocity[1])) < 0.01:
                self.return_joint_goal = self.servo.pose_configuration(1, self.right_home)
                if self.return_joint_goal is None:
                    self.failure = "No collision-free cutter withdrawal after the cable came free."
                    self.transition("stopped")
                else:
                    if self.withdrawal_replans == 0:
                        self.withdrawal_budget = max(25.0, self.servo.transfer_duration(1, self.return_joint_goal) + 5)
                    self.transition("withdraw_cutter")
        elif self.phase == "settle_cutter_retry":
            self.desired_angle = 0.8
            self.r.robots.commands[1] = self.servo.brake_command(1)
            if elapsed > 0.3 and np.max(np.abs(self.servo.velocity[1])) < 0.01:
                self.plan_cut(self.cut_retry_reason)
        elif self.phase in ("align_cutter", "insert_cutter"):
            target = self.cutter_pose(insertion=self.phase == "align_cutter")
            if self.phase == "align_cutter" and not self.cutter_joint_arrived:
                self.r.robots.commands[1] = self.servo.joint_command(1, self.cutter_joint_goal)
                self.cutter_joint_arrived = self.servo.joint_arrived(1, self.cutter_joint_goal)
            elif self.phase == "insert_cutter":
                self.r.robots.commands[1] = self.servo.insertion_command(1, self.insertion_plan)
            else:
                self.r.robots.commands[1] = self.servo.command(1, target, cartesian_speed=0.03, posture_gain=0)
            error = np.linalg.norm(self.right.tcp()[:3] - target[:3])
            angle_error = 2 * np.arccos(np.clip(abs(self.right.tcp()[3:] @ target[3:]), 0, 1))
            if self.phase != "close_cutter" and self.servo.collision_stop is not None:
                self.retry_cut_contact(self.servo.collision_stop)
            elif self.phase == "align_cutter" and error < 0.002 and angle_error < 0.035:
                self.insertion_replans = 0
                self.prepare_insertion()
            elif (
                self.phase == "insert_cutter"
                and self.insertion_plan["elapsed"] >= self.insertion_plan["duration"]
                and error < 0.002
                and angle_error < 0.035
            ):
                self.cut_hold_q = self.right.q.copy()
                self.transition("close_cutter")
            elif self.phase == "insert_cutter" and self.insertion_plan["elapsed"] >= self.insertion_plan["duration"]:
                self.insertion_replans += 1
                if self.insertion_replans > 3:
                    self.retry_cut_contact(
                        {"reason": "The material connection moved during repeated physical insertions."}
                    )
                else:
                    self.prepare_insertion()
        elif self.phase == "close_cutter":
            if not getattr(self, "cut_authorized", False):
                self.skip_cut("No material stop authorizes the connection cut.")
                return
            self.r.robots.commands[1] = self.cut_hold_q.copy()
            self.desired_angle = -0.22
            radius = float(self.r.views[self.wire].radius_at(np.array([self.cut_s]))[0])
            contact_angle = 2 * np.arcsin(min(1, (radius + 0.0002) / self.cut_feed))
            if len(self.r.events) == self.cut_count:
                # Insertion validates the live material section, but closing
                # takes additional physical time. Recheck the same tolerances
                # before any explicit connection command; the cable can move
                # even while both robot configurations remain fixed.
                target = self.cutter_pose()
                actual = self.right.tcp()
                alignment = {
                    "time_s": self.r.time,
                    "position_error_m": float(np.linalg.norm(actual[:3] - target[:3])),
                    "orientation_error_rad": float(2 * np.arccos(np.clip(abs(actual[3:] @ target[3:]), 0, 1))),
                }
                if alignment["position_error_m"] >= 0.002 or alignment["orientation_error_rad"] >= 0.035:
                    self.desired_angle = 0.8
                    self.retry_cut_contact(
                        {"reason": "The live material section moved during blade closure.", **alignment}
                    )
                    return
                if self.r.tool.angle - 0.7 * dt <= contact_angle:
                    self.selections[-1]["cut_alignment_witness"] = alignment
                    event = self.r.cut_connection(self.wire, self.cut_s)
                    print(json.dumps({"cut_command": event, "live_alignment": alignment}), flush=True)
            if len(self.r.events) > self.cut_count:
                self.selections[-1]["outcome"] = "cut_fragment_physically_separated"
                self.selections[-1]["cut_material_s_m"] = self.cut_s
                if self.r.tool.angle <= -0.20:
                    self.transition("wait_cut_relaxation")
            elif elapsed > 2.5:
                self.failure = "The commanded connection cut did not execute."
                self.transition("stopped")
        elif self.phase == "wait_cut_relaxation":
            self.desired_angle = 0.8
            if elapsed > 0.8 and self.r.tool.angle > 0.79:
                self.return_joint_goal = self.servo.pose_configuration(1, self.right_home)
                if self.return_joint_goal is None:
                    self.failure = "No collision-free cutter withdrawal path."
                    self.transition("stopped")
                else:
                    self.transition("withdraw_cutter")
                    self.withdrawal_budget = max(25.0, self.servo.transfer_duration(1, self.return_joint_goal) + 5)
        elif self.phase == "withdraw_cutter":
            self.r.robots.commands[1] = self.servo.joint_command(1, self.return_joint_goal)
            if self.servo.collision_stop is not None:
                self.selections[-1].setdefault("withdrawal_replans", []).append(self.servo.collision_stop)
                self.withdrawal_replans = getattr(self, "withdrawal_replans", 0) + 1
                if self.withdrawal_replans > 3:
                    self.failure = "Cutter withdrawal remained blocked after three replans."
                    self.transition("stopped")
                else:
                    self.transition("settle_free_fragment")
            elif self.servo.joint_arrived(1, self.return_joint_goal):
                if getattr(self, "resume_pull_after_withdrawal", False):
                    self.resume_pull_after_withdrawal = False
                    self.goal = self.left.tcp().copy()
                    self.rotation = self.goal[3:].copy()
                    self.grip_offset = point - self.goal[:3]
                    self.progress = []
                    self.transition("pull")
                elif self.skip_after_withdrawal:
                    self.skip_after_withdrawal = False
                    self.transition("release_failed_grasp")
                else:
                    self.fragment_bodies = [cell.body for cell in self.fragment()]
                    self.servo.velocity[0][:] = 0
                    self.transition("lift_for_basket")
        elif self.phase == "lift_for_basket":
            # Plan clearance for the robot; the flexible piece can slide over
            # the table edge through ordinary gravity and friction contacts.
            fragment = self.fragment()
            reach = max(self.grasp_s - fragment[0].lo, fragment[-1].hi - self.grasp_s)
            self.payload_floor = max(
                self.r.record.data["generator_config"]["table_height_m"] + 0.08,
                self.basket.rim + 0.08,
                self.basket.floor + reach + 0.03,
            )
            if not hasattr(self, "basket_lift_start_z"):
                self.basket_lift_start_z = float(self.left.tcp()[2] - 0.03 * elapsed)
            self.basket_lift_budget = max(18, (self.payload_floor - self.basket_lift_start_z) / 0.03 + 3)
            if self.left.tcp()[2] < self.payload_floor + 0.005:
                self.goal[2] += 0.03 * dt
            else:
                self.transition("plan_basket")
        elif self.phase == "plan_basket":
            self.r.robots.commands[0] = self.held_brake_command()
            if elapsed > 0.3 and np.max(np.abs(self.servo.velocity[0])) < 1e-6:
                if getattr(self, "wrist_workspace_pending", False):
                    self.wrist_workspace_pending = False
                    if self.payload_exit_direction()[2] < -0.95:
                        self.transition("settle_above_basket")
                    elif not self.recover_basket_payload():
                        self.failure = "No checked wrist recovery after workspace preparation."
                        self.transition("stopped")
                elif not getattr(self, "payload_front_prepared", False):
                    if not self.fragment_is_free():
                        # A posture adjustment or settling can bring the tip
                        # of the payload back into the pile. Recheck before
                        # carrying rather than trusting the earlier decision.
                        if elapsed > 1.5:
                            self.selections[-1].setdefault("clearance_separation_lost", []).append(
                                {"time_s": self.r.time, "action": "resume_feedback_pull"}
                            )
                            self.goal = self.left.tcp().copy()
                            self.rotation = self.goal[3:].copy()
                            self.grip_offset = self.point() - self.goal[:3]
                            self.progress = []
                            self.clearance_recovery_pending = False
                            self.transition("pull")
                        return
                    recovery_pending = getattr(self, "clearance_recovery_pending", False)
                    self.clearance_recovery_pending = False
                    if not (
                        (not recovery_pending and self.plan_front_payload_route())
                        or (
                            getattr(self, "basket_orientations", 0) < 3
                            and self.orient_basket_payload(before_clearance=True)
                        )
                        or self.reconfigure_for_clearance()
                    ):
                        self.failure = "No checked route to lift the whole cable clear of the table edge."
                        self.transition("stopped")
                elif self.plan_basket_transfer():
                    self.basket_move_budget = self.basket_cartesian_plan["duration"] + 3
                    self.transition("move_above_basket")
                elif self.recover_basket_payload():
                    pass
                else:
                    self.failure = "No checked held-hand route inside the basket transfer corridor."
                    self.transition("stopped")
            elif elapsed > 3:
                self.failure = "Could not brake before planning basket transfer."
                self.transition("stopped")
        elif self.phase == "move_above_basket":
            plan = getattr(self, "basket_cartesian_plan", None)
            if plan is None:
                self.transition("plan_basket")
                return
            result = self.payload_plan_command(plan)
            if result is None:
                return
            command, arrived = result
            if arrived:
                self.drop_hold_q = command.copy()
                self.transition(
                    "plan_basket" if getattr(self, "wrist_workspace_pending", False) else "settle_above_basket"
                )
        elif self.phase == "carry_front_payload":
            plan = self.front_payload_plans[self.front_payload_stage]
            result = self.payload_plan_command(plan)
            if result is None:
                return
            command, arrived = result
            if arrived:
                self.front_payload_stage += 1
                if self.front_payload_stage == len(self.front_payload_plans):
                    self.drop_hold_q = command.copy()
                    self.transition("settle_front_payload")
        elif self.phase == "settle_front_payload":
            self.drop_hold_q[-2:] = self.closed
            self.r.robots.commands[0] = self.drop_hold_q.copy()
            fragment = self.fragment()
            poses = self.r.asset.state.body_q.numpy()
            minimum_z = float(
                np.min(cell_axes(fragment, poses)[:, :, 2] - np.array([c.radius for c in fragment])[:, None])
            )
            maximum_y = float(
                np.max(cell_axes(fragment, poses)[:, :, 1] + np.array([c.radius for c in fragment])[:, None])
            )
            bounds = _connector_support_bounds(self.r, poses)
            for end, present in (
                (0, fragment[0].lo < 1e-8),
                (1, fragment[-1].hi > self.r.controllers[self.wire].topology.length - 1e-8),
            ):
                if present:
                    minimum_z = min(
                        minimum_z, *(float(bounds[shape][0, 2]) for shape in self.r.views[self.wire].plug_shapes[end])
                    )
                    maximum_y = max(
                        maximum_y, *(float(bounds[shape][1, 1]) for shape in self.r.views[self.wire].plug_shapes[end])
                    )
            support_height = max(self.r.record.data["generator_config"]["table_height_m"], self.basket.rim)
            ready = maximum_y < 0.05 and minimum_z > support_height + 0.015
            self.stable = self.stable + dt if ready else 0.0
            if elapsed > 0.5 and self.stable >= 0.25:
                self.payload_front_prepared = True
                self.selections[-1]["payload_clearance"] = {
                    "time_s": self.r.time,
                    "minimum_material_surface_z_m": minimum_z,
                    "support_surface_z_m": support_height,
                    "maximum_material_y_m": maximum_y,
                    "stable_s": self.stable,
                }
                self.transition("plan_basket")
            elif elapsed > 8:
                self.failure = "The whole payload did not clear the table edge before lateral transfer."
                self.transition("stopped")
        elif self.phase == "orient_above_basket":
            command = self.servo.insertion_command(0, self.basket_orientation_plan)
            command[-2:] = self.left.q[-2:] + np.clip(self.closed - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            self.r.robots.commands[0] = command
            if self.basket_orientation_plan["elapsed"] >= self.basket_orientation_plan["duration"]:
                self.drop_hold_q = command.copy()
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.minimum_basket_height = 0.0
                before_clearance = getattr(self, "basket_orientation_before_clearance", False)
                self.basket_orientation_before_clearance = False
                self.transition("plan_basket" if before_clearance else "settle_above_basket")
        elif self.phase == "reconfigure_payload":
            command = self.servo.insertion_command(0, self.payload_reconfiguration_plan)
            command[-2:] = self.left.q[-2:] + np.clip(self.closed - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            self.r.robots.commands[0] = command
            if self.payload_reconfiguration_plan["elapsed"] >= self.payload_reconfiguration_plan["duration"]:
                self.drop_hold_q = command.copy()
                self.goal = self.left.tcp().copy()
                self.rotation = self.goal[3:].copy()
                self.minimum_basket_height = 0.0
                before_clearance = getattr(self, "payload_reconfiguration_before_clearance", False)
                self.payload_reconfiguration_before_clearance = False
                self.transition("plan_basket" if before_clearance else "settle_above_basket")
        elif self.phase == "settle_above_basket":
            self.drop_hold_q[-2:] = self.closed
            self.r.robots.commands[0] = self.drop_hold_q.copy()
            self.basket_debug = self.basket_release_projection()
            half = self.basket.size / 2 - self.basket.wall - 0.02
            footprint = self.basket_debug["inside_footprint"]
            ready = self.basket_debug["inside_freefall_projection"]
            self.stable = self.stable + dt if ready else 0.0
            settle_delay = getattr(self, "payload_settle_delay", 0.4)
            if elapsed > settle_delay and self.stable > 0.15:
                height = self.basket_debug["maximum_surface_height_m"]
                self.release_speed_limit = max(5, np.sqrt(2 * 9.81 * max(0, height - self.basket.floor)) + 2)
                self.transition("release_into_basket")
            elif elapsed > max(1, settle_delay) and not np.all(footprint) and self.basket_adjustments < 3:
                low = self.basket.center - half - np.asarray(self.basket_debug["bbox_xy"][0])
                high = self.basket.center + half - np.asarray(self.basket_debug["bbox_xy"][1])
                if np.all(low <= high):
                    shift = np.minimum(np.maximum(0.0, low), high)
                    if np.linalg.norm(shift) > 0.01:
                        self.drop_target_xy = self.left.tcp()[:2] + shift
                        self.basket_adjustments += 1
                        self.transition("plan_basket")
            if (
                self.phase == "settle_above_basket"
                and elapsed > max(2, settle_delay)
                and not np.all(footprint)
                and self.basket_debug["maximum_planar_speed_m_s"] < 0.02
                and getattr(self, "basket_lifts", 0) < 3
            ):
                if self.recover_basket_payload():
                    return
                self.minimum_basket_height = float(self.left.tcp()[2] + 0.05)
                self.drop_target_xy = self.left.tcp()[:2].copy()
                self.basket_lifts = getattr(self, "basket_lifts", 0) + 1
                self.selections[-1].setdefault("basket_clearance_lifts", []).append(
                    {"time_s": self.r.time, "minimum_hand_height_m": self.minimum_basket_height}
                )
                self.transition("plan_basket")
            if elapsed > 20 and self.phase == "settle_above_basket":
                self.failure = "The complete cable footprint did not settle over the basket; keep holding."
                self.transition("stopped")
        elif self.phase == "lower_into_basket":
            self.basket_deposit_started = True
            plan = self.basket_lowering_plan
            result = self.payload_plan_command(plan)
            if result is None:
                return
            command, arrived = result
            if self.servo.collision_stop is not None:
                self.failure = "The checked basket-lowering path became blocked."
                self.transition("stopped")
            elif arrived:
                self.drop_hold_q = command.copy()
                self.basket_lowered = True
                self.transition("settle_above_basket")
        elif self.phase == "release_into_basket":
            self.opening = 0.035
            command = self.drop_hold_q.copy()
            command[-2:] = self.left.q[-2:] + np.clip(0.035 - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            self.r.robots.commands[0] = command
            if elapsed > 0.5 and np.min(self.left.q[-2:]) >= 0.0347:
                measurement = collection_containment(self.r, self.basket, self.wire, self.fragment())
                if measurement["inside"]:
                    self.record_basket_collection(measurement)
                elif not self.plan_basket_withdrawal():
                    self.failure = "No checked open-hand withdrawal from the released cable."
                    self.transition("stopped")
            elif elapsed > 5:
                self.failure = "The basket gripper did not open before withdrawal."
                self.transition("stopped")
        elif self.phase == "withdraw_basket_hand":
            result = self.payload_plan_command(self.basket_withdrawal_plan, opening=0.035)
            if result is not None and result[1]:
                self.drop_hold_q = result[0].copy()
                self.transition("settle_basket_release")
        elif self.phase == "settle_basket_release":
            self.r.robots.commands[0] = self.drop_hold_q.copy()
            measurement = collection_containment(self.r, self.basket, self.wire, self.fragment())
            velocity = self.r.asset.state.body_qd.numpy()[self.fragment_bodies, :3]
            settled = measurement["inside"] and np.linalg.norm(velocity, axis=1).max() < 0.05
            self.stable = self.stable + dt if settled else 0.0
            if elapsed > 1.0 and self.stable > 0.25:
                self.record_basket_collection(measurement)
            elif elapsed > 3:
                if measurement["inside"]:
                    self.record_basket_collection(measurement)
                elif not self.plan_basket_withdrawal():
                    self.record_basket_collection(measurement)
                    self.failure = "Released material remained outside the basket after bounded arm withdrawal."
                    self.transition("stopped")
        elif self.phase == "release_failed_grasp":
            self.opening = self.pregrasp_opening
            self.desired_angle = 0.8
            if elapsed > 0.7 and np.max(np.abs(self.left.q[-2:] - self.pregrasp_opening)) < 0.0003:
                self.goal[2] = max(self.goal[2], 0.90)
                self.retreat_joint_goal = None
                self.transition("retreat_failed_grasp")
            elif elapsed > 5:
                self.failure = "The empty-gripper recovery could not open its fingers."
                self.transition("stopped")
        elif self.phase == "retreat_failed_grasp":
            if getattr(self, "retreat_joint_goal", None) is None:
                targets = [self.goal.copy(), np.array([-0.28, -0.22, 0.95, 1.0, 0, 0, 0])]
                for target in targets:
                    self.retreat_joint_goal = self.servo.pose_configuration(
                        0, target, opening=self.opening, search_redundancy=True, minimum_tcp_z=0.760
                    )
                    if self.retreat_joint_goal is not None:
                        self.retreat_move_budget = max(
                            getattr(self, "retreat_move_budget", 18),
                            self.servo.transfer_duration(0, self.retreat_joint_goal) + 3,
                        )
                        break
                if self.retreat_joint_goal is None:
                    self.failure = "No checked empty-gripper retreat path."
                    self.transition("stopped")
                    return
            self.r.robots.commands[0] = self.servo.joint_command(0, self.retreat_joint_goal, opening=self.opening)
            if self.servo.joint_arrived(0, self.retreat_joint_goal):
                self.transition("select")
            elif self.servo.collision_stop is not None:
                self.retreat_replans = getattr(self, "retreat_replans", 0) + 1
                if self.retreat_replans > 3:
                    self.failure = "Empty-gripper retreat remained blocked after three replans."
                    self.transition("stopped")
                else:
                    self.retreat_joint_goal = None
                    self.servo.paths[0] = []
                    self.servo.joint_segments[0] = None
        cutter_phases = (
            "align_cutter",
            "insert_cutter",
            "settle_cutter_retry",
            "settle_free_fragment",
            "close_cutter",
            "wait_cut_relaxation",
            "withdraw_cutter",
        )
        if self.phase in cutter_phases:
            self.hold_q[-2:] = self.left.q[-2:] + np.clip(self.closed - self.left.q[-2:], -0.012 * dt, 0.012 * dt)
            self.r.robots.commands[0] = self.hold_q.copy()
        elif self.phase not in (
            "select",
            "no_exposed_graspable_endpoint",
            "stopped",
            "approach",
            "descend",
            "settle_pull",
            "plan_basket",
            "move_above_basket",
            "orient_above_basket",
            "reconfigure_payload",
            "carry_front_payload",
            "settle_front_payload",
            "settle_above_basket",
            "lower_into_basket",
            "release_into_basket",
            "withdraw_basket_hand",
            "settle_basket_release",
            "plan_pull_reposition",
            "move_pull_reposition",
            "retreat_failed_grasp",
            "retarget_pickup",
        ):
            self.r.robots.commands[0] = self.servo.command(0, self.goal, opening=self.opening, cartesian_speed=speed)
        budget = (
            self.basket_lift_budget
            if self.phase == "lift_for_basket"
            else self.basket_lowering_budget
            if self.phase == "lower_into_basket"
            else self.basket_withdrawal_budget
            if self.phase == "withdraw_basket_hand"
            else self.basket_move_budget
            if self.phase == "move_above_basket"
            else self.basket_orientation_budget
            if self.phase == "orient_above_basket"
            else self.payload_reconfiguration_budget
            if self.phase == "reconfigure_payload"
            else self.front_payload_budget
            if self.phase == "carry_front_payload"
            else self.cutter_approach_budget
            if self.phase == "align_cutter"
            else getattr(self, "approach_move_budget", 18)
            if self.phase == "approach"
            else getattr(self, "pickup_move_budget", 18)
            if self.phase == "descend"
            else 18
        )
        if self.r.time - self.entered > budget and self.phase in (
            "approach",
            "descend",
            "align_cutter",
            "insert_cutter",
            "lift_for_basket",
            "move_above_basket",
            "lower_into_basket",
            "withdraw_basket_hand",
            "orient_above_basket",
            "reconfigure_payload",
            "carry_front_payload",
        ):
            self.failure = "Online servo could not reach its goal without violating limits."
            self.transition("stopped")
        self.logs.append(
            {
                "time_s": self.r.time,
                "phase": self.phase,
                "pads": pads,
                "grasp_tracking_error_m": float(np.linalg.norm(point - self.left.tcp()[:3] - self.grip_offset))
                if hasattr(self, "grip_offset")
                else None,
                "pad_depths_m": [float(v) if np.isfinite(v) else None for v in depths],
                "tension_N": force,
                "material_load_estimate": getattr(self, "load_debug", None),
                "left_tcp_m": self.left.tcp()[:3].tolist(),
                "right_tcp_m": self.right.tcp()[:3].tolist(),
                "left_ik_error_m": self.servo.last_errors[0],
                "right_ik_error_m": self.servo.last_errors[1],
                "blade_angle_rad": self.r.tool.angle,
                "desired_blade_angle_rad": self.desired_angle,
                "cut_witness": self.r.controllers[self.wire].debug if self.phase == "close_cutter" else None,
                "left_rotation_error_rad": float(rotation_error),
                "failure": self.failure,
                "collision_guard": self.servo.collision_stop,
                "basket_placement": self.basket_debug,
            }
        )


def resume_recording(controller, directory):
    """Restore a contact-held intact piece and retain its complete physical prefix."""
    r = controller.r
    previous = json.loads((directory / "report.json").read_text())
    snapshot = json.loads((directory / "final.json").read_text())
    if previous["events"] or len(previous["history"]) not in (2 * previous["frames"], 2 * previous["frames"] - 1):
        raise ValueError("This continuation supports an intact-cable checkpoint on the saved 30 Hz frame boundary.")
    selected = previous["selections"][-1]
    resume_phase = "plan_basket" if selected.get("outcome", "").startswith("whole_fragment") else "settle_pull"
    if resume_phase == "settle_pull" and "pull_stop" not in selected:
        raise ValueError("Continuation needs an observed pull stop or a physically extracted fragment.")
    if resume_phase == "plan_basket" and not selected.get("outcome", "").startswith("whole_fragment"):
        raise ValueError("The checkpoint must already hold a physically extracted intact fragment.")
    saved_record = EpisodeRecord.load(directory / "episode.json")
    # Recompute both sides with the same fingerprint schema. Still bind the
    # snapshot to its saved episode before accepting a schema migration.
    if snapshot["episode_fingerprint"] != saved_record.fingerprint:
        raise ValueError("Continuation snapshot does not belong to the saved episode.")
    if saved_record.physics_fingerprint != r.record.physics_fingerprint:
        raise ValueError("Continuation material or workcell parameters differ.")
    with np.load(directory / "final.npz", allow_pickle=False) as saved:
        if saved["body_q"].shape[0] != r.asset.model.body_count:
            raise ValueError("Checkpoint body topology differs from the rebuilt workcell.")
        for state in (r.asset.state, r.asset.output):
            state.body_q.assign(saved["body_q"])
            state.body_qd.assign(saved["body_qd"])
        for name in _HISTORY_FIELDS:
            values = saved[f"cosserat_{name}"]
            for state in (r.asset.state, r.asset.output):
                getattr(state.vbd, f"cosserat_{name}").assign(values)
            getattr(r.asset.solver._cosserat, name).assign(values)
        exact = bool(np.array_equal(r.asset.state.body_q.numpy(), saved["body_q"]))
    r.robots.restore(snapshot["robots"])
    r.time = snapshot["time_s"]
    poses = r.asset.state.body_q.numpy()
    for detector in r.controllers:
        detector._previous_cable = poses
        detector._previous[r.tool] = (r.tool.mount_pose.copy(), r.tool.angle)
    controller.logs = previous["history"]
    controller.selections = previous["selections"]
    controller.collected = previous["collected"]
    corrected_measurements = []
    for piece in controller.collected:
        fragment = [c for c in r.controllers[piece["wire"]].topology.cells if c.body in piece["body_ids"]]
        measurement = collection_containment(r, controller.basket, piece["wire"], fragment)
        if measurement["inside"] != piece["inside"]:
            corrected_measurements.append({"wire": piece["wire"], "previous_inside": piece["inside"], **measurement})
            piece["previous_inside"] = piece["inside"]
            piece["inside"] = measurement["inside"]
            piece["verified_at_s"] = r.time
            piece["containment"] = measurement
    controller.collected_bodies = {
        body for piece in controller.collected if piece["inside"] for body in piece["body_ids"]
    }
    controller.wire, controller.end = selected["wire"], selected["end"]
    controller.grasp_s = selected["material_s_m"]
    controller.body = None if selected["bare_end"] else r.views[controller.wire].plug_bodies[controller.end]
    if controller.body is None:
        bodies = [c.body for c in controller.fragment() if c.lo - 0.02 <= controller.grasp_s <= c.hi + 0.02]
        controller.grasp_shapes = np.flatnonzero(np.isin(r.asset.model.shape_body.numpy(), bodies)).tolist()
    else:
        controller.grasp_shapes = r.views[controller.wire].plug_shapes[controller.end]
    controller.attempted = {(s["wire"], round(s["material_s_m"], 7)) for s in controller.selections}
    controller.goal = controller.left.tcp().copy()
    controller.rotation = controller.goal[3:].copy()
    controller.closed = controller.opening = float(controller.left.q[-1])
    controller.pregrasp_opening = min(0.035, controller.closed + 0.006)
    controller.fragment_bodies = [c.body for c in controller.fragment()]
    controller.hold_q = controller.left.q.copy()
    controller.payload_floor = max(
        r.record.data["generator_config"]["table_height_m"] + 0.08, controller.basket.rim + 0.08
    )
    controller.desired_angle = r.tool.angle
    controller.transition(resume_phase)
    query_workcell_contacts(r)
    if controller.contacts()[0] != 2:
        raise ValueError("The saved fragment is not physically held by both pads.")
    with np.load(directory / "poses.npz", allow_pickle=False) as saved:
        records = {key: saved[key] for key in saved.files}
    provenance = {
        "from": str(directory.resolve()),
        "time_s": r.time,
        "all_body_poses_bitwise_equal_at_restore": exact,
        "previous_controller_source_sha256": previous["setup"]["controller_source_sha256"],
        "purpose": "Continue physical collection after correcting IK seeds; preserve the complete recorded prefix.",
        "corrected_containment_measurements": corrected_measurements,
    }
    return records, previous["topologies"], previous["arm_wire_contacts"], provenance


def resume_release(controller, directory):
    """Continue a recorded release with its exact cut topology and full state."""
    r = controller.r
    previous = json.loads((directory / "report.json").read_text())
    snapshot = json.loads((directory / "release.json").read_text())
    release = json.loads((directory / "release_controller.json").read_text())
    saved_record = EpisodeRecord.load(directory / "episode.json")
    if snapshot["episode_fingerprint"] != saved_record.fingerprint:
        raise ValueError("Release snapshot does not belong to the saved episode.")
    if saved_record.physics_fingerprint != r.record.physics_fingerprint:
        raise ValueError("Release material or workcell parameters differ.")
    r.restore_state(directory / "release.npz")
    with np.load(directory / "release.npz", allow_pickle=False) as saved:
        exact = bool(np.array_equal(r.asset.state.body_q.numpy(), saved["body_q"]))
        exact_velocity = bool(np.array_equal(r.asset.state.body_qd.numpy(), saved["body_qd"]))
    controller.logs = [x for x in previous["history"] if x["time_s"] < r.time - 1e-8]
    controller.selections = [x for x in previous["selections"] if x["time_s"] <= r.time + 1e-8]
    controller.collected = [x for x in previous["collected"] if x["time_s"] <= r.time + 1e-8]
    controller.collected_bodies = {b for x in controller.collected if x["inside"] for b in x["body_ids"]}
    selected = controller.selections[-1]
    controller.wire, controller.end, controller.grasp_s = selected["wire"], selected["end"], selected["material_s_m"]
    if release["wire"] != controller.wire:
        raise ValueError("Release controller and physical snapshot select different cables.")
    controller.body = None if selected["bare_end"] else r.views[controller.wire].plug_bodies[controller.end]
    if controller.body is None:
        bodies = [c.body for c in controller.fragment() if c.lo - 0.02 <= controller.grasp_s <= c.hi + 0.02]
        controller.grasp_shapes = np.flatnonzero(np.isin(r.asset.model.shape_body.numpy(), bodies)).tolist()
    else:
        controller.grasp_shapes = r.views[controller.wire].plug_shapes[controller.end]
    controller.fragment_bodies = [c.body for c in controller.fragment()]
    if controller.fragment_bodies != release["bodies"]:
        raise ValueError("Release fragment connectivity differs from its controller snapshot.")
    controller.goal = controller.left.tcp().copy()
    controller.rotation = controller.goal[3:].copy()
    controller.drop_hold_q = np.asarray(release["drop_hold_q"], dtype=float)
    controller.closed = controller.opening = release["closed"]
    controller.pregrasp_opening = min(0.035, controller.closed + 0.006)
    controller.cut_count = len(r.events)
    controller.desired_angle = r.tool.angle
    controller.release_speed_limit = max(
        5,
        np.sqrt(
            2
            * 9.81
            * max(0, r.asset.state.body_q.numpy()[controller.fragment_bodies, 2].max() - controller.basket.floor)
        )
        + 2,
    )
    controller.transition("release_into_basket")
    frames = (len(controller.logs) + 1) // 2
    with np.load(directory / "poses.npz", allow_pickle=False) as saved:
        records = {f"poses_{i:05d}": saved[f"poses_{i:05d}"] for i in range(frames)}
    shapes = {key: value for key, value in previous["topologies"].items() if int(key) < frames}
    contacts = [x for x in previous["arm_wire_contacts"] if x["time_s"] <= r.time + 1e-8]
    provenance = {
        "from": str((directory / "release.npz").resolve()),
        "time_s": r.time,
        "all_body_poses_bitwise_equal_at_restore": exact,
        "all_body_velocities_bitwise_equal_at_restore": exact_velocity,
        "topology_restored_by_recorded_connection_commands": True,
        "recorded_prefix_controller_sha256": previous["setup"]["controller_source_sha256"],
        "contact_geometry_fix_applies_after_s": r.time,
        "purpose": "Verify the contact geometry repair with a complete physical release state.",
    }
    return records, shapes, contacts, provenance


def recorded_before(value, cutoff):
    """Trim timestamped diagnostic entries without inventing controller state."""
    absent = object()

    def visit(item):
        if isinstance(item, dict):
            if isinstance(item.get("time_s"), (int, float)) and item["time_s"] > cutoff + 1e-8:
                return absent
            return {key: result for key, child in item.items() if (result := visit(child)) is not absent}
        if isinstance(item, list):
            return [result for child in item if (result := visit(child)) is not absent]
        return item

    result = visit(value)
    return None if result is absent else result


def resume_progress(
    controller,
    directory,
    *,
    select=False,
    recover_slip=False,
    capture=None,
    replan_basket=False,
    recover_basket_clearance=False,
):
    """Restore physical and controller state without replaying completed actions."""
    r = controller.r
    previous = json.loads((directory / "report.json").read_text())
    record = EpisodeRecord.load(directory / "episode.json")
    if record.physics_fingerprint != r.record.physics_fingerprint:
        raise ValueError("Continuation material or workcell parameters differ.")
    if select and previous["phase"] not in ("no_exposed_graspable_endpoint", "select"):
        raise ValueError("Restart selection only from a completed, released collection phase.")
    snapshot = directory / "final.npz" if capture is None else capture.with_suffix(".npz")
    control_snapshot = (
        directory / "controller_state.json"
        if capture is None
        else Path(str(capture.with_suffix("")) + "_controller.json")
    )
    r.restore_state(snapshot)
    if capture is not None:
        frame = int(capture.stem.rsplit("_", 1)[1])
        if abs(previous["history"][frame]["time_s"] + 1 / 60 - r.time) > 1e-6:
            raise ValueError("Capture physical time does not match its recorded control frame.")
        if recorded_before(previous["events"], r.time) != r.events:
            raise ValueError("Capture cut topology differs from its recorded prefix.")
        previous["history"] = previous["history"][: frame + 1]
        previous["arm_wire_contacts"] = [row for row in previous["arm_wire_contacts"] if row["time_s"] <= r.time + 1e-8]
        previous["topologies"] = {key: value for key, value in previous["topologies"].items() if int(key) <= frame // 2}
        progress_path = Path(str(capture.with_suffix("")) + "_progress.json")
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else previous
        previous["selections"] = recorded_before(progress["selections"], r.time)
        previous["collected"] = recorded_before(progress["collected"], r.time)
    with np.load(snapshot, allow_pickle=False) as saved:
        restoration = {
            "all_body_poses_bitwise_equal": bool(np.array_equal(r.asset.state.body_q.numpy(), saved["body_q"])),
            "all_body_velocities_bitwise_equal": bool(np.array_equal(r.asset.state.body_qd.numpy(), saved["body_qd"])),
            "all_material_history_bitwise_equal": all(
                np.array_equal(getattr(r.asset.state.vbd, f"cosserat_{name}").numpy(), saved[f"cosserat_{name}"])
                for name in _HISTORY_FIELDS
            ),
        }
    if not all(restoration.values()):
        raise ValueError("Continuation must restore exact body state and material history.")
    controller.logs = previous["history"]
    controller.selections = previous["selections"]
    controller.collected = previous["collected"]
    if replan_basket:
        if capture is None or previous["history"][-1]["phase"] != "settle_above_basket":
            raise ValueError("Basket replanning requires a full, stationary basket-settling capture.")
        selected = controller.selections[-1]
        controller.wire, controller.end, controller.grasp_s = (
            selected["wire"],
            selected["end"],
            selected["material_s_m"],
        )
        controller.body = None if selected["bare_end"] else r.views[controller.wire].plug_bodies[controller.end]
        controller.grasp_local = np.asarray(selected.get("housing_local_grasp_point_m") or [0, 0, -0.009])
        if controller.body is None:
            bodies = [c.body for c in controller.fragment() if c.lo - 0.02 <= controller.grasp_s <= c.hi + 0.02]
            controller.grasp_shapes = np.flatnonzero(np.isin(r.asset.model.shape_body.numpy(), bodies)).tolist()
        else:
            controller.grasp_shapes = r.views[controller.wire].plug_shapes[controller.end]
        prior_paths = [
            path
            for path in capture.parent.glob("frame_*.json")
            if path.stem.rsplit("_", 1)[-1].isdigit() and int(path.stem.rsplit("_", 1)[1]) < frame
        ]
        if not prior_paths:
            raise ValueError("Basket replanning requires an earlier full actuator snapshot.")
        prior = json.loads(max(prior_paths, key=lambda path: int(path.stem.rsplit("_", 1)[1])).read_text())
        # Kinematic body angular velocities can contain float normalization
        # noise. Verify the saved actuator coordinates and held phase instead.
        held_rows = [row for row in controller.logs if row["time_s"] >= prior["time_s"] - 1e-8]
        stationary = (
            r.time - prior["time_s"] <= 1.1
            and len(held_rows) >= 20
            and all(row["phase"] == "settle_above_basket" for row in held_rows)
            and all(
                np.array_equal(arm.q[:7], np.asarray(q)[:7])
                for arm, q in zip(r.robots.arms, prior["robots"]["joints"], strict=True)
            )
        )
        if not stationary:
            raise ValueError("Basket replanning requires recorded stationary actuator coordinates.")
        query_workcell_contacts(r)
        if controller.contacts()[0] != 2:
            raise ValueError("Basket replanning requires two actual opposing grasp contacts.")
        controller.collected_bodies = {b for x in controller.collected if x["inside"] for b in x["body_ids"]}
        controller.fragment_bodies = [c.body for c in controller.fragment()]
        controller.goal = controller.left.tcp().copy()
        controller.rotation = controller.goal[3:].copy()
        controller.closed = controller.opening = float(controller.left.q[-1])
        controller.pregrasp_opening = min(0.035, controller.pregrasp_width(controller.rotation, margin=0.006))
        controller.grip_offset = controller.point() - controller.goal[:3]
        controller.cut_count = len(r.events)
        controller.desired_angle = r.tool.angle
        controller.drop_target_xy = controller.goal[:2].copy()
        controller.payload_floor = max(
            r.record.data["generator_config"]["table_height_m"] + 0.08, controller.basket.rim + 0.08
        )
        controller.minimum_basket_height = float(controller.goal[2] + 0.05)
        controller.basket_lifts = 1
        controller.transition("plan_basket")
    elif not select:
        restore_controller(controller, control_snapshot)
    else:
        controller.collected_bodies = {b for x in controller.collected if x["inside"] for b in x["body_ids"]}
        controller.failure = None
        controller.cut_count = len(r.events)
        controller.desired_angle = r.tool.angle
        controller.transition("select")
    query_workcell_contacts(r)
    if recover_basket_clearance:
        if (
            controller.phase != "stopped"
            or controller.failure != "No checked route to lift the whole cable clear of the table edge."
            or getattr(controller, "payload_front_prepared", False)
            or controller.contacts()[0] != 2
        ):
            raise ValueError("Clearance recovery requires the recorded planning stop and the real two-pad grip.")
        controller.selections[-1].setdefault("basket_clearance_recoveries", []).append(
            {
                "time_s": r.time,
                "previous_failure": controller.failure,
                "physical_state_preserved": True,
                "fragment_separated_at_resume": controller.fragment_is_free(),
            }
        )
        controller.failure = None
        controller.goal = controller.left.tcp().copy()
        controller.rotation = controller.goal[3:].copy()
        controller.clearance_recovery_pending = True
        controller.transition("plan_basket")
    pull_stop = controller.selections[-1].get("pull_stop", {}) if controller.selections else {}
    invalid_pile_lift = (
        not select
        and getattr(controller, "cut_authorized", False)
        and len(r.events) == controller.cut_count
        and controller.phase in ("settle_pull", "align_cutter", "insert_cutter", "close_cutter", "settle_cutter_retry")
        and pull_stop.get("reason") == "pile_lifted"
        and contact_between(
            r._contact_observation, list(controller.active_material_bodies()), other_shape_prefix="table/"
        )
    )
    if invalid_pile_lift:
        # Revalidate transient authorization after a cold restore. Preserve
        # the real grip and withdraw the open cutter before resuming pulling.
        controller.selections[-1].setdefault("revoked_pull_stops", []).append(
            {
                **controller.selections[-1].pop("pull_stop"),
                "revoked_time_s": r.time,
                "reason_for_revocation": "Current material still has table contact.",
            }
        )
        controller.cut_authorized = False
        controller.resume_pull_after_withdrawal = True
        controller.skip_after_withdrawal = False
        controller.goal = controller.left.tcp().copy()
        controller.rotation = controller.goal[3:].copy()
        controller.hold_q = controller.left.q.copy()
        controller.desired_angle = 0.8
        controller.withdrawal_started = r.time
        controller.withdrawal_replans = 0
        controller.withdrawal_budget = 25.0
        controller.transition("settle_free_fragment")
    if recover_slip:
        original_slip = "Grasp contact lost" in (previous["failure"] or "")
        withdrawal_stop = (previous["failure"] or "").startswith("Control interval collision") and (
            controller.selections[-1].get("outcome") == "physical_grasp_slip"
        )
        if previous["phase"] != "stopped" or not (original_slip or withdrawal_stop):
            raise ValueError("Slip recovery requires a recorded contact-loss stop.")
        if controller.contacts()[0] == 2:
            raise ValueError("Slip recovery requires an actually empty gripper.")
        bodies = [body for arm in r.robots.arms for body in arm.bodies]
        if np.max(np.abs(r.asset.state.body_qd.numpy()[bodies])) < 1e-7:
            controller.servo.velocity = [np.zeros(7), np.zeros(7)]
        controller.servo.path_resolution[1] = 0.002
        controller.recover_empty_gripper()
    with np.load(directory / "poses.npz", allow_pickle=False) as saved:
        records = {
            key: saved[key] for key in saved.files if capture is None or int(key.rsplit("_", 1)[1]) <= frame // 2
        }
    provenance = {
        "from": str(snapshot.resolve()),
        "captured_controller": None if replan_basket else str(control_snapshot.resolve()),
        "time_s": r.time,
        "phase": controller.phase,
        "restore_mode": "replan_held_basket" if replan_basket else "select" if select else "controller",
        "pile_lift_authorization_revoked_after_live_support_check": invalid_pile_lift,
        "recover_basket_clearance": recover_basket_clearance,
        "restoration": restoration,
        "recorded_prefix_controller_sha256": previous["setup"]["controller_source_sha256"],
        "topology_restored_by_recorded_connection_commands": True,
    }
    return records, previous["topologies"], previous["arm_wire_contacts"], provenance


def main():
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("../runs/ten_cable_cut/random_initial"))
    parser.add_argument("--output", type=Path, default=Path("../runs/ten_cable_cut/physical"))
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--spacing", type=float, help="Lateral base distance [m]; default 0.80 for new runs, recorded layout on resume."
    )
    parser.add_argument("--impact-substeps", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=48, help="Uniform VBD iteration count for every phase.")
    parser.add_argument(
        "--rigid-block-dim",
        type=int,
        choices=(32, 64, 128, 256),
        default=32,
        help="CUDA threads per rigid kernel block; does not change physical iterations or substeps.",
    )
    parser.add_argument(
        "--save-state-from",
        type=float,
        default=float("inf"),
        help="Save full control-boundary states after this simulation time [s].",
    )
    parser.add_argument(
        "--save-state-every", type=int, default=1, help="Control-frame interval for diagnostic snapshots."
    )
    parser.add_argument("--audit-bodies", type=int, nargs="+", help="Read solved contact forces for these bodies.")
    parser.add_argument(
        "--pickup-pad-contact-limit",
        type=float,
        help="Early pickup retreat threshold [m]; keep the 1 mm failure guard.",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-release", action="store_true")
    parser.add_argument("--resume-select", action="store_true")
    parser.add_argument("--resume-controller", action="store_true")
    parser.add_argument(
        "--resume-capture", type=Path, help="Full physical/controller capture prefix within the source recording."
    )
    parser.add_argument("--recover-slip", action="store_true")
    parser.add_argument("--recover-basket-clearance", action="store_true")
    parser.add_argument(
        "--replan-held-basket", action="store_true", help="Replan from a full stationary, contact-held basket snapshot."
    )
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.pickup_pad_contact_limit is not None and not 0 < args.pickup_pad_contact_limit < 0.001:
        parser.error("--pickup-pad-contact-limit must be positive and below the 1 mm failure guard")
    if args.resume_release and args.resume is None:
        parser.error("--resume-release requires --resume with a complete release checkpoint")
    if args.resume_select or args.resume_controller:
        if args.resume is None or args.resume_release or (args.resume_select and args.resume_controller):
            parser.error("Choose one continuation mode and provide --resume")
    if args.recover_slip and not args.resume_controller:
        parser.error("--recover-slip requires --resume-controller")
    if args.recover_basket_clearance and (
        not args.resume_controller or args.resume_capture is not None or args.recover_slip or args.replan_held_basket
    ):
        parser.error("--recover-basket-clearance requires a final controller snapshot and no other recovery mode")
    if args.resume_capture is not None and (not args.resume_controller or args.recover_slip):
        parser.error("--resume-capture requires --resume-controller and cannot be combined with slip recovery")
    if args.replan_held_basket and (args.resume_capture is None or not args.resume_controller):
        parser.error("--replan-held-basket requires --resume-controller and --resume-capture")
    args.output.mkdir(parents=True, exist_ok=True)
    controller_source = Path(__file__).read_bytes()
    (args.output / "controller.py.txt").write_bytes(controller_source)
    wp.config.log_level = wp.LOG_WARNING
    if args.resume is None:
        table_lower, table_upper = CollectionBasket.table_bounds
        basket_config = {
            "center": [float(CollectionBasket.center[0]), (table_lower[1] + table_upper[1]) / 2],
            "size": [float(CollectionBasket.size[0]), table_upper[1] - table_lower[1]],
        }
        spacing = 0.80 if args.spacing is None else args.spacing
    else:
        saved_setup = json.loads((args.resume / "report.json").read_text())["setup"]
        basket_config = saved_setup["basket"]
        spacing = saved_setup["arm_spacing_m"] if args.spacing is None else args.spacing
    runtime, basket, guard, metadata = load_physical_workcell(
        args.initial, device=args.device, spacing=spacing, basket_config=basket_config
    )
    metadata["controller_source_sha256"] = hashlib.sha256(controller_source).hexdigest()
    metadata["execution"] = {
        "robot_substeps": "Common interpolation along each checked 60 Hz joint interval.",
        "interval_guard": "Five joint fractions and three blade-angle samples; full workcell geometry.",
        "cut_faces": "Explicit cut_connection command disables the selected joint; automatic blade cuts are off.",
        "material_rigidities": "Unchanged from the original random episode.",
        "rigid_body_block_dim": args.rigid_block_dim,
        "material_load_estimator": "elastic_reaction_along_pull_v1",
        "material_load_basis": (
            "Stretch and shear reaction at the held body, projected against the pull; damping excluded. "
            "Legacy tension_N stores this estimate."
        ),
    }
    metadata["implementation_sha256"] = {}
    for relative in (
        "src/cable_sim/scissors.py",
        "src/cable_sim/_scissor_topology.py",
        "src/cable_sim/_episode_runtime.py",
        "src/cable_sim/_connector_bounds.py",
        "src/cable_sim/examples/cable/_episode_robots.py",
        "src/cable_sim/examples/cable/_franka_fixture.py",
        "src/cable_sim/examples/cable/_physical_workcell.py",
        "src/cable_sim/examples/cable/_physical_checkpoint.py",
        "src/newton/_src/geometry/mpr.py",
    ):
        path = Path(__file__).resolve().parents[1] / relative
        content = path.read_bytes()
        metadata["implementation_sha256"][relative] = hashlib.sha256(content).hexdigest()
        (args.output / f"{path.stem}.py.txt").write_bytes(content)
    metadata["integration"] = {
        "base_substeps": runtime.settings["substeps"],
        "release_substeps": max(args.impact_substeps, runtime.settings["substeps"]),
        "controlled_transfer_base_substeps": runtime.settings["substeps"],
        "basket_lowering_base_substeps": runtime.settings["substeps"],
        "slow_single_joint_posture_base_substeps": runtime.settings["substeps"],
        "max_relative_contact_motion_per_base_substep_m": 0.00018,
        "motion_budget_contact_lookahead_s": 1 / 60,
        "motion_budget_maximum_query_gap_m": 0.02,
        "fast_free_surface_speed_m_s": 1.0,
        "iterations": args.iterations,
        "basis": (
            "Uniform iterations and unchanged materials; "
            "fine substeps for cutting, release and predicted relative contact motion."
        ),
        "iteration_schedule": "Uniform through settling, approach, manipulation, recovery, release, and verification.",
    }
    controller = Controller(runtime, basket, guard)
    initial_joint_enabled = runtime.asset.model.joint_enabled.numpy().copy()
    initial_body_count = runtime.asset.model.body_count
    records = {}
    shapes = {}
    contact_history = []
    control_offset = 0
    if args.resume is not None:
        if args.resume_select or args.resume_controller:
            records, shapes, contact_history, metadata["continuation"] = resume_progress(
                controller,
                args.resume,
                select=args.resume_select,
                recover_slip=args.recover_slip,
                capture=args.resume_capture,
                replan_basket=args.replan_held_basket,
                recover_basket_clearance=args.recover_basket_clearance,
            )
        else:
            resume = resume_release if args.resume_release else resume_recording
            records, shapes, contact_history, metadata["continuation"] = resume(controller, args.resume)
        control_offset = len(controller.logs)
        if saved_setup["execution"].get("material_load_estimator") != metadata["execution"]["material_load_estimator"]:
            # A stop window must not mix old axial-only samples with the
            # corrected directional reaction. Physical state stays untouched.
            controller.progress = []
            metadata["continuation"]["force_window_reset_for_estimator_change"] = True
    _set_control_iterations(controller, args.iterations)
    if args.pickup_pad_contact_limit is not None:
        controller.pickup_pad_contact_limit = args.pickup_pad_contact_limit
    metadata["execution"]["pickup_pad_contact_limit_m"] = getattr(controller, "pickup_pad_contact_limit", 0.0001)
    metadata["execution"]["servo_preview_overlap_limit_m"] = controller.servo.clearance_limit
    metadata["execution"]["interval_overlap_limit_m"] = 0.0002
    started = time.monotonic()
    contact_audit, audit_rows = None, []
    if args.audit_bodies:
        from diagnose_physical_basket_impact import ImpactAudit  # noqa: PLC0415

        contact_audit = ImpactAudit(runtime, args.audit_bodies, basket.floor)
    material_ids, material_radii = _material_motion_bounds(runtime)
    material_velocity = runtime.asset.state.body_qd.numpy()[material_ids]
    previous_surface_speed = float(
        np.max(
            np.linalg.norm(material_velocity[:, :3], axis=1)
            + material_radii * np.linalg.norm(material_velocity[:, 3:], axis=1)
        )
    )
    previous_relative_contact_speed = _relative_contact_motion(runtime, material_ids, material_radii)
    # Preserve new dense video frames independently of finalization. A native
    # collision/linear-algebra stall must not discard an entire continuation.
    recording_chunks = args.output / "recording_chunks"
    recording_chunks.mkdir(exist_ok=True)
    (args.output / "setup.json").write_text(json.dumps(metadata, indent=2) + "\n")
    runtime.record.save(args.output / "episode.json")
    chunk_poses, chunk_topologies = {}, {}
    chunk_log_offset, chunk_contact_offset = len(controller.logs), len(contact_history)
    for frame in range(int(args.seconds * 60)):
        # Re-arm only at complete physical frame boundaries. Tracebacks also
        # cover native calls which cannot return to a Python signal handler.
        faulthandler.dump_traceback_later(90, repeat=True)
        global_frame = control_offset + frame
        phase_before_update = controller.phase
        logged_before = len(controller.logs)
        controller.update()
        _set_control_iterations(controller, args.iterations, block_dim=args.rigid_block_dim)
        if len(controller.logs) == logged_before:
            pads = controller.contacts()[0] if hasattr(controller, "wire") else 0
            controller.logs.append(
                {
                    "time_s": runtime.time,
                    "phase": controller.phase,
                    "pads": pads,
                    "tension_N": 0.0,
                    "left_tcp_m": controller.left.tcp()[:3].tolist(),
                    "right_tcp_m": controller.right.tcp()[:3].tolist(),
                    "blade_angle_rad": runtime.tool.angle,
                    "failure": controller.failure,
                }
            )
        end_angle = runtime.tool.angle + float(
            np.clip(controller.desired_angle - runtime.tool.angle, -0.7 / 60, 0.7 / 60)
        )
        if not runtime.robots.begin_control_interval(1 / 60, guard, end_tool_angle=end_angle):
            controller.failure = runtime.robots.message
            controller.transition("stopped")
            controller.desired_angle = runtime.tool.angle
            runtime.robots.begin_control_interval(1 / 60, guard, end_tool_angle=runtime.tool.angle)
        substeps = runtime.settings["substeps"]
        bounded_transfer = (
            controller.phase == "move_above_basket"
            and "commands" in (getattr(controller, "basket_cartesian_plan", None) or {})
        ) or (
            controller.phase == "carry_front_payload"
            and "commands" in controller.front_payload_plans[controller.front_payload_stage]
        )
        if (
            controller.phase
            in ("settle_pull", "settle_cutter_retry", "settle_free_fragment", "align_cutter", "insert_cutter")
            or runtime.tool.angle < 0.79
            or controller.desired_angle < 0.79
            or controller.phase in ("release_into_basket", "release_failed_grasp")
            or (
                controller.phase == "reconfigure_payload"
                and not _slow_single_joint_posture(controller.payload_reconfiguration_plan)
            )
            or (
                controller.phase == "orient_above_basket"
                and not controller.basket_orientation_plan.get("checked_payload_rotation", False)
            )
            or (controller.phase in ("move_above_basket", "carry_front_payload") and not bounded_transfer)
            or previous_relative_contact_speed / (60 * substeps) > 0.00018
            or previous_surface_speed > 1.0
        ):
            substeps = max(substeps, args.impact_substeps)
        capture_pickup = phase_before_update != controller.phase and controller.phase in (
            "retarget_pickup",
            "close_gripper",
        )
        dt = 1 / (60 * substeps)
        for substep in range(substeps):
            if (contact_audit is not None or capture_pickup) and substep == substeps - 1:
                previous_body_q = runtime.asset.state.body_q.numpy()
            runtime.tool.command(
                angle=runtime.tool.angle
                + float(np.clip(controller.desired_angle - runtime.tool.angle, -0.7 * dt, 0.7 * dt))
            )
            runtime.step(dt, detect=True)
        runtime.asset.solver.check_cosserat_status()
        if contact_audit is not None:
            audit_rows.append(
                {
                    "time_s": runtime.time,
                    "phase": controller.phase,
                    "finger_opening_m": float(controller.left.q[-1]),
                    "jaw_axis": rotate(controller.left.tcp()[3:], [0, 1, 0]).tolist(),
                    "contacts": contact_audit.contacts(previous_body_q, dt),
                    "selected_energy": contact_audit.read(),
                }
            )
        contact = arm_wire_contacts(runtime, grasp_shapes=getattr(controller, "grasp_shapes", []))
        controller.observed_arm_contact = contact
        if capture_pickup:
            from diagnose_physical_basket_impact import ImpactAudit  # noqa: PLC0415

            prefix = f"frame_{global_frame:06d}"
            directory = args.output / "grasp_states"
            runtime.save_state(directory, prefix)
            save_controller(controller, directory / f"{prefix}_controller.json")
            (directory / f"{prefix}_progress.json").write_text(
                json.dumps(
                    {
                        "selections": controller.selections,
                        "collected": controller.collected,
                    }
                )
                + "\n"
            )
            np.save(directory / f"{prefix}_previous_body_q.npy", previous_body_q)
            shape_bodies = runtime.asset.model.shape_body.numpy()
            selected = set(shape_bodies[controller.grasp_shapes].tolist())
            if contact["pair"]:
                selected.update(shape_bodies[contact["pair"]].tolist())
            selected &= {int(b) for v in runtime.views for b in (*v.rod_bodies, *v.plug_bodies)}
            audit = ImpactAudit(runtime, sorted(selected), basket.floor)
            (directory / f"{prefix}_contacts.json").write_text(
                json.dumps(
                    {
                        "dt_s": dt,
                        "time_s": runtime.time,
                        "phase": controller.phase,
                        "contacts": audit.contacts(previous_body_q, dt),
                        "selected_energy": audit.read(),
                    },
                    indent=2,
                )
                + "\n"
            )
        material_velocity = runtime.asset.state.body_qd.numpy()[material_ids]
        linear_speed = np.linalg.norm(material_velocity[:, :3], axis=1)
        speed = float(linear_speed.max())
        previous_surface_speed = float(
            np.max(linear_speed + material_radii * np.linalg.norm(material_velocity[:, 3:], axis=1))
        )
        previous_relative_contact_speed = _relative_contact_motion(runtime, material_ids, material_radii)
        if runtime.time >= args.save_state_from and global_frame % args.save_state_every == 0:
            runtime.save_state(args.output / "states", f"frame_{global_frame:06d}")
            save_controller(controller, args.output / "states" / f"frame_{global_frame:06d}_controller.json")
            (args.output / "states" / f"frame_{global_frame:06d}_progress.json").write_text(
                json.dumps({"selections": controller.selections, "collected": controller.collected}) + "\n"
            )
        contact["max_material_speed_m_s"] = speed
        contact["max_material_surface_speed_bound_m_s"] = previous_surface_speed
        contact["max_relative_contact_speed_bound_m_s"] = previous_relative_contact_speed
        contact_history.append({"time_s": runtime.time, **contact})
        if global_frame % 60 == 0:
            retained = {
                tuple(sorted(item["body_ids"]))
                for item in controller.collected
                if item["inside"] and runtime.time - item["time_s"] > 2.0
            }
            inventory = collection_inventory(runtime, basket)
            lost = [
                {"wire": wire["wire"], **fragment}
                for wire in inventory["wires"]
                for fragment in wire["fragments"]
                if tuple(sorted(fragment["body_ids"])) in retained and not fragment["inside"]
            ]
            if lost:
                controller.failure = "Previously collected material left the basket; retain the solved state for audit."
                metadata["lost_collected_fragments"] = lost
                controller.transition("stopped")
        if contact["link_depth_m"] > 0.0005 or contact["pad_depth_m"] > 0.001:
            if contact["pad_depth_m"] <= 0.001 and controller.phase in ("align_cutter", "insert_cutter"):
                controller.servo.velocity[1][:] = 0
                controller.retry_cut_contact({"actual_arm_wire_contact": contact})
            else:
                controller.failure = "Arm/wire penetration exceeded the numerical contact tolerance."
                controller.transition("stopped")
        if controller.phase == "release_into_basket" and speed > controller.release_speed_limit:
            controller.failure = "Reject anomalous impact speed during passive basket release."
            controller.transition("stopped")
        if speed > 8.0 and controller.phase != "stopped":
            controller.failure = "Reject anomalous material speed outside the release phase; retain the solved state."
            controller.transition("stopped")
        if global_frame % 2 == 0:
            index = global_frame // 2
            records[f"poses_{index:05d}"] = runtime.asset.state.body_q.numpy()
            chunk_poses[f"poses_{index:05d}"] = records[f"poses_{index:05d}"]
            shapes[str(index)] = [
                [[[cell.body, cell.lo, cell.hi] for cell in fragment] for fragment in cut_controller.topology.fragments]
                for cut_controller in runtime.controllers
            ]
            chunk_topologies[str(index)] = shapes[str(index)]
        if runtime.time >= args.save_state_from and global_frame % args.save_state_every == 0:
            prefix = recording_chunks / f"frame_{global_frame:06d}"
            np.savez_compressed(prefix.with_suffix(".npz"), **chunk_poses)
            prefix.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "time_s": runtime.time,
                        "history": controller.logs[chunk_log_offset:],
                        "arm_wire_contacts": contact_history[chunk_contact_offset:],
                        "topologies": topology_changes(chunk_topologies),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            chunk_poses, chunk_topologies = {}, {}
            chunk_log_offset, chunk_contact_offset = len(controller.logs), len(contact_history)
        if frame % 60 == 0:
            print(
                json.dumps(
                    {
                        "simulation_s": runtime.time,
                        "phase": controller.phase,
                        "last": controller.logs[-1] if controller.logs else None,
                        "arm_wire_contact": contact,
                        "material_exit_direction": controller.payload_exit_direction().tolist()
                        if controller.phase in _GRIPPING_PHASES
                        else None,
                        "wall_s": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        if controller.phase in ("no_exposed_graspable_endpoint", "stopped", "complete"):
            break
        if global_frame % 2 == 1 and (args.output / "checkpoint.request").exists():
            metadata["checkpoint_requested"] = True
            print(json.dumps({"checkpoint_requested_at_s": runtime.time, "phase": controller.phase}), flush=True)
            break
    faulthandler.cancel_dump_traceback_later()
    np.savez_compressed(args.output / "poses.npz", **records)
    runtime.record.save(args.output / "episode.json")
    runtime.save_state(args.output, "final")
    save_controller(controller, args.output / "controller_state.json")
    if contact_audit is not None:
        (args.output / "contact_audit.json").write_text(json.dumps(audit_rows, indent=2) + "\n")
    report = {
        "mode": "Continuous VBD simulation; no geometric cable animation or grasp attachments.",
        "setup": metadata,
        "phase": controller.phase,
        "failure": controller.failure,
        "events": runtime.events,
        "collected": controller.collected,
        "task_status": collection_inventory(runtime, basket),
        "selections": controller.selections,
        "history": controller.logs,
        "arm_wire_contacts": contact_history,
        "contact_check_rate_hz": 60,
        "last_ik_configuration_checks": controller.servo.last_configuration_checks,
        "disabled_joint_ids": np.flatnonzero(
            initial_joint_enabled & ~runtime.asset.model.joint_enabled.numpy()
        ).tolist(),
        "appended_bodies": runtime.asset.model.body_count - initial_body_count,
        "numerical_overlap_limits_m": {"links": 0.0005, "pads": 0.001},
        "topologies": topology_changes(shapes),
        "topology_storage": "Exact change frames; use the last entry at or before each pose frame.",
        "fps": 30,
        "frames": len(records),
        "wall_seconds": time.monotonic() - started,
    }
    # Topologies repeat across thousands of frames; avoid multi-gigabyte
    # whitespace and a second in-memory copy during every continuation.
    with (args.output / "report.json").open("w") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
