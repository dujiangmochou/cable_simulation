# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Local goal-scoped extraction of the verified Z-harness control phases."""

import copy
import json

import numpy as np

from cable_sim._connector_bounds import ConnectorBounds
from cable_sim._data_cable_geometry import inverse, rotate, slerp

from ._core import GraspHandle


class ZHarnessSkillContext:
    """Experimental adapter over a live Z-harness physical assembly.

    The runner owns Experiment.advance; actions never call Experiment.command.
    Supports normal initialization and explicitly labelled diagnostic cold
    continuations of the stock layout, not a general harness policy.
    """

    execution_mode = "dynamic_joint_drives"
    observation_source = "ground_truth"
    supported_skills = frozenset(
        {
            "RouteCable",
            "MoveTo",
            "ReleaseCable",
        }
    )

    def __init__(self, experiment):
        self.experiment = experiment
        self.local_state = experiment.physical_task
        self.stage_catalog = tuple(experiment.physical_task.sequence)
        self._observation = None
        self.grasps = {}
        self._applied_time = None

    @property
    def time(self):
        return self.experiment.time

    def observe(self):
        e = self.experiment
        if not e.history or e.history[-1]["time_s"] != e.time:
            row = e.observe("skill_feedback", [0.0, 0.0])
        else:
            row = e.history[-1]
        velocities = e.asset.state.body_qd.numpy()
        row = {
            **row,
            "step_count": e.frame,
            "execution_mode": self.execution_mode,
            "observation_source": self.observation_source,
            "arm_speed_m_s": [float(np.linalg.norm(velocities[a.bodies[a.link], :3])) for a in e.arms.arms],
            "openings_m": [float(q[-1]) for q in e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9)],
            "joint_q": e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9).tolist(),
        }
        self._observation = row
        return row

    def hold_command(self):
        a = self.experiment.arms
        return {
            "joint_targets": [q.tolist() for q in a.targets],
            "cartesian_forces_N": a.cartesian_forces.numpy().tolist(),
            "load_compensation_N": a.load_compensation.numpy().tolist(),
            "finger_bias_N": a.main_finger_bias_command.numpy().tolist(),
            "blade_angle_rad": None,
        }

    def local_command(self, task, command):
        return self._local_command_oracle(task, command)

    def _local_command_oracle(self, task, command):
        before = self.hold_command()
        try:
            task.command()
            command.update(self.hold_command())
        finally:
            # Legacy planning writes drive buffers. Restore even after an IK
            # exception; only the runner commits this interval's command.
            self._set_targets(before)

    def apply(self, cmd, dt):
        hz = getattr(self.experiment, "control_hz", 60)
        if not np.isfinite(dt) or abs(dt - 1 / hz) > 1e-10:
            raise ValueError("CONTROL_INTERVAL_MISMATCH")
        if self._applied_time == self.time:
            raise RuntimeError("DUPLICATE_CONTROL_INTERVAL")
        expected = self.hold_command()
        for name, value in expected.items():
            if name == "blade_angle_rad":
                if cmd[name] is not None:
                    raise ValueError("INVALID_BLADE_COMMAND")
                continue
            array = np.asarray(cmd[name], dtype=float)
            if array.shape != np.asarray(value).shape or not np.isfinite(array).all():
                raise ValueError("INVALID_ROBOT_COMMAND:" + name)
        self._set_targets(cmd)
        self._applied_time = self.time

    def _set_targets(self, cmd):
        a = self.experiment.arms
        a.targets = [np.asarray(q).copy() for q in cmd["joint_targets"]]
        a.target_array.assign(np.concatenate(a.targets))
        a.cartesian_forces.assign(cmd["cartesian_forces_N"])
        a.load_compensation.assign(cmd["load_compensation_N"])
        a.main_finger_bias_command.assign(cmd["finger_bias_N"])

    def advance(self, dt):
        hz = getattr(self.experiment, "control_hz", 60)
        if not np.isfinite(dt) or abs(dt - 1 / hz) > 1e-10:
            raise ValueError("CONTROL_INTERVAL_MISMATCH")
        if self._applied_time != self.time:
            raise RuntimeError("CONTROL_INTERVAL_NOT_APPLIED")
        self.experiment.advance()
        self._observation = None

    def main_grasp_valid(self, observation):
        return min(observation["main_connector_pad_loads_N"]) > 0.03 and observation["main_grasp_error_m"] < 0.025

    def material_feedback(self, observation):
        """Read both actual grasp neighbourhoods, without registering attachments."""
        e, task = self.experiment, self.local_state
        main = GraspHandle("z_harness", float(sum(e.asset.lengths)), 1, "connector", 1, tuple(e.grasp_local))
        helper = {"handle": None, "valid": False, "pad_loads_N": [0.0, 0.0], "relative_slip_m": None}
        if task.helper_index is not None:
            index = task.helper_index
            nearby = e.asset.rod_bodies[max(0, index - 1) : index + 2]
            loads = e.pad_loads(nearby)[0]
            point = e.asset.state.body_q.numpy()[e.asset.rod_bodies[index], :3]
            tcp = np.asarray(observation["tcp"][0])
            relative = rotate(inverse(tcp[3:]), point - tcp[:3])
            slip = None if task.helper_relative is None else float(np.linalg.norm(relative - task.helper_relative))
            helper = {
                "handle": GraspHandle("z_harness", float(sum(e.asset.lengths[:index]) + e.asset.lengths[index] / 2), 0),
                "valid": bool(min(loads) > 0.03 and slip is not None and slip < 0.008),
                "pad_loads_N": list(loads),
                "relative_slip_m": slip,
            }
        return {
            "main": {
                "handle": main,
                "valid": bool(self.main_grasp_valid(observation)),
                "pad_loads_N": list(observation["main_connector_pad_loads_N"]),
                "grasp_error_m": observation["main_grasp_error_m"],
            },
            "helper": helper,
            "roles": {"main": 1, "helper": 0, "upstream_feed": bool(task.free_hold_active)},
        }

    def continuity_checks(self):
        """Audit uninterrupted dynamics using the original demo's counters."""
        e = self.experiment
        integrated = int(e.integration_steps.numpy()[0])
        return {
            "normal_initialization": e.resume_info is None,
            "body_flags_unchanged": bool(np.array_equal(e.initial_body_flags, e.asset.model.body_flags.numpy())),
            "body_masses_unchanged": bool(np.array_equal(e.initial_body_mass, e.asset.model.body_mass.numpy())),
            "all_dynamic_bodies_stepped": bool(np.all(e.body_steps.numpy()[e.dynamic_bodies] == integrated)),
            "step_count_matches_time": integrated == e.frame * e.args.substeps
            and abs(e.time - e.frame / getattr(e, "control_hz", 60)) < 1e-7,
            "contact_capacity_safe": int(e.maximum_contacts.numpy()[0]) < e.asset.contacts.rigid_contact_max,
            "per_body_contact_capacity_safe": int(e.maximum_body_contacts.numpy()[0])
            < e.asset.config.data["simulation"]["rigid_body_contact_buffer_size"],
        }

    def route_between_channels(self, observation):
        """Check the auditor's Y1-to-Y2 material order and intervening PEG wrap."""
        e = self.experiment
        routing = observation["routing"]
        spans = [routing[name]["straight_slot_crossings"] for name in ("Y1", "Y2")]
        result = {"correct_branch": False, "channel_material_order": False}
        if any(span is None for span in spans):
            return result
        first = int(np.argmax(spans[0]["material_segment_indices"]))
        last = int(np.argmin(spans[1]["material_segment_indices"]))
        low, high = spans[0]["material_segment_indices"][first], spans[1]["material_segment_indices"][last]
        result["channel_material_order"] = low < high
        if low >= high:
            return result
        boundaries = []
        for name, span, index in zip(("Y1", "Y2"), spans, (first, last), strict=True):
            pose = e.bench.fixture_poses[name]
            boundaries.append(pose[:3] + rotate(pose[3:], span["boundary_points_local_m"][index]))
        poses = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
        half = rotate(poses[:, 3:], [0, 0, 1]) * e.asset.lengths[:, None] / 2
        endpoints = np.stack((poses[:, :3] - half, poses[:, :3] + half), axis=1).reshape(-1, 3)
        delta = np.diff(endpoints, axis=0)
        connected = (np.arange(len(delta)) % 2 == 0) | (np.linalg.norm(delta, axis=1) <= 0.002)
        continuous = bool(connected[low : high + 1].all())
        path = np.vstack((boundaries[0], endpoints[low + 1 : high + 1], boundaries[1]))
        relative = path - e.bench.fixture_poses["PEG"][:3]
        angle = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
        sweep = float(angle[-1] - angle[0])
        near = relative[(np.linalg.norm(relative[:, :2], axis=1) < 0.075) & (relative[:, 2] < 0.0197)]
        result.update(
            continuous=continuous,
            sweep_rad=sweep,
            correct_branch=bool(
                continuous
                and sweep > np.pi
                and len(near)
                and np.any(near[:, 0] < -0.00475)
                and np.any(near[:, 1] < -0.00475)
            ),
        )
        return result

    def measure(self, handle, observation):
        e = self.experiment
        if handle.cable_id != "z_harness" or handle.mode != "connector" or handle.end != 1 or handle.arm != 1:
            raise ValueError("UNSUPPORTED_GOAL:Z_RELEASE_HANDLE")
        if abs(handle.material_s_m - sum(e.asset.lengths)) > 1e-7:
            raise ValueError("INVALID_MATERIAL_COORDINATE")
        poses = e.asset.state.body_q.numpy()
        plug = poses[e.asset.plug_bodies[1]]
        point = plug[:3] + rotate(plug[3:], handle.local_point_m)
        loads = observation["main_connector_pad_loads_N"]
        tcp = np.asarray(observation["tcp"][1])
        return {
            "cable_id": "z_harness",
            "material_s_m": handle.material_s_m,
            "component_id": "z_harness/intact",
            "point_m": point.tolist(),
            "relative_point_m": rotate(inverse(tcp[3:]), point - tcp[:3]).tolist(),
            "grasp_valid": self.main_grasp_valid(observation),
            "pad_count": sum(x > 0.03 for x in loads),
            "material_speed_m_s": observation["max_cable_speed_m_s"],
            "free": False,
        }

    def unregister_grasp(self, handle):
        self.grasps.pop(handle, None)
        if self.local_state is not None and handle.arm == 1:
            self.local_state.main_grasped = False

    def open_gripper(self, command, index, opening, dt):
        q = np.asarray(command["joint_targets"][index]).copy()
        q[-2:] += np.clip(opening - q[-2:], -0.03 * dt, 0.03 * dt)
        command["joint_targets"][index] = q.tolist()
        if index == 1:
            command["finger_bias_N"] = [0.0]
            command["cartesian_forces_N"][index] = [0.0, 0.0, 0.0]
            command["load_compensation_N"][index] = [0.0, 0.0, 0.0]

    def move(self, command, index, target, dt, *, opening=None, speed=0.035, orientation_free=False):
        e = self.experiment
        if type(getattr(self, "_skill_owner", None)).__name__ == "RouteCable":
            from cable_sim.examples.cable._physical_workcell import set_joints  # noqa: PLC0415

            e.arms.measure(e.asset.state)
            joints = e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9)
            for arm, q in zip(e.arms.arms, joints, strict=True):
                set_joints(arm, q)
            actual = np.asarray(e.arms.tcp(index, e.asset.state), dtype=float)
            error = float(np.linalg.norm(actual[:3] - target[:3]))
            angle = float(2 * np.arccos(np.clip(abs(actual[3:] @ target[3:]), 0, 1)))
            self.routing_servo.dt = dt
            if not hasattr(self, "routing_nominal"):
                self.routing_nominal = actual.copy()
                self.routing_integral = np.zeros(3)
            delta = target[:3] - self.routing_nominal[:3]
            if np.linalg.norm(self.routing_nominal[:3] - actual[:3]) < 0.03:
                self.routing_nominal[:3] += delta * min(1.0, speed * dt / max(np.linalg.norm(delta), 1e-12))
            rotation_error = 2 * np.arccos(np.clip(abs(self.routing_nominal[3:] @ target[3:]), 0, 1))
            self.routing_nominal[3:] = slerp(
                self.routing_nominal[3:], target[3:], min(1.0, 0.35 * dt / max(rotation_error, 1e-12))
            )
            if np.linalg.norm(target[:3] - self.routing_nominal[:3]) < 0.001 and error < 0.04:
                self.routing_integral = np.clip(
                    self.routing_integral + 0.5 * dt * (target[:3] - actual[:3]), -0.03, 0.03
                )
            guide = self.routing_nominal.copy()
            guide[:3] += self.routing_integral
            before = self.hold_command()
            try:
                e.arms.command(index, guide, before["joint_targets"][index][-1], uniform_rate=True, dt=dt)
                values = e.arms.targets[index].copy()
            finally:
                self._set_targets(before)
                set_joints(e.arms.arms[index], joints[index])
            depth, pair = self.routing_servo.interval_clearance(index, joints[index], values)
            blocked = depth > self.routing_servo.clearance_limit
            if blocked:
                values = np.asarray(before["joint_targets"][index])
            command["joint_targets"][index] = values.tolist()
            if getattr(self, "_observation", None) is not None and "gripper_material_force_N" in self._observation:
                from cable_sim.examples.cable._routing_task import _routing_load_compensation  # noqa: PLC0415

                loads = np.asarray(before["load_compensation_N"])
                active = [i == index for i in range(len(e.arms.arms))]
                updated = _routing_load_compensation(
                    loads, self._observation["gripper_material_force_N"], active, e.config
                )
                loads[index] = updated[index]
                command["load_compensation_N"] = loads.tolist()
            route = self._skill_owner
            final_target = np.linalg.norm(np.asarray(target[:3]) - route.target[:3]) < 1e-8
            tolerance = 0.002 if final_target else route.waypoint_tolerance
            return {
                "arrived": error < tolerance and angle < (0.06 if final_target else 0.10),
                "blocked": blocked,
                "position_error_m": error,
                "orientation_error_rad": angle,
                "collision": {"depth_m": depth, "pair": pair} if blocked else None,
            }
        actual = e.arms.tcp(index, e.asset.state)
        error = float(np.linalg.norm(actual[:3] - target[:3]))
        angle = float(2 * np.arccos(np.clip(abs(actual[3:] @ target[3:]), 0, 1)))
        before = self.hold_command()
        width = before["joint_targets"][index][-1] if opening is None else opening
        guide = np.asarray(target).copy()
        if orientation_free:
            guide[3:] = actual[3:]
        try:
            e.arms.command(index, guide, width, uniform_rate=True)
            command["joint_targets"][index] = e.arms.targets[index].tolist()
        finally:
            self._set_targets(before)
        return {
            "arrived": error < 0.003 and (orientation_free or angle < 0.08),
            "blocked": False,
            "position_error_m": error,
            "orientation_error_rad": angle,
        }

    def resolve_motion(self, goal):
        """Resolve a world TCP target for the routing action."""
        if goal["arm"] not in (0, 1):
            raise ValueError("UNKNOWN_ARM")
        pose = np.asarray(goal["target_pose"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-4:
            raise ValueError("INVALID_POSE")
        return pose

    def routing_geometry(self, handle, fixture_id):
        """Read the selected Z-harness peg and cable collision dimensions."""
        from cable_sim._routing_geometry import fixture_wrap  # noqa: PLC0415

        self.measure(handle, self.observe())
        e = self.experiment
        item = next((f for f in e.bench.layout.data["fixtures"] if f["id"] == fixture_id), None)
        if item is None:
            raise ValueError("UNKNOWN_FIXTURE")
        if item["type"] != "peg":
            raise ValueError("CYLINDRICAL_PEG_REQUIRED")
        radius, height = fixture_wrap(item)
        result = {
            "center_m": e.bench.fixture_poses[fixture_id][:3].tolist(),
            "peg_radius_m": radius,
            "cable_radius_m": e.asset.config.data["cable"]["radius_m"],
            "wrap_height_m": height,
        }
        fixed_end = 1 - handle.end
        if e.asset.modes[fixed_end] == "kinematic":
            index = 0 if fixed_end == 0 else -1
            pose = e.asset.state.body_q.numpy()[e.asset.rod_bodies[index]]
            axis = rotate(pose[3:], [0, 0, 1])
            endpoint = pose[:3] + (-1 if fixed_end == 0 else 1) * axis * e.asset.lengths[index] / 2
            held_index = -1 if fixed_end == 0 else 0
            held_pose = e.asset.state.body_q.numpy()[e.asset.rod_bodies[held_index]]
            held_axis = rotate(held_pose[3:], [0, 0, 1])
            held_endpoint = held_pose[:3] + (1 if fixed_end == 0 else -1) * held_axis * e.asset.lengths[held_index] / 2
            result.update(
                fixed_point_m=endpoint.tolist(),
                held_cable_point_m=held_endpoint.tolist(),
                cable_length_m=float(sum(e.asset.lengths)),
            )
        return result

    def routing_target_preflight(self, handle, target):
        """Check target IK and endpoint collision without assuming a direct path."""
        from cable_sim.examples.cable._physical_workcell import CartesianServo, set_joints  # noqa: PLC0415

        from ._harness_route_guard import HarnessRouteGuard  # noqa: PLC0415

        e = self.experiment
        e.arms.measure(e.asset.state)
        joints = e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9)
        for arm, q in zip(e.arms.arms, joints, strict=True):
            set_joints(arm, q)
        servo = CartesianServo(
            e.arms.arms, HarnessRouteGuard(e, payload_body=e.asset.plug_bodies[handle.end], payload_arm=handle.arm)
        )
        arm = e.arms.arms[handle.arm]
        original = arm.q.copy()
        try:
            candidate = servo.pose_configuration(
                handle.arm, target, opening=original[-1], endpoint_only=True, prefer_nearby=True
            )
            if candidate is None:
                self.routing_preflight_diagnostic = {
                    "checked_samples": 0,
                    "failed_pose": np.asarray(target).tolist(),
                    "checks": copy.deepcopy(servo.last_configuration_checks),
                }
                raise ValueError("ROUTE_IK_OR_COLLISION_BLOCKED")
        finally:
            set_joints(arm, original)

    def routing_preflight(self, handle, waypoints):
        """Check a continuous held-TCP path against the live scene geometry."""
        from cable_sim.examples.cable._physical_workcell import CartesianServo, set_joints  # noqa: PLC0415

        from ._harness_route_guard import HarnessRouteGuard  # noqa: PLC0415
        from ._routing import _preflight_poses  # noqa: PLC0415

        e = self.experiment
        e.arms.measure(e.asset.state)
        joints = e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9)
        for arm, q in zip(e.arms.arms, joints, strict=True):
            set_joints(arm, q)
        servo = self.routing_servo = CartesianServo(
            e.arms.arms, HarnessRouteGuard(e, payload_body=e.asset.plug_bodies[handle.end], payload_arm=handle.arm)
        )
        if hasattr(self, "routing_nominal"):
            del self.routing_nominal
        arm = e.arms.arms[handle.arm]
        original = arm.q.copy()
        self.routing_preflight_diagnostic = {"checked_samples": 0}
        try:
            for pose in _preflight_poses(arm.tcp(), waypoints):
                candidate = servo.pose_configuration(
                    handle.arm, pose, opening=original[-1], continuous_tcp=True, prefer_nearby=True
                )
                if candidate is None:
                    self.routing_preflight_diagnostic.update(
                        failed_pose=pose.tolist(), checks=copy.deepcopy(servo.last_configuration_checks)
                    )
                    raise ValueError("ROUTE_IK_OR_COLLISION_BLOCKED")
                set_joints(arm, candidate)
                self.routing_preflight_diagnostic["checked_samples"] += 1
        finally:
            set_joints(arm, original)

    def routing_preseat_geometry(self, handle, fixture_id, y_fixture_id, *, clearance_m=0.006):
        """Read the fixed-end material interval and installed peg/Y geometry [m]."""
        from cable_sim._routing_geometry import (  # noqa: PLC0415
            Y_CLIP_ROOTS,
            cad_mesh,
            fixture_asset,
            fixture_guide,
            fixture_spec,
        )

        e = self.experiment
        geometry = self.routing_geometry(handle, fixture_id)
        if "fixed_point_m" not in geometry:
            raise ValueError("FIXED_CABLE_ENDPOINT_REQUIRED")
        fixtures = e.bench.layout.data["fixtures"]
        peg = next(f for f in fixtures if f["id"] == fixture_id)
        y = next((f for f in fixtures if f["id"] == y_fixture_id), None)
        if y is None or y["type"] != "y":
            raise ValueError("Y_FIXTURE_REQUIRED")
        name = fixture_asset(y)
        if name not in Y_CLIP_ROOTS:
            raise ValueError("Y_SLOT_DIMENSIONS_REQUIRED")
        spec = json.loads((Y_CLIP_ROOTS[name] / "manifest.json").read_text())
        if not all(key in spec for key in ("straight_slot_top_m", "floor_center_height_m")):
            raise ValueError("Y_SLOT_DIMENSIONS_REQUIRED")
        peg_spec = fixture_spec(peg)
        if not peg_spec or "bounds_m" not in peg_spec:
            raise ValueError("PEG_HEIGHT_REQUIRED")
        pose = e.bench.fixture_poses[y_fixture_id]
        peg_pose = e.bench.fixture_poses[fixture_id]
        if (rotate(pose[3:], [0, 0, 1])[2] < 0.999 or
                rotate(peg_pose[3:], [0, 0, 1])[2] < 0.999):
            raise ValueError("NONVERTICAL_FIXTURE_UNSUPPORTED")
        guide, axis_index = fixture_guide(y)
        axis = np.eye(3)[axis_index]
        radius = float(geometry["cable_radius_m"])
        pre = guide.copy()
        pre[2] = float(spec["straight_slot_top_m"]) + radius + clearance_m
        press = guide.copy()
        press[2] = float(spec["floor_center_height_m"]) + radius
        anchor_z = float(geometry["fixed_point_m"][2])
        y_pre_world = pose[:3] + rotate(pose[3:], pre)
        peg_top = float(geometry["center_m"][2] + peg_spec["bounds_m"][1][2])
        contact_height = float(np.clip((anchor_z + y_pre_world[2]) / 2,
                                       geometry["center_m"][2] + radius, peg_top - radius))
        vertices = np.asarray(cad_mesh(fixture_asset(peg)).vertices)
        radial = np.linalg.norm(vertices[:, :2], axis=1)
        base_vertices = vertices[(radial > geometry["peg_radius_m"] + radius) &
                                 (vertices[:, 2] < peg_spec["bounds_m"][1][2] * 0.3)]
        if not len(base_vertices):
            raise ValueError("PEG_BASE_GEOMETRY_REQUIRED")
        total = float(e.asset.rest_s[-1])
        fixed_s = 0.0 if e.asset.modes[0] == "kinematic" else total
        available = abs(float(handle.material_s_m) - fixed_s)
        if available > total + 1e-7:
            raise ValueError("MATERIAL_COORDINATE_OUT_OF_RANGE")
        tcp = np.asarray(self.observe()["tcp"][handle.arm])
        endpoint = np.asarray(geometry["held_cable_point_m"])
        geometry.update(
            available_material_length_m=available,
            held_endpoint_local_m=rotate(inverse(tcp[3:]), endpoint - tcp[:3]).tolist(),
            y_fixture_id=y_fixture_id,
            y_pre_m=y_pre_world.tolist(),
            y_axis_world=rotate(pose[3:], axis).tolist(),
            y_press_direction_world=rotate(pose[3:], [0, 0, -1]).tolist(),
            y_press_height_m=float((pose[:3] + rotate(pose[3:], press))[2]),
            peg_contact_height_m=contact_height,
            peg_top_m=peg_top,
            peg_height_range_m=[0.0, float(peg_spec["bounds_m"][1][2])],
            peg_base_top_local_m=float(base_vertices[:, 2].max()),
            peg_base_bounds_local_m=[base_vertices[:, :2].min(axis=0).tolist(),
                                     base_vertices[:, :2].max(axis=0).tolist()],
        )
        return geometry

    def routing_preseat_peg_feedback(self, handle, fixture_id, observation, direction, min_sweep, plan):
        """Accept physical peg winding across its height, including the base top."""
        return self.routing_feedback(handle, fixture_id, observation, direction, min_sweep,
                                     height_range_m=plan["peg_height_range_m"])

    def routing_peg_contact_regions(self, fixture_id, plan):
        """Separate loaded stem, base-top and outer-base-edge contacts."""
        e = self.experiment
        contacts = e.asset.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        s0, s1 = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count]
        shape_body = e.asset.model.shape_body.numpy()
        b0, b1 = shape_body[s0], shape_body[s1]
        peg = e.bench.shapes[fixture_id]
        first = (s0 == peg) & np.isin(b1, e.asset.rod_bodies)
        second = (s1 == peg) & np.isin(b0, e.asset.rod_bodies)
        indices = np.flatnonzero(first | second)
        if not len(indices):
            return {"base_edge_count": 0, "base_edge_load_N": 0.0, "base_top_load_N": 0.0,
                    "stem_other_load_N": 0.0, "edge_max_tangential_speed_m_s": 0.0}
        pose = e.bench.fixture_poses[fixture_id]
        p0, p1 = contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]
        peg_points = np.where(first[indices, None], p0[indices], p1[indices])
        local = rotate(inverse(pose[3:]), peg_points - pose[:3])
        normals = contacts.rigid_contact_normal.numpy()[:count][indices]
        local_normals = rotate(inverse(pose[3:]), normals)
        lam = e.asset.solver.body_body_contact_lambda.numpy()[:count][indices]
        loads = np.maximum(0, np.sum(lam * normals, axis=1))
        low, high = np.asarray(plan["peg_base_bounds_local_m"])
        outer = np.any((local[:, :2] <= low + 0.002) | (local[:, :2] >= high - 0.002), axis=1)
        near_base = (local[:, 2] >= -0.002) & (local[:, 2] <= plan["peg_base_top_local_m"] + 0.002)
        edge = near_base & outer & (np.abs(local_normals[:, 2]) < 0.5)
        top = near_base & (np.abs(local_normals[:, 2]) >= 0.7)
        material_body = np.where(first[indices], b1[indices], b0[indices])
        offset0 = contacts.rigid_contact_offset0.numpy()[:count]
        offset1 = contacts.rigid_contact_offset1.numpy()[:count]
        rod_local = np.where(first[indices, None], p1[indices] + offset1[indices], p0[indices] + offset0[indices])
        rod_poses = e.asset.state.body_q.numpy()[material_body]
        point_world = rod_poses[:, :3] + rotate(rod_poses[:, 3:], rod_local)
        com_local = e.asset.model.body_com.numpy()[material_body]
        com_world = rod_poses[:, :3] + rotate(rod_poses[:, 3:], com_local)
        velocity = e.asset.state.body_qd.numpy()[material_body]
        point_velocity = velocity[:, :3] + np.cross(velocity[:, 3:], point_world - com_world)
        tangential = point_velocity - np.sum(point_velocity * normals, axis=1)[:, None] * normals
        speed = np.linalg.norm(tangential[edge & (loads > 0.01)], axis=1)
        return {"base_edge_count": int(np.count_nonzero(edge)), "base_edge_load_N": float(loads[edge].sum()),
                "base_top_load_N": float(loads[top].sum()),
                "stem_other_load_N": float(loads[~(edge | top)].sum()),
                "edge_max_tangential_speed_m_s": float(speed.max(initial=0))}

    def routing_preseat_feedback(self, handle, plan, observation, helper_handle=None):
        """Measure the physical Y span, remaining material and helper clearance."""
        from cable_sim._routing_geometry import rod_channel_span  # noqa: PLC0415
        from cable_sim.examples.cable._physical_workcell import CartesianServo, set_joints  # noqa: PLC0415
        from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation  # noqa: PLC0415

        from ._harness_route_guard import HarnessRouteGuard  # noqa: PLC0415

        e = self.experiment
        pose = e.bench.fixture_poses[plan["y_fixture_id"]]
        rods = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
        directions = rotate(rods[:, 3:], [0, 0, 1])
        centers = rotate(inverse(pose[3:]), rods[:, :3] - pose[:3])
        tangents = rotate(inverse(pose[3:]), directions)
        z = float(rotate(inverse(pose[3:]), np.asarray(plan["y_pre_m"]) - pose[:3])[2])
        span = rod_channel_span(centers, tangents, e.asset.lengths, half_span=0.0045,
                                half_width=0.008, z_range=(z - 0.008, z + 0.008))
        gap = rods[1:, :3] - directions[1:] * e.asset.lengths[1:, None] / 2
        gap -= rods[:-1, :3] + directions[:-1] * e.asset.lengths[:-1, None] / 2
        tangent_sum = directions[1:] + directions[:-1]
        tangent_sum /= np.maximum(np.linalg.norm(tangent_sum, axis=1)[:, None], 1e-12)
        strain = np.abs(np.sum(gap * tangent_sum, axis=1) / ((e.asset.lengths[1:] + e.asset.lengths[:-1]) / 2))
        reference = getattr(e, "helper_anchor_reference", None)
        drift = observation.get("anchor_drift_m")
        anchor_ok = bool(reference is not None and drift is not None and np.isfinite(drift) and drift < 0.001)
        helper_target = np.asarray(plan["helper_point_m"])
        index = (int(np.argmin(np.linalg.norm(rods[:, :3] - helper_target, axis=1))) if helper_handle is None else
                 int(np.clip(np.searchsorted(e.asset.rest_s, helper_handle.material_s_m, side="right") - 1,
                             0, len(e.asset.lengths) - 1)))
        distance = float(np.linalg.norm(rods[index, :3] - helper_target))
        helper_s = float((e.asset.rest_s[index] + e.asset.rest_s[index + 1]) / 2)
        local_available = abs(float(handle.material_s_m) - helper_s)
        held_endpoint = np.asarray(self.routing_geometry(handle, plan["fixture_id"])["held_cable_point_m"])
        midpoint = np.asarray(plan["y_pre_m"])
        if span is not None:
            local_midpoint = np.mean(np.asarray(span["boundary_points_local_m"]), axis=0)
            midpoint = pose[:3] + rotate(pose[3:], local_midpoint)
        local_required = float(np.linalg.norm(rods[index, :3] - midpoint) + np.linalg.norm(held_endpoint - midpoint))
        axis = np.asarray(plan["y_out_direction"])
        bracketed = bool(np.dot(rods[index, :3] - midpoint, axis) < -0.0045 and
                         np.dot(held_endpoint - midpoint, axis) > 0.0045)
        local_ok = (bracketed and local_available >= max(plan["local_required_pre_m"], local_required)
                    + plan["delta_L_press_m"] + plan["local_margin_m"])
        helper_reachable = False
        robot_clear = False
        e.arms.measure(e.asset.state)
        joints = e.arms.measured_q.numpy()[e.arms.coordinates].reshape(2, 9)
        for arm, q in zip(e.arms.arms, joints, strict=True):
            set_joints(arm, q)
        guard = HarnessRouteGuard(e)
        depth, _ = guard.penetration()
        robot_clear = depth <= 0.001
        contacts = e.asset.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        body = e.asset.model.shape_body.numpy()
        bodies0, bodies1 = body[shape0], body[shape1]
        fixtures = [e.bench.shapes[plan["y_fixture_id"]], e.bench.shapes[plan["fixture_id"]]]
        if "board_surface" in e.bench.shapes:
            fixtures.append(e.bench.shapes["board_surface"])
        fixtures = np.asarray(fixtures)
        pair = (np.isin(bodies0, e.asset.rod_bodies) & np.isin(shape1, fixtures)) | (
            np.isin(bodies1, e.asset.rod_bodies) & np.isin(shape0, fixtures)
        )
        all_poses = e.asset.state.body_q.numpy()
        world = []
        for bodies, points in ((bodies0, contacts.rigid_contact_point0), (bodies1, contacts.rigid_contact_point1)):
            p = points.numpy()[:count].copy()
            moving = bodies >= 0
            p[moving] = all_poses[bodies[moving], :3] + rotate(all_poses[bodies[moving], 3:], p[moving])
            world.append(p)
        normal = contacts.rigid_contact_normal.numpy()[:count]
        overlap = contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
        overlap -= np.sum((world[1] - world[0]) * normal, axis=1)
        max_overlap = float(np.maximum(overlap[pair], 0).max(initial=0))
        if helper_handle is not None:
            helper_reachable = bool(self.measure(helper_handle, observation)["grasp_valid"])
        elif distance <= 0.03:
            servo = CartesianServo(e.arms.arms, guard)
            helper_pose = np.r_[rods[index, :3], _hand_rotation(directions[index])]
            helper_pose[2] += 0.035
            helper_reachable = servo.pose_configuration(0, helper_pose, opening=0.01, prefer_nearby=True) is not None
        return {
            "passed": bool(span is not None and anchor_ok and local_ok and helper_reachable and robot_clear
                           and strain.max(initial=0) <= 0.03 and max_overlap <= plan["max_fixture_penetration_m"]),
            "y_above_slot_span": span is not None, "fixed_anchor_valid": anchor_ok,
            "anchor_drift_m": drift, "max_abs_joint_axial_strain": float(strain.max(initial=0)),
            "helper_material_s_m": helper_s, "helper_target_distance_m": distance,
            "local_available_m": local_available, "local_required_pre_m": local_required,
            "local_slack_m": local_available - local_required, "grasps_bracket_y": bracketed,
            "local_budget_ok": bool(local_ok),
            "helper_reachable": helper_reachable, "robot_clear": robot_clear, "robot_penetration_m": float(depth),
            "max_fixture_penetration_m": max_overlap,
            "slack_pre_m": plan["slack_pre_m"], "delta_L_press_m": plan["delta_L_press_m"],
            "margin_manipulation_m": plan["margin_manipulation_m"],
        }

    def routing_preseat_safety(self, handle, plan, observation):
        """Check anchor drift and physical axial strain while routing."""
        import newton  # noqa: PLC0415

        e = self.experiment
        poses = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
        directions = rotate(poses[:, 3:], [0, 0, 1])
        gap = poses[1:, :3] - directions[1:] * e.asset.lengths[1:, None] / 2
        gap -= poses[:-1, :3] + directions[:-1] * e.asset.lengths[:-1, None] / 2
        average = directions[1:] + directions[:-1]
        average /= np.maximum(np.linalg.norm(average, axis=1)[:, None], 1e-12)
        strain = np.abs(np.sum(gap * average, axis=1) / ((e.asset.lengths[1:] + e.asset.lengths[:-1]) / 2))
        drift = observation.get("anchor_drift_m")
        flags = e.asset.model.body_flags.numpy()[e.asset.plug_bodies[1 - handle.end]]
        anchor_ok = bool(flags & int(newton.BodyFlags.KINEMATIC) and drift is not None and
                         np.isfinite(drift) and drift < 0.001)
        maximum = float(strain.max(initial=0))
        contacts = e.asset.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        s0, s1 = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count]
        shape_body = e.asset.model.shape_body.numpy()
        b0, b1 = shape_body[s0], shape_body[s1]
        fixtures = [e.bench.shapes[plan["fixture_id"]], e.bench.shapes[plan["y_fixture_id"]]]
        if "board_surface" in e.bench.shapes:
            fixtures.append(e.bench.shapes["board_surface"])
        selected = (np.isin(b0, e.asset.rod_bodies) & np.isin(s1, fixtures)) | (
            np.isin(b1, e.asset.rod_bodies) & np.isin(s0, fixtures)
        )
        body_q = e.asset.state.body_q.numpy()
        world = []
        for bodies, array in ((b0, contacts.rigid_contact_point0), (b1, contacts.rigid_contact_point1)):
            points = array.numpy()[:count].copy()
            moving = bodies >= 0
            points[moving] = body_q[bodies[moving], :3] + rotate(body_q[bodies[moving], 3:], points[moving])
            world.append(points)
        overlap = contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
        overlap -= np.sum((world[1] - world[0]) * contacts.rigid_contact_normal.numpy()[:count], axis=1)
        max_overlap = float(np.maximum(overlap[selected], 0).max(initial=0))
        return {"passed": bool(anchor_ok and np.isfinite(poses).all() and maximum <= 0.03
                               and max_overlap <= plan["max_fixture_penetration_m"]),
                "anchor_valid": anchor_ok, "anchor_drift_m": drift, "max_abs_joint_axial_strain": maximum,
                "max_fixture_penetration_m": max_overlap}

    def routing_feedback(self, handle, fixture_id, observation, direction, min_sweep, *, height_range_m=None):
        """Check the observed cable centerline in material order at peg height."""
        geometry = self.routing_geometry(handle, fixture_id)
        e = self.experiment
        poses = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
        half = rotate(poses[:, 3:], [0, 0, 1]) * e.asset.lengths[:, None] / 2
        segments = np.stack((poses[:, :3] - half, poses[:, :3] + half), axis=1)
        if handle.end == 0:
            segments = segments[::-1, ::-1]
        continuous = bool(np.all(np.linalg.norm(segments[:-1, 1] - segments[1:, 0], axis=1) < 0.002))
        rel = segments.reshape(-1, 3) - geometry["center_m"]
        radius = geometry["peg_radius_m"] + geometry["cable_radius_m"]
        radial = np.linalg.norm(rel[:, :2], axis=1)
        height_ok = (np.abs(rel[:, 2] - geometry["wrap_height_m"]) < 0.012 if height_range_m is None
                     else (rel[:, 2] >= height_range_m[0]) & (rel[:, 2] <= height_range_m[1]))
        mask = (radial >= radius - 0.002) & (radial < radius + 0.008) & height_ok
        bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        sign = 1 if direction == "counterclockwise" else -1
        sweep = 0.0
        for lo, hi in bounds.reshape(-1, 2):
            if hi - lo >= 3:
                angles = np.unwrap(np.arctan2(rel[lo:hi, 1], rel[lo:hi, 0]))
                sweep = max(sweep, sign * float(angles[-1] - angles[0]))
        load = observation.get("peg_normal_load_N")
        if load is None:
            load = observation.get("routing", {}).get(fixture_id, {}).get("normal_load_N")
        return {
            "passed": continuous and sweep >= min_sweep,
            "continuous": continuous,
            "directed_sweep_rad": sweep,
            "required_sweep_rad": min_sweep,
            "peg_normal_load_N": load,
            "peg_contact": bool(load is not None and np.isfinite(load) and load > 0.001),
            "cable_configuration": segments.tolist(),
        }

    def release_region(self, goal, *, before_open=False):
        if before_open and "release_region_m" in goal:
            goal = {**goal, "region_m": goal["release_region_m"]}
        if "region_m" not in goal:
            raise ValueError("Z_RELEASE_REQUIRES_REGION")
        region = np.asarray(goal["region_m"], dtype=float)
        if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] >= region[1]):
            raise ValueError("INVALID_RELEASE_REGION")
        return region

    def inside(self, handle, region, observation):
        e = self.experiment
        poses = e.asset.state.body_q.numpy()
        rods = poses[e.asset.rod_bodies]
        half = rotate(rods[:, 3:], np.column_stack((np.zeros((len(rods), 2)), e.asset.lengths / 2)))
        lower = np.minimum(rods[:, :3] - half, rods[:, :3] + half) - np.asarray(e.asset.radii)[:, None]
        upper = np.maximum(rods[:, :3] - half, rods[:, :3] + half) + np.asarray(e.asset.radii)[:, None]
        if np.any(lower < region[0] - 0.002) or np.any(upper > region[1] + 0.002):
            return False
        shapes = [shape for end in e.asset.plug_shapes for shape in end]
        bounds = ConnectorBounds(e.asset.model, shapes).measure(poses)
        return all(np.all(lo >= region[0] - 0.002) and np.all(hi <= region[1] + 0.002) for lo, hi in bounds.values())

    def supported(self, handle, observation):
        e = self.experiment
        first, second, loads = e.contact_snapshot()
        shape_body = e.asset.model.shape_body.numpy()
        first, second = shape_body[first], shape_body[second]
        material = e.asset.rod_bodies + e.asset.plug_bodies
        contact_supported = bool(
            np.any(
                (loads > 0.001)
                & ((np.isin(first, material) & (second < 0)) | (np.isin(second, material) & (first < 0)))
            )
        )
        return (
            contact_supported
            and observation["routing"]["Y1"]["retained"]
            and observation["routing"]["Y2"]["retained"]
            and observation["socket"]["mechanical"]["geometry_valid"]
        )

    def peg_branch(self):
        e = self.experiment
        p = e.asset.state.body_q.numpy()
        centers = p[e.asset.rod_bodies, :3]
        tangent = rotate(p[e.asset.rod_bodies, 3:], [0, 0, 1])
        y1 = e.bench.fixture_poses["Y1"]
        from cable_sim._routing_geometry import rod_channel_span  # noqa: PLC0415

        span = rod_channel_span(
            rotate(inverse(y1[3:]), centers - y1[:3]), rotate(inverse(y1[3:]), tangent), e.asset.lengths
        )
        if span is None:
            return {"correct_branch": False, "reason": "Y1_NOT_RETAINED"}
        start = max(span["material_segment_indices"])
        half = tangent * e.asset.lengths[:, None] / 2
        endpoints = np.stack((centers - half, centers + half), axis=1)
        chain = endpoints.reshape(-1, 3)[start:]
        continuity = bool(
            np.all(np.linalg.norm(endpoints[start // 2 : -1, 1] - endpoints[start // 2 + 1 :, 0], axis=1) < 0.002)
        )
        peg = e.bench.fixture_poses["PEG"][:3]
        rel = chain - peg
        angle = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
        sweep = float(angle[-1] - angle[0])
        near = rel[(np.linalg.norm(rel[:, :2], axis=1) < 0.075) & (rel[:, 2] < 0.0197)]
        good = (
            continuity
            and sweep > np.pi
            and len(near) > 0
            and np.any(near[:, 0] < -0.00475)
            and np.any(near[:, 1] < -0.00475)
        )
        return {
            "correct_branch": bool(good),
            "continuous": continuity,
            "sweep_rad": sweep,
            "original_material_start_m": float(sum(e.asset.lengths[: start // 2])),
            "original_material_end_m": float(sum(e.asset.lengths)),
        }
