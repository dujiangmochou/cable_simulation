# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Truth observations and command application for an opt-in skill runtime."""

import numpy as np

from cable_sim._connector_bounds import ConnectorBounds
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._episode_geometry import _segment_distances
from cable_sim.examples.cable._physical_workcell import (
    CartesianServo,
    MaterialClearance,
    cell_axes,
    collection_containment,
    contact_grasp_references,
    contact_grasp_slips,
    pad_contacts,
    set_joints,
)
from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation

from ._core import GraspHandle


def _downward_exit_orientation(rotation, local_exit):
    direction = rotate(rotation, local_exit)
    direction /= np.linalg.norm(direction)
    angle = np.arccos(np.clip(-direction[2], -1, 1))
    axis = np.cross(direction, [0, 0, -1])
    axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-9 else np.array([1, 0, 0])
    return multiply(np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)], rotation)


class _SkillServo(CartesianServo):
    def _joint_path(self, index, start, goal, *, seconds=15):
        # One tick tries one cut orientation. Bound its geometric search work
        # instead of blocking on several legacy 15-second RRT attempts.
        return super()._joint_path(index, start, goal, seconds=min(seconds, 0.25))


class EpisodeSkillContext:
    """Experimental dynamic-arm adapter for EpisodeRuntime skill execution.

    Only the dedicated runner opts into this context. It does not install or
    advance the old reference controller. The pneumatic cutter uses prescribed
    wrist kinematics; all arm links and cable material use coupled dynamics.
    """

    execution_mode = "dynamic_joint_drives_prescribed_pneumatic_cutter"
    observation_source = "ground_truth"
    supported_skills = frozenset(
        {
            "MoveTo",
            "GraspCable",
            "PullCable",
            "RegraspCable",
            "CutCable",
            "TransportCable",
            "ReleaseCable",
            "RouteCable",
            "PlaceCable",
        }
    )

    def __init__(self, runtime, guard, *, basket=None):
        if (
            runtime.robots is None
            or not hasattr(runtime.robots, "actuate")
            or not hasattr(runtime.robots, "finger_bias")
            or not hasattr(runtime, "advance_control")
        ):
            raise ValueError("DYNAMIC_RUNTIME_REQUIRED")
        self.runtime, self.guard = runtime, guard
        self.basket = basket
        self.servo = _SkillServo(runtime.robots.arms, guard, tool=runtime.tool)
        self.material_probe = MaterialClearance(runtime)
        self.grasps = {}
        self.contact_grasps = {}
        self.contact_grasp_uncertainty = {}
        self.sources = {}
        self.baseline_z = {}
        self._observation = None
        self._applied_time = None
        self._step_count = 0
        self.desired_angle = float(runtime.tool.angle) if runtime.tool else None
        self._integral = [np.zeros(3) for _ in runtime.robots.arms]
        for i, controller in enumerate(runtime.controllers):
            for cell in controller.topology.cells:
                self.baseline_z[(i, cell.body)] = float(runtime.asset.state.body_q.numpy()[cell.body, 2])
        for cutter in runtime.controllers if runtime.tool else ():
            cutter.automatic_cutting = False
        if runtime.holding is not None or runtime._placement_target is not None or runtime._placement_force is not None:
            raise ValueError("REFERENCE_MATERIAL_CONTROLLER_ACTIVE")

    @classmethod
    def from_episode(cls, record, *, device="cuda:0", checkpoint=None):
        """Assemble a supported episode once, optionally restoring a full boundary.

        This is initialization, outside any action lifecycle. With no checkpoint,
        the caller must physically settle and qualify the authored initial state.
        The standalone runner performs that preparation separately.
        """
        from ._profiles import _context  # noqa: PLC0415

        return _context(record, device=device, checkpoint=checkpoint)

    @property
    def time(self):
        return self.runtime.time

    def hold_command(self):
        r = self.runtime
        return {
            "joint_targets": [q.tolist() for q in r.robots.commands],
            "blade_angle_rad": self.desired_angle,
            "finger_bias_N": r.robots.finger_bias.tolist(),
        }

    def observe(self):
        r = self.runtime
        r.robots.measure(r.asset.state)
        poses, velocities = r.asset.state.body_q.numpy(), r.asset.state.body_qd.numpy()
        tcp = [r.robots.tcp_actual(i, r.asset.state) for i in range(len(r.robots.arms))]
        com = r.asset.model.body_com.numpy()
        link_speeds, speed = [], []
        for arm in r.robots.arms:
            body = arm.bodies[arm.link]
            offset = rotate(poses[body, 3:], arm.offset - com[body])
            point_velocity = velocities[body, :3] + np.cross(velocities[body, 3:], offset)
            link_speeds.append(float(np.linalg.norm(velocities[body, :3])))
            speed.append(float(np.linalg.norm(point_velocity)))
        result = {
            "time_s": r.time,
            "step_count": self._step_count,
            "tcp": [p.tolist() for p in tcp],
            "openings_m": [float(a.q[-1]) if a.gripper else None for a in r.robots.arms],
            "joint_q": [a.q.tolist() for a in r.robots.arms],
            "arm_speed_m_s": speed,
            "arm_link_com_speed_m_s": link_speeds,
            "blade_angle_rad": float(r.tool.angle) if r.tool else None,
            "execution_mode": self.execution_mode,
            "observation_source": self.observation_source,
            "cut_count": r.monitor.cut_count,
        }
        self._poses, self._velocities = poses, velocities
        self._observation = result
        return result

    def _wire(self, handle):
        wires = self.runtime.record.data["wires"]
        index = next((i for i, w in enumerate(wires) if w["id"] == handle.cable_id), None)
        if index is None:
            raise ValueError("UNKNOWN_CABLE_ID")
        topology = self.runtime.controllers[index].topology
        if handle.material_s_m > topology.length + 1e-9:
            raise ValueError("INVALID_MATERIAL_COORDINATE")
        if handle.mode == "bare" and any(abs(handle.material_s_m - s) < 1e-8 for s in topology.cuts):
            raise ValueError("AMBIGUOUS_CUT_FACE")
        return index

    def _resolve(self, handle):
        i = self._wire(handle)
        fragments = self.runtime.fragments(i)
        if handle.mode == "connector":
            if (
                abs(handle.material_s_m - (0 if handle.end == 0 else self.runtime.controllers[i].topology.length))
                > 1e-8
            ):
                raise ValueError("CONNECTOR_MATERIAL_MISMATCH")
            fragment = next(f for f in fragments if handle.end in f["plug_ends"])
        else:
            fragment = next(
                f for f in fragments if f["interval_m"][0] - 1e-9 <= handle.material_s_m <= f["interval_m"][1] + 1e-9
            )
        cells = [c for c in self.runtime.controllers[i].topology.cells if c.body in fragment["body_ids"]]
        return i, fragment, cells

    def grasp_goal(self, goal):
        handle = GraspHandle(
            **{k: goal[k] for k in ("cable_id", "material_s_m", "arm", "mode", "end", "local_point_m") if k in goal}
        )
        self._resolve(handle)
        if not self.runtime.robots.arms[handle.arm].gripper:
            raise ValueError("ARM_HAS_NO_GRIPPER")
        region = self.connector_grasp_region(handle)
        if region is not None and np.any(np.abs(np.asarray(handle.local_point_m) - region[0]) > region[1] - 0.001):
            raise ValueError("RJ45_GRASP_REQUIRES_HARD_HEAD")
        return handle

    def connector_grasp_region(self, handle):
        """Use the RJ45 hard head, away from the rear boot and cable entry."""
        if handle.mode != "connector" or not self.runtime.record.data.get("removal_installation"):
            return None
        spec = self.runtime.views[self._wire(handle)].specs[handle.end]
        if spec.get("type") != "rj45":
            return None
        head = np.asarray(spec["dimensions_m"]["metal"], dtype=float)
        rear_length = float(spec["dimensions_m"]["housing"][2])
        return np.array([0.0, 0.0, -rear_length - head[2] / 2]), head / 2

    def connector_grasp_shapes(self, handle):
        """Select whole collision proxies contained in the permitted hard head."""
        view = self.runtime.views[self._wire(handle)]
        shapes = view.plug_shapes[handle.end]
        region = self.connector_grasp_region(handle)
        if region is None:
            return shapes
        center, half = region
        selected = []
        for shape, proxy in zip(shapes, view.specs[handle.end]["collision"], strict=True):
            if proxy["shape"] == "convex":
                points = np.asarray(proxy["vertices_m"])
            elif proxy["shape"] == "box":
                points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                points = points * proxy["half_extents_m"]
            else:
                continue
            points = rotate(proxy.get("quaternion_xyzw", [0, 0, 0, 1]), points) + proxy["center_m"]
            if np.all(np.abs(points - center) <= half + 1e-7):
                selected.append(shape)
        if not selected:
            raise ValueError("RJ45_HEAD_COLLISION_PROXY_MISSING")
        return selected

    def measure(self, handle, observation):
        if abs(observation["time_s"] - self.time) > 1e-7:
            raise ValueError("STALE_OBSERVATION")
        if self._observation is None or self._observation["time_s"] != self.time:
            self.observe()
        i, fragment, cells = self._resolve(handle)
        r, poses, velocities = self.runtime, self._poses, self._velocities
        tcp = np.asarray(observation["tcp"][handle.arm])
        if handle.mode == "connector":
            body = r.views[i].plug_bodies[handle.end]
            pose = poses[body]
            point = pose[:3] + rotate(pose[3:], handle.local_point_m)
            shapes = r.views[i].plug_shapes[handle.end]
        else:
            cell = next(c for c in cells if c.lo - 1e-10 <= handle.material_s_m <= c.hi + 1e-10)
            body = cell.body
            pose = poses[body]
            point = pose[:3] + rotate(pose[3:], [0, 0, handle.material_s_m - (cell.lo + cell.hi) / 2])
            # Accept local neighboring cells only, never another cable or branch.
            shapes = [c.shape for c in cells if abs((c.lo + c.hi) / 2 - handle.material_s_m) < 0.012]
        grasp_shapes = self.connector_grasp_shapes(handle) if handle.mode == "connector" else shapes
        count, depths = pad_contacts(
            r.asset, r.robots.arms[handle.arm].pads, grasp_shapes, jaw_axis=rotate(tcp[3:], [0, 1, 0])
        )
        contacts = r.asset.contacts
        n = int(contacts.rigid_contact_count.numpy()[0])
        first = contacts.rigid_contact_shape0.numpy()[:n]
        second = contacts.rigid_contact_shape1.numpy()[:n]
        normals = contacts.rigid_contact_normal.numpy()[:n]
        multiplier = r.asset.solver.body_body_contact_lambda.numpy()[:n]
        normal_load = np.maximum(0, np.sum(normals * multiplier, axis=1))
        pad_loads = [
            float(
                normal_load[
                    ((first == pad) & np.isin(second, shapes)) | ((second == pad) & np.isin(first, shapes))
                ].sum()
            )
            for pad in r.robots.arms[handle.arm].pads
        ]
        all_target_loads = pad_loads.copy()
        head_region = self.connector_grasp_region(handle) if handle.mode == "connector" else None
        unintended_loads = []
        incidental_loads = []
        head_load_fractions = []
        if r.record.data.get("removal_installation"):
            sb = r.asset.model.shape_body.numpy()
            # Solver contact witnesses can extend tangentially beyond a face.
            # Use the owning proxy, never its drifting witness coordinates,
            # to distinguish the hard head from the latch, boot and wire.
            eligible_contact = np.isin(first, grasp_shapes) | np.isin(second, grasp_shapes)
            target_contact = np.isin(first, shapes) | np.isin(second, shapes)
            material_bodies = [c.body for controller in r.controllers for c in controller.topology.cells]
            material_bodies += [b for view in r.views for b in view.plug_bodies]
            pad_loads = []
            for pad in r.robots.arms[handle.arm].pads:
                material_contact = ((first == pad) & np.isin(sb[second], material_bodies)) | (
                    (second == pad) & np.isin(sb[first], material_bodies)
                )
                pad_loads.append(float(normal_load[material_contact & eligible_contact].sum()))
                unintended_loads.append(float(normal_load[material_contact & ~target_contact].sum()))
                incidental_loads.append(float(normal_load[material_contact & target_contact & ~eligible_contact].sum()))
            if head_region is not None:
                head_load_fractions = [
                    load / max(total, 1e-9) for load, total in zip(pad_loads, all_target_loads, strict=True)
                ]
        loaded_count = sum(force > 0.03 for force in pad_loads)
        relative = rotate(inverse(tcp[3:]), point - tcp[:3])
        reference = self.grasps.get(handle)
        tcp_slip = float(np.linalg.norm(relative - reference)) if reference is not None else None
        contact_reference = getattr(self, "contact_grasps", {}).get(handle)
        contact_slips = contact_grasp_slips(poses, contact_reference) if contact_reference else []
        uncertainty = getattr(self, "contact_grasp_uncertainty", {}).get(handle, 0.0)
        slip = max(contact_slips) + uncertainty if contact_slips else tcp_slip
        anchors_loaded = True
        if contact_reference:
            sb = r.asset.model.shape_body.numpy()
            anchors_loaded = all(
                np.any(
                    (normal_load > 0.03)
                    & (
                        ((first == anchor["pad_shape"]) & (sb[second] == anchor["material_body"]))
                        | ((second == anchor["pad_shape"]) & (sb[first] == anchor["material_body"]))
                    )
                )
                for anchor in contact_reference
            )
        other_cells = [
            c
            for j, controller in enumerate(r.controllers)
            for c in controller.topology.cells
            if j != i or c.body not in fragment["body_ids"]
        ]
        free = self._free(i, fragment, cells, other_cells, poses)
        pile_lift = max(
            (
                float(poses[c.body, 2] - self.baseline_z.get((j, c.body), poses[c.body, 2]))
                for j, controller in enumerate(r.controllers)
                for c in controller.topology.cells
                if j != i
            ),
            default=0.0,
        )
        bodies = self._component_bodies(i, fragment)
        # Permit bounded rolling of a rigid head only while its original
        # pad contacts and both dominant head loads remain established.
        contact_slip_limit = (
            0.010
            if head_region is not None
            and contact_reference
            and anchors_loaded
            and min(pad_loads) > 0.3
            and all(fraction >= 0.8 for fraction in head_load_fractions)
            else 0.008
        )
        invalid_reason = None
        if any(force > 0.03 for force in unintended_loads):
            invalid_reason = "UNINTENDED_MATERIAL_GRIP"
        elif loaded_count < 2 or loaded_count != len(r.robots.arms[handle.arm].pads):
            invalid_reason = "PAD_LOAD_LOST"
        elif any(fraction < 0.8 for fraction in head_load_fractions):
            invalid_reason = "RJ45_HEAD_LOAD_NOT_DOMINANT"
        elif not anchors_loaded:
            invalid_reason = "CONTACT_ANCHOR_LOAD_LOST"
        elif slip is not None and slip >= contact_slip_limit:
            invalid_reason = "SLIP"
        return {
            "cable_id": handle.cable_id,
            "material_s_m": handle.material_s_m,
            "component_id": fragment["fragment_id"],
            "component_interval_m": fragment["interval_m"],
            "point_m": point.tolist(),
            "relative_point_m": relative.tolist(),
            "body_id": int(body),
            "pad_count": loaded_count,
            "pad_geometric_contact_count": count,
            "pad_loads_N": pad_loads,
            "all_target_pad_loads_N": all_target_loads,
            "pad_depths_m": [float(x) if np.isfinite(x) else None for x in depths],
            "grasp_valid": invalid_reason is None,
            "grasp_invalid_reason": invalid_reason,
            "relative_slip_m": slip,
            "tcp_relative_slip_m": tcp_slip,
            "contact_anchor_slips_m": contact_slips,
            "contact_reference_uncertainty_m": uncertainty,
            "contact_slip_limit_m": contact_slip_limit,
            "connector_grasp_region": "rj45_hard_head" if head_region is not None else None,
            "unintended_material_pad_loads_N": unintended_loads,
            "incidental_connector_pad_loads_N": incidental_loads,
            "connector_head_load_fractions": head_load_fractions,
            "grasp_reference_frame": "original_loaded_material_contacts_in_actual_pad_frames"
            if contact_reference
            else "selected_material_point_in_wrist_tcp_frame",
            "material_speed_m_s": float(np.linalg.norm(velocities[bodies, :3], axis=1).max()),
            "free": free,
            "pile_lift_m": max(0.0, pile_lift),
        }

    def _component_bodies(self, i, fragment):
        return fragment["body_ids"] + [self.runtime.views[i].plug_bodies[end] for end in fragment["plug_ends"]]

    def _contacts(self):
        a = self.runtime.asset
        count = int(a.contacts.rigid_contact_count.numpy()[0])
        first = a.contacts.rigid_contact_shape0.numpy()[:count]
        second = a.contacts.rigid_contact_shape1.numpy()[:count]
        return first, second, a.model.shape_body.numpy()

    def _free(self, index, fragment, cells, others, poses):
        r = self.runtime
        for constraint in r.record.data["task"].get("constraints", []):
            if (
                constraint.get("type") == "fixed_endpoint"
                and constraint["cable_id"] == fragment["cable_id"]
                and constraint["end"] in fragment["plug_ends"]
            ):
                return False
        a, b, shape_body = self._contacts()
        bodies = self._component_bodies(index, fragment)
        other_bodies = [c.body for c in others]
        for j in range(len(r.views)):
            if j != index:
                other_bodies.extend(r.views[j].plug_bodies)
        if np.any(
            (np.isin(shape_body[a], bodies) & np.isin(shape_body[b], other_bodies))
            | (np.isin(shape_body[b], bodies) & np.isin(shape_body[a], other_bodies))
        ):
            return False
        # Any fixture except the table/basket can tether the payload. Unknown
        # support semantics are conservatively rejected.
        fixture_shapes = [
            s
            for s, label in enumerate(r.asset.model.shape_label)
            if shape_body[s] < 0 and not label.startswith(("table", "basket"))
        ]
        if np.any(
            (np.isin(shape_body[a], bodies) & np.isin(b, fixture_shapes))
            | (np.isin(shape_body[b], bodies) & np.isin(a, fixture_shapes))
        ):
            return False
        if not others:
            return True
        gap = _segment_distances(cell_axes(cells, poses), cell_axes(others, poses))
        gap -= np.array([c.radius for c in cells])[:, None] + np.array([c.radius for c in others])[None, :]
        return bool(np.min(gap) > 0.005)

    def register_grasp(self, handle, measurement):
        self.grasps[handle] = np.asarray(measurement["relative_point_m"])
        if self.runtime.record.data.get("removal_installation"):
            bodies = [measurement["body_id"]]
            if handle.mode == "bare":
                _, _, cells = self._resolve(handle)
                bodies = [c.body for c in cells if abs((c.lo + c.hi) / 2 - handle.material_s_m) < 0.012]
            self.contact_grasps[handle] = contact_grasp_references(
                self.runtime.asset, self.runtime.robots.arms[handle.arm].pads, bodies
            )
            self.contact_grasp_uncertainty[handle] = 0.0

    def unregister_grasp(self, handle):
        self.grasps.pop(handle, None)
        getattr(self, "contact_grasps", {}).pop(handle, None)
        getattr(self, "contact_grasp_uncertainty", {}).pop(handle, None)

    def restore_contact_grasp_reference(self, poses, rows):
        """Recover missing observation history from the original confirmed grasp."""
        if poses.shape != self._poses.shape or not np.isfinite(poses).all() or not self.grasps:
            raise ValueError("INVALID_ORIGINAL_GRASP_REFERENCE_STATE")
        updates = []
        for handle, reference in self.grasps.items():
            if handle.mode != "connector" or handle in self.contact_grasps:
                raise ValueError("CONTACT_REFERENCE_REQUIRES_LEGACY_CONNECTOR_GRASP")
            arm = self.runtime.robots.arms[handle.arm]
            body = self.runtime.views[self._wire(handle)].plug_bodies[handle.end]
            point = poses[body, :3] + rotate(poses[body, 3:], handle.local_point_m)
            link = poses[arm.bodies[arm.link]]
            tcp = link[:3] + rotate(link[3:], arm.offset)
            local = rotate(inverse(multiply(link[3:], arm.rotation_offset)), point - tcp)
            error = float(np.linalg.norm(local - reference))
            if error > 0.0005:
                raise ValueError("SOURCE_DOES_NOT_MATCH_ORIGINAL_CONFIRMED_GRASP_REFERENCE")
            anchors = contact_grasp_references(self.runtime.asset, arm.pads, [body], poses=poses, rows=rows)
            if len(anchors) != len(arm.pads) or len(anchors) < 2:
                raise ValueError("SOURCE_HAS_NO_LOADED_OPPOSED_GRASP_REFERENCE")
            updates.append((handle, anchors, error))
        result = []
        for handle, anchors, error in updates:
            self.contact_grasps[handle] = anchors
            self.contact_grasp_uncertainty[handle] = error
            result.append(
                {"cable_id": handle.cable_id, "arm": handle.arm, "references": anchors, "uncertainty_m": error}
            )
        return result

    def descendants(self, handle):
        return self.runtime.fragments(self._wire(handle))

    def resolve_motion(self, goal):
        arm = int(goal["arm"])
        if arm not in range(len(self.runtime.robots.arms)):
            raise ValueError("UNKNOWN_ARM")
        if "arm_joint_target" in goal:
            if "joint_target" in goal or "target_pose" in goal:
                raise ValueError("AMBIGUOUS_MOTION_TARGET")
            target = np.asarray(goal["arm_joint_target"], dtype=float)
            a = self.runtime.robots.arms[arm]
            if (
                target.shape != (7,)
                or not np.isfinite(target).all()
                or np.any(target < a.model.joint_limit_lower.numpy()[:7])
                or np.any(target > a.model.joint_limit_upper.numpy()[:7])
            ):
                raise ValueError("INVALID_ARM_JOINT_TARGET")
            return {"arm_joint_target": target.tolist()}
        if "joint_target" in goal:
            target = np.asarray(goal["joint_target"], dtype=float)
            a = self.runtime.robots.arms[arm]
            if (
                target.shape != a.q.shape
                or not np.isfinite(target).all()
                or np.any(target < a.model.joint_limit_lower.numpy())
                or np.any(target > a.model.joint_limit_upper.numpy())
            ):
                raise ValueError("INVALID_JOINT_TARGET")
            return {"joint_target": target.tolist()}
        pose = np.asarray(goal["target_pose"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-4:
            raise ValueError("INVALID_POSE")
        frame = goal.get("frame", "world")
        if frame == "arm_base":
            ref = np.asarray(self.runtime.robots.arms[arm].raw.joint_X_p[0])
            pose = np.r_[ref[:3] + rotate(ref[3:], pose[:3]), multiply(ref[3:], pose[3:])]
        elif frame != "world":
            bench = self.runtime.bench
            if bench is None or frame not in bench.fixture_poses:
                raise ValueError("UNKNOWN_REFERENCE_FRAME")
            ref = bench.fixture_poses[frame]
            pose = np.r_[ref[:3] + rotate(ref[3:], pose[:3]), multiply(ref[3:], pose[3:])]
        return pose

    def reachable(self, index, pose, *, position_only=False):
        arm = self.runtime.robots.arms[index]
        original = arm.q.copy()
        try:
            q = arm.solve(pose, opening=original[-1] if arm.gripper else 0.035, iterations=100)
            actual = arm.tcp()
            reached = bool(
                np.isfinite(q).all()
                and np.linalg.norm(actual[:3] - pose[:3]) < 0.004
                and (position_only or abs(actual[3:] @ pose[3:]) > 0.998)
            )
            return reached
        finally:
            set_joints(arm, original)

    def routing_geometry(self, handle, fixture_id):
        """Resolve a peg and cable radius from the live routing installation."""
        from cable_sim._routing_geometry import fixture_wrap  # noqa: PLC0415

        index, fragment, _cells = self._resolve(handle)
        if self.runtime.bench is None:
            raise ValueError("ROUTING_BENCH_REQUIRED")
        fixtures = self.runtime.bench.layout.data["fixtures"]
        item = next((item for item in fixtures if item["id"] == fixture_id), None)
        if item is None:
            raise ValueError("UNKNOWN_FIXTURE")
        if item["type"] != "peg":
            raise ValueError("CYLINDRICAL_PEG_REQUIRED")
        if self.runtime.controllers[index].topology.cuts or len(self.runtime.fragments(index)) != 1:
            raise ValueError("INTACT_CABLE_REQUIRED")
        length = self.runtime.controllers[index].topology.length
        if abs(handle.material_s_m - (0 if handle.end == 0 else length)) > 1e-8:
            raise ValueError("CONNECTOR_MATERIAL_MISMATCH")
        radius, height = fixture_wrap(item)
        return {
            "center_m": self.runtime.bench.fixture_poses[fixture_id][:3].tolist(),
            "peg_radius_m": radius,
            "cable_radius_m": self.runtime.views[index].config.data["cable"]["radius_m"],
            "wrap_height_m": height,
            "component_id": fragment["fragment_id"],
        }

    def routing_preflight(self, handle, waypoints):
        """Preview each held TCP segment using a guard for this exact bench."""
        from ._routing import _preflight_poses  # noqa: PLC0415

        if getattr(self.guard, "routing_bench", None) is not self.runtime.bench:
            raise ValueError("ROUTING_COLLISION_GUARD_REQUIRED")
        arm = self.runtime.robots.arms[handle.arm]
        original = arm.q.copy()
        paths = self.servo.paths[handle.arm]
        segment = self.servo.joint_segments[handle.arm]
        height = self.servo.minimum_heights[handle.arm]
        try:
            for pose in _preflight_poses(arm.tcp(), waypoints):
                joints = self.servo.pose_configuration(
                    handle.arm, pose, opening=original[-1], continuous_tcp=True, prefer_nearby=True
                )
                if joints is None:
                    raise ValueError("ROUTE_IK_OR_COLLISION_BLOCKED")
                set_joints(arm, joints)
        finally:
            set_joints(arm, original)
            self.servo.paths[handle.arm] = paths
            self.servo.joint_segments[handle.arm] = segment
            self.servo.minimum_heights[handle.arm] = height

    def routing_feedback(self, handle, fixture_id, observation, direction, min_sweep):
        """Measure an intact ordered centerline near the peg at routing height."""
        geometry = self.routing_geometry(handle, fixture_id)
        index = self._wire(handle)
        segments = np.asarray(self.runtime.cell_segments(index))
        if handle.end == 0:
            segments = segments[::-1, ::-1]
        points = segments.reshape(-1, 3)
        gaps = np.linalg.norm(segments[:-1, 1] - segments[1:, 0], axis=1)
        continuous = bool(np.all(gaps < 0.002))
        rel = points - np.asarray(geometry["center_m"])
        radius = geometry["peg_radius_m"] + geometry["cable_radius_m"]
        radial = np.linalg.norm(rel[:, :2], axis=1)
        mask = (
            (radial >= radius - 0.002)
            & (radial < radius + 0.008)
            & (np.abs(rel[:, 2] - geometry["wrap_height_m"]) < 0.012)
        )
        bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        sign = 1 if direction == "counterclockwise" else -1
        sweep = 0.0
        for lo, hi in bounds.reshape(-1, 2):
            if hi - lo >= 3:
                angles = np.unwrap(np.arctan2(rel[lo:hi, 1], rel[lo:hi, 0]))
                sweep = max(sweep, sign * float(angles[-1] - angles[0]))
        return {
            "passed": continuous and sweep >= min_sweep,
            "continuous": continuous,
            "directed_sweep_rad": sweep,
            "required_sweep_rad": min_sweep,
            "cable_configuration": segments.tolist(),
        }

    def move(self, command, index, target, dt, **kwargs):
        return self._move_oracle(command, index, target, dt, **kwargs)

    def _move_oracle(
        self,
        command,
        index,
        target,
        dt,
        *,
        opening=None,
        speed=0.035,
        orientation_free=False,
        minimum_tcp_z=None,
        orientation_tolerance_rad=0.06,
        free_rotation_axis=None,
        posture_gain=0.0,
        rebase_to_measurement=False,
    ):
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("INVALID_SPEED")
        self.servo.dt = dt
        if opening is not None and opening > 0.02:
            command["finger_bias_N"][index] = 0.0
        arm = self.runtime.robots.arms[index]
        measured_q = arm.q.copy()
        previous_target = np.asarray(self.runtime.robots.commands[index]).copy()
        if rebase_to_measurement:
            previous_target = measured_q.copy()
            self.servo.velocity[index] = np.zeros(7)
            self._integral[index] = np.zeros(3)
        set_joints(arm, previous_target)
        joint_target = isinstance(target, dict)
        finger_error = None
        try:
            if joint_target:
                hold_gripper = "arm_joint_target" in target
                q = (
                    np.r_[target["arm_joint_target"], previous_target[7:]]
                    if hold_gripper
                    else np.asarray(target["joint_target"])
                )
                values = self.servo.joint_command(
                    index,
                    q,
                    opening=previous_target[7:] if hold_gripper and arm.gripper else opening,
                )
                error = float(np.max(np.abs(q[:7] - measured_q[:7])))
                finger_error = float(np.max(np.abs(q[7:] - measured_q[7:]))) if arm.gripper else 0.0
                angle = None
                profile = self.servo.joint_segments[index]
                profile_done = (
                    profile is not None
                    and profile["elapsed"] >= profile["duration"]
                    and np.max(np.abs(values[:7] - q[:7])) < 1e-5
                )
                arrived = profile_done and error < 0.01 and (hold_gripper or finger_error < 0.001)
            else:
                actual = np.asarray(self._observation["tcp"][index])
                error = float(np.linalg.norm(actual[:3] - target[:3]))
                angle = float(2 * np.arccos(np.clip(abs(actual[3:] @ target[3:]), 0, 1)))
                if free_rotation_axis is not None:
                    a = rotate(actual[3:], free_rotation_axis)
                    b = rotate(target[3:], free_rotation_axis)
                    angle = float(np.arccos(np.clip(a @ b, -1, 1)))
                if error < 0.01:
                    self._integral[index] = np.clip(
                        self._integral[index] + 0.5 * dt * (target[:3] - actual[:3]), -0.008, 0.008
                    )
                actuator_target = np.asarray(target).copy()
                actuator_target[:3] += self._integral[index]
                if minimum_tcp_z is not None:
                    actuator_target[2] = max(actuator_target[2], minimum_tcp_z)
                values = self.servo.command(
                    index,
                    actuator_target,
                    opening=opening,
                    cartesian_speed=speed,
                    posture_gain=posture_gain,
                    rotation_weight=0.0 if orientation_free else 0.08,
                    free_rotation_axis=free_rotation_axis,
                )
                arrived = error < 0.002 and (orientation_free or angle < orientation_tolerance_rad)
        finally:
            set_joints(arm, measured_q)
        command["joint_targets"][index] = values.tolist()
        return {
            "position_error_m": None if joint_target else error,
            "joint_error_rad": error if joint_target else None,
            "finger_error_m": finger_error,
            "orientation_error_rad": angle,
            "arrived": arrived,
            "blocked": self.servo.collision_stop is not None
            and np.linalg.norm(values[:7] - previous_target[:7]) < 1e-9,
            "collision": self.servo.collision_stop,
            "rebased_to_measurement": rebase_to_measurement,
        }

    def open_gripper(self, cmd, index, opening, dt):
        arm = self.runtime.robots.arms[index]
        if not arm.gripper:
            raise ValueError("ARM_HAS_NO_GRIPPER")
        values = np.asarray(cmd["joint_targets"][index]).copy()
        values[-2:] += np.clip(opening - values[-2:], -0.012 * dt, 0.012 * dt)
        cmd["joint_targets"][index] = values.tolist()
        cmd["finger_bias_N"][index] = 0.0

    def _scratch_servo(self):
        """Keep the selected IK backend in auxiliary path previews too."""
        planner = CartesianServo(self.runtime.robots.arms, self.guard, tool=self.runtime.tool)
        planner.ik_backend = self.servo.ik_backend
        planner._geometric_candidates = self.servo._geometric_candidates
        return planner

    def grasp_geometry(self, handle):
        """Resolve finite pad geometry before spending a reachability budget."""
        o = self.observe()
        m = self.measure(handle, o)
        point = np.asarray(m["point_m"])
        i = self._wire(handle)
        if handle.mode == "connector":
            pose = self._poses[self.runtime.views[i].plug_bodies[handle.end]]
            rotation = _hand_rotation(rotate(pose[3:], [0, 0, 1]))
            jaw = rotate(rotation, [0, 1, 0])
            region = self.connector_grasp_region(handle)
            half = (
                region[1]
                if region is not None
                else np.asarray(self.runtime.views[i].specs[handle.end]["dimensions_m"]["housing"]) / 2
            )
            width = float(np.abs(rotate(pose[3:], np.eye(3)) @ jaw) @ half)
        else:
            rotation = _hand_rotation(self.runtime.section(i, handle.material_s_m)[1])
            width = float(self.runtime.views[i].radius_at(np.array([handle.material_s_m]))[0])
        equivalent = multiply(rotation, [0, 0, 1, 0])
        if abs(equivalent @ np.asarray(o["tcp"][handle.arm])[3:]) > abs(
            rotation @ np.asarray(o["tcp"][handle.arm])[3:]
        ):
            rotation = equivalent
        if width + 0.004 > 0.04:
            raise ValueError("GRIPPER_WIDTH_LIMIT")
        target = np.r_[point, rotation]
        tcp_offset = np.zeros(3)
        if handle.mode == "connector" and region is not None:
            # Keep the stock pad's rear edge ahead of the raised RJ45 latch.
            # The material handle stays inside the hard head; only the robot
            # goal moves so 3.45 mm of the head overlaps the finite pad face.
            axial = rotate(pose[3:], [0, 0, 1])
            pad_half = float(np.abs(rotate(rotation, np.eye(3)) @ axial) @ np.array([0.00875, 0.0076, 0.00925]))
            tcp_axial = region[0][2] - region[1][2] - pad_half + 0.00345
            tcp_offset[2] = tcp_axial - handle.local_point_m[2]
            if not -0.0075 <= tcp_offset[2] <= 0:
                raise ValueError("RJ45_HEAD_POINT_TOO_FAR_FROM_PAD_CONTACT")
            target[:3] += rotate(pose[3:], tcp_offset)
        # The lower edge of the stock pad must clear the physical tabletop.
        minimum_z = self.runtime.record.data["generator_config"]["table_height_m"] + 0.010
        target[2] = max(target[2], minimum_z)
        return {
            "pose": target,
            "point_m": point,
            "open_m": min(0.035, width + 0.007),
            "closed_m": max(0.0005, width - 0.00025),
            "clearance_m": 0.035,
            "minimum_tcp_z": minimum_z,
            "tcp_offset_in_connector_m": tcp_offset.tolist(),
        }

    def grasp_plan(self, handle):
        plan = self.grasp_geometry(handle)
        target = plan["pose"]
        rotation = target[3:].copy()
        reached = self.reachable(handle.arm, target)
        if not reached and self.runtime.record.data.get("removal_installation"):
            # Check the elevated approach on a redundant branch, then solve
            # the short final descent. Testing the contact-height endpoint
            # with the empty-hand fixture guard would reject intended pickup
            # contact. The actual descent keeps its live collision checks.
            arm = self.runtime.robots.arms[handle.arm]
            original = arm.q.copy()
            self.last_grasp_reachability_checks = []
            try:
                for candidate in (rotation, multiply(rotation, [0, 0, 1, 0])):
                    set_joints(arm, original)
                    approach = np.r_[target[:3], candidate]
                    approach[2] += 0.035
                    planner = self._scratch_servo()
                    q = planner.pose_configuration(
                        handle.arm,
                        approach,
                        opening=plan["open_m"],
                        search_redundancy=True,
                        prefer_nearby=True,
                        path_search_seconds=1.0,
                    )
                    self.last_grasp_reachability_checks.append(planner.last_configuration_checks)
                    if q is not None:
                        set_joints(arm, q)
                        target[3:] = candidate
                        if self.reachable(handle.arm, target):
                            reached = True
                            break
            finally:
                set_joints(arm, original)
        if not reached:
            raise ValueError("GRASP_UNREACHABLE")
        return plan

    def grasp_capture(self, handle, observation):
        """Measure finite pad coverage before attempting physical closure.

        This is a closure precondition, not evidence of a grasp. The existing
        two-pad force and subsequent lift/slip checks still decide success.
        """
        m = self.measure(handle, observation)
        point = np.asarray(m["point_m"])
        tcp = np.asarray(observation["tcp"][handle.arm])
        i = self._wire(handle)
        if handle.mode == "connector":
            pose = self._poses[self.runtime.views[i].plug_bodies[handle.end]]
            width, height, length = self.runtime.views[i].specs[handle.end]["dimensions_m"]["housing"]
            region = self.connector_grasp_region(handle)
            center, half = (
                region if region is not None else (np.array([0, 0, -length / 2]), np.array([width, height, length]) / 2)
            )
            corners = center + np.array(
                [[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])]
            )
            vertical = pose[2] + rotate(pose[3:], corners)[:, 2]
            low, high = float(vertical.min()), float(vertical.max())
        else:
            radius = float(self.runtime.views[i].radius_at(np.array([handle.material_s_m]))[0])
            low, high = point[2] - radius, point[2] + radius
        half_z = float(np.abs(rotate(tcp[3:], np.eye(3))[:, 2]) @ np.array([0.00875, 0.0076, 0.00925]))
        overlap = max(0.0, min(high, tcp[2] + half_z) - max(low, tcp[2] - half_z))
        coverage = overlap / max(1e-9, min(high - low, 2 * half_z))
        relative = np.asarray(m["relative_point_m"])
        return {
            "vertical_capture_fraction": float(coverage),
            "ready_to_close": bool(
                coverage >= 0.5
                and abs(relative[0]) < 0.00675
                and abs(relative[1]) < 0.004
                and observation["arm_speed_m_s"][handle.arm] < 0.01
            ),
        }

    def grasp_clearance(self, handle, plan):
        """Reject a nonlocal strand inside either pad's closing sweep."""
        i, _fragment, _ = self._resolve(handle)
        pose = np.asarray(plan["pose"])
        half = np.array([0.00875, 0.0076 + (plan["open_m"] - plan["closed_m"]) / 2, 0.00925])
        center_y = 0.0076 + (plan["open_m"] + plan["closed_m"]) / 2
        obstructions = []
        for j, controller in enumerate(self.runtime.controllers):
            cells = [
                cell
                for cell in controller.topology.cells
                if handle.mode == "connector" or j != i or abs((cell.lo + cell.hi) / 2 - handle.material_s_m) > 0.012
            ]
            if not cells:
                continue
            segments = cell_axes(cells, self._poses)
            local = rotate(inverse(pose[3:]), segments.reshape(-1, 3) - pose[:3]).reshape(-1, 2, 3)
            radii = np.array([cell.radius for cell in cells])[:, None]
            for sign in (-1, 1):
                relative = local - np.array([0, sign * center_y, 0])
                # Segment/AABB slab intersection, expanded by rod radius.
                start, delta = relative[:, 0], relative[:, 1] - relative[:, 0]
                bounds = half + radii
                parallel = abs(delta) < 1e-12
                divisor = np.where(parallel, 1, delta)
                a, b = (-bounds - start) / divisor, (bounds - start) / divisor
                enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
                leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
                intersects = (np.maximum(enter, 0) <= np.minimum(leave, 1)) & ~np.any(
                    parallel & (abs(start) > bounds), axis=1
                )
                for index in np.flatnonzero(intersects):
                    cell = cells[index]
                    obstructions.append(
                        {
                            "cable_id": self.runtime.record.data["wires"][j]["id"],
                            "interval_m": [cell.lo, cell.hi],
                            "pad_side": sign,
                        }
                    )
        return {"clear": not obstructions, "nonlocal_strands": obstructions}

    def load(self, handle, direction, observation):
        # Same elastic reaction estimator as the physical ten-cable controller.
        m = self.measure(handle, observation)
        model, p = self.runtime.asset.model, self._poses.astype(float)
        body = m["body_id"]
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        enabled = model.joint_enabled.numpy() & model.vbd.cosserat_enabled.numpy()
        xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        stiffness = model.vbd.cosserat_linear_stiffness.numpy()
        reaction = np.zeros(3)
        for j in np.flatnonzero(((parents == body) | (children == body)) & enabled):
            a = p[parents[j]] if parents[j] >= 0 else np.array([0, 0, 0, 0, 0, 0, 1])
            b = p[children[j]]
            gap = b[:3] - a[:3] + rotate(b[3:], xc[j, :3]) - rotate(a[3:], xp[j, :3])
            rot = multiply(a[3:], xp[j, 3:])
            k = stiffness[j]
            force = rotate(rot, np.array([k[1], k[2], k[0]]) * rotate(inverse(rot), gap))
            reaction += force if parents[j] == body else -force
        direction = np.asarray(direction, dtype=float)
        return max(0.0, float(-reaction @ (direction / np.linalg.norm(direction))))

    def check_cut_permission(self, handle, site, rules=None):
        r = self.runtime
        task = r.record.data["task"]
        if rules is not None and any(
            rules.get(k, task.get(k)) != task.get(k)
            for k in ("cut_budget", "allowed_cut_intervals_fraction", "target_ids")
        ):
            raise ValueError("TASK_RULES_MISMATCH")
        if r.record.data["scene"] != "removal" or task["cut_budget"] <= 0:
            raise ValueError("CUT_FORBIDDEN_CORE")
        i = self._wire(handle)
        violations = r.monitor.cut_violations(handle.cable_id, site, r.controllers[i].topology.length)
        reasons = {
            "cut_budget_exceeded": "CUT_BUDGET_EXHAUSTED",
            "non_target_cut": "NON_TARGET_CUT_FORBIDDEN",
            "cut_outside_allowed_region": "CUT_OUTSIDE_ALLOWED_INTERVAL",
            "routing_material_cut": "CUT_FORBIDDEN_CORE",
        }
        if violations:
            raise ValueError(reasons[violations[0]])
        _, fragment, _ = self._resolve(handle)
        if not fragment["interval_m"][0] < site < fragment["interval_m"][1]:
            raise ValueError("CUT_NOT_ON_HELD_COMPONENT")

    def cut_site(self, handle, goal):
        i = self._wire(handle)
        cells = self.runtime.controllers[i].topology.cells
        if "material_s_m" in goal:
            site = float(goal["material_s_m"])
            if not any(abs(c.hi - site) < 1e-8 for c in cells[:-1]):
                raise ValueError("UNSUPPORTED_INTERIOR_CELL_CUT")
        else:
            lo, hi = goal["interval_m"]
            candidates = [c.hi for c in cells[:-1] if lo <= c.hi <= hi]
            if not candidates:
                raise ValueError("NO_CUT_CONNECTION_IN_INTERVAL")
            site = min(candidates, key=lambda s: abs(s - (lo + hi) / 2))
        self.check_cut_permission(handle, site, goal.get("task_rules"))
        if handle.mode == "bare" and abs(handle.material_s_m - site) < 1e-8:
            raise ValueError("CUT_AT_GRASP_COORDINATE")
        if handle.arm == 1:
            raise ValueError("CUTTER_ARM_HOLDS_PAYLOAD")
        return site

    def cut_pose(self, handle, site, *, approach=False):
        i = self._wire(handle)
        cells = self.runtime.controllers[i].topology.cells
        left = next(c for c in cells if abs(c.hi - site) < 1e-8)
        right = next(c for c in cells if abs(c.lo - site) < 1e-8)
        p = self.runtime.asset.state.body_q.numpy()
        a = p[left.body, :3] + rotate(p[left.body, 3:], [0, 0, left.length / 2])
        b = p[right.body, :3] + rotate(p[right.body, 3:], [0, 0, -right.length / 2])
        z = rotate(p[left.body, 3:], [0, 0, 1]) + rotate(p[right.body, 3:], [0, 0, 1])
        z /= np.linalg.norm(z)
        ref = np.array([0, 0, 1]) if abs(z[2]) < 0.9 else np.array([1, 0, 0])
        x = np.cross(ref, z)
        x /= np.linalg.norm(x)
        roll = getattr(self, "_cut_roll", 0.0)
        x = x * np.cos(roll) + np.cross(z, x) * np.sin(roll)
        import warp as wp  # noqa: PLC0415

        q = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
        feed = getattr(self, "_cut_feed", 0.065)
        return np.r_[(a + b) / 2 - (feed + (0.065 if approach else 0.0)) * x, q]

    def cut_preparation_speed(self, handle, site):
        """Maximum speed at the two material attachments of the cut section."""
        cells = self.runtime.controllers[self._wire(handle)].topology.cells
        model = self.runtime.asset.model
        com = model.body_com.numpy()
        speeds = []
        for edge, sign in (("hi", 1), ("lo", -1)):
            cell = next(c for c in cells if abs(getattr(c, edge) - site) < 1e-8)
            body = cell.body
            offset = rotate(self._poses[body, 3:], np.array([0, 0, sign * cell.length / 2]) - com[body])
            velocity = self._velocities[body, :3] + np.cross(self._velocities[body, 3:], offset)
            speeds.append(float(np.linalg.norm(velocity)))
        return max(speeds)

    def plan_cut(self, handle, site, roll_index, *, prior=None):
        original = self.runtime.robots.arms[1].q.copy()
        if prior is not None:
            if prior.get("cable_id") != handle.cable_id or abs(float(prior["material_s_m"]) - site) > 1e-8:
                raise ValueError("CUT_PLANNING_PRIOR_MATERIAL_MISMATCH")
            feed, roll = float(prior["blade_position_m"]), float(prior["roll_rad"])
            if (
                not np.isfinite([feed, roll]).all()
                or not self.runtime.tool.heel + 0.004 <= feed <= self.runtime.tool.tip - 0.004
            ):
                raise ValueError("INVALID_CUT_PLANNING_PRIOR")
            self._cut_feed, self._cut_roll = feed, roll
            depth, pair = self.material_probe.penetration(tool_pose=self.cut_pose(handle, site))
            self._cut_candidates = [(depth, 0.0, abs(feed - 0.065), feed, roll, pair)]
            self._cut_candidate_audit = {"geometry_samples": 1, "ik_candidate_budget": 1, "explicit_prior": prior}
        elif roll_index == 0:
            candidates = []
            current = self._observation["tcp"][1]
            feeds = (0.065, self.runtime.tool.tip - 0.008)
            rolls = 12
            for feed in feeds:
                self._cut_feed = float(feed)
                for roll in np.linspace(-np.pi, np.pi, rolls, endpoint=False):
                    self._cut_roll = float(roll)
                    pose = self.cut_pose(handle, site)
                    depth, pair = self.material_probe.penetration(tool_pose=pose)
                    candidates.append(
                        (depth, 1 - abs(pose[3:] @ current[3:]), abs(feed - 0.065), float(feed), float(roll), pair)
                    )
            self._cut_candidates = sorted(candidates, key=lambda item: item[:5])
            self._cut_candidate_audit = {
                "geometry_samples": len(candidates),
                "ik_candidate_budget": 24,
                "roll_samples": rolls,
                "blade_feeds_m": list(feeds),
            }
        depth, _, _, self._cut_feed, self._cut_roll, pair = self._cut_candidates[roll_index]
        approach = self.cut_pose(handle, site, approach=True)
        self.last_cut_plan = {
            "roll_rad": self._cut_roll,
            "blade_position_m": self._cut_feed,
            "predicted_soft_contact": {"depth_m": depth, "pair": pair},
            "approach_pose": approach.tolist(),
            "reachable": None,
            "configuration_checks": [],
            "candidate_search": getattr(self, "_cut_candidate_audit", None),
        }
        previous_guard = self.servo.material_guard
        if self.runtime.record.data.get("removal_installation"):
            self.servo.material_guard = self.material_probe
        try:
            q = self.servo.pose_configuration(
                1,
                approach,
                prefer_nearby=True,
                search_redundancy=bool(self.runtime.record.data.get("removal_installation")),
                minimum_joint_margin=0.1 if self.runtime.record.data.get("removal_installation") else 0.0,
                **(
                    {
                        "preferred_configuration": prior["approach_joint_configuration"],
                        **(
                            {
                                "preferred_path": prior["approach_joint_path"],
                                "retarget_path_endpoint": bool(prior.get("retarget_endpoint", False)),
                            }
                            if "approach_joint_path" in prior
                            else {}
                        ),
                    }
                    if prior
                    else {}
                ),
            )
        finally:
            self.servo.material_guard = previous_guard
        self.last_cut_plan["reachable"] = q is not None
        self.last_cut_plan["configuration_checks"] = [dict(item) for item in self.servo.last_configuration_checks]
        self.last_cut_plan["path_searches"] = [dict(item) for item in self.servo.last_path_searches]
        if q is None:
            self.last_cut_plan["planning_failure_category"] = (
                "path_search_timeout"
                if any(item.get("budget_exhausted") for item in self.servo.last_path_searches)
                else "no_verified_collision_free_approach"
            )
            return None
        if self.runtime.record.data.get("removal_installation"):
            self.last_cut_plan["nonlocal_material_sweep"] = self.cut_blade_material_sweep(handle, site)
        insertion = self.servo.insertion_clearance(1, q, self.cut_pose(handle, site), closing_angle=-0.22)
        self.last_cut_plan["insertion_check"] = insertion
        if insertion["clear"]:
            insertion["spline_clear"] = self.servo.insertion_spline(1, insertion["joint_waypoints"]) is not None
            insertion["clear"] = insertion["spline_clear"]
        path = [original.tolist(), *[p.tolist() for p in self.servo.paths[1]]]
        return (approach, q.tolist(), list(reversed(path))) if insertion["clear"] else None

    def move_cut_approach(self, command, target, dt):
        """Check the open cutter's live path against all material, including its own wire."""
        previous_guard = self.servo.material_guard
        if self.runtime.record.data.get("removal_installation"):
            self.servo.material_guard = self.material_probe
        try:
            return self.move(command, 1, target, dt, speed=0.02)
        finally:
            self.servo.material_guard = previous_guard

    def cut_blade_material_sweep(self, handle, site):
        """Preview closing blades against every cell except the two cut cells."""
        cells = self.runtime.controllers[self._wire(handle)].topology.cells
        local = tuple(c.body for c in cells if abs(c.lo - site) < 1e-8 or abs(c.hi - site) < 1e-8)
        if len(local) != 2:
            raise ValueError("CUT_CONNECTION_IDENTITY_MISMATCH")
        worst = (0.0, None, None)
        pose = self.cut_pose(handle, site)
        radius = float(self.runtime.views[self._wire(handle)].radius_at(np.array([site]))[0])
        feed = getattr(self, "_cut_feed", 0.065)
        contact_angle = float(2 * np.arcsin(min(1.0, (radius + 0.0002) / feed)))
        # The command commits on the first contact interval and then opens.
        stop_angle = max(-0.22, contact_angle - 0.7 / 60)
        for angle in np.linspace(0.8, stop_angle, 17):
            depth, pair = self.material_probe.penetration(
                tool_pose=pose,
                tool_angle=float(angle),
                ignored_material_bodies=local,
                moving_shapes=self.runtime.tool.blade_shapes,
            )
            if depth > worst[0]:
                worst = depth, pair, float(angle)
        return {
            "clear": worst[0] <= self.servo.clearance_limit,
            "max_penetration_m": worst[0],
            "pair": worst[1],
            "angle_rad": worst[2],
            "ignored_authorized_cut_cells": list(local),
            "samples": 17,
            "stop_angle_rad": stop_angle,
            "scope": "frozen_material_risk_estimate_not_a_dynamic_collision_verdict",
        }

    def prepare_cut_insertion(self, handle, site):
        preview = self.servo.insertion_clearance(
            1,
            self.runtime.robots.arms[1].q.copy(),
            self.cut_pose(handle, site),
            closing_angle=-0.22,
        )
        self.last_cut_insertion = preview
        if preview["clear"] and self.runtime.record.data.get("removal_installation"):
            preview["nonlocal_material_sweep"] = self.cut_blade_material_sweep(handle, site)
        plan = (
            self.servo.insertion_spline(1, preview["joint_waypoints"], cartesian_speed=0.02)
            if preview["clear"]
            else None
        )
        if preview["clear"]:
            self.last_cut_insertion["spline_check"] = self.servo.last_insertion_spline_check
        return plan

    def follow_cut_insertion(self, command, plan, dt):
        arm = self.runtime.robots.arms[1]
        original = arm.q.copy()
        self.servo.dt = dt
        try:
            set_joints(arm, self.runtime.robots.commands[1])
            q = self.servo.insertion_command(1, plan)
            command["joint_targets"][1] = q.tolist()
        finally:
            set_joints(arm, original)
        return {
            "blocked": self.servo.collision_stop is not None,
            "collision": self.servo.collision_stop,
            "plan_complete": plan["elapsed"] >= plan["duration"],
            "insertion_progress": plan["elapsed"] / plan["duration"],
        }

    def cut_witness(self, handle, site, o, *, dt=1 / 60):
        target, actual = self.cut_pose(handle, site), self.runtime.tool.mount_pose
        position = float(np.linalg.norm(target[:3] - actual[:3]))
        angle = float(2 * np.arccos(np.clip(abs(target[3:] @ actual[3:]), 0, 1)))
        radius = float(self.runtime.views[self._wire(handle)].radius_at(np.array([site]))[0])
        feed = getattr(self, "_cut_feed", 0.065)
        contact_angle = float(2 * np.arcsin(min(1.0, (radius + 0.0002) / feed)))
        next_angle = max(-0.22, o["blade_angle_rad"] - 0.7 * dt)
        # Match the existing commanded-cut controller: commit at the upcoming
        # interval's first blade contact, before pushing on an uncut joint.
        valid = position < 0.002 and angle < 0.035 and next_angle <= contact_angle
        return {
            "valid": bool(valid),
            "position_error_m": position,
            "orientation_error_rad": angle,
            "contact_angle_rad": contact_angle,
            "blade_position_m": feed,
            "next_angle_rad": next_angle,
            "trigger": "aligned_existing_connection_command",
        }

    def plan_tool_return(self, pose):
        q = self.servo.pose_configuration(1, pose, prefer_nearby=True)
        return q.tolist() if q is not None else None

    def connection_severed(self, handle, site):
        return any(abs(site - s) < 1e-8 for s in self.runtime.controllers[self._wire(handle)].topology.cuts)

    def cut_faces(self, handle, site):
        index = self._wire(handle)
        poses = self.runtime.asset.state.body_q.numpy()
        result = []
        for side, edge, sign in (("lower_material", "hi", 1), ("higher_material", "lo", -1)):
            cell = next(
                c for c in self.runtime.controllers[index].topology.cells if abs(getattr(c, edge) - site) < 1e-8
            )
            fragment = next(f for f in self.runtime.fragments(index) if cell.body in f["body_ids"])
            pose = poses[cell.body]
            point = pose[:3] + rotate(pose[3:], [0, 0, sign * cell.length / 2])
            result.append(
                {
                    "cable_id": handle.cable_id,
                    "material_s_m": site,
                    "side": side,
                    "component_id": fragment["fragment_id"],
                    "point_m": point.tolist(),
                }
            )
        return result

    def tool_clear(self, handle, o):
        i = self._wire(handle)
        a, b, sb = self._contacts()
        material = self.runtime.views[i].rod_bodies + self.runtime.views[i].plug_bodies
        tool = self.runtime.tool.bodies
        return not bool(
            np.any(
                (np.isin(sb[a], material) & np.isin(sb[b], tool)) | (np.isin(sb[b], material) & np.isin(sb[a], tool))
            )
        )

    def release_region(self, goal, *, before_open=False):
        key = "release_region_m" if before_open and "release_region_m" in goal else "region_m"
        region = np.asarray(goal.get(key, self.runtime.record.data["task"]["collection_bounds_m"]), dtype=float)
        if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] >= region[1]):
            raise ValueError("INVALID_RELEASE_REGION")
        return region

    def transport_targets(self, handle, goal, *, local_exit=None):
        self.last_transport_plan = []
        basket_route = "basket_id" in goal
        o = self.observe()
        start = np.asarray(o["tcp"][handle.arm])
        if "basket_id" in goal:
            if goal["basket_id"] != "collection" or self.basket is None:
                raise ValueError("UNSUPPORTED_GOAL:BASKET_ID")
            if any(key in goal for key in ("target_pose", "target_m", "waypoints")):
                raise ValueError("UNSUPPORTED_GOAL:AMBIGUOUS_BASKET_PATH")
            if local_exit is None and goal.get("orientation_mode") != "fixed":
                raise ValueError("UNSUPPORTED_GOAL:BASKET_REQUIRES_EXIT_GUIDANCE")
            _, fragment, _ = self._resolve(handle)
            lo, hi = fragment["interval_m"]
            reach = max(handle.material_s_m - lo, hi - handle.material_s_m)
            table_z = self.runtime.record.data["generator_config"]["table_height_m"]
            # Retain the successful controller's whole-payload clearance; a
            # short cut piece need not take the full uncut cable's lift.
            height = max(table_z + 0.30, max(table_z, self.basket.rim) + reach + 0.07)
            minimum_height = float(goal.get("minimum_transit_height_m", height))
            offset = np.asarray(goal.get("basket_offset_xy_m", [-0.065, 0]), dtype=float)
            if not np.isfinite(minimum_height) or offset.shape != (2,) or not np.isfinite(offset).all():
                raise ValueError("INVALID_BASKET_TRANSIT_GOAL")
            height = max(height, minimum_height)
            region = self.release_region(goal)
            drop_z = height if goal.get("release_mode", "inside") == "drop" else region[1, 2] - 0.07
            drop = np.r_[self.basket.center + offset, drop_z]
            if np.any(drop[:2] < region[0, :2] + 0.04) or np.any(drop[:2] > region[1, :2] - 0.04):
                raise ValueError("BASKET_DROP_TARGET_OUTSIDE_INTERIOR")
            if goal.get("short_component_joint_route") and hi - lo <= 0.15:
                return self._basket_joint_route(handle, start, height, drop)
            front_y = min(-0.40, start[1])
            poses = [
                np.r_[start[0], front_y, min(height, max(start[2], table_z + 0.15)), start[3:]],
                np.r_[start[0], front_y, height, start[3:]],
            ]
            if goal.get("release_mode", "inside") != "drop":
                poses.append(np.r_[drop[:2], height, start[3:]])
            goal = {**goal, "waypoints": [p.tolist() for p in poses], "target_pose": np.r_[drop, start[3:]].tolist()}
        if "target_pose" in goal:
            end = np.asarray(goal["target_pose"], dtype=float)
        else:
            region = self.release_region(goal)
            end = start.copy()
            end[:3] = goal.get("target_m", (region[0] + region[1]) / 2)
        targets = [np.asarray(p, dtype=float) for p in goal.get("waypoints", [])] + [end]
        for p in targets:
            if p.shape != (7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:]) - 1) > 1e-4:
                raise ValueError("INVALID_TRANSPORT_POSE")
        self.last_transport_plan = []
        if local_exit is None and not basket_route:
            if any(
                not self.reachable(handle.arm, p, position_only=goal.get("orientation_free", False)) for p in targets
            ):
                raise ValueError("TRANSPORT_UNREACHABLE")
            return targets
        # Preview the sequential held-hand route in scratch FK models. The
        # redundant elbow posture at one waypoint seeds the next waypoint.
        arm = self.runtime.robots.arms[handle.arm]
        original = arm.q.copy()
        planner = self._scratch_servo()
        try:
            set_joints(arm, self.runtime.robots.commands[handle.arm])
            for target in targets:
                reached = False
                for _frame in range(1800):
                    guide = target.copy()
                    if local_exit is not None:
                        guide[3:] = _downward_exit_orientation(arm.tcp()[3:], local_exit)
                    q = planner.command(
                        handle.arm,
                        guide,
                        cartesian_speed=goal.get("speed_m_s", 0.035),
                        posture_gain=0.2,
                        free_rotation_axis=local_exit,
                    )
                    if planner.collision_stop is not None and np.linalg.norm(q[:7] - arm.q[:7]) < 1e-9:
                        break
                    set_joints(arm, q)
                    if np.linalg.norm(arm.tcp()[:3] - target[:3]) < 0.002 and (
                        abs(arm.tcp()[3:] @ target[3:]) > 0.99955
                        if local_exit is None
                        else rotate(arm.tcp()[3:], local_exit)[2] < -0.98
                    ):
                        reached = True
                        break
                self.last_transport_plan.append(
                    {
                        "target_m": target[:3].tolist(),
                        "frames": _frame + 1,
                        "reached": reached,
                        "collision": planner.collision_stop,
                    }
                )
                if not reached:
                    raise ValueError("TRANSPORT_PATH_PREFLIGHT_FAILED")
        finally:
            set_joints(arm, original)
        return targets

    def _basket_joint_route(self, handle, start, height, drop):
        """Preview the existing joint planner for a compact free component."""
        arm = self.runtime.robots.arms[handle.arm]
        original = arm.q.copy()
        planner = self._scratch_servo()
        poses = [np.r_[start[:2], height, start[3:]], np.r_[drop[:2], height, start[3:]], np.r_[drop, start[3:]]]
        self.last_transport_plan = []
        targets = []
        try:
            set_joints(arm, self.runtime.robots.commands[handle.arm])
            for index, pose in enumerate(poses):
                start_q = arm.q.copy()
                minimum = max(0.85, start[2] - 0.005) if index == 0 else (1.05 if index == 1 else None)
                q = planner.pose_configuration(
                    handle.arm,
                    pose,
                    opening=float(self.runtime.robots.commands[handle.arm][-1]),
                    minimum_tcp_z=minimum,
                    search_redundancy=True,
                    prefer_nearby=True,
                    path_search_seconds=1.0,
                )
                self.last_transport_plan.append(
                    {
                        "target_m": pose[:3].tolist(),
                        "reached": q is not None,
                        "configuration_checks": planner.last_configuration_checks,
                        "minimum_tcp_z_m": minimum,
                    }
                )
                if q is None:
                    raise ValueError("BASKET_JOINT_ROUTE_UNAVAILABLE")
                path = planner.paths[handle.arm] or [q]
                targets.append(
                    {
                        "arm_joint_target": q[:7].tolist(),
                        "path": [p.tolist() for p in path],
                        "start_joint_q": start_q.tolist(),
                        "minimum_tcp_z_m": minimum,
                    }
                )
                set_joints(arm, q)
        finally:
            set_joints(arm, original)
        return targets

    @staticmethod
    def guide_payload(rotation, local_exit):
        return _downward_exit_orientation(rotation, local_exit)

    def payload_exit_local(self, handle):
        """Actual material tangent leaving a held endpoint, in the TCP frame."""
        if handle.mode != "connector":
            raise ValueError("UNSUPPORTED_GOAL:EXIT_GUIDANCE_REQUIRES_ENDPOINT")
        _, _, cells = self._resolve(handle)
        cell = cells[0 if handle.end == 0 else -1]
        direction = rotate(self._poses[cell.body, 3:], [0, 0, 1]) * (1 if handle.end == 0 else -1)
        return rotate(inverse(np.asarray(self._observation["tcp"][handle.arm])[3:]), direction)

    def inside(self, handle, region, o):
        i, fragment, cells = self._resolve(handle)
        if self.basket is not None and np.array_equal(region, self.runtime.record.data["task"]["collection_bounds_m"]):
            return collection_containment(self.runtime, self.basket, i, cells, poses=self._poses)["inside"]
        axes = cell_axes(cells, self._poses)
        radii = np.array([c.radius for c in cells])[:, None]
        if np.any(axes.min(1) - radii < region[0] - 0.002) or np.any(axes.max(1) + radii > region[1] + 0.002):
            return False
        shapes = [s for end in fragment["plug_ends"] for s in self.runtime.views[i].plug_shapes[end]]
        bounds = ConnectorBounds(self.runtime.asset.model, shapes).measure(self._poses) if shapes else {}
        for end in fragment["plug_ends"]:
            for shape in self.runtime.views[i].plug_shapes[end]:
                lower, upper = bounds[shape]
                if np.any(lower < region[0] - 0.002) or np.any(upper > region[1] + 0.002):
                    return False
        return True

    def drop_ready(self, handle, goal, o):
        """Check the whole material projection before a gravity drop into the basket."""
        region = self.release_region(goal)
        if self.basket is None or not np.array_equal(region, self.runtime.record.data["task"]["collection_bounds_m"]):
            raise ValueError("UNSUPPORTED_GOAL:DROP_REGION")
        i, fragment, cells = self._resolve(handle)
        axes = cell_axes(cells, self._poses)
        radii = np.array([cell.radius for cell in cells])[:, None]
        lower = (axes.min(1) - radii).min(0)
        upper = (axes.max(1) + radii).max(0)
        shapes = [shape for end in fragment["plug_ends"] for shape in self.runtime.views[i].plug_shapes[end]]
        if shapes:
            for lo, hi in ConnectorBounds(self.runtime.asset.model, shapes).measure(self._poses).values():
                lower, upper = np.minimum(lower, lo), np.maximum(upper, hi)
        margin = float(goal.get("drop_margin_m", 0.025))
        if not np.isfinite(margin) or margin < 0.005 or np.any(2 * margin >= region[1, :2] - region[0, :2]):
            raise ValueError("INVALID_DROP_MARGIN")
        projected = bool(np.all(lower[:2] >= region[0, :2] + margin) and np.all(upper[:2] <= region[1, :2] - margin))
        clearance = float(o["tcp"][handle.arm][2] - self.basket.rim)
        bodies = self._component_bodies(i, fragment)
        horizontal_speed = float(np.linalg.norm(self._velocities[bodies, :2], axis=1).max())
        return {
            "ready": projected and clearance >= 0.08 and lower[2] >= region[0, 2] - 0.002 and horizontal_speed < 0.08,
            "projected_inside": projected,
            "margin_m": margin,
            "tcp_height_above_rim_m": clearance,
            "maximum_horizontal_speed_m_s": horizontal_speed,
            "component_bounds_m": [lower.tolist(), upper.tolist()],
        }

    def supported(self, handle, o):
        i, fragment, _ = self._resolve(handle)
        bodies = self._component_bodies(i, fragment)
        a, b, sb = self._contacts()
        support = [
            s
            for s, label in enumerate(self.runtime.asset.model.shape_label)
            if sb[s] < 0 and label.startswith(("table", "basket"))
        ]
        contacts = self.runtime.asset.contacts
        normals = contacts.rigid_contact_normal.numpy()[: len(a)]
        multipliers = self.runtime.asset.solver.body_body_contact_lambda.numpy()[: len(a)]
        loaded = np.maximum(0, np.sum(normals * multipliers, axis=1)) > 0.001
        first_material = np.isin(sb[a], bodies)
        selected = loaded & ((first_material & np.isin(b, support)) | (np.isin(sb[b], bodies) & np.isin(a, support)))
        vertical = np.where(first_material, -multipliers[:, 2], multipliers[:, 2])
        force = float(np.maximum(0, vertical[selected]).sum())
        mass = float(self.runtime.asset.model.body_mass.numpy()[bodies].sum())
        gravity = abs(float(self.runtime.asset.model.gravity.numpy().reshape(-1, 3)[0, 2]))
        weight = mass * gravity
        self.last_support_feedback = {
            "cable_id": handle.cable_id,
            "interval_m": fragment["interval_m"],
            "vertical_support_N": force,
            "component_weight_N": weight,
            "minimum_fraction": 0.5,
            "supported": bool(np.any(selected) and force >= 0.5 * weight),
        }
        return self.last_support_feedback["supported"]

    def apply(self, command, dt):
        """Apply once per interval; reject cuts again at the mutation boundary."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("INVALID_CONTROL_DT")
        if self._applied_time == self.time:
            raise RuntimeError("DUPLICATE_CONTROL_INTERVAL")
        r = self.runtime
        values = [np.asarray(q, dtype=float) for q in command["joint_targets"]]
        if len(values) != len(r.robots.arms):
            raise ValueError("INCOMPLETE_ROBOT_COMMAND")
        for arm, q in zip(r.robots.arms, values, strict=True):
            if q.shape != arm.q.shape or not np.isfinite(q).all():
                raise ValueError("INVALID_ROBOT_COMMAND")
        biases = np.asarray(command.get("finger_bias_N", r.robots.finger_bias), dtype=float)
        if (
            biases.shape != (len(r.robots.arms),)
            or not np.isfinite(biases).all()
            or np.any(biases < 0)
            or np.any(biases > 15)
        ):
            raise ValueError("INVALID_FINGER_BIAS")
        angle = command.get("blade_angle_rad")
        if r.tool is not None and (angle is None or not np.isfinite(angle) or not -0.22 <= angle <= 0.8):
            raise ValueError("INVALID_BLADE_COMMAND")
        cut = None
        if command.get("cut_request"):
            request = command["cut_request"]
            handle = GraspHandle(**request["handle"])
            site = request["material_s_m"]
            if not self.connection_severed(handle, site):
                self.check_cut_permission(handle, site, request.get("rules"))
                if (
                    not self.measure(handle, self._observation)["grasp_valid"]
                    or not self.cut_witness(handle, site, self._observation, dt=dt)["valid"]
                ):
                    raise ValueError("INVALID_LIVE_CUT_WITNESS")
                cut = self._wire(handle), site
        self._applied_time = self.time
        self._applied_dt = dt
        r.robots.commands = [q.copy() for q in values]
        r.robots.target_array.assign(np.concatenate(values))
        r.robots.set_finger_bias(biases)
        if cut is not None:
            r.cut_connection(*cut)
            r.asset.solver.rigid_body_block_dim = 32
            r.robots.bind(r.asset.model)
            r._drive_graphs.clear()
            r._frame_graphs.clear()
            r._drive_warmed = False
        self.desired_angle = angle

    def advance(self, dt):
        """Advance only the runner-owned physics clock, after command application."""
        if self._applied_time != self.time or dt != self._applied_dt:
            raise RuntimeError("CONTROL_INTERVAL_NOT_APPLIED")
        r = self.runtime
        angle = (
            r.tool.angle + float(np.clip(self.desired_angle - r.tool.angle, -0.7 * dt, 0.7 * dt)) if r.tool else None
        )
        r.advance_control(dt, angle)
        self._step_count += 1
        self._observation = None
