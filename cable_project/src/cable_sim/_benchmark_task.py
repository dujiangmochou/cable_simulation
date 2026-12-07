# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental C2 task gates and a thin adapter over existing episode actions.

This module owns task accounting, never robot planning or cable constraints.
State observations are privileged simulation measurements. RGB(-D) acquisition
remains the existing viewer/sensor adapter's responsibility.
"""

import copy

import numpy as np

from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._episode_geometry import _segment_distances
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim._routing_geometry import rod_channel_span
from cable_sim.episodes import EpisodeRecord


def _material_bodies(runtime, indices):
    return [body for i in indices for body in runtime.views[i].rod_bodies + runtime.views[i].plug_bodies]


def _surface_bounds(runtime, index):
    """Include rod cross sections and all configured connector collision proxies."""
    from cable_sim._connector_shapes import proxy_samples  # noqa: PLC0415

    segments = runtime.cell_segments(index)
    radii = np.array([cell.radius for cell in runtime.controllers[index].topology.cells])
    # A bounding capsule is conservative for the runtime's cylindrical cells.
    lower = (segments.min(axis=1) - radii[:, None]).min(axis=0)
    upper = (segments.max(axis=1) + radii[:, None]).max(axis=0)
    view = runtime.views[index]
    poses = runtime.asset.state.body_q.numpy()
    for end, body in enumerate(view.plug_bodies):
        for shape in view.specs[end]["collision"]:
            points, support = proxy_samples(shape)
            world = poses[body, :3] + rotate(poses[body, 3:], points)
            lower = np.minimum(lower, (world - support[:, None]).min(axis=0))
            upper = np.maximum(upper, (world + support[:, None]).max(axis=0))
    return lower, upper


def _contact_measurements(runtime, indices, clip_ids):
    """Read solved normal forces [N] on target material, never a force proxy.

    VBD body_body_contact_lambda stores forces (not impulses). Contact indices
    and multipliers are read together immediately after the physical solve.
    Absence of a solved contact is reported as a measured zero load.
    """
    a = runtime.asset
    count = int(a.contacts.rigid_contact_count.numpy()[0])
    first = a.contacts.rigid_contact_shape0.numpy()[:count]
    second = a.contacts.rigid_contact_shape1.numpy()[:count]
    if count > len(first):
        raise RuntimeError("CONTACT_BUFFER_OVERFLOW")
    shape_body = a.model.shape_body.numpy()
    bodies = _material_bodies(runtime, indices)
    target0, target1 = np.isin(shape_body[first], bodies), np.isin(shape_body[second], bodies)
    robot_bodies = []
    if runtime.robots:
        robot_bodies = [b for arm in runtime.robots.arms for b in arm.bodies]
    if runtime.tool:
        robot_bodies.extend(runtime.tool.bodies)
    supported = bool(
        np.any(
            (target0 & np.isin(shape_body[second], robot_bodies)) | (target1 & np.isin(shape_body[first], robot_bodies))
        )
    )
    normals = a.contacts.rigid_contact_normal.numpy()[:count]
    multiplier = a.solver.body_body_contact_lambda.numpy()[:count]
    loads = np.maximum(0, np.sum(normals * multiplier, axis=1))
    if not np.isfinite(loads).all():
        raise RuntimeError("NONFINITE_CONTACT_FORCE")
    clips = {}
    for identity in clip_ids:
        shapes = [s for name, s in runtime.bench.shapes.items() if name == identity or name.startswith(identity + "/")]
        mask = (target0 & np.isin(second, shapes)) | (target1 & np.isin(first, shapes))
        clips[identity] = float(loads[mask].sum())
    held_ids, held_coordinates = [], {}
    if runtime.robots:
        for i, wire in enumerate(runtime.record.data["wires"]):
            material = _material_bodies(runtime, [i])
            for arm in runtime.robots.arms:
                pad_loads = []
                for pad in arm.pads if arm.gripper else ():
                    mask = ((first == pad) & np.isin(shape_body[second], material)) | (
                        (second == pad) & np.isin(shape_body[first], material)
                    )
                    pad_loads.append(float(loads[mask].sum()))
                if len(pad_loads) >= 2 and min(pad_loads) > 0.03:
                    held_ids.append(wire["id"])
                    material_s = []
                    for cell in runtime.controllers[i].topology.cells:
                        pair = ((shape_body[first] == cell.body) & np.isin(second, arm.pads)) | (
                            (shape_body[second] == cell.body) & np.isin(first, arm.pads)
                        )
                        if loads[pair].sum() > 0.03:
                            material_s.append((cell.lo + cell.hi) / 2)
                    if material_s:
                        held_coordinates[wire["id"]] = float(np.mean(material_s))
    return clips, supported, held_ids, held_coordinates


class BenchmarkTaskMonitor:
    """Check ordered Core stages separately from persistent final conditions."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.task = runtime.record.data["task"]
        self.config = self.task["benchmark"]
        self.scene = runtime.record.data["scene"]
        self.indices = [
            i for i, wire in enumerate(runtime.record.data["wires"]) if wire["id"] in self.task["target_ids"]
        ]
        self.stages = (
            ("grasp", "route", "regrasp", "clip", "release")
            if self.scene == "routing"
            else ("select", "grasp", "separate", "extract", "place")
        )
        self.completed = []
        self.events = []
        self.failures = []
        self.selected = None
        self.first_grasp_s = None
        self.regrasp_pending = False
        self.started = runtime.time
        self.last_time = runtime.time
        self.hold_started = None
        self.hold = 0.0
        self.peak_clip_load = 0.0
        self.result = {"success": False, "stage": self.stages[0], "completed": []}

    def action(self, action):
        """Record selection and material regrasp intent; geometry still gates stages."""
        if action["action"] == "select":
            self.selected = action["cable_id"]
            if self.selected not in self.task["target_ids"]:
                self.failures.append("wrong_target_selected")
        if action["action"] == "grasp":
            wire = self.runtime.record.data["wires"][action["wire_index"]]["id"]
            if wire not in self.task["target_ids"]:
                self.failures.append("wrong_cable_grasped")
            elif self.first_grasp_s is None:
                self.first_grasp_s = action["s_m"]
            elif (
                "route" in self.completed
                and abs(action["s_m"] - self.first_grasp_s) >= self.config["regrasp_min_distance_m"]
            ):
                self.regrasp_pending = True

    def _complete(self, stage, condition):
        if (
            condition
            and stage not in self.completed
            and tuple(self.completed) == self.stages[: self.stages.index(stage)]
        ):
            self.completed.append(stage)
            self.events.append({"stage": stage, "time_s": self.runtime.time})

    def update(self):
        """Measure once per physical time; duplicate reads cannot accumulate hold."""
        r = self.runtime
        now = r.time
        if now <= self.last_time:
            return self.result
        elapsed, self.last_time = now - self.last_time, now
        poses, velocity = r.asset.state.body_q.numpy(), r.asset.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            self.failures.append("simulation_nonfinite")
            self.result = {
                "success": False,
                "failure": True,
                "failures": sorted(set(self.failures)),
                "stage": "simulation_error",
                "completed": list(self.completed),
            }
            return self.result
        r.monitor.update(r, 0.0)
        geometry = copy.deepcopy(r.monitor.result)
        self.failures.extend(geometry["failures"])
        clip_ids = [c["fixture_id"] for c in self.task.get("constraints", []) if c.get("force_aware")]
        loads, robot_support, held_ids, held_coordinates = _contact_measurements(r, self.indices, clip_ids)
        holding = r.holding
        if holding is not None:
            point, _ = r.section(holding[0], holding[1])
            if np.linalg.norm(point - holding[2]) <= self.config.get("grasp_tracking_tolerance_m", 0.05):
                identity = r.record.data["wires"][holding[0]]["id"]
                held_ids.append(identity)
                held_coordinates[identity] = holding[1]
        if set(held_ids) - set(self.task["target_ids"]):
            self.failures.append("wrong_cable_grasped")
        held = bool(set(held_ids) & set(self.task["target_ids"]))
        if held:
            coordinates = [s for identity, s in held_coordinates.items() if identity in self.task["target_ids"]]
            if coordinates:
                material_s = coordinates[0]
                if self.first_grasp_s is None:
                    self.first_grasp_s = material_s
                if (
                    "route" in self.completed
                    and abs(material_s - self.first_grasp_s) >= self.config["regrasp_min_distance_m"]
                ):
                    self.regrasp_pending = True
        external_support = holding is not None or r._placement_target is not None or r._placement_force is not None
        grippers_open = not r.robots or all(
            not arm.gripper or arm.q[-1] > self.config["release_opening_m"] for arm in r.robots.arms
        )
        released = not robot_support and not external_support and grippers_open
        active = _material_bodies(r, self.indices)
        max_speed = float(np.linalg.norm(velocity[active, :3], axis=1).max())
        quiet = max_speed <= self.config["hold_max_speed_m_s"]
        if (poses[active, 2] < self.config["minimum_material_height_m"]).any():
            self.failures.append("target_fell_out_of_workcell")
        details = {
            "geometry": geometry,
            "released": bool(released),
            "max_speed_m_s": max_speed,
            "clip_loads_N": loads,
            "force_source": "VBD solved contact normal forces [N]",
        }
        if self.scene == "routing":
            visits = {v["fixture_id"]: v["passed"] for v in geometry["fixture_visits"]}
            pegs = [c["fixture_id"] for c in self.task["constraints"] if c["kind"] == "wrap"]
            routed = bool(pegs) and all(visits.get(name, False) for name in pegs)
            spans = {}
            for constraint in self.task["constraints"]:
                if constraint["fixture_id"] not in clip_ids:
                    continue
                pose = np.asarray(constraint["pose_m_xyzw"])
                segments = r.cell_segments(self.indices[0])
                local = rotate(inverse(pose[3:]), segments.reshape(-1, 3) - pose[:3]).reshape(-1, 2, 3)
                delta = local[:, 1] - local[:, 0]
                lengths = np.linalg.norm(delta, axis=1)
                span = rod_channel_span(
                    local.mean(axis=1),
                    delta / lengths[:, None],
                    lengths,
                    half_span=self.config.get("clip_half_span_m", 0.005),
                    half_width=self.config.get("clip_half_width_m", 0.0012),
                    z_range=tuple(self.config.get("clip_center_height_range_m", [0.003, 0.0165])),
                )
                if span is not None:
                    cells = r.controllers[self.indices[0]].topology.cells
                    coordinates = []
                    for edge, point in zip(
                        span["material_segment_indices"], span["boundary_points_local_m"], strict=True
                    ):
                        cell = cells[edge // 2]
                        if edge % 2:
                            coordinates.append(cell.hi)
                        else:
                            a, b = local[edge // 2]
                            fraction = float(np.dot(np.asarray(point) - a, b - a) / np.dot(b - a, b - a))
                            coordinates.append(cell.lo + fraction * cell.length)
                    span["material_s_m"] = float(np.mean(coordinates))
                spans[constraint["fixture_id"]] = span
            clipped = bool(clip_ids) and all(spans.get(name) is not None for name in clip_ids)
            peg_coordinates = [
                v["material_s_m"] for v in geometry["fixture_visits"] if v["fixture_id"] in pegs and v["passed"]
            ]
            clipped = (
                clipped
                and bool(peg_coordinates)
                and all(spans[name]["material_s_m"] > max(peg_coordinates) for name in clip_ids)
            )
            load = max(loads.values(), default=0.0)
            self.peak_clip_load = max(self.peak_clip_load, load)
            if load > self.config["clip_force_limit_N"]:
                self.failures.append("clip_force_limit_exceeded")
            self._complete("grasp", held)
            self._complete("route", routed and held)
            self._complete("regrasp", self.regrasp_pending and held and routed)
            self._complete("clip", clipped and routed and load >= self.config["clip_min_load_N"])
            self._complete("release", released and routed and clipped)
            endpoints = not self.config.get("require_endpoint_regions", False) or (
                geometry["goal_reached"] and geometry["start_retained"]
            )
            final = routed and clipped and endpoints and released and quiet
            details.update(
                correct_route=bool(routed),
                clip_seated=bool(clipped),
                clip_straight_spans=spans,
                peak_clip_load_N=self.peak_clip_load,
            )
        else:
            # Complete collision bounds (including plugs), rather than gripper
            # distance or the displacement of one exposed endpoint.
            others = [i for i in range(len(r.views)) if i not in self.indices]
            bounds = [_surface_bounds(r, i) for i in others]
            clutter_lo, clutter_hi = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
            clearance = float("inf")
            extracted = True
            for i in self.indices:
                lo, hi = _surface_bounds(r, i)
                separated_box = bool(
                    np.any(
                        (hi + self.config["separation_clearance_m"] < clutter_lo)
                        | (lo - self.config["separation_clearance_m"] > clutter_hi)
                    )
                )
                extracted &= separated_box
                for j in others:
                    sa, sb = r.cell_segments(i), r.cell_segments(j)
                    ra = np.array([c.radius for c in r.controllers[i].topology.cells])
                    rb = np.array([c.radius for c in r.controllers[j].topology.cells])
                    clearance = min(clearance, float((_segment_distances(sa, sb) - ra[:, None] - rb[None]).min()))
            separated = clearance >= self.config["separation_clearance_m"]
            self._complete("select", self.selected in self.task["target_ids"])
            self._complete("grasp", held)
            self._complete("separate", separated and held)
            self._complete("extract", extracted and separated)
            placed = bool(geometry["fragments"]) and all(f["collected"] for f in geometry["fragments"])
            self._complete("place", placed and released)
            final = extracted and separated and placed and released and quiet
            details.update(
                separated=bool(separated),
                extracted=bool(extracted),
                all_material_placed=bool(placed),
                minimum_rod_clearance_m=clearance,
            )
        # A sparse observation stream cannot establish continuous retention.
        if elapsed > 1 / self.config["control_hz"] + 1e-7:
            self.hold_started = None
        valid = final and len(self.completed) == len(self.stages) and not self.failures
        if valid:
            if self.hold_started is None:
                self.hold_started = now
            self.hold = now - self.hold_started
        else:
            self.hold_started, self.hold = None, 0.0
        success = bool(valid and self.hold >= self.task["hold_seconds"] - 1e-8)
        timeout = now - self.started >= self.config["timeout_s"] - 1e-8 and not success
        self.result = {
            **details,
            "success": success,
            "failure": bool(self.failures),
            "failures": sorted(set(self.failures)),
            "timeout": bool(timeout),
            "hold_seconds": self.hold,
            "completed": list(self.completed),
            "stage": "success" if success else next((s for s in self.stages if s not in self.completed), "verify"),
            "time_s": now,
        }
        return self.result


class BenchmarkTaskEnvironment:
    """Experimental runtime adapter using metres, radians and world XYZ.

    Material ``grasp``/``release`` reuse the existing bounded mouse-force
    reference, explicitly distinct from robot skills. ``robot_joints`` reuses
    EpisodeRobots joint commands [rad; final two coordinates m]. Each step
    executes one configured control period; physics keeps its own substeps.
    """

    def __init__(self, runtime, *, initial_state):
        if "benchmark" not in runtime.record.data["task"]:
            raise ValueError("BENCHMARK_TASK_CONFIG_REQUIRED")
        self.runtime = runtime
        self.initial_state = initial_state
        self.initial_record = copy.deepcopy(runtime.record.data)
        self.monitor = BenchmarkTaskMonitor(runtime)
        self.ended = False

    def reset(self):
        """Rebuild the original topology, all material histories and robot state."""
        device = str(self.runtime.asset.model.device)
        self.runtime = EpisodeRuntime(
            EpisodeRecord(self.initial_record), device=device, initial_state=self.initial_state
        )
        self.monitor = BenchmarkTaskMonitor(self.runtime)
        self.ended = False
        return self.observe(), {"initialization_status": self.runtime.record.data["validation"]["status"]}

    def observe(self, *, privileged=False):
        """Separate task/proprioception from simulator-only material truth."""
        r = self.runtime
        result = {
            "time_s": r.time,
            "task": copy.deepcopy(r.record.data["task"]),
            "robot": r.robots.snapshot() if r.robots else None,
            "camera": copy.deepcopy(r.record.data["camera"]),
            "rgbd": None,
        }
        if privileged:
            result["privileged"] = {
                "body_q_m_xyzw": r.asset.state.body_q.numpy(),
                "body_qd_m_s_rad_s": r.asset.state.body_qd.numpy(),
                "fragments": [r.fragments(i) for i in range(len(r.views))],
                "task_measurements": copy.deepcopy(self.monitor.result),
            }
        return result

    def step(self, action):
        """Return observation, progress reward, terminated, truncated, info."""
        if self.ended:
            raise RuntimeError("RESET_REQUIRED_AFTER_TERMINATION")
        r, c = self.runtime, self.monitor.config
        kind = action.get("action")
        if kind not in ("wait", "select", "grasp", "release", "robot_joints"):
            raise ValueError("UNKNOWN_BENCHMARK_ACTION")
        if kind == "select" and action.get("cable_id") not in {w["id"] for w in r.record.data["wires"]}:
            raise ValueError("UNKNOWN_CABLE_ID")
        if kind == "grasp":
            index, s = action["wire_index"], action["s_m"]
            target = np.asarray(action["target_m"], dtype=float)
            if (
                type(index) is not int
                or not 0 <= index < len(r.views)
                or not np.isfinite(s)
                or not 0 <= s <= r.controllers[index].topology.length
            ):
                raise ValueError("INVALID_MATERIAL_GRASP")
            workspace = np.asarray(c["action_bounds_m"])
            if (
                target.shape != (3,)
                or not np.isfinite(target).all()
                or np.any(target < workspace[0])
                or np.any(target > workspace[1])
            ):
                raise ValueError("GRASP_TARGET_OUT_OF_WORKSPACE")
            r.grasp(index, s, target)
        elif kind == "release":
            r.holding = None
            r.actions.append({"time_s": r.time - r.control_start_time, "action": "release"})
        elif kind == "robot_joints":
            if r.robots is None:
                raise ValueError("ROBOTS_REQUIRED")
            targets = action["joint_targets"]
            if len(targets) != len(r.robots.arms):
                raise ValueError("INVALID_ROBOT_TARGET_COUNT")
            for arm, target in zip(r.robots.arms, targets, strict=True):
                q = np.asarray(target, dtype=float)
                if (
                    q.shape != arm.q.shape
                    or not np.isfinite(q).all()
                    or np.any(q < arm.model.joint_limit_lower.numpy())
                    or np.any(q > arm.model.joint_limit_upper.numpy())
                ):
                    raise ValueError("ROBOT_JOINT_LIMIT")
            r.robots.commands = [np.asarray(q, dtype=float).copy() for q in targets]
        self.monitor.action(action)
        progress = len(self.monitor.completed)
        r.advance(1 / c["control_hz"], monitor=False)
        result = self.monitor.update()
        terminated = result["success"] or result["failure"]
        truncated = result.get("timeout", False) and not terminated
        self.ended = terminated or truncated
        reward = (
            float(len(self.monitor.completed) - progress)
            + (c["success_reward"] if result["success"] else 0)
            - (c["failure_penalty"] if result["failure"] else 0)
        )
        return self.observe(), reward, bool(terminated), bool(truncated), copy.deepcopy(result)
