# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded robot workspace screening without advancing episode physics."""

import numpy as np

import newton
from cable_sim._data_cable_geometry import rotate


def _target_groups(runtime, spacing, approach_height):
    """Yield required point groups; one alternative per group must be reachable."""
    data = runtime.record.data
    grippers = [i for i, arm in enumerate(runtime.robots.arms) if arm.gripper]
    for index, wire in enumerate(data["wires"]):
        if wire["id"] not in data["task"]["target_ids"]:
            continue
        segments = runtime.cell_segments(index)
        centers = segments.mean(axis=1)
        candidates = np.vstack((segments[0, 0], centers[:: max(1, len(centers) // 8)], segments[-1, 1]))
        candidates[:, 2] += approach_height
        yield {"stage": "initial_approach", "cable_id": wire["id"]}, candidates, grippers
    if data["scene"] == "routing":
        path = np.asarray(data["task"]["target_polyline_m"])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        s = np.linspace(0, arc[-1], max(2, int(np.ceil(arc[-1] / spacing)) + 1))
        points = np.column_stack([np.interp(s, arc, path[:, k]) for k in range(3)])
        points[:, 2] += approach_height
        for index, point in enumerate(points):
            yield {"stage": "routing_approach", "sample": index}, point[None], grippers
    else:
        lo, hi = np.asarray(data["task"]["collection_bounds_m"])
        points = np.array(
            [
                [x, y, z]
                for x in np.linspace(lo[0], hi[0], 3)[1:]
                for y in np.linspace(lo[1], hi[1], 5)[1:-1]
                for z in (lo[2] + 0.06, (lo[2] + hi[2]) / 2)
            ]
        )
        yield {"stage": "collection"}, points, grippers


class _RobotProbe:
    """Query existing arm IK and isolated cross-arm/environment collision data."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.baseline = runtime.asset.state.body_q.numpy().copy()
        self.state = runtime.asset.model.state()
        self.pipeline = newton.CollisionPipeline(runtime.asset.model, contact_matching="disabled")
        self.contacts = self.pipeline.contacts()
        self.shape_body = runtime.asset.model.shape_body.numpy()
        self.material = np.concatenate([v.rod_bodies + v.plug_bodies for v in runtime.views])

    def penetration(self, index):
        robots = self.runtime.robots
        arm = robots.arms[index]
        poses = self.baseline.copy()
        poses[arm.bodies] = arm._poses
        owned = list(arm.bodies)
        if robots.wrist_cutter and index == 1:
            robots.tool.command(mount_pose=arm.tcp())
            poses[robots.tool.bodies] = robots.tool.poses()
            owned += list(robots.tool.bodies)
        self.state.body_q.assign(poses)
        self.pipeline.collide(self.state, self.contacts)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        shape0 = self.contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:count]
        if count > len(shape0):
            raise RuntimeError("Workspace contact buffer overflow; screen cannot be evaluated.")
        body0, body1 = self.shape_body[shape0], self.shape_body[shape1]
        # Fixed bases and their mounting interfaces do not move in these previews.
        moving = owned[1:]
        first = np.isin(body0, moving) & ~np.isin(body1, owned)
        second = np.isin(body1, moving) & ~np.isin(body0, owned)
        keep = (first | second) & ~np.isin(body0, self.material) & ~np.isin(body1, self.material)
        if not keep.any():
            return 0.0
        points = []
        for name, bodies in (("rigid_contact_point0", body0), ("rigid_contact_point1", body1)):
            p = getattr(self.contacts, name).numpy()[:count].copy()
            dynamic = bodies >= 0
            p[dynamic] = poses[bodies[dynamic], :3] + rotate(poses[bodies[dynamic], 3:], p[dynamic])
            points.append(p)
        normals = self.contacts.rigid_contact_normal.numpy()[:count]
        gap = np.sum((points[1] - points[0]) * normals, axis=1)
        gap -= self.contacts.rigid_contact_margin0.numpy()[:count]
        gap -= self.contacts.rigid_contact_margin1.numpy()[:count]
        return max(0.0, float(-gap[keep].min()))

    def pose(self, index, point):
        robots = self.runtime.robots
        arm = robots.arms[index]
        start = arm.q.copy()
        orientations = [arm.tcp()[3:].copy(), np.array([1, 0, 0, 0])]
        settings = robots.settings
        position_limit = settings.get("max_ik_position_error_m", 0.005)
        collision_limit = settings.get("cross_arm_penetration_limit_m", 0.001)
        best = {"arm": index, "passed": False, "reason": "ik_residual"}
        try:
            for orientation in orientations:
                arm.ik_q.assign(start[None])
                q = arm.solve(np.r_[point, orientation], iterations=160)
                actual = arm.tcp()
                error = float(np.linalg.norm(actual[:3] - point))
                angle = float(2 * np.arccos(np.clip(abs(actual[3:] @ orientation), 0, 1)))
                best = {
                    "arm": index,
                    "passed": False,
                    "position_error_m": error if np.isfinite(error) else None,
                    "rotation_error_rad": angle if np.isfinite(angle) else None,
                    "reason": "ik_residual",
                }
                lower = arm.model.joint_limit_lower.numpy()
                upper = arm.model.joint_limit_upper.numpy()
                if not np.isfinite(q).all() or not np.isfinite(actual).all() or error > position_limit or angle > 0.1:
                    continue
                if np.any(q < lower - 1e-5) or np.any(q > upper + 1e-5):
                    best["reason"] = "joint_limits"
                    continue
                depth = 0.0
                steps = max(2, int(np.ceil(np.max(np.abs(q - start)) / 0.15)) + 1)
                for fraction in np.linspace(0, 1, steps):
                    arm.fk(start + fraction * (q - start))
                    depth = max(depth, self.penetration(index))
                    if depth > collision_limit:
                        break
                best.update(
                    max_path_penetration_m=depth,
                    passed=depth <= collision_limit,
                    reason="passed" if depth <= collision_limit else "path_collision",
                )
                if best["passed"]:
                    return best
        finally:
            arm.q = start
            arm.ik_q.assign(start[None])
            arm.fk(start)
        return best


def check_workspace(runtime, *, spacing_m=0.04, approach_height_m=0.06):
    """Screen sampled approach/collection points and restore robot commands and IK targets.

    Passing this bounded screen does not establish a connected manipulation
    plan. Cable motion, grasp stability, threading, cutting and task completion
    require a separate execution evaluation. Failure is limited to the tested
    poses, orientations and straight joint interpolations.
    """
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Workspace sample spacing must be positive and finite [m].")
    if not np.isfinite(approach_height_m) or approach_height_m < 0:
        raise ValueError("Workspace approach height must be nonnegative and finite [m].")
    if runtime.robots is None:
        return {"status": "not_run", "reason": "robots_disabled"}
    robots = runtime.robots
    for key, default, positive in (
        ("max_ik_position_error_m", 0.005, True),
        ("cross_arm_penetration_limit_m", 0.001, False),
    ):
        value = robots.settings.get(key, default)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"Invalid workspace tolerance: {key}.")
    saved = robots.snapshot()
    targets = [
        (arm.position.target_positions.numpy().copy(), arm.rotation.target_rotations.numpy().copy())
        for arm in robots.arms
    ]
    rows = []
    try:
        probe = _RobotProbe(runtime)
        for label, points, indices in _target_groups(runtime, spacing_m, approach_height_m):
            trials, passed = [], False
            for point in points:
                for index in indices:
                    result = probe.pose(index, point)
                    trials.append({"point_m": point.tolist(), **result})
                    if result["passed"]:
                        passed = True
                        break
                if passed:
                    break
            rows.append({**label, "passed": passed, "trials": trials})
    finally:
        robots.restore(saved)
        for arm, (position, rotation) in zip(robots.arms, targets, strict=True):
            arm.position.target_positions.assign(position)
            arm.rotation.target_rotations.assign(rotation)
    return {
        "status": "passed_screen" if rows and all(r["passed"] for r in rows) else "failed_screen",
        "spacing_m": spacing_m,
        "approach_height_m": approach_height_m,
        "limits": {
            "ik_position_error_m": robots.settings.get("max_ik_position_error_m", 0.005),
            "ik_rotation_error_rad": 0.1,
            "path_penetration_m": robots.settings.get("cross_arm_penetration_limit_m", 0.001),
            "joint_sample_step_rad": 0.15,
        },
        "groups": rows,
        "scope": "Sampled TCP poses and current-to-pose joint interpolations against cross-arm/environment geometry. "
        "Uses model collision filters; cable contact, self-collision planning and a connected task plan are not evaluated.",
        "task_execution": "not_run",
    }
