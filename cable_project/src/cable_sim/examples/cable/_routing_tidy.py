# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sequential friction grasps to lay the free cable upstream of Y1."""

import numpy as np

from cable_sim._data_cable_geometry import inverse, rotate, slerp
from cable_sim.examples.cable._routing_task import _hand_rotation, _smooth


class UpstreamTidy:
    """Move robot targets only; all cable motion comes from solved contact."""

    kind = "physical_upstream_tidying"

    def __init__(self, experiment, source_row):
        self.e = experiment
        span = source_row["routing"]["Y1"]["straight_slot_crossings"]
        self.upstream_index = min(span["material_segment_indices"]) // 2
        self.indices = [4, self.upstream_index - 19]
        self.helper_index = self.indices[0]
        if self.indices[1] <= self.indices[0] + 12:
            raise ValueError("Insufficient free material upstream of Y1 for two sequential grasps")
        self.options = experiment.config.get("upstream_tidy", {})
        self.mid = np.array([0.04, 0.075, experiment.bench.top + 0.025])
        self.free = self.mid.copy()
        self.free[0] -= (self.indices[1] - self.indices[0]) * np.mean(experiment.asset.lengths) - 0.030
        self.sequence = [
            ("main_approach", 5.0),
            ("main_descend", 3.0),
            ("main_close", 2.0),
            ("main_lift", 2.0),
            ("main_transfer", 5.0),
            ("main_lower", 3.0),
            ("main_open", 1.5),
            ("main_withdraw", 3.0),
            ("main_park", 4.0),
            ("helper_approach", 5.0),
            ("helper_descend", 3.0),
            ("helper_close", 2.0),
            ("helper_lift", 2.0),
            ("helper_pull", 6.0),
            ("helper_sweep", 4.0),
            ("helper_lower", 4.0),
            ("helper_open", 1.5),
            ("helper_withdraw", 3.0),
            ("helper_park", 4.0),
            ("hold", 3.0),
        ]
        self.phase = 0
        self.state = "tidy_main_approach"
        self.age = 0.0
        self.entered = self.last_progress = experiment.time
        self.starts = None
        self.openings = np.full(2, 0.035)
        self.closed = np.array([experiment.config["helper_finger_target_m"], experiment.config["main_finger_target_m"]])
        self.grasped = [False, False]
        self.relative = [None, None]
        self.pick = [None, None]
        self.transport_rotation = [None, None]
        self.integral = np.zeros((2, 3))
        self.load_compensation = np.zeros((2, 3))
        self.tracking = []
        self.streak = self.lost_route = self.overload = self.lost_grasp = 0
        self.completed = False
        self.focus_position = np.array([0.02, 0.025, experiment.bench.top + 0.006])
        self.home = [experiment.arms.tcp(i, experiment.asset.state) for i in range(2)]
        self.initial_metrics = self.metrics()

    @property
    def main_grasped(self):
        return self.grasped[1]

    @property
    def helper_grasped(self):
        return self.grasped[0]

    def _wire(self, i, poses):
        return poses[self.e.asset.rod_bodies[self.indices[i]], :3]

    def _pick(self, i, poses):
        body = poses[self.e.asset.rod_bodies[self.indices[i]]]
        q = _hand_rotation(rotate(body[3:], [0, 0, 1]))
        point = body[:3] - rotate(q, [0, 0, 0.008])
        point[2] = max(point[2], self.e.bench.top + 0.0107)
        self.pick[i] = np.r_[point, q]
        choices = [_hand_rotation([1, 0, 0]), _hand_rotation([-1, 0, 0])]
        self.transport_rotation[i] = max(choices, key=lambda value: abs(float(value @ q)))

    def _wire_goal(self, i, point):
        q = self.transport_rotation[i]
        return np.r_[np.asarray(point) - rotate(q, self.relative[i]), q]

    def _enter(self, poses):
        e = self.e
        name, self.duration = self.sequence[self.phase]
        self.state = "tidy_" + name
        self.starts = [e.arms.tcp(i, e.asset.state, poses) for i in range(2)]
        self.goals = [p.copy() for p in self.starts]
        self.begin_openings = self.openings.copy()
        self.end_openings = self.openings.copy()
        self.integral[:] = 0
        if name == "hold":
            return
        i = 1 if name.startswith("main_") else 0
        action = name.split("_", 1)[1]
        if action in ("approach", "descend"):
            self._pick(i, poses)
            self.goals[i] = self.pick[i].copy()
            if action == "approach":
                self.goals[i][2] += 0.070
            self.end_openings[i] = 0.035
        elif action == "close":
            q = self.pick[i][3:]
            point = self._wire(i, poses) - rotate(q, [0, 0, 0.008])
            point[2] = max(point[2], e.bench.top + 0.0107)
            self.goals[i] = np.r_[point, q]
            self.end_openings[i] = self.closed[i]
        elif action == "lift":
            self.goals[i][2] += 0.025
        elif action == "transfer":
            self.goals[i] = self._wire_goal(i, self.mid)
        elif action == "pull":
            point = self.free.copy()
            point[1] = -0.040
            self.goals[i] = self._wire_goal(i, point)
        elif action == "sweep":
            self.goals[i] = self._wire_goal(i, self.free)
        elif action == "lower":
            point = (self.mid if i else self.free).copy()
            point[2] = e.bench.top + 0.004
            self.goals[i] = self._wire_goal(i, point)
        elif action == "open":
            self.grasped[i] = False
            self.end_openings[i] = 0.035
        elif action == "withdraw":
            self.goals[i][2] += 0.130
        elif action == "park":
            self.goals[i] = self.home[i].copy()

    def command(self):
        e = self.e
        poses = e.asset.state.body_q.numpy()
        if self.starts is None:
            self._enter(poses)
        name = self.sequence[self.phase][0]
        u = _smooth(self.age / self.duration)
        goals = [
            np.r_[a[:3] * (1 - u) + b[:3] * u, slerp(a[3:], b[3:], u)]
            for a, b in zip(self.starts, self.goals, strict=True)
        ]
        self.openings = self.begin_openings * (1 - u) + self.end_openings * u
        e.arms.cartesian_forces.zero_()
        e.arms.main_finger_bias_command.assign([e.config.get("main_finger_closing_bias_N", 0.0)])
        desired = np.zeros((2, 3))
        if e.history:
            row = e.history[-1]
            route_ok = all(row["routing"][key]["retained"] for key in ("Y1", "Y2"))
            route_ok &= row["socket"]["mechanical"]["loaded_mechanical_engagement"]
            self.lost_route = 0 if route_ok else self.lost_route + 1
            if self.lost_route >= 15:
                raise RuntimeError("Tidying disturbed an existing route or socket engagement")
            forces = np.asarray(row["gripper_material_force_N"])
            loaded = max((np.linalg.norm(forces[i]) for i in range(2) if self.grasped[i]), default=0.0)
            self.overload = self.overload + 1 if loaded > 6.0 else 0
            if self.overload >= 15:
                raise RuntimeError("Tidying exceeded the 6 N net cable-load bound")
            for i in range(2):
                if self.grasped[i]:
                    desired[i] = 0.8 * forces[i]
                    desired[i] *= min(1.0, 15.0 / max(np.linalg.norm(desired[i]), 1e-12))
        self.load_compensation = 0.8 * self.load_compensation + 0.2 * desired
        e.arms.load_compensation.assign(self.load_compensation)
        self.tracking, errors = [], []
        ready = True
        for i, goal in enumerate(goals):
            actual = e.arms.tcp(i, e.asset.state, poses)
            offset = goal[:3] - actual[:3]
            angle = 2 * np.arccos(np.clip(abs(float(actual[3:] @ goal[3:])), 0, 1))
            self.tracking.append(
                {
                    "position_error_m": float(np.linalg.norm(offset)),
                    "rotation_error_rad": float(angle),
                    "nominal_tcp_goal": goal.tolist(),
                }
            )
            self.integral[i] = np.clip(self.integral[i] + offset / 60, -0.015, 0.015)
            correction = np.clip(0.5 * offset + self.integral[i], -0.010, 0.010)
            correction[2] = max(0.0, correction[2])
            goal[:3] += correction
            errors.append(e.arms.command(i, goal, float(self.openings[i]), uniform_rate=True))
            precise = name.endswith(("descend", "close")) and name.startswith(("main_", "helper_"))
            active = 1 if name.startswith("main_") else 0
            tolerance = 0.002 if precise and i == active else 0.008
            ready &= np.linalg.norm(offset) < tolerance and angle < 0.12
        self.focus_position = self._wire(1 if name.startswith("main_") else 0, poses).copy()
        self.age += 1 / 60 if ready else 0
        if ready:
            self.last_progress = e.time
        if self.age >= self.duration:
            passed = True
            if name.endswith("close"):
                i = 1 if name.startswith("main_") else 0
                k = self.indices[i]
                passed = min(e.pad_loads(e.asset.rod_bodies[max(0, k - 1) : k + 2])[i]) > 3.0
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= 5:
                if name.endswith("close"):
                    self.grasped[i] = True
                    hand = e.arms.tcp(i, e.asset.state, poses)
                    self.relative[i] = rotate(inverse(hand[3:]), self._wire(i, poses) - hand[:3])
                if self.phase == len(self.sequence) - 1:
                    self.completed = True
                    e.trajectory_time = 56.1
                else:
                    self.phase += 1
                    self.state = "tidy_" + self.sequence[self.phase][0]
                    self.age = 0.0
                    self.entered = self.last_progress = e.time
                    self.starts = None
                    self.streak = 0
        if e.time - self.last_progress > 18 or e.time - self.entered > self.duration + 25:
            raise RuntimeError(f"Physical tidying stalled during {name}")
        e.task_clock = e.time
        return self.state + ": physical contact and friction", errors

    def metrics(self):
        poses = self.e.asset.state.body_q.numpy()
        centers = poses[self.e.asset.rod_bodies, :3]
        prefix = centers[: self.upstream_index + 1]
        plug = poses[self.e.asset.plug_bodies[0], :3]
        a, b = prefix[:-5, :2], prefix[1:-4, :2]
        c, d = centers[self.upstream_index + 4 : -1, :2], centers[self.upstream_index + 5 :, :2]
        r, s = (b - a)[:, None], (d - c)[None]
        w = c[None] - a[:, None]
        denominator = r[:, :, 0] * s[:, :, 1] - r[:, :, 1] * s[:, :, 0]
        valid = np.abs(denominator) > 1e-12
        safe = np.where(valid, denominator, 1.0)
        t = (w[:, :, 0] * s[:, :, 1] - w[:, :, 1] * s[:, :, 0]) / safe
        u = (w[:, :, 0] * r[:, :, 1] - w[:, :, 1] * r[:, :, 0]) / safe
        crossings = int(np.count_nonzero(valid & (t > 0) & (t < 1) & (u > 0) & (u < 1)))
        return {
            "free_plug_position_m": plug.tolist(),
            "prefix_min_y_m": float(prefix[:, 1].min()),
            "prefix_upper_band_fraction": float(np.mean((prefix[:, 1] > -0.060) & (prefix[:, 1] < 0.108))),
            "prefix_route_planar_crossings": crossings,
        }

    def final_checks(self):
        m = self.metrics()
        p = m["free_plug_position_m"]
        return {
            "upstream_tidying_completed": self.completed,
            "upstream_free_end_in_upper_left": -0.295 < p[0] < -0.200 and p[1] > 0.015,
            "upstream_cable_in_upper_band": m["prefix_upper_band_fraction"] >= 0.95,
            "upstream_no_crossing_with_routed_cable": m["prefix_route_planar_crossings"] == 0,
        }

    def observation(self):
        return {
            "state": self.state,
            "state_clock_s": self.age,
            "main_grasped": self.main_grasped,
            "helper_grasped": self.helper_grasped,
            "helper_material_index": self.helper_index,
            "main_material_index": self.indices[1],
            "tracking": self.tracking,
            "arm_load_compensation_N": self.load_compensation.tolist(),
            "metrics": self.metrics(),
        }
