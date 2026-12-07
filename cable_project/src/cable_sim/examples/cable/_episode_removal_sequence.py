# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reuse the existing extract/cut controller with resolved episode materials."""

from types import SimpleNamespace

import numpy as np

from cable_sim.examples.cable.example_dual_franka_tangled_cut import Example as PresetExtraction


class EpisodeRemovalSequence(PresetExtraction):
    """Reference attempts use real contacts and never rearrange endpoints.

    The inherited controller grasps the original plugs. It is a bounded
    extract/cut/deposit attempt, not a general fragment-regrasp planner.
    The episode monitor independently decides whether all material is removed.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        robots = runtime.robots
        if robots is None or not robots.wrist_cutter:
            raise ValueError("Extract/cut sequence requires the original grasp/scissor Frankas.")
        self.left, self.right = robots.arms
        self.tool, self.arm_clearance = runtime.tool, robots.clearance
        self.scene = {"rig": robots.spec["rig"]}
        self.table_z = robots.table_z
        self.home_joints = robots.home[1].copy()
        self.ready_joints = np.asarray(self.scene["rig"]["scissor_ready_joints_rad"])
        self.right.fk(self.ready_joints)
        self.ready = self.right.tcp().copy()
        self.right.fk(self.right.q)
        self.park = np.asarray(self.scene["rig"]["scissor_park_pose"])
        self.frame_dt, self.motion_time = 1 / 60, 0.0
        self.ik_iterations, self.parameter_model = 24, None
        self.cycles, self.history = [], []
        self.manual_finger = self.manual_blade = None
        self.failure, self.playing, self.finished = None, True, False
        self.attempted = False
        self.target_indices = [
            i
            for i, wire in enumerate(runtime.record.data["wires"])
            if wire["id"] in runtime.record.data["task"]["target_ids"]
        ]
        self.target_cursor = 0
        self.args = SimpleNamespace(
            no_grasp=False,
            no_cut=False,
            closed_finger=None,
            lift_height=0.22,
            resistance_threshold=0.4,
            cycles=2,
            cut_spacing=0.175,
        )
        self._activate_target()
        runtime.holding = None

    def _activate_target(self):
        self.wire_index = self.target_indices[self.target_cursor]
        self.asset = self.runtime.views[self.wire_index]
        self.cutting = self.runtime.controllers[self.wire_index]
        length = self.cutting.topology.length
        self.wires = [{"length_m": length}]
        self.args.cycles = min(2, self.runtime.record.data["task"]["cut_budget"] - len(self.runtime.events))
        intervals = self.runtime.record.data["task"]["allowed_cut_intervals_fraction"]
        self.args.cut_spacing = max(0.175, (min(lo for lo, _ in intervals) + 0.01) * length)
        self.cycle, self.cycle_start, self.phase_delay = 0, self.motion_time, 0.0
        self._begin_cycle()
        self._record_contacts()

    def _begin_cycle(self):
        super()._begin_cycle()
        lower, upper = np.asarray(self.runtime.record.data["task"]["collection_bounds_m"])
        self.deposit = (lower + upper) / 2
        self.deposit[2] = lower[2] + 0.13
        if self.closed_finger > 0.04:
            self.failure, self.playing = "Selected plug exceeds the stock gripper opening.", False
        fraction = self.args.cut_s / self.cutting.topology.length
        if not any(
            lo <= fraction <= hi for lo, hi in self.runtime.record.data["task"]["allowed_cut_intervals_fraction"]
        ):
            self.failure, self.playing = "Reference cut position lies outside the allowed intervals.", False

    def _record_contacts(self):
        contacts = self.runtime.asset.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        a = contacts.rigid_contact_shape0.numpy()[:count]
        b = contacts.rigid_contact_shape1.numpy()[:count]
        shapes = self.asset.plug_shapes[self.grasp_end_index]
        touches = [
            bool(np.any(((a == pad) & np.isin(b, shapes)) | ((b == pad) & np.isin(a, shapes))))
            for pad in self.left.pads
        ]
        self.history.append(
            {
                "grasp_pad_contacts": sum(touches),
                "grasp_error_m": self._grasp_error(self._grasp_point()),
            }
        )
        self.history = self.history[-2:]

    def plan_frame(self):
        """Produce robot joint commands; EpisodeRuntime performs every physics step."""
        if not self.playing:
            return
        self.attempted = True
        self._record_contacts()
        u = self._cycle_time()
        if u >= self.cycle_seconds:
            if len(self.cutting.events) <= self.cycle_events_start:
                self.failure, self.playing = "Reference attempt ended without the required cut.", False
                return
            if self.cycle + 1 < self.args.cycles:
                self.cycle += 1
                self._begin_cycle()
            elif (
                self.target_cursor + 1 < len(self.target_indices)
                and len(self.runtime.events) < self.runtime.record.data["task"]["cut_budget"]
            ):
                self.target_cursor += 1
                self._activate_target()
            else:
                self.playing, self.finished = False, True
                return
            u = self._cycle_time()
        if u >= self.grasp_end and not self.grasp_confirmed:
            row = self.history[-1]
            self.grasp_confirmed = row["grasp_pad_contacts"] == 2 and row["grasp_error_m"] < 0.012
            if not self.grasp_confirmed:
                self.failure, self.playing = "No stable two-pad grasp at the sampled endpoint; sequence paused.", False
                return
            self.failure = None
        if self.extract_end - 0.1 <= u <= self.aim_end:
            point = self._grasp_point()
            tension, remaining = self._resistance()
            held = self.history[-1]["grasp_pad_contacts"] == 2 and self._grasp_error(point) < 0.025
            if (
                point[2] >= self.initial_grasp_height + 0.6 * self.args.lift_height
                and held
                and tension >= self.args.resistance_threshold
                and remaining >= 0.35
            ):
                if self.blocked_since is None:
                    self.blocked_since = self.motion_time
                if self.motion_time - self.blocked_since >= 0.25 and self.cut_pose is None:
                    self.cut_pose = self._aim_cut()
            elif self.cut_pose is None:
                self.blocked_since = None
        if not self.playing:
            return
        if (
            self.cut_pose is not None
            and self.aim_start <= u <= self.cut_end
            and len(self.cutting.events) == self.cycle_events_start
        ):
            from cable_sim._data_cable_geometry import rotate  # noqa: PLC0415

            point, _ = self._section(self.args.cut_s)
            self.cut_pose[:3] = point - 0.065 * rotate(self.cut_pose[3:], [1, 0, 0])
        if self.cut_pose is not None and u >= self.aim_end and not self.cut_closing:
            self.phase_delay += self.frame_dt
        previous = [a.q.copy() for a in self.runtime.robots.arms]
        target = self._commands(self.motion_time + self.frame_dt)
        try:
            left, right = self._solve_arm_goals(*target[:3])
            residual = float(np.linalg.norm(self.left.tcp()[:3] - target[0][:3]))
            if (
                not np.isfinite(left).all()
                or not np.isfinite(right).all()
                or not np.isfinite(residual)
                or residual > 0.015
            ):
                self.failure, self.playing = f"Sampled endpoint/path is unreachable ({residual:.4f} m residual).", False
            if self.playing:
                self.runtime.robots.commands = [left.copy(), right.copy()]
                self.desired_angle = target[3]
                # Hold the task clock while bounded robot motion catches up.
                if max(np.max(np.abs(q - p)) for q, p in zip((left, right), previous, strict=True)) < 0.06:
                    self.motion_time += self.frame_dt
        finally:
            for arm, q in zip(self.runtime.robots.arms, previous, strict=True):
                arm.q = q
                arm.ik_q.assign(q[None])
                arm.fk(q)

    def report(self):
        return {
            "controller": "existing_dual_franka_extract_cut",
            "playing": self.playing,
            "attempted": self.attempted,
            "finished_attempt": self.finished,
            "failure": self.failure,
            "motion_time_s": self.motion_time,
            "phase": self._phase(),
            "cycles": self.cycles,
            "success": self.runtime.monitor.result["success"],
        }
