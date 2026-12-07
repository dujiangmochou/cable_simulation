# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Connect the existing routing and extract/cut Frankas to episode physics."""

import copy

import numpy as np

from cable_sim.examples.cable._franka_clearance import ArmClearance
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._routing_arms import RoutingArms
from cable_sim.examples.cable._tangled_workcell import Workcell


class EpisodeRobots:
    """Prescribed FK with real finger contacts and a wrist-mounted cutter.

    The robot assets and mounting conventions come from the existing demos.
    Joint dynamics and a general robot task planner are not introduced here.
    """

    def __init__(self, record, bench, tool):
        self.spec = record.data["robots"]
        self.settings = record.data["generator_config"].get("robots", {})
        self.table_z = record.data["generator_config"]["table_height_m"]
        self.tool, self.selected, self.message = tool, 0, ""
        self.routing, self.workcell, self.clearance = None, None, None
        if self.spec["kind"] == "routing":
            self.routing = RoutingArms(bench, self.spec["arms"])
            self.arms = self.routing.arms
            self.home = self.routing.home
            self.commands = self.routing.commands
        else:
            rig = copy.deepcopy(self.spec["rig"])
            rig["table_color_rgb"] = record.data["environment"]["table_color"]
            self.workcell = Workcell(
                self.table_z,
                rig=rig,
                table_bounds_m=self.spec["table_bounds_m"],
                table_roughness=record.data["environment"]["table_roughness"],
            )
            self.arms = [
                FrankaFixture(
                    base=rig[name]["base_m"],
                    base_rotation=rig[name]["rotation_xyzw"],
                    initial_joints=rig[name].get("initial_joints_rad"),
                    gripper=index == 0,
                    label=name,
                    device="cpu",
                )
                for index, name in enumerate(("grasp_arm", "scissor_arm"))
            ]
            left, right = self.arms
            initial_pose = rig["grasp_arm"].get("initial_tcp_pose_m_xyzw")
            if initial_pose is None:
                left.solve([-0.28, -0.22, self.table_z + 0.00925, 1, 0, 0, 0], iterations=200)
                left.solve([-0.28, -0.22, self.table_z + 0.11925, 1, 0, 0, 0], iterations=160)
            else:
                left.solve(initial_pose, iterations=320)
                if np.linalg.norm(left.tcp()[:3] - initial_pose[:3]) > 0.004:
                    raise ValueError("INITIAL_GRASP_ARM_POSE_UNREACHABLE")
            right.solve(rig["scissor_park_pose"], iterations=160)
            self.home = [a.q.copy() for a in self.arms]
            self.commands = [q.copy() for q in self.home]
            self.tool.command(mount_pose=right.tcp())
            self.clearance = ArmClearance(left, right)
        self.goals = [arm.tcp().copy() for arm in self.arms]

    def build(self, builder, cfg):
        if self.routing:
            self.routing.build(builder, cfg)
        else:
            for arm in self.arms:
                arm.build(builder, cfg)

    @property
    def wrist_cutter(self):
        return self.spec["kind"] == "removal"

    def command_pose(self, index, pose, *, opening=None):
        """Check IK before accepting a goal, retaining the current robot poses."""
        if not 0 <= index < len(self.arms):
            raise ValueError("Unknown robot arm index.")
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-4:
            raise ValueError("Robot pose requires finite xyz and a unit xyzw quaternion.")
        if pose[2] < self.table_z + 0.008:
            raise ValueError("Robot TCP goal must remain above the table.")
        arm = self.arms[index]
        opening = (self.commands[index][-1] if arm.gripper else 0.035) if opening is None else float(opening)
        if not np.isfinite(opening) or not 0 <= opening <= 0.04:
            raise ValueError("Gripper opening must be in [0, 0.04] m.")
        previous = arm.q.copy()
        try:
            arm.ik_q.assign(previous[None])
            q = arm.solve(
                pose,
                opening=opening,
                iterations=160,
            )
            actual = arm.tcp()
            error = float(np.linalg.norm(actual[:3] - pose[:3]))
            angle = float(2 * np.arccos(np.clip(abs(actual[3:] @ pose[3:]), 0, 1)))
            if not np.isfinite(q).all() or not np.isfinite(actual).all():
                raise ValueError("IK returned a nonfinite robot state.")
            if error > self.settings.get("max_ik_position_error_m", 0.005) or angle > 0.1:
                raise ValueError(f"Unreachable robot goal: {error:.4f} m, {angle:.3f} rad residual.")
        finally:
            arm.q = previous
            arm.ik_q.assign(previous[None])
            arm.fk(previous)
        self.commands[index] = q.copy()
        self.goals[index] = pose.copy()
        self.message = "Robot goal accepted."

    def begin_control_interval(self, duration, guard, *, end_tool_angle):
        """Check and synchronize a complete outer-controller joint interval.

        The controller supplies bounded joint increments. A common interpolation
        parameter keeps every physical substep on that checked joint segment,
        including both arms. Cable collision/dynamics still run at every substep.
        """
        starts = [arm.q.copy() for arm in self.arms]
        targets = [q.copy() for q in self.commands]
        for arm, start, target in zip(self.arms, starts, targets, strict=True):
            rates = np.full(len(start), self.settings.get("joint_speed_rad_s", 0.8))
            if arm.gripper:
                rates[-2:] = self.settings.get("finger_speed_m_s", 0.03)
            if np.any(np.abs(target - start) > duration * rates + 1e-7):
                self.message = "Control interval exceeds a joint or finger speed limit."
                return False
        angles = np.unique(np.linspace(self.tool.angle, end_tool_angle, 3))
        safe = True
        try:
            for fraction in np.linspace(0, 1, 5):
                for arm, start, target in zip(self.arms, starts, targets, strict=True):
                    arm.fk(start + fraction * (target - start))
                for angle in angles:
                    depth, pair = guard.penetration(angle=float(angle))
                    if depth > 0.0002:
                        self.message = f"Control interval collision: {depth:.6f} m, {pair}."
                        safe = False
                        break
                if not safe:
                    break
        finally:
            for arm, start in zip(self.arms, starts, strict=True):
                arm.fk(start)
        if safe:
            self._control_interval = {"starts": starts, "targets": targets, "duration": duration, "elapsed": 0.0}
        return safe

    def advance(self, dt):
        interval = getattr(self, "_control_interval", None)
        if interval is not None:
            interval["elapsed"] = min(interval["duration"], interval["elapsed"] + dt)
            fraction = interval["elapsed"] / interval["duration"]
            if interval["duration"] - interval["elapsed"] < 1e-12:
                fraction = 1.0
            for arm, start, target in zip(self.arms, interval["starts"], interval["targets"], strict=True):
                q = start + fraction * (target - start)
                if not np.array_equal(q, arm.q):
                    arm.q = q
                    arm.fk(q)
            if self.wrist_cutter:
                self.tool.command(mount_pose=self.arms[1].tcp())
            return
        previous = [a.q.copy() for a in self.arms]
        for arm, command in zip(self.arms, self.commands, strict=True):
            rate = np.full(len(command), self.settings.get("joint_speed_rad_s", 0.8))
            if arm.gripper:
                rate[-2:] = self.settings.get("finger_speed_m_s", 0.03)
            q = arm.q + np.clip(command - arm.q, -rate * dt, rate * dt)
            if not np.array_equal(q, arm.q):
                arm.q = q
                arm.fk(q)
        if self.clearance:
            depth, pair = self.clearance.penetration(angle=self.tool.angle)
            if depth > self.settings.get("cross_arm_penetration_limit_m", 0.001):
                for arm, q in zip(self.arms, previous, strict=True):
                    arm.q = q
                    arm.fk(q)
                self.commands = [q.copy() for q in previous]
                self.message = f"Motion stopped: cross-arm overlap {depth:.4f} m, {pair}."
        if self.wrist_cutter:
            self.tool.command(mount_pose=self.arms[1].tcp())

    def write_targets(self, poses):
        for arm in self.arms:
            poses[arm.bodies] = arm.state.body_q.numpy()

    def snapshot(self):
        return {
            "joints": [a.q.tolist() for a in self.arms],
            "commands": [q.tolist() for q in self.commands],
            "goals": [p.tolist() for p in self.goals],
            "tool_pose": self.tool.mount_pose.tolist() if self.tool else None,
            "blade_angle": self.tool.angle if self.tool else None,
        }

    def restore(self, data):
        if len(data["joints"]) != len(self.arms):
            raise ValueError("Robot snapshot does not match this rig.")
        for arm, values in zip(self.arms, data["joints"], strict=True):
            q = np.asarray(values, dtype=float)
            if q.shape != arm.q.shape or not np.isfinite(q).all():
                raise ValueError("Invalid robot joint snapshot.")
            arm.q = q.copy()
            arm.ik_q.assign(q[None])
            arm.fk(q)
        self.commands = [np.asarray(q, dtype=float) for q in data["commands"]]
        self.goals = [np.asarray(p, dtype=float) for p in data["goals"]]
        if self.tool:
            self.tool.command(mount_pose=data["tool_pose"], angle=data["blade_angle"])

    def gui(self, ui):
        if not ui.collapsing_header("Dual arms"):
            return
        _, self.selected = ui.combo("Arm", self.selected, [a.label for a in self.arms])
        index = self.selected
        for axis, label in enumerate(("TCP X [m]", "TCP Y [m]", "TCP Z above table [m]")):
            value = self.goals[index][axis] - (self.table_z if axis == 2 else 0)
            changed, value = ui.input_float(label, float(value))
            if changed:
                self.goals[index][axis] = value + (self.table_z if axis == 2 else 0)
        if ui.button("Apply arm target"):
            try:
                self.command_pose(index, self.goals[index])
            except ValueError as exc:
                self.message = str(exc)
        if self.arms[index].gripper:
            changed, opening = ui.slider_float("Arm gripper opening [m]", float(self.commands[index][-1]), 0, 0.04)
            if changed:
                self.commands[index][-2:] = opening
        if ui.button("Home arms"):
            self.commands = [q.copy() for q in self.home]
            for arm, q in zip(self.arms, self.home, strict=True):
                previous = arm.q.copy()
                arm.fk(q)
                self.goals[self.arms.index(arm)] = arm.tcp().copy()
                arm.fk(previous)
        ui.text_wrapped(self.message or "Prescribed FK; original finger-pad contact. No general task planner.")
