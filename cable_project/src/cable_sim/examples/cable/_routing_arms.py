# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reuse the existing prescribed Franka fixtures on the routing table."""

import numpy as np
import warp as wp

from cable_sim.examples.cable._franka_fixture import FrankaFixture


class RoutingArms:
    """Two mounted arms with bounded joint commands and stock contact fingers.

    Robot links follow prescribed FK targets. Only the stock finger pads and
    mounting plates collide; joint dynamics and arm/environment planning are
    outside this station-layout demo.
    """

    def __init__(self, bench, specifications):
        self.bench, self.specifications = bench, specifications
        self.arms, self.home, self.commands, self.goals = [], [], [], []
        self.selected = 0
        ids = set()
        for spec in specifications:
            if not spec["id"] or spec["id"] in ids:
                raise ValueError("Arm IDs must be unique and nonempty.")
            ids.add(spec["id"])
            base = np.asarray(spec["base_xy_m"], dtype=float)
            goal = np.asarray(spec["home_tcp_above_table_m"], dtype=float)
            opening = spec.get("opening_m", 0.035)
            if (
                base.shape != (2,)
                or goal.shape != (3,)
                or not np.isfinite([*base, *goal, spec["yaw_deg"]]).all()
                or np.any(np.abs(base) + 0.095 > bench.table_size / 2)
                or not np.isfinite(opening)
                or not 0 <= opening <= 0.04
            ):
                raise ValueError("Arm mounts must fit the table; base, TCP and yaw must be finite.")
            if np.all(base + 0.095 > bench.offset - bench.size / 2) and np.all(
                base - 0.095 < bench.offset + bench.size / 2
            ):
                raise ValueError("Arm mounting plates must leave the taskboard outline clear.")
            for previous in self.specifications[: len(self.arms)]:
                if np.all(np.abs(base - np.array(previous["base_xy_m"])) < 0.19):
                    raise ValueError("Arm mounting plates must not overlap.")
            arm = FrankaFixture(
                base=(*base, bench.height + 0.01),
                yaw=np.deg2rad(spec["yaw_deg"]),
                gripper=True,
                label=spec["id"],
                device="cpu",
            )
            pose = np.r_[goal + np.array([0, 0, bench.height]), [1, 0, 0, 0]]
            arm.solve(pose, opening=opening, iterations=160)
            error = np.linalg.norm(arm.tcp()[:3] - pose[:3])
            if error > 0.005:
                raise ValueError(f"Home TCP for {spec['id']} is unreachable: {error:.4f} m residual.")
            self.arms.append(arm)
            self.home.append(arm.q.copy())
            self.commands.append(arm.q.copy())
            self.goals.append(goal.copy())

    def build(self, builder, cfg):
        """Append the original link visuals, finger-pad contacts and static plates."""
        for spec, arm in zip(self.specifications, self.arms, strict=True):
            material = cfg.copy()
            material.is_visible = True
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(*spec["base_xy_m"], self.bench.height + 0.005)),
                hx=0.095,
                hy=0.095,
                hz=0.005,
                cfg=material,
                color=(0.27, 0.30, 0.33),
                label=spec["id"] + "/mount_plate",
            )
            arm.build(builder, cfg)

    def targets(self, poses, dt):
        """Fill cable-model body targets, limiting arm and finger command speeds."""
        for arm, command in zip(self.arms, self.commands, strict=True):
            rate = np.r_[np.full(7, 0.8), 0.03, 0.03]
            q = arm.q + np.clip(command - arm.q, -rate * dt, rate * dt)
            if not np.array_equal(q, arm.q):
                arm.fk(q)
                arm.q = q.copy()
            poses[arm.bodies] = arm.state.body_q.numpy()

    def command_tcp(self, index, goal):
        """Solve an IK goal without teleporting the current robot state."""
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all() or goal[2] < 0.015:
            raise ValueError("TCP requires finite xyz above the table, with z >= 0.015 m.")
        arm = self.arms[index]
        previous = arm.q.copy()
        pose = np.r_[goal + np.array([0, 0, self.bench.height]), [1, 0, 0, 0]]
        q = arm.solve(pose, opening=self.commands[index][-1], iterations=100)
        error = np.linalg.norm(arm.tcp()[:3] - pose[:3])
        arm.q = previous.copy()
        arm.fk(previous)
        if error > 0.005:
            arm.ik_q.assign(previous[None])
            raise ValueError(f"TCP target is unreachable: {error:.4f} m residual.")
        self.commands[index] = q
        self.goals[index] = goal.copy()

    def gui(self, ui):
        """Expose TCP targets and opening; cable dragging remains with the viewer."""
        if not ui.collapsing_header("Dual arms"):
            return
        _, self.selected = ui.combo("Arm", self.selected, [spec["id"] for spec in self.specifications])
        index = self.selected
        for axis, label in enumerate(("TCP X [m]", "TCP Y [m]", "TCP Z above table [m]")):
            _, self.goals[index][axis] = ui.input_float(label, float(self.goals[index][axis]))
        if ui.button("Apply arm target"):
            self.command_tcp(index, self.goals[index])
        changed, opening = ui.slider_float("Arm gripper opening [m]", float(self.commands[index][-1]), 0, 0.04)
        if changed:
            self.commands[index][-2:] = opening
        if ui.button("Home arms"):
            self.commands = [q.copy() for q in self.home]
            self.goals = [np.array(spec["home_tcp_above_table_m"], dtype=float) for spec in self.specifications]
        ui.text("Prescribed arm motion; finger-pad contact. No automatic routing policy.")
