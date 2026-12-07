# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Ground-truth local Y-clip insertion for an already physically held cable."""

import copy
import math

import numpy as np

from cable_sim._data_cable_geometry import rotate

from ._core import CableSkill, SkillOutcome, SkillStatus


class YBoardPressContext:
    """Adapter for a prepared direct-down Newton scene; the caller owns stepping.

    ``runner`` must supply the live observation, command and advance methods of
    the Y board press scene. Its cable, two grasp identities, fixture and
    preflight have to be installed before creating this adapter. No action here
    creates a grasp or changes a cable pose or material reference.
    """

    supported_skills = frozenset({"PressInYClip"})

    def __init__(self, runner):
        self.runner = runner
        self._skill_owner = None
        self.targets = np.asarray(runner.homes).copy()
        self.openings = list(runner.closed)
        self.phase = "prepared"
        self._row = runner.history[-1]
        self._last_tcp = np.asarray(self._row["actual_tcp"])[:, :3]
        self._speed = [0.0, 0.0]

    @property
    def time(self):
        return self.runner.time

    def hold_command(self):
        return {"targets": self.targets.copy().tolist(), "openings": list(self.openings), "phase": self.phase}

    def observe(self):
        row = copy.deepcopy(self._row)
        row["arm_speed_m_s"] = self._speed
        # The collision pipeline was refreshed for this same physical state by
        # observe_direct. Include all helper links and both plug bodies.
        r = self.runner
        n = int(r.audit_contacts.rigid_contact_count.numpy()[0])
        s0 = r.audit_contacts.rigid_contact_shape0.numpy()[:n]
        s1 = r.audit_contacts.rigid_contact_shape1.numpy()[:n]
        b0, b1 = r.shape_body_cpu[s0], r.shape_body_cpu[s1]
        helper = r.arms.arms[0].bodies
        material = np.r_[r.asset.rod_bodies, r.asset.plug_bodies]
        pairs = (np.isin(b0, helper) & np.isin(b1, material)) | (np.isin(b1, helper) & np.isin(b0, material))
        row["helper_material_contact_candidates"] = int(pairs.sum())
        if hasattr(r, "held_branch_crossing"):
            crossing = r.held_branch_crossing()
            row["held_branch_crossing_local_m"] = None if crossing is None else np.asarray(crossing).tolist()
        fixture_name = getattr(r, "helper_touchdown_fixture_label", None)
        if fixture_name is not None:
            shape_ids = np.flatnonzero(np.asarray(r.asset.model.shape_label) == fixture_name)
            fingers = np.asarray(r.arms.arms[0].bodies)[r.arms.arms[0].fingers]
            live0, live1, loads = r.contact_snapshot()
            live_b0, live_b1 = r.shape_body_cpu[live0], r.shape_body_cpu[live1]
            mask = (np.isin(live0, shape_ids) & np.isin(live_b1, fingers)) | (
                np.isin(live1, shape_ids) & np.isin(live_b0, fingers)
            )
            load = float(np.sum(loads[mask]))
            row["helper_fixture_contact"] = {"touching": load > 0.03, "load_N": load, "fixture": fixture_name}
        return row

    def apply(self, command, control_dt):
        if abs(control_dt - 1 / 60) > 1e-10:
            raise ValueError("Y_BOARD_PRESS_REQUIRES_60_HZ")
        if getattr(self, "_applied_at", None) == self.time:
            raise RuntimeError("COMMAND_ALREADY_APPLIED")
        self._applied_at = self.time
        self.targets = np.asarray(command["targets"], dtype=float).copy()
        self.openings = list(command["openings"])
        self.phase = command["phase"]
        self._ik = self.runner.command_direct(self.targets, self.openings)

    def advance(self, control_dt):
        if getattr(self, "_applied_at", None) != self.time:
            raise RuntimeError("COMMAND_REQUIRED_BEFORE_ADVANCE")
        if abs(control_dt - 1 / 60) > 1e-10:
            raise ValueError("Y_BOARD_PRESS_REQUIRES_60_HZ")
        self.runner.advance()
        self._row = self.runner.observe_direct(self.phase, self.targets, self._ik)
        tcp = np.asarray(self._row["actual_tcp"])[:, :3]
        self._speed = (np.linalg.norm(tcp - self._last_tcp, axis=1) / control_dt).tolist()
        self._last_tcp = tcp


class PressInYClip(CableSkill):
    """Press a prepared two-grasp cable into a Y straight slot.

    The supported adapter is ``YBoardPressContext``. Ground truth includes
    material identities, continuous target span, loaded finger/board contacts,
    and actual robot state. No grasp or routing is performed. The default
    protocol follows the 4.5 mm/3 mm single-layer Newton scene tested with
    a relaxed cable. A straight cable may also be attempted; successful
    insertion and retention still depend on measured physical feedback.
    Press and helper-release retention are reported independently in metrics.
    ``slip_limit_m`` sets the maximum relative material displacement [m], with
    a default of 0.008 m. The context must use the same limit for grasp validity.
    """

    def _start(self, c):
        self.slip_limit = float(self.goal.get("slip_limit_m", 0.008))
        if not math.isfinite(self.slip_limit) or self.slip_limit <= 0:
            raise ValueError("INVALID_SLIP_LIMIT")
        context_limit = getattr(c.runner.args, "grasp_slip_limit_m", 0.008)
        if abs(self.slip_limit - context_limit) > 1e-10:
            raise ValueError("SLIP_LIMIT_CONTEXT_MISMATCH")
        if self.goal.get("fixture_id", "Y1") != c.runner.args.fixture:
            raise ValueError("FIXTURE_MISMATCH")
        o = c.observe()
        if o["channel"]["in_straight_slot"]:
            raise ValueError("ALREADY_SEATED_AT_START")
        if not all(o["physical_grasp_valid"]):
            raise ValueError("TWO_PHYSICAL_GRASPS_REQUIRED")
        shape = o["shape"]
        self.continue_horizontal = bool(self.goal.get("continue_horizontal", False))
        self.keep_pulling_until_seated = bool(self.goal.get("keep_pulling_until_seated", False))
        extension_limit = 0.03 if self.continue_horizontal else 0.005
        if shape["arc_extension_ratio"] > extension_limit:
            raise ValueError("EXCESSIVE_INITIAL_EXTENSION")
        if not o["finite"] or o["max_robot_obstacle_penetration_m"] > 0.0002:
            raise ValueError("INVALID_PREPARATION")
        r = c.runner
        self.homes = np.asarray(c.targets).copy()
        self.initial_tcp = np.asarray(o["actual_tcp"])[:, :3].copy()
        self.closed = list(c.openings)
        self.fixture = np.asarray(r.fixture).copy()
        self.channel_axis = rotate(self.fixture[3:], [0, 1, 0])
        self.direction = np.sign((self.homes[:, :3] - self.fixture[:3]) @ self.channel_axis)
        if self.direction[0] * self.direction[1] >= 0:
            raise ValueError("GRASPS_MUST_BRACKET_FIXTURE")
        self.stroke = float(r.geometry["stroke_m"])
        self.bottom = self.homes.copy()
        self.stop = self.homes.copy()
        self.touchdown = [None, None]
        self.helper_fixture_touchdown = bool(self.goal.get("helper_fixture_touchdown", False))
        self.helper_stopped_on_fixture = False
        self.track_held_branch = bool(self.goal.get("track_held_branch", False))
        self.lateral_axis = rotate(self.fixture[3:], [1, 0, 0])
        self.lateral_offset = 0.0
        self.offset = np.zeros(2)
        self.support_missing = np.zeros(2)
        self.grasp_missing = 0.0
        self.seated_s = 0.0
        self.hold_ok = True
        self.retention_ok = True
        self.horizontal_start = None
        self.horizontal_previous_m = 0.0
        if self.continue_horizontal:
            self.horizontal_previous_m = float(self.goal["horizontal_previous_m"])
            self.offset = np.asarray(self.goal["board_z_offset_m"], dtype=float).copy()
            self.horizontal_start = np.asarray(self.goal["horizontal_start_tcp"], dtype=float)
            if (
                not np.isfinite(self.horizontal_previous_m)
                or self.horizontal_previous_m < 0
                or self.offset.shape != (2,)
                or self.horizontal_start.shape != (2, 3)
                or not np.isfinite(self.offset).all()
                or not np.isfinite(self.horizontal_start).all()
            ):
                raise ValueError("INVALID_HORIZONTAL_CONTINUATION")
            self.bottom[:, :3] -= self.direction[:, None] * self.channel_axis * self.horizontal_previous_m
            self.bottom[:, 2] -= self.offset
            self.helper_stopped_on_fixture = bool(self.goal.get("helper_fixture_was_touched", False))
        self.metrics.update(
            press_in_success=False,
            slip_limit_m=self.slip_limit,
            release_retention=None,
            initial_shape=copy.deepcopy(shape),
            material_grasps=[{"reference_s_m": x[0], "rod_index": x[1], "rod_local_z_m": x[2]} for x in r.grasps],
            first_entry_time_s=None,
            first_entry_phase=None,
            uncompressed_jacket_fit=o["channel"]["uncompressed_jacket_fit"],
            max_fixture_overlap_m=o["max_fixture_penetration_m"],
        )
        self.transition(c, "horizontal" if self.continue_horizontal else "lower")

    def _tick(self, c, o, dt, cmd):
        if abs(dt - 1 / 60) > 1e-10:
            raise ValueError("Y_BOARD_PRESS_REQUIRES_60_HZ")
        age = c.time - self.entered
        phase = self.phase
        self.metrics["max_fixture_overlap_m"] = max(
            self.metrics["max_fixture_overlap_m"], o["max_fixture_penetration_m"]
        )
        self.metrics["uncompressed_jacket_fit"] = o["channel"]["uncompressed_jacket_fit"]
        self.metrics["channel"] = copy.deepcopy(o["channel"])
        self.metrics["material_slip_m"] = list(o["material_slip_m"])
        self.metrics["actual_tcp"] = copy.deepcopy(o["actual_tcp"])
        if o["channel"]["in_straight_slot"] and self.metrics["first_entry_time_s"] is None:
            self.metrics["first_entry_time_s"] = c.time
            self.metrics["first_entry_phase"] = o["phase"]
        constraints = o["robot_joint_constraints"]
        if not o["finite"]:
            self.fail(c, "NONFINITE_STATE")
            return
        if constraints["maximum_translation_m"] > 0.001 or constraints["maximum_rotation_rad"] > 0.01:
            self.fail(c, "ROBOT_JOINT_CONSTRAINT_ERROR")
            return
        if o["max_robot_obstacle_penetration_m"] > self.goal.get("robot_penetration_limit_m", 0.001):
            self.fail(c, "ROBOT_COLLISION")
            return
        if o["shape"]["max_abs_joint_axial_strain"] > 0.03:
            self.fail(c, "EXCESSIVE_AXIAL_STRAIN")
            return
        if phase in ("lower", "bottom_hold", "horizontal"):
            self.grasp_missing = 0 if all(o["physical_grasp_valid"]) else self.grasp_missing + self.feedback_dt
            if self.grasp_missing > 0.15 or max(o["material_slip_m"]) >= self.slip_limit:
                self.fail(c, "GRASP_SLIP")
                return
        if phase in ("horizontal", "press_hold"):
            for side, contact in enumerate(o["finger_support_contacts"]):
                if side == 0 and self.helper_stopped_on_fixture:
                    continue
                self.support_missing[side] = 0 if contact["touching"] else self.support_missing[side] + self.feedback_dt
            if max(self.support_missing) > 0.5:
                self.fail(c, "BOARD_CONTACT_LOST")
                return
        target = self.stop.copy()
        openings = self.closed.copy()
        if phase == "lower":
            target = self.homes.copy()
            target[:, 2] -= min(self.stroke, 0.003 * age)
            for side, contact in enumerate(o["finger_support_contacts"]):
                if (
                    side == 0
                    and self.helper_fixture_touchdown
                    and self.touchdown[0] is None
                    and o.get("helper_fixture_contact", {}).get("touching", False)
                ):
                    self.touchdown[0] = np.asarray(o["actual_tcp"][0]).copy()
                    self.helper_stopped_on_fixture = True
                    self.metrics["helper_fixture_touchdown_time_s"] = c.time
                if self.touchdown[side] is None and contact["touching"]:
                    self.touchdown[side] = np.asarray(o["target_tcp"][side]).copy()
                    if side == 1 and self.track_held_branch:
                        self.touchdown[side][:3] -= self.lateral_axis * self.lateral_offset
                if self.touchdown[side] is not None:
                    target[side] = self.touchdown[side]
            if self.track_held_branch:
                crossing = o.get("held_branch_crossing_local_m")
                if crossing is not None and self.touchdown[1] is None:
                    lateral_error = float(crossing[0])
                    self.metrics["held_branch_lateral_error_m"] = lateral_error
                    if abs(lateral_error) > 0.001:
                        self.lateral_offset = float(
                            np.clip(self.lateral_offset - np.sign(lateral_error) * 0.002 * dt, -0.03, 0.03)
                        )
                target[1, :3] += self.lateral_axis * self.lateral_offset
            if all(x is not None for x in self.touchdown):
                self.bottom = target.copy()
                self.stop = target.copy()
                self.metrics["touchdown_time_s"] = c.time
                self.metrics["actual_descent_m"] = (self.initial_tcp[:, 2] - np.asarray(o["actual_tcp"])[:, 2]).tolist()
                self.transition(c, "bottom_hold")
            elif 0.003 * age >= self.stroke:
                self.fail(c, "BOARD_NOT_REACHED")
                return
        elif phase == "bottom_hold":
            support_ok = o["finger_support_contacts"][1]["touching"] and (
                self.helper_stopped_on_fixture or o["finger_support_contacts"][0]["touching"]
            )
            if age >= 0.5 and support_ok:
                self.horizontal_start = np.asarray(o["actual_tcp"])[:, :3].copy()
                self.transition(c, "horizontal")
            elif age > 1.5:
                self.fail(c, "BOARD_CONTACT_NOT_MAINTAINED")
                return
        elif phase == "horizontal":
            distance = self.horizontal_previous_m + 0.002 * age
            if not (self.continue_horizontal or self.keep_pulling_until_seated):
                distance = min(0.03, distance)
            target = self.bottom.copy()
            target[:, :3] += self.direction[:, None] * self.channel_axis * distance
            self.seated_s = self.seated_s + self.feedback_dt if o["channel"]["in_straight_slot"] else 0
            self.metrics["target_horizontal_m"] = distance
            self.metrics["actual_horizontal_m"] = (
                self.direction * ((np.asarray(o["actual_tcp"])[:, :3] - self.horizontal_start) @ self.channel_axis)
            ).tolist()
            if self.seated_s >= 0.15 or (
                not (self.continue_horizontal or self.keep_pulling_until_seated) and distance >= 0.03
            ):
                self.stop = target.copy()
                self.transition(c, "press_hold")
                self.hold_ok = True
        elif phase == "press_hold":
            if age > 0.1:
                self.hold_ok &= (
                    o["channel"]["in_straight_slot"]
                    and all(o["physical_grasp_valid"])
                    and o["finger_support_contacts"][1]["touching"]
                    and (self.helper_stopped_on_fixture or o["finger_support_contacts"][0]["touching"])
                )
            if age >= 0.5:
                self.metrics["press_in_success"] = bool(self.hold_ok)
                if not self.hold_ok:
                    self.fail(c, "SEATING_NOT_HELD")
                    return
                self.transition(c, "release_open")
        elif phase == "release_open":
            u = min(age / 0.75, 1.0)
            openings[0] = self.closed[0] + (0.035 - self.closed[0]) * (u**3 * (10 + u * (-15 + 6 * u)))
            if age >= 0.75:
                self.transition(c, "release_retreat")
        elif phase in ("release_retreat", "retention"):
            openings[0] = 0.035
            u = min(age / 2, 1.0) if phase == "release_retreat" else 1.0
            target[0, 2] += 0.06 * (u**3 * (10 + u * (-15 + 6 * u)))
            if phase == "release_retreat" and age >= 2:
                self.transition(c, "retention")
            elif phase == "retention":
                self.retention_ok &= bool(
                    o["channel"]["in_straight_slot"]
                    and o["physical_grasp_valid"][1]
                    and o["finger_support_contacts"][1]["touching"]
                    and max(o["pad_loads_N"][0]) < 0.01
                    and o["helper_material_contact_candidates"] == 0
                    and o["actual_tcp"][0][2] - self.stop[0, 2] > 0.045
                )
                if age >= 0.5:
                    self.metrics["release_retention"] = bool(self.retention_ok)
                    if self.retention_ok:
                        self.finish(SkillStatus.DONE, SkillOutcome.SEATED)
                    else:
                        self.fail(c, "PRESSED_BUT_NOT_RETAINED")
                        return
        active = (
            (0, 1)
            if phase in ("bottom_hold", "horizontal", "press_hold")
            else (1,)
            if phase in ("release_open", "release_retreat", "retention")
            else ()
        )
        for side in active:
            if side == 0 and self.helper_stopped_on_fixture:
                continue
            contact = o["finger_support_contacts"][side]
            load = contact["load_N"] if contact["touching"] else 0.0
            self.offset[side] = np.clip(
                self.offset[side] + (-0.0001 if load < 0.1 else 0.00005 if load > 5 else 0), -0.010, 0.003
            )
            target[side, 2] += self.offset[side]
        c.runner.board_z_offset[:] = self.offset
        c.runner.board_controller_active = [
            side in active and not (side == 0 and self.helper_stopped_on_fixture) for side in (0, 1)
        ]
        cmd.update(targets=target.tolist(), openings=openings, phase=phase)
        self.metrics["target_tcp"] = target.tolist()
        self.metrics["board_z_offset_m"] = self.offset.tolist()
