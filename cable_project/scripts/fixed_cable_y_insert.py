# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare and execute the existing Y-press skill after physical peg routing."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from _y_board_press_scene import DirectDownRunner, measured_slot_parameters

from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._routing_geometry import rod_channel_span
from cable_sim.skills import GraspCable, GraspHandle, MoveTo, PressInYClip, SkillStatus, YBoardPressContext

ROOT = Path(__file__).resolve().parents[1]


class LivePressRunner(DirectDownRunner):
    """Adapt the live assembly to YBoardPressContext without resetting it."""

    def __init__(self, r, context, helper, main, output, observe):
        self.live, self.asset, self.arms, self.bench = r, r.asset, r.arms, r.bench
        self.held_context, self.held_helper, self.held_main = context, helper, main
        self.config = r.config
        settings = json.loads((ROOT / "scripts/y_board_press_assets/experiment.json").read_text())["trial"]
        self.args = SimpleNamespace(**settings, fixture="Y1", grasp_slip_limit_m=0.015)
        # The main gripper starts above the helper in this routed scene.
        self.geometry = {"stroke_m": 0.10}
        self.helper_touchdown_fixture_label = "bench/alignment/R2C2"
        self.fixture = r.bench.fixture_poses["Y1"].copy()
        self.fixture_asset_name = "Y-Clip-v1-slot3p0"
        self.uncompressed_slot_parameters = measured_slot_parameters(self.fixture_asset_name, r.asset.config, r.config)
        self.slot_parameters = self.uncompressed_slot_parameters | {"half_width": settings["interference_seating_half_width_m"]}
        self.main_connector = True
        self.shape_body_cpu = r.shape_body_cpu
        self.core = SimpleNamespace(shapes=[])
        self.grasps = []
        for handle in (helper, main):
            index = int(np.clip(np.searchsorted(r.asset.rest_s, handle.material_s_m, side="right") - 1, 0, len(r.asset.lengths) - 1))
            along = handle.material_s_m - r.asset.rest_s[index] - r.asset.lengths[index] / 2
            self.grasps.append((handle.material_s_m, index, along))
        self.homes = np.asarray([r.arms.tcp(i, r.asset.state) for i in range(2)])
        self.offsets = np.zeros((2, 3))
        self.closed = [float(x[-1]) for x in r.arms.targets]
        self.grasp_reference = None
        self.connector_reference = np.asarray(context.grasps[main]["relative_point_m"])
        self.surface_grasp_references = [[], []]
        self.pipeline = context.grasp_servo.guard.pipeline
        self.audit_contacts = self.pipeline.contacts()
        self.board_z_offset, self.load_compensation = np.zeros(2), np.zeros((2, 3))
        self.board_controller_active = [False, False]
        self.history, self.recording, self.times, self.phases = [], [], [], []
        self.time, self.frame = r.time, r.frame
        self.trial = output
        self.stream = (output / "press_states.jsonl").open("w", buffering=1)
        self._outer_observe = observe

    def advance(self):
        self.live.advance()
        self.time, self.frame = self.live.time, self.live.frame
        self._outer_observe("press_y")

    def held_branch_crossing(self):
        crossing = _slot_crossing(self.held_context, self.held_helper, self.held_main, "Y1")
        if self.frame % 60 == 0 and self.frame != getattr(self, "_last_crossing_frame", None):
            self._last_crossing_frame = self.frame
            print("Y_HELD_CROSSING " + json.dumps({"time_s": self.time,
                                                  "crossing_local_m": None if crossing is None else crossing.tolist()}),
                  flush=True)
        return crossing


def _slot_crossing(context, helper, main, fixture_id):
    """Measure the held material branch at the Y slot's center plane."""
    e = context.experiment
    fixture = e.bench.fixture_poses[fixture_id]
    rods = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
    tangents = rotate(rods[:, 3:], [0, 0, 1])
    start = max(0, int(np.searchsorted(e.asset.rest_s, helper.material_s_m, side="right") - 1))
    end = min(len(rods) - 1, int(np.searchsorted(e.asset.rest_s, main.material_s_m, side="right") - 1))
    half = tangents * e.asset.lengths[:, None] / 2
    world = np.stack((rods[start:end + 1, :3] - half[start:end + 1],
                      rods[start:end + 1, :3] + half[start:end + 1]), axis=1).reshape(-1, 3)
    local = rotate(inverse(fixture[3:]), world - fixture[:3])
    delta = np.diff(local, axis=0)
    valid = (np.arange(len(delta)) % 2 == 0) | (np.linalg.norm(delta, axis=1) <= 0.002)
    fraction = -local[:-1, 1] / np.where(np.abs(delta[:, 1]) > 1e-10, delta[:, 1], np.inf)
    crossings = [local[i] + fraction[i] * delta[i] for i in
                 np.flatnonzero(valid & (fraction >= 0) & (fraction <= 1))]
    return min(crossings, key=lambda p: abs(p[0])) if crossings else None


def _held_span(context, helper, main, fixture_id, *, half_width, z_range):
    """Measure a continuous slot crossing only between the two grasps."""
    e = context.experiment
    fixture = e.bench.fixture_poses[fixture_id]
    start = max(0, int(np.searchsorted(e.asset.rest_s, helper.material_s_m, side="right") - 1))
    end = min(len(e.asset.rod_bodies) - 1,
              int(np.searchsorted(e.asset.rest_s, main.material_s_m, side="right") - 1))
    rods = e.asset.state.body_q.numpy()[e.asset.rod_bodies[start:end + 1]]
    centers = rotate(inverse(fixture[3:]), rods[:, :3] - fixture[:3])
    tangents = rotate(inverse(fixture[3:]), rotate(rods[:, 3:], [0, 0, 1]))
    return rod_channel_span(centers, tangents, e.asset.lengths[start:end + 1],
                            half_span=0.0045, half_width=half_width, z_range=z_range)


def _held_shape(context, observation, helper, main):
    """Measure straightness from the actual rod positions between the grasps."""
    e = context.experiment
    rods = e.asset.state.body_q.numpy()[e.asset.rod_bodies]
    axes = rotate(rods[:, 3:], [0, 0, 1])
    low = int(np.clip(np.searchsorted(e.asset.rest_s, helper.material_s_m, side="right") - 1, 0, len(rods) - 1))
    high = int(np.clip(np.searchsorted(e.asset.rest_s, main.material_s_m, side="right") - 1, 0, len(rods) - 1))
    start = np.asarray(context.measure(helper, observation)["point_m"])
    end = np.asarray(context.routing_geometry(main, "PEG")["held_cable_point_m"])
    ends0 = rods[:, :3] - axes * e.asset.lengths[:, None] / 2
    ends1 = rods[:, :3] + axes * e.asset.lengths[:, None] / 2
    points = np.vstack((start, np.stack((ends1[low:high], ends0[low + 1:high + 1]), axis=1).reshape(-1, 3), end))
    vector = end - start
    chord = float(np.linalg.norm(vector))
    unit = vector / max(chord, 1e-12)
    offsets = points - start
    deviation = offsets - (offsets @ unit)[:, None] * unit
    return {"helper_m": start.tolist(), "main_m": end.tolist(), "chord_m": chord,
            "available_m": float(main.material_s_m - helper.material_s_m),
            "max_deviation_m": float(np.linalg.norm(deviation, axis=1).max(initial=0)),
            "height_difference_m": float(vector[2])}


def _slot_span_angle_rad(span):
    """Return the 3-D angle of a held slot span from the slot axis."""
    if span is None:
        return None
    delta = np.diff(np.asarray(span["boundary_points_local_m"], dtype=float), axis=0)[0]
    return float(np.arctan2(np.hypot(delta[0], delta[2]), abs(delta[1])))


def _align_cable_for_y(context, run, helper, main, plan, direction, required_sweep):
    """Move the held cable in small increments using measured slot crossings."""
    e = context.experiment
    fixture = e.bench.fixture_poses[plan["y_fixture_id"]]
    lateral = rotate(fixture[3:], [1, 0, 0])
    pre_z = float(rotate(inverse(fixture[3:]), np.asarray(plan["y_pre_m"]) - fixture[:3])[2])
    history = []
    no_progress = 0
    stable_frames = 0
    while True:
        observation = context.observe()
        peg = context.routing_preseat_peg_feedback(main, "PEG", observation, direction, required_sweep, plan)
        if not peg["passed"] or not peg["peg_contact"]:
            return {"passed": False, "reason": "PEG_WRAP_LOST_DURING_HELPER_ALIGNMENT", "history": history}
        crossing = _slot_crossing(context, helper, main, plan["y_fixture_id"])
        if crossing is None:
            return {"passed": False, "reason": "NO_HELD_BRANCH_CROSSING_Y_PLANE", "history": history}
        history.append(crossing.tolist())
        if len(history) > 200:
            return {"passed": False, "reason": "Y_ALIGNMENT_STEP_LIMIT", "history": history}
        span = _held_span(context, helper, main, plan["y_fixture_id"], half_width=0.002,
                          z_range=(pre_z - 0.008, pre_z + 0.008))
        ready = context.routing_preseat_feedback(main, plan, observation, helper_handle=helper)
        shape = _held_shape(context, observation, helper, main)
        slot_angle = _slot_span_angle_rad(span)
        tcp = np.asarray(observation["tcp"], dtype=float)
        main_rotation = tcp[1, 3:]
        alternatives = (main_rotation, multiply(main_rotation, [0, 0, 1, 0]))
        parallel_rotation = max(alternatives, key=lambda q: abs(float(np.dot(q, tcp[0, 3:]))))
        wrist_error = float(2 * np.arccos(np.clip(abs(np.dot(parallel_rotation, tcp[0, 3:])), 0, 1)))
        progress = {"time_s": e.time, "steps": len(history), "crossing_local_m": crossing.tolist(),
                    "y_above_slot_span": ready["y_above_slot_span"],
                    "held_aligned_span": span,
                    "held_shape": shape, "parallel_wrist_error_rad": wrist_error,
                    "slot_span_angle_rad": slot_angle,
                    "local_slack_m": ready["local_slack_m"], "local_budget_ok": ready["local_budget_ok"]}
        print("Y_ALIGNMENT " + json.dumps(progress), flush=True)
        if len(history) > 1:
            changed = np.linalg.norm(np.asarray(history[-1]) - np.asarray(history[-2]))
            no_progress = no_progress + 1 if changed < 0.0005 else 0
            if no_progress == 10:
                print("Y_ALIGNMENT_NO_PROGRESS: continuing under observation", flush=True)
        # This trial deliberately keeps the held span under tension.  The
        # original press-length estimate is still reported, but it is not a
        # prerequisite for invoking the physical press skill.
        ready_without_slack_budget = (
            ready["y_above_slot_span"] and ready["fixed_anchor_valid"]
            and ready["grasps_bracket_y"] and ready["helper_reachable"] and ready["robot_clear"]
            and ready["max_abs_joint_axial_strain"] <= 0.03
            and ready["max_fixture_penetration_m"] <= plan["max_fixture_penetration_m"]
        )
        # The coarse span test allows an 8 mm lateral window.  Before
        # pressing, center the held branch itself over the slot instead.
        centered = abs(float(crossing[0])) <= 0.001
        # Slot alignment is assessed locally; a bend farther from the clip
        # remains visible in the reported whole-span deviation.
        local_straight = slot_angle is not None and slot_angle <= np.deg2rad(15)
        shape_straight = shape["max_deviation_m"] <= 0.008 or local_straight
        straight = shape_straight and abs(shape["height_difference_m"]) <= 0.006
        if getattr(e, "prepare_only", False):
            straight = local_straight and abs(shape["height_difference_m"]) <= 0.006
        parallel = wrist_error <= np.deg2rad(10)
        available_step = (0.97 * shape["available_m"] - shape["chord_m"]) / 2
        if ready_without_slack_budget and centered and span is not None and straight and parallel:
            if getattr(e, "prepare_only", False):
                stable_frames += 1
                if stable_frames <= 12:
                    context.apply(context.hold_command(), 1 / 60)
                    context.advance(1 / 60)
                    continue
            return {"passed": True, "history": history, "preseat": ready, "held_aligned_span": span,
                    "held_shape": shape, "parallel_wrist_error_rad": wrist_error,
                    "slot_span_angle_rad": slot_angle}
        stable_frames = 0
        if (ready_without_slack_budget and centered and span is not None and parallel
                and not straight and available_step <= 0.0005):
            return {"passed": False, "reason": "CABLE_REMAINS_CURVED_WITHOUT_FURTHER_PULL",
                    "held_shape": shape, "history": history}
        targets = tcp.copy()
        if not parallel:
            targets[0, 3:] = parallel_rotation
        elif abs(shape["height_difference_m"]) > 0.006:
            difference = float(np.clip(shape["height_difference_m"] / 2, -0.005, 0.005))
            targets[0, 2] += difference
            targets[1, 2] -= difference
        elif crossing[2] < pre_z - 0.006:
            targets[:, 2] += 0.005
        elif not shape_straight and available_step > 0.0005:
            # Stop increasing the chord once it reaches 97% of the original
            # material length. This is a motion limit, not a tension sensor.
            direction_xy = np.asarray(shape["main_m"])[:2] - np.asarray(shape["helper_m"])[:2]
            direction_xy /= max(float(np.linalg.norm(direction_xy)), 1e-12)
            step = min(0.002, available_step)
            targets[0, :2] -= direction_xy * step
            targets[1, :2] += direction_xy * step
        elif not centered:
            targets[:, :3] -= lateral * float(np.clip(crossing[0], -0.008, 0.008))
        elif span is not None and not local_straight:
            endpoints = np.asarray(span["boundary_points_local_m"])
            for arm in (0, 1):
                local = rotate(inverse(fixture[3:]), targets[arm, :3] - fixture[:3])
                side = 0 if local[1] < 0 else 1
                targets[arm, :3] -= lateral * float(np.clip(endpoints[side, 0], -0.003, 0.003))
                targets[arm, 2] -= float(np.clip(endpoints[side, 2] - np.mean(endpoints[:, 2]), -0.002, 0.002))
        elif span is None:
            broad = _held_span(context, helper, main, plan["y_fixture_id"], half_width=0.05,
                               z_range=(pre_z - 0.008, pre_z + 0.008))
            if broad is None:
                return {"passed": False, "reason": "HELD_BRANCH_DOES_NOT_SPAN_Y_MOUTH", "history": history}
            endpoints = np.asarray(broad["boundary_points_local_m"])
            for arm in (0, 1):
                local = rotate(inverse(fixture[3:]), targets[arm, :3] - fixture[:3])
                side = 0 if local[1] < 0 else 1
                targets[arm, :3] -= lateral * float(np.clip(endpoints[side, 0], -0.005, 0.005))
        else:
            targets[:, 2] += 0.005
        result = run(MoveTo(), {"arms": [0, 1], "target_poses": targets.tolist(),
                                "speed_m_s": 0.008, "timeout_s": 20}, "helper_align_y")
        if result.status != SkillStatus.DONE:
            if result.reason != "PATH_BLOCKED":
                return {"passed": False, "reason": result.reason, "history": history}
            errors = result.metrics.get("arms", [])
            order = sorted((0, 1), key=lambda arm: bool(errors[arm].get("blocked")) if len(errors) == 2 else False)
            for arm in order:
                alternative = run(MoveTo(), {"arm": arm, "target_pose": targets[arm].tolist(),
                                            "speed_m_s": 0.008, "timeout_s": 20}, "helper_align_y")
                if alternative.status == SkillStatus.DONE:
                    break
            else:
                return {"passed": False, "reason": "Y_ALIGNMENT_PATH_BLOCKED", "history": history}


def execute_insert(context, run, main, output, route, observe, direction, *, helper=None, align_before_press=False,
                   continue_horizontal_press=None):
    r = context.experiment
    route_info = {"status": route.status.value, "metrics": route.metrics}
    axis = rotate(r.bench.fixture_poses["Y1"][3:], [0, 1, 0])
    center = r.bench.fixture_poses["Y1"][:3]
    plan = route.metrics.get("preseat_plan")
    if plan is None:
        target = np.asarray(context.observe()["tcp"][1]).copy()
        target[:3] = center - axis * 0.055 + [0, 0, 0.04]
        motion = run(MoveTo(), {"arm": 1, "target_pose": target.tolist(), "speed_m_s": 0.015, "timeout_s": 60}, "y_approach")
        if motion.status != SkillStatus.DONE:
            return {"stage": "y_approach", "reason": motion.reason, "route": route_info}
    o = context.observe()
    required_sweep = float(route.metrics.get("verification", {}).get("required_sweep_rad", np.pi / 3))
    feedback = (context.routing_preseat_peg_feedback(main, "PEG", o, direction, required_sweep, plan)
                if plan is not None else context.routing_feedback(main, "PEG", o, direction, required_sweep))
    if not feedback["passed"] or not feedback["peg_contact"]:
        return {"stage": "y_approach", "reason": "PEG_WRAP_LOST_DURING_Y_APPROACH", "route": route_info,
                "verification": {k: v for k, v in feedback.items() if k != "cable_configuration"}}
    if continue_horizontal_press is not None:
        if helper is None or plan is None:
            return {"stage": "press_y", "reason": "HELD_HELPER_AND_ROUTE_REQUIRED", "route": route_info}
        return _press_and_finish(context, run, helper, main, output, route_info, observe, direction, required_sweep,
                                 plan, continue_horizontal_press=continue_horizontal_press)
    if helper is not None:
        if plan is None or not align_before_press:
            return {"stage": "helper_y_approach", "reason": "HELD_HELPER_ALIGNMENT_PLAN_REQUIRED", "route": route_info}
        alignment = _align_cable_for_y(context, run, helper, main, plan, direction, required_sweep)
        if not alignment["passed"]:
            return {"stage": "helper_align_y", "reason": alignment["reason"], "route": route_info,
                    "alignment": alignment}
        if getattr(r, "prepare_only", False):
            return {"success": True, "stage": "prepared", "route": route_info, "alignment": alignment}
    else:
        return _grasp_and_insert(context, run, main, output, route, observe, direction, required_sweep, route_info, plan)
    return _press_and_finish(context, run, helper, main, output, route_info, observe, direction, required_sweep, plan)


def _grasp_and_insert(context, run, main, output, route, observe, direction, required_sweep, route_info, plan):
    r = context.experiment
    axis = rotate(r.bench.fixture_poses["Y1"][3:], [0, 1, 0])
    center = r.bench.fixture_poses["Y1"][:3]
    poses = r.asset.state.body_q.numpy()[r.asset.rod_bodies]
    desired = np.asarray(plan["helper_point_m"]) if plan is not None else center + axis * 0.055 + [0, 0, 0.025]
    distances = np.linalg.norm(poses[:, :3] - desired, axis=1)
    if plan is not None:
        material = (r.asset.rest_s[:-1] + r.asset.rest_s[1:]) / 2
        local_budget = plan["local_required_pre_m"] + plan["delta_L_press_m"] + plan["local_margin_m"]
        if getattr(r, "prepare_only", False):
            eligible = np.flatnonzero((main.material_s_m - material >= 0.10) &
                                      (main.material_s_m - material <= 0.15))
        else:
            eligible = np.flatnonzero(main.material_s_m - material >= local_budget)
        if not len(eligible):
            return {"stage": "helper_grasp", "reason": "NO_HELPER_MATERIAL_WITH_PRESS_BUDGET", "route": route_info}
        if getattr(r, "prepare_only", False):
            distance = getattr(r, "helper_distance_m", 0.12)
            index = int(eligible[np.argmin(np.abs(main.material_s_m - material[eligible] - distance))])
        else:
            index = int(eligible[np.argmin(distances[eligible])])
    else:
        index = int(np.argmin(distances))
    if plan is None and distances[index] > 0.06:
        return {"stage": "helper_grasp", "reason": "NO_MATERIAL_NEAR_Y_APPROACH", "distance_m": float(distances[index]), "route": route_info}
    s = float(r.asset.rest_s[index] + r.asset.lengths[index] / 2)
    helper = GraspHandle("z_harness", s, 0, "bare")
    grasp = run(GraspCable(), {"cable_id": helper.cable_id, "material_s_m": s, "arm": 0, "mode": "bare", "timeout_s": 60}, "helper_grasp")
    if grasp.status != SkillStatus.DONE:
        return {"stage": "helper_grasp", "reason": grasp.reason, "route": route_info}
    observation = context.observe()
    target = np.asarray(observation["tcp"][0]).copy()
    target[:3] += desired - np.asarray(context.measure(helper, observation)["point_m"])
    move_helper = run(MoveTo(), {"arm": 0, "target_pose": target.tolist(), "speed_m_s": 0.015, "timeout_s": 40}, "helper_y_approach")
    if move_helper.status != SkillStatus.DONE:
        return {"stage": "helper_y_approach", "reason": move_helper.reason, "route": route_info}
    if plan is not None:
        alignment = _align_cable_for_y(context, run, helper, main, plan, direction, required_sweep)
        if not alignment["passed"]:
            return {"stage": "helper_align_y", "reason": alignment["reason"], "route": route_info,
                    "alignment": alignment}
        if getattr(r, "prepare_only", False):
            return {"success": True, "stage": "prepared", "route": route_info, "alignment": alignment,
                    "helper_material_s_m": s}
    return _press_and_finish(context, run, helper, main, output, route_info, observe, direction, required_sweep, plan)


def _press_and_finish(context, run, helper, main, output, route_info, observe, direction, required_sweep, plan,
                      *, continue_horizontal_press=None):
    r = context.experiment
    proxy = LivePressRunner(r, context, helper, main, output, observe)
    resume_goal = {}
    if continue_horizontal_press is not None:
        source = Path(continue_horizontal_press)
        with (source / "press_states.jsonl").open() as stream:
            recorded = [json.loads(line) for line in stream]
        prepared = next(row for row in recorded if row["phase"] == "prepared")
        last = recorded[-1]
        first_horizontal = next(row for row in recorded if row["phase"] == "horizontal")
        old_report = json.loads((source / "report.json").read_text())
        old_metrics = old_report["press"]["metrics"]
        proxy.grasp_reference = np.asarray([
            rotate(inverse(np.asarray(prepared["actual_tcp"][i][3:])),
                   np.asarray(prepared["actual_material_points_m"][i]) - np.asarray(prepared["actual_tcp"][i][:3]))
            for i in (0, 1)
        ])
        for arm in (0, 1):
            path = source / f"arm{arm}_surface_grasp.json"
            if path.exists():
                proxy.surface_grasp_references[arm] = json.loads(path.read_text())
        proxy.homes = np.asarray(last["target_tcp"], dtype=float)
        resume_goal = {"continue_horizontal": True,
                       "horizontal_previous_m": old_metrics["target_horizontal_m"],
                       "horizontal_start_tcp": [tcp[:3] for tcp in first_horizontal["actual_tcp"]],
                       "board_z_offset_m": last["board_z_offset_m"],
                       "helper_fixture_was_touched": "helper_fixture_touchdown_time_s" in old_metrics}
    proxy.observe_direct("prepared", proxy.homes, [0, 0])
    press_context = YBoardPressContext(proxy)
    action = PressInYClip().start(press_context, {"fixture_id": "Y1", "slip_limit_m": 0.015,
                                                 "helper_fixture_touchdown": True,
                                                 "track_held_branch": True,
                                                 "keep_pulling_until_seated": getattr(r, "keep_pulling_until_seated", False),
                                                 "timeout_s": 600 if resume_goal or getattr(r, "keep_pulling_until_seated", False) else 90,
                                                 **resume_goal})
    try:
        while True:
            result = action.tick(press_context, press_context.observe(), 1 / 60)
            if result.status != SkillStatus.RUNNING:
                break
            press_context.apply(result.command, 1 / 60)
            press_context.advance(1 / 60)
    finally:
        proxy.stream.close()
    if result.status != SkillStatus.DONE:
        return {"stage": "press_y", "reason": result.reason, "route": route_info, "press": {"status": result.status.value, "metrics": result.metrics}}
    # The press skill has physically opened and retreated the helper gripper.
    context.unregister_grasp(helper)
    return finish_post_y_pull(context, run, main, route_info, direction, required_sweep, plan,
                              {"status": result.status.value, "metrics": result.metrics})


def finish_post_y_pull(context, run, main, route_info, direction, required_sweep, plan, press):
    """Pull the main grasp after a completed Y press and verify retention."""
    r = context.experiment
    fixture_pose = r.bench.fixture_poses["Y1"]
    axis = rotate(fixture_pose[3:], [0, 1, 0])
    context._observation = None
    target = np.asarray(context.observe()["tcp"][1]).copy()
    target[:3] -= axis * 0.03
    pull = run(MoveTo(), {"arm": 1, "target_pose": target.tolist(), "speed_m_s": 0.01, "timeout_s": 30}, "post_y_pull")
    o = context.observe()
    poses = r.asset.state.body_q.numpy()[r.asset.rod_bodies]
    centers = rotate(inverse(fixture_pose[3:]), poses[:, :3] - fixture_pose[:3])
    tangents = rotate(inverse(fixture_pose[3:]), rotate(poses[:, 3:], [0, 0, 1]))
    span = rod_channel_span(centers, tangents, r.asset.lengths, half_span=0.0045, half_width=0.0015,
                            z_range=(0.0, 0.014152326621115208))
    s0, s1, loads = r.contact_snapshot()
    body = r.shape_body_cpu
    fixture = r.bench.shapes["Y1"]
    mask = ((s0 == fixture) & np.isin(body[s1], r.asset.rod_bodies)) | ((s1 == fixture) & np.isin(body[s0], r.asset.rod_bodies))
    y_load = float(loads[mask].sum())
    peg = (context.routing_preseat_peg_feedback(main, "PEG", o, direction, required_sweep, plan)
           if plan is not None else context.routing_feedback(main, "PEG", o, direction, required_sweep))
    current = context.measure(main, o)
    drift = float(np.linalg.norm(np.asarray(current["relative_point_m"]) - np.asarray(context.grasps[main]["relative_point_m"])))
    success = bool(pull.status == SkillStatus.DONE and span is not None and y_load > 0.001 and peg["passed"]
                   and peg["peg_contact"] and current["grasp_valid"] and drift < 0.015)
    return {"stage": "post_y_pull", "success": success,
            "reason": "" if success else pull.reason if pull.status != SkillStatus.DONE else "POST_PULL_VERIFICATION_FAILED",
            "route": route_info, "press": press,
            "pull": {"status": pull.status.value, "metrics": pull.metrics},
            "final_y": {"centerline_in_nominal_width_below_slot_top": span is not None, "normal_load_N": y_load},
            "final_peg": {k: v for k, v in peg.items() if k != "cable_configuration"}, "main_relative_slip_m": drift}
