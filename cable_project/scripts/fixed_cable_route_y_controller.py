# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Physical grasp and route actions for the approved fixed-end scene."""

import json
import math
from types import SimpleNamespace

import numpy as np

from cable_sim._data_cable_geometry import inverse, multiply, rotate, slerp
from cable_sim.examples.cable._physical_workcell import CartesianServo, set_joints
from cable_sim.examples.cable.example_dual_franka_tangled_cut import _hand_rotation
from cable_sim.skills import (
    GraspCable,
    GraspHandle,
    GripperOperation,
    MoveTo,
    RouteCable,
    SkillStatus,
    ZHarnessSkillContext,
)
from cable_sim.skills._harness_route_guard import HarnessRouteGuard


class FixedEndContext(ZHarnessSkillContext):
    """Adapt the existing grasp and routing actions to the fixed-end runner."""

    supported_skills = ZHarnessSkillContext.supported_skills | {"GraspCable", "GripperOperation"}



    def _install_grasp_servo(self):
        guard = HarnessRouteGuard(self.experiment)
        guard.preview_pair_tolerances[frozenset(("bench/alignment/R2C2", "dynamic_arm0//shape_53"))] = 0.001
        self.grasp_servo = CartesianServo(self.experiment.arms.arms, guard)
        self.grasp_servo.clearance_limit = 0.0005

    def routing_feedback(self, handle, fixture_id, observation, direction, min_sweep, *, height_range_m=None):
        return super().routing_feedback(handle, fixture_id, observation, direction, min_sweep,
                                        height_range_m=height_range_m)

    def hold_command(self):
        command = super().hold_command()
        command["finger_bias_N"] = [0.0, command["finger_bias_N"][0]]
        return command

    def _set_targets(self, command):
        values = {**command, "finger_bias_N": [command["finger_bias_N"][1]]}
        super()._set_targets(values)

    def grasp_goal(self, goal):
        handle = GraspHandle(**{k: goal[k] for k in ("cable_id", "material_s_m", "arm", "mode", "end", "local_point_m") if k in goal})
        if not ((handle.arm == 1 and handle.end == 1 and handle.mode == "connector") or
                (handle.arm == 0 and handle.mode == "bare")):
            raise ValueError("MAIN_CONNECTOR_OR_HELPER_BARE_GRASP_REQUIRED")
        return handle

    def grasp_plan(self, handle):
        r = self.experiment
        poses = r.asset.state.body_q.numpy()
        if handle.mode == "connector":
            plug = poses[r.asset.plug_bodies[1]]
            point = plug[:3] + rotate(plug[3:], handle.local_point_m)
            tangent = rotate(plug[3:], [0, 0, 1])
            rotation = _hand_rotation(tangent)
            jaw = rotate(rotation, [0, 1, 0])
            half = np.asarray(r.asset.specs[1]["dimensions_m"]["housing"]) / 2
            width = float(np.abs(rotate(plug[3:], np.eye(3)) @ jaw) @ half)
        else:
            index = int(np.clip(np.searchsorted(r.asset.rest_s, handle.material_s_m, side="right") - 1, 0, len(r.asset.lengths) - 1))
            pose = poses[r.asset.rod_bodies[index]]
            along = handle.material_s_m - r.asset.rest_s[index] - r.asset.lengths[index] / 2
            point = pose[:3] + rotate(pose[3:], [0, 0, along])
            rotation = _hand_rotation(rotate(pose[3:], [0, 0, 1]))
            if getattr(self, "helper_parallel_to_main", False):
                main_rotation = np.asarray(r.arms.tcp(1, r.asset.state)[3:]).copy()
                current_rotation = np.asarray(r.arms.tcp(0, r.asset.state)[3:])
                flipped = multiply(main_rotation, [0, 0, 1, 0])
                rotation = max((main_rotation, flipped), key=lambda q: abs(float(np.dot(q, current_rotation))))
            width = float(r.asset.radii[index])
        target = np.r_[point, rotation]
        target[2] = max(target[2], r.bench.top + 0.010)
        if not hasattr(self, "grasp_servo"):
            self._install_grasp_servo()
        return {
            "pose": target, "point_m": point, "open_m": min(0.035, width + 0.007),
            "closed_m": max(0.0005, width - 0.00025), "clearance_m": 0.035,
            "minimum_tcp_z": r.bench.top + 0.010,
        }

    def measure(self, handle, observation):
        r = self.experiment
        if handle.mode == "connector":
            result = super().measure(handle, observation)
            material_bodies = [r.asset.plug_bodies[1]]
        else:
            index = int(np.clip(np.searchsorted(r.asset.rest_s, handle.material_s_m, side="right") - 1, 0, len(r.asset.lengths) - 1))
            pose = r.asset.state.body_q.numpy()[r.asset.rod_bodies[index]]
            along = handle.material_s_m - r.asset.rest_s[index] - r.asset.lengths[index] / 2
            point = pose[:3] + rotate(pose[3:], [0, 0, along])
            tcp = np.asarray(observation["tcp"][0])
            # A pad can cover several short rods. Include rods intersecting a
            # 12 mm rest-coordinate neighborhood; distant loops remain
            # unintended contact even when they are spatially close.
            local = np.flatnonzero((r.asset.rest_s[:-1] <= handle.material_s_m + 0.012) &
                                   (r.asset.rest_s[1:] >= handle.material_s_m - 0.012))
            material_bodies = [r.asset.rod_bodies[i] for i in local]
            loads = r.pad_loads(material_bodies)[0]
            result = {"cable_id": handle.cable_id, "material_s_m": handle.material_s_m, "point_m": point.tolist(),
                      "relative_point_m": rotate(inverse(tcp[3:]), point - tcp[:3]).tolist(),
                      "grasp_valid": min(loads) > 0.03 and np.linalg.norm(point - tcp[:3]) < 0.025,
                      "pad_count": sum(x > 0.03 for x in loads), "pad_loads_N": loads}
        contacts = r.asset.contacts
        n = int(contacts.rigid_contact_count.numpy()[0])
        s0, s1 = contacts.rigid_contact_shape0.numpy()[:n], contacts.rigid_contact_shape1.numpy()[:n]
        from _y_board_press_scene import contact_geometry  # noqa: PLC0415

        _, _, depth = contact_geometry(r.asset.model, r.asset.state.body_q.numpy(), contacts)
        material = np.isin(r.shape_body_cpu[s0], material_bodies) | np.isin(r.shape_body_cpu[s1], material_bodies)
        depths = []
        for pad in r.arms.arms[handle.arm].pads:
            mask = material & ((s0 == pad) | (s1 == pad))
            depths.append(float(depth[mask].max()) if np.any(mask) else None)
        result["pad_depths_m"] = depths
        if handle.mode == "connector":
            result["pad_loads_N"] = observation["main_connector_pad_loads_N"]
            result["unintended_material_pad_loads_N"] = r.pad_loads(r.asset.rod_bodies)[1]
        else:
            other = [body for body in r.asset.rod_bodies + r.asset.plug_bodies if body not in material_bodies]
            result["unintended_material_pad_loads_N"] = r.pad_loads(other)[0]
        return result

    def register_grasp(self, handle, measurement):
        self.grasps[handle] = measurement
        if handle.arm == 1:
            self.local_state.main_grasped = True

    def gripper(self, command, index, *, close):
        if index == 0 and not close:
            target = np.asarray(command["joint_targets"][index]).copy()
            target[-2:] += np.clip(0.035 - target[-2:], -0.03 / 60, 0.03 / 60)
            command["joint_targets"][index] = target.tolist()
            return
        if index != 1 or not close:
            raise ValueError("UNSUPPORTED_GRIPPER_OPERATION")
        target = np.asarray(command["joint_targets"][index]).copy()
        target[-2:] = np.maximum(0.0015, target[-2:] - 0.012 / 60)
        command["joint_targets"][index] = target.tolist()
        command["finger_bias_N"][1] = 15.0

    def move(self, command, index, target, dt, *, opening=None, speed=0.035, minimum_tcp_z=None,
             preview_measured_fingers=False, **kwargs):
        if type(getattr(self, "_skill_owner", None)).__name__ == "RouteCable":
            return super().move(command, index, target, dt, opening=opening, speed=speed)
        r = self.experiment
        r.arms.measure(r.asset.state)
        joints = r.arms.measured_q.numpy()[r.arms.coordinates].reshape(2, 9)
        for arm, q in zip(r.arms.arms, joints, strict=True):
            set_joints(arm, q)
        current = np.asarray(r.arms.tcp(index, r.asset.state))
        target = np.asarray(target, dtype=float).copy()
        if minimum_tcp_z is not None:
            target[2] = max(target[2], minimum_tcp_z)
        guide = target
        owner = getattr(self, "_skill_owner", None)
        if isinstance(owner, MoveTo):
            key = (owner.instance_id, index)
            if not hasattr(self, "_move_nominals"):
                self._move_nominals = {}
            nominal = self._move_nominals.setdefault(key, current.copy())
            delta = target[:3] - nominal[:3]
            if np.linalg.norm(nominal[:3] - current[:3]) < 0.03:
                nominal[:3] += delta * min(1.0, speed * dt / max(np.linalg.norm(delta), 1e-12))
            rotation_error = 2 * np.arccos(np.clip(abs(nominal[3:] @ target[3:]), 0, 1))
            nominal[3:] = slerp(nominal[3:], target[3:], min(1.0, 0.35 * dt / max(rotation_error, 1e-12)))
            guide = nominal
        before = self.hold_command()
        width = before["joint_targets"][index][-1] if opening is None else opening
        try:
            r.arms.command(index, guide, width, uniform_rate=True, dt=dt)
            values = r.arms.targets[index].copy()
        finally:
            self._set_targets(before)
        preview = values.copy()
        if preview_measured_fingers:
            # Fingers are controlled independently and can be stopped by an
            # object before reaching their commanded closing positions. Preview
            # the arm with measured finger geometry, then check it again at the
            # next control step; retain the independently generated command.
            preview[7:] = joints[index][7:]
        depth, pair = self.grasp_servo.interval_clearance(index, joints[index], preview)
        set_joints(r.arms.arms[index], joints[index])
        command["joint_targets"][index] = values.tolist()
        error = float(np.linalg.norm(current[:3] - target[:3]))
        angle = float(2 * np.arccos(np.clip(abs(current[3:] @ target[3:]), 0, 1)))
        blocked = depth > self.grasp_servo.clearance_limit
        if blocked:
            command["joint_targets"][index] = before["joint_targets"][index]
        return {"arrived": error < 0.003 and angle < 0.08, "blocked": blocked,
                "position_error_m": error, "orientation_error_rad": angle,
                "collision": {"depth_m": depth, "pair": pair} if blocked else None}




def execute(r, observe, output, *, resume=None):
    context = FixedEndContext(r)
    dt = 1 / 60
    with (output / "actions.jsonl").open("w", buffering=1) as stream:
        def run(skill, goal, name):
            action = skill.start(context, goal)
            main_lost_s = 0.0
            helper_lost_s = 0.0
            while True:
                o = context.observe()
                if name != "grasp" and handle in context.grasps:
                    measured = context.measure(handle, o)
                    drift = np.linalg.norm(np.asarray(measured["relative_point_m"]) - np.asarray(context.grasps[handle]["relative_point_m"]))
                    main_lost_s = 0.0 if measured["grasp_valid"] and drift < 0.015 else main_lost_s + dt
                    if main_lost_s > 0.15 and action.pending is None:
                        action.fail(context, "MAIN_CONNECTOR_GRASP_LOST")
                held_helper = next((h for h in context.grasps if h.arm == 0 and h.mode == "bare"), None)
                if name not in ("helper_grasp", "helper_release") and held_helper is not None:
                    measured_helper = context.measure(held_helper, o)
                    helper_drift = np.linalg.norm(np.asarray(measured_helper["relative_point_m"]) -
                                                  np.asarray(context.grasps[held_helper]["relative_point_m"]))
                    helper_lost_s = 0.0 if measured_helper["grasp_valid"] and helper_drift < 0.015 else helper_lost_s + dt
                    if helper_lost_s > 0.15 and action.pending is None:
                        action.fail(context, "HELPER_GRASP_LOST")
                result = action.tick(context, o, dt)
                stream.write(json.dumps({"time_s": r.time, "skill": name, "phase": result.phase_id,
                                         "status": result.status.value, "reason": result.reason,
                                         "metrics": result.metrics}, allow_nan=False,
                                        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()) + "\n")
                if r.frame % 60 == 0:
                    print(json.dumps({"time_s": r.time, "skill": name, "phase": result.phase_id,
                                      "status": result.status.value, "reason": result.reason}), flush=True)
                if result.status != SkillStatus.RUNNING:
                    return result
                context.apply(result.command, dt)
                context.advance(dt)
                observe(name + ":" + result.phase_id)

        handle = GraspHandle("z_harness", float(sum(r.asset.lengths)), 1, "connector", 1, tuple(r.grasp_local))
        helper = None
        if resume is not None:
            observation = context.observe()
            measured = context.measure(handle, observation)
            reference = np.asarray(resume["main_grasp_reference_m"])
            drift = float(np.linalg.norm(np.asarray(measured["relative_point_m"]) - reference))
            if not measured["grasp_valid"] or drift >= 0.015:
                return {"stage": "cold_resume", "reason": "MAIN_GRASP_NOT_PRESERVED", "relative_slip_m": drift}
            context.register_grasp(handle, {**measured, "relative_point_m": reference.tolist()})
            if "completed_press" in resume:
                from fixed_cable_y_insert import finish_post_y_pull  # noqa: PLC0415

                context._install_grasp_servo()
                metrics = resume["route_metrics"]
                route_info = {"status": "DONE", "metrics": metrics}
                required_sweep = float(metrics.get("verification", {}).get("required_sweep_rad", np.pi / 3))
                return finish_post_y_pull(context, run, handle, route_info, "clockwise", required_sweep,
                                          metrics.get("preseat_plan"), resume["completed_press"])
            if "helper_material_s_m" in resume:
                helper = GraspHandle("z_harness", resume["helper_material_s_m"], 0, "bare")
                measured_helper = context.measure(helper, observation)
                print(json.dumps({"phase": "cold_resume_helper_check", "time_s": r.time,
                                  "pad_loads_N": [float(x) for x in measured_helper["pad_loads_N"]],
                                  "grasp_valid": bool(measured_helper["grasp_valid"])}), flush=True)
                helper_reference = np.asarray(resume["helper_grasp_reference_m"])
                helper_drift = np.linalg.norm(np.asarray(measured_helper["relative_point_m"]) - helper_reference)
                if not measured_helper["grasp_valid"] or helper_drift >= 0.015:
                    return {"stage": "cold_resume", "reason": "HELPER_GRASP_NOT_PRESERVED",
                            "relative_slip_m": float(helper_drift)}
                context.register_grasp(helper, {**measured_helper, "relative_point_m": helper_reference.tolist()})
                context._install_grasp_servo()
                context.helper_parallel_to_main = bool(resume.get("helper_parallel_to_main", False))
                closer = float(resume.get("helper_regrasp_closer_m", 0.0))
                if closer > 0:
                    new_s = min(helper.material_s_m + closer, handle.material_s_m - 0.05)
                    release = run(GripperOperation(), {"arm": 0, "operation": "open", "timeout_s": 10},
                                  "helper_release")
                    if release.status != SkillStatus.DONE:
                        return {"stage": "helper_release", "reason": release.reason}
                    context.unregister_grasp(helper)
                    helper = GraspHandle("z_harness", new_s, 0, "bare")
                    grasp = run(GraspCable(), {"cable_id": helper.cable_id, "material_s_m": helper.material_s_m,
                                "arm": 0, "mode": "bare", "timeout_s": 60}, "helper_grasp")
                    if grasp.status != SkillStatus.DONE:
                        return {"stage": "helper_grasp", "reason": grasp.reason,
                                "helper_material_s_m": helper.material_s_m}
            route = SimpleNamespace(status=SkillStatus.FAILED, metrics=resume["route_metrics"])
            from fixed_cable_y_insert import execute_insert  # noqa: PLC0415

            return execute_insert(context, run, handle, output, route, observe, "clockwise", helper=helper,
                                  align_before_press=helper is not None,
                                  continue_horizontal_press=resume.get("continue_horizontal_press"))
        grasp = run(GraspCable(), {"cable_id": handle.cable_id, "material_s_m": handle.material_s_m,
                    "arm": 1, "mode": "connector", "end": 1, "local_point_m": handle.local_point_m,
                    "timeout_s": 60}, "grasp")
        if grasp.status != SkillStatus.DONE:
            return {"stage": "grasp", "reason": grasp.reason, "grasp": {"status": grasp.status.value, "metrics": grasp.metrics}}
        tighten = run(GripperOperation(), {"arm": 1, "operation": "close", "timeout_s": 5}, "tighten_grasp")
        if tighten.status != SkillStatus.DONE:
            return {"stage": "tighten_grasp", "reason": tighten.reason, "grasp": {"status": grasp.status.value, "metrics": grasp.metrics}}
        direction = "clockwise"
        goal = {"handle": handle, "fixture_id": "PEG", "y_fixture_id": "Y1", "direction": direction,
                "min_sweep_rad": math.pi / 2,
                "y_pre_clearance_m": 0.018,
                "route_tool_level_with_peg_top": True,
                "route_radii_m": (0.06, 0.08, 0.10),
                "allow_helper_adjustment": True,
                "edge_warning_only": True,
                "speed_m_s": 0.015, "slip_limit_m": 0.015,
                "require_peg_contact": True, "timeout_s": 240}
        (output / "route_goal.json").write_text(json.dumps({k: v for k, v in goal.items() if k != "handle"}, indent=2) + "\n")
        route = run(RouteCable(), goal, "route")
        if route.status != SkillStatus.DONE:
            return {"stage": "route", "reason": route.reason, "route": {"status": route.status.value, "metrics": route.metrics}}
        from fixed_cable_y_insert import execute_insert  # noqa: PLC0415

        return execute_insert(context, run, handle, output, route, observe, direction)
