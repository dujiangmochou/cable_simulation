# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a physical connector grasp on a seeded random Z-harness placement."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from _grasp_bc_recording import GraspAttemptRecorder
from _harness_scene import DEFAULT_CONFIG, Experiment
from fixed_cable_route_y_controller import FixedEndContext

from cable_sim.examples.cable._physical_workcell import CartesianServo
from cable_sim.skills import GraspCable, SkillOutcome, SkillStatus
from cable_sim.skills._harness_route_guard import HarnessRouteGuard


class RandomHarnessGraspContext(FixedEndContext):
    """Adapt the physical grasp action to the loose Z-harness connector.

    The selected connector and robot are end 1 and arm 1. Feedback is ground
    truth from the simulation; no attachment or kinematic reset is used.
    """

    supported_skills = frozenset({"GraspCable"})

    def __init__(self, experiment):
        self.experiment = experiment
        self.local_state = SimpleNamespace(main_grasped=False)
        self.stage_catalog = ()
        self._observation = None
        self.grasps = {}
        self._applied_time = None

    def _install_grasp_servo(self):
        self.grasp_servo = CartesianServo(self.experiment.arms.arms, HarnessRouteGuard(self.experiment))
        self.grasp_servo.clearance_limit = 0.0005

    def grasp_goal(self, goal):
        handle = super().grasp_goal(goal)
        e = self.experiment
        if handle.cable_id != "z_harness" or handle.mode != "connector" or handle.arm != 1 or handle.end != 1:
            raise ValueError("EXPECTED_HARNESS_MAIN_CONNECTOR")
        if abs(handle.material_s_m - float(sum(e.asset.lengths))) > 1e-7:
            raise ValueError("INVALID_MATERIAL_COORDINATE")
        if any(spec.get("type") != "usb_c" for spec in e.asset.specs):
            raise ValueError("TYPE_C_TO_TYPE_C_REQUIRED")
        if not np.allclose(handle.local_point_m, e.grasp_local, atol=1e-9, rtol=0):
            raise ValueError("UNSUPPORTED_CONNECTOR_GRASP_POINT")
        length = float(e.asset.specs[1]["dimensions_m"]["housing"][2])
        if not -length < handle.local_point_m[2] < 0:
            raise ValueError("GRASP_POINT_OUTSIDE_HOUSING")
        return handle

    def measure(self, handle, observation):
        """Report loaded housing proxies separately from other cable material."""
        result = super().measure(handle, observation)
        e = self.experiment
        if not getattr(e, "grasp_only", False):
            return result
        asset = e.asset
        spec = asset.specs[1]
        size = np.asarray(spec["dimensions_m"]["housing"], dtype=float)
        housing = []
        for shape, proxy in zip(asset.plug_shapes[1], spec["collision"], strict=True):
            if (proxy["shape"] == "box"
                    and np.allclose(proxy["center_m"], [0, 0, -size[2] / 2], atol=1e-8, rtol=0)
                    and np.allclose(proxy["half_extents_m"], size / 2, atol=1e-8, rtol=0)
                    and np.allclose(proxy.get("quaternion_xyzw", [0, 0, 0, 1]), [0, 0, 0, 1], atol=1e-8, rtol=0)):
                housing.append(shape)
        if not housing:
            result["housing_pad_loads_N"] = None
            result["non_housing_material_pad_loads_N"] = None
            return result
        first, second, load = e.contact_snapshot()
        bodies = e.shape_body_cpu
        material = asset.rod_bodies + asset.plug_bodies
        target_loads, other_loads = [], []
        for pad in e.arms.arms[1].pads:
            pair = ((first == pad) & np.isin(bodies[second], material)) | (
                (second == pad) & np.isin(bodies[first], material)
            )
            target = np.isin(first, housing) | np.isin(second, housing)
            target_loads.append(float(load[pair & target].sum()))
            other_loads.append(float(load[pair & ~target].sum()))
        result["housing_pad_loads_N"] = target_loads
        result["non_housing_material_pad_loads_N"] = other_loads
        return result


def random_scene(config, seed):
    """Select a loose, ungrasped initial placement without changing geometry."""
    if config.get("initialization", {}).get("kind") != "random_spatial_bights":
        raise ValueError("RANDOM_SPATIAL_BIGHTS_REQUIRED")
    config["seed"] = seed
    config["initialization"]["start_policy"] = "settle_then_grasp"
    config["pregrasp_start"] = False
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scene-mode", choices=("routing", "grasp_only"), default="routing")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--segments", type=int, default=192)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--substeps", type=int, default=32)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--grasp-local-z-m", type=float, default=-0.014, help="Axial housing grasp point [m]")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--record-bc-attempt", action="store_true", help="Record aligned diagnostic frames and commands")
    parser.add_argument("--camera-rig", type=Path, help="Optional camera rig used for BC recording")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be a new or empty directory")
    if (
        args.settle_seconds < 0
        or args.timeout_seconds <= 0
        or not math.isfinite(args.settle_seconds + args.timeout_seconds)
    ):
        parser.error("durations must be finite, with a positive timeout and nonnegative settle time")
    if min(args.segments, args.iterations, args.substeps) <= 0:
        parser.error("segments, iterations and substeps must be positive")
    if not math.isfinite(args.grasp_local_z_m) or not -0.017 <= args.grasp_local_z_m <= -0.001:
        parser.error("grasp-local-z-m must lie within the USB-C housing")
    args.output.mkdir(parents=True, exist_ok=True)
    args.video = False
    args.pad_model = "stock"
    args.joint_linear_stiffness = 1e6
    args.rigid_block_dim = 32
    args.cameras = args.camera_rig or (
        Path(__file__).resolve().parents[1] / "src/cable_sim/configs/skills/grasp_bc_camera.json"
        if args.record_bc_attempt else None
    )
    config = random_scene(json.loads(args.scene.read_text()), args.seed)
    config["scene_mode"] = args.scene_mode
    config["main_grasp_local_m"] = [0.0, 0.0, args.grasp_local_z_m]
    dt = 1 / 60
    report = {"seed": args.seed, "status": "ERROR", "success": False, "gt_started": False}
    experiment = None
    recorder = None
    try:
        experiment = Experiment(config, args)
        context = RandomHarnessGraspContext(experiment)
        command = context.hold_command()
        command["finger_bias_N"][1] = 0.0
        context._set_targets(command)
        auxiliary_target = np.asarray(command["joint_targets"][0]).copy()
        experiment.arms.measure(experiment.asset.state)
        auxiliary_initial = experiment.arms.measured_q.numpy()[experiment.arms.coordinates].reshape(2, 9)[0].copy()
        report["robot_initial_state"] = experiment.arms.measured_q.numpy()[experiment.arms.coordinates].reshape(2, 9)[1].tolist()
        report["auxiliary_arm_initial_state"] = auxiliary_initial.tolist()
        report["control_dt"] = dt
        auxiliary_tcp = np.asarray(experiment.arms.tcp(0, experiment.asset.state)).copy()
        auxiliary_drift = {
            "max_arm_joint_displacement_rad": 0.0, "max_finger_displacement_m": 0.0,
            "max_tcp_translation_m": 0.0, "max_tcp_angle_rad": 0.0,
        }
        max_penetration_m = 0.0

        def measure_collision():
            nonlocal max_penetration_m
            from _y_board_press_scene import contact_geometry  # noqa: PLC0415

            asset = experiment.asset
            s0, s1, depth = contact_geometry(asset.model, asset.state.body_q.numpy(), asset.contacts)
            if not np.isfinite(depth).all():
                raise RuntimeError("NONFINITE_CONTACT_GEOMETRY")
            body = experiment.shape_body_cpu
            cable_bodies = asset.rod_bodies + asset.plug_bodies
            # Neighboring cable cells are represented by overlapping proxies;
            # their self contacts are not robot/environment collisions.
            cable0 = np.isin(body[s0], cable_bodies)
            cable1 = np.isin(body[s1], cable_bodies)
            relevant = ~(cable0 & cable1)
            if np.any(relevant):
                max_penetration_m = max(max_penetration_m, float(depth[relevant].max()))

        def measure_auxiliary():
            experiment.arms.measure(experiment.asset.state)
            joints = experiment.arms.measured_q.numpy()[experiment.arms.coordinates].reshape(2, 9)[0]
            tcp = np.asarray(experiment.arms.tcp(0, experiment.asset.state))
            if not np.isfinite(joints).all() or not np.isfinite(tcp).all():
                raise RuntimeError("NONFINITE_AUXILIARY_STATE")
            auxiliary_drift["max_arm_joint_displacement_rad"] = max(
                auxiliary_drift["max_arm_joint_displacement_rad"], float(np.max(np.abs(joints[:7] - auxiliary_initial[:7])))
            )
            auxiliary_drift["max_finger_displacement_m"] = max(
                auxiliary_drift["max_finger_displacement_m"], float(np.max(np.abs(joints[7:] - auxiliary_initial[7:])))
            )
            auxiliary_drift["max_tcp_translation_m"] = max(
                auxiliary_drift["max_tcp_translation_m"], float(np.linalg.norm(tcp[:3] - auxiliary_tcp[:3]))
            )
            auxiliary_drift["max_tcp_angle_rad"] = max(
                auxiliary_drift["max_tcp_angle_rad"],
                float(2 * np.arccos(np.clip(abs(float(tcp[3:] @ auxiliary_tcp[3:])), 0, 1))),
            )

        for _ in range(round(args.settle_seconds / dt)):
            command = context.hold_command()
            context.apply(command, dt)
            context.advance(dt)
            measure_auxiliary()
            if experiment.grasp_only:
                measure_collision()
        report["typec_initial_pose"] = experiment.asset.state.body_q.numpy()[experiment.asset.plug_bodies[1]].tolist()
        report["grasp_target"] = {"cable_id": "z_harness", "end": 1,
                                  "material_s_m": float(sum(experiment.asset.lengths)),
                                  "local_point_m": experiment.grasp_local.tolist()}
        report["gt_started"] = True
        action = GraspCable().start(
            context,
            {
                "cable_id": "z_harness",
                "material_s_m": float(sum(experiment.asset.lengths)),
                "arm": 1,
                "mode": "connector",
                "end": 1,
                "local_point_m": experiment.grasp_local.tolist(),
                "timeout_s": args.timeout_seconds,
            },
        )
        if args.record_bc_attempt:
            recorder = GraspAttemptRecorder(args.output, capture_hz=experiment.cameras.rig["capture_hz"])
        with (args.output / "actions.jsonl").open("w", buffering=1) as stream:
            while True:
                observation = context.observe()
                camera_row = experiment.cameras.capture(phase=action.phase) if recorder is not None else None
                result = action.tick(context, observation, dt)
                row = {
                    "time_s": context.time,
                    "phase": result.phase_id,
                    "status": result.status.value,
                    "reason": result.reason,
                    "metrics": result.metrics,
                }
                stream.write(json.dumps(row, allow_nan=False, default=lambda x: np.asarray(x).tolist()) + "\n")
                if not np.array_equal(result.command["joint_targets"][0], auxiliary_target):
                    raise RuntimeError("AUXILIARY_HOLD_TARGET_CHANGED")
                context.apply(result.command, dt)
                if recorder is not None and camera_row is not None:
                    recorder.append(observation, context.hold_command(), result.phase_id, camera_row)
                context.advance(dt)
                measure_auxiliary()
                if experiment.grasp_only:
                    measure_collision()
                if result.status != SkillStatus.RUNNING:
                    skill_grasped = result.status == SkillStatus.DONE and result.outcome == SkillOutcome.GRASPED
                    report.update(
                        status=result.status.value,
                        outcome=result.outcome.value if result.outcome else None,
                        reason=result.reason,
                        metrics=result.metrics,
                        skill_grasped=skill_grasped,
                        # The standalone grasp-only runner has no independent
                        # post-lift hold, collision, and target-region audit yet.
                        success=skill_grasped and not experiment.grasp_only,
                    )
                    if experiment.grasp_only and skill_grasped:
                        samples = []
                        closed_samples = []
                        # Hold the applied joint and force targets for a further
                        # half second of simulation, with no attachments.
                        for _ in range(30):
                            observation = context.observe()
                            measurement = context.measure(action.handle, observation)
                            samples.append(measurement)
                            camera_row = experiment.cameras.capture(phase="VERIFY_HOLD") if recorder else None
                            hold = context.hold_command()
                            closed_samples.append(
                                max(observation["joint_q"][1][7:]) < 0.025
                                and max(hold["joint_targets"][1][7:]) < 0.025
                            )
                            if not np.array_equal(hold["joint_targets"][0], auxiliary_target):
                                raise RuntimeError("AUXILIARY_HOLD_TARGET_CHANGED")
                            context.apply(hold, dt)
                            if recorder and camera_row is not None:
                                recorder.append(observation, context.hold_command(), "VERIFY_HOLD", camera_row)
                            context.advance(dt)
                            measure_auxiliary()
                            measure_collision()
                        measurements = [*samples, context.measure(action.handle, context.observe())]
                        available = all(m.get("housing_pad_loads_N") is not None for m in measurements)
                        target = available and all(
                            min(m["housing_pad_loads_N"]) > 0.3
                            and max(m["non_housing_material_pad_loads_N"]) <= 0.03
                            and np.linalg.norm(m["relative_point_m"]) < 0.008
                            for m in measurements
                        )
                        lift = all(
                            m["point_m"][2] - action.lift_origin[2] >= 0.008
                            and m["point_m"][2] >= experiment.bench.top + 0.008
                            for m in measurements
                        )
                        stable = all(closed_samples) and all(
                            m["grasp_valid"]
                            and np.linalg.norm(np.asarray(m["relative_point_m"]) - action.reference) < 0.005
                            for m in measurements
                        )
                        aux = (auxiliary_drift["max_arm_joint_displacement_rad"] < 0.01
                               and auxiliary_drift["max_finger_displacement_m"] < 0.001
                               and auxiliary_drift["max_tcp_translation_m"] < 0.005
                               and auxiliary_drift["max_tcp_angle_rad"] < 0.05)
                        checks = {"correct_grasp": bool(target), "lift": bool(lift), "stable_hold": bool(stable),
                                  "valid_physics": bool(max_penetration_m < 0.002), "auxiliary_stable": bool(aux)}
                        report["verification"] = {**checks, "max_penetration_m": max_penetration_m,
                                                  "max_penetration_limit_m": 0.002,
                                                  "hold_seconds": 30 * dt, "housing_proxy_available": available,
                                                  "auxiliary_limits": {"joint_rad": 0.01, "finger_m": 0.001,
                                                                       "tcp_translation_m": 0.005, "tcp_angle_rad": 0.05}}
                        report["verification"].update(
                            min_housing_pad_load_N=min(min(m["housing_pad_loads_N"]) for m in measurements)
                            if available else None,
                            max_non_housing_pad_load_N=max(max(m["non_housing_material_pad_loads_N"]) for m in measurements)
                            if available else None,
                            min_lift_m=min(m["point_m"][2] - action.lift_origin[2] for m in measurements),
                            min_target_height_above_table_m=min(m["point_m"][2] - experiment.bench.top for m in measurements),
                            max_relative_slip_m=max(float(np.linalg.norm(np.asarray(m["relative_point_m"]) - action.reference))
                                                    for m in measurements),
                            max_target_tcp_distance_m=max(float(np.linalg.norm(m["relative_point_m"])) for m in measurements),
                            target_tcp_distance_limit_m=0.008,
                            gripper_closed_during_hold=all(closed_samples),
                        )
                        report["success"] = all(checks.values())
                        report["reason"] = "" if report["success"] else "PHYSICAL_VERIFICATION_FAILED"
                        (args.output / "success.json").write_text(json.dumps(checks, indent=2) + "\n")
                    break
                if context.time > args.settle_seconds + args.timeout_seconds + 20:
                    raise RuntimeError("HARD_SIMULATION_TIME_LIMIT")
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if recorder is not None:
            recorder.close()
        if experiment is not None:
            if experiment.cameras is not None:
                experiment.cameras.close()
            experiment.history_stream.close()
            report["time_s"] = experiment.time
            if "auxiliary_drift" in locals():
                report["auxiliary_drift"] = auxiliary_drift
        (args.output / "grasp_report.json").write_text(
            json.dumps(report, indent=2, default=lambda x: np.asarray(x).tolist()) + "\n"
        )
    print(json.dumps(report, default=lambda x: np.asarray(x).tolist()), flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
