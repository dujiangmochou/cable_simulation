# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the approved fixed-end Y/peg state with live VBD dynamics."""

import argparse
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from _single_peg_scene import SinglePegExperiment

from cable_sim._routing_geometry import Y_CLIP_ROOTS
from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAssetConfig, _cpu_graphs_available
from cable_sim.examples.cable._routing_dynamic import DynamicArms
from cable_sim.routing import RoutingBench, RoutingLayout

ROOT = Path(__file__).resolve().parents[1]


class ApprovedExperiment(SinglePegExperiment):
    """Build the exact approved zero-step scene and preserve its plastic state."""

    def __init__(self, preview, device, *, helper_y_reference_drive=False, y_surface_ke_n_m=None,
                 cable_surface_ke_n_m=None):
        Y_CLIP_ROOTS["Y-Clip-v1-slot3p0"] = ROOT / "src/cable_sim/assets/user_y_clip_v1_slot3p0"
        source = json.loads((preview / "scene.json").read_text())
        if y_surface_ke_n_m is not None:
            fixture = next(item for item in source["layout"]["fixtures"] if item["id"] == "Y1")
            fixture["contact"]["ke_N_m"] = float(y_surface_ke_n_m)
        points_file = preview / "initial_points.json"
        if points_file.exists():
            points = np.asarray(json.loads(points_file.read_text()))
        else:
            placement = json.loads((preview / "report.json").read_text())["placement"]
            points = np.asarray(placement["resolved_points_world_m"])
        self.bench = RoutingBench(RoutingLayout(source["layout"]))
        cable = CableAssetConfig.load(preview / "cable.json")
        homes = [
            np.r_[[-0.25, 0.15, self.bench.top + 0.28], [1, 0, 0, 0]],
            np.r_[[0.24, 0.10, self.bench.top + 0.28], [1, 0, 0, 0]],
        ]
        helper_drive = ({"helper_finger_stiffness": source["helper_finger_stiffness_N_m"],
                         "helper_finger_damping": source["helper_finger_damping_Ns_m"]}
                        if helper_y_reference_drive else {})
        self.arms = DynamicArms(source["robot_bases_m"], homes, openings=(0.035, 0.035),
                                main_finger_bias_limit=15.0, **helper_drive)
        self.asset = CableLibrary(ROOT / "src/cable_sim/configs/cable_templates").create(
            cable, initial_points=points, modes=["kinematic", "dynamic"], ground=False,
            fixtures=[self.bench, self.arms], device=device,
        )
        self.arms.bind(self.asset.model)
        expected = np.load(preview / "initial_state.npz")
        for name, actual in (
            ("body_q", self.asset.state.body_q.numpy()),
            ("body_qd", self.asset.state.body_qd.numpy()),
            ("cosserat_plastic", self.asset.state.vbd.cosserat_plastic.numpy()),
        ):
            if actual.shape != expected[name].shape or not np.allclose(actual, expected[name], atol=1e-6, rtol=1e-6):
                raise ValueError("APPROVED_STATE_MISMATCH:" + name)
        self.initial_points = points
        self.helper_anchor_reference = points[0].copy()
        self.grasp_local = np.array([0.0, 0.0, -0.009])
        self.shape_body_cpu = self.asset.model.shape_body.numpy()
        if cable_surface_ke_n_m is not None:
            stiffness = self.asset.model.shape_material_ke.numpy()
            stiffness[np.isin(self.shape_body_cpu, self.asset.rod_bodies)] = cable_surface_ke_n_m
            self.asset.model.shape_material_ke.assign(stiffness)
        self.physical_task = SimpleNamespace(sequence=(), main_grasped=False)
        self.time, self.frame, self.history, self.recording = 0.0, 0, [], []
        self.substeps, self.control_dt = int(cable.data["simulation"]["substeps"]), 1 / 60
        self.dt = self.control_dt / self.substeps
        self.config = source
        self.graph = None
        self.advance_wall_s, self.max_contacts, self.max_body_contacts = 0.0, 0, 0
        self.capture_supported = self.asset.model.device.is_cuda or _cpu_graphs_available()

    def observe(self, phase, errors):
        row = super().observe(phase, errors)
        row["phase"] = phase
        row["fixed_connector_pose_m"] = self.asset.state.body_q.numpy()[self.asset.plug_bodies[0]].tolist()
        row["free_connector_pose_m"] = self.asset.state.body_q.numpy()[self.asset.plug_bodies[1]].tolist()
        a = self.asset
        n = int(a.contacts.rigid_contact_count.numpy()[0])
        s0, s1, loads = self.contact_snapshot()
        if "Y1" in self.bench.shapes:
            fixture = self.bench.shapes["Y1"]
            mask = ((s0 == fixture) & np.isin(self.shape_body_cpu[s1], a.rod_bodies)) | (
                (s1 == fixture) & np.isin(self.shape_body_cpu[s0], a.rod_bodies)
            )
            normal = a.contacts.rigid_contact_normal.numpy()[:n]
            force = a.solver.body_body_contact_lambda.numpy()[:n]
            tangent = force - np.sum(force * normal, axis=1)[:, None] * normal
            row["y_normal_load_N"] = float(loads[mask].sum())
            row["y_tangential_load_N"] = float(np.linalg.norm(tangent[mask], axis=1).sum())
            row["y_contact_count"] = int(mask.sum())
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, default=ROOT / "inputs/routing/fixed_y_peg")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--resume-from", type=Path, help="Cold-resume a saved route state for helper and Y press")
    parser.add_argument("--resume-held-helper", action="store_true", help="Restore a previously verified helper grasp")
    parser.add_argument("--resume-post-y-pull", action="store_true",
                        help="Cold-resume the final main-arm pull after a successful Y press")
    parser.add_argument("--helper-regrasp-closer-m", type=float, default=0.0,
                        help="Move the helper grasp toward the held connector in rest coordinates")
    parser.add_argument("--helper-parallel-to-main", action="store_true",
                        help="Orient the helper gripper parallel to the main gripper when regrasping")
    parser.add_argument("--helper-y-reference-drive", action="store_true",
                        help="Use the standalone Y press helper finger drive and held target")
    parser.add_argument("--continue-horizontal-press", action="store_true",
                        help="Cold-resume a previously recorded Y horizontal press")
    parser.add_argument("--y-surface-ke-n-m", type=float, help="Override only Y1 surface stiffness in N/m")
    parser.add_argument("--cable-surface-ke-n-m", type=float, help="Override cable rod surface stiffness in N/m")
    parser.add_argument("--keep-pulling-until-seated", action="store_true",
                        help="Continue horizontal Y press until seated or another guard fails")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Stop after the held cable is aligned above the Y slot")
    parser.add_argument("--helper-distance-m", type=float, default=0.12,
                        help="Rest-length distance from the connector to the helper grasp")
    args = parser.parse_args()
    if not 0.10 <= args.helper_distance_m <= 0.15:
        parser.error("--helper-distance-m must be between 0.10 and 0.15")
    if args.y_surface_ke_n_m is not None and (not np.isfinite(args.y_surface_ke_n_m) or args.y_surface_ke_n_m <= 0):
        parser.error("--y-surface-ke-n-m must be finite and positive")
    if args.cable_surface_ke_n_m is not None and (not np.isfinite(args.cable_surface_ke_n_m) or args.cable_surface_ke_n_m <= 0):
        parser.error("--cable-surface-ke-n-m must be finite and positive")
    if args.continue_horizontal_press and (args.resume_from is None or not args.resume_held_helper):
        parser.error("--continue-horizontal-press requires --resume-from and --resume-held-helper")
    if args.resume_post_y_pull and (args.resume_from is None or args.resume_held_helper or args.continue_horizontal_press):
        parser.error("--resume-post-y-pull requires --resume-from without a held helper")
    if args.output.exists():
        parser.error("output directory must be new")
    args.output.mkdir(parents=True)
    r = None
    report = {"success": False, "physics_steps": 0, "stage": "construction", "preview": str(args.preview)}
    try:
        r = ApprovedExperiment(args.preview, args.device, helper_y_reference_drive=args.helper_y_reference_drive,
                               y_surface_ke_n_m=args.y_surface_ke_n_m, cable_surface_ke_n_m=args.cable_surface_ke_n_m)
        r.keep_pulling_until_seated = args.keep_pulling_until_seated
        r.prepare_only = args.prepare_only
        r.helper_distance_m = args.helper_distance_m
        report.update(stage="settle", approved_state_verified=True)
        shape_ke = r.asset.model.shape_material_ke.numpy()
        rod_shape = int(np.flatnonzero(np.isin(r.shape_body_cpu, r.asset.rod_bodies))[0])
        report["contact_stiffness_N_m"] = {
            "cable_surface": float(shape_ke[rod_shape]),
            "peg_surface": float(shape_ke[r.bench.shapes["PEG"]]),
            "peg_pair_material_average": float((shape_ke[r.bench.shapes["PEG"]] + shape_ke[rod_shape]) / 2),
            "board_surface": float(shape_ke[r.bench.shapes["board_surface"]]),
        }
        if "Y1" in r.bench.shapes:
            report["contact_stiffness_N_m"].update(
                y_surface=float(shape_ke[r.bench.shapes["Y1"]]),
                pair_material_average=float((shape_ke[r.bench.shapes["Y1"]] + shape_ke[rod_shape]) / 2),
            )
        print(json.dumps({"phase": "contact_stiffness", **report["contact_stiffness_N_m"]}), flush=True)
        resume = None
        if args.resume_from is not None:
            source_report = json.loads((args.resume_from / "report.json").read_text())
            source_state = np.load(args.resume_from / "final_state.npz")
            for state in (r.asset.state, r.asset.output):
                state.body_q.assign(source_state["body_q"])
                state.body_qd.assign(source_state["body_qd"])
                state.vbd.cosserat_plastic.assign(source_state["cosserat_plastic"])
            r.time = float(source_report["time_s"])
            r.frame = round(r.time / r.control_dt)
            r.arms.measure(r.asset.state)
            r.arms.targets = [q.copy() for q in r.arms.measured_q.numpy()[r.arms.coordinates].reshape(2, 9)]
            main_reference = None
            grasp_finger_target = None
            tighten_intervals = 0
            route_metrics = None
            helper_action = None
            source_actions = args.resume_from
            visited = set()
            while source_actions not in visited:
                visited.add(source_actions)
                with (source_actions / "actions.jsonl").open() as source:
                    for line in source:
                        action = json.loads(line)
                        if action["skill"] == "grasp" and action["status"] == "DONE" and main_reference is None:
                            main_reference = action["metrics"]["relative_point_m"]
                            grasp_finger_target = action["metrics"].get("finger_target_m")
                        if action["skill"] == "tighten_grasp" and action["status"] == "RUNNING":
                            tighten_intervals += 1
                        if action["skill"] == "route" and "preseat_plan" in action["metrics"]:
                            route_metrics = action["metrics"]
                        if (action["skill"] == "helper_grasp" and action["status"] == "DONE" and
                                helper_action is None):
                            helper_action = action
                source_meta = json.loads((source_actions / "report.json").read_text())
                if source_meta.get("source") is None:
                    break
                source_actions = Path(source_meta["source"])
            if main_reference is None or route_metrics is None or grasp_finger_target is None:
                raise ValueError("COLD_RESUME_GRASP_OR_ROUTE_MISSING")
            # Old checkpoints did not store drive targets. Estimate the held
            # target from the grasp and recorded tighten control intervals.
            finger_target = max(0.0015, float(grasp_finger_target) - 0.012 * r.control_dt * tighten_intervals)
            if "arm_targets" in source_state:
                r.arms.targets = [q.copy() for q in source_state["arm_targets"]]
            else:
                r.arms.targets[1][-2:] = finger_target
            if args.helper_y_reference_drive:
                if not args.resume_held_helper and not args.resume_post_y_pull:
                    raise ValueError("HELPER_REFERENCE_DRIVE_REQUIRES_HELD_HELPER")
                if args.resume_held_helper:
                    r.arms.targets[0][-2:] = r.config["helper_finger_target_m"]
            r.arms.target_array.assign(np.concatenate(r.arms.targets))
            r.arms.main_finger_bias_command.assign(source_state["main_finger_bias_N"] if
                                                   "main_finger_bias_N" in source_state else [15.0])
            resume = {"main_grasp_reference_m": main_reference, "route_metrics": route_metrics}
            if args.resume_post_y_pull:
                press = source_report.get("press", {})
                if press.get("status") != "DONE" or not press.get("metrics", {}).get("release_retention"):
                    raise ValueError("SUCCESSFUL_Y_PRESS_REQUIRED")
                resume["completed_press"] = press
            if args.resume_held_helper:
                if helper_action is None:
                    raise ValueError("COLD_RESUME_HELPER_GRASP_MISSING")
                resume.update(helper_material_s_m=float(helper_action["metrics"]["material_s_m"]),
                              helper_grasp_reference_m=helper_action["metrics"]["relative_point_m"],
                              helper_regrasp_closer_m=args.helper_regrasp_closer_m,
                              helper_parallel_to_main=args.helper_parallel_to_main,
                              continue_horizontal_press=str(args.resume_from) if args.continue_horizontal_press else None)
            report.update(source=str(args.resume_from), cold_resume=True, contact_history_restored=False,
                          estimated_main_finger_target_m=None if "arm_targets" in source_state else finger_target,
                          helper_y_reference_drive=args.helper_y_reference_drive)
        with (args.output / "states.jsonl").open("w", buffering=1) as stream:
            def observe(phase):
                row = r.observe(phase, [0.0, 0.0])
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if r.frame % 30 == 0:
                    snapshot = args.output / "live_pose.tmp.npz"
                    np.savez_compressed(snapshot, body_q=r.asset.state.body_q.numpy(), time_s=r.time)
                    snapshot.replace(args.output / "live_pose.npz")
                return row

            observe("initial")
            settle_until = r.time + args.settle_seconds if resume is not None else args.settle_seconds
            while r.time < settle_until:
                r.advance()
                row = observe("settle")
                if r.frame % 30 == 0:
                    print(json.dumps({"phase": "settle", "time_s": r.time, "max_cable_speed_m_s": row["max_cable_speed_m_s"]}), flush=True)
            report.update(stage="awaiting_controller", settle_time_s=r.time)
            if resume is None:
                print("SETTLED_WAITING_FOR_CONTROLLER", flush=True)
                if not sys.stdin.readline():
                    raise RuntimeError("CONTROLLER_INPUT_CLOSED")
            from fixed_cable_route_y_controller import execute  # noqa: PLC0415

            report.update(execute(r, observe, args.output, resume=resume))
    except (Exception, KeyboardInterrupt):
        report.update(reason="RUN_ERROR", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        if r is not None:
            report.update(physics_steps=r.frame * r.substeps, time_s=r.time, maximum_contacts=r.max_contacts)
            np.savez_compressed(
                args.output / "recording.npz", body_q=np.asarray(r.recording),
                time_s=np.asarray([row["time_s"] for index, row in enumerate(r.history) if index % 2 == 0]),
            )
            np.savez_compressed(
                args.output / "final_state.npz", body_q=r.asset.state.body_q.numpy(),
                body_qd=r.asset.state.body_qd.numpy(), cosserat_plastic=r.asset.state.vbd.cosserat_plastic.numpy(),
                arm_targets=np.asarray(r.arms.targets),
                main_finger_bias_N=r.arms.main_finger_bias_command.numpy(),
            )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
