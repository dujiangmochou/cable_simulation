# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Explicit diagnostic continuation from a recorded routing phase boundary.

Old recordings contain maximal positions and velocities, not the solver's
contact history. This is a cold-contact continuation, never an exact replay or
an uninterrupted execution of the original task.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim.examples.cable._routing_task import rotation_error


def _restore_joint_history(experiment, joint_q, poses):
    """Seed native VBD hinge winding from recorded coordinates before stepping."""
    solver = experiment.asset.solver
    angles = solver.joint_angle_prev.numpy()
    angles[experiment.arms.dofs] = joint_q
    solver.joint_angle_prev.assign(angles)
    solver.body_q_prev.assign(poses)
    # Native staging copies the restored input pose before integration. Leaving
    # this mask set would overwrite the recorded winding with the branch nearest
    # the authored initial angle (a different turn for the main wrist).
    solver._rigid_pose_rebaseline_mask.zero_()


def restore_routing_boundary(experiment, directory, time_s):
    """Restore once before stepping at a supported recorded phase boundary."""
    e = experiment
    directory = Path(directory).resolve()
    if e.frame or e.graph is not None or e.history:
        raise ValueError("A continuation can only be initialized before its first physical step")
    if directory == e.args.output.resolve():
        raise ValueError("Continuation output must not overwrite its source recording")
    report = json.loads((directory / "report.json").read_text())
    scene = json.loads((directory / "scene.json").read_text())
    records = report["history"]
    row = min(records, key=lambda item: abs(item["time_s"] - time_s))
    task = row["physical_task"]
    if abs(row["time_s"] - time_s) > 1e-5 or row["frame"] % 2:
        raise ValueError("Select an exact recorded 30 Hz physical frame")
    completed_hold = task["state"] == "hold" and report["success"]
    seated_release = task["state"] == "socket_hold"
    early_transfer = task["state"] in ("helper_approach", "Y1_transfer", "Y1_press")
    early_y2_pickup = task["state"] == "Y2_helper_approach"
    if (
        task["state"]
        not in (
            "helper_approach",
            "Y1_transfer",
            "Y1_press",
            "Y2_helper_approach",
            "Y2_main_clear",
            "socket_insert",
            "socket_slack_draw",
            "socket_align",
            "socket_hold",
        )
        and not completed_hold
    ):
        raise ValueError("Select a supported routing point or a successfully completed hold")
    partial_ready = task["state"] == "socket_insert" and task["state_clock_s"] > 0
    if partial_ready:
        threshold = e.config.get("socket_partial_depth_m", 0.0037) - 0.0002
        if not row["socket"]["aligned"] or row["socket"]["insertion_depth_m"] < threshold:
            raise ValueError("A partial-insertion continuation must already meet the measured partial target")
    elif (
        task["state"] != "socket_slack_draw"
        and task["state"] != "socket_align"
        and task["state"] != "Y1_press"
        and not seated_release
        and not completed_hold
        and task["state_clock_s"] > (1 / 60 + 1e-8 if early_transfer or early_y2_pickup else 0)
    ):
        raise ValueError("A two-arm transfer continuation requires a phase boundary")
    if task["state"] in ("socket_slack_draw", "socket_align", "socket_hold") and not all(
        row["routing"][key]["retained"] for key in ("Y1", "Y2")
    ):
        raise ValueError("A slack-draw continuation requires both original channels to retain the cable")
    if seated_release and not row["socket"]["mechanical"]["loaded_mechanical_engagement"]:
        raise ValueError("A release continuation requires actual mechanical socket engagement")
    if not completed_hold and (
        not task["main_grasped"]
        or (task["state"] in ("Y1_transfer", "Y1_press", "Y2_main_clear") and not task["helper_grasped"])
    ):
        raise ValueError("The recorded boundary lacks its required verified physical grasps")
    for key in ("seed", "layout", "robot_bases_m", "socket_position_m", "cable_contact_core"):
        if scene[key] != e.config[key]:
            raise ValueError(f"Continuation scene mismatch: {key}")
    if report["rod_body_indices"] != e.asset.rod_bodies or report["plug_body_indices"] != e.asset.plug_bodies:
        raise ValueError("Continuation material body numbering differs")
    with np.load(directory / "states.npz") as saved:
        if not np.isclose(float(saved["dt_s"]), e.dt, rtol=0, atol=1e-14):
            raise ValueError("Continuation must preserve the recorded physical step")
        index = row["frame"] // 2 - 1
        poses, velocities = saved["poses"][index].copy(), saved["velocities"][index].copy()
    if poses.shape != (e.asset.model.body_count, 7) or velocities.shape != (e.asset.model.body_count, 6):
        raise ValueError("Continuation rigid state dimensions differ")
    if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
        raise ValueError("Continuation contains a nonfinite state")

    # The user's explicit resume request authorizes this one initialization.
    # No pose or velocity assignment occurs during the continuation itself.
    for state in (e.asset.state, e.asset.output):
        state.body_q.assign(poses)
        state.body_qd.assign(velocities)
    e.asset.solver.reset(e.asset.state, flags=0)
    e.asset.pipeline.reset_contact_matching()
    e.asset.model.bvh_build_shapes(e.asset.state)
    e.time = float(row["time_s"])
    e.recording_start_time = e.time
    e.trajectory_time = float(row["trajectory_time_s"])
    e.task_clock = e.time
    for i, arm in enumerate(e.arms.arms):
        target = np.asarray(row["target_joints"][i * 9 : (i + 1) * 9])
        e.arms.targets[i] = target.copy()
        arm.q = target.copy()
        arm.ik_q.assign(target[None])
        arm.fk(target)  # Independent IK model only, never physical FK.
    e.arms.target_array.assign(np.concatenate(e.arms.targets))
    if not early_transfer:
        e.arms.limit_planning_elbow(1, e.config.get("peg_exit_elbow_planning_upper_rad", -0.5))
    e.arms.measure(e.asset.state)
    _restore_joint_history(e, np.asarray(row["joint_q"]), poses)
    e.initial_tcp = [e.arms.tcp(i, e.asset.state, poses) for i in range(2)]

    controller = e.physical_task
    controller.state = task["state"]
    if seated_release:
        # The recorded contact hold is complete. Continue with real jaw opening,
        # never by assigning an unassisted connector pose or retained nodes.
        controller.state = "socket_insert" if e.config.get("socket_release_regrasp", False) else "open_both"
        controller.integral = np.array([item["integral_correction_m"] for item in task["tracking"]])
        controller.angular_integral = rotation_error(task["tracking"][1]["actuator_tcp_goal"][3:], row["tcp"][1][3:])
    if completed_hold and e.config.get("return_to_initial_pose", False):
        controller.state = "return_home"
        e.trajectory_time = 53.0
    if controller.state == "helper_approach":
        controller.state = "initial_helper_park"
    if early_y2_pickup and "y2_helper_preparation_joints" in e.config:
        controller.state = "Y2_helper_prepare"
    if controller.state == "socket_align" and e.config.get("socket_board_regrasp", False):
        controller.state = "socket_board_place"
    if partial_ready:
        controller.state = "socket_regrasp_open"
    elif (
        controller.state == "socket_insert"
        and not seated_release
        and e.config.get("socket_slack_feed", {}).get("enabled", False)
    ):
        controller.state = "socket_slack_draw"
    controller.age = 0.0
    if controller.state == "Y1_press":
        controller.age = float(task["state_clock_s"])
    controller.entered = controller.last_progress = e.time
    controller.starts = None
    if task["main_grasped"]:
        controller._confirm_main_grip(poses)
    else:
        controller.main_grasped = False
    controller.helper_grasped = task["helper_grasped"]
    controller.helper_index = task["helper_material_index"]
    controller.helper_grip = e.initial_tcp[0].copy()
    wire = poses[e.asset.rod_bodies[controller.helper_index], :3]
    controller.helper_relative = rotate(inverse(e.initial_tcp[0][3:]), wire - e.initial_tcp[0][:3])
    controller.openings = np.asarray(row["target_joints"])[[7, 16]].copy()
    controller.outward = np.asarray(task["outward_displacement_m"])
    if controller.state == "Y1_press":
        controller.last_nominal_targets = [np.asarray(item["nominal_tcp_goal"]) for item in task["tracking"]]
    controller.load_compensation_active = (
        not early_transfer and controller.state != "socket_regrasp_open" and not completed_hold and not seated_release
    )
    controller.load_compensation = np.asarray(task["arm_load_compensation_N"])
    controller.finger_bias_command = float(task["main_finger_closing_bias_N"])
    e.arms.load_compensation.assign(controller.load_compensation)
    e.arms.main_finger_bias_command.assign([controller.finger_bias_command])

    prefix = [item for item in records if item["time_s"] <= e.time]
    predicates = {
        "Y1": lambda item: item["routing"]["Y1"]["retained"],
        "PEG": lambda item: item["routing"]["peg_left_and_below"],
        "Y2": lambda item: item["routing"]["Y2"]["retained"],
        "socket": lambda item: item["socket"]["mechanical"]["loaded_mechanical_engagement"],
    }
    events = {}
    if report.get("resume"):
        events.update(report["resume"]["source_prefix_event_times_s"])
    for name, predicate in predicates.items():
        streak = 0
        for item in prefix:
            streak = streak + 1 if predicate(item) else 0
            if streak >= 5:
                events.setdefault(name, item["time_s"] - 4 / 60)
                break
    provenance = {
        "mode": "cold_contact_continuation",
        "source_directory": str(directory),
        "source_frame": row["frame"],
        "source_time_s": e.time,
        "source_state": task["state"],
        "source_phase_clock_s": task["state_clock_s"],
        "continued_state": controller.state,
        "parent_resume": report.get("resume"),
        "source_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("states.npz", "report.json", "scene.json")
        },
        "source_prefix_event_times_s": events,
        "positions_restored_exactly": bool(np.array_equal(e.asset.state.body_q.numpy(), poses)),
        "velocities_restored_exactly": bool(np.array_equal(e.asset.state.body_qd.numpy(), velocities)),
        "contact_history_restored": False,
        "joint_coordinate_branch_restored": True,
        "controller": "Recorded joint targets and load estimate; grasp transforms remeasured. Selected stage replans from the loaded actual pose.",
        "original_uninterrupted_task": False,
        "authorization": "User requested continuation from shortly before the stopped point",
    }
    e.resume_info = provenance
    np.savez_compressed(e.args.output / "resumed_initial_state.npz", poses=poses, velocities=velocities)
    (e.args.output / "resume.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"RESUMED DIAGNOSTIC at source t={e.time:.2f}s, frame={row['frame']}; contact history cold", flush=True)
