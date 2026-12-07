# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a continuous GT removal task with a single runner-owned physics clock."""

import argparse
import hashlib
import importlib.metadata
import json
import shlex
import signal
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import warp as wp
from run_cable_skill import ROOT, _json, _write

from cable_sim.episodes import EpisodeRecord
from cable_sim.skills import GraspHandle, RemovalTaskConfig, RemovalTaskFSM, RemovalTaskState
from cable_sim.skills._checkpoint import restore_task_controller, save_task_controller
from cable_sim.skills._inventory import material_inventory, numerical_feedback, save_contact_rows
from cable_sim.skills._profiles import _context, _make_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("core", "extended"), default="core")
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--controller-checkpoint", type=Path, help="Controller saved after the same physical boundary")
    parser.add_argument(
        "--grasp-contact-reference-snapshot",
        type=Path,
        help="Recover pad contact observation history from the original confirmed grasp NPZ and contact rows.",
    )
    parser.add_argument(
        "--installation-config", type=Path, help="Construction-only initial robot pose and contact capacity"
    )
    parser.add_argument(
        "--material-snapshot", type=Path, help="Uncut robot-free material NPZ; requires its source --episode"
    )
    parser.add_argument("--held-handle", type=Path, help="Verified material handle JSON for a held continuation")
    parser.add_argument(
        "--enable-active-cut-tracking",
        action="store_true",
        help="Explicitly enable checked closure tracking at an open aligned CutCable controller boundary.",
    )
    parser.add_argument(
        "--apply-cut-planning-prior",
        action="store_true",
        help="Apply the explicit task-config prior at an open, uncommitted cut planning boundary.",
    )
    parser.add_argument(
        "--apply-cut-goal",
        action="store_true",
        help="Explicitly update an open, unapproached cut's preparation goal at a paired control boundary.",
    )
    parser.add_argument(
        "--apply-cut-feedback",
        action="store_true",
        help="Apply a bounded feedback-capture distance at an open cut insertion/alignment boundary.",
    )
    parser.add_argument(
        "--checkpoint-state",
        choices=("pull", "cut", "prepare-cut"),
        default="pull",
        help="Held continuation entry; cut requires an actually aligned, open cutter and authoritative permission",
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--task-config", type=Path, help="RemovalTaskConfig JSON; cannot override episode rules")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--max-sim-seconds", type=float, default=180, help="Task duration before one cancel request")
    cancel = parser.add_mutually_exclusive_group()
    cancel.add_argument("--cancel-after", type=float, help="Task time [s], followed by independent cleanup grace")
    cancel.add_argument("--cancel-on-cut", action="store_true")
    parser.add_argument("--record-poses", action="store_true")
    parser.add_argument(
        "--checkpoint-seconds", type=float, default=1.0, help="Save complete control boundaries at this interval"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be a new or empty directory")
    if args.checkpoint and not args.episode:
        parser.error("--checkpoint requires its resolved --episode")
    if args.controller_checkpoint and (not args.checkpoint or args.held_handle):
        parser.error("--controller-checkpoint requires --checkpoint and excludes --held-handle")
    if args.grasp_contact_reference_snapshot and not args.controller_checkpoint:
        parser.error("--grasp-contact-reference-snapshot requires a paired controller checkpoint")
    if args.enable_active_cut_tracking and not (args.controller_checkpoint and args.task_config):
        parser.error("--enable-active-cut-tracking requires a controller checkpoint and task config")
    if args.apply_cut_planning_prior and not (args.controller_checkpoint and args.task_config):
        parser.error("--apply-cut-planning-prior requires a controller checkpoint and task config")
    if args.apply_cut_goal and not (args.controller_checkpoint and args.task_config):
        parser.error("--apply-cut-goal requires a controller checkpoint and task config")
    if args.apply_cut_feedback and not (args.controller_checkpoint and args.task_config):
        parser.error("--apply-cut-feedback requires a controller checkpoint and task config")
    if (
        sum(
            (
                args.apply_cut_goal,
                args.apply_cut_planning_prior,
                args.enable_active_cut_tracking,
                args.apply_cut_feedback,
            )
        )
        > 1
    ):
        parser.error("Use one explicit active-cut override at a time")
    if args.material_snapshot and (not args.episode or args.checkpoint):
        parser.error("--material-snapshot requires its source --episode and excludes --checkpoint")
    if args.installation_config and not args.material_snapshot:
        parser.error("--installation-config requires --material-snapshot")
    if args.held_handle and not args.checkpoint:
        parser.error("--held-handle is only for a disclosed checkpoint continuation")
    if args.checkpoint_state in ("cut", "prepare-cut") and not (args.checkpoint and args.held_handle):
        parser.error("--checkpoint-state cut requires a checkpoint and its held material handle")
    for key in ("settle_seconds", "max_sim_seconds", "cancel_after", "checkpoint_seconds"):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or value < 0 or (key == "max_sim_seconds" and value == 0)):
            parser.error("Use finite nonnegative durations and a positive task limit")
    config = RemovalTaskConfig(**json.loads(args.task_config.read_text())) if args.task_config else RemovalTaskConfig()
    args.output.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_WARNING
    installation = (
        json.loads(args.installation_config.read_text())
        if args.installation_config
        else (json.loads(args.episode.read_text()).get("removal_installation", {}) if args.episode else {})
    )
    launch = ["uv", "run", "--no-sync"]
    external_solver = None
    if installation.get("ik_backend") == "frankik":
        distribution = importlib.metadata.distribution("frankik")
        launch.extend(["--with", "frankik==" + distribution.version])
        external_solver = {
            "package": "frankik",
            "version": distribution.version,
            "files_sha256": {
                str(file): hashlib.sha256(distribution.locate_file(file).read_bytes()).hexdigest()
                for file in distribution.files
                if str(file).startswith("frankik/") and str(file).endswith((".py", ".so"))
            },
        }
    _write(
        args.output / "invocation.json",
        {
            "argv": sys.argv,
            "cwd": str(Path.cwd()),
            "command": shlex.join([*launch, "python", *sys.argv]),
            "external_solver": external_solver,
            "args": vars(args),
        },
    )
    fingerprints = {}
    for path in [
        *sorted((ROOT / "src/cable_sim").rglob("*.py")),
        *sorted((ROOT / "src/newton").rglob("*.py")),
        Path(__file__),
        ROOT / "scripts/run_cable_skill.py",
    ]:
        relative = path.relative_to(ROOT)
        target = args.output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        fingerprints[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(args.output / "implementation.json", fingerprints)
    c = fsm = None
    signal_request = []

    def request_cancel(number, _frame):
        if not signal_request:
            signal_request.append(signal.Signals(number).name)

    previous_handlers = {number: signal.signal(number, request_cancel) for number in (signal.SIGINT, signal.SIGTERM)}
    error = None
    initialized = False
    recording, times, phases, keyframes = [], [], [], {}
    transition_count = 0
    last_phase = None
    sources = {
        "episode": str(args.episode.resolve()) if args.episode else "builtin:" + args.profile,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "controller_checkpoint": str(args.controller_checkpoint.resolve()) if args.controller_checkpoint else None,
        "scope": "checkpoint_continuation_integration_test"
        if args.checkpoint
        else "continuous_from_task_initial_state",
        "initialization": "material_identity_migration_then_physical_stability_check"
        if args.material_snapshot
        else ("compatible_full_state_restore" if args.checkpoint else "authored_fixture_physical_settling"),
        "material_snapshot": str(args.material_snapshot.resolve()) if args.material_snapshot else None,
        "control_handoff": "EpisodeSkillContext_exclusive_no_reference_controller_installed",
        "interventions": [],
        "checkpoint_entry_state": args.checkpoint_state.upper() if args.checkpoint else None,
        "sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in (
                ("episode", args.episode),
                ("checkpoint", args.checkpoint),
                ("controller_checkpoint", args.controller_checkpoint),
                ("material_snapshot", args.material_snapshot),
                ("held_handle", args.held_handle),
                ("task_config", args.task_config),
                ("installation_config", args.installation_config),
                ("grasp_contact_reference_snapshot", args.grasp_contact_reference_snapshot),
                (
                    "grasp_contact_reference_contacts",
                    args.grasp_contact_reference_snapshot.with_name(
                        args.grasp_contact_reference_snapshot.stem + ".contacts.npz"
                    )
                    if args.grasp_contact_reference_snapshot
                    else None,
                ),
            )
            if path
        },
    }
    sources["archived_inputs"] = {}
    for key, path in (
        ("episode", args.episode),
        ("checkpoint", args.checkpoint),
        ("controller_checkpoint", args.controller_checkpoint),
        ("material_snapshot", args.material_snapshot),
        ("held_handle", args.held_handle),
        ("task_config", args.task_config),
        ("installation_config", args.installation_config),
        ("grasp_contact_reference_snapshot", args.grasp_contact_reference_snapshot),
        (
            "grasp_contact_reference_contacts",
            args.grasp_contact_reference_snapshot.with_name(
                args.grasp_contact_reference_snapshot.stem + ".contacts.npz"
            )
            if args.grasp_contact_reference_snapshot
            else None,
        ),
    ):
        if path is not None:
            target = args.output / "inputs" / (key + path.suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            sources["archived_inputs"][key] = str(target.relative_to(args.output))
            if key == "material_snapshot":
                target.with_suffix(".json").write_bytes(path.with_suffix(".json").read_bytes())
    _write(args.output / "sources.json", sources)
    with (
        (args.output / "actions.jsonl").open("w") as stream,
        (args.output / "task_transitions.jsonl").open("w") as transitions,
    ):
        try:
            record = EpisodeRecord.load(args.episode) if args.episode else _make_profile(args.profile, args.seed)
            if (record.data["task"]["cut_budget"] == 0) != (args.profile == "core"):
                raise ValueError("PROFILE_DISAGREES_WITH_AUTHORITATIVE_TASK_RULES")
            if args.material_snapshot:
                from cable_sim.skills._migration import migrate_material  # noqa: PLC0415

                c, migration = migrate_material(
                    args.episode,
                    args.material_snapshot,
                    device=args.device,
                    installation=json.loads(args.installation_config.read_text()) if args.installation_config else None,
                )
                record = c.runtime.record
                _write(args.output / "material_migration.json", migration)
                record.save(args.output / "episode.json")
                c.runtime.save_state(args.output, "migrated")
            else:
                record.save(args.output / "episode.json")
                c = _context(record, device=args.device, checkpoint=args.checkpoint)
            c.sources = sources
            sources["material_height_reference"] = getattr(
                c, "baseline_checkpoint_source", "resolved_installation_or_fixture"
            )
            sources["rigid_joint_history_restore"] = getattr(
                c.runtime, "rigid_joint_history_restore", {"mode": "fresh_model"}
            )
            _write(args.output / "sources.json", sources)
            _write(
                args.output / "numerical_limits.json",
                {
                    "max_contact_penetration_m": c.runtime.settings["max_penetration_m"],
                    "max_absolute_material_coordinate_m": 8,
                    "max_robot_body_speed_m_s": 5,
                    "max_robot_body_angular_speed_rad_s": 25,
                },
            )
            if c.runtime.monitor.failures:
                raise ValueError("CHECKPOINT_TASK_RULE_VIOLATION:" + ",".join(c.runtime.monitor.failures))
            if not args.checkpoint:
                stability = []
                for frame in range(round(args.settle_seconds * 60)):
                    c.observe()
                    c.apply(c.hold_command(), 1 / 60)
                    c.advance(1 / 60)
                    if frame % 6 == 0:
                        stability.append({"time_s": c.time, **c.runtime.diagnostics()})
                _write(args.output / "stability.json", stability)
                diagnostics = c.runtime.diagnostics()
                diagnostics["workcell_clearance"] = dict(
                    zip(("penetration_m", "pair"), c.guard.penetration(angle=c.desired_angle), strict=True)
                )
                _write(args.output / "initialization.json", diagnostics)
                if (
                    not diagnostics["finite"]
                    or diagnostics["max_speed_m_s"] > 0.12
                    or diagnostics["max_penetration_m"] > 0.002
                    or diagnostics["minimum_body_height_above_table_m"] < -0.01
                    or diagnostics["workcell_clearance"]["penetration_m"] > 0.0002
                ):
                    raise RuntimeError("INITIALIZATION_REJECTED")
                c.runtime._pin_endpoints()
                record.data["validation"]["status"] = "physics_initialized"
            elif record.data["validation"]["status"] != "physics_initialized":
                raise ValueError("CHECKPOINT_REQUIRES_QUALIFIED_EPISODE")
            handle = None
            if args.held_handle:
                handle = c.grasp_goal(json.loads(args.held_handle.read_text()))
                if handle.cable_id not in record.data["task"]["target_ids"]:
                    raise ValueError("HELD_MATERIAL_IS_NOT_TASK_TARGET")
                # Contact multipliers are refreshed by actual physical steps,
                # not by repeated queries of a freshly assembled checkpoint.
                qualification, stable = [], 0
                for _ in range(12):
                    before = c.observe()
                    command = c.hold_command()
                    c.apply(command, 1 / 60)
                    c.advance(1 / 60)
                    m = c.measure(handle, c.observe())
                    qualification.append({"time_s": before["time_s"], "command": command, "measurement": m})
                    stable = stable + 1 if m["grasp_valid"] else 0
                    if stable >= 3:
                        break
                _write(args.output / "checkpoint_qualification.json", qualification)
                if stable < 3:
                    raise ValueError("CHECKPOINT_GRASP_NOT_VALID")
                c.register_grasp(handle, m)
            record.save(args.output / "episode.json")
            c.runtime.save_state(args.output, "start")
            _write(args.output / "start_inventory.json", material_inventory(c))
            save_contact_rows(c, args.output / "start_contacts.npz")
            fsm = RemovalTaskFSM(c, config=config)
            if args.controller_checkpoint:
                restored = restore_task_controller(fsm, args.controller_checkpoint, args.checkpoint)
                if args.task_config:
                    restored["scheduling_config_before"] = asdict(fsm.config)
                    restored["scheduling_config_after"] = asdict(config)
                    restored["scheduling_change_reason"] = "explicit_task_config_for_disclosed_continuation"
                    fsm.config = config
                if args.apply_cut_goal:
                    action = fsm.executor.action
                    if (
                        action is None
                        or type(action).__name__ != "CutCable"
                        or action.phase not in ("PREPARE", "PLAN_CUT")
                        or action.approached
                        or c.connection_severed(action.handle, action.site)
                        or c.observe()["blade_angle_rad"] < 0.79
                    ):
                        raise ValueError("CUT_GOAL_REQUIRES_OPEN_UNAPPROACHED_PLANNING_BOUNDARY")
                    goal = {**config.cut, "handle": asdict(action.handle)}
                    site = config.cut_sites_m.get(action.handle.cable_id, action.site)
                    goal["material_s_m"] = site
                    goal["task_rules"] = fsm.rules
                    c.check_cut_permission(action.handle, site, fsm.rules)
                    resolved_site = c.cut_site(action.handle, goal)
                    timeout = float(goal.get("timeout_s", action.timeout))
                    if not np.isfinite(timeout) or timeout <= 0:
                        raise ValueError("INVALID_CUT_GOAL_TIMEOUT")
                    restored["active_cut_goal_before"] = dict(action.goal)
                    restored["active_cut_site_before_m"] = action.site
                    action.goal, action.site = goal, resolved_site
                    action.timeout = timeout
                    action._configure_presentation(c)
                    action.phase, action.entered, action.stable = "PREPARE", c.time, 0.0
                    action.roll_index, action.cut_witness = 0, None
                    for key in (
                        "presentation_stop_reason",
                        "presentation_motion",
                        "presentation_opposing_load_N",
                        "cut_section_speed_m_s",
                        "cut_planning",
                        "blade_witness",
                    ):
                        action.metrics.pop(key, None)
                    restored["active_cut_goal_after"] = dict(action.goal)
                    restored["active_cut_site_after_m"] = action.site
                    restored["active_cut_goal_change_reason"] = (
                        "explicit_apply_cut_goal_flag_preserving_physics_and_servo_history"
                    )
                if args.apply_cut_feedback:
                    action = fsm.executor.action
                    if (
                        action is None
                        or type(action).__name__ != "CutCable"
                        or action.phase not in ("INSERT_CUT", "ALIGN_CUT")
                        or c.connection_severed(action.handle, action.site)
                        or c.observe()["blade_angle_rad"] < 0.79
                    ):
                        raise ValueError("CUT_FEEDBACK_REQUIRES_OPEN_UNCOMMITTED_INSERTION_OR_ALIGNMENT")
                    distance = float(config.cut["alignment_capture_distance_m"])
                    if not np.isfinite(distance) or not 0 < distance <= 0.01:
                        raise ValueError("INVALID_CUT_ALIGNMENT_CAPTURE_DISTANCE")
                    c.check_cut_permission(action.handle, action.site, action.goal.get("task_rules"))
                    restored["active_cut_goal_before"] = dict(action.goal)
                    action.goal["alignment_capture_distance_m"] = distance
                    restored["active_cut_goal_after"] = dict(action.goal)
                    restored["active_cut_goal_change_reason"] = (
                        "explicit_apply_cut_feedback_flag_preserving_path_progress_and_physical_state"
                    )
                if args.enable_active_cut_tracking:
                    action = fsm.executor.action
                    if (
                        action is None
                        or type(action).__name__ != "CutCable"
                        or action.phase not in ("ALIGN_CUT", "CLOSE_VERIFY")
                        or c.connection_severed(action.handle, action.site)
                        or c.observe()["blade_angle_rad"] < 0.79
                        or not config.cut.get("track_during_closure", False)
                    ):
                        raise ValueError("ACTIVE_CUT_TRACKING_REQUIRES_OPEN_UNCOMMITTED_ALIGNMENT_BOUNDARY")
                    c.check_cut_permission(action.handle, action.site, action.goal.get("task_rules"))
                    restored["active_cut_goal_before"] = dict(action.goal)
                    action.goal["track_during_closure"] = True
                    action.goal["closure_tracking_speed_m_s"] = config.cut.get("closure_tracking_speed_m_s", 0.01)
                    restored["active_cut_goal_after"] = dict(action.goal)
                    restored["active_cut_goal_change_reason"] = "explicit_enable_active_cut_tracking_flag"
                if args.apply_cut_planning_prior:
                    action = fsm.executor.action
                    if (
                        action is None
                        or type(action).__name__ != "CutCable"
                        or action.phase not in ("PREPARE", "PLAN_CUT")
                        or action.approached
                        or c.connection_severed(action.handle, action.site)
                        or c.observe()["blade_angle_rad"] < 0.79
                    ):
                        raise ValueError("CUT_PRIOR_REQUIRES_OPEN_UNCOMMITTED_PLANNING_BOUNDARY")
                    prior = config.cut.get("planning_prior") or config.cut.get("planning_priors_by_cable", {}).get(
                        action.handle.cable_id
                    )
                    if (
                        not prior
                        or prior["cable_id"] != action.handle.cable_id
                        or abs(prior["material_s_m"] - action.site) > 1e-8
                    ):
                        raise ValueError("CUT_PRIOR_MATERIAL_IDENTITY_MISMATCH")
                    c.check_cut_permission(action.handle, action.site, action.goal.get("task_rules"))
                    restored["active_cut_goal_before"] = dict(action.goal)
                    restored["planning_candidate_index_before"] = action.roll_index
                    action.goal["planning_prior"] = prior
                    action.roll_index = 0
                    restored["active_cut_goal_after"] = dict(action.goal)
                    restored["active_cut_goal_change_reason"] = "explicit_apply_cut_planning_prior_flag"
                if args.grasp_contact_reference_snapshot:
                    reference_path = args.grasp_contact_reference_snapshot
                    contacts_path = reference_path.with_name(reference_path.stem + ".contacts.npz")
                    with (
                        np.load(reference_path, allow_pickle=False) as saved,
                        np.load(contacts_path, allow_pickle=False) as rows,
                    ):
                        references = c.restore_contact_grasp_reference(
                            saved["body_q"], {k: rows[k] for k in rows.files}
                        )
                    restored["original_grasp_contact_reference"] = {
                        "snapshot": str(reference_path.resolve()),
                        "snapshot_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                        "contacts": str(contacts_path.resolve()),
                        "contacts_sha256": hashlib.sha256(contacts_path.read_bytes()).hexdigest(),
                        "references": references,
                        "physical_state_modified": False,
                        "legacy_tcp_reference_modified": False,
                    }
                _write(args.output / "controller_restore.json", restored)
                transition_count = len(fsm.transitions)
            if args.material_snapshot:
                from cable_sim.skills._task import _grasp_candidates  # noqa: PLC0415

                fsm.monitor.update(verify=False)
                preflight = []
                _grasp_candidates(
                    c,
                    fsm.monitor.result["destinations"],
                    audit=preflight,
                    preferred_endpoints=config.preferred_endpoints,
                    first_only=True,
                )
                _write(args.output / "grasp_preflight.json", preflight)
                _write(
                    args.output / "grasp_preflight_policy.json",
                    {"scope": "first_eligible_preferred_grasp_only", "all_target_reachability_claimed": False},
                )
            if handle is not None:
                fsm.blackboard["handle"] = asdict(handle)
                if args.checkpoint_state == "prepare-cut":
                    if fsm._cut_goal() is None or m["free"]:
                        raise ValueError("CHECKPOINT_HAS_NO_AUTHORIZED_TETHERED_CUT")
                    fsm._transition(RemovalTaskState.CUT, "VERIFIED_HELD_CUT_PREPARATION_CONTINUATION")
                elif args.checkpoint_state == "cut":
                    goal = fsm._cut_goal()
                    if goal is None or m["free"]:
                        raise ValueError("CHECKPOINT_HAS_NO_AUTHORIZED_TETHERED_CUT")
                    # Resolve the existing cut planner's feed/roll branch before
                    # measuring alignment; those planner choices are not part of
                    # the physical checkpoint and must not be guessed from it.
                    if c.plan_cut(handle, goal["material_s_m"], 0) is None:
                        raise ValueError("CHECKPOINT_CUT_APPROACH_PLAN_UNAVAILABLE")
                    observation = c.observe()
                    witness = c.cut_witness(handle, goal["material_s_m"], observation)
                    _write(
                        args.output / "checkpoint_entry_validation.json",
                        {"goal": goal, "witness": witness, "plan": c.last_cut_plan, "observation": observation},
                    )
                    if (
                        witness["position_error_m"] >= 0.0015
                        or witness["orientation_error_rad"] >= 0.02
                        or observation["blade_angle_rad"] < 0.79
                        or max(observation["arm_speed_m_s"]) >= 0.005
                    ):
                        raise ValueError("CHECKPOINT_CUTTER_NOT_ALIGNED_AND_SETTLED")
                    fsm._transition(RemovalTaskState.CUT, "VERIFIED_ALIGNED_CUT_CHECKPOINT_CONTINUATION")
                else:
                    fsm._transition(RemovalTaskState.PULL, "VERIFIED_HELD_CHECKPOINT_CONTINUATION")
            initialized = True
            started = c.time
            initial_cuts = c.runtime.monitor.cut_count
            frame = 0
            while not fsm.terminal:
                observation = c.observe()
                elapsed = c.time - started
                if signal_request:
                    fsm.cancel("EXTERNAL_CANCEL:" + signal_request[0])
                elif elapsed >= args.max_sim_seconds:
                    fsm.cancel("TASK_TIME_LIMIT")
                elif args.cancel_after is not None and elapsed >= args.cancel_after:
                    fsm.cancel("TASK_CANCEL_REQUEST")
                elif args.cancel_on_cut and c.runtime.monitor.cut_count > initial_cuts:
                    fsm.cancel("TASK_CANCEL_AFTER_COMMIT")
                active = fsm.executor.action
                if active is not None and c.time - active.started > active.timeout + config.cleanup_seconds:
                    fsm._transition(RemovalTaskState.ERROR, "cleanup_incomplete:ACTION_HARD_LIMIT")
                    break
                if (
                    fsm.state == RemovalTaskState.RECOVER
                    and fsm.recovery_started is not None
                    and c.time - fsm.recovery_started >= config.recovery_seconds
                ):
                    fsm.cancel("RECOVERY_TIME_LIMIT")
                command = fsm.tick(observation, 1 / 60)
                active, result = fsm.executor.action, fsm.executor.result
                phase = f"{fsm.state.value}/{type(active).__name__ if active else 'Hold'}/{result.phase_id if active else 'HOLD'}"
                phase_changed = phase != last_phase
                if phase_changed:
                    print(f"t={c.time:.3f} {phase} {fsm.reason}", flush=True)
                    keyframes[f"phase_{len(keyframes):04d}"] = c.runtime.asset.state.body_q.numpy()
                    c.runtime.save_state(args.output / "phases", f"phase_{len(keyframes):04d}")
                    save_contact_rows(c, args.output / "phases" / f"phase_{len(keyframes):04d}.contacts.npz")
                    _write(
                        args.output / "phases" / f"phase_{len(keyframes):04d}.controller.json",
                        {
                            "task": fsm.report(),
                            "context_integral": c._integral,
                            "grasps": [{"handle": asdict(h), "reference": p} for h, p in c.grasps.items()],
                            "step_count": c._step_count,
                            "desired_blade_angle_rad": c.desired_angle,
                            "scope": "diagnostic_phase_boundary_not_automatic_mid_action_resume",
                        },
                    )
                    last_phase = phase
                if args.record_poses and frame % 2 == 0:
                    recording.append(c.runtime.asset.state.body_q.numpy())
                    times.append(c.time)
                    phases.append(phase)
                row = {
                    "sim_time_s": c.time,
                    "step_count": observation["step_count"],
                    "task_state": fsm.state,
                    "observation_timing": "pre_command",
                    "observation": observation,
                    "skill_id": type(active).__name__ if active else "Hold",
                    "skill_instance_id": active.instance_id if active else None,
                    "goal": active.goal if active else {},
                    "role": "task",
                    "execution_mode": c.execution_mode,
                    "observation_source": c.observation_source,
                    "source": sources,
                    "material_reference": fsm.blackboard["handle"],
                    "status": result.status if active else None,
                    "outcome": result.outcome if active else None,
                    "reason": result.reason if active else fsm.reason,
                    "command": command,
                    "phase_id": result.phase_id if active else "HOLD",
                    "metrics": result.metrics if active else {},
                    "handle": result.handle if active else None,
                    "cancellation_request": fsm.blackboard["cancel_requested"],
                    "task_monitor": fsm.monitor.result,
                }
                try:
                    c.apply(command, 1 / 60)
                    row["command_applied"] = True
                    c.advance(1 / 60)
                    post = c.observe()
                    material = GraspHandle(**row["material_reference"]) if row["material_reference"] else None
                    row["post_execution"] = {
                        key: post[key]
                        for key in (
                            "time_s",
                            "step_count",
                            "tcp",
                            "openings_m",
                            "arm_speed_m_s",
                            "blade_angle_rad",
                            "cut_count",
                        )
                    }
                    row["post_execution"]["material_feedback"] = c.measure(material, post) if material else None
                    row["post_execution"]["contact_capacity"] = getattr(c.runtime, "contact_capacity", None)
                    row["post_execution"]["finite"] = bool(
                        np.isfinite(c._poses).all() and np.isfinite(c._velocities).all()
                    )
                    if not row["post_execution"]["finite"]:
                        raise RuntimeError("NONFINITE_PHYSICAL_STATE")
                    numeric = numerical_feedback(c)
                    row["post_execution"]["numerical_feedback"] = numeric
                    if numeric["max_contact_penetration_m"] > c.runtime.settings["max_penetration_m"]:
                        raise RuntimeError("NUMERICAL_CONTACT_PENETRATION_LIMIT:" + str(numeric))
                    if numeric["max_absolute_material_coordinate_m"] > 8:
                        raise RuntimeError("NUMERICAL_MATERIAL_WORLD_BOUND:" + str(numeric))
                    if numeric["max_robot_body_speed_m_s"] > 5 or numeric["max_robot_body_angular_speed_rad_s"] > 25:
                        raise RuntimeError("NUMERICAL_ROBOT_VELOCITY_LIMIT:" + str(numeric))
                except Exception as exc:
                    row["physics_or_application_error"] = str(exc)
                    raise
                finally:
                    stream.write(json.dumps(row, default=_json, allow_nan=False) + "\n")
                    stream.flush()
                for transition in fsm.transitions[transition_count:]:
                    transitions.write(json.dumps(transition, default=_json, allow_nan=False) + "\n")
                transition_count = len(fsm.transitions)
                transitions.flush()
                if phase_changed or (
                    args.checkpoint_seconds > 0 and frame % max(1, round(args.checkpoint_seconds * 60)) == 0
                ):
                    boundary = f"boundary_{frame:06d}"
                    c.runtime.save_state(args.output / "boundaries", boundary)
                    save_contact_rows(c, args.output / "boundaries" / f"{boundary}.contacts.npz")
                    save_task_controller(
                        fsm,
                        args.output / "boundaries" / f"{boundary}.controller.json",
                        args.output / "boundaries" / f"{boundary}.npz",
                    )
                    _write(args.output / "boundaries" / f"{boundary}.inventory.json", material_inventory(c))
                frame += 1
            # Final holding command was also integrated. Re-read truth for the
            # report, without adding a second interval to the retention clock.
            fsm.monitor.update(verify=fsm.state == RemovalTaskState.SUCCESS)
            if fsm.state == RemovalTaskState.SUCCESS:
                if not fsm.monitor.result["success"]:
                    fsm._transition(RemovalTaskState.ERROR, "FINAL_POST_EXECUTION_CONDITION_LOST")
        except (Exception, KeyboardInterrupt):
            error = traceback.format_exc()
            print(error, file=sys.stderr, flush=True)
        finally:
            for number, handler in previous_handlers.items():
                signal.signal(number, handler)
            if fsm:
                for transition in fsm.transitions[transition_count:]:
                    transitions.write(json.dumps(transition, default=_json, allow_nan=False) + "\n")
            if c:
                try:
                    c.runtime.save_state(args.output, "final")
                    _write(args.output / "final_inventory.json", material_inventory(c))
                    save_contact_rows(c, args.output / "final_contacts.npz")
                    _write(args.output / "events.json", c.runtime.events)
                    if fsm:
                        save_task_controller(fsm, args.output / "final.controller.json", args.output / "final.npz")
                except Exception:
                    error = (error or "") + traceback.format_exc()
                if args.record_poses and (not times or c.time > times[-1]):
                    recording.append(c.runtime.asset.state.body_q.numpy())
                    times.append(c.time)
                    phases.append(fsm.state.value if fsm else "INITIALIZATION")
            np.savez_compressed(args.output / "keyframes.npz", **keyframes)
            if args.record_poses:
                np.savez_compressed(
                    args.output / "recording.npz",
                    poses=np.asarray(recording),
                    times=np.asarray(times),
                    phases=np.asarray(phases),
                )
            report = fsm.report() if fsm else {}
            report.update(
                state="ERROR" if error else report.get("state", "ERROR"),
                reason=("RUN_ERROR" if initialized else "INITIALIZATION_FAILED") if error else report.get("reason"),
                error=error,
                initialization_completed=initialized,
                initialization_failure=error if not initialized else None,
                execution_mode=c.execution_mode if c else None,
                observation_source="ground_truth",
                sources=sources,
                implementation=fingerprints,
                task_goal_satisfied=bool(not error and fsm and fsm.state == RemovalTaskState.SUCCESS),
                episode_success_claimed=bool(
                    not error and fsm and fsm.state == RemovalTaskState.SUCCESS and args.checkpoint is None
                ),
            )
            _write(args.output / "task_report.json", report)
            # Keep the saved-state renderers' established report contract.
            _write(args.output / "report.json", report)
    return 0 if not error and fsm and fsm.state == RemovalTaskState.SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())
