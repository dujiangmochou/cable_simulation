# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one nonblocking cable action or a finite goal list, without a task FSM."""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import traceback
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import warp as wp

import cable_sim.skills as skills
from cable_sim.episodes import EpisodeRecord
from cable_sim.skills._profiles import _context, _make_profile

ROOT = Path(__file__).resolve().parents[1]


def _json(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write(path, data):
    path.write_text(json.dumps(data, default=_json, indent=2, allow_nan=False) + "\n")


def _default_goals(args, c):
    if args.sequence:
        value = json.loads(args.sequence.read_text())
        if not isinstance(value, list) or not value:
            raise ValueError("Sequence must be a nonempty list")
        return value
    goal = json.loads(args.goal.read_text()) if args.goal else {}
    r = c.runtime
    wire = r.record.data["task"]["target_ids"][0]
    length = r.controllers[next(i for i, w in enumerate(r.record.data["wires"]) if w["id"] == wire)].topology.length
    base = {"cable_id": wire, "material_s_m": 0.0, "arm": 0, "mode": "connector", "end": 0}
    if args.skill == "GraspCable":
        goal = {**base, **goal}
    elif args.skill == "MoveTo" and not goal:
        pose = np.asarray(c.observe()["tcp"][0]).copy()
        pose[2] += 0.01
        goal = {"arm": 0, "target_pose": pose.tolist()}
    elif args.skill == "CutCable" and not goal:
        goal = {"handle": base, "interval_m": [0.1 * length, 0.3 * length]}
    return [{"skill": args.skill, "goal": goal}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill",
        default="MoveTo",
        choices=[
            "MoveTo",
            "GraspCable",
            "PullCable",
            "RegraspCable",
            "CutCable",
            "TransportCable",
            "ReleaseCable",
            "PlaceCable",
            "RouteCable",
        ],
    )
    parser.add_argument("--profile", choices=("core", "extended"), default="core")
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--goal", type=Path, help="JSON goal")
    parser.add_argument("--sequence", type=Path, help="Finite JSON list of {skill, goal, role}")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--seconds",
        type=float,
        default=45,
        help="Default action timeout [s]; goal timeout_s overrides it. Cleanup allows up to 16 s more.",
    )
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    cancellation = parser.add_mutually_exclusive_group()
    cancellation.add_argument("--cancel-after", type=float, help="Request cancel after this action time [s]")
    cancellation.add_argument(
        "--cancel-on-cut", action="store_true", help="Cancel after a new cut is physically committed"
    )
    parser.add_argument(
        "--max-sim-seconds", type=float, default=180, help="Hard simulation budget after initialization [s]"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--continue-on-done", action="store_true", help="Continue finite list for all DONE outcomes")
    parser.add_argument("--record-poses", action="store_true", help="Save actual 30 Hz poses for offline video replay")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be a new or empty directory")
    if args.checkpoint and not args.episode:
        parser.error("--checkpoint requires its resolved --episode")
    if args.cancel_on_cut and not args.sequence and args.skill != "CutCable":
        parser.error("--cancel-on-cut requires an Episode CutCable action or sequence")
    if (
        args.seconds <= 2.5
        or args.settle_seconds < 0
        or not np.isfinite(args.seconds + args.settle_seconds)
    ):
        parser.error("Use finite durations, --seconds > 2.5 and --settle-seconds >= 0")
    if args.max_sim_seconds <= 0 or not np.isfinite(args.max_sim_seconds):
        parser.error("--max-sim-seconds must be finite and positive")
    if args.cancel_after is not None and (args.cancel_after < 0 or not np.isfinite(args.cancel_after)):
        parser.error("--cancel-after must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_WARNING
    _write(
        args.output / "invocation.json",
        {
            "argv": sys.argv,
            "cwd": str(Path.cwd()),
            "command": shlex.join([sys.executable, *sys.argv]),
            "args": vars(args),
        },
    )
    implementation = {}
    source_dir = args.output / "source"
    files = [
        *list((ROOT / "src/cable_sim/skills").glob("*.py")),
        Path(__file__),
        ROOT / "src/cable_sim/_episode_runtime.py",
    ]
    for path in files:
        data = path.read_bytes()
        relative = path.relative_to(ROOT)
        destination = source_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        implementation[str(relative)] = hashlib.sha256(data).hexdigest()
    _write(args.output / "implementation.json", implementation)
    _write(
        args.output / "revision.json",
        {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "working_tree_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        },
    )
    results, last_handle = [], None
    error = None
    c = None
    stream = (args.output / "actions.jsonl").open("w")
    keyframes = {}
    recording, recording_times, recording_phases = [], [], []
    recorded_ticks = 0
    try:
        record = EpisodeRecord.load(args.episode) if args.episode else _make_profile(args.profile, args.seed)
        c = _context(record, device=args.device, checkpoint=args.checkpoint)
        c.sources = {
            "episode": str(args.episode.resolve()) if args.episode else "builtin:" + args.profile,
            "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
            "initialization": "compatible_full_state_restore"
            if args.checkpoint
            else "authored_action_fixture_physical_settling",
            "interventions": [],
        }
        record.save(args.output / "episode.json")
        if not args.checkpoint:
            for _ in range(round(args.settle_seconds * 60)):
                c.observe()
                cmd = c.hold_command()
                c.apply(cmd, 1 / 60)
                c.advance(1 / 60)
            diagnostics = c.runtime.diagnostics()
            _write(args.output / "initialization.json", diagnostics)
            if diagnostics["max_speed_m_s"] > 0.12 or diagnostics["max_penetration_m"] > 0.002:
                raise RuntimeError("INITIALIZATION_REJECTED")
            c.runtime._pin_endpoints()
            c.runtime.record.data["validation"]["status"] = "physics_initialized"
            c.runtime.record.save(args.output / "episode.json")
        c.runtime.save_state(args.output, "start")
        _write(args.output / "sources.json", c.sources)
        goals = _default_goals(args, c)
        _write(args.output / "requested_sequence.json", goals)
        run_started = c.time
        for number, entry in enumerate(goals):
            goal = entry["goal"].copy()
            if goal.get("handle") == "$previous":
                if last_handle is None:
                    raise ValueError("PREVIOUS_GRASP_REQUIRED")
                goal["handle"] = asdict(last_handle)
            goal.setdefault("timeout_s", args.seconds)
            action = getattr(skills, entry["skill"])()
            action.start(c, goal)
            start = c.time
            initial_cut_count = c.runtime.monitor.cut_count if hasattr(c, "runtime") else None
            cancel_sent = False
            final = None
            previous_phase = None
            budget = action.timeout if np.isfinite(action.timeout) and action.timeout > 0 else args.seconds
            for _frame in range(round((budget + 16) * 60)):
                if c.time - run_started >= args.max_sim_seconds:
                    raise RuntimeError("RUNNER_SIMULATION_BUDGET_EXHAUSTED")
                observation = c.observe()
                timed_cancel = args.cancel_after is not None and c.time - start >= args.cancel_after
                committed_cancel = (
                    args.cancel_on_cut
                    and initial_cut_count is not None
                    and observation["cut_count"] > initial_cut_count
                )
                if (timed_cancel or committed_cancel) and not cancel_sent:
                    cancel_reason = "RUNNER_CANCEL_AFTER_CUT" if committed_cancel else "RUNNER_CANCEL_REQUEST"
                    action.cancel(c, cancel_reason)
                    cancel_sent = True
                    cancellation_request = {
                        "time_s": c.time,
                        "reason": cancel_reason,
                        "cut_count": observation.get("cut_count"),
                    }
                result = action.tick(c, observation, 1 / 60)
                if args.record_poses:
                    if recorded_ticks % 2 == 0 or result.status != skills.SkillStatus.RUNNING:
                        asset = c.runtime.asset if hasattr(c, "runtime") else c.experiment.asset
                        recording.append(asset.state.body_q.numpy())
                        recording_times.append(c.time)
                        recording_phases.append(f"{entry['skill']}/{result.phase_id}")
                    recorded_ticks += 1
                if result.phase_id != previous_phase:
                    poses = (
                        c.runtime.asset.state.body_q.numpy()
                        if hasattr(c, "runtime")
                        else c.experiment.asset.state.body_q.numpy()
                    )
                    keyframes[f"action_{number:02d}_{len(keyframes):04d}"] = poses
                    if hasattr(c, "runtime"):
                        c.runtime.save_state(args.output / "phases", f"action_{number:02d}_{len(keyframes):04d}")
                    previous_phase = result.phase_id
                    print(
                        f"{entry['skill']} t={c.time:.3f} phase={result.phase_id} status={result.status.value} reason={result.reason}",
                        flush=True,
                    )
                row = {
                    "sim_time_s": c.time,
                    "step_count": observation["step_count"],
                    "observation_timing": "pre_command",
                    "skill_id": entry["skill"],
                    "skill_instance_id": action.instance_id,
                    "role": entry.get("role", "test"),
                    "goal": goal,
                    "observation": observation,
                    "execution_mode": c.execution_mode,
                    "observation_source": c.observation_source,
                    "source": c.sources,
                    **asdict(result),
                }
                material = result.handle or last_handle
                row["material_reference"] = material
                row["cancellation_request"] = cancellation_request if cancel_sent else None
                try:
                    c.apply(result.command, 1 / 60)
                except Exception as exc:
                    row.update(command_applied=False, application_error=str(exc))
                    stream.write(json.dumps(row, default=_json, allow_nan=False) + "\n")
                    stream.flush()
                    raise
                row["command_applied"] = True
                try:
                    c.advance(1 / 60)
                    post = c.observe()
                    row["post_execution"] = {
                        name: post.get(name)
                        for name in (
                            "time_s",
                            "step_count",
                            "tcp",
                            "openings_m",
                            "arm_speed_m_s",
                            "blade_angle_rad",
                            "cut_count",
                        )
                    }
                    try:
                        row["post_execution"]["material_feedback"] = c.measure(material, post) if material else None
                    except (ValueError, KeyError, IndexError) as exc:
                        row["post_execution"].update(material_feedback=None, material_feedback_unavailable=str(exc))
                except Exception as exc:
                    row["physics_error"] = str(exc)
                    stream.write(json.dumps(row, default=_json, allow_nan=False) + "\n")
                    stream.flush()
                    raise
                stream.write(json.dumps(row, default=_json, allow_nan=False) + "\n")
                stream.flush()
                if result.status != skills.SkillStatus.RUNNING:
                    keyframes[f"action_{number:02d}_final"] = (
                        c.runtime.asset.state.body_q.numpy()
                        if hasattr(c, "runtime")
                        else c.experiment.asset.state.body_q.numpy()
                    )
                    final = {
                        "skill": entry["skill"],
                        "instance_id": action.instance_id,
                        "role": entry.get("role", "test"),
                        "elapsed_s": c.time - start,
                        **asdict(result),
                    }
                    break
            if final is None:
                raise RuntimeError("RUNNER_ACTION_BUDGET_EXHAUSTED")
            results.append(final)
            if result.handle is not None and result.status == skills.SkillStatus.DONE:
                last_handle = result.handle
            if hasattr(c, "runtime"):
                c.runtime.save_state(args.output / "boundaries", f"action_{number:02d}")
            if result.status != skills.SkillStatus.DONE:
                break
            if not args.continue_on_done and result.outcome in (
                skills.SkillOutcome.BLOCKED,
                skills.SkillOutcome.WORKSPACE_LIMIT,
            ):
                break
        if hasattr(c, "runtime"):
            c.runtime.save_state(args.output, "final")
            _write(args.output / "events.json", c.runtime.events)
    except (Exception, KeyboardInterrupt):
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
    finally:
        stream.close()
        np.savez_compressed(args.output / "keyframes.npz", **keyframes)
        if args.record_poses:
            np.savez_compressed(
                args.output / "recording.npz",
                poses=np.asarray(recording),
                times=np.asarray(recording_times),
                phases=np.asarray(recording_phases),
            )
        _write(
            args.output / "report.json",
            {
                "results": results,
                "error": error,
                "execution_mode": c.execution_mode if c else None,
                "observation_source": "ground_truth",
                "sources": c.sources if c else None,
                "episode_success_claimed": False,
            },
        )
        if c and hasattr(c, "experiment"):
            c.experiment.history_stream.close()
            c.experiment.viewer.close()
    return 1 if error or not results or results[-1]["status"] == skills.SkillStatus.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
