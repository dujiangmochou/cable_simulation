# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run/replay C2 Core tasks using the existing bounded material-force actions.

The reference is a task-feasibility probe, not a robot oracle or demonstration
collector. Every cable remains dynamic with normal collision and gravity.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._benchmark_task import BenchmarkTaskEnvironment, _surface_bounds
from cable_sim._episode_diagnostics import _measurement_json, initialization_attempt
from cable_sim._episode_feasibility import check_workspace
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS


def _write(path, value):
    path.write_text(json.dumps(_measurement_json(value), indent=2, allow_nan=False) + "\n")


def _move(env, index, material_s, goal, seconds, tick):
    start = env.runtime.section(index, material_s)[0]
    frames = int(np.ceil(seconds * env.monitor.config["control_hz"]))
    for fraction in np.linspace(0, 1, frames):
        tick(
            {
                "action": "grasp",
                "wire_index": index,
                "s_m": material_s,
                "target_m": ((1 - fraction) * start + fraction * goal).tolist(),
            }
        )
        if env.ended:
            return


def _reference(env, tick):
    r = env.runtime
    identity = r.record.data["task"]["target_ids"][0]
    index = next(i for i, w in enumerate(r.record.data["wires"]) if w["id"] == identity)
    length = r.controllers[index].topology.length
    if r.record.data["scene"] == "removal":
        tick({"action": "select", "cable_id": identity})
        # Balanced midspan lift is deliberately limited to the short fixed
        # reference. Long/entangled random samples are not assigned this claim.
        s = length / 2
        point, _ = r.section(index, s)
        high = point + np.array([0, 0, min(0.65, length / 2 + 0.22)])
        high[2] = max(high[2], 1.22)
        _move(env, index, s, high, 5, tick)
        if env.ended:
            return
        lo, hi = np.asarray(r.record.data["task"]["collection_bounds_m"])
        goal = (lo + hi) / 2
        goal[2] = high[2]
        _move(env, index, s, goal, 6, tick)
        if env.ended:
            return
        goal[2] = lo[2] + 0.06
        _move(env, index, s, goal, 5, tick)
        if env.ended:
            return
        tick({"action": "release"})
        for _ in range(90):
            if env.ended:
                return
            tick({"action": "wait"})
        # Use actual full collision bounds for bounded corrective placements.
        # This is an existing force grasp, never a direct pose assignment.
        for _ in range(2):
            lower, upper = _surface_bounds(r, index)
            shift = np.maximum(lo[:2] + 0.015 - lower[:2], 0) - np.maximum(upper[:2] - hi[:2] + 0.015, 0)
            if np.linalg.norm(shift) < 0.003 or env.ended:
                break
            point, _ = r.section(index, s)
            _move(env, index, s, point + np.r_[shift, 0.06], 3, tick)
            if not env.ended:
                tick({"action": "release"})
                for _ in range(60):
                    if env.ended:
                        return
                    tick({"action": "wait"})
    else:
        # A deliberately bounded single-grasp reference follows a geometric
        # target. Its failure is reported, not relabelled task infeasibility.
        path = np.asarray(r.record.data["task"]["target_polyline_m"])
        s = 0.75 * length
        for goal in path[:: max(1, len(path) // 18)]:
            if env.ended:
                return
            _move(env, index, s, goal + np.array([0, 0, 0.012]), 0.7, tick)
        if not env.ended:
            clip = next(c for c in r.record.data["task"]["constraints"] if c.get("force_aware"))
            pose = np.asarray(clip["pose_m_xyzw"])
            cells = r.controllers[index].topology.cells
            candidates = [
                (
                    abs((cell.lo + cell.hi) / 2 - s) >= 0.035,
                    float(np.linalg.norm(r.section(index, (cell.lo + cell.hi) / 2)[0] - pose[:3])),
                    (cell.lo + cell.hi) / 2,
                )
                for cell in cells
            ]
            available = [item for item in candidates if item[0]]
            regrasp_s = min(available, key=lambda item: item[1])[2]
            above = pose[:3] + np.array([0, 0, 0.04])
            _move(env, index, regrasp_s, above, 2, tick)
            if not env.ended:
                _move(env, index, regrasp_s, pose[:3] + np.array([0, 0, 0.0107]), 3, tick)
            if not env.ended:
                tick({"action": "release"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("harness", "removal"), default="removal")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--actions", type=Path, help="Exact control-frame actions.json from a previous run.")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--steps", type=int, default=90, help="Passive frames after the reference/replay.")
    parser.add_argument("--skip-workspace-check", action="store_true")
    parser.add_argument("--check-reset", action="store_true")
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=600,
        help="Bound this probe's wall time, including physical initialization.",
    )
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be new or empty; failed cases must be retained.")
    if args.actions and args.reference:
        parser.error("Use --actions or --reference.")
    if args.steps < 0 or not np.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0:
        parser.error("--steps must be nonnegative and --max-wall-seconds positive and finite.")
    args.output.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_WARNING
    started = time.monotonic()
    record, runtime, env = None, None, None
    actions, frames, attempts = [], [], []
    report = {
        "schema_version": 1,
        "success": False,
        "status": "not_started",
        "execution_mode": "existing_bounded_material_force_reference"
        if args.reference
        else "recorded_actions"
        if args.actions
        else "passive_diagnostic",
        "robot_policy_success_claimed": False,
        "command": __import__("sys").argv,
        "environment": {
            "platform": platform.platform(),
            "warp": importlib.metadata.version("warp-lang"),
            "device": args.device,
        },
        "source_sha256": {},
    }
    for relative in (
        "src/cable_sim/episodes.py",
        "src/cable_sim/_benchmark_task.py",
        "src/cable_sim/_episode_runtime.py",
        "scripts/run_benchmark_core.py",
    ):
        report["source_sha256"][relative] = hashlib.sha256(Path(relative).read_bytes()).hexdigest()
    report["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    try:
        config = args.config or Path("src/cable_sim/configs/episodes") / (
            "harness_core.json" if args.task == "harness" else "removal_core_reference.json"
        )
        record = (
            EpisodeRecord.load(args.episode)
            if args.episode
            else EpisodeGenerator(config).generate("routing" if args.task == "harness" else "removal", args.seed)
        )
        record.save(args.output / "episode.json")
        initial = args.initial_state or (args.episode.parent / "initial.npz" if args.episode else None)

        def initializing(active):
            _write(
                args.output / "initialization_progress.json",
                {"simulation_time_s": active.time, "wall_seconds": time.monotonic() - started},
            )
            if time.monotonic() - started > args.max_wall_seconds:
                active.save_state(args.output, "interrupted_initialization")
                raise TimeoutError("INITIALIZATION_WALL_LIMIT")

        runtime = EpisodeRuntime(
            record, device=args.device, initial_state=initial, initialization_observer=initializing
        )
        if record.data["validation"]["status"] != "physics_initialized":
            raise ValueError("INITIALIZATION_NOT_QUALIFIED")
        attempts.append(initialization_attempt(record, 0, passed=True, reused=initial is not None))
        runtime.save_state(args.output, "initial")
        record.data["validation"]["workspace_check"] = (
            {"status": "not_run"} if args.skip_workspace_check else check_workspace(runtime)
        )
        env = BenchmarkTaskEnvironment(runtime, initial_state=args.output / "initial.npz")
        report["status"] = "running"
        if args.render:
            try:
                _render(runtime, args.output / "initial.png")
                report["render"] = {"status": "rendered"}
            except Exception as error:
                report["render"] = {"status": "unavailable", "error": str(error)}

        def tick(action):
            if env.ended:
                return
            if time.monotonic() - started > args.max_wall_seconds:
                raise TimeoutError("EXECUTION_WALL_LIMIT")
            actions.append(action)
            _, reward, terminated, truncated, info = env.step(action)
            frames.append(
                {"frame": len(frames), "reward": reward, "terminated": terminated, "truncated": truncated, **info}
            )
            if len(frames) % 30 == 0:
                _write(
                    args.output / "progress.json",
                    {"frames": len(frames), "result": info, "wall_seconds": time.monotonic() - started},
                )

        if args.reference:
            _reference(env, tick)
        if args.actions:
            for action in json.loads(args.actions.read_text()):
                tick(action)
        for _ in range(args.steps):
            if env.ended:
                break
            tick({"action": "wait"})
        result = env.monitor.result
        report.update(
            success=result["success"],
            status="success"
            if result["success"]
            else "task_failure"
            if result.get("failure")
            else "timeout"
            if result.get("timeout")
            else "reference_incomplete",
            result=result,
        )
        record.data["validation"].update(
            reference_execution="passed"
            if result["success"]
            else "failed"
            if args.reference or args.actions
            else "not_run",
            reference_controller=report["execution_mode"],
        )
        runtime.save_state(args.output, "final")
        if args.render:
            try:
                _render(runtime, args.output / "final.png")
            except Exception as error:
                report["final_render_error"] = str(error)
        if args.check_reset:
            env.reset()
            with np.load(args.output / "initial.npz", allow_pickle=False) as saved:
                differences = {
                    name: float(np.max(np.abs(saved[name] - getattr(env.runtime.asset.state, name).numpy())))
                    for name in ("body_q", "body_qd")
                }
                for field in _HISTORY_FIELDS:
                    differences["cosserat_" + field] = float(
                        np.max(
                            np.abs(
                                saved["cosserat_" + field]
                                - getattr(env.runtime.asset.state.vbd, "cosserat_" + field).numpy()
                            )
                        )
                    )
            report["reset"] = {
                "maximum_absolute_errors": differences,
                "passed": all(v == 0 for v in differences.values()),
                "holding_cleared": env.runtime.holding is None,
                "cut_count": env.monitor.runtime.monitor.cut_count,
            }
            env.step({"action": "wait"})
            first = env.runtime.asset.state.body_q.numpy().copy()
            env.reset()
            env.step({"action": "wait"})
            second = env.runtime.asset.state.body_q.numpy()
            position_error = float(np.max(np.linalg.norm(first[:, :3] - second[:, :3], axis=1)))
            quaternion_error = float(
                np.max(
                    np.minimum(
                        np.linalg.norm(first[:, 3:] - second[:, 3:], axis=1),
                        np.linalg.norm(first[:, 3:] + second[:, 3:], axis=1),
                    )
                )
            )
            report["continuation_replay"] = {
                "control_frames": 1,
                "maximum_position_error_m": position_error,
                "maximum_quaternion_component_norm_error": quaternion_error,
                "position_tolerance_m": 0.001,
                "quaternion_tolerance": 0.01,
                "passed": position_error <= 0.001 and quaternion_error <= 0.01,
                "bitwise_determinism_claimed": False,
            }
            if not report["reset"]["passed"] or not report["continuation_replay"]["passed"]:
                report["status"] = "replay_verification_failed"
    except (ValueError, RuntimeError, OSError) as error:
        status = (
            "resource_limit"
            if isinstance(error, TimeoutError)
            else "simulation_exception"
            if env
            else "initialization_invalid"
        )
        report.update(
            status=status, error=str(error), failure_stage=env.monitor.result.get("stage") if env else "initialization"
        )
        if runtime:
            runtime.save_state(args.output, "interrupted")
        if record and not attempts:
            attempts.append(initialization_attempt(record, 0, passed=False, error=str(error)))
    finally:
        report["wall_seconds"] = time.monotonic() - started
        if record:
            record.save(args.output / "episode.json")
            report.update(
                episode_fingerprint=record.fingerprint,
                physics_fingerprint=record.physics_fingerprint,
                variant=record.data["task"].get("benchmark", {}).get("variant"),
                seed=record.data["seed"],
                solver_settings=record.data["generator_config"]["simulation"],
                validation=record.data["validation"],
            )
        _write(args.output / "report.json", report)
        _write(args.output / "initialization_attempts.json", attempts)
        _write(args.output / "actions.json", actions)
        _write(args.output / "frames.json", frames)
    print(json.dumps({k: report[k] for k in ("status", "success", "wall_seconds")}), flush=True)
    if report["status"] not in ("success",) and (
        args.reference or args.actions or report["status"] in ("initialization_invalid", "simulation_exception")
    ):
        raise SystemExit(2)


def _render(runtime, destination):
    """Render the real collision model with the existing cable/bench skins."""
    import newton.viewer  # noqa: PLC0415
    from cable_sim.data_cable import CableSurface  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer  # noqa: PLC0415
    from cable_sim.examples.cable._endpoint_perception import read_rgbd  # noqa: PLC0415
    from cable_sim.scissors import CableCutSurface  # noqa: PLC0415

    viewer = newton.viewer.ViewerGL(headless=True, width=800, height=800, vsync=False)
    try:
        viewer.set_model(runtime.asset.model)
        camera = runtime.record.data["camera"]
        viewer.set_camera(pos=wp.vec3(camera["position_m"]))
        viewer.camera.look_at(camera["target_m"])
        viewer.begin_frame(runtime.time)
        viewer.log_state(runtime.asset.state)
        for view, controller in zip(runtime.views, runtime.controllers, strict=True):
            skin = CableCutSurface(controller) if runtime.tool else CableSurface(view)
            renderer = CableRenderer(viewer, view, skin, prefix=str(view.rod_bodies[0]), render_table=False)
            renderer.render(runtime.asset.state.body_q.numpy())
        if runtime.bench:
            runtime.bench.uploaded = False
            runtime.bench.render(viewer)
        elif runtime.robots and runtime.robots.workcell:
            runtime.robots.workcell.render(renderer, runtime.asset.model)
        viewer.end_frame()
        from PIL import Image

        rgb, _, camera = read_rgbd(viewer)
        Image.fromarray(rgb).save(destination)
        _write(destination.with_suffix(".camera.json"), camera)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
