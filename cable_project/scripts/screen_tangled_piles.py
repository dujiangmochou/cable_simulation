# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Find five-cable piles that resist bounded endpoint pulls but release after a cut.

No robot, viewer, skin, image or frame recording is constructed during search.
Only an accepted pile may open the viewer, when --visualize is requested.
"""

import argparse
import gc
import hashlib
import json
import shlex
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import warp as wp

import cable_sim._tangle_screen as screen
from cable_sim._episode_geometry import _segment_distances
from cable_sim._tangle_screen import Checkpoint, Piece, PullProbe, PullSettings, ScreenRuntime, test_orders
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "src/cable_sim/configs/episodes/tangle_screen_five.json"


def free_cable_controls(record, settings, *, device, deadline, observer):
    """Require each sampled cable to lift from the table without other cables."""
    results = []
    for wire in record.data["wires"]:
        if time.monotonic() >= deadline:
            return {"status": "budget_exhausted", "trials": results}
        single = EpisodeRecord(record.data)
        selected = next(w for w in single.data["wires"] if w["id"] == wire["id"])
        length = selected["config"]["cable"]["length_m"]
        count = selected["config"]["cable"]["segments"]
        if length > 1.35:
            return {"status": "unsupported_control_fixture", "wire": wire["id"], "trials": results}
        table = record.data["generator_config"]["table_height_m"]
        config = record.config(selected)
        clearance = 0.02
        for end in (0, 1):
            connector = config.connector(end)
            mount = np.linalg.norm(connector["mount"]["position_m"])
            for shape in connector["collision"]:
                samples, radii = screen.proxy_samples(shape)
                clearance = max(clearance, float(np.max(np.linalg.norm(samples, axis=1) + radii)) + mount + 0.005)
        selected["initial_points_m"] = np.c_[
            np.linspace(-length / 2, length / 2, count + 1), np.zeros(count + 1), np.full(count + 1, table + clearance)
        ].tolist()
        single.data.update(wires=[selected], robots=None, placement_order=[0], initialization_process=None)
        single.data["task"]["target_ids"] = [wire["id"]]
        runtime = ScreenRuntime(single, device=device, initialize=False)
        runtime.advance(0.5, detect=False, monitor=False)
        diagnostics = runtime.diagnostics()
        if (
            not diagnostics["finite"]
            or diagnostics["max_penetration_m"] > runtime.settings["max_penetration_m"]
            or diagnostics["minimum_body_height_above_table_m"] < -0.01
        ):
            return {
                "status": "free_control_failed",
                "reason": "invalid_control_fixture",
                "diagnostics": diagnostics,
                "trials": results,
            }
        initial = Checkpoint(runtime)
        probe = PullProbe(runtime, settings, deadline=deadline, observer=observer)
        for end in (0, 1):
            initial.restore(runtime)
            try:
                result = probe.pull(probe.pieces()[0], [], end, 0)
            except (ValueError, RuntimeError) as exc:
                return {"status": "free_control_failed", "wire": wire["id"], "error": str(exc), "trials": results}
            results.append({"wire_id": wire["id"], **result})
            if result["status"] != "removed":
                status = "budget_exhausted" if result["status"] == "budget_exhausted" else "free_control_failed"
                return {"status": status, "wire": wire["id"], "trials": results}
    return {"status": "passed", "trials": results}


def cut_sites(probe, retired):
    """Rank legal connections near material contact, with midpoint tie breaking."""
    runtime = probe.runtime
    poses = runtime.asset.state.body_q.numpy()
    pieces = [p for p in probe.pieces() if p not in retired]
    geometry = {p: probe.geometry(p, poses) for p in pieces}
    ranked = []
    for piece in pieces:
        # One cut per original wire keeps a real connector on each fragment.
        if runtime.controllers[piece.wire].topology.cuts:
            continue
        cells, _ = probe.bodies(piece)
        a, ar = geometry[piece]
        counts = np.zeros(len(cells))
        for other in pieces:
            if piece == other:
                continue
            b, br = geometry[other]
            gaps = _segment_distances(a[: len(cells)], b) - ar[: len(cells), None] - br[None, :]
            counts += np.sum(gaps < 0.003, axis=1)
        for index, cell in enumerate(cells[:-1]):
            wire = runtime.record.data["wires"][piece.wire]
            length = runtime.controllers[piece.wire].topology.length
            if runtime.monitor.cut_violations(wire["id"], cell.hi, length):
                continue
            score = float(counts[max(0, index - 1) : index + 3].sum())
            ranked.append(
                (-score, -(piece.hi - piece.lo), abs(cell.hi - (piece.lo + piece.hi) / 2), piece.wire, cell.hi)
            )
    chosen = []
    for _, _, _, wire, material_s in sorted(ranked):
        length = runtime.controllers[wire].topology.length
        if all(i != wire or abs(material_s - s) >= 0.12 * length for i, s in chosen):
            chosen.append((wire, material_s))
    return chosen


def verify_cut(
    record, blocked, settings, *, device, deadline, observer, maximum_sites, reference_runtime, attempts=None
):
    """Try bounded cut sequences, extracting free pieces between legal cuts."""
    checkpoint, retired = blocked
    checkpoint.restore(reference_runtime)
    sites = cut_sites(PullProbe(reference_runtime, settings), retired)
    attempts = [] if attempts is None else attempts
    for root_wire, requested_s in sites[:maximum_sites]:
        if time.monotonic() >= deadline:
            break
        runtime = ScreenRuntime(EpisodeRecord(record.data), device=device, initialize=False)
        checkpoint.restore(runtime)
        wire = root_wire
        controller = runtime.controllers[wire]
        material_s = min((c.hi for c in controller.topology.cells[:-1]), key=lambda s: abs(s - requested_s))
        if runtime.monitor.cut_violations(record.data["wires"][wire]["id"], material_s, controller.topology.length):
            continue
        attempt = {"wire": wire, "material_s_m": material_s, "stages": []}
        attempts.append(attempt)
        retired_now = retired
        for _ in range(record.data["task"]["cut_budget"]):
            if time.monotonic() >= deadline:
                break
            runtime.cut_connection(wire, material_s)
            runtime._screen_graphs = {}
            runtime.advance(0.25, detect=False, monitor=False)
            probe = PullProbe(runtime, replace(settings, orders=1), deadline=deadline, observer=observer)
            stage = {"wire": wire, "material_s_m": material_s, "status": "pulling", "trials": probe.trials}
            attempt["stages"].append(stage)
            try:
                result, residual = test_orders(probe, seed=record.data["seed"], removed=retired_now)
            except (ValueError, RuntimeError) as exc:
                stage.update(status="invalid_physics", error=str(exc))
                break
            stage.update(result)
            if result["status"] == "all_removed":
                attempt["status"] = "all_removed"
                return {"status": "cut_verified", "attempts": attempts}, runtime
            if residual is None:
                break
            state, retired_now = residual
            state.restore(runtime)
            choices = cut_sites(probe, retired_now)
            if not choices:
                break
            wire, material_s = choices[0]
        attempt["status"] = attempt["stages"][-1]["status"] if attempt["stages"] else "budget_exhausted"
    status = "budget_exhausted" if time.monotonic() >= deadline else "cut_not_verified"
    return {"status": status, "attempts": attempts}, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument(
        "--max-seconds", type=float, default=300, help="Total wall-time budget, including initialization."
    )
    parser.add_argument("--orders", type=int, default=3)
    parser.add_argument("--max-trials", type=int, default=240, help="Endpoint-trial budget per no-cut/cut experiment.")
    parser.add_argument("--max-cut-sites", type=int, default=3)
    parser.add_argument("--cut-budget", type=int, default=3, help="Maximum cuts per release attempt.")
    parser.add_argument("--force", type=float, default=2.0, help="Maximum endpoint force [N].")
    parser.add_argument("--torque", type=float, default=0.05, help="Maximum connector holding torque [N m].")
    parser.add_argument(
        "--holding-force",
        type=float,
        default=0.0,
        help="Optional temporary point grip on one connector of each other piece [N]; zero disables it.",
    )
    parser.add_argument("--speed", type=float, default=0.4, help="Spring target speed [m/s].")
    parser.add_argument("--pull-seconds", type=float, default=12.0)
    parser.add_argument("--substeps", type=int, help="Override physical substeps per 1/60 s; profile default: 8.")
    parser.add_argument("--iterations", type=int, help="Override VBD iterations per substep; profile default: 12.")
    parser.add_argument("--output", type=Path, default=Path("../runs/tangle_screen_five"))
    parser.add_argument(
        "--visualize", action="store_true", help="Open only the accepted, saved five-cable initial state."
    )
    args = parser.parse_args()
    try:
        settings = PullSettings(
            maximum_force_n=args.force,
            maximum_torque_nm=args.torque,
            holding_force_n=args.holding_force,
            speed_m_s=args.speed,
            maximum_pull_seconds=args.pull_seconds,
            orders=args.orders,
            maximum_trials=args.max_trials,
        )
        if args.seed < 0 or min(args.candidates, args.max_seconds, args.max_cut_sites, args.cut_budget) <= 0:
            raise ValueError("Seed must be nonnegative; candidate, wall-time and cut-site budgets must be positive.")
        generator = EpisodeGenerator(args.config)
        if args.substeps is not None:
            if args.substeps < 1:
                raise ValueError("Substeps must be positive.")
            generator.settings["simulation"]["substeps"] = args.substeps
        if args.iterations is not None:
            if args.iterations < 1:
                raise ValueError("Iterations must be positive.")
            generator.settings["simulation"]["iterations"] = args.iterations
            generator.settings["simulation"]["removal_iterations"] = args.iterations
        generator.settings["robots"]["enabled"] = False
        generator.settings["removal"].update(
            wire_count={"distribution": "constant", "value": 5},
            target_count=5,
            constraints=[],
            allowed_fixed_remnant_m=0,
        )
        for level in generator.settings["difficulty"].values():
            level["cut_budget"] = args.cut_budget
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    wp.config.log_level = wp.LOG_WARNING
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + args.max_seconds
    last_update = [started]
    summary = {
        "status": "searching",
        "settings": asdict(settings),
        "device": args.device,
        "robots": False,
        "rendering_during_search": False,
        "simulation": generator.settings["simulation"],
        "candidates": [],
        "claim": "Only tested endpoint pulls, force/time limits and greedy orders; no universal unextractability claim.",
        "cut_model": "Bounded ideal existing material-connection cuts; no robot/cutter access validation.",
        "cut_budget": args.cut_budget,
        "screening_code_sha256": hashlib.sha256(Path(screen.__file__).read_bytes()).hexdigest(),
    }

    def save_summary():
        summary["wall_seconds"] = time.monotonic() - started
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def observe(runtime=None, trial=None):
        now = time.monotonic()
        if now >= deadline:
            if runtime is not None:
                raise TimeoutError("Search wall-time budget exhausted during physical initialization.")
        if now - last_update[0] >= 10:
            row = {"phase": "initializing" if runtime is not None else "pull", "wall_seconds": round(now - started, 1)}
            if runtime is not None:
                row["simulation_seconds"] = round(runtime.time, 2)
            if trial is not None:
                row.update(trial)
            print(json.dumps(row), flush=True)
            save_summary()
            last_update[0] = now

    accepted = None
    for seed in range(args.seed, args.seed + args.candidates):
        if time.monotonic() >= deadline:
            break
        row = {"seed": seed, "status": "sampling"}
        control_key = None
        summary["candidates"].append(row)
        print(json.dumps(row), flush=True)
        try:
            record = generator.generate("removal", seed, difficulty="medium")
            cache = args.output / "cache" / f"seed_{seed}"
            cache.mkdir(parents=True, exist_ok=True)
            control_key = {
                "physics_fingerprint": record.physics_fingerprint,
                "settings": asdict(settings),
                "code_sha256": summary["screening_code_sha256"],
                "version": 2,
            }
            completed_path = cache / "screening.json"
            completed = json.loads(completed_path.read_text()) if completed_path.is_file() else {}
            if completed.get("key") == control_key and completed.get("result", {}).get("status") == "all_removed":
                row.update(completed["result"], reused_completed_result=True)
                print(json.dumps({"seed": seed, "status": row["status"], "reused_completed_result": True}), flush=True)
                continue
            control_path = cache / "free_controls.json"
            control = json.loads(control_path.read_text()) if control_path.is_file() else {}
            if control.get("key") != control_key or control.get("status") == "budget_exhausted":
                row["status"] = "free_controls"
                control = {
                    "key": control_key,
                    **free_cable_controls(
                        record, settings, device=args.device, deadline=deadline, observer=lambda t: observe(trial=t)
                    ),
                }
                control_path.write_text(json.dumps(control, indent=2) + "\n")
            row["free_controls"] = control
            if control["status"] != "passed":
                row["status"] = control["status"]
                print(json.dumps({"seed": seed, "status": row["status"]}), flush=True)
                continue
            cached = None
            if (cache / "initial.npz").is_file() and (cache / "initial.json").is_file():
                meta = json.loads((cache / "initial.json").read_text())
                if meta.get("physics_fingerprint") == record.physics_fingerprint:
                    cached = cache / "initial.npz"
            phase_start = time.monotonic()
            runtime = ScreenRuntime(record, device=args.device, initial_state=cached, initialization_observer=observe)
            row.update(
                initialization_wall_seconds=time.monotonic() - phase_start, reused_initial_state=cached is not None
            )
            if cached is None:
                record.save(cache / "episode.json")
                runtime.save_state(cache, "initial")
            initial = Checkpoint(runtime)
            screening_path = cache / "no_cut.json"
            saved_screening = json.loads(screening_path.read_text()) if screening_path.is_file() else {}
            reuse_screening = (
                saved_screening.get("physics_fingerprint") == record.physics_fingerprint
                and saved_screening.get("code_sha256") == summary["screening_code_sha256"]
                and saved_screening.get("settings") == asdict(settings)
                and (cache / "blocked.npz").is_file()
            )
            if reuse_screening:
                runtime.restore_state(cache / "blocked.npz")
                runtime.asset.model.body_flags.assign(saved_screening["body_flags"])
                runtime.asset.builder.body_flags[:] = saved_screening["body_flags"]
                blocked = (Checkpoint(runtime), {Piece(**p) for p in saved_screening["retired_pieces"]})
                no_cut, trials = saved_screening["result"], saved_screening["trials"]
                initial.restore(runtime)
            else:
                probe = PullProbe(runtime, settings, deadline=deadline, observer=lambda t: observe(trial=t))
                row.update(status="screening", trials=probe.trials)
                no_cut, blocked = test_orders(probe, seed=seed)
                trials = probe.trials
                if blocked is not None:
                    blocked[0].restore(runtime)
                    runtime.save_state(cache, "blocked")
                    screening_path.write_text(
                        json.dumps(
                            {
                                "physics_fingerprint": record.physics_fingerprint,
                                "code_sha256": summary["screening_code_sha256"],
                                "settings": asdict(settings),
                                "body_flags": blocked[0].flags.tolist(),
                                "retired_pieces": [asdict(p) for p in sorted(blocked[1])],
                                "result": no_cut,
                                "trials": trials,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    initial.restore(runtime)
            row.update(no_cut=no_cut, trials=trials, status=no_cut["status"], reused_screening=reuse_screening)
            if blocked is not None:
                row["status"] = "verifying_cut"
                row["cut"] = {"status": "verifying_cut", "attempts": []}
                cut, after = verify_cut(
                    record,
                    blocked,
                    settings,
                    device=args.device,
                    deadline=deadline,
                    observer=lambda t: observe(trial=t),
                    maximum_sites=args.max_cut_sites,
                    reference_runtime=runtime,
                    attempts=row["cut"]["attempts"],
                )
                row.update(cut=cut, status=cut["status"])
                if after is not None:
                    accepted = args.output / f"accepted_{seed}"
                    initial.restore(runtime)
                    record.save(accepted / "episode.json")
                    runtime.save_state(accepted, "initial")
                    blocked[0].restore(runtime)
                    runtime.save_state(accepted, "blocked")
                    (accepted / "blocked_flags.json").write_text(
                        json.dumps(
                            {
                                "body_flags": blocked[0].flags.tolist(),
                                "retired_pieces": [asdict(p) for p in sorted(blocked[1])],
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    after.save_state(accepted, "cut_released")
                    row["directory"] = str(accepted.resolve())
                    (accepted / "screening.json").write_text(json.dumps(row, indent=2) + "\n")
                    break
        except TimeoutError as exc:
            row.update(status="budget_exhausted", error=str(exc))
            break
        except (ValueError, RuntimeError) as exc:
            row.update(status="rejected", error=str(exc))
        finally:
            candidate_cache = args.output / "cache" / f"seed_{seed}"
            candidate_cache.mkdir(parents=True, exist_ok=True)
            (candidate_cache / "screening.json").write_text(
                json.dumps({"key": control_key, "result": row}, indent=2) + "\n"
            )
            save_summary()
            runtime = probe = initial = after = blocked = None
            gc.collect()
        print(json.dumps({"seed": seed, "status": row["status"]}), flush=True)
    summary["status"] = "accepted" if accepted else "no_verified_candidate"
    if summary["candidates"]:
        last = summary["candidates"][-1]
        summary["next_seed"] = last["seed"] + (last["status"] != "budget_exhausted")
    else:
        summary["next_seed"] = args.seed
    if accepted:
        command = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "cable_sim.examples",
            "episode_removal",
            "--episode",
            str((accepted / "episode.json").resolve()),
            "--snapshot-only",
            "--device",
            args.device,
            "--viewer",
            "gl",
            "--paused",
            "--no-auto-extract",
            "--output",
            str((accepted / "preview").resolve()),
        ]
        summary["preview_command"] = shlex.join(command)
    save_summary()
    print(json.dumps({k: v for k, v in summary.items() if k != "candidates"}), flush=True)
    if accepted and args.visualize:
        subprocess.run(command, check=True)
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
