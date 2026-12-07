# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generate resolved episode records and optionally initialize shared physics."""

import argparse
import json
from pathlib import Path

import warp as wp

from cable_sim._episode_diagnostics import episode_observation, initialization_attempt, summarize_randomization
from cable_sim._episode_feasibility import check_workspace
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import CableCountSchedule, EpisodeGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", choices=("routing", "removal", "both"), help="Default: profile scene, otherwise both."
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--independent-counts", action="store_true", help="Disable count-band quotas for batches of 10 or more."
    )
    parser.add_argument("--difficulty", choices=("simple", "medium", "complex", "all"), default="simple")
    parser.add_argument("--config")
    parser.add_argument(
        "--catalog", help="Catalog directory or cable_templates; retain cable.product selection."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument(
        "--resolve-only", action="store_true", help="Save resolved settings without sampling or physics."
    )
    parser.add_argument("--sub-seed", action="append", default=[], metavar="NAME=INTEGER")
    parser.add_argument("--initialization-attempts", type=int, default=4)
    parser.add_argument("--skip-workspace-check", action="store_true", help="Record workspace screening as not_run.")
    parser.add_argument(
        "--require-workspace-check",
        action="store_true",
        help="Accept physical episodes only after passing the bounded robot workspace screen.",
    )
    parser.add_argument("--output", type=Path, default=Path("../runs/cable_episodes"))
    args = parser.parse_args()
    if args.count < 1 or args.initialization_attempts < 1 or args.seed < 0:
        parser.error("Counts and initialization attempts must be positive; seed must be nonnegative.")
    if args.require_workspace_check and (args.sample_only or args.skip_workspace_check):
        parser.error("--require-workspace-check requires physics and cannot be combined with --skip-workspace-check.")
    try:
        sub_seeds = {name: int(value) for name, value in (s.split("=", 1) for s in args.sub_seed)}
    except ValueError:
        parser.error("Sub-seeds must use NAME=INTEGER.")
    wp.config.log_level = wp.LOG_WARNING
    try:
        generator = EpisodeGenerator(args.config, catalog=args.catalog)
        scene = args.scene or generator.settings.get("scene", "both")
        scenes = ("routing", "removal") if scene == "both" else (scene,)
        levels = ("simple", "medium", "complex") if args.difficulty == "all" else (args.difficulty,)
        plans = [generator.resolve_config(scene, difficulty=level) for scene in scenes for level in levels]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    resolved_path = args.output / "resolved_config.json"
    resolved_path.write_text(json.dumps({"plans": plans}, indent=2) + "\n")
    if args.resolve_only:
        print(json.dumps({"resolved_config": str(resolved_path), "sampling_run": False, "physics_run": False}))
        return
    summary = []
    attempts = []
    sampling = []
    incomplete = False
    for scene in scenes:
        for level in levels:
            schedule = CableCountSchedule(
                generator.settings,
                args.count,
                enabled=scene == "removal" and not args.independent_counts and "cable" not in sub_seeds,
                difficulty=level,
            )
            batch = {"scene": scene, "difficulty": level, "skipped_full_bands": []}
            produced, seed = 0, args.seed - 1
            while produced < args.count:
                seed += 1
                if seed >= args.seed + (100 if schedule.bands else 1) * args.count:
                    incomplete = True
                    break
                count = generator.sample_wire_count(scene, seed, difficulty=level, sub_seeds=sub_seeds)
                if not schedule.can_accept(count):
                    batch["skipped_full_bands"].append({"seed": seed, "wire_count": count})
                    continue
                if not schedule.bands:
                    produced += 1
                directory = args.output / f"{scene}_{level}_{seed}"
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    record = generator.generate(scene, seed, difficulty=level, sub_seeds=sub_seeds)
                except ValueError as exc:
                    row = {
                        "scene": scene,
                        "difficulty": level,
                        "seed": seed,
                        "accepted": False,
                        "status": "sampling_rejected",
                        "error": str(exc),
                        "directory": str(directory.resolve()),
                        "evaluation": generator.resolve_config(scene, difficulty=level)["evaluation"],
                    }
                    (directory / "sampling_rejected.json").write_text(
                        json.dumps({**row, "config": generator.settings, "sub_seeds": sub_seeds}, indent=2) + "\n"
                    )
                    summary.append(row)
                    print(json.dumps(row), flush=True)
                    if not schedule.bands:
                        incomplete = True
                    continue
                accepted = args.sample_only
                physics_initialized = False
                workspace_rejected = False
                (directory / "resolved_config.json").write_text(
                    json.dumps(
                        {
                            **generator.resolve_config(scene, difficulty=level),
                            "sampled_wire_count": len(record.data["wires"]),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                for attempt in range(1 if args.sample_only else args.initialization_attempts):
                    record.save(directory / "episode.json")
                    if args.sample_only:
                        break
                    try:
                        initial = directory / "initial.npz"
                        meta_path = directory / "initial.json"
                        reuse = None
                        if initial.exists() and meta_path.exists():
                            meta = json.loads(meta_path.read_text())
                            if (
                                meta.get("physics_fingerprint") == record.physics_fingerprint
                                and meta.get("initialization_status") == "physics_initialized"
                            ):
                                reuse = initial
                        runtime = EpisodeRuntime(record, device=args.device, initial_state=reuse)
                        if record.data["validation"]["status"] != "physics_initialized":
                            raise ValueError("Runtime did not produce an accepted physical initialization.")
                        runtime.save_state(directory, "initial")
                        attempts.append(
                            initialization_attempt(
                                record,
                                attempt,
                                passed=True,
                                reused=reuse is not None,
                                candidate_id=str(directory.resolve()),
                            )
                        )
                        physics_initialized = True
                        accepted = True
                        break
                    except (ValueError, RuntimeError) as exc:
                        record.data["validation"].update(status="initialization_rejected", error=str(exc))
                        attempts.append(
                            initialization_attempt(
                                record,
                                attempt,
                                passed=False,
                                reused=reuse is not None,
                                error=str(exc),
                                candidate_id=str(directory.resolve()),
                            )
                        )
                        if "initialization" in record.data["validation"]:
                            record.data["validation"]["initialization"] = attempts[-1]["diagnostics"]
                        record.save(directory / f"rejected_{attempt:03d}.json")
                        if attempt + 1 < args.initialization_attempts:
                            # Keep fixture/task/cable/appearance/camera draws fixed.
                            original = record.data["sub_seeds"]
                            try:
                                record = generator.generate(
                                    scene,
                                    seed,
                                    difficulty=level,
                                    sub_seeds={**original, "initialization": original["initialization"] + 1},
                                )
                            except ValueError as sampling_error:
                                record.data["validation"]["resampling_error"] = str(sampling_error)
                                break
                if physics_initialized and not args.skip_workspace_check:
                    try:
                        record.data["validation"]["workspace_check"] = check_workspace(runtime)
                    except (ValueError, RuntimeError) as exc:
                        record.data["validation"]["workspace_check"] = {"status": "error", "reason": str(exc)}
                    if (
                        args.require_workspace_check
                        and record.data["validation"]["workspace_check"]["status"] != "passed_screen"
                    ):
                        accepted, workspace_rejected = False, True
                record.save(directory / "episode.json")
                row = {
                    "scene": scene,
                    "difficulty": level,
                    "seed": seed,
                    "accepted": accepted,
                    "status": "workspace_rejected" if workspace_rejected else record.data["validation"]["status"],
                    "fingerprint": record.fingerprint,
                    "directory": str(directory.resolve()),
                    **episode_observation(record),
                }
                summary.append(row)
                print(
                    json.dumps(
                        {
                            **{
                                key: row[key]
                                for key in ("scene", "difficulty", "seed", "accepted", "status", "directory")
                            },
                            "wire_count": row["sampled_wire_count"],
                            "workspace_check": row["workspace_check"]["status"],
                            "task_feasibility": row["task_feasibility"]["status"],
                        }
                    ),
                    flush=True,
                )
                if accepted:
                    schedule.accept(count)
                    if schedule.bands:
                        produced += 1
                elif not schedule.bands:
                    incomplete = True
            batch["count_bands"] = schedule.summary()
            sampling.append(batch)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "batch_sampling.json").write_text(json.dumps(sampling, indent=2) + "\n")
    (args.output / "initialization_attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
    (args.output / "diagnostics.json").write_text(
        json.dumps(summarize_randomization(summary, attempts, plans), indent=2) + "\n"
    )
    if incomplete or not any(row["accepted"] for row in summary):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
