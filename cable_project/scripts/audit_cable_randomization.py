# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Combine saved generation reports without sampling, solving IK or running physics."""

import argparse
import json
from pathlib import Path

from cable_sim._episode_diagnostics import episode_observation, summarize_randomization
from cable_sim.episodes import EpisodeRecord


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Batch output directories.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, attempts, plans = [], [], []
    if len({p.resolve() for p in args.input}) != len(args.input):
        parser.error("Repeated batch directories would inflate diagnostic denominators.")
    for directory in args.input:
        batch = json.loads((directory / "summary.json").read_text())
        for row in batch:
            episode = directory / Path(row["directory"]).name / "episode.json"
            if episode.exists() and row["status"] != "sampling_rejected":
                row.update(episode_observation(EpisodeRecord.load(episode)))
        rows.extend(batch)
        attempts.extend(json.loads((directory / "initialization_attempts.json").read_text()))
        plans.extend(json.loads((directory / "resolved_config.json").read_text())["plans"])
    keys = [(r["scene"], r["difficulty"], r["seed"], r.get("directory")) for r in rows]
    if len(set(keys)) != len(keys):
        parser.error("Repeated batch/candidate inputs would inflate diagnostic denominators.")
    report = summarize_randomization(rows, attempts, plans)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"diagnostics": str(args.output), "groups": len(report["groups"])}))
    if report["held_out"]["status"] == "violations_detected":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
