# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run reproducible scissor geometry/topology tests and physical demo scenarios."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    """Write logs and an acceptance matrix; return nonzero on any failed check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("../runs/scissors/validation"))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    if args.frames < 240:
        parser.error("--frames must be at least 240 to cover both 2 s scissor cycles.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    commands = []
    if not args.skip_tests:
        commands.append(
            (
                "unit_and_asset_regression",
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "-v",
                    "cable_sim.tests.test_scissors",
                    "cable_sim.tests.test_data_cable",
                ],
            )
        )
    for name in ("slack", "taut", "plug", "fast"):
        command = [
            sys.executable,
            "-m",
            "cable_sim.examples",
            "cable_scissors",
            "--viewer",
            "null",
            "--device",
            args.device,
            "--num-frames",
            str(args.frames),
            "--cuts",
            "2",
            "--test",
            "--scenario",
            "taut" if name == "fast" else name,
            "--report",
            str(args.output / f"{name}.json"),
        ]
        if name == "fast":
            command.append("--fast-close")
        commands.append((name, command))
    for name, command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        (args.output / f"{name}.log").write_text(result.stdout + result.stderr)
        row = {"case": name, "command": command, "exit_code": result.returncode}
        report = args.output / f"{name}.json"
        if report.exists():
            data = json.loads(report.read_text())
            row.update(
                {
                    "cuts": len(data["events"]),
                    "fragments": data["final"]["fragments"],
                    "reference_length_error_m": data["final"]["reference_length_m"]
                    - data["initial"]["reference_length_m"],
                    "mass_error_kg": data["final"]["cable_mass_kg"] - data["initial"]["cable_mass_kg"],
                    "all_states_finite": all(v["finite"] for v in data["history"]),
                    "max_fixture_error_m": max(v["tool_pose_error_m"] for v in data["history"]),
                    "max_held_plug_error_m": max(v["kinematic_plug_error_m"] for v in data["history"]),
                    "min_wrist_height_m": min(v["mount_pose"][2] for v in data["history"]),
                }
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    if any(row["exit_code"] != 0 or ("cuts" in row and (row["cuts"] != 2 or row["fragments"] != 3)) for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
