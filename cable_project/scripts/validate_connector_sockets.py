# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validate aligned dynamic insertion/withdrawal and blocked insertion for each socket."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from cable_sim.connectors import ConnectorLibrary

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/connector_sockets"))
    parser.add_argument(
        "--connectors",
        nargs="+",
        choices=ConnectorLibrary.load().socket_names,
        default=list(ConnectorLibrary.load().socket_names),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--substeps", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--record-negative", action="store_true")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    previous_path = args.output / "summary.json"
    previous = json.loads(previous_path.read_text())["runs"] if previous_path.exists() else []
    previous = {(r["connector"], r["blocked"]): r for r in previous}
    rows = []
    for name in args.connectors:
        for blocked in (False, True):
            stem = name + ("_blocked" if blocked else "_insert")
            report = args.output / f"{stem}.json"
            video = args.output / f"{stem}.mp4"
            command = [
                sys.executable,
                "-m",
                "cable_sim.examples",
                "connector_socket",
                "--connector",
                name,
                "--device",
                args.device,
                "--viewer",
                "gl" if args.videos and (not blocked or args.record_negative) else "null",
                "--num-frames",
                "140" if blocked else "240",
                "--test",
                "--report",
                str(report),
                "--segments",
                str(args.segments),
                "--substeps",
                str(args.substeps),
                "--iterations",
                str(args.iterations),
                "--settle-seconds",
                str(args.settle_seconds),
            ]
            if blocked:
                command.append("--blocked")
            if args.videos and (not blocked or args.record_negative):
                command.extend(["--headless", "--video", str(video)])
                if args.ffmpeg:
                    command.extend(["--ffmpeg", args.ffmpeg])
            old = previous.get((name, blocked), {})
            if args.reuse and old.get("passed") and old.get("command") == command and report.exists():
                code = 0
            else:
                print("Running", stem, flush=True)
                with (args.output / f"{stem}.log").open("w") as log:
                    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
                code = result.returncode
            row = {
                "connector": name,
                "blocked": blocked,
                "command": command,
                "returncode": code,
                "passed": code == 0,
                "report": str(report),
                "video": str(video) if video.exists() else None,
            }
            if report.exists():
                d = json.loads(report.read_text())
                history = d["history"]
                row.update(
                    max_penetration_m=max(r["max_contact_penetration_m"] for r in history),
                    max_depth_m=max(r["insertion_depth_m"] for r in history),
                    min_seat_error_m=min(abs(r["seat_error_m"]) for r in history),
                    final_depth_m=history[-1]["insertion_depth_m"],
                    seated_frames=sum(r["seated"] for r in history),
                    max_socket_contacts=max(r["socket_contacts"] for r in history),
                    resistance_states=sorted({r.get("resistance_state", "unrecorded") for r in history}),
                    max_resistance_force_N=max(abs(r.get("resistance_force_N", 0)) for r in history),
                )
            else:
                row["passed"] = False
            logpath = args.output / f"{stem}.log"
            if logpath.exists() and "overflowed" in logpath.read_text():
                row["passed"] = False
                row["error"] = "Contact capacity overflow"
            rows.append(row)
            previous_path.write_text(json.dumps({"runs": rows}, indent=2) + "\n")
            print("PASS" if row["passed"] else "FAIL", stem, flush=True)
            if not row["passed"]:
                raise SystemExit(f"Inspect {args.output / f'{stem}.log'}")
    print(f"Passed {len(rows)} dynamic mating cases: {previous_path}", flush=True)


if __name__ == "__main__":
    main()
