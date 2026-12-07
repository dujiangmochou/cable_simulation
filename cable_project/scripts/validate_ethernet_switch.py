# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run dynamic seating/withdrawal at every switch port and blocked cases on both banks."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root.parent / "runs/ethernet_switch")
    parser.add_argument("--switch-assets", type=Path, default=root.parent / "runs/ethernet_switch/assets")
    parser.add_argument("--ports", nargs="+", type=int, choices=range(1, 9), default=list(range(1, 9)))
    parser.add_argument("--blocked-ports", nargs="*", type=int, choices=range(1, 9), default=[1, 5])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--substeps", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--settle-seconds", type=float, default=0.25)
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError("Require positive --jobs.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    def run(case):
        port, blocked = case
        stem = f"port_{port}" + ("_blocked" if blocked else "")
        report = args.output / f"{stem}.json"
        command = [
            sys.executable,
            "-m",
            "cable_sim.examples",
            "ethernet_switch",
            "--viewer",
            "null",
            "--port",
            str(port),
            "--num-frames",
            "140" if blocked else "240",
            "--test",
            "--report",
            str(report),
            "--switch-assets",
            str(args.switch_assets.resolve()),
            "--device",
            args.device,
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
        print("Running", stem, flush=True)
        logpath = args.output / f"{stem}.log"
        with logpath.open("w") as log:
            code = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        row = {
            "port": port,
            "blocked": blocked,
            "passed": code == 0,
            "returncode": code,
            "command": command,
            "report": str(report),
        }
        if report.exists():
            data = json.loads(report.read_text())
            history = data["history"]
            row.update(
                max_penetration_m=max(r["max_contact_penetration_m"] for r in history),
                seated_frames=sum(r["seated"] for r in history),
                final_depth_m=history[-1]["insertion_depth_m"],
                max_socket_contacts=max(r["socket_contacts"] for r in history),
            )
        else:
            row["passed"] = False
        if "overflowed" in logpath.read_text():
            row.update(passed=False, error="Contact capacity overflow")
        print("PASS" if row["passed"] else "FAIL", stem, flush=True)
        return row

    rows = []
    cases = [(port, False) for port in args.ports] + [(port, True) for port in args.blocked_ports]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(run, case) for case in cases]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            rows.sort(key=lambda r: (r["blocked"], r["port"]))
            (args.output / "validation_runs.json").write_text(json.dumps({"runs": rows}, indent=2) + "\n")
    result = {
        "passed": all(row["passed"] for row in rows),
        "case_count": len(rows),
        "cad_mesh_sha256": hashlib.sha256((args.switch_assets / "sw008.npz").read_bytes()).hexdigest(),
        "settings": {
            key: getattr(args, key) for key in ("segments", "substeps", "iterations", "settle_seconds", "device")
        },
        "runs": rows,
    }
    (args.output / "validation_runs.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit("Inspect the failed port logs.")
    print(f"Passed {len(rows)} switch insertion cases.", flush=True)


if __name__ == "__main__":
    main()
