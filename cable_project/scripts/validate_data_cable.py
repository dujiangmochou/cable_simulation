# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the staged asset acceptance matrix and optionally record viewer videos.

Run USB-C's four scenarios first, then USB-A/C and HDMI using identical code.
Each run produces raw poses and per-frame maxima of substep measurements.
A failed scenario is retained with its log and does not count as a pass.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from cable_sim.data_cable import CableAssetConfig

ASSETS = ("usb_cc_60w_pvc_1m_white", "usb_ac_usb2_1m_white", "hdmi_18gbps_1m_black")
SCENARIOS = ("drop", "grab", "feedback", "edge")
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/data_cable"))
    parser.add_argument("--assets", nargs="+", choices=ASSETS, default=list(ASSETS))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--videos", action="store_true", help="Record GL video for each test, offscreen.")
    parser.add_argument("--ffmpeg", help="ffmpeg binary with libx264 support (also FFMPEG_BINARY).")
    parser.add_argument("--reuse", action="store_true", help="Read completed reports instead of rerunning them.")
    args = parser.parse_args()
    if args.frames < 120:
        parser.error("Use at least 120 frames to exercise impacts and the full loading schedule.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    previous = json.loads(summary_path.read_text())["runs"] if summary_path.exists() else []
    previous = {(row["asset"], row["scenario"]): row for row in previous}
    rows = []
    # Preserve stage order even if --assets was provided in a different order.
    for asset in ASSETS:
        if asset not in args.assets:
            continue
        for scenario in SCENARIOS:
            if scenario not in args.scenarios:
                continue
            stem = f"{asset}_{scenario}"
            report = args.output / f"{stem}.json"
            video = args.output / f"{stem}.mp4"
            command = [
                sys.executable,
                "-m",
                "cable_sim.examples",
                "data_cable",
                "--asset-config",
                str(ROOT / f"src/cable_sim/configs/cable_templates/{asset}.json"),
                "--scenario",
                scenario,
                "--device",
                args.device,
                "--num-frames",
                str(args.frames),
                "--report",
                str(report),
                "--test",
                "--viewer",
                "gl" if args.videos else "null",
            ]
            if args.videos:
                command.extend(["--headless", "--video", str(video)])
                if args.ffmpeg:
                    command.extend(["--ffmpeg", args.ffmpeg])
            prior = previous.get((asset, scenario), {})
            saved = json.loads(report.read_text()) if report.exists() else None
            configured = CableAssetConfig.load(ROOT / f"src/cable_sim/configs/cable_templates/{asset}.json").data
            reusable = (
                prior.get("passed", False)
                and prior.get("command") == command
                and saved is not None
                and saved["asset"] == configured
                and (not args.videos or video.exists())
            )
            if args.reuse and reusable:
                code = 0
            else:
                print(f"Running {stem}", flush=True)
                with (args.output / f"{stem}.log").open("w") as log:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"},
                        check=False,
                    )
                code = result.returncode
            row = {
                "asset": asset,
                "scenario": scenario,
                "returncode": code,
                "passed": False,
                "command": command,
                "report": str(report),
                "video": str(video) if video.exists() else None,
            }
            if report.exists():
                data = json.loads(report.read_text())
                maxima = data["maxima"]
                passed = (
                    max(
                        maxima["cable_table_penetration_m"],
                        maxima["plug_table_penetration_m"],
                        maxima["cube_penetration_m"],
                    )
                    <= 0.001
                    and maxima["mount_gap_m"] <= 0.001
                    and data["simulation_time_s"] >= args.frames / 60 - 1e-6
                )
                row.update(
                    maxima=maxima,
                    simulation_time_s=data["simulation_time_s"],
                    passed=code == 0 and passed,
                    modes=data["modes"],
                )
            rows.append(row)
            (args.output / "summary.json").write_text(json.dumps({"runs": rows}, indent=2) + "\n")
            print(f"{'PASS' if row['passed'] else 'FAIL'} {stem}", flush=True)
            if not row["passed"]:
                raise SystemExit(f"Acceptance failed; inspect {args.output / f'{stem}.log'}")
    print(f"Passed {len(rows)} scenarios. Summary: {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
