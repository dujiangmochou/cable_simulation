# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit visual acquisition, feedback evidence and actual local scissor cuts."""

import argparse
import json
from pathlib import Path

import numpy as np

from cable_sim.examples.cable._endpoint_perception import endpoint_candidates, image_digest


def audit(path):
    from PIL import Image

    report = json.loads(path.read_text())
    rows, events = report["history"], report["events"]
    if report["failure"] or report["endpoint_outcome"] != "complete" or len(events) != 1:
        raise AssertionError("Require a complete, successful physical endpoint loop.")
    if not rows or not all(row["finite"] for row in rows):
        raise AssertionError("Empty/nonfinite physics recording.")
    acquisition = Path(report["settings"]["perception_output"]) / "acquisition"
    camera = json.loads((acquisition / "camera.json").read_text())
    perception = report["endpoint_perception"]
    result_dir = Path(perception["sam3_results"])
    inference = json.loads((result_dir / "results.json").read_text())
    digest = image_digest(acquisition / "rgb.png")
    if not digest == inference["input_sha256"] == perception["input_sha256"]:
        raise AssertionError("Inference does not belong to the actual acquisition RGB.")
    repeated = endpoint_candidates(
        result_dir,
        np.asarray(Image.open(acquisition / "rgb.png")),
        np.load(acquisition / "depth_m.npy"),
        camera,
        table_z=report["scene"]["table_top_m"],
        threshold=report["settings"]["endpoint_threshold"],
    )
    if repeated["selected"] != perception["selected"]:
        raise AssertionError("Recorded selection cannot be reproduced from pixels/depth alone.")
    cycle = report["cycles"][0]
    if cycle["planned_cut_s_m"] is not None:
        raise AssertionError("A preset material cut coordinate leaked into the visual plan.")
    trigger = cycle["cut_trigger"]
    settings = report["settings"]
    if (
        not trigger["blocked"]
        or trigger["window_s"] < settings["stall_window"] - 1e-8
        or trigger["progress_m"] > settings["stall_progress"]
        or trigger["minimum_force_N"] < settings["resistance_threshold"]
    ):
        raise AssertionError("Cut lacks sustained force and low-progress evidence.")
    held = [
        row for row in rows if trigger["time_s"] - settings["stall_window"] <= row["motion_time_s"] <= trigger["time_s"]
    ]
    if not held or any(row["grasp_pad_contacts"] != 2 or row["grasp_error_m"] >= 0.015 for row in held):
        raise AssertionError("Cut was authorized without a stable contact grasp.")
    for event in events:
        if not np.all(np.array(event["clearance_m"]) <= -np.array(event["support_m"])):
            raise AssertionError("Cut has no complete blade-coverage witness.")
    observations = report["local_cut_observations"]
    if not observations or any("material_s_m" in observation for observation in observations):
        raise AssertionError("Missing independent local visible-depth targeting.")
    last_observation = max(
        (observation for observation in observations if observation["motion_time_s"] <= events[0]["detected_time_s"]),
        key=lambda observation: observation["motion_time_s"],
    )
    local_error = np.linalg.norm(np.array(events[0]["world_point_m"]) - last_observation["point_m"])
    if local_error > 0.006:
        raise AssertionError("Actual cut is inconsistent with the locally observed site.")
    mass_error = max(abs(row["total_mass_kg"] - rows[0]["total_mass_kg"]) for row in rows)
    length_error = max(abs(row["reference_length_m"] - rows[0]["reference_length_m"]) for row in rows)
    depth = max(row["arm_penetration_m"] for row in rows)
    if mass_error > 2e-6 or length_error > 1e-9 or depth > 0.001:
        raise AssertionError("Mass/length conservation or cross-arm clearance failed.")
    return {
        "passed": True,
        "source_report": str(path.resolve()),
        "source_sha256": image_digest(path),
        "rgb_sha256": digest,
        "checkpoint_sha256": inference["checkpoint_sha256"],
        "selected_endpoint": perception["selected"],
        "candidate_count": len(perception["candidates"]),
        "visual_binding_error_m": cycle["visual_binding_error_m"],
        "trigger": trigger,
        "local_observations": len(observations),
        "cut_site_error_m": float(local_error),
        "actual_cut_s_m": events[0]["material_s_m"],
        "physical_cut_count": len(events),
        "peak_arm_penetration_m": depth,
        "mass_error_kg": mass_error,
        "reference_length_error_m": length_error,
        "frames": len(rows),
        "simulated_duration_s": rows[-1]["motion_time_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
