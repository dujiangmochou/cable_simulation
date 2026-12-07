# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run extraction/cutting and counterfactual controls on the same contacting pile."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.viewer
from cable_sim.examples.cable.example_dual_franka_tangled_cut import Example


def audit(report, expected_cuts, *, open_hand=False, threshold_control=False):
    rows, events = report["history"], report["events"]
    if not rows or not all(row["finite"] for row in rows):
        raise AssertionError("Nonfinite or empty recording.")
    if len(events) != expected_cuts:
        raise AssertionError(f"Expected {expected_cuts} cuts, found {len(events)}.")
    if max(abs(row["total_mass_kg"] - rows[0]["total_mass_kg"]) for row in rows) > 2e-6:
        raise AssertionError("A cut changed the model's total mass.")
    if max(abs(row["reference_length_m"] - rows[0]["reference_length_m"]) for row in rows) > 1e-9:
        raise AssertionError("A cut changed reference length.")
    if max(row["tool_mount_error_m"] for row in rows) > 2e-6:
        raise AssertionError("Scissors detached from the wrist.")
    arm_depth = max(row["arm_penetration_m"] for row in rows) if "arm_penetration_m" in rows[0] else None
    if arm_depth is not None and arm_depth > 0.001:
        raise AssertionError("Robot links or cutter intersected the other arm.")
    if max(row["cross_wire_contacts"] for row in rows) < 10:
        raise AssertionError("Insufficient inter-wire contact.")
    # The stock contact pad extends 9.25 mm below the downward-facing TCP.
    minimum_pad_clearance = min(row["left_tcp"][2] for row in rows) - report["scene"]["table_top_m"] - 0.00925
    if minimum_pad_clearance < -0.0001:
        raise AssertionError("The stock gripper passed through the mat.")
    if open_hand and max(row["grasp_lift_m"] for row in rows) > 0.05:
        raise AssertionError("The open gripper lifted the target.")
    if threshold_control and any(cycle.get("cut_trigger") for cycle in report["cycles"]):
        raise AssertionError("The force threshold was bypassed.")
    held_summary = []
    for cycle in range(1, expected_cuts + 1):
        held = [
            row
            for row in rows
            if row["cycle"] == cycle and Example.extract_end - 0.1 <= row["cycle_time_s"] <= Example.aim_end
        ]
        if not held or min(row["grasp_lift_m"] for row in held) < 0.6 * report["settings"]["lift_height"]:
            raise AssertionError(f"Cycle {cycle} failed to lift the strand.")
        error = max(row["grasp_error_m"] for row in held)
        contact_fraction = float(np.mean([row["grasp_pad_contacts"] == 2 for row in held]))
        if error > 0.025 or contact_fraction < 0.8:
            raise AssertionError(f"Cycle {cycle} lost its contact grasp.")
        if not report["cycles"][cycle - 1].get("cut_trigger"):
            raise AssertionError("Cut without resisted partial extraction.")
        held_summary.append(
            {
                "cycle": cycle,
                "minimum_lift_m": min(row["grasp_lift_m"] for row in held),
                "maximum_tracking_error_m": error,
                "two_pad_fraction": contact_fraction,
            }
        )
    for event in events:
        if not np.all(np.asarray(event["clearance_m"]) <= -np.asarray(event["support_m"])):
            raise AssertionError("Cut lacks a complete blade-coverage witness.")
    return {
        "passed": True,
        "cuts": len(events),
        "fragments": report["final"]["fragments"],
        "peak_cross_wire_contacts": max(row["cross_wire_contacts"] for row in rows),
        "peak_arm_penetration_m": arm_depth,
        "minimum_pad_clearance_m": minimum_pad_clearance,
        "held": held_summary,
        "cycles": report["cycles"],
    }


def run_case(name, options, directory, device):
    args = Example.create_parser().parse_args(["--viewer", "null", "--device", device, "--quiet", *options])
    args.report = str(directory / f"{name}.json")
    viewer = newton.viewer.ViewerNull(num_frames=args.num_frames)
    example = Example(viewer, args)
    try:
        for _ in range(args.num_frames):
            example.step()
            if example.failure:
                raise AssertionError(example.failure)
        if name != "unreachable_force_threshold":
            example.test_final()
        # Verify both original connectors of every cable remain dynamic.
        plugs = list(example.asset.plug_bodies)
        for asset, bodies in zip(example.bundle.assets, example.bundle.bodies, strict=True):
            plugs.extend(bodies[asset.plug_bodies])
        flags = example.model.body_flags.numpy()[plugs]
        if len(plugs) != 2 * len(example.wires) or np.any(flags & int(newton.BodyFlags.KINEMATIC)):
            raise AssertionError("A product connector is missing or kinematic.")
    finally:
        example.save_report()
        viewer.close()
    return json.loads(Path(args.report).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("../runs/tangled_workcell/validation"))
    parser.add_argument(
        "--reuse-positive", type=Path, help="Audit an existing complete GL/physics recording, then run controls."
    )
    args = parser.parse_args()
    wp.set_device(args.device)
    wp.config.log_level = wp.LOG_WARNING
    args.output.mkdir(parents=True, exist_ok=True)
    positive = (
        json.loads(args.reuse_positive.read_text())
        if args.reuse_positive
        else run_case("positive", [], args.output, args.device)
    )
    result = {"positive": audit(positive, 2)}
    print("PASS two extraction/cut cycles", flush=True)
    controls = [
        ("open_hand", ["--no-grasp"], {"open_hand": True}),
        ("no_cut", ["--no-cut"], {}),
        ("unreachable_force_threshold", ["--resistance-threshold", "1000000"], {"threshold_control": True}),
    ]
    for name, flags, checks in controls:
        report = run_case(name, ["--cycles", "1", "--num-frames", "600", *flags], args.output, args.device)
        result[name] = audit(report, 0, **checks)
        print(f"PASS {name}: no cuts", flush=True)
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
