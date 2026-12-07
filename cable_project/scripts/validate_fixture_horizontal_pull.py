# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit force transmission, depth and material slip in the horizontal pull test."""

import argparse
import json
from pathlib import Path

import numpy as np
from probe_fixture_horizontal_pull import build_scene

from cable_sim._data_cable_geometry import rotate


def audit_trial(path):
    """Follow the same material points from closure through the pull hold [m]."""
    report = json.loads((path / "report.json").read_text())
    asset, station = build_scene(argparse.Namespace(**report["settings"]))
    with np.load(path / "states.npz", allow_pickle=False) as saved:
        poses, velocities = saved["poses"], saved["velocities"]
    rows = report["history"][1::2]
    if poses.shape != (len(rows), asset.model.body_count, 7) or not np.isfinite(poses).all():
        raise AssertionError("Invalid or incomplete physical pose recording")
    if not np.isfinite(velocities).all():
        raise AssertionError("Nonfinite recorded velocities")
    first = next(i for i, row in enumerate(rows) if row["time_s"] >= 2)
    slip = []
    for side in range(2):
        p = poses[first]
        plane = p[station.bodies[side * 3], 1]
        tangent = rotate(p[asset.rod_bodies, 3:], [0, 0, 1])
        axial = np.abs(tangent[:, 1]) > 1e-8
        along = (plane - p[asset.rod_bodies, 1]) / np.where(axial, tangent[:, 1], np.inf)
        # A stretched joint may straddle the centre plane. Track real rod
        # material inside the finite 12 mm pad instead of rejecting that grip.
        along = np.clip(along, -np.asarray(asset.lengths) / 2, np.asarray(asset.lengths) / 2)
        points = p[asset.rod_bodies, :3] + tangent * along[:, None]
        candidates = np.flatnonzero((np.abs(points[:, 1] - plane) < 0.006) & (np.abs(points[:, 0]) < 0.004))
        if not len(candidates):
            raise AssertionError("Cable material is absent from a gripper pad at pull start")
        i = min(candidates, key=lambda j: np.linalg.norm(points[j] - [0, plane, p[station.bodies[side * 3], 2]]))
        body, local = asset.rod_bodies[i], along[i]
        track = poses[:, body, :3] + rotate(poses[:, body, 3:], [0, 0, 1]) * local
        relative = track - poses[:, station.bodies[side * 3], :3]
        drift = np.linalg.norm(relative - relative[first], axis=1)
        slip.append(float(max(drift[j] for j, row in enumerate(rows) if 2 <= row["time_s"] < 8)))
    held = [r for r in rows if 6 <= r["time_s"] < 8]
    profile = report.get("z_profile")
    overlap_limit = 0.0005 if not profile else 0.0022 - profile["core"]["radius_m"] + 0.0002
    checks = {
        "finite_complete_recording": True,
        "unchanged_flags_and_masses": report["dynamic_flags_unchanged"] and report["masses_unchanged"],
        "horizontal_carriage_height_error_below_20um": report["maximum_carriage_height_error_m"] < 2e-5,
        "fixture_overlap_within_declared_model": report["maximum_fixture_penetration_m"] < overlap_limit,
        "both_finger_contacts_present_during_hold": all(
            min(min(pair) for pair in r["jaw_normal_N"]) > 0.1 for r in held
        ),
        "material_slip_during_pull_below_2mm": max(slip) < 0.002,
        "no_gripper_contact_at_end": max(max(pair) for pair in rows[-1]["jaw_normal_N"]) < 0.01,
    }
    return {"checks": checks, "maximum_material_slip_m": slip}


def main():
    """Require valid mechanics and distinguish that from the observed seating outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    comparison = json.loads((args.directory / "comparison.json").read_text())
    result = {name: audit_trial(args.directory / name) for name in ("pull", "no_pull")}
    pull, control = comparison["pull"], comparison["no_pull"]
    result["force_checks"] = {
        "both_sides_transmit_outward_tension": min(pull["mean_hold_tension_N"]) > 0.5,
        "downward_load_increases_with_pull": pull["mean_hold_downward_gripper_force_N"]
        - control["mean_hold_downward_gripper_force_N"]
        > 0.1,
        "fixture_upward_reaction_increases_with_pull": pull["mean_hold_fixture_vertical_force_N"]
        - control["mean_hold_fixture_vertical_force_N"]
        > 0.1,
    }
    result["passed"] = all(all(result[name]["checks"].values()) for name in ("pull", "no_pull")) and all(
        result["force_checks"].values()
    )
    result["seated_during_pull"] = pull["seated_during_pull"]
    result["retained_after_release"] = pull["retained_after_release"]
    (args.directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
