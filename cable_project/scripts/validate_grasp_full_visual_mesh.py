# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Check inter-arm visual mesh surfaces near a recorded candidate configuration."""

import argparse
import json
from pathlib import Path

import numpy as np
from validate_grasp_collision_meshes import compare, geometry

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._franka_fixture import FrankaFixture
from cable_sim.examples.cable._physical_workcell import set_joints


def visible_parts(arm):
    raw = arm.raw
    parts = []
    for i in range(raw.shape_count):
        if not raw.shape_flags[i] & int(newton.ShapeFlags.VISIBLE):
            continue
        source = raw.shape_source[i]
        if source is None or not hasattr(source, "vertices"):
            continue
        body = raw.shape_body[i]
        if body < 0:
            continue
        local = np.asarray(raw.shape_transform[i])
        vertices = np.asarray(source.vertices, dtype=float) * np.asarray(raw.shape_scale[i])
        vertices = rotate(local[3:], vertices) + local[:3]
        pose = arm._poses[body]
        vertices = rotate(pose[3:], vertices) + pose[:3]
        faces = np.asarray(source.indices, dtype=np.int32).reshape(-1, 3)
        parts.append(
            {
                "shape": i,
                "body": raw.body_label[body],
                "lower": vertices.min(0),
                "upper": vertices.max(0),
                "object": geometry(vertices, faces),
            }
        )
    return parts


def lower_bound(a, b):
    gap = np.maximum(0, np.maximum(a["lower"] - b["upper"], b["lower"] - a["upper"]))
    return float(np.linalg.norm(gap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--replay-initial", type=Path, required=True)
    parser.add_argument("--scene-config", type=Path, required=True)
    parser.add_argument("--aux-measured-from-witness", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    witness = json.loads(args.witness.read_text())
    initial = json.loads(args.replay_initial.read_text())
    bases = json.loads(args.scene_config.read_text())["robot_bases_m"]
    arms = [
        FrankaFixture(base=base, yaw=-np.pi / 2, gripper=True, label=f"probe{i}", device="cpu")
        for i, base in enumerate(bases)
    ]
    auxiliary_q = witness["measured_joints_both_arms"][0] if args.aux_measured_from_witness else initial["joint_q"][0]
    set_joints(arms[0], auxiliary_q)
    out = {}
    for name, q in (("fk_current", witness["start_joints"]), ("fk_candidate", witness["candidate_joints"])):
        set_joints(arms[1], q)
        a, b = [visible_parts(arm) for arm in arms]
        candidates = sorted((lower_bound(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b))
        minimum, closest, intersections = float("inf"), None, []
        checked = 0
        for bound, i, j in candidates:
            if bound > minimum:
                break
            checked += 1
            result = compare(a[i]["object"], b[j]["object"])
            distance = result["distance_m"] if result["distance_m"] is not None else 0.0
            if distance < minimum:
                minimum = distance
                closest = {
                    "arm0_shape": a[i]["shape"],
                    "arm0_body": a[i]["body"],
                    "arm1_shape": b[j]["shape"],
                    "arm1_body": b[j]["body"],
                    **result,
                }
            if result["collision"]:
                intersections.append(
                    {
                        "arm0_shape": a[i]["shape"],
                        "arm0_body": a[i]["body"],
                        "arm1_shape": b[j]["shape"],
                        "arm1_body": b[j]["body"],
                    }
                )
        out[name] = {
            "visual_mesh_min_distance_m": minimum,
            "closest_pair": closest,
            "visible_mesh_intersections": intersections,
            "mesh_pair_checks": checked,
            "visible_mesh_parts_per_arm": [len(a), len(b)],
        }
    auxiliary_source = "blocked-step measured joints" if args.aux_measured_from_witness else "initial measured joints"
    result = {
        "samples": out,
        "limitation": f"Helper arm forward kinematics reconstructed from {auxiliary_source}; non-mesh visual shapes excluded. This is not a safety certification of real hardware.",
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
