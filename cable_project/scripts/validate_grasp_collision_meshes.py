# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Cross-check exported robot meshes using an independent FCL collision test."""

import argparse
import json
from pathlib import Path

import fcl
import numpy as np


def geometry(vertices, faces):
    model = fcl.BVHModel()
    model.beginModel(len(vertices), len(faces))
    model.addSubModel(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32))
    model.endModel()
    return fcl.CollisionObject(model)


def compare(a, b):
    request = fcl.CollisionRequest(num_max_contacts=64, enable_contact=True)
    collision = fcl.CollisionResult()
    count = int(fcl.collide(a, b, request, collision))
    contacts = [
        {"position_m": np.asarray(c.pos).tolist(), "depth_m": float(c.penetration_depth)} for c in collision.contacts
    ]
    distance = fcl.DistanceResult()
    value = float(fcl.distance(a, b, fcl.DistanceRequest(enable_nearest_points=True), distance))
    return {
        "collision": bool(count),
        "contact_count": count,
        "max_contact_depth_m": max((x["depth_m"] for x in contacts), default=None),
        "distance_m": value if np.isfinite(value) and value >= 0 else None,
        "contacts": contacts[:8],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = np.load(args.input, allow_pickle=False)
    results = {}
    for sample in ("actual", "fk_current", "fk_candidate"):
        objects = {}
        for arm in (0, 1):
            prefix = f"{sample}_arm{arm}_shape"
            for key in arrays.files:
                if key.startswith(prefix) and key.endswith("_vertices"):
                    name = key.removesuffix("_vertices")
                    shape = int(name.split("shape")[-1])
                    objects[(arm, shape)] = geometry(arrays[key], arrays[name + "_faces"])
        if not all((i, 21) in objects for i in (0, 1)):
            raise ValueError("Missing link-5 collision meshes")
        collision = compare(objects[(0, 21)], objects[(1, 21)])
        visual = []
        for left in sorted(k for k in objects if k[0] == 0 and k[1] != 21):
            for right in sorted(k for k in objects if k[0] == 1 and k[1] != 21):
                check = compare(objects[left], objects[right])
                visual.append({"left_shape": left[1], "right_shape": right[1], **check})
        distances = [v["distance_m"] for v in visual if v["distance_m"] is not None]
        results[sample] = {
            "collision_mesh": collision,
            "visual_mesh_any_intersection": any(v["collision"] for v in visual),
            "visual_mesh_min_distance_m": min(distances, default=None),
            "visual_mesh_pairs": visual,
        }
    result = {
        "method": "FCL triangle-mesh intersection and unsigned separation, no safety margin",
        "scope": "link-5 mesh surfaces only; visual meshes may not represent physical hardware exactly",
        "samples": results,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            {
                k: {
                    "collision_mesh": v["collision_mesh"],
                    "visual_mesh_any_intersection": v["visual_mesh_any_intersection"],
                    "visual_mesh_min_distance_m": v["visual_mesh_min_distance_m"],
                }
                for k, v in results.items()
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
