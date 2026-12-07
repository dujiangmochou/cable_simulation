# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Cross-check all recorded visible mesh surfaces at exact blocked-state poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from validate_grasp_collision_meshes import compare, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = np.load(args.meshes, allow_pickle=False)
    witness = json.loads(args.witness.read_text())
    results = {}
    for stage in ("actual_all", "fk_current_all", "fk_candidate_all"):
        objects = [[], []]
        for arm in (0, 1):
            prefix = f"{stage}_arm{arm}_shape"
            for key in data.files:
                if not key.startswith(prefix) or not key.endswith("_vertices"):
                    continue
                name = key.removesuffix("_vertices")
                shape = int(name.split("shape")[-1])
                vertices = data[key]
                objects[arm].append(
                    {
                        "shape": shape,
                        "body": witness["shape_body_labels"][arm][str(shape)],
                        "lower": vertices.min(0),
                        "upper": vertices.max(0),
                        "object": geometry(vertices, data[name + "_faces"]),
                    }
                )
        candidates = []
        for i, left in enumerate(objects[0]):
            for j, right in enumerate(objects[1]):
                gap = np.maximum(0, np.maximum(left["lower"] - right["upper"], right["lower"] - left["upper"]))
                candidates.append((float(np.linalg.norm(gap)), i, j))
        minimum, closest, intersecting, checked = float("inf"), None, [], 0
        for bound, i, j in sorted(candidates):
            if bound > minimum:
                break
            checked += 1
            left, right = objects[0][i], objects[1][j]
            result = compare(left["object"], right["object"])
            distance = result["distance_m"] if result["distance_m"] is not None else 0.0
            info = {
                "arm0_shape": left["shape"],
                "arm0_body": left["body"],
                "arm1_shape": right["shape"],
                "arm1_body": right["body"],
                **result,
            }
            if distance < minimum:
                minimum, closest = distance, info
            if result["collision"]:
                intersecting.append(info)
        results[stage] = {
            "mesh_min_distance_m": minimum,
            "closest_pair": closest,
            "intersecting_pairs": intersecting,
            "mesh_pair_checks": checked,
            "visible_mesh_parts_per_arm": [len(x) for x in objects],
        }
    out = {
        "method": "Independent FCL triangle surfaces; poses exported from the live blocked state",
        "limitations": "Non-mesh visual geometry excluded; triangle-surface contact is not real hardware validation.",
        "samples": results,
    }
    with args.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
