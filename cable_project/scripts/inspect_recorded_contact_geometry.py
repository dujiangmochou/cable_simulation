# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Query recorded geometry without advancing dynamics or claiming a state restore."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.examples.cable._physical_workcell import load_physical_workcell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("../runs/ten_cable_cut/random_initial"))
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--bodies", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    runtime, _basket, _guard, _setup = load_physical_workcell(args.initial, device="cpu")
    model, contacts = runtime.asset.model, runtime.asset.contacts
    shape_body, shape_type = model.shape_body.numpy(), model.shape_type.numpy()
    transforms, scales = model.shape_transform.numpy(), model.shape_scale.numpy()
    rows = []
    with np.load(args.recording / "poses.npz", allow_pickle=False) as recording:
        for frame in args.frames:
            poses = recording[f"poses_{frame:05d}"]
            runtime.asset.state.body_q.assign(poses)
            runtime.asset.pipeline.collide(runtime.asset.state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            shapes = [getattr(contacts, f"rigid_contact_shape{i}").numpy()[:count] for i in (0, 1)]
            points = [getattr(contacts, f"rigid_contact_point{i}").numpy()[:count] for i in (0, 1)]
            normals = contacts.rigid_contact_normal.numpy()[:count]
            for k in range(count):
                if not any(shape_body[s[k]] in args.bodies for s in shapes):
                    continue
                world, local, errors, shape_poses = [], [], [], []
                for side in (0, 1):
                    shape = shapes[side][k]
                    body = shape_body[shape]
                    pose = poses[body] if body >= 0 else np.array([0, 0, 0, 0, 0, 0, 1])
                    world.append(pose[:3] + rotate(pose[3:], points[side][k]))
                    shape_pose = np.r_[
                        pose[:3] + rotate(pose[3:], transforms[shape, :3]),
                        multiply(pose[3:], transforms[shape, 3:]),
                    ]
                    shape_poses.append(shape_pose.tolist())
                    point = rotate(inverse(shape_pose[3:]), world[-1] - shape_pose[:3])
                    local.append(point.tolist())
                    error = 0.0
                    if shape_type[shape] == int(newton.GeoType.CYLINDER):
                        error = max(0.0, abs(point[2]) - scales[shape, 1], np.linalg.norm(point[:2]) - scales[shape, 0])
                    elif shape_type[shape] == int(newton.GeoType.BOX):
                        error = max(0.0, float(np.max(np.abs(point) - scales[shape])))
                    errors.append(float(error))
                rows.append(
                    {
                        "frame": frame,
                        "shapes": [model.shape_label[s[k]] for s in shapes],
                        "bodies": [int(shape_body[s[k]]) for s in shapes],
                        "normal": normals[k].tolist(),
                        "surface_gap_m": float((world[1] - world[0]) @ normals[k]),
                        "shape_local_points_m": local,
                        "outside_shape_m": errors,
                        "shape_world_poses": shape_poses,
                        "shape_types": [int(shape_type[s[k]]) for s in shapes],
                        "shape_scales": [scales[s[k]].tolist() for s in shapes],
                    }
                )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        json.dumps({"contacts": len(rows), "invalid": [r for r in rows if max(r["outside_shape_m"]) > 1e-5]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
