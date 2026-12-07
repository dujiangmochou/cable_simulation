# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert the supplied fixture set from millimeters to mounted SI meshes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Retain every source triangle and record the rigid mounting transform."""
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("src/cable_sim/assets/user_fixture_v1"))
    args = parser.parse_args()
    specs = {
        "clip_Xiaolong_v1": {
            "source_sha256": "88b8f98a3fe991637f44818487ee1359eb8c75bd0462bfa0a28bf7721e5c1b47",
            "type": "c",
            "guide_center_m": [0, 0, 0.010],
            "guide_axis": 1,
        },
        "clip_support_v1": {
            "source_sha256": "134674fdf604f91a9eef2929120fa3e46aedfa91de48b78166f12c3bf6ac2629",
            "type": "base",
        },
        "round_clip_v1": {
            "source_sha256": "a56666586d30407bcb0d284cac55759921b5e10259609fe5272a1bdf4cf2fc26",
            "type": "peg",
            "stem_radius_m": 0.015,
            "wrap_height_m": 0.025,
        },
    }
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, spec in specs.items():
        path = args.source / f"{name}.STL"
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != spec["source_sha256"]:
            raise ValueError(f"Remeasure the mounting and guide datums for the changed source: {path}")
        mesh = trimesh.load(path, force="mesh")
        if not mesh.is_watertight or len(mesh.split()) != 1:
            raise ValueError(f"Require a closed, single-part source: {path}")
        # All three exports have their mounting underside on source Y=0.
        foot = mesh.vertices[np.isclose(mesh.vertices[:, 1], 0, atol=1e-6)]
        origin = (foot.min(0) + foot.max(0)) / 2
        vertices = ((mesh.vertices - origin) @ rotation.T * 0.001).astype(np.float32)
        faces = mesh.faces.astype(np.int32)
        (args.output / path.name).write_bytes(payload)
        np.savez_compressed(args.output / f"{name}.npz", vertices=vertices, triangles=faces)
        spec.update(
            source_file=path.name,
            mesh=f"{name}.npz",
            source_origin_mm=origin.tolist(),
            source_to_mounted_rotation=rotation.tolist(),
            bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()],
            dimensions_m=np.ptp(vertices, axis=0).tolist(),
            vertex_count=len(vertices),
            triangle_count=len(faces),
            watertight=True,
        )
    manifest = {
        "source": "User-supplied fixture STL set",
        "rights": "User-provided CAD; original rights retained.",
        "scale_to_m": 0.001,
        "source_units": "STL has no unit tag; interpreted as mm from 30/60 mm mounting feet and 4.5 mm bores.",
        "frame": "Right-handed, +Z up; origin at mounting-foot bounding-box center on its underside.",
        "geometry_changes": "Rigid rotation/translation and mm-to-m conversion only; all source triangles retained.",
        "mounting": "Place by local_xy_m. Source bores are retained; board screw compatibility is not assumed.",
        "physics": "Fixed concave meshes, shared by rendering and collision; no elastic snap-in or retention model.",
        "support_assembly": "No legacy wire-to-base adapter is added to the replacement support.",
        "assets": specs,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
