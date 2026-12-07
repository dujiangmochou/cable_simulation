# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert the supplied Y_clip_v1 STL to its mounted SI frame, without remeshing."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("src/cable_sim/assets/user_y_clip_v1"))
    args = parser.parse_args()
    payload = args.source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != "ea459eb393de0ed98f5fa263f0ea6ff6e3a94e91ca9f332624602d3affcfa971":
        raise ValueError("New STL revision: remeasure the mounting frame and slot before importing.")
    source = trimesh.load(args.source, force="mesh")
    assert source.is_watertight and len(source.split()) == 1
    # The 9.5 mm source Z dimension is the channel axis, not its mounted height.
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    origin = np.array([15.0, 0, 4.75])
    vertices = ((source.vertices - origin) @ rotation.T * 0.001).astype(np.float32)
    faces = source.faces.astype(np.int32)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    section = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, 0, 0])
    dz = section[:, 1, 2] - section[:, 0, 2]
    fraction = (0.010 - section[:, 0, 2]) / np.where(abs(dz) > 1e-10, dz, np.inf)
    selected = (abs(dz) > 1e-10) & (fraction >= 0) & (fraction <= 1)
    x = section[selected, 0, 0] + fraction[selected] * np.diff(section[selected, :, 0], axis=1).ravel()
    width = 2 * float(x[x > 0].min())
    assert abs(width - 0.007) < 1e-8
    inner = vertices[np.isclose(abs(vertices[:, 0]), 0.0035, atol=1e-8)]
    straight_top = float(inner[:, 2].max())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "Y_clip_v1.STL").write_bytes(payload)
    np.savez_compressed(args.output / "mesh.npz", vertices=vertices, triangles=faces)
    manifest = {
        "asset": "Y-Clip-v1",
        "source": "User-supplied Y_clip_v1.STL",
        "source_file": "Y_clip_v1.STL",
        "source_sha256": digest,
        "rights": "User-provided CAD; original rights retained.",
        "source_units": "STL has no unit tag; interpreted as mm from 30 mm base, 20 mm hole pitch and 4.5 mm bores.",
        "scale_to_m": 0.001,
        "source_origin_mm": origin.tolist(),
        "source_to_mounted_rotation": rotation.tolist(),
        "frame": "Right-handed; source +Y becomes mounted +Z; source +Z becomes mounted -Y. Base underside z=0, hole midpoint x=y=0.",
        "mesh": "mesh.npz",
        "dimensions_m": np.ptp(vertices, axis=0).tolist(),
        "bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "vertex_count": len(vertices),
        "triangle_count": len(faces),
        "watertight": True,
        "geometry_changes": "Rigid rotation/translation and mm-to-m conversion only. Original complete base and all triangles retained.",
        "base_thickness_m": 0.004,
        "mount_holes_m": [[-0.01, 0], [0.01, 0]],
        "hole_diameter_m": 0.0045,
        "mounting": "Keep complete base flat on board; existing local_xy_m gives its hole midpoint. No extra pedestal.",
        "straight_slot_width_m": width,
        "floor_center_height_m": 0.004,
        "straight_slot_top_m": straight_top,
        "axial_length_m": 0.0095,
        "guide_center_m": [0, 0, 0.009],
        "guide_axis": 1,
        "slot_centerline_predicate": {
            "half_span": 0.0045,
            "half_width": 0.0013,
            "z_range": [0.00545, straight_top - 0.0022],
        },
        "predicate_basis": "Same continuous target-material-span test; planes 0.25 mm inside each end. Centered 2.2 mm jacket fits between 7 mm walls and below straight-to-flare transition; the 1.45 mm core stays above the 4 mm floor. Original jacket-compression contact audit remains mandatory.",
        "physics": "Original fixed concave collision mesh, Z-harness contact profile unchanged; no elastic fixture deformation added.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
