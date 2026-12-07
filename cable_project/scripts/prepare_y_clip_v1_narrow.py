# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Narrow the user Y slot by translating its uprights, preserving the base."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def narrow_vertices(vertices, *, base_height_m, width_change_m):
    """Translate both complete uprights and their shared base-surface seams."""
    result = vertices.copy()
    on_base = np.isclose(vertices[:, 2], base_height_m, atol=1e-8, rtol=0)
    root_seam = on_base & (np.abs(vertices[:, 0]) <= 0.00550001)
    moving = (vertices[:, 2] > base_height_m + 1e-8) | root_seam
    shift = width_change_m / 2
    if np.min(np.abs(vertices[moving, 0])) <= shift:
        raise ValueError("Requested width would collapse the two root fillets.")
    result[moving, 0] -= np.sign(vertices[moving, 0]) * shift
    return result, moving


def main():
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("src/cable_sim/assets/user_y_clip_v1"))
    parser.add_argument("--output", type=Path, default=Path("src/cable_sim/assets/user_y_clip_v1_slot3p3"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Derived asset output must be a new directory.")
    spec = json.loads((args.source / "manifest.json").read_text())
    assert spec["source_sha256"] == "ea459eb393de0ed98f5fa263f0ea6ff6e3a94e91ca9f332624602d3affcfa971"
    with np.load(args.source / "mesh.npz") as data:
        original, faces = data["vertices"], data["triangles"]
    desired = 0.0033
    change = spec["straight_slot_width_m"] - desired
    vertices, moving = narrow_vertices(original, base_height_m=spec["base_thickness_m"], width_change_m=change)
    old = trimesh.Trimesh(original, faces, process=False)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert old.is_watertight and mesh.is_watertight and len(mesh.split()) == 1
    assert np.all(mesh.area_faces > 1e-12)
    np.testing.assert_allclose(mesh.face_normals, old.face_normals, atol=1e-5)
    np.testing.assert_allclose(mesh.volume, old.volume, rtol=1e-6)
    np.testing.assert_array_equal(vertices[:, 1:], original[:, 1:])
    np.testing.assert_array_equal(vertices[~moving], original[~moving])
    upper = np.any(original[faces, 2] > spec["base_thickness_m"] + 1e-8, axis=1)
    # Front/back triangles share the coplanar base face; their triangulation can stretch.
    end_face = np.ptp(original[faces, 1], axis=1) < 1e-9
    upper_surface = upper & ~end_face
    shifts = vertices[faces] - original[faces]
    np.testing.assert_allclose(shifts[upper_surface], np.repeat(shifts[upper_surface, :1], 3, axis=1), atol=1e-9)
    section = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, 0, 0])
    delta = section[:, 1] - section[:, 0]
    fraction = (0.010 - section[:, 0, 2]) / np.where(abs(delta[:, 2]) > 1e-10, delta[:, 2], np.inf)
    selected = (abs(delta[:, 2]) > 1e-10) & (fraction >= 0) & (fraction <= 1)
    x = section[selected, 0, 0] + fraction[selected] * delta[selected, 0]
    width = 2 * float(x[x > 0].min())
    assert abs(width - desired) < 1e-8
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "mesh.npz", vertices=vertices, triangles=faces)
    # Export in the original STL's millimeters and side-oriented source frame.
    raw = vertices.astype(float) * 1000 @ np.array(spec["source_to_mounted_rotation"])
    raw += spec["source_origin_mm"]
    derived_stl = args.output / "Y_clip_v1_slot3p3.STL"
    derived_stl.write_bytes(trimesh.Trimesh(raw, faces, process=False).export(file_type="stl"))
    spec.update(
        asset="Y-Clip-v1-slot3p3",
        source="User-authorized 3.3 mm slot derivative of complete Y_clip_v1.STL",
        original_source_file="../user_y_clip_v1/Y_clip_v1.STL",
        source_file=derived_stl.name,
        derived_stl_sha256=hashlib.sha256(derived_stl.read_bytes()).hexdigest(),
        straight_slot_width_m=width,
        original_straight_slot_width_m=spec["straight_slot_width_m"],
        geometry_changes="Translate each complete upright and root fillet inward by 1.85 mm; relocate shared coplanar base seam vertices. Preserve base volume/exterior planes, holes, all y/z coordinates, wall thickness, fillet shape, triangle connectivity and total height.",
        upright_translation_m_per_side=change / 2,
        moved_vertex_count=int(moving.sum()),
        validation={
            "watertight_single_solid": True,
            "face_normals_unchanged": True,
            "volume_unchanged": True,
            "non_base_non_end_faces_rigidly_translated": True,
            "mount_hole_and_base_perimeter_vertices_unchanged": True,
            "measured_slot_width_m": width,
        },
    )
    spec["slot_centerline_predicate"] = {
        "half_span": 0.0045,
        "half_width": 0.0003,
        "z_range": [0.00545, spec["straight_slot_top_m"] - 0.0018],
    }
    spec["predicate_basis"] = (
        "Contact-model interference seating for 3.6 mm cable in 3.3 mm slot; same +/-0.3 mm alignment as prior interference trial; uncompressed envelope measured separately; original jacket/core abnormal limits mandatory."
    )
    (args.output / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(
        json.dumps(
            {
                "slot_width_m": width,
                "height_m": np.ptp(vertices[:, 2]).item(),
                "moved_vertices": int(moving.sum()),
                "volume_m3": mesh.volume,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
