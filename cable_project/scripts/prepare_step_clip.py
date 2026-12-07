# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare the user-supplied STEP clip with its base bottom at Z=0 [m].

Run with ``uv run --no-sync --with cadquery python scripts/prepare_step_clip.py SOURCE``.
The measured guide datums below apply only to the pinned source revision.
Runtime uses the saved NumPy mesh and does not require CadQuery.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "88641735aed4da318d17b482408178e8723e1e45b73aae447aba7cac4bc9ca48"


def main():
    """Validate and tessellate the pinned CAD without changing its dimensions."""
    import cadquery as cq  # noqa: PLC0415

    root = Path(__file__).resolve().parents[1] / "src/cable_sim/assets/step_clip"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=root / "clip_rigid.step")
    parser.add_argument("--output", type=Path, default=root)
    args = parser.parse_args()
    payload = args.source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("STEP revision changed; remeasure its mounting and guide datums before conversion.")
    shape = cq.importers.importStep(str(args.source)).val()
    if not shape.isValid() or len(shape.Solids()) != 1:
        raise ValueError("Require the original valid, single-solid clip.")
    box = shape.BoundingBox()
    points, triangles = shape.tessellate(0.02, 0.1)
    # Weld duplicate face-boundary vertices to retain a closed indexed surface.
    points, inverse = np.unique(np.round([p.toTuple() for p in points], 9), axis=0, return_inverse=True)
    triangles = inverse[np.asarray(triangles)].astype(np.int32)
    origin = np.array([0, 0, box.zmin])
    vertices = ((points - origin) * 0.001).astype(np.float32)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "clip_rigid.step").write_bytes(payload)
    np.savez_compressed(args.output / "clip_rigid.npz", vertices=vertices, triangles=triangles)
    manifest = {
        "asset": "STEP-Clip",
        "source": "User-supplied Onshape STEP AP242, part clip_rigid",
        "source_file": "clip_rigid.step",
        "source_sha256": SOURCE_SHA256,
        "rights": "User-provided CAD; original rights retained. Not an official ManipulationNet asset.",
        "source_units": "mm",
        "source_size_mm": [box.xlen, box.ylen, box.zlen],
        "source_origin_mm": origin.tolist(),
        "scale_to_m": 0.001,
        "mesh": "clip_rigid.npz",
        "frame": "Original X/Y axes retained; base center X=Y=0, base bottom Z=0; metres, +Z up.",
        "guide_center_m": [0, 0, (3.8 - box.zmin) * 0.001],
        "guide_axis": 1,
        "guide_basis": "Inner cylindrical wall radius 3.95 mm at source Z=3.8 mm; base top limits centered jacket radius to 3.8 mm.",
        "axial_clear_diameter_m": 0.0076,
        "top_throat_width_m": 0.002447285813158057,
        "axial_length_m": 0.0065,
        "base_thickness_m": 0.002,
        "nominal_wall_m": 0.0005,
        "mounting": "Fixed flat base placed by local_xy_m. No screw holes or pegs are represented in this CAD.",
        "tessellation_tolerance_mm": 0.02,
        "tessellation_angular_tolerance_rad": 0.1,
        "vertex_count": len(vertices),
        "triangle_count": len(triangles),
        "physics": "Static concave mesh. Elastic entry and retention forces are not modeled.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(triangles)} triangles: {args.output}")


if __name__ == "__main__":
    main()
