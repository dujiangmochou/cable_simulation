# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert the pinned ManipulationNet CAD to SI without changing its geometry.

Run once with the existing examples environment. Runtime uses only the saved
NumPy meshes; trimesh/scipy are needed only for this provenance inspection.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "src/cable_sim/assets/manipulationnet"


def section_loops(mesh, height):
    """Extract connected planar outlines without trimesh's optional networkx."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, height])
    vertices, inverse = np.unique(np.round(segments.reshape(-1, 3), 5), axis=0, return_inverse=True)
    edges = inverse.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices),) * 2)
    count, labels = connected_components(graph.tocsr(), directed=False)
    return [vertices[labels == i] for i in range(count)]


def main():
    """Save full meshes, mounting datums, measured holes and source hashes."""
    import trimesh
    from scipy.spatial import Delaunay

    sha = (ROOT / "upstream_commit.txt").read_text().strip()
    records = {}
    (ROOT / "si").mkdir(exist_ok=True)
    for path in sorted((ROOT / "original").glob("*.stl")):
        mesh = trimesh.load(path, force="mesh")
        lower, upper = mesh.bounds
        board = path.stem.startswith("board_segment")
        circles = []
        if board or path.stem in ("C-Clip", "U-Clip", "Y-Clip", "base_connector", "round_peg"):
            for loop in section_loops(mesh, lower[2] + (0.3 if board else 0.05)):
                size = np.ptp(loop, axis=0)
                if np.all(np.abs(size[:2] - 0.45) < 0.002) or (board and np.all(np.abs(size[:2] - 0.38) < 0.002)):
                    circles.append((loop.min(0) + loop.max(0)) / 2)
        holes = np.asarray(circles)
        if board:
            origin = lower.copy()
            # The 300 regular mounting holes and four alignment/anchor holes.
            origin[2] = 0
        elif len(holes):
            origin = np.r_[holes[:, :2].mean(0), lower[2]]
        elif path.stem == "board_alignment_clip":
            origin = np.array([0.5, -0.5, 0])  # underside of cap, between four pins
        else:
            origin = np.r_[(lower[:2] + upper[:2]) / 2, lower[2]]
        vertices = ((mesh.vertices - origin) * 0.01).astype(np.float32)
        triangles = mesh.faces.astype(np.int32)
        np.savez_compressed(ROOT / "si" / f"{path.stem}.npz", vertices=vertices, triangles=triangles)
        records[path.stem] = {
            "source": f"https://github.com/ManipulationNet/mnet_client/blob/{sha}/assets/cable_management/cad_files/{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "raw_bounds": mesh.bounds.tolist(),
            "raw_units": "cm (inferred from 20 x 15 upper board vs documented 200 x 150 mm and 4.5 mm M4 holes)",
            "scale_to_m": 0.01,
            "source_origin_cm": origin.tolist(),
            "dimensions_m": (np.ptp(vertices, axis=0)).tolist(),
            "local_bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
            "mount_holes_m": ((holes[:, :2] - origin[:2]) * 0.01).tolist() if len(holes) else [],
            "hole_diameter_m": 0.0045 if len(holes) and not board else None,
            "regular_hole_diameter_m": 0.0038 if board else None,
            "extra_hole_diameter_m": 0.0045 if board else None,
            "frame": "right-handed; +Z up; original X/Y preserved; board origin at lower-left underside, fixture at mean screw-hole center on underside; alignment clip at cap underside",
            "watertight": bool(mesh.is_watertight),
            "triangle_count": len(triangles),
            "purpose": "taskboard manufacturing segment" if board else "fixed routing fixture / assembly accessory",
            "geometry_changes": "none; translation and verified uniform SI conversion only",
        }
    manifest = {
        "upstream_commit": sha,
        "license": "Apache-2.0; see UPSTREAM_LICENSE; CAD retained with original filenames",
        "task_page": "https://manipulation-net.org/tasks/cable_routing.html",
        "official_layout": {
            "source": f"https://github.com/ManipulationNet/mnet_client/blob/{sha}/mnet_client/tasks/cable_management.py",
            "max_x": 30,
            "max_y": 40,
            "index_base": 1,
            "frame_evidence": "Cached overview.png: origin at upper-left; first coordinate increases down the short side, second increases right along the long side.",
            "conversion_to_demo_hole": "For an official pair (a,b), hole=[b-1,30-a] within one complete module. RoutingBench.hole_position then applies CAD label-border and installation-seam offsets. The bundled nine-segment path is a custom demonstration, not an official tier.",
        },
        "unit_evidence": "Upper boards measure 20 x 15 raw units, matching the documented 200 x 150 mm. Fixtures and the four extra board holes measure 0.45 raw = 4.5 mm; the 300 regular board holes are 0.38 raw = 3.8 mm. The regular holes are not assumed to be M4 clearance bores. Thickness is 0.635 raw = 6.35 mm.",
        "assembly": {
            "manufacturing_parts_per_module": 4,
            "upper_files_identical": records["board_segment_upper_left"]["sha256"]
            == records["board_segment_upper_right"]["sha256"],
            "grid_pitch_m": 0.01,
            "regular_holes_per_part": 300,
            "extra_alignment_holes_per_part": 4,
            "lower_label_border_m": 0.03,
            "note": "Bottom files include a 30 mm engraved coordinate border; their full bounding box is 200 x 180 mm. Normalize each export origin independently. Assemble left/right side by side and lower/upper vertically. The demo repeats nine individual segments, one per grid cell; explicit four-part-module layouts remain supported.",
            "adaptation": "No middle/edge/corner remeshing. Each segment retains its original outline, holes and label strip. Internal and inter-module seams are configurable installation offsets; alignment clips protrude 1 mm and are kept away from the route.",
        },
        "assets": records,
    }
    # Keep a separate, traceable wide fixed guide for the thick product cables.
    with np.load(ROOT / "si/U-Clip.npz") as data:
        np.savez_compressed(ROOT / "si/U-Clip-wide.npz", vertices=data["vertices"] * 1.5, triangles=data["triangles"])
    for adapter_name, u_scale in (("U-mount-adapter", 1.5), ("U-mount-adapter-original", 1.0)):
        centers = np.array([[-0.015, 0], [0.015, 0], [0, -0.004375 * u_scale], [0, 0.004375 * u_scale]])
        radii = np.array([0.00225, 0.00225, 0.00225 * u_scale, 0.00225 * u_scale])
        angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        planar = np.concatenate(
            (
                np.array([[-0.022, -0.014], [0.043, -0.014], [0.043, 0.014], [-0.022, 0.014]]),
                (centers[:, None] + radii[:, None, None] * np.c_[np.cos(angle), np.sin(angle)]).reshape(-1, 2),
            )
        )
        faces = Delaunay(planar).simplices
        mid = planar[faces].mean(1)
        faces = faces[np.all(np.linalg.norm(mid[:, None] - centers, axis=2) > radii * 0.998, axis=1)]
        count = len(planar)
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
        boundary = edges[counts[inverse] == 1]
        sides = np.array([[a, b, b + count, a, b + count, a + count] for a, b in boundary]).reshape(-1, 3)
        vertices = np.concatenate((np.c_[planar, np.zeros(count)], np.c_[planar, np.full(count, 0.002)]))
        triangles = np.concatenate((faces[:, ::-1], faces + count, sides)).astype(np.int32)
        np.savez_compressed(
            ROOT / "si" / f"{adapter_name}.npz", vertices=vertices.astype(np.float32), triangles=triangles
        )
    manifest["adapted_assets"] = {
        "U-Clip-wide": {
            "base": "U-Clip",
            "scale": 1.5,
            "reason": "Separate rigid guide clearance variant for 6.8 and 8.5 mm jackets; original U-Clip retained. Not an official benchmark part.",
        },
        "U-mount-adapter": {
            "dimensions_m": [0.065, 0.028, 0.002],
            "board_screws_m": [[-0.015, 0], [0.015, 0]],
            "fixture_screws_m": [[0, -0.0065625], [0, 0.0065625]],
            "reason": "Original U screw pitch 8.75 mm differs from the 10 mm board grid; the wide variant has 13.125 mm pitch. Adapter preserves both interfaces without drilling the original board.",
        },
    }
    manifest["adapted_assets"]["U-mount-adapter-original"] = {
        "dimensions_m": [0.065, 0.028, 0.002],
        "board_screws_m": [[-0.015, 0], [0.015, 0]],
        "fixture_screws_m": [[0, -0.004375], [0, 0.004375]],
        "reason": "Plate for the unscaled original U-Clip; preserves its 8.75 mm hole pitch and the board grid.",
    }
    manifest["assembly"]["demo_tiling"] = (
        "Default demos use nine individual segments in a 3 x 3 grid, 600.2 x 480.2 mm including the front label borders. four_part_module remains supported for explicit layouts."
    )
    manifest["fixture_assembly"] = {
        "surface_mount": "Fixture underside at the board top, plus configured nonnegative height; U rests on a separate 2 mm mounting plate. No board cutouts or screw meshes are added.",
        "F5": {
            "parts": ["base_connector", "wire-to-base_adapter"],
            "adapter_translation_m": [-0.0017, 0, 0.002],
            "adapter_yaw_deg": -90,
            "basis": "Rigid CAD fit in the open side of the base, checked for mesh intersection; not a calibrated insertion pose or latch model.",
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Converted {len(records)} assets at commit {sha}")


if __name__ == "__main__":
    main()
