# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cache Newton's RJ45 plug and latch for rendering without a USD dependency.

Run with ``uv run --no-sync --with usd-core python scripts/prepare_rj45_asset.py``.
The source mesh stays unchanged. The cache retains its world-space coordinates
and sharp-edge vertex splits; the cable adapter performs frame conversion.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import newton.usd


def main():
    from pxr import Usd, UsdGeom

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "src/newton/examples/assets/rj45_plug.usd")
    parser.add_argument("--output", type=Path, default=root / "src/cable_sim/assets/connectors/newton_rj45.npz")
    args = parser.parse_args()
    stage = Usd.Stage.Open(str(args.source))
    arrays = {}
    for name in ("Plug", "Latch", "Socket"):
        prim = stage.GetPrimAtPath(f"/World/{name}")
        mesh = newton.usd.get_mesh(prim, load_normals=True)
        transform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = np.asarray(mesh.vertices)
        vertices = vertices @ transform[:3, :3] + transform[3, :3]
        arrays[f"{name.lower()}_vertices"] = vertices.astype(np.float32)
        arrays[f"{name.lower()}_triangles"] = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
    metadata = {
        "source": "newton/examples/assets/rj45_plug.usd",
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "license": "Apache-2.0 (Newton repository)",
        "units": "m",
        "conversion": "Apply authored world transforms and retain Newton USD sharp-edge splits; no remeshing.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Cached {sum(len(v) for k, v in arrays.items() if k.endswith('_triangles'))} triangles: {args.output}")


if __name__ == "__main__":
    main()
