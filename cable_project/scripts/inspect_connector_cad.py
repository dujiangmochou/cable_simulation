# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure downloaded STEP references without adding a runtime CAD dependency.

Run with ``uv run --no-sync --with cadquery python scripts/inspect_connector_cad.py``.
Bounding boxes describe the complete reference part, including PCB tails or
mounting hardware. They are not interpreted as the mating opening dimensions.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    import cadquery as cq  # noqa: PLC0415

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=root.parent / "runs/connector_precision/references")
    parser.add_argument("--stl", action="store_true", help="Also tessellate references for offline comparison.")
    args = parser.parse_args()
    for archive in args.directory.glob("*.zip"):
        with zipfile.ZipFile(archive) as source:
            for name in source.namelist():
                if Path(name).suffix.lower() in (".step", ".stp"):
                    (args.directory / Path(name).name).write_bytes(source.read(name))
    results = []
    for path in sorted(args.directory.iterdir()):
        if path.suffix.lower() not in (".stp", ".step"):
            continue
        try:
            shape = cq.importers.importStep(str(path)).val()
            box = shape.BoundingBox()
            record = {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "format_units": "mm as read by OpenCascade",
                "bounds_mm": [[box.xmin, box.ymin, box.zmin], [box.xmax, box.ymax, box.zmax]],
                "size_mm": [box.xlen, box.ylen, box.zlen],
                "solids": len(shape.Solids()),
                "faces": len(shape.Faces()),
                "valid": shape.isValid(),
                "note": "Complete reference envelope; do not substitute for an interface drawing or a different product SKU.",
            }
            if args.stl:
                cq.exporters.export(shape, str(path.with_suffix(".stl")), tolerance=0.05, angularTolerance=0.1)
            results.append(record)
            print(path.name, record["size_mm"], "solids", record["solids"], flush=True)
        except (ValueError, RuntimeError) as error:
            results.append({"file": path.name, "error": str(error)})
        (args.directory / "cad_inspection.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
