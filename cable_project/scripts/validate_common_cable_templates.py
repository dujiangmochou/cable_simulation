# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit catalog coverage, open female contacts, mass and short forward rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from cable_sim._data_cable_geometry import connector_meshes
from cable_sim.cable_library import CableLibrary
from cable_sim.connectors import ConnectorLibrary
from cable_sim.data_cable import CableAssetConfig


def contains(point, proxy):
    """Check a point against the outward half-spaces of a convex proxy [m]."""
    vertices = np.asarray(proxy["vertices_m"])
    faces = np.asarray(proxy["triangles"])
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    return bool(np.all(np.sum(normal * (point - a), axis=1) <= 1e-8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=Path(__file__).resolve().parents[1] / "src/cable_sim/configs/cable_templates"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--dt", type=float, default=1 / 600)
    parser.add_argument("--output", type=Path, default=Path("../runs/common_cable_templates/validation.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.dt <= 0:
        raise ValueError("Require positive --steps and --dt.")
    library = CableLibrary(args.catalog)
    if not 30 <= len(library.names) <= 50:
        raise AssertionError("Expected 30 to 50 cable templates.")
    report = {
        "device": args.device,
        "steps": args.steps,
        "dt_s": args.dt,
        "cases": [],
        "scope": "Short free-space forward smoke checks; no specimen calibration, long-run stability or insertion certification.",
    }
    covered, checked_ends = set(), set()
    for name in library.names:
        config = library.load(name)
        cable = config.data["cable"]
        sources = config.data["product"]["sources"]
        for path, record in config.data["provenance"]["parameters"].items():
            if any(ref not in sources for ref in record["sources"]):
                raise AssertionError(f"Unresolved source at {name}/{path}")
            if (
                path.startswith(("cable.section_rigidities.", "cable.plasticity."))
                and record["status"] != "simulation_estimate"
            ):
                raise AssertionError("Unmeasured mechanics must remain estimates.")
        for i in (0, 1):
            end = config.connector(i)
            kind = end["type"]
            covered.add(kind)
            if kind in checked_ends:
                continue
            checked_ends.add(kind)
            for _, vertices, triangles, _ in connector_meshes(end):
                if not np.isfinite(vertices).all() or triangles.min() < 0 or triangles.max() >= len(vertices):
                    raise AssertionError(f"Invalid render geometry for {kind}")
            if kind in ("iec_c7", "xlr_female"):
                centers = end["pin_centers_m"] if kind == "xlr_female" else [(-0.0043, 0), (0.0043, 0)]
                z = -end["dimensions_m"]["housing"][2] + 0.006
                for x, y in centers:
                    if any(contains(np.array([x, y, z]), proxy) for proxy in end["collision"]):
                        raise AssertionError(f"Filled female contact bore in {kind}")
        original_length = cable["length_m"]
        independent = library.load(name)
        independent.data["cable"]["length_m"] += 0.1
        if config.data["cable"]["length_m"] != original_length:
            raise AssertionError("Catalog configurations share mutable state.")
        asset = library.create(config, device=args.device, ground=False, gravity=-9.81)
        mass = float(asset.model.body_mass.numpy().sum())
        expected = cable["linear_density_kg_m"] * cable["length_m"] + sum(
            config.connector(i)["mass_kg"] for i in (0, 1)
        )
        np.testing.assert_allclose(mass, expected, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(expected, config.data["product"]["total_mass_kg"], rtol=1e-12)
        reference = asset.model.body_q.numpy().copy()
        for _ in range(args.steps):
            asset.step(args.dt)
        if not np.isfinite(asset.state.body_q.numpy()).all() or not np.isfinite(asset.state.body_qd.numpy()).all():
            raise AssertionError(f"Nonfinite rollout for {name}")
        np.testing.assert_array_equal(asset.model.body_q.numpy(), reference)
        np.testing.assert_array_equal(asset.state.vbd.cosserat_plastic.numpy(), 0)
        # The serialized file must also pass the direct asset loader.
        CableAssetConfig.load(library.directory / f"{name}.json")
        report["cases"].append(
            {
                "id": name,
                "passed": True,
                "mass_kg": mass,
                "segments": cable["segments"],
                "ends": [config.connector(i)["type"] for i in (0, 1)],
            }
        )
        print(f"PASS {name}", flush=True)
    required = set(ConnectorLibrary.load().socket_names)
    if not required <= covered:
        raise AssertionError(f"Missing original connector families: {required - covered}")
    report.update(
        passed=True,
        count=len(report["cases"]),
        original_connector_families_covered=len(required),
        endpoint_types=sorted(covered),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validated {len(report['cases'])} templates; report: {args.output}")


if __name__ == "__main__":
    main()
