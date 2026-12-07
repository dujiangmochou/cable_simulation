# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Approximate cable-mounted XLR female and IEC C7 ends for cable templates.

These original meshes share their structural parts with the collision proxies.
They are visual/manipulation assets, without a mating or latch-force model.
"""

import copy

import numpy as np

from cable_sim._connector_shapes import convex_proxy, extrude, profile, ring_prisms


def connector_parts(spec):
    """Return named convex structural pieces in the cable-end frame [m]."""
    w, h, length = spec["dimensions_m"]["housing"]
    metal = spec["materials"]["metal"]
    plastic = spec["materials"]["plastic"]
    parts = []

    def add(name, mesh, material, offset=(0, 0, 0)):
        p, t = mesh
        parts.append((name, (p + offset).astype(np.float32), t, material))

    if spec["type"] == "xlr_female":
        front = -length
        outer = profile("circle", w, h, count=24)
        insert = profile("circle", 0.016, 0.016, count=24)
        for i, mesh in enumerate(ring_prisms(outer, insert, front, -0.014, count=24)):
            add(f"shell_{i}", mesh, metal)
        # Three sectors partition the insert without filling any contact bore.
        centers = np.asarray(spec["pin_centers_m"])
        for j, center in enumerate(centers):
            cell = insert.copy()
            for other in centers:
                if np.array_equal(center, other):
                    continue
                normal = other - center
                limit = (other @ other - center @ center) / 2
                polygon = []
                for a, b in zip(cell, np.roll(cell, -1, axis=0), strict=True):
                    da, db = a @ normal - limit, b @ normal - limit
                    if da <= 1e-12:
                        polygon.append(a)
                    if (da < 0) != (db < 0):
                        polygon.append(a + (b - a) * da / (da - db))
                cell = np.asarray(polygon)
            hole = profile("circle", 0.0030, 0.0030, count=16) + center
            for i, mesh in enumerate(ring_prisms(cell, hole, front + 0.001, front + 0.015, center=center, count=16)):
                add(f"contact_bore_{j}_{i}", mesh, plastic)
        add("rear_housing", extrude(profile("circle", w, h, count=24), -0.014, 0), plastic)
    else:
        # Two adjoining rounded lobes form a figure-eight female C7 nose.
        front = -length
        for j, x in enumerate((-0.0043, 0.0043)):
            center = np.array([x, 0])
            outer = profile("circle", 0.0086, 0.0086, count=24) + center
            inner = profile("circle", 0.0028, 0.0028, count=24) + center
            for i, mesh in enumerate(ring_prisms(outer, inner, front, front + 0.012, center=center, count=24)):
                add(f"contact_bore_{j}_{i}", mesh, plastic)
        add("rear_housing", extrude(profile("obround", w, h, count=24), front + 0.012, 0), plastic)
    radius = spec["dimensions_m"]["boot_radius"]
    add(
        "boot",
        extrude(profile("circle", 2 * radius, 2 * radius, count=16), 0, spec["mount"]["position_m"][2]),
        spec["materials"]["boot"],
    )
    return parts


def connector_spec(base, kind):
    """Build an estimated cable-end specification without altering its base."""
    spec = copy.deepcopy(base)
    spec.update(type=kind, gender="female", inertia_kg_m2=None)
    spec["model"] = {
        "source": "parametric",
        "geometry": "legacy",
        "provenance": "Original approximate cable-end geometry in _cable_template_ends.py; Apache-2.0",
    }
    if kind == "xlr_female":
        spec["dimensions_m"].update(housing=[0.021, 0.021, 0.050], metal=[0.021, 0.021, 0.015])
        spec.update(mass_kg=0.035, com_m=[0, 0, -0.025])
    else:
        spec["dimensions_m"].update(housing=[0.020, 0.011, 0.030], metal=[0.0172, 0.0086, 0.012], boot_radius=0.003)
        spec.update(mass_kg=0.012, com_m=[0, 0, -0.015])
        spec["mount"]["position_m"] = [0, 0, 0.010]
    spec.pop("mating", None)
    spec["approximation"] = "Estimated cable-end dimensions and mass; no certified insertion or electrical model."
    spec["collision"] = [convex_proxy(p, t) for _, p, t, _ in connector_parts(spec)]
    return spec
