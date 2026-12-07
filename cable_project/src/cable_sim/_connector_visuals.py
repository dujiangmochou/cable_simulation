# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Original recognizable connector shapes; no third-party CAD is redistributed."""

import numpy as np

from cable_sim._connector_shapes import clipped_rect, extrude, profile, ring_prisms
from cable_sim._data_cable_geometry import loft


def _crease_mesh(points, triangles, *, radial=False):
    """Keep planar end faces separate from curved wall normals in render meshes."""
    if radial:
        triangles = np.delete(triangles, [0, 1, 4, 5], axis=0)
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    groups = [[] for _ in points]
    vertices, indices = [], np.empty_like(triangles)
    for face, triangle in enumerate(triangles):
        for corner, vertex in enumerate(triangle):
            for direction, existing in groups[vertex]:
                if normal[face] @ direction > 0.65:
                    index = existing
                    break
            else:
                index = len(vertices)
                vertices.append(points[vertex])
                groups[vertex].append((normal[face], index))
            indices[face, corner] = index
    return np.asarray(vertices, dtype=np.float32), indices


def connector_parts(spec):
    kind = spec["type"]
    if kind in ("xlr_female", "iec_c7"):
        from cable_sim._cable_template_ends import connector_parts as template_parts  # noqa: PLC0415

        return template_parts(spec)
    if kind in ("schuko", "schuko_socket", "europlug", "iec_c13"):
        return power_parts(spec)
    w, h, L = spec["dimensions_m"]["housing"]
    mw, mh, ml = spec["dimensions_m"]["metal"]
    plastic = spec["materials"]["plastic"]
    metal = spec["materials"]["metal"]
    black = {"color": [0.025, 0.03, 0.035], "roughness": 0.68, "metallic": 0}
    if kind == "hdmi":
        black = {"color": [0.10, 0.11, 0.12], "roughness": 0.68, "metallic": 0}
    gold = {"color": [0.72, 0.48, 0.12], "roughness": 0.3, "metallic": 1}
    parts = []

    def part(name, mesh, mat, offset=(0, 0, 0), *, radial=False):
        p, t = _crease_mesh(*mesh, radial=radial)
        parts.append((name, p + offset, t, mat))

    form = "round" if kind in ("audio_trs", "dc_barrel", "xlr") else "box"
    part(
        "housing",
        loft([(-L, 0.92 * w, 0.92 * h), (-L + 0.001, w, h), (-0.003, w, h), (0, 0.65 * w, 0.65 * h)], shape=form),
        plastic,
    )
    if kind == "hdmi" and "accent" in spec["materials"]:
        for side in (-1, 1):
            part(
                f"blue_trim_{side}",
                extrude(profile("rectangle", 0.0006, 0.0005), -L + 0.002, -0.003),
                spec["materials"]["accent"],
                (side * w * 0.47, h * 0.48, 0),
            )
    if kind == "audio_trs":
        part(
            "trs_shaft",
            loft([(-L - ml, 0.0026, 0.0026), (-L - ml + 0.001, 0.0035, 0.0035), (-L, 0.0035, 0.0035)], shape="round"),
            metal,
        )
        for i, z in enumerate((-L - 0.005, -L - 0.009)):
            part(
                f"insulator_{i}",
                loft([(z - 0.0003, 0.00356, 0.00356), (z + 0.0003, 0.00356, 0.00356)], shape="round"),
                black,
            )
    elif kind in ("dc_barrel", "xlr"):
        inner = 0.0021 if kind == "dc_barrel" else 0.0158
        for i, mesh in enumerate(
            ring_prisms(
                profile("circle", mw, mh, count=48), profile("circle", inner, inner, count=48), -L - ml, -L, count=48
            )
        ):
            part(f"metal_shell_{i}", mesh, metal, radial=True)
        if kind == "xlr":
            part("contact_insert", extrude(profile("circle", 0.0158, 0.0158), -L - 0.005, -L), black)
            for i, (x, y) in enumerate(spec["pin_centers_m"]):
                part(
                    f"pin_{i}",
                    extrude(profile("circle", 0.0024, 0.0024, count=24), -L - 0.0165, -L - 0.0055),
                    gold,
                    (x, y, 0),
                )
            part(
                "latch_window",
                extrude(profile("rectangle", 0.003, 0.00025), -L - 0.014, -L - 0.009),
                black,
                (0, 0.0093, 0),
            )
    elif kind in ("rj45", "displayport", "usb_b", "hdmi"):
        shape = spec["mating"]["profile"]
        if kind == "rj45":
            part(
                "clear_8p8c_body",
                extrude(profile(shape, mw, mh), -L - ml, -L),
                spec["materials"].get("clear", {"color": [0.58, 0.70, 0.72], "roughness": 0.22, "metallic": 0.05}),
            )
            # Keep individual insulated conductors visible through the shell.
            colors = (
                [0.85, 0.38, 0.08],
                [0.9, 0.85, 0.72],
                [0.12, 0.48, 0.20],
                [0.82, 0.87, 0.79],
                [0.08, 0.28, 0.72],
                [0.78, 0.83, 0.9],
                [0.35, 0.18, 0.08],
                [0.85, 0.79, 0.73],
            )
            for i, color in enumerate(colors):
                part(
                    f"wire_{i}",
                    extrude(profile("circle", 0.0007, 0.0007, count=12), -L - ml + 0.002, -L + 0.001),
                    {"color": color, "roughness": 0.6, "metallic": 0},
                    ((i - 3.5) * 0.00102, 0, 0),
                )
            for i in range(8):
                part(
                    f"rj45_contact_{i}",
                    extrude(profile("rectangle", 0.00065, 0.00015), -L - ml, -L - ml + 0.008),
                    gold,
                    ((i - 3.5) * 0.00102, -mh / 2 - 0.0001, 0),
                )
            part(
                "latch_arm",
                extrude(profile("rectangle", 0.004, 0.00065), -L - ml + 0.003, -L + 0.003),
                plastic,
                (0, mh / 2 + 0.001, 0),
            )
            part(
                "latch_tip",
                extrude(profile("rectangle", 0.004, 0.0013), -L - ml + 0.003, -L - ml + 0.005),
                plastic,
                (0, mh / 2 + 0.0016, 0),
            )
        else:
            outer = profile(shape, mw, mh, count=32)
            inner = profile(shape, mw - 0.0005, mh - 0.0005, count=32)
            for i, mesh in enumerate(ring_prisms(outer, inner, -L - ml, -L, count=32)):
                part(f"metal_shell_{i}", mesh, metal, radial=True)
            if kind == "hdmi":
                for side in (-1, 1):
                    part(
                        f"contact_liner_{side}",
                        extrude(profile("rectangle", mw * 0.72, mh * 0.12), -L - ml + 0.0012, -L),
                        black,
                        (0, side * mh * 0.30, 0),
                    )
            else:
                part("contact_insert", extrude(profile("rectangle", mw * 0.72, mh * 0.22), -L - ml + 0.0015, -L), black)
            # HDMI Type A has 19 contacts, staggered in rows of 10 and 9.
            rows = ((1, 10), (-1, 9)) if kind == "hdmi" else ((1, 4 if kind == "usb_b" else 20),)
            for side, pins in rows:
                # HDMI's adjacent interleaved contacts are half a row pitch
                # apart: nominal 1 mm per row for a 14 mm shell.
                pitch = mw / (pins + 1) if kind != "hdmi" else mw / 14
                for i in range(pins):
                    part(
                        f"contact_{side}_{i}",
                        extrude(
                            profile("rectangle", pitch * (0.22 if kind == "hdmi" else 0.48), 0.0001),
                            -L - ml + 0.002,
                            -L - 0.001,
                        ),
                        gold,
                        ((i - (pins - 1) / 2) * pitch, side * mh * (0.235 if kind == "hdmi" else 0.13), 0),
                    )
    mz = spec["mount"]["position_m"][2]
    radius = spec["dimensions_m"]["boot_radius"]
    part(
        "boot",
        loft([(0, 0.65 * w, 0.65 * h), (0.003, 2 * radius, 2 * radius), (mz, 2 * radius, 2 * radius)], shape="round"),
        spec["materials"]["boot"],
    )
    # Molded ribs distinguish the strain relief from the housing.
    for j in range(3):
        z = 0.004 + j * max((mz - 0.005) / 3, 0.0008)
        part(
            f"boot_rib_{j}",
            loft([(z, 2.1 * radius, 2.1 * radius), (z + 0.0004, 2.1 * radius, 2.1 * radius)], shape="round"),
            spec["materials"]["boot"],
        )
    return parts


def power_parts(spec):
    """Render Schuko, Europlug and an auxiliary C13 cable end."""
    kind = spec["type"]
    w, h, L = spec["dimensions_m"]["housing"]
    ml = spec["dimensions_m"]["metal"][2]
    plastic = spec["materials"]["plastic"]
    metal = spec["materials"]["metal"]
    black = {"color": [0.025, 0.03, 0.035], "roughness": 0.68, "metallic": 0}
    parts = []

    def part(name, mesh, mat, offset=(0, 0, 0), *, radial=False):
        p, t = _crease_mesh(*mesh, radial=radial)
        parts.append((name, p + offset, t, mat))

    if kind == "schuko_socket":
        from cable_sim.connectors import SocketAsset  # noqa: PLC0415

        socket = SocketAsset("schuko")
        for name, p, t, mat in socket.parts:
            transformed = p * [1, -1, -1] + [0, 0, -L]
            parts.append((f"coupling_{name}", transformed, t, plastic if mat["metallic"] == 0 else metal))
        part("rear_housing", loft([(-0.01, w, h), (0, 0.7 * w, 0.7 * h)], shape="round"), plastic)
    elif kind == "schuko":
        part("housing", loft([(-L + 0.017, w, h), (-0.004, w, h), (0, 0.7 * w, 0.7 * h)], shape="round"), plastic)
        part("recess_neck", loft([(-L, 0.0356, 0.0356), (-L + 0.017, 0.0356, 0.0356)], shape="round"), plastic)
        for sign in (-1, 1):
            part(
                f"earth_strip_{sign}",
                extrude(profile("rectangle", 0.009, 0.001), -L + 0.002, -L + 0.016),
                metal,
                (0, sign * 0.0179, 0),
            )
    elif kind == "iec_c13":
        part("housing", loft([(-L + 0.010, w, h), (-0.003, w, h), (0, 0.7 * w, 0.7 * h)], shape="box"), plastic)
        outer = profile("usb_b", 0.025, 0.017)
        for j, (center, bounds) in enumerate(
            (
                ([-0.007, -0.002], (-0.02, 0, -0.02, 0.001)),
                ([0.007, -0.002], (0, 0.02, -0.02, 0.001)),
                ([0, 0.004], (-0.02, 0.02, 0.001, 0.02)),
            )
        ):
            cell = clipped_rect(outer, bounds)
            hole = profile("rectangle", 0.003, 0.004) + center
            for i, mesh in enumerate(ring_prisms(cell, hole, -L, -L + 0.010, center=center, count=16)):
                part(f"socket_hole_{j}_{i}", mesh, black, radial=True)
    else:
        part("housing", loft([(-L, w, h), (-0.003, w, h), (0, 0.7 * w, 0.7 * h)], shape="obround"), plastic)
    if kind not in ("iec_c13", "schuko_socket"):
        r = spec["pin_radius_m"]
        for i, (x, y) in enumerate(spec["pin_centers_m"]):
            part(f"pin_{i}", extrude(profile("circle", 2 * r, 2 * r, count=32), -L - ml, -L), metal, (x, y, 0))
            if kind == "europlug":
                part(
                    f"insulated_pin_{i}",
                    extrude(profile("circle", 2 * r + 0.0001, 2 * r + 0.0001, count=32), -L - 0.009, -L),
                    black,
                    (x, y, 0),
                )
    mz = spec["mount"]["position_m"][2]
    r = spec["dimensions_m"]["boot_radius"]
    part(
        "boot",
        loft([(0, 0.65 * w, 0.65 * h), (0.003, 2 * r, 2 * r), (mz, 2 * r, 2 * r)], shape="round"),
        spec["materials"]["boot"],
    )
    return parts
