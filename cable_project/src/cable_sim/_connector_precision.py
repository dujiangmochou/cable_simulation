# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Detailed mating surfaces shared by plug rendering and rigid contact geometry.

Manufacturer CAD and drawing references are catalogued in
``assets/connectors/references.json``. These are adapted simulation models,
not certified manufacturing models. Contact fingers and latches remain rigid.
"""

import copy
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

from cable_sim._connector_shapes import convex_proxy, extrude, profile, ring_prisms
from cable_sim._data_cable_geometry import loft

BLACK = {"color": [0.045, 0.052, 0.065], "roughness": 0.57, "metallic": 0}
GOLD = {"color": [0.78, 0.57, 0.22], "roughness": 0.26, "metallic": 1}
NICKEL = {"color": [0.62, 0.67, 0.73], "roughness": 0.28, "metallic": 1}
DIGITAL = ("usb_c", "usb_a", "usb_b", "hdmi", "displayport")


def _box(width, height, z0, z1, *, x=0, y=0):
    p, t = extrude(profile("rectangle", width, height), z0, z1)
    return p + np.array([x, y, 0]), t


def _part(name, mesh, material):
    from cable_sim._connector_visuals import _crease_mesh  # noqa: PLC0415

    p, t = _crease_mesh(*mesh)
    return name, p.astype(np.float32), t, material


def _shell_meshes(spec, *, count=32):
    """Build real shell walls, including the two pairs of USB-A retention holes."""
    kind = spec["type"]
    width, height, length = spec["dimensions_m"]["metal"]
    back = -spec["dimensions_m"]["housing"][2]
    front = back - length
    shape = spec.get("mating", {}).get("profile", {"usb_c": "obround", "usb_a": "rectangle"}.get(kind, kind))
    outer = profile(shape, width, height, count=count)
    inner = profile(shape, width - 0.0005, height - 0.0005, count=count)
    for i in range(len(outer)):
        j = (i + 1) % len(outer)
        horizontal = abs(outer[i, 1] - outer[j, 1]) < 1e-10
        if kind == "usb_a" and horizontal:
            # Partition each broad wall around two actual rectangular windows.
            side = np.sign(outer[i, 1])
            xs = np.array([-0.5, -1 / 3, -1 / 6, 1 / 6, 1 / 3, 0.5]) * width
            zs = [front, front + length * 0.25, front + length * 0.46, back]
            for a, b in pairwise(xs):
                for c, d in pairwise(zs):
                    if c == zs[1] and a in (xs[1], xs[3]):
                        continue
                    yield _box(b - a, 0.00025, c, d, x=(a + b) / 2, y=side * (height / 2 - 0.000125))
        else:
            yield extrude([inner[i], outer[i], outer[j], inner[j]], front, back)


def _plug_inserts(spec):
    """Return named insulating rails and their actual local geometry."""
    kind = spec["type"]
    w, h, length = spec["dimensions_m"]["metal"]
    back = -spec["dimensions_m"]["housing"][2]
    front = back - length + min(0.0012, length * 0.18)
    if kind in ("usb_c", "usb_b", "hdmi", "displayport"):
        for side in (-1, 1):
            yield f"contact_liner_{side}", _box(w * 0.72, h * 0.12, front, back, y=side * h * 0.30)
    else:
        yield "contact_insert", _box(w * 0.72, h * 0.20, front, back, y=-h * 0.29)


def contact_rows(kind):
    """Specify contact row side, count, and pitch [m] for the chosen variant."""
    return {
        "usb_c": ((1, 12, 0.0005), (-1, 12, 0.0005)),
        "usb_a": ((-1, 4, 0.0025),),
        "usb_b": ((-1, 2, 0.0025), (1, 2, 0.0025)),
        "hdmi": ((1, 10, 0.001), (-1, 9, 0.001)),
        "displayport": ((1, 10, 0.001), (-1, 10, 0.001)),
    }[kind]


def _contacts(spec, *, socket=False):
    kind = spec["type"]
    w, h, length = spec["dimensions_m"]["metal"]
    back = -spec["dimensions_m"]["housing"][2]
    if socket:
        z0, z1 = -spec["mating"]["depth_m"] + 0.001, -0.0024
    else:
        z0, z1 = back - length + 0.0015, back - 0.0006
    for side, count, nominal_pitch in contact_rows(kind):
        pitch = min(nominal_pitch, w * 0.77 / max(count - 1, 1))
        for i in range(count):
            # Rails flank the socket tongue; the two contact surfaces approach
            # without preloading the rigid interface at its nominal seated pose.
            if kind in ("usb_c", "hdmi", "displayport"):
                y = side * h * (0.181 if socket else 0.235)
            elif kind == "usb_a":
                y = -h * (0.10 if socket else 0.18)
            else:
                y = side * h * (0.181 if socket else 0.235)
            x = (i - (count - 1) / 2) * pitch
            # Tapered leading ends give the stamped contacts a visible edge.
            points, triangles = loft(
                [(z0, pitch * 0.22, 0.000035), (z0 + 0.0005, pitch * 0.42, 0.00007), (z1, pitch * 0.42, 0.00007)],
                count=12,
                shape="box",
            )
            yield f"contact_{side}_{i}", (points + np.array([x, y, 0]), triangles)


def refine_spec(spec):
    """Resolve the detailed built-in geometry while retaining mass and mounts.

    Set ``model.geometry`` to ``legacy`` to keep an explicitly authored proxy
    set, or use the existing ``npz`` model source for a custom imported model.
    """
    if spec["model"]["source"] != "parametric" or spec["model"].get("geometry") == "legacy":
        return spec
    kind = spec["type"]
    if kind in DIGITAL:
        # The old envelope fills the mating channel for USB and DisplayPort.
        # Preserve the housing and boot proxies and replace the mating end.
        collision = [copy.deepcopy(spec["collision"][0])]
        collision.extend(convex_proxy(*mesh) for mesh in _shell_meshes(spec, count=12))
        collision.extend(convex_proxy(*mesh) for _, mesh in _plug_inserts(spec))
        collision.append(copy.deepcopy(spec["collision"][-1]))
        spec["collision"] = collision
    if kind == "rj45":
        collision = [item for item in spec["collision"] if item.get("component") != "latch"]
        latch = next(p for name, p, _, _ in _rj45_parts(spec) if name == "newton_rj45_latch")
        lower, upper = latch.min(axis=0), latch.max(axis=0)
        item = convex_proxy(
            *_box(
                upper[0] - lower[0],
                upper[1] - lower[1],
                lower[2],
                upper[2],
                x=(upper[0] + lower[0]) / 2,
                y=(upper[1] + lower[1]) / 2,
            )
        )
        item["component"] = "latch"
        collision.append(item)
        spec["collision"] = collision
    if kind == "xlr":
        spec["mating"]["roll_free"] = False
    spec["model"]["geometry"] = "precision_v1"
    spec["model"]["reference_catalog"] = "cable_sim/assets/connectors/references.json"
    spec["model"]["provenance"] = (
        "Newton RJ45 mesh adapted to the cable mating frame; Apache-2.0"
        if kind == "rj45"
        else "Original detailed reconstruction with CAD/drawing references; adapted simulation dimensions; Apache-2.0"
    )
    return spec


@cache
def _newton_rj45():
    with np.load(Path(__file__).parent / "assets/connectors/newton_rj45.npz", allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _rj45_parts(spec):
    """Map Newton's plug and latch into the existing tip/shoulder/mount frame."""
    data = _newton_rj45()
    w, h, length = spec["dimensions_m"]["metal"]
    housing_length = spec["dimensions_m"]["housing"][2]
    mount = spec["mount"]["position_m"][2]
    source = data["plug_vertices"]
    tip, rear = source[:, 1].max(), source[:, 1].min()
    # The shoulder is an authored planar ring separating the head and boot.
    shoulder = -0.017223705
    result = []
    for name in ("plug", "latch"):
        p = data[f"{name}_vertices"].astype(float)
        distance = np.clip((shoulder - p[:, 1]) / (shoulder - rear), 0, 1)
        center_y = 0.0116 - distance * 0.0014
        z = np.where(
            p[:, 1] >= shoulder,
            -housing_length - length * (p[:, 1] - shoulder) / (tip - shoulder),
            -housing_length + (housing_length + mount) * distance,
        )
        p = np.column_stack((p[:, 0] * w / 0.01186, (p[:, 2] - center_y) * h / 0.0078, z))
        t = data[f"{name}_triangles"]
        if name == "plug":
            head = np.mean(p[t, 2], axis=1) < -housing_length - 1e-7
            for label, mask, material in (
                ("newton_rj45_head", head, spec["materials"].get("clear", spec["materials"]["plastic"])),
                ("newton_rj45_housing", ~head, spec["materials"]["plastic"]),
            ):
                result.append((label, p.astype(np.float32), t[mask], material))
        else:
            result.append(("newton_rj45_latch", p.astype(np.float32), t, spec["materials"]["plastic"]))
    for i in range(8):
        result.append(
            _part(
                f"rj45_contact_{i}",
                _box(
                    0.00055,
                    0.00012,
                    -housing_length - length + 0.0002,
                    -housing_length - length + 0.007,
                    x=(i - 3.5) * 0.00102,
                    y=-h / 2 - 0.00003,
                ),
                GOLD,
            )
        )
    return result


def _ribbed_boot(spec):
    w, h, _ = spec["dimensions_m"]["housing"]
    radius = spec["dimensions_m"]["boot_radius"]
    mount = spec["mount"]["position_m"][2]
    stations = [(0, 0.66 * w, 0.66 * h), (mount * 0.22, radius * 2.18, radius * 2.18)]
    for i in range(5):
        z = mount * (0.25 + i * 0.13)
        for fraction, scale in ((0, 1.08), (0.025, 1.08), (0.045, 0.94), (0.10, 0.94)):
            stations.append((z + fraction * mount, 2 * radius * scale, 2 * radius * scale))
    stations.append((mount, 2 * radius, 2 * radius))
    return _part("ribbed_strain_relief", loft(stations, count=64), spec["materials"]["boot"])


def _digital_parts(spec):
    w, h, length = spec["dimensions_m"]["housing"]
    plastic = spec["materials"]["plastic"]
    parts = [
        _part(
            "housing",
            loft(
                [(-length, w * 0.88, h * 0.88), (-length + 0.0007, w, h), (-0.003, w, h), (0, w * 0.66, h * 0.66)],
                count=64,
                shape="box",
            ),
            plastic,
        )
    ]
    parts.extend(
        _part(f"metal_shell_{i}", mesh, spec["materials"]["metal"]) for i, mesh in enumerate(_shell_meshes(spec))
    )
    parts.extend(_part(name, mesh, BLACK) for name, mesh in _plug_inserts(spec))
    parts.extend(_part(name, mesh, GOLD) for name, mesh in _contacts(spec))
    if "accent" in spec["materials"]:
        for side in (-1, 1):
            parts.append(
                _part(
                    f"accent_trim_{side}",
                    _box(0.00045, 0.0004, -length + 0.002, -0.003, x=side * w * 0.46, y=h * 0.48),
                    spec["materials"]["accent"],
                )
            )
    if spec["type"] == "displayport":
        parts.append(
            _part("latch_release_button", _box(w * 0.42, 0.0008, -length * 0.72, -length * 0.26, y=h * 0.49), BLACK)
        )
    return parts


def plug_parts(spec):
    """Build each connector with discrete contacts, formed shells and molded relief."""
    kind = spec["type"]
    if kind == "rj45":
        return _rj45_parts(spec)
    if kind in DIGITAL:
        parts = _digital_parts(spec)
    else:
        from cable_sim._connector_visuals import connector_parts  # noqa: PLC0415

        parts = [item for item in connector_parts(spec) if item[0] != "boot" and not item[0].startswith("boot_rib_")]
    w, h, length = spec["dimensions_m"]["housing"]
    plastic = spec["materials"]["plastic"]
    round_body = kind in ("xlr", "audio_trs", "dc_barrel", "schuko")
    if kind == "audio_trs":
        parts = [item for item in parts if item[0] != "trs_shaft" and not item[0].startswith("insulator_")]
        diameter = spec["dimensions_m"]["metal"][0]
        shaft = spec["dimensions_m"]["metal"][2]
        tip = -length - shaft
        for name, a, b, material in (
            ("tip", 0, 0.32, spec["materials"]["metal"]),
            ("insulator_0", 0.32, 0.37, BLACK),
            ("ring", 0.37, 0.60, spec["materials"]["metal"]),
            ("insulator_1", 0.60, 0.65, BLACK),
            ("sleeve", 0.65, 1, spec["materials"]["metal"]),
        ):
            d = diameter * (0.985 if name.startswith("insulator") else 1)
            stations = [(tip + a * shaft, d, d), (tip + b * shaft, d, d)]
            if name == "tip":
                stations = [
                    (tip, d * 0.72, d * 0.72),
                    (tip + 0.0006, d * 0.92, d * 0.92),
                    (tip + 0.0012, d, d),
                    (tip + b * shaft, d, d),
                ]
            parts.append(_part(name, loft(stations, count=64), material))
    # Real profile changes form molded grip bands instead of floating decals.
    for i in range(4):
        z = -length * (0.25 + i * 0.12)
        bw, bh = w * 1.012, h * 1.012
        parts.append(
            _part(
                f"molded_grip_{i}",
                loft(
                    [
                        (z, bw * 0.995, bh * 0.995),
                        (z + 0.00015, bw, bh),
                        (z + 0.00045, bw, bh),
                        (z + 0.0006, bw * 0.995, bh * 0.995),
                    ],
                    count=64,
                    shape="round" if round_body else "box",
                ),
                plastic,
            )
        )
    if kind in ("audio_trs", "dc_barrel", "xlr"):
        parts.append(
            _part(
                "machined_front_collar",
                loft([(-length + 0.0002, w * 1.018, h * 1.018), (-length + 0.0012, w * 1.018, h * 1.018)], count=64),
                spec["materials"]["metal"],
            )
        )
    if kind in ("schuko", "europlug", "xlr"):
        # Rounded pin ends, with the Europlug's insulated base sleeves retained.
        radius = spec.get("pin_radius_m", 0.0012)
        pin_length = spec["dimensions_m"]["metal"][2]
        parts = [item for item in parts if not item[0].startswith("pin_")]
        for i, (x, y) in enumerate(spec["pin_centers_m"]):
            front = -length - pin_length
            diameter = 2 * radius
            p, t = loft(
                [
                    (front, diameter * 0.72, diameter * 0.72),
                    (front + min(radius * 0.35, 0.0006), diameter, diameter),
                    (-length, diameter, diameter),
                ],
                count=64,
            )
            parts.append(_part(f"pin_{i}", (p + np.array([x, y, 0]), t), spec["materials"]["metal"]))
    if kind == "xlr":
        parts.append(
            _part(
                "metal_barrel",
                loft([(-length + 0.002, w * 1.015, h * 1.015), (-0.014, w * 1.015, h * 1.015)], count=64),
                spec["materials"]["metal"],
            )
        )
        for z in (-0.0145, -0.0125):
            parts.append(
                _part(
                    "barrel_seam_" + str(z),
                    loft([(z, w * 1.025, h * 1.025), (z + 0.0005, w * 1.025, h * 1.025)], count=64),
                    BLACK,
                )
            )
    parts.append(_ribbed_boot(spec))
    return parts


def socket_profile(spec, width, height, *, count=32):
    """Keep a separate latch clearance above the RJ45 body aperture."""
    if spec["type"] != "rj45":
        if spec["type"] == "xlr":
            count = max(count, 24)
        return profile(spec["mating"]["profile"], width, height, count=count)
    x, y = width / 2, height / 2
    neck = min(0.00355, x * 0.65)
    return np.array(
        [[-x, -y], [x, -y], [x, y], [neck, y], [neck, y + 0.0058], [-neck, y + 0.0058], [-neck, y], [-x, y]]
    )


def socket_wall_meshes(outer, inner, depth):
    """Partition a through-hole with a physical 0.6 mm entry chamfer."""
    lead = min(0.0006, depth * 0.1)
    yield from ring_prisms(outer, inner, -depth, -lead, count=12)
    for points, triangles in ring_prisms(outer, inner, -lead, 0, count=12):
        # Each wedge has four lower and four upper vertices. Expand only its
        # two inner upper corners along their rays, leaving the outside fixed.
        for index in (4, 7):
            points[index, :2] *= 1.04
        yield points, triangles


def socket_details(socket):
    """Add physical tongues and lining, contact leaves, and mounting hardware."""
    spec, kind, m = socket.spec, socket.connector_type, socket.mating
    width, height = m["width_m"], m["height_m"]
    if kind in DIGITAL:
        w, h, _ = spec["dimensions_m"]["metal"]
        if kind != "hdmi":
            if kind == "usb_a":
                tongue_height, tongue_y = h * 0.38, h * 0.10
            elif kind == "usb_b":
                tongue_height, tongue_y = h * 0.36, 0
            else:
                tongue_height, tongue_y = h * 0.36, 0
            socket._solid(_box(w * 0.70, tongue_height, -m["depth_m"], -0.0022, y=tongue_y), "contact_tongue", BLACK)
            for name, mesh in _contacts(spec, socket=True):
                socket._visual(mesh, name, GOLD)
        # Metal lining follows the keyed opening as a visual layer. The socket
        # wall wedges supply collision without nearly coincident constraints.
        outer = profile(m["profile"], width + 2 * m["clearance_m"], height + 2 * m["clearance_m"])
        inner = profile(m["profile"], width + m["clearance_m"], height + m["clearance_m"])
        for i, mesh in enumerate(ring_prisms(outer, inner, -m["depth_m"] + 0.001, -0.0005, count=16)):
            socket._visual(mesh, f"shield_lining_{i}", NICKEL, radial=True)
    elif kind in ("schuko", "europlug", "xlr"):
        if kind == "xlr":
            centers = spec["pin_centers_m"]
            radius, clearance = spec["pin_radius_m"], 0.0003
            z0, z1 = -m["depth_m"] + 0.002, -0.0071
        else:
            centers = ((-0.0095, 0), (0.0095, 0))
            radius, clearance = 0.0024, 0.00025
            z0, z1 = -m["depth_m"] + 0.003, -m["recess_m"] - 0.001
        for j, center in enumerate(centers):
            outer = profile("circle", 2 * (radius + clearance), 2 * (radius + clearance), count=32) + center
            inner = profile("circle", 2 * (radius + clearance * 0.5), 2 * (radius + clearance * 0.5), count=32) + center
            # The guide bores already collide. This thin plating does not add
            # nearly coincident constraints inside those contact holes.
            for i, mesh in enumerate(ring_prisms(outer, inner, z0, z1, center=center, count=24)):
                socket._visual(mesh, f"terminal_sleeve_{j}_{i}", GOLD if kind == "xlr" else NICKEL, radial=True)
    elif kind == "audio_trs":
        r = width / 2 + m["clearance_m"] * 0.7
        for i, fraction in enumerate((0.18, 0.48, 0.82)):
            z = -m["depth_m"] * fraction
            socket._visual(_box(0.0005, 0.00015, z - 0.001, z + 0.001, y=-r), f"spring_contact_{i}", NICKEL)
    elif kind == "rj45":
        for i in range(8):
            x = (i - 3.5) * 0.00102
            socket._visual(
                _box(0.0005, 0.0001, -m["depth_m"] + 0.002, -0.0025, x=x, y=-height / 2 + 0.00005), f"contact_{i}", GOLD
            )
    # Two recessed fasteners on the flange, outside the active mating opening.
    flange_w, flange_h = max(width + 0.012, 0.030), max(height + 0.012, 0.024)
    for side in (-1, 1) if socket.panel_screws else ():
        x, y = side * (flange_w / 2 - 0.0025), -flange_h / 2 + 0.0025
        mesh = loft([(0.00005, 0.0028, 0.0028), (0.0003, 0.0024, 0.0024)], count=32)
        socket._visual((mesh[0] + [x, y, 0], mesh[1]), f"mounting_screw_{side}", NICKEL)
        socket._visual(_box(0.0014, 0.00022, 0.00030, 0.00034, x=x, y=y), f"screw_slot_{side}", BLACK)
