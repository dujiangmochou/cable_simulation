# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Original convex geometry shared by connector visuals and collision proxies."""

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate

CONNECTOR_TYPES = (
    "usb_c",
    "usb_a",
    "hdmi",
    "rj45",
    "displayport",
    "audio_trs",
    "dc_barrel",
    "usb_b",
    "xlr",
    "xlr_female",
    "schuko",
    "schuko_socket",
    "europlug",
    "iec_c13",
    "iec_c7",
)


def profile(kind, width, height, *, count=32):
    """Return a counterclockwise convex cross-section [m]."""
    if kind in ("circle", "round"):
        angle = np.arange(count) * (2 * np.pi / count)
        return np.stack((width / 2 * np.cos(angle), height / 2 * np.sin(angle)), axis=1)
    if kind == "obround":
        r = height / 2
        angle = np.linspace(-np.pi / 2, np.pi / 2, count // 2 + 1)
        right = np.stack(((width - height) / 2 + r * np.cos(angle), r * np.sin(angle)), axis=1)
        return np.vstack((right, -right))
    if kind == "hdmi":
        # Type A: broad upper rail, short vertical shoulders and two lower
        # chamfers. This illustrative outline is shared by plug and receptacle.
        return np.array([[-0.43, -0.5], [0.43, -0.5], [0.5, 0], [0.5, 0.5], [-0.5, 0.5], [-0.5, 0]]) * [width, height]
    if kind == "displayport":
        return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.3, 0.5], [-0.5, 0.1]]) * [width, height]
    if kind == "usb_b":
        return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.25], [0.25, 0.5], [-0.25, 0.5], [-0.5, 0.25]]) * [
            width,
            height,
        ]
    return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * [width, height]


def extrude(outline, z0, z1):
    """Extrude a convex CCW polygon as an outward-wound closed mesh [m]."""
    outline = np.asarray(outline)
    n = len(outline)
    p = np.vstack((np.column_stack((outline, np.full(n, z0))), np.column_stack((outline, np.full(n, z1)))))
    triangles = []
    for i in range(n):
        j = (i + 1) % n
        triangles.extend(((i, j, j + n), (i, j + n, i + n)))
    for i in range(1, n - 1):
        triangles.extend(((0, i + 1, i), (n, n + i, n + i + 1)))
    return p.astype(np.float32), np.asarray(triangles, dtype=np.int32)


def ray_boundary(outline, center, angle):
    direction = np.array([np.cos(angle), np.sin(angle)])
    best = np.inf
    for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        edge = b - a
        matrix = np.column_stack((direction, -edge))
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        distance, fraction = np.linalg.solve(matrix, a - center)
        if distance > 0 and -1e-8 <= fraction <= 1 + 1e-8:
            best = min(best, distance)
    if not np.isfinite(best):
        raise ValueError("Hole center must be strictly inside a convex outline.")
    return center + best * direction


def ring_prisms(outer, inner, z0, z1, *, center=(0.0, 0.0), count=24):
    """Partition a plate with one real through-hole into convex solid wedges."""
    outer, inner, center = np.asarray(outer), np.asarray(inner), np.asarray(center)
    angles = list(np.arange(count) * 2 * np.pi / count)
    for contour in (outer, inner):
        angles.extend(np.arctan2(contour[:, 1] - center[1], contour[:, 0] - center[0]) % (2 * np.pi))
    angles = np.unique(np.round(angles, 10))
    outside = np.array([ray_boundary(outer, center, a) for a in angles])
    inside = np.array([ray_boundary(inner, center, a) for a in angles])
    result = []
    for i in range(len(angles)):
        j = (i + 1) % len(angles)
        poly = np.array([inside[i], outside[i], outside[j], inside[j]])
        following = np.roll(poly, -1, axis=0)
        area = np.sum(poly[:, 0] * following[:, 1] - poly[:, 1] * following[:, 0])
        if area > 1e-14:
            result.append(extrude(poly, z0, z1))
    return result


def clipped_rect(polygon, bounds):
    """Clip a convex polygon to an axis-aligned rectangle [m]."""
    output = np.asarray(polygon)
    for axis, bound, sign in ((0, bounds[0], 1), (0, bounds[1], -1), (1, bounds[2], 1), (1, bounds[3], -1)):
        points = []
        for a, b in zip(output, np.roll(output, -1, axis=0), strict=True):
            ina = (a[axis] - bound) * sign >= -1e-12
            inb = (b[axis] - bound) * sign >= -1e-12
            if ina:
                points.append(a)
            if ina != inb:
                points.append(a + (b - a) * ((bound - a[axis]) / (b[axis] - a[axis])))
        output = np.asarray(points)
    return output


def convex_proxy(points, triangles):
    return {
        "shape": "convex",
        "center_m": [0, 0, 0],
        "vertices_m": np.asarray(points).tolist(),
        "triangles": np.asarray(triangles).tolist(),
    }


def hdmi_metal_proxies(spec):
    """Keep the Type A shell hollow for the receptacle's central tongue."""
    width, height, length = spec["dimensions_m"]["metal"]
    back = -spec["dimensions_m"]["housing"][2]
    outer = profile("hdmi", width, height)
    inner = profile("hdmi", width - 0.0005, height - 0.0005)
    result = []
    for i in range(len(outer)):
        j = (i + 1) % len(outer)
        result.append(convex_proxy(*extrude([inner[i], outer[i], outer[j], inner[j]], back - length, back)))
    for side in (-1, 1):
        result.append(
            {
                "shape": "box",
                "center_m": [0, side * 0.30 * height, back - length / 2 + 0.0006],
                "half_extents_m": [0.36 * width, 0.06 * height, (length - 0.0012) / 2],
            }
        )
    return result


def add_proxy(builder, body, item, cfg):
    """Add an explicitly massless collision shape in its owning body frame."""
    x = wp.transform(wp.vec3(item["center_m"]), wp.quat(item.get("quaternion_xyzw", [0, 0, 0, 1])))
    if item["shape"] == "box":
        hx, hy, hz = item["half_extents_m"]
        return builder.add_shape_box(body, xform=x, hx=hx, hy=hy, hz=hz, cfg=cfg)
    if item["shape"] in ("cylinder", "capsule"):
        method = builder.add_shape_cylinder if item["shape"] == "cylinder" else builder.add_shape_capsule
        return method(body, xform=x, radius=item["radius_m"], half_height=item["half_length_m"], cfg=cfg)
    mesh = newton.Mesh(
        np.asarray(item["vertices_m"], dtype=np.float32),
        np.asarray(item["triangles"], dtype=np.int32).reshape(-1),
        compute_inertia=False,
    )
    return builder.add_shape_convex_hull(body, xform=x, mesh=mesh, cfg=cfg)


def proxy_samples(item):
    """Return support samples and optional spherical support radii [m]."""
    kind = item["shape"]
    if kind == "box":
        p = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * item["half_extents_m"]
        radii = np.zeros(len(p))
    elif kind == "convex":
        p = np.asarray(item["vertices_m"])
        radii = np.zeros(len(p))
    elif kind == "capsule":
        p = np.array([[0, 0, -item["half_length_m"]], [0, 0, item["half_length_m"]]])
        radii = np.full(2, item["radius_m"])
    else:
        xy = profile("circle", 2 * item["radius_m"], 2 * item["radius_m"], count=64)
        p = np.vstack(
            (
                np.column_stack((xy, np.full(len(xy), -item["half_length_m"]))),
                np.column_stack((xy, np.full(len(xy), item["half_length_m"]))),
            )
        )
        radii = np.zeros(len(p))
    p = np.asarray(item["center_m"]) + rotate(np.asarray(item.get("quaternion_xyzw", [0, 0, 0, 1])), p)
    return p, radii
