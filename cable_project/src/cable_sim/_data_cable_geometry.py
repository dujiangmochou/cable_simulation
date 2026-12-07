# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material-frame sweep and original parametric connector geometry, in SI units."""

import numpy as np


def rotate(q, v):
    """Rotate vectors by xyzw quaternions with NumPy broadcasting."""
    q, v = np.asarray(q), np.asarray(v)
    # The many small connector/control rotations otherwise spend more time
    # inside np.cross's axis normalization than doing the arithmetic.
    qx, qy, qz, qw = (q[..., i] for i in range(4))
    vx, vy, vz = (v[..., i] for i in range(3))
    tx, ty, tz = 2 * (qy * vz - qz * vy), 2 * (qz * vx - qx * vz), 2 * (qx * vy - qy * vx)
    return np.stack(
        (vx + qw * tx + qy * tz - qz * ty, vy + qw * ty + qz * tx - qx * tz, vz + qw * tz + qx * ty - qy * tx), axis=-1
    )


def multiply(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.concatenate(
        (a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), np.atleast_1d(a[3] * b[3] - np.dot(a[:3], b[:3])))
    )


def inverse(q):
    return np.r_[-np.asarray(q)[:3], q[3]]


def slerp(a, b, t):
    """Interpolate unit material orientations on SO(3), using the shortest arc."""
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    theta = np.arccos(dot)
    sine = np.sin(theta)
    weights_a = np.sin((1 - t) * theta) / np.maximum(sine, 1e-12)
    weights_b = np.sin(t * theta) / np.maximum(sine, 1e-12)
    q = np.where(dot > 0.9995, (1 - t) * a + t * b, weights_a * a + weights_b * b)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def normals(points, triangles, *, seam=None):
    a, b, c = triangles.T
    area = np.cross(points[b] - points[a], points[c] - points[a])
    indices = triangles.T.reshape(-1)
    weights = np.tile(area, (3, 1))
    n = np.stack(
        [np.bincount(indices, weights=weights[:, axis], minlength=len(points)) for axis in range(3)], axis=-1
    ).astype(points.dtype)
    if seam is not None:
        left, right = seam
        total = n[left] + n[right]
        n[left] = n[right] = total
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def loft(profiles, *, count=48, hollow=0.0, shape="round", cap=True):
    """Loft (z, width, height) rings; optionally form a genuinely hollow shell."""
    angle = np.linspace(0, 2 * np.pi, count + 1)
    # USB-C is an obround; HDMI shares its keyed outline with collision.
    rings = []
    for z, width, height in profiles:
        if shape == "hdmi":
            from cable_sim._connector_shapes import profile  # noqa: PLC0415

            outline = profile("hdmi", width, height)
            corners = np.vstack((outline, outline[0]))
            t = np.linspace(0, len(outline), count + 1)
            i = np.minimum(t.astype(int), len(outline) - 1)
            xy = corners[i] * (1 - (t - i)[:, None]) + corners[i + 1] * (t - i)[:, None]
        else:
            radius = 0.5 * min(height, width)
            if shape == "obround":
                xy = np.stack(
                    (radius * np.cos(angle) + (0.5 * width - radius) * np.sign(np.cos(angle)), radius * np.sin(angle)),
                    axis=1,
                )
            else:
                # Rounded rectangle via a superellipse, no external CAD dependency.
                power = 0.3 if shape == "box" else 1.0
                xy = np.stack(
                    (
                        0.5 * width * np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** power,
                        0.5 * height * np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** power,
                    ),
                    axis=1,
                )
        rings.append(np.column_stack((xy, np.full(count + 1, z))))
    p = np.concatenate(rings)
    faces = []
    for j in range(len(rings) - 1):
        for k in range(count):
            a = j * (count + 1) + k
            b = a + count + 1
            faces.extend(((a, a + 1, b), (a + 1, b + 1, b)))
    if hollow:
        inside_profiles = [(z, w - 2 * hollow, h - 2 * hollow) for z, w, h in profiles]
        ip, it = loft(inside_profiles, count=count, shape=shape, cap=False)
        offset = len(p)
        faces.extend((it[:, ::-1] + offset).tolist())
        p = np.vstack((p, ip))
        for j, reverse in ((0, True), (len(rings) - 1, False)):
            for k in range(count):
                a = j * (count + 1) + k
                f = [(a, a + offset, a + 1), (a + 1, a + offset, a + offset + 1)]
                faces.extend(tuple(reversed(v)) if reverse else v for v in f)
    elif cap:
        for j, reverse in ((0, True), (len(rings) - 1, False)):
            center = len(p)
            p = np.vstack((p, [0, 0, profiles[j][0]]))
            for k in range(count):
                a = j * (count + 1) + k
                faces.append((center, a + 1, a) if reverse else (center, a, a + 1))
    return p.astype(np.float32), np.asarray(faces, dtype=np.int32)


def connector_meshes(spec):
    """Yield local visual parts. Local +Z points from housing into the cable."""
    if spec["model"]["source"] == "parametric" and spec["model"].get("geometry") != "legacy":
        from cable_sim._connector_precision import plug_parts  # noqa: PLC0415

        return plug_parts(spec)
    if spec["type"] not in ("usb_c", "usb_a"):
        # The extension shares the sweep primitives defined in this module.
        from cable_sim._connector_visuals import connector_parts  # noqa: PLC0415

        return connector_parts(spec)
    dims = spec["dimensions_m"]
    w, h, length = dims["housing"]
    mw, mh, ml = dims["metal"]
    shape = {"usb_c": "obround", "usb_a": "box"}[spec["type"]]
    p, f = loft(
        [(-length, 0.9 * w, 0.9 * h), (-length + 0.001, w, h), (-0.002, w, h), (0, 0.72 * w, 0.72 * h)], shape="box"
    )
    result = [("housing", p, f, spec["materials"]["plastic"])]
    p, f = loft([(-length - ml, mw, mh), (-length, mw, mh)], hollow=min(0.00025, mh * 0.15), shape=shape)
    result.append(("metal", p, f, spec["materials"]["metal"]))
    # A recessed insulating tongue and contacts make each plug distinguishable.
    tongue_w, tongue_h = mw * 0.72, mh * (0.22 if spec["type"] == "usb_c" else 0.32)
    p, f = loft([(-length - ml + 0.0012, tongue_w, tongue_h), (-length, tongue_w, tongue_h)], shape="box")
    result.append(("tongue", p, f, {"color": [0.09, 0.12, 0.14], "roughness": 0.65, "metallic": 0}))
    pins = {"usb_c": 12, "usb_a": 4}[spec["type"]]
    for side in (-1, 1):
        for i in range(pins):
            pw = tongue_w / (pins + 1) * 0.48
            p, f = loft([(-length - ml + 0.0015, pw, 0.00007), (-length - 0.001, pw, 0.00007)], count=12, shape="box")
            p[:, 0] += (i - (pins - 1) / 2) * tongue_w / (pins + 1)
            p[:, 1] += side * (tongue_h / 2 + 0.000025)
            result.append(
                (f"contact_{side}_{i}", p, f, {"color": [0.78, 0.55, 0.18], "roughness": 0.28, "metallic": 1})
            )
    # The short rigid boot ends at the material mount. Flexible taper begins there.
    mount_z = spec["mount"]["position_m"][2]
    br = dims["boot_radius"]
    if mount_z > 0:
        p, f = loft([(0, 0.72 * w, 0.72 * h), (0.002, 2 * br, 2 * br), (mount_z, 2 * br, 2 * br)], shape="round")
        result.append(("boot", p, f, spec["materials"]["boot"]))
        if "accent" in spec["materials"]:
            p, f = loft([(mount_z - 0.0018, 2.05 * br, 2.05 * br), (mount_z - 0.0003, 2.05 * br, 2.05 * br)])
            result.append(("accent_ring", p, f, spec["materials"]["accent"]))
    return result


def box_mesh(half_extents):
    """Return an exact cuboid with separate vertices for flat face normals."""
    x, y, z = half_extents
    corners = np.array(
        [[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z], [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]]
    )
    faces = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5]])
    p = corners[faces].reshape(-1, 3).astype(np.float32)
    offsets = np.arange(6) * 4
    t = (
        np.stack((offsets, offsets + 1, offsets + 2, offsets, offsets + 2, offsets + 3), axis=1)
        .reshape(-1, 3)
        .astype(np.int32)
    )
    return p, t
