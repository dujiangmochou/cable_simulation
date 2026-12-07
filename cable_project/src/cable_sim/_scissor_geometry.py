# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Photo-inspired pneumatic cutter with a GT-NR30-sized housing, in metres.

The manufacturer specifies a 165 mm long, 56 mm diameter actuator. The nose,
adapter and blades are simulation approximations, not manufacturer CAD parts.
"""

import numpy as np

import newton
from cable_sim._data_cable_geometry import box_mesh, loft, normals

# VESSEL GT-NR30: https://www.vessel.co.jp/english/product/airnippers/360020
BODY_LENGTH = 0.165
BODY_DIAMETER = 0.056
NOSE_LENGTH = 0.020
ADAPTER_LENGTH = 0.012
MOUNT_LENGTH = BODY_LENGTH + NOSE_LENGTH + ADAPTER_LENGTH


def blade_geometry(tool, sign):
    """Keep the inward cutting edge straight with slightly chamfered square tips."""
    xs = [tool.heel, tool.tip - min(0.006, (tool.tip - tool.heel) * 0.15), tool.tip]
    widths = [tool.width, tool.width, tool.width * 0.88]
    vertices = []
    for x, width in zip(xs, widths, strict=True):
        yz = (
            np.array(
                [
                    [0, -tool.thickness / 2],
                    [width, -tool.thickness / 2],
                    [width, tool.thickness / 2],
                    [width * 0.45, tool.thickness / 2],
                ]
            )
            * sign
        )
        vertices.extend([[x, y, z] for y, z in yz])
    faces = [[0, 2, 1], [0, 3, 2], [8, 9, 10], [8, 10, 11]]
    bevel = []
    for ring in range(2):
        for side in range(4):
            a, b = ring * 4 + side, ring * 4 + (side + 1) % 4
            f = [[a, b, b + 4], [a, b + 4, a + 4]]
            (bevel if side == 3 else faces).extend(f)
    return np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int32), np.array(bevel, dtype=np.int32)


def _mesh(builder, body, name, points, faces, cfg, color, *, roughness=0.35, metallic=0.0):
    # Separate vertices give the machined faces and bevel a crisp normal break.
    points = np.asarray(points)[np.asarray(faces)].reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    mesh = newton.Mesh(
        points,
        faces.reshape(-1),
        normals=normals(points, faces),
        compute_inertia=False,
        roughness=roughness,
        metallic=metallic,
    )
    return builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, color=color, label=name)


def _axial(builder, body, name, profiles, cfg, color, *, round_section=False, roughness=0.35, metallic=0.0):
    p, t = loft(profiles, count=32, shape="round" if round_section else "box")
    p = p[:, [2, 0, 1]]
    mesh = newton.Mesh(
        p, t.reshape(-1), normals=normals(p, t), compute_inertia=False, roughness=roughness, metallic=metallic
    )
    return builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, color=color, label=name)


def pneumatic_visuals(builder, tool):
    """Author the cylinder, rear adapter, air fitting and moving steel jaws."""
    cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    black = (0.035, 0.039, 0.046)
    cap = (0.018, 0.022, 0.028)
    steel = (0.56, 0.60, 0.64)
    bright = (0.86, 0.90, 0.94)
    parts = []
    base = tool.bodies[0]
    rear = -NOSE_LENGTH - BODY_LENGTH
    d = BODY_DIAMETER
    profiles = (
        ("rear_adapter", [(-MOUNT_LENGTH, 0.063, 0.063), (rear, 0.063, 0.063)], steel, 0.7),
        ("rear_cap", [(rear, d * 0.92, d * 0.92), (rear + 0.003, d, d), (rear + 0.035, d, d)], cap, 0.4),
        ("cap_seam", [(rear + 0.035, d * 0.96, d * 0.96), (rear + 0.036, d * 0.96, d * 0.96)], cap, 0.3),
        (
            "air_cylinder",
            [(rear + 0.036, d, d), (-NOSE_LENGTH - 0.006, d, d), (-NOSE_LENGTH, d * 0.94, d * 0.94)],
            black,
            0.5,
        ),
        ("tapered_head", [(-NOSE_LENGTH, d * 0.94, d * 0.94), (-0.007, 0.037, 0.037), (0.003, 0.028, 0.028)], cap, 0.3),
    )
    for name, profile, color, metallic in profiles:
        parts.append(
            _axial(builder, base, f"{tool.label}/{name}", profile, cfg, color, round_section=True, metallic=metallic)
        )

    # Four bolt heads on a 50 mm circle illustrate the Franka adapter interface.
    # This plate is an estimated visualization, not a manufacturing drawing.
    for index in range(4):
        angle = np.pi / 4 + index * np.pi / 2
        p, t = loft([(rear, 0.009, 0.009), (rear + 0.002, 0.009, 0.009)], count=12)
        p = p[:, [2, 0, 1]]
        p += [0, 0.025 * np.cos(angle), 0.025 * np.sin(angle)]
        parts.append(_mesh(builder, base, f"{tool.label}/adapter_bolt_{index}", p, t, cfg, cap, metallic=0.7))

    # The short service loop is rigid visual geometry attached to the housing.
    # It does not model the pressure circuit or a deformable supply hose.
    for name, radius, z0, z1, color in (
        ("air_port", 0.005, 0.023, 0.033, (0.58, 0.44, 0.22)),
        ("push_fitting", 0.0045, 0.033, 0.041, cap),
    ):
        p, t = loft([(z0, 2 * radius, 2 * radius), (z1, 2 * radius, 2 * radius)], count=20)
        p[:, 0] += rear + 0.020
        parts.append(_mesh(builder, base, f"{tool.label}/{name}", p, t, cfg, color, metallic=0.5))
    x = rear + 0.020 - np.linspace(0, 0.070, 20)
    z = 0.041 + 0.021 * np.sin(np.linspace(0, np.pi / 2, len(x)))
    centers = np.column_stack((x, np.zeros_like(x), z))
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.broadcast_to([0.0, 1.0, 0.0], tangent.shape)
    up = np.cross(tangent, side)
    angles = np.linspace(0, 2 * np.pi, 13)
    p = centers[:, None] + 0.003 * (
        np.cos(angles)[None, :, None] * side[:, None] + np.sin(angles)[None, :, None] * up[:, None]
    )
    t = []
    for j in range(len(x) - 1):
        for k in range(12):
            a = j * 13 + k
            t.extend(((a, a + 1, a + 13), (a + 1, a + 14, a + 13)))
    parts.append(_mesh(builder, base, f"{tool.label}/blue_air_tube", p.reshape(-1, 3), t, cfg, (0.025, 0.30, 0.75)))

    for side in (-1, 1):
        p, t = loft([(-0.001, 0.010, 0.010), (0.001, 0.010, 0.010)], count=24)
        p += np.array([0, 0, side * 0.014])
        parts.append(
            _mesh(builder, base, f"{tool.label}/hinge_pin_{side}", p, t, cfg, steel, roughness=0.25, metallic=0.8)
        )
    for index, sign in enumerate((1, -1)):
        body = tool.bodies[index + 1]
        p, t = box_mesh((0.0245, 0.007, 0.005))
        p += [0.0185, sign * tool.width * 0.72, 0]
        parts.append(_mesh(builder, body, f"{tool.label}/steel_jaw_root_{index}", p, t, cfg, steel, metallic=0.85))
        vertices, faces, bevel = blade_geometry(tool, sign)
        parts.append(
            _mesh(
                builder,
                body,
                f"{tool.label}/blade_face_{index}",
                vertices,
                faces,
                cfg,
                steel,
                roughness=0.25,
                metallic=0.85,
            )
        )
        parts.append(
            _mesh(
                builder,
                body,
                f"{tool.label}/blade_bevel_{index}",
                vertices,
                bevel,
                cfg,
                bright,
                roughness=0.16,
                metallic=1.0,
            )
        )
        # Dark inserts on the outer faces leave the silver inward bevel exposed.
        p, t = box_mesh(((tool.tip - tool.heel) * 0.30, tool.width * 0.15, 0.00015))
        p += [
            (tool.heel + tool.tip) / 2,
            sign * tool.width * 0.72,
            sign * (tool.thickness / 2 + 0.00015),
        ]
        parts.append(_mesh(builder, body, f"{tool.label}/dark_jaw_insert_{index}", p, t, cfg, cap, metallic=0.3))
    return parts
