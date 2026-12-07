# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read-only USB-C shell engagement against the original socket aperture."""

import numpy as np

from cable_sim._connector_precision import socket_profile
from cable_sim._connector_shapes import profile
from cable_sim._data_cable_geometry import inverse, multiply, rotate


def measure_shell_engagement(socket, plug_pose, normal_load_N, *, contact_stiffness_N_m=18000, collision_gap_m=0.0002):
    """Check inserted shell geometry, including entry chamfer and normal compliance.

    The plug origin is outside the mouth. Its lateral displacement alone is
    not a test that the inserted metal has left the aperture. This function
    reads geometry and solved loads; it applies no force or constraint.
    It verifies mechanical engagement, not electrical contact performance.
    """
    if socket.connector_type != "usb_c":
        raise ValueError("This engagement check describes the original USB-C geometry only.")
    plug_pose = np.asarray(plug_pose)
    qinv = inverse(socket.pose[3:])
    root = rotate(qinv, plug_pose[:3] - socket.pose[:3])
    rotation = multiply(qinv, plug_pose[3:])
    mating, dimensions = socket.mating, socket.spec["dimensions_m"]
    width, height, length = dimensions["metal"]
    back, front = -dimensions["housing"][2], -dimensions["housing"][2] - length
    outline = profile(mating["profile"], width, height, count=32)
    near = root + rotate(rotation, np.c_[outline, np.full(len(outline), front)])
    far = root + rotate(rotation, np.c_[outline, np.full(len(outline), back)])
    depth = mating["depth_m"]
    lead = min(0.0006, depth * 0.1)
    points = []
    for first, last in zip(near, far, strict=True):
        dz = last[2] - first[2]
        if abs(dz) < 1e-12:
            continue
        lower, upper = sorted(((-depth - first[2]) / dz, -first[2] / dz))
        lower, upper = max(0.0, lower), min(1.0, upper)
        if lower <= upper:
            fractions = [lower, upper]
            chamfer = (-lead - first[2]) / dz
            if lower < chamfer < upper:
                fractions.append(chamfer)
            points.extend(first + (last - first) * f for f in fractions)
    opening = socket_profile(
        socket.spec, width + 2 * mating["clearance_m"], height + 2 * mating["clearance_m"], count=12
    )
    maximum_overlap = None
    if points:
        points = np.asarray(points)
        # Match socket_wall_meshes: its mouth expands by 4% over 0.6 mm.
        scale = 1 + 0.04 * np.clip((points[:, 2] + lead) / lead, 0, 1)
        edges = np.roll(opening, -1, axis=0) - opening
        normals = np.c_[edges[:, 1], -edges[:, 0]] / np.linalg.norm(edges, axis=1)[:, None]
        bounds = np.sum(normals * opening, axis=1)
        violations = points[:, :2] @ normals.T - scale[:, None] * bounds
        maximum_overlap = float(max(0, violations.max()))
    allowance = float(min(collision_gap_m, max(0, normal_load_N) / contact_stiffness_N_m + 0.000005))
    housing = profile("rectangle", *dimensions["housing"][:2])
    housing_front = root + rotate(rotation, np.c_[housing, np.full(len(housing), back)])
    minimum_tip_depth = float(-near[:, 2].max())
    nominal_depth = -mating["tip_z_m"] - mating["seat_origin_z_m"]
    checks = {
        "axis_faces_into_socket": bool(rotate(rotation, [0, 0, 1])[2] > 0),
        "nose_fully_inserted": minimum_tip_depth >= nominal_depth - 0.0012,
        "axial_seat_within_original_tolerance": abs(float(root[2] - mating["seat_origin_z_m"])) < 0.0012,
        "nose_before_back_wall": bool(near[:, 2].min() >= -depth - allowance),
        "housing_outside_port": bool(housing_front[:, 2].min() >= -allowance),
        "inserted_shell_within_aperture": maximum_overlap is not None and maximum_overlap <= allowance,
    }
    geometry_valid = all(checks.values())
    return {
        "geometry_valid": geometry_valid,
        "loaded_mechanical_engagement": geometry_valid and normal_load_N > 0.001,
        "checks": checks,
        "minimum_tip_depth_m": minimum_tip_depth,
        "maximum_shell_wall_overlap_m": maximum_overlap,
        "normal_compliance_allowance_m": allowance,
        "scope": "Original shell/aperture geometry and solved normal load; not an electrical connection test.",
    }
