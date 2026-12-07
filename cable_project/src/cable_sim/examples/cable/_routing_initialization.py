# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Initial placements for the experimental physical routing runner."""

import copy
import hashlib

import numpy as np

from cable_sim.episodes import EpisodeGenerator, _coil


def subdivide_placement(points, info, segments):
    """Subdivide the accepted sampled polyline before any dynamics [m]."""
    points = np.asarray(points, dtype=float)
    source_segments = len(points) - 1
    if segments < source_segments or segments % source_segments:
        raise ValueError("Refine the original placement by an integer subdivision factor.")
    factor = segments // source_segments
    if factor == 1:
        return points, info
    fraction = np.arange(factor) / factor
    refined = points[:-1, None] + np.diff(points, axis=0)[:, None] * fraction[None, :, None]
    refined = np.vstack((refined.reshape(-1, 3), points[-1]))
    info = copy.deepcopy(info)
    info.update(
        source_resolved_points_world_m=points.tolist(),
        source_sampling_segments=source_segments,
        subdivision_factor=factor,
        resolved_points_world_m=refined.tolist(),
    )
    return refined, info


def sample_random_placement(config, settings, *, seed, board_top_m, diagnostics=None):
    """Reuse the original episode bight sampler; apply a rigid translation [m].

    The points are loaded initial conditions, not a reference shape. Callers
    must subsequently integrate gravity and contacts. This helper never pins,
    flattens, straightens, or extends endpoints.
    """
    generator = EpisodeGenerator()
    shape = copy.deepcopy(generator.settings["initialization"]["removal_shape"])
    sub_seed = int.from_bytes(hashlib.sha256(f"{seed}:initialization".encode()).digest()[:8], "little")
    rng = np.random.default_rng(sub_seed)
    length = config.data["cable"]["length_m"]
    turns = max(0.65, length / 0.70)
    center = np.asarray([*settings.get("center_xy_m", [0, -0.13]), 0.0], dtype=float)
    points, yaw, details = _coil(config, rng, center, turns, shape, diagnostics=diagnostics)
    heading = settings.get("end_heading_rad")
    if heading is not None:
        heading = float(heading)
        tangent_xy = points[-1, :2] - points[-2, :2]
        if not np.isfinite(heading) or np.linalg.norm(tangent_xy) < 1e-8:
            raise ValueError("Invalid requested cable end heading")
        angle = heading - np.arctan2(tangent_xy[1], tangent_xy[0])
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points[:, :2] = (points[:, :2] - center[:2]) @ rotation.T + center[:2]
    # Preserve the complete sampled curve and its separated loading heights.
    clearance = float(settings.get("release_clearance_m", 0.040))
    if not np.isfinite(clearance) or clearance < config.data["cable"]["radius_m"]:
        raise ValueError("Random placement requires finite release clearance above the board [m].")
    points[:, 2] += board_top_m + clearance - points[:, 2].min()
    edges = np.diff(points, axis=0)
    tangent = edges / np.linalg.norm(edges, axis=1)[:, None]
    angles = np.arccos(np.clip(np.sum(tangent[:-1] * tangent[1:], axis=1), -1, 1))
    return points, {
        "kind": "random_spatial_bights",
        "sampler": "cable_sim.episodes._coil / _folded_curve (original episode generator)",
        "seed": seed,
        "initialization_sub_seed": sub_seed,
        "sampled_yaw_rad": yaw,
        "shape_settings": shape,
        "sampled_shape": details,
        "maximum_adjacent_turn_deg": float(np.degrees(angles).max()),
        "resolved_points_world_m": points.tolist(),
        "endpoint_policy": "random_pose_without_straight_leaders",
        "end_heading_rad": heading,
        "placement": "Rigid translation and optional yaw; no rescaling, flattening, or endpoint modification.",
    }


def helper_grasp_pose(points, main_position, helper_base):
    """Choose a separated material section and return its contact-grasp TCP."""
    import warp as wp  # noqa: PLC0415

    count = len(points) - 1
    centers = (points[:-1] + points[1:]) / 2
    candidates = np.arange(round(count * 0.30), round(count * 0.75))
    candidates = candidates[np.linalg.norm(centers[candidates] - main_position, axis=1) > 0.18]
    if not len(candidates):
        raise ValueError("Sample has no helper grasp separated from the connector by 180 mm.")
    index = int(candidates[np.argmin(np.linalg.norm(centers[candidates] - helper_base, axis=1))])
    x = points[index + 1] - points[index]
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    z -= x * np.dot(x, z)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    q = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, y, z)))))
    return np.r_[centers[index] - 0.0075 * z, q], index
