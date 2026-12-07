# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private SI CAD cache and exact signed-distance probes for the routing demo."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp

import newton

ASSET_ROOT = Path(__file__).parent / "assets/manipulationnet"
STEP_CLIP_ROOT = Path(__file__).parent / "assets/step_clip"
Y_CLIP_V1_ROOT = Path(__file__).parent / "assets/user_y_clip_v1"
Y_CLIP_ROOTS = {
    "Y-Clip-v1": Y_CLIP_V1_ROOT,
    "Y-Clip-v1-slot3p3": Path(__file__).parent / "assets/user_y_clip_v1_slot3p3",
}
FIXTURE_V1_ROOT = Path(__file__).parent / "assets/user_fixture_v1"


@lru_cache(maxsize=1)
def _fixture_v1_specs():
    return json.loads((FIXTURE_V1_ROOT / "manifest.json").read_text())["assets"]


def fixture_spec(item):
    """Return measured replacement datums, or None for the original CAD."""
    return _fixture_v1_specs().get(fixture_asset(item))


def fixture_wrap(item):
    """Return the peg stem radius and target wrap height [m]."""
    spec = fixture_spec(item)
    return (spec["stem_radius_m"], spec["wrap_height_m"]) if spec else (0.0048, 0.012)


def rod_channel_span(centers, tangents, lengths, *, half_span=0.005, half_width=0.0012, z_range=(0.003, 0.0165)):
    """Intersect the continuous rod centerline with both channel planes.

    Fixed samples can miss a side window narrower than the sampling interval.
    Require both exact plane crossings and the intervening material to remain
    inside the same channel. Only bridge rod joints separated by at most 2 mm.
    Coordinates are in the fixture frame; this is a read-only measurement.
    """
    half = np.asarray(tangents) * np.asarray(lengths)[:, None] / 2
    points = np.stack((np.asarray(centers) - half, np.asarray(centers) + half), axis=1).reshape(-1, 3)
    first, delta = points[:-1], np.diff(points, axis=0)
    valid = (np.arange(len(delta)) % 2 == 0) | (np.linalg.norm(delta, axis=1) <= 0.002)
    axial = np.abs(delta[:, 1]) > 1e-10
    crossings = []
    for plane in (-half_span, half_span):
        fraction = (plane - first[:, 1]) / np.where(axial, delta[:, 1], np.inf)
        indices = np.flatnonzero(valid & axial & (fraction >= 0) & (fraction <= 1))
        crossings.append([(int(i), first[i] + fraction[i] * delta[i]) for i in indices])
    for left_index, left in crossings[0]:
        for right_index, right in crossings[1]:
            low, high = sorted((left_index, right_index))
            if not np.all(valid[low : high + 1]):
                continue
            segment = np.vstack((left, points[low + 1 : high + 1], right))
            inside = (np.abs(segment[:, 0]) < half_width) & (segment[:, 2] > z_range[0]) & (segment[:, 2] < z_range[1])
            if inside.all():
                return {
                    "boundary_points_local_m": [left.tolist(), right.tolist()],
                    "material_segment_indices": [left_index, right_index],
                }
    return None


@lru_cache(maxsize=1)
def _step_clip_spec():
    return json.loads((STEP_CLIP_ROOT / "manifest.json").read_text())


def fixture_asset(item):
    """Resolve original CAD or an explicitly selected replacement mesh."""
    assets = {"peg": "round_peg", "c": "C-Clip", "u": "U-Clip", "y": "Y-Clip", "base": "base_connector"}
    name = assets[item["type"]]
    variant = item.get("asset", name)
    variants = {"c": "STEP-Clip", "u": "U-Clip-wide", "y": "Y-Clip-v1"}
    replacement = {"c": "clip_Xiaolong_v1", "base": "clip_support_v1", "peg": "round_clip_v1"}
    user_y = item["type"] == "y" and variant in Y_CLIP_ROOTS
    if variant is None or (
        variant not in (name, variants.get(item["type"]), replacement.get(item["type"])) and not user_y
    ):
        raise ValueError("Unsupported fixture CAD variant for this fixture type.")
    return variant


def fixture_guide(item):
    """Return the axial guide center [m] and coordinate-axis index."""
    spec = fixture_spec(item)
    if spec and "guide_center_m" in spec:
        return np.array(spec["guide_center_m"]), spec["guide_axis"]
    if fixture_asset(item) in Y_CLIP_ROOTS:
        spec = json.loads((Y_CLIP_ROOTS[fixture_asset(item)] / "manifest.json").read_text())
        return np.array(spec["guide_center_m"]), spec["guide_axis"]
    if fixture_asset(item) == "STEP-Clip":
        spec = _step_clip_spec()
        return np.array(spec["guide_center_m"]), spec["guide_axis"]
    if item["type"] == "u":
        scale = 1.5 if fixture_asset(item) == "U-Clip-wide" else 1.0
        return np.array([0.01625, 0, 0.013]) * scale, 1
    return {"c": (np.array([0, 0.0115, 0.011]), 0), "y": (np.array([0, 0, 0.023]), 1)}[item["type"]]


@lru_cache(maxsize=24)
def cad_mesh(name):
    path = STEP_CLIP_ROOT / "clip_rigid.npz" if name == "STEP-Clip" else ASSET_ROOT / "si" / f"{name}.npz"
    if name in Y_CLIP_ROOTS:
        path = Y_CLIP_ROOTS[name] / "mesh.npz"
    if name in _fixture_v1_specs():
        path = FIXTURE_V1_ROOT / _fixture_v1_specs()[name]["mesh"]
    with np.load(path, allow_pickle=False) as data:
        return newton.Mesh(data["vertices"], data["triangles"].reshape(-1), compute_inertia=False)


def fixture_clearance(item):
    """Measure the selected mesh's minimum axial surface distance [m]."""
    center, axis = fixture_guide(item)
    return _guide_clearance(fixture_asset(item), tuple(center), axis)


@lru_cache(maxsize=16)
def _guide_clearance(name, center, axis):
    points = np.tile(center, (151, 1))
    points[:, axis] += np.linspace(-0.03, 0.03, len(points))
    return float(mesh_clearance(name, points).min())


@wp.kernel
def _distance(mesh: wp.uint64, points: wp.array[wp.vec3], result: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh, points[i], 10.0)
    closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    result[i] = query.sign * wp.length(points[i] - closest)


@lru_cache(maxsize=24)
def _query_mesh(name):
    mesh = cad_mesh(name)
    return wp.Mesh(
        points=wp.array(mesh.vertices, dtype=wp.vec3, device="cpu"),
        indices=wp.array(mesh.indices, dtype=int, device="cpu"),
        support_winding_number=True,
    )


def mesh_clearance(name, points):
    """Return signed distances to the unscaled local CAD surface [m]."""
    source = _query_mesh(name)
    points = wp.array(np.asarray(points).reshape(-1, 3), dtype=wp.vec3, device="cpu")
    result = wp.empty(len(points), dtype=float, device="cpu")
    wp.launch(_distance, len(points), inputs=[source.id, points], outputs=[result], device="cpu")
    return result.numpy()
