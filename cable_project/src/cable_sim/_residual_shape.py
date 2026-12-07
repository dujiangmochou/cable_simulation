# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental helical residual geometry in SI units, independent of loaded poses."""

from itertools import pairwise

import numpy as np

from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._episode_geometry import _segment_distances


def _knots(count):
    return np.r_[np.zeros(4), np.arange(1, count - 3) / (count - 3), np.ones(4)]


def bspline(controls, coordinates):
    """Evaluate an open uniform cubic B-spline on normalized material coordinates."""
    controls, coordinates = np.asarray(controls, dtype=float), np.asarray(coordinates, dtype=float)
    if (
        controls.ndim not in (1, 2)
        or not 4 <= len(controls) <= 128
        or coordinates.ndim != 1
        or not np.isfinite(controls).all()
        or not np.isfinite(coordinates).all()
        or np.any((coordinates < 0) | (coordinates > 1))
    ):
        raise ValueError("Require 4-128 finite spline controls and coordinates in [0, 1].")
    knots = _knots(len(controls))
    basis = ((coordinates[:, None] >= knots[:-1]) & (coordinates[:, None] < knots[1:])).astype(float)
    for degree in range(1, 4):
        size = len(knots) - degree - 1
        left = knots[degree : degree + size] - knots[:size]
        right = knots[degree + 1 : degree + 1 + size] - knots[1 : size + 1]
        a = np.divide(coordinates[:, None] - knots[:size], left, out=np.zeros((len(coordinates), size)), where=left > 0)
        b = np.divide(
            knots[degree + 1 : degree + 1 + size] - coordinates[:, None],
            right,
            out=np.zeros((len(coordinates), size)),
            where=right > 0,
        )
        basis = a * basis[:, :size] + b * basis[:, 1 : size + 1]
    basis[coordinates == 1, -1] = 1
    return basis @ controls


def validate_template(cable):
    """Reject ambiguous reference/plastic sources and malformed saved shape templates."""
    plastic = cable.get("plasticity", {})
    spec = plastic.get("initial_residual_shape")
    if spec is None:
        return
    if not isinstance(spec, dict) or spec.get("version") != 1 or spec.get("kind") != "helical":
        raise ValueError("initial_residual_shape requires version=1 and kind=helical.")
    if plastic.get("mode") != "bend":
        raise ValueError("Helical residual shapes require plasticity.mode=bend.")
    if (
        np.any(cable.get("reference", {}).get("natural_curvature_per_m", [0, 0, 0]))
        or np.any(plastic.get("initial_plastic_curvature_per_m", [0, 0, 0]))
        or plastic.get("initial_plastic_curvature_profile") is not None
    ):
        raise ValueError(
            "Helical residual shapes require a straight untwisted natural reference and no other initial plastic profile."
        )
    for name in ("radius_m", "pitch_m", "maximum_joint_angle_rad"):
        value = spec.get(name)
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Require positive finite residual {name}.")
    if spec["maximum_joint_angle_rad"] >= np.pi / 2:
        raise ValueError("Residual joint-angle bound must remain below pi/2.")
    if type(spec.get("handedness")) is not int or spec["handedness"] not in (-1, 1):
        raise ValueError("Helical handedness must be -1 or 1.")
    if type(spec.get("phase_rad")) not in (int, float) or not np.isfinite(spec["phase_rad"]):
        raise ValueError("Require a finite residual phase_rad.")
    if (
        type(spec.get("clearance_m")) not in (int, float)
        or not np.isfinite(spec["clearance_m"])
        or spec["clearance_m"] < 0
    ):
        raise ValueError("Require nonnegative finite residual clearance_m.")
    variation = spec.get("variation", {})
    if not isinstance(variation, dict) or variation.get("degree") != 3:
        raise ValueError("Residual variation requires a cubic B-spline.")
    count = len(variation.get("radius_controls", []))
    if not 4 <= count <= 128 or variation.get("knots") != _knots(count).tolist():
        raise ValueError("Residual spline requires 4-128 controls and open uniform knots.")
    for key, shape in (("radius_controls", (count,)), ("pitch_controls", (count,)), ("axis_controls", (count, 2))):
        values = np.asarray(variation.get(key), dtype=float)
        if values.shape != shape or not np.isfinite(values).all() or np.max(np.abs(values)) > 1:
            raise ValueError(f"Invalid residual spline {key}.")
    for key in ("radius_ratio", "pitch_ratio", "axis_ratio"):
        value = variation.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 0.3:
            raise ValueError(f"Residual {key} must lie in [0, 0.3].")
    spacing = variation.get("control_spacing_m")
    if type(spacing) not in (int, float) or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Residual spline control_spacing_m must be positive and finite.")


def sample_template(rng, length, settings, sample):
    """Draw explicit shape parameters and spline coefficients from one residual RNG."""
    local = settings["local_variation"]
    spacing = sample(rng, local["control_spacing_m"])
    if not np.isfinite(spacing) or spacing <= 0 or length / spacing > 125:
        raise ValueError("Residual control spacing must be positive and require at most 128 controls.")
    count = max(4, int(np.ceil(length / spacing)) + 3)
    return {
        "version": 1,
        "kind": "helical",
        "radius_m": sample(rng, settings["radius_m"]),
        "pitch_m": sample(rng, settings["pitch_m"]),
        "handedness": sample(rng, settings["handedness"]),
        "phase_rad": float(rng.uniform(-np.pi, np.pi)),
        "maximum_joint_angle_rad": settings.get("maximum_joint_angle_rad", 0.7),
        "clearance_m": settings.get("clearance_m", 0.001),
        "variation": {
            "degree": 3,
            "knots": _knots(count).tolist(),
            "control_spacing_m": spacing,
            "radius_ratio": sample(rng, local["radius_ratio"]),
            "pitch_ratio": sample(rng, local["pitch_ratio"]),
            "axis_ratio": sample(rng, local["axis_ratio"]),
            "radius_controls": rng.uniform(-1, 1, count).tolist(),
            "pitch_controls": rng.uniform(-1, 1, count).tolist(),
            "axis_controls": rng.uniform(-1, 1, (count, 2)).tolist(),
        },
    }


def _geometry(cable, spec):
    n, length = cable["segments"], cable["length_m"]
    variation = spec["variation"]
    u = np.linspace(0, 1, max(2049, 16 * n + 1, 32 * len(variation["radius_controls"]) + 1))
    radius = spec["radius_m"] * (1 + variation["radius_ratio"] * bspline(variation["radius_controls"], u))
    pitch = 1 + variation["pitch_ratio"] * bspline(variation["pitch_controls"], u)
    rise = np.r_[0, np.cumsum((pitch[1:] + pitch[:-1]) * np.diff(u) / 2)]
    drift = spec["radius_m"] * variation["axis_ratio"] * bspline(variation["axis_controls"], u)

    def curve(span):
        angle = spec["phase_rad"] + spec["handedness"] * span * u
        return np.c_[
            radius * np.cos(angle) + drift[:, 0],
            radius * np.sin(angle) + drift[:, 1],
            spec["pitch_m"] / (2 * np.pi) * span * rise,
        ]

    def arclength(points):
        return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]

    nominal = length / np.hypot(spec["radius_m"], spec["pitch_m"] / (2 * np.pi))
    low, high = 0.0, 2 * nominal
    if arclength(curve(low))[-1] >= length:
        raise ValueError("Residual local variation exceeds the available cable length.")
    for _ in range(16):
        if arclength(curve(high))[-1] >= length:
            break
        high *= 2
    else:
        raise ValueError("Could not bracket residual curve length.")
    for _ in range(40):
        middle = (low + high) / 2
        if arclength(curve(middle))[-1] < length:
            low = middle
        else:
            high = middle
    span = (low + high) / 2
    raw = curve(span)
    arc = arclength(raw)
    if abs(arc[-1] - length) > 1e-8 * length:
        raise ValueError("Residual curve length solve did not converge.")
    points = np.column_stack([np.interp(np.linspace(0, arc[-1], n + 1), arc, raw[:, k]) for k in range(3)])
    edges = np.diff(points, axis=0)
    # Equal arclength samples have shorter chords. Keep the rod's actual rest
    # lengths exactly and record the resulting geometric approximation.
    edges *= (length / n / np.linalg.norm(edges, axis=1))[:, None]
    points = np.vstack((np.zeros(3), np.cumsum(edges, axis=0)))
    return points, float(nominal / (2 * np.pi)), float(span / (2 * np.pi))


def _angles(frames):
    """Use the solver's swing-log/twist chart for straight-reference interior anchors."""
    q = np.array([multiply(inverse(a), b) for a, b in pairwise(frames)])
    q /= np.linalg.norm(q, axis=1)[:, None]
    projected = np.sum(q[:, 2:] ** 2, axis=1)
    if np.any(projected < 1e-6):
        raise ValueError("Residual frames approach the excluded half-turn swing.")
    twist = np.zeros_like(q)
    twist[:, 2:] = q[:, 2:] / np.sqrt(projected)[:, None]
    swing = np.array([multiply(a, inverse(b)) for a, b in zip(q, twist, strict=True)])
    swing *= np.where(swing[:, 3:] < 0, -1, 1)
    norms = np.linalg.norm(swing[:, :3], axis=1)
    scale = np.divide(2 * np.arctan2(norms, swing[:, 3]), norms, out=np.full_like(norms, 2), where=norms > 1e-12)
    bend = scale[:, None] * swing[:, :3]
    twist_angle = 2 * np.arctan2(q[:, 2], q[:, 3])
    twist_angle = (twist_angle + np.pi) % (2 * np.pi) - np.pi
    if np.max(np.abs(twist_angle)) > 1e-5:
        raise ValueError("Transported residual frames have nonzero material twist.")
    result = np.zeros((len(frames) + 1, 3))
    result[1:-1, :2] = bend[:, :2]
    # The existing connector mounting policy aligns each plug with its end
    # cell, so both endpoint anchor strains and their plastic offsets are zero.
    return result, float(np.max(np.abs(twist_angle)))


def _clearance(config, points, frames):
    c = config.data["cable"]
    n = len(frames)
    s = np.linspace(0, c["length_m"], n + 1)
    relief = c["strain_relief"]
    radii = np.full_like(s, c["radius_m"])
    for end, distance in ((0, s), (1, c["length_m"] - s)):
        weight = np.clip(1 - distance / relief["length_m"], 0, 1)
        maximum = max(relief["radius_m"], config.connector(end)["dimensions_m"]["boot_radius"])
        radii += (maximum - c["radius_m"]) * weight**2 * (3 - 2 * weight)
    radii = np.maximum(radii[:-1], radii[1:])
    segments = np.stack((points[:-1], points[1:]), axis=1)
    mask = np.abs(np.arange(n)[:, None] - np.arange(n)[None]) > 2
    gaps = _segment_distances(segments, segments) - radii[:, None] - radii[None]
    minimum = float(gaps[mask].min())
    envelopes = []
    for end in (0, 1):
        plug = config.connector(end)
        others = segments[3:] if end == 0 else segments[:-3]
        other_radii = radii[3:] if end == 0 else radii[:-3]
        point = points[0 if end == 0 else -1]
        desired = frames[0] if end == 0 else multiply(frames[-1], [0, 1, 0, 0])
        orientation = multiply(desired, inverse(plug["mount"]["quaternion_xyzw"]))
        for proxy in plug["collision"]:
            if proxy["shape"] == "convex":
                vertices = np.asarray(proxy["vertices_m"])
            else:
                half = (
                    np.asarray(proxy["half_extents_m"])
                    if proxy["shape"] == "box"
                    else np.array([proxy["radius_m"], proxy["radius_m"], proxy["half_length_m"]])
                )
                vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
            local = vertices + proxy.get("center_m", [0, 0, 0]) - np.asarray(plug["mount"]["position_m"])
            # Conservative enclosing capsule in the plug's local coordinates.
            radial = float(np.linalg.norm(local[:, :2], axis=1).max())
            axis = np.array([[0, 0, local[:, 2].min()], [0, 0, local[:, 2].max()]])
            capsule = (point + rotate(orientation, axis))[None]
            minimum = min(minimum, float((_segment_distances(capsule, others) - radial - other_radii[None]).min()))
            for other_end, other_capsule, other_radius in envelopes:
                if other_end != end:
                    minimum = min(
                        minimum, float(_segment_distances(capsule, other_capsule).min()) - radial - other_radius
                    )
            envelopes.append((end, capsule, radial))
    return minimum


def resolve_shape(config, frame_builder):
    """Resolve an authoritative template at the actual cell count, without physics."""
    c = config.data["cable"]
    validate_template(c)
    spec = c["plasticity"]["initial_residual_shape"]
    points, nominal_turns, actual_turns = _geometry(c, spec)
    frames = frame_builder(points, c["radius_m"], 0.0)
    angles, twist_error = _angles(frames)
    maximum = float(np.linalg.norm(angles[:, :2], axis=1).max())
    if maximum > spec["maximum_joint_angle_rad"]:
        raise ValueError("Residual geometry exceeds the configured local joint-angle bound.")
    clearance = _clearance(config, points, frames)
    if clearance < spec["clearance_m"]:
        raise ValueError("Residual geometry violates cable or connector clearance.")
    n, h = c["segments"], c["length_m"] / c["segments"]
    dual = np.r_[h / 2, np.full(n - 1, h), h / 2]
    return {
        "version": 1,
        "points_m": points.tolist(),
        "frames_xyzw": frames.tolist(),
        "s_fraction": np.linspace(0, 1, n + 1).tolist(),
        "curvature_per_m": (angles / dual[:, None]).tolist(),
        "plastic_angles_rad": angles.tolist(),
        "diagnostics": {
            "residual_shape_valid": True,
            "segments": n,
            "nominal_turns": nominal_turns,
            "generated_turns": actual_turns,
            "maximum_joint_angle_rad": maximum,
            "maximum_material_twist_error_rad": twist_error,
            "maximum_curvature_per_m": float(np.linalg.norm(angles[:, :2] / dual[:, None], axis=1).max()),
            "minimum_surface_clearance_m": clearance,
            "maximum_segment_length_error_m": float(
                np.max(np.abs(np.linalg.norm(np.diff(points, axis=0), axis=1) - h))
            ),
        },
    }
