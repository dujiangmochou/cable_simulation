# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental reproducible routing/removal episodes, in SI units.

Sampling is independent of the solver. Resolved product variants and loaded
nodes are persisted, so replay does not depend on the sampler's implementation.
Only circular sections and the library's unit reference strain are supported.
"""

import copy
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist

import numpy as np

from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._episode_config import catalog_directory, count_distribution, load_settings, resolve_settings
from cable_sim._episode_diagnostics import execution_feasibility
from cable_sim._episode_geometry import _segment_distances
from cable_sim._residual_shape import resolve_shape, sample_template
from cable_sim._routing_geometry import (
    ASSET_ROOT,
    FIXTURE_V1_ROOT,
    STEP_CLIP_ROOT,
    cad_mesh,
    fixture_clearance,
    fixture_guide,
    fixture_spec,
    fixture_wrap,
    mesh_clearance,
)
from cable_sim.cable_library import CableLibrary, _loaded_frames
from cable_sim.data_cable import CableAssetConfig
from cable_sim.routing import RoutingBench, RoutingLayout

__all__ = ["CableCountSchedule", "EpisodeGenerator", "EpisodeRecord"]

_ROOT = Path(__file__).parent
_STREAMS = ("fixture", "task", "cable", "initialization", "appearance", "camera", "plastic_history")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sample(rng, spec):
    kind = spec["distribution"]
    if kind == "constant":
        return copy.deepcopy(spec["value"])
    if kind == "choice":
        return copy.deepcopy(spec["values"][int(rng.integers(len(spec["values"])))])
    lo, hi = spec["range"]
    if kind == "uniform":
        return float(rng.uniform(lo, hi))
    if kind == "uniform_integer":
        return int(rng.integers(lo, hi + 1))
    if kind == "log_uniform":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if kind == "truncated_normal_integer":
        mean, std = spec["mean"], spec["standard_deviation"]
        if lo != int(lo) or hi != int(hi) or lo > hi or std <= 0 or not np.isfinite([mean, std]).all():
            raise ValueError("Require integer count bounds, finite mean and positive standard deviation.")
        normal = NormalDist(mean, std)
        lower, upper = normal.cdf(lo - 0.5), normal.cdf(hi + 0.5)
        if upper <= lower:
            raise ValueError("Truncated Gaussian bounds have no numerically resolvable probability.")
        quantile = float(rng.uniform(lower, upper))
        quantile = np.clip(quantile, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return int(np.clip(math.floor(normal.inv_cdf(quantile) + 0.5), lo, hi))
    raise ValueError(f"Unsupported distribution {kind!r}.")


def _jitter_authored_fixtures(fixtures, rng, translation_range_m, yaw_range_deg):
    """Sample the existing independent XY and yaw perturbations for authored fixtures."""
    if not np.isfinite([translation_range_m, yaw_range_deg]).all() or min(translation_range_m, yaw_range_deg) < 0:
        raise ValueError("Harness pose ranges must be finite and nonnegative.")
    result = copy.deepcopy(fixtures)
    for item in result:
        item["local_xy_m"] = (
            np.asarray(item["local_xy_m"]) + rng.uniform(-translation_range_m, translation_range_m, 2)
        ).tolist()
        item["yaw_deg"] += float(rng.uniform(-yaw_range_deg, yaw_range_deg))
    return result


def _validate_fixture_envelopes(bench, fixtures, margin):
    """Apply the episode generator's board and pairwise CAD-envelope checks."""
    bounds = []
    for item in fixtures:
        parts = [v for v in bench.visuals if v[0] == item["id"] or v[0].startswith(item["id"] + "/")]
        vertices = np.concatenate(
            [rotate(pose[3:], cad_mesh(name).vertices) + pose[:3] for _, name, pose, _, _ in parts]
        )
        lower, upper = vertices.min(0), vertices.max(0)
        if np.any(lower[:2] < bench.offset - bench.size / 2) or np.any(upper[:2] > bench.offset + bench.size / 2):
            raise ValueError("Fixture leaves board boundary.")
        for lo, hi in bounds:
            if np.all(lower[:2] - margin < hi[:2]) and np.all(upper[:2] + margin > lo[:2]):
                raise ValueError("Fixture installation/operation envelopes overlap.")
        bounds.append((lower, upper))


def _plastic_history(rng, length, settings):
    """Sample residual material-frame curvature, independently of placement [1/m]."""
    kind = _sample(rng, settings["shape"])
    if kind not in ("irregular", "coil", "kinked", "straight", "wavy"):
        raise ValueError("Plastic history shape must be irregular, coil or kinked (legacy: straight, wavy).")
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Plastic history requires a positive finite cable length.")
    plane = float(rng.uniform(-np.pi, np.pi))
    s = np.linspace(0, 1, 17)
    bends = np.zeros((len(s), 2))
    details = {
        "shape": kind,
        "plane_rad": plane,
        "basis": "Sampled residual plastic curvature in local material x/y axes; not a simulated loading history or measured product parameter.",
    }
    if kind in ("irregular", "coil", "wavy"):
        radius = _sample(rng, settings["bend_radius_m"])
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Plastic history requires positive finite bend_radius_m.")
        details["bend_radius_m"] = radius
    if kind in ("kinked", "wavy"):
        variation = _sample(rng, settings.get("plane_variation_rad", {"distribution": "uniform", "range": [0.0, 0.5]}))
        if not np.isfinite(variation) or variation < 0:
            raise ValueError("Plastic history requires nonnegative finite plane_variation_rad.")
        details["plane_variation_rad"] = variation
    if kind == "coil":
        bends[:] = np.array([np.cos(plane), np.sin(plane)]) / radius
    if kind == "wavy":
        wavelength = _sample(rng, settings["wavelength_m"])
        if not np.isfinite(wavelength) or wavelength <= 0:
            raise ValueError("Wavy history requires positive finite wavelength_m.")
        phase = float(rng.uniform(-np.pi, np.pi))
        s = np.linspace(0, 1, max(17, int(np.ceil(8 * length / wavelength)) + 1))
        wave = 2 * np.pi * s * length / wavelength + phase
        angle = plane + variation * np.sin(wave / 2)
        bends = (np.sin(wave) / radius)[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        details.update(wavelength_m=wavelength, phase_rad=phase)
    elif kind == "irregular":
        correlation = _sample(
            rng, settings.get("correlation_length_m", {"distribution": "uniform", "range": [0.12, 0.4]})
        )
        if not np.isfinite(correlation) or correlation <= 0:
            raise ValueError("Irregular history requires positive finite correlation_length_m.")
        count = int(np.ceil(length / (0.65 * correlation))) + 1
        controls = np.r_[0, np.cumsum(rng.uniform(0.65, 1.35, count) * correlation)]
        directions = plane + rng.uniform(-np.pi, np.pi, len(controls))
        strengths = rng.uniform(0.2, 1.0, len(controls)) / radius
        values = strengths[:, None] * np.column_stack((np.cos(directions), np.sin(directions)))
        s = np.linspace(0, 1, max(17, int(np.ceil(8 * length / correlation)) + 1))
        intervals = np.searchsorted(controls, s * length, side="right") - 1
        t = (s * length - controls[intervals]) / (controls[intervals + 1] - controls[intervals])
        weight = (t * t * (3 - 2 * t))[:, None]
        bends = (1 - weight) * values[intervals] + weight * values[intervals + 1]
        details.update(correlation_length_m=correlation)
    elif kind == "kinked":
        spacing = _sample(rng, settings.get("bend_spacing_m", {"distribution": "uniform", "range": [0.22, 0.45]}))
        width = _sample(rng, settings.get("bend_width_m", {"distribution": "uniform", "range": [0.08, 0.14]}))
        bend_angle = _sample(rng, settings.get("bend_angle_rad", {"distribution": "uniform", "range": [0.35, 0.75]}))
        if (
            not np.isfinite([spacing, width, bend_angle]).all()
            or min(spacing, width, bend_angle) <= 0
            or width >= 0.8 * spacing
            or width >= length
        ):
            raise ValueError(
                "Kinked history requires positive finite bend spacing, width and angle; width < min(0.8 * spacing, cable length)."
            )
        centers = []
        center = max(width / 2, float(rng.uniform(0.5, 1.0) * spacing))
        while center <= length - width / 2:
            centers.append(center)
            center += float(rng.uniform(0.8, 1.2) * spacing)
        if not centers:
            centers = [length / 2]
        centers = np.asarray(centers)
        directions = plane + rng.uniform(-variation, variation, len(centers))
        angles = bend_angle * rng.uniform(0.7, 1.0, len(centers)) * rng.choice([-1, 1], len(centers))
        # Include each compact bend's edges and peak explicitly, leaving zero
        # curvature between bends rather than filling the gaps with a sine.
        s = np.unique(
            np.r_[np.linspace(0, 1, 17), ((centers[:, None] + width * np.linspace(-0.5, 0.5, 9)) / length).ravel()]
        )
        offsets = (s[:, None] * length - centers) / width
        pulses = np.where(np.abs(offsets) < 0.5, 1 + np.cos(2 * np.pi * offsets), 0) / width
        bends = pulses @ (angles[:, None] * np.column_stack((np.cos(directions), np.sin(directions))))
        details.update(
            bend_spacing_m=spacing,
            bend_width_m=width,
            bend_positions_m=centers.tolist(),
            bend_angles_rad=angles.tolist(),
            bend_directions_rad=directions.tolist(),
        )
    return {
        "s_fraction": s.tolist(),
        "curvature_per_m": np.column_stack((bends, np.zeros_like(s))).tolist(),
    }, details


class CableCountSchedule:
    """Experimental selection of independently seeded episodes for batch quotas.

    Counts are never overwritten. Rejecting a full band's seed leaves each
    accepted scene reproducible from its own seed and saved configuration.
    Small batches retain independent Gaussian sampling.

    Args:
        settings: Resolved generator configuration.
        total: Requested number of accepted episodes.
        enabled: Whether to enforce authored count-band quotas.
        difficulty: Level used to select a by_difficulty count distribution.
    """

    def __init__(self, settings, total, *, enabled=True, difficulty="simple"):
        spec = count_distribution(settings, difficulty) or {}
        bands = spec.get("batch_bands", []) if spec.get("distribution") == "truncated_normal_integer" else []
        self.bands = copy.deepcopy(bands) if enabled and total >= 10 else []
        self.counts = [0] * len(self.bands)
        self.quotas = []
        if self.bands:
            weights = np.array([b["probability"] for b in self.bands], dtype=float)
            bounds = [b["range"] for b in self.bands]
            lo, hi = spec["range"]
            if (
                not np.isfinite(weights).all()
                or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1)
                or bounds[0][0] != lo
                or bounds[-1][1] != hi
                or any(a > b for a, b in bounds)
                or any(a[1] + 1 != b[0] for a, b in pairwise(bounds))
            ):
                raise ValueError("Batch bands must partition the count range with probabilities summing to one.")
            exact = total * weights
            quotas = np.floor(exact).astype(int)
            for index in np.argsort(-(exact - quotas), kind="stable")[: total - int(quotas.sum())]:
                quotas[index] += 1
            self.quotas = quotas.tolist()

    def band(self, count):
        for index, b in enumerate(self.bands):
            if b["range"][0] <= count <= b["range"][1]:
                return index
        if self.bands:
            raise ValueError(f"Count {count} falls outside the configured batch bands.")
        return None

    def can_accept(self, count):
        index = self.band(count)
        return index is None or self.counts[index] < self.quotas[index]

    def accept(self, count):
        if not self.can_accept(count):
            raise ValueError("This cable-count band is already full.")
        index = self.band(count)
        if index is not None:
            self.counts[index] += 1

    def summary(self):
        return [dict(b, requested=q, accepted=n) for b, q, n in zip(self.bands, self.quotas, self.counts, strict=True)]


def _resample(raw, n, length):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    nodes = np.column_stack([np.interp(np.linspace(0, arc[-1], n + 1), arc, raw[:, k]) for k in range(3)])
    edges = np.diff(nodes, axis=0)
    edges *= length / n / np.linalg.norm(edges, axis=1)[:, None]
    return np.vstack((nodes[0], nodes[0] + np.cumsum(edges, axis=0)))


def _folded_curve(config, rng, shape, minimum_bights, *, diagnostics=None):
    """Sample open, nonintersecting bights before their physical deposition.

    A curvature-limited persistent walk makes folds instead of nested turns.
    A monotone loading height separates projected crossings; it is discarded by
    gravity, not by flattening or teleportation. Check the actual discrete cells.
    """
    c = config.data["cable"]
    n, length = c["segments"], c["length_m"]
    fold_length = min(float(rng.uniform(*shape["fold_length_range_m"])), length / max(1.4, minimum_bights))
    cycles = length / fold_length
    mask = np.abs(np.arange(n)[:, None] - np.arange(n)[None]) > 2
    for attempt in range(shape["max_shape_attempts"]):
        # A persistent walk steers toward changing interior waypoints. Bounded
        # curvature avoids the sharp cusps and stored energy of random splines.
        reach = fold_length / (2 * np.pi)
        slope = float(rng.uniform(*shape["loading_rise_per_m_range"]))
        h = length / n
        xy_step = h * np.sqrt(1 - slope**2)
        min_radius = max(shape["minimum_bend_radius_m"], 4 * c["radius_m"])
        max_curvature = 1 / min_radius
        heading = float(rng.uniform(-np.pi, np.pi))
        initial_heading = heading
        curvature = 0.0
        p = np.zeros((n + 1, 3))
        p[0, :2] = rng.uniform(-reach / 2, reach / 2, 2)
        goal = rng.uniform(-reach, reach, 2)
        waypoints = [goal.tolist()]
        travel = 0.0
        budget = float(rng.uniform(*shape["waypoint_max_travel_range_m"]))
        turn_scale = float(rng.uniform(*shape["turn_curvature_scale_range"]))
        controls = [{"maximum_travel_m": budget, "curvature_scale": turn_scale}]
        for k in range(n):
            # Expire a waypoint before a full orbit. A curvature-limited walker
            # otherwise circles an unreachable waypoint and recreates a coil.
            if np.linalg.norm(goal - p[k, :2]) < 0.045 or travel >= budget:
                goal = rng.uniform(-reach, reach, 2)
                waypoints.append(goal.tolist())
                travel = 0.0
                budget = float(rng.uniform(*shape["waypoint_max_travel_range_m"]))
                turn_scale = float(rng.uniform(*shape["turn_curvature_scale_range"]))
                controls.append({"maximum_travel_m": budget, "curvature_scale": turn_scale})
            delta = np.arctan2(goal[1] - p[k, 1], goal[0] - p[k, 0]) - heading
            delta = np.arctan2(np.sin(delta), np.cos(delta))
            desired = np.clip(3.0 * delta / reach, -max_curvature * turn_scale, max_curvature * turn_scale)
            curvature = 0.55 * curvature + 0.45 * desired
            heading += curvature * h
            p[k + 1] = p[k] + [xy_step * np.cos(heading), xy_step * np.sin(heading), slope * h]
            travel += h
        rise = slope * length
        planar_edges = np.diff(p[:, :2], axis=0)
        signed_bends = planar_edges[:-1, 0] * planar_edges[1:, 1] - planar_edges[:-1, 1] * planar_edges[1:, 0]
        signs = np.sign(signed_bends[np.abs(signed_bends) > 1e-7])
        reversals = int(np.count_nonzero(np.diff(signs)))

        def record_attempt(
            reason,
            *,
            attempt=attempt,
            slope=slope,
            initial_heading=initial_heading,
            points=p,
            waypoints=waypoints,
            controls=controls,
            reversals=reversals,
            **measurements,
        ):
            if diagnostics is not None:
                diagnostics.append(
                    {
                        "attempt": attempt,
                        "reason": reason,
                        "fold_length_m": fold_length,
                        "loading_slope": slope,
                        "initial_heading_rad": initial_heading,
                        "points_local_m": points.tolist(),
                        "waypoints_xy_m": copy.deepcopy(waypoints),
                        "waypoint_controls": copy.deepcopy(controls),
                        "bend_direction_reversals": reversals,
                        **measurements,
                    }
                )

        if reversals < 2:
            record_attempt("insufficient_bend_reversals")
            continue
        segments = np.stack((p[:-1], p[1:]), axis=1)
        distances = _segment_distances(segments, segments)
        clearance = float(np.min(np.where(mask, distances, np.inf))) - 2 * c["radius_m"]
        if clearance < shape["clearance_m"]:
            record_attempt("cable_clearance", minimum_surface_clearance_m=clearance)
            continue
        # Large plugs also need free space; they are never artificially exposed.
        valid = True
        for end in (0, 1):
            spec = config.connector(end)
            others = segments[3:] if end == 0 else segments[:-3]
            point = p[0 if end == 0 else -1]
            axis = (p[1] - p[0]) / h if end == 0 else (p[-2] - p[-1]) / h
            for proxy in spec["collision"]:
                if proxy["shape"] == "convex":
                    vertices = np.asarray(proxy["vertices_m"])
                else:
                    if proxy["shape"] == "box":
                        half = np.asarray(proxy["half_extents_m"])
                    else:
                        radius = proxy["radius_m"]
                        half = np.array([radius, radius, proxy["half_length_m"]])
                    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
                local = vertices + proxy.get("center_m", [0, 0, 0]) - np.asarray(spec["mount"]["position_m"])
                local = rotate(inverse(spec["mount"]["quaternion_xyzw"]), local)
                radial = np.linalg.norm(local[:, :2], axis=1).max()
                capsule = np.array([[point + axis * local[:, 2].min(), point + axis * local[:, 2].max()]])
                if len(others):
                    plug_distance = float(_segment_distances(capsule, others).min())
                    if plug_distance < radial + c["radius_m"] + shape["clearance_m"]:
                        record_attempt(
                            "connector_clearance",
                            end=end,
                            proxy_shape=proxy["shape"],
                            minimum_surface_clearance_m=plug_distance - radial - c["radius_m"],
                        )
                        valid = False
                        break
            if not valid:
                break
        if valid:
            record_attempt("accepted", minimum_surface_clearance_m=clearance)
            return p, {
                "kind": "random_spatial_bights",
                "turns": cycles,
                "turns_meaning": "nominal bight count (length / fold length), not circular winding or knot count",
                "fold_length_m": fold_length,
                "minimum_requested_bights": minimum_bights,
                "waypoints_xy_m": waypoints,
                "waypoint_controls": controls,
                "waypoint_half_extent_m": reach,
                "minimum_bend_radius_m": min_radius,
                "loading_rise_m": rise,
                "minimum_surface_clearance_m": clearance,
                "bend_direction_reversals": reversals,
                "sampling_attempt": attempt,
            }
    raise ValueError("Could not sample nonintersecting folded cable and connector clearance.")


def _coil(config, rng, center, turns, shape=None, *, diagnostics=None):
    """Nonintersecting loaded curves, released through gravity and contacts."""
    c = config.data["cable"]
    if shape:
        p, details = _folded_curve(config, rng, shape, turns, diagnostics=diagnostics)
    else:
        t = np.linspace(0, 2 * np.pi * turns, 2001)
        r = np.linspace(0.075, 0.15, len(t))
        p = _resample(np.c_[r * np.cos(t), r * np.sin(t), np.zeros(len(t))], c["segments"], c["length_m"])
        details = {"kind": "spiral", "turns": turns}
    yaw = float(rng.uniform(-np.pi, np.pi))
    p = rotate([0, 0, np.sin(yaw / 2), np.cos(yaw / 2)], p - p.mean(0))
    return p + center, yaw, details


class EpisodeRecord:
    """Experimental resolved episode; JSON contains all sampler outputs."""

    def __init__(self, data):
        self.data = copy.deepcopy(data)
        if data["schema_version"] != 1 or data["scene"] not in ("routing", "removal"):
            raise ValueError("Require a schema-1 routing/removal episode.")
        identities = [w["id"] for w in data["wires"]]
        if len(set(identities)) != len(identities) or not identities:
            raise ValueError("Cable IDs must be unique and nonempty.")
        if not set(data["task"]["target_ids"]) <= set(identities):
            raise ValueError("Unknown task target ID.")
        for wire in data["wires"]:
            config = self.config(wire)
            p = np.asarray(wire["initial_points_m"])
            if p.shape != (config.data["cable"]["segments"] + 1, 3) or not np.isfinite(p).all():
                raise ValueError("Invalid resolved loaded nodes.")
            if config.data["cable"].get("cross_section", "circular") != "circular":
                raise ValueError("The current collision/skin model supports circular sections only.")

    @staticmethod
    def config(wire):
        return CableAssetConfig(wire["config"], directory=wire["resource_directory"])

    @property
    def fingerprint(self):
        """Hash resolved inputs, excluding runtime acceptance and task results."""
        return _digest({k: v for k, v in self.data.items() if k not in ("validation", "runtime")})

    @property
    def physics_fingerprint(self):
        """Hash physical inputs; appearance/camera variants can share an initial state."""
        wires = []
        for wire in self.data["wires"]:
            config = self.config(wire)
            cable = copy.deepcopy(config.data["cable"])
            cable.pop("surface", None)
            ends = []
            for end in (0, 1):
                spec = config.connector(end)
                spec.pop("materials", None)
                ends.append(spec)
            wires.append(
                {
                    "id": wire["id"],
                    "cable": cable,
                    "ends": ends,
                    "simulation": config.data["simulation"],
                    "points": wire["initial_points_m"],
                    "twist": wire["initial_twist_rad"],
                    **({"roll": wire["initial_roll_rad"]} if wire.get("initial_roll_rad", 0.0) else {}),
                }
            )
        layout = copy.deepcopy(self.data["layout"])
        if layout:
            for key in ("alignment_material", "display", "notes", "route", "cable", "name"):
                layout.pop(key, None)
            layout["board"].pop("materials", None)
            layout["table"].pop("material", None)
            layout["table"].pop("support_material", None)
            for fixture in layout["fixtures"]:
                fixture.pop("material", None)
        return _digest(
            {
                "wires": wires,
                "layout": layout,
                "robots": self.data.get("robots"),
                **(
                    {"removal_installation": self.data["removal_installation"]}
                    if self.data.get("removal_installation")
                    else {}
                ),
                "scene": self.data["scene"],
                "placement_order": self.data.get("placement_order"),
                **(
                    {"initialization_process": self.data["initialization_process"]}
                    if self.data.get("initialization_process")
                    else {}
                ),
                "simulation": self.data["generator_config"]["simulation"],
                "table_height": self.data["generator_config"]["table_height_m"],
                "pins": [c for c in self.data["task"].get("constraints", []) if c.get("type") == "fixed_endpoint"],
                **(
                    {"collection_bin": self.data["task"]["collection_bin"]}
                    if "collection_bin" in self.data["task"]
                    else {}
                ),
            }
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))


class EpisodeGenerator:
    """Experimental product-conditioned sampling with independent RNG streams."""

    def __init__(self, config=None, *, catalog: str | Path | None = None):
        path = Path(config) if config else _ROOT / "configs/episodes/default.json"
        self.settings = load_settings(path)
        if "robots" not in self.settings:
            self.settings["robots"] = json.loads((_ROOT / "configs/episodes/default.json").read_text())["robots"]
        self.library = CableLibrary(catalog_directory(self.settings, catalog))
        self._catalog_override = catalog is not None
        if self.settings["schema_version"] == 2:
            if "catalog" not in self.settings:
                raise ValueError("Strict episode configs require an explicit catalog.")
            if catalog is not None:
                self.settings["catalog"] = str(self.library.directory.resolve())
            scenes = (self.settings["scene"],) if "scene" in self.settings else ("routing", "removal")
            for scene in scenes:
                for difficulty in self.settings["difficulty"]:
                    self.resolve_config(scene, difficulty=difficulty)

    def resolve_config(self, scene: str, *, difficulty: str = "simple") -> dict:
        """Resolve experimental episode settings without consuming random streams.

        Version 1 retains legacy overrides and reports them. Version 2 rejects
        ambiguous removal counts and incompatible plastic history. The returned
        mapping contains effective distributions, catalog selection, material
        mode and the complete flattened generator configuration. Sampled cable
        parameters and actual counts remain in the generated episode record.
        Evaluation manifests and uncalibrated difficulty controls are included
        when configured. Hardening is reported as a fixed material parameter.
        """
        return resolve_settings(self.settings, self.library, scene, difficulty)

    def _sampling_context(self, scene, seed, difficulty, sub_seeds):
        if self.settings.get("schema_version") == 2:
            self.resolve_config(scene, difficulty=difficulty)
        if scene not in ("routing", "removal") or difficulty not in self.settings["difficulty"]:
            raise ValueError("Unknown scene or difficulty.")
        if seed < 0 or set(sub_seeds or {}) - set(_STREAMS):
            raise ValueError("Require a nonnegative seed and known sub-seed names.")
        seeds = {
            key: int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "little") for key in _STREAMS
        }
        seeds.update(sub_seeds or {})
        rng = {k: np.random.default_rng(v) for k, v in seeds.items()}
        level = copy.deepcopy(self.settings["difficulty"][difficulty])
        for key, stream in (
            ("fixture_count", "fixture"),
            ("route_fixtures", "task"),
            ("wire_count", "cable"),
            ("background_wires", "cable"),
        ):
            if key + "_range" in level:
                lo, hi = level[key + "_range"]
                level[key] = int(rng[stream].integers(lo, hi + 1))
        if scene == "removal" and "wire_count" in self.settings["removal"]:
            level["wire_count"] = _sample(rng["cable"], count_distribution(self.settings, difficulty))
        if scene == "removal" and (level["wire_count"] < 3 or int(level["wire_count"]) != level["wire_count"]):
            raise ValueError("Cable removal requires at least 3 cables and an integer wire_count.")
        return seeds, rng, level

    def sample_wire_count(self, scene, seed, *, difficulty="simple", sub_seeds=None):
        """Experimental count draw without loading shapes, CAD or physics.

        Uses the same cable RNG state as :meth:`generate`. Batch quota filters
        can inspect counts without sampling unused cable geometries.
        """
        _, _, level = self._sampling_context(scene, seed, difficulty, sub_seeds)
        return 1 + level["background_wires"] if scene == "routing" else int(level["wire_count"])

    def generate(self, scene, seed, *, difficulty="simple", sub_seeds=None):
        resolved = (
            self.resolve_config(scene, difficulty=difficulty)
            if self.settings.get("schema_version") == 2 or self._catalog_override
            else None
        )
        if resolved is not None:
            resolved.pop("generator_config")
        seeds, rng, level = self._sampling_context(scene, seed, difficulty, sub_seeds)
        if level["route_fixtures"] > level["fixture_count"]:
            raise ValueError("Route fixture count exceeds installed fixtures.")
        rejection = []
        layout, task = self._layout(rng, level) if scene == "routing" else (None, {})
        count = 1 + level["background_wires"] if scene == "routing" else level["wire_count"]
        if resolved is not None:
            resolved["sampled_wire_count"] = count
        wires = []
        for i in range(count):
            for attempt in range(self.settings["max_attempts"]):
                if scene == "routing" and i == 0 and attempt and attempt % 32 == 0:
                    rejection.append(
                        {
                            "stage": "fixture",
                            "attempt": attempt,
                            "reason": "No compatible task/cable in this layout; resample related fixture layout.",
                        }
                    )
                    layout, task = self._layout(rng, level)
                wire = self._wire(rng, i, scene=scene)
                if scene == "routing" and i == 0:
                    try:
                        task.update(
                            self._route(layout, wire, np.random.default_rng(seeds["task"] + attempt // 16), level)
                        )
                        task["sampling_candidate"] = attempt // 16
                    except ValueError as exc:
                        rejection.append(
                            {
                                "stage": "cable_route",
                                "attempt": attempt,
                                "reason": str(exc),
                                "product_id": wire["product_id"],
                                "length_m": wire["config"]["cable"]["length_m"],
                                "radius_m": wire["config"]["cable"]["radius_m"],
                            }
                        )
                        continue
                break
            else:
                raise ValueError(f"No compatible cable after resampling: {rejection[-3:]}")
            config = EpisodeRecord.config(wire)
            if scene == "routing":
                bench = RoutingBench(RoutingLayout(layout))
                xy_range = self.settings["initialization"]["routing_xy_center_range_m"]
                center = [
                    float(rng["initialization"].uniform(*xy_range[0])),
                    float(rng["initialization"].uniform(*xy_range[1])),
                    bench.top + 0.13 + i * 0.13,
                ]
                turns = max(0.65, config.data["cable"]["length_m"] / 0.70)
            else:
                xy_range = self.settings["initialization"]["removal_xy_center_range_m"]
                center = [
                    float(rng["initialization"].uniform(*xy_range[0])),
                    float(rng["initialization"].uniform(*xy_range[1])),
                    self.settings["table_height_m"] + 0.10 + i * 0.13,
                ]
                turns = max(
                    float(rng["initialization"].uniform(*level["coil_turns"])), config.data["cable"]["length_m"] / 1.6
                )
            points, yaw, coil = _coil(
                config,
                rng["initialization"],
                center,
                turns,
                self.settings["initialization"].get("removal_shape") if scene == "removal" else None,
            )
            strain = _sample(rng["initialization"], self.settings["initialization"]["axial_prestrain"])
            points = points[0] + (points - points[0]) * (1 + strain)
            initial_twist = _sample(rng["initialization"], self.settings["initialization"]["twist_rad"])
            initial_roll = 0.0
            board_placement = {}
            if scene == "routing":
                # Define the release pose on the board's flat support, including
                # connector reach. The old absolute center straddled the front
                # rim after shrinking the board, loading the cable across a step.
                margin = c_radius = config.data["cable"]["radius_m"]
                for end in (0, 1):
                    plug = config.connector(end)
                    mount = np.asarray(plug["mount"]["position_m"])
                    for proxy in plug["collision"]:
                        vertices, radii = proxy_samples(proxy)
                        margin = max(margin, float((np.linalg.norm(vertices - mount, axis=1) + radii).max()))
                margin += max(0.005, c_radius)
                lower = bench.offset - bench.size / 2 + margin - points[:, :2].min(0)
                upper = bench.offset + bench.size / 2 - margin - points[:, :2].max(0)
                if np.any(lower > upper):
                    raise ValueError("Initial routing cable and connector footprint does not fit the board.")
                translation = np.clip(np.zeros(2), lower, upper)
                points[:, :2] += translation
                center[:2] = np.asarray(center[:2]) + translation
                clearance = self.settings["initialization"].get("routing_release_clearance_m", 0.002)
                if not np.isfinite(clearance) or clearance <= 0:
                    raise ValueError("routing_release_clearance_m must be finite and positive.")
                cable = config.data["cable"]
                lowest = points[:, 2].min() - max(cable["radius_m"], cable["strain_relief"]["radius_m"])
                untwisted = _loaded_frames(points, cable["radius_m"], 0.0)
                plug = config.connector(0)
                face = np.eye(3)[int(np.argmin(plug["dimensions_m"]["housing"][:2]))]
                face_in_rod = rotate(inverse(plug["mount"]["quaternion_xyzw"]), face)
                up_in_rod = rotate(inverse(untwisted[0]), [0, 0, 1])
                # Choose the overall roll so both flat housings start nearly
                # face-down. Keep the sampled relative twist unchanged.
                initial_roll = float(
                    np.arctan2(up_in_rod[1], up_in_rod[0])
                    - np.arctan2(face_in_rod[1], face_in_rod[0])
                    - initial_twist / 2
                )
                frames = _loaded_frames(points, cable["radius_m"], initial_twist, initial_roll)
                for end in (0, 1):
                    plug = config.connector(end)
                    desired = frames[0] if end == 0 else multiply(frames[-1], [0, 1, 0, 0])
                    q = multiply(desired, inverse(plug["mount"]["quaternion_xyzw"]))
                    p = points[0 if end == 0 else -1] - rotate(q, plug["mount"]["position_m"])
                    for proxy in plug["collision"]:
                        vertices, radii = proxy_samples(proxy)
                        lowest = min(lowest, float(((p + rotate(q, vertices))[:, 2] - radii).min()))
                dz = bench.top + clearance - lowest
                points[:, 2] += dz
                center[2] += dz
                board_placement = {
                    "board_xy_translation_m": translation.tolist(),
                    "board_support_margin_m": margin,
                    "release_clearance_m": clearance,
                }
            wire.update(
                initial_points_m=points.tolist(),
                initial_axial_prestrain=strain,
                initial_twist_rad=initial_twist,
                **({"initial_roll_rad": initial_roll} if scene == "routing" else {}),
                initialization={
                    "kind": "sequential_bight_drop" if scene == "removal" else "sequential_spiral_drop",
                    "endpoint_policy": "random_pose_without_straight_leaders",
                    "center_m": center,
                    "yaw_rad": yaw,
                    "coil_turns": coil["turns"],
                    "coil_shape": coil,
                    "endpoints_m": points[[0, -1]].tolist(),
                    **board_placement,
                },
            )
            wires.append(wire)
        targets = [wires[0]["id"]]
        if scene == "removal":
            n_targets = self.settings["removal"]["target_count"]
            if not 1 <= n_targets <= count:
                raise ValueError("target_count must be in [1, wire_count].")
            targets = rng["task"].choice([w["id"] for w in wires], n_targets, replace=False).tolist()
            x = _sample(rng["task"], self.settings["removal"]["collection_left_m"])
            y = _sample(rng["task"], self.settings["removal"]["collection_center_y_m"])
            z = self.settings["table_height_m"]
            task = {
                "target_ids": targets,
                "collection_bounds_m": [
                    [x, y - 0.35, z],
                    [self.settings["removal"].get("collection_right_m", 0.72), y + 0.35, z + 0.35],
                ],
                "allowed_cut_intervals_fraction": self.settings["removal"]["allowed_cut_intervals_fraction"],
                "cut_budget": level["cut_budget"],
                "allowed_fixed_remnant_m": self.settings["removal"].get("allowed_fixed_remnant_m", 0.0),
                "required_removed_fraction": 1.0,
                "collection_tolerance_m": 0.002,
                "hold_seconds": self.settings["hold_seconds"],
                "constraints": self.settings["removal"].get("constraints", []),
            }
            for constraint in task["constraints"]:
                if (
                    constraint.get("type") != "fixed_endpoint"
                    or constraint.get("cable_id") not in {w["id"] for w in wires}
                    or constraint.get("end") not in (0, 1)
                ):
                    raise ValueError(
                        "Supported optional constraint: fixed_endpoint with cable_id and end=0/1. Socket/post constraints require an authored fixture."
                    )
        else:
            task["target_ids"] = targets
        benchmark = self.settings.get("benchmark")
        if benchmark:
            task["benchmark"] = copy.deepcopy(benchmark)
            if scene == "removal" and benchmark.get("collection_bin"):
                task["collection_bin"] = {
                    **copy.deepcopy(benchmark["collection_bin"]),
                    "bounds_m": copy.deepcopy(task["collection_bounds_m"]),
                }
        placement_order = rng["initialization"].permutation(count).tolist()
        if scene == "removal" and self.settings["removal"].get("target_policy") == "last_placed":
            if self.settings["removal"]["target_count"] != 1:
                raise ValueError("last_placed reference requires exactly one target.")
            task["target_ids"] = [wires[placement_order[-1]]["id"]]
            task["target_selection"] = "last_placed_reference"
        base_height = min(w["initialization"]["center_m"][2] for w in wires)
        height_step = self.settings["initialization"].get(
            f"{scene}_placement_height_step_m", self.settings["initialization"]["placement_height_step_m"]
        )
        next_bottom = base_height
        for rank, index in enumerate(placement_order):
            wire = wires[index]
            points = np.asarray(wire["initial_points_m"])
            new_z = base_height + height_step * rank
            if scene == "removal":
                new_z = next_bottom + wire["initialization"]["center_m"][2] - points[:, 2].min()
                next_bottom += np.ptp(points[:, 2]) + height_step
            delta_z = new_z - wire["initialization"]["center_m"][2]
            points[:, 2] += delta_z
            wire["initial_points_m"] = points.tolist()
            wire["initialization"]["center_m"][2] = new_z
            wire["initialization"]["endpoints_m"] = points[[0, -1]].tolist()
            wire["initialization"]["placement_rank"] = rank
            wire["initialization"]["slack_ratio"] = float(
                1 - np.linalg.norm(points[-1] - points[0]) / wire["config"]["cable"]["length_m"]
            )
        environment = {k: _sample(rng["appearance"], spec) for k, spec in self.settings["environment"].items()}
        process = None
        if scene == "removal" and self.settings["initialization"].get("mixing"):
            spec = copy.deepcopy(self.settings["initialization"]["mixing"])
            if "minimum_mixed_pairs" in level:
                spec["minimum_mixed_pairs"] = level["minimum_mixed_pairs"]
            if "mixing_maximum_actions" in level:
                spec["maximum_actions"] = level["mixing_maximum_actions"]
            if (
                type(spec["minimum_mixed_pairs"]) is not int
                or not 0 <= spec["minimum_mixed_pairs"] <= count * (count - 1) // 2
            ):
                raise ValueError("minimum_mixed_pairs must fit the sampled cable-pair count.")
            if spec.get("control", "kinematic") not in ("kinematic", "force_limited"):
                raise ValueError("mixing.control must be kinematic or force_limited.")
            if spec.get("control") == "force_limited" and (
                spec["stiffness_n_m"] <= 0 or spec["damping_ratio"] < 0 or spec["maximum_force_n"] <= 0
            ):
                raise ValueError("Require positive mixing stiffness/force limit and nonnegative damping ratio.")
            actions = []
            for _ in range(spec["rounds"]):
                # First lift from lower layers so a later whole cable cannot
                # simply sit above every other cable at all of its crossings.
                for index in placement_order:
                    actions.append(
                        {
                            "wire_index": index,
                            "fraction": float(rng["initialization"].uniform(*spec["fraction_range"])),
                            "other_wire": int(rng["initialization"].choice([j for j in range(count) if j != index])),
                            "lift_m": float(rng["initialization"].uniform(*spec["lift_range_m"])),
                            "offset_xy_m": rng["initialization"]
                            .uniform(-spec["offset_m"], spec["offset_m"], 2)
                            .tolist(),
                        }
                    )
            limit = spec.get("maximum_actions", len(actions))
            if limit < 1:
                raise ValueError("mixing.maximum_actions must be positive.")
            if len(actions) > limit:
                selected = sorted(rng["initialization"].choice(len(actions), size=limit, replace=False).tolist())
                actions = [actions[index] for index in selected]
            process = {"kind": "physical_bight_pick_place", "actions": actions, "settings": spec}
        robots = None
        if self.settings.get("robots", {}).get("enabled", False):
            if scene == "routing":
                robots = {"kind": "routing", "arms": copy.deepcopy(layout["arms"])}
            else:
                source = _ROOT / "configs/scenes/dual_franka_tangled_cut.json"
                rig = json.loads(source.read_text())["rig"]
                dz = self.settings["table_height_m"] - 0.75
                for key in ("beam_center_m", "scissor_park_pose"):
                    rig[key][2] += dz
                rig["column_center_m"][2] += dz / 2
                rig["column_size_m"][2] += dz
                for name in ("grasp_arm", "scissor_arm"):
                    rig[name]["base_m"][2] += dz
                rig["overhead_camera"]["position_m"][2] += dz
                rig["overhead_camera"]["target_m"][2] += dz
                z = self.settings["table_height_m"]
                robots = {
                    "kind": "removal",
                    "rig": rig,
                    "table_bounds_m": [[-0.75, -0.55, z - 0.036], [0.75, 0.30, z]],
                    "source": str(source.relative_to(_ROOT)),
                }
                task["collection_bounds_m"][0][1] = max(task["collection_bounds_m"][0][1], -0.53)
                task["collection_bounds_m"][1][1] = min(task["collection_bounds_m"][1][1], 0.28)
        camera = {k: _sample(rng["camera"], spec) for k, spec in self.settings["camera"].items()}
        z = self.settings["table_height_m"]
        camera["position_m"] = [camera.pop("x_m"), camera.pop("y_m"), z + camera.pop("height_m")]
        camera["target_m"] = [0, -0.10 if scene == "routing" else 0, z]
        if scene == "routing":
            if not robots:
                camera["position_m"][2] += 1.5
            layout["table"]["material"].update(
                color=environment["table_color"], roughness=environment["table_roughness"]
            )
        if robots:
            offset = self.settings["robots"].get(
                f"{scene}_camera_offset_m", [1.25, -1.4, 0.25] if scene == "routing" else [0.45, -2.4, 0.0]
            )
            camera["position_m"] = (np.asarray(camera["position_m"]) + offset).tolist()
            camera["target_m"][2] += 0.25
        manifest = json.loads((ASSET_ROOT / "manifest.json").read_text())
        evidence = {k: manifest[k] for k in ("upstream_commit", "unit_evidence", "assembly")}
        if layout and any(f.get("asset") == "STEP-Clip" for f in layout["fixtures"]):
            replacement = (STEP_CLIP_ROOT / "manifest.json").read_bytes()
            evidence["replacement_assets"] = {"STEP-Clip": json.loads(replacement)}
            evidence["replacement_manifest_sha256"] = hashlib.sha256(replacement).hexdigest()
        if layout and any(fixture_spec(f) for f in layout["fixtures"]):
            replacement = (FIXTURE_V1_ROOT / "manifest.json").read_bytes()
            evidence["fixture_v1_manifest"] = json.loads(replacement)
            evidence["fixture_v1_manifest_sha256"] = hashlib.sha256(replacement).hexdigest()
        return EpisodeRecord(
            {
                "schema_version": 1,
                "scene": scene,
                "seed": seed,
                "sub_seeds": seeds,
                "difficulty": difficulty,
                "difficulty_parameters": level,
                "generator_config": self.settings,
                **({"resolved_config": resolved} if resolved is not None else {}),
                "wires": wires,
                "placement_order": placement_order,
                **({"initialization_process": process} if process else {}),
                "layout": layout,
                "robots": robots,
                "task": task,
                "environment": environment,
                "camera": camera,
                "asset_manifest_sha256": hashlib.sha256((ASSET_ROOT / "manifest.json").read_bytes()).hexdigest(),
                "cad_evidence": evidence,
                **(
                    {
                        "benchmark_provenance": {
                            "scene_version": benchmark["version"],
                            "resolved_settings_sha256": _digest(self.settings),
                            "source_sha256": {
                                name: hashlib.sha256((_ROOT / name).read_bytes()).hexdigest()
                                for name in (
                                    "episodes.py",
                                    "_episode_runtime.py",
                                    "_benchmark_task.py",
                                    "solvers/vbd/rod_cosserat.py",
                                    "solvers/vbd/rod_native.py",
                                )
                            },
                        }
                    }
                    if benchmark
                    else {}
                ),
                "validation": {
                    "status": "geometry_candidate",
                    "reference_execution": "not_run",
                    "task_feasibility": execution_feasibility({}),
                    "workspace_check": {"status": "not_run"},
                    "rejections": rejection,
                },
            }
        )

    def _wire(self, rng, index, *, scene):
        cfg = self.settings["cable"]
        product = _sample(rng["cable"], cfg["product"])
        base = self.library.load(product)
        c = base.data["cable"]
        diameter = _sample(rng["cable"], cfg["diameter_scale"])
        density = _sample(rng["cable"], cfg["density_scale"])
        material = _sample(rng["cable"], cfg["rigidity_scale"])
        length = c["length_m"] * _sample(rng["cable"], cfg.get(f"length_scale_{scene}", cfg["length_scale"]))
        radius = c["radius_m"] * diameter
        changes = {
            "cable.length_m": length,
            "cable.radius_m": radius,
            "cable.linear_density_kg_m": c["linear_density_kg_m"] * diameter**2 * density,
            "cable.segments": max(
                12,
                min(
                    int(np.ceil(length * self.settings["simulation"]["segments_per_m"])),
                    int(length / (2.2 * c["strain_relief"]["radius_m"] * diameter)),
                ),
            ),
            "cable.strain_relief.radius_m": c["strain_relief"]["radius_m"] * diameter,
            "cable.strain_relief.length_m": c["strain_relief"]["length_m"]
            * _sample(rng["cable"], cfg["relief_length_scale"]),
            "cable.surface.color": _sample(rng["appearance"], cfg["color"]),
            "cable.surface.roughness": _sample(rng["appearance"], cfg["roughness"]),
            "cable.surface.metallic": _sample(rng["appearance"], cfg["metallic"]),
            "cable.surface.sides": 16,
            "cable.surface.rings_per_segment": 2,
            "simulation.friction": _sample(rng["cable"], cfg["friction"]),
            "simulation.iterations": self.settings["simulation"].get(
                f"{scene}_iterations", self.settings["simulation"]["iterations"]
            ),
            "simulation.rigid_body_contact_buffer_size": 256,
        }
        if scene == "routing":
            changes["simulation.contact_matching"] = self.settings["simulation"].get(
                "routing_contact_matching", "sticky"
            )
            changes["simulation.contact_history"] = self.settings["simulation"].get("routing_contact_history", True)
            changes["simulation.contact_history_retention"] = self.settings["simulation"].get(
                "routing_contact_history_retention", 1.0
            )
        for key, value in c["section_rigidities"].items():
            power = 2 if key.startswith(("stretch", "shear")) else 4
            changes[f"cable.section_rigidities.{key}"] = (np.asarray(value) * diameter**power * material).tolist()
        damping = _sample(rng["cable"], cfg["damping_scale"])
        for key, value in c["damping_time_s"].items():
            changes[f"cable.damping_time_s.{key}"] = value * damping
        reference = self.settings["reference"]
        if reference["base_shear_stretch"] != [0, 0, 1] or cfg["cross_section"] != "circular":
            raise ValueError("Current library requires circular sections and reference strain [0,0,1].")
        curvature = [_sample(rng["cable"], reference["natural_bend_per_m"]) for _ in range(2)]
        curvature.append(_sample(rng["cable"], reference["natural_twist_per_m"]))
        changes["cable.reference.natural_curvature_per_m"] = curvature
        material_settings = self.settings.get("material_randomization", {})
        for key, value in self.settings["plasticity"].items():
            if material_settings.get("use_template_material") and key in ("yield_curvature_per_m", "hardening"):
                continue
            changes[f"cable.plasticity.{key}"] = value
        plastic_scale = 1.0
        if material_settings.get("use_template_material"):
            plastic_scale = _sample(rng["cable"], material_settings["plastic_scale"])
            for key in ("yield_curvature_per_m", "hardening"):
                changes[f"cable.plasticity.{key}"] = (np.asarray(c["plasticity"][key]) * plastic_scale).tolist()
        for end in (0, 1):
            plug = base.connector(end)
            scale = _sample(rng["cable"], cfg["plug_scale"])
            mass = plug["mass_kg"] * scale**3 * density
            # Uniform similarity acts on visuals, collision, mount and mass properties together.
            for key in ("housing", "metal"):
                changes[f"ends.{end}.dimensions_m.{key}"] = (np.asarray(plug["dimensions_m"][key]) * scale).tolist()
            changes[f"ends.{end}.dimensions_m.boot_radius"] = plug["dimensions_m"]["boot_radius"] * scale
            for key in ("com_m",):
                changes[f"ends.{end}.{key}"] = (np.asarray(plug[key]) * scale).tolist()
            changes[f"ends.{end}.mount.position_m"] = (np.asarray(plug["mount"]["position_m"]) * scale).tolist()
            collision = copy.deepcopy(plug["collision"])
            for proxy in collision:
                for key in ("center_m", "half_extents_m", "vertices_m", "radius_m", "half_length_m"):
                    if key in proxy:
                        proxy[key] = (np.asarray(proxy[key]) * scale).tolist()
            changes[f"ends.{end}.collision"] = collision
            changes[f"ends.{end}.mass_kg"] = mass
            if plug["inertia_kg_m2"] is not None:
                changes[f"ends.{end}.inertia_kg_m2"] = (np.asarray(plug["inertia_kg_m2"]) * density * scale**5).tolist()
            color = _sample(rng["appearance"], cfg["plug_color"])
            for name in ("plastic", "boot"):
                if name in plug["materials"]:
                    changes[f"ends.{end}.materials.{name}.color"] = color
        history_settings = self.settings.get("plastic_history", {})
        history = None
        if history_settings.get("enabled", False) and scene in history_settings.get("scenes", ["removal"]):
            mode = history_settings.get(
                "mode", self.settings["plasticity"]["mode"] if self.settings.get("schema_version") == 2 else "bend"
            )
            if mode not in ("bend", "bend-twist"):
                raise ValueError("Random plastic history requires bend or bend-twist mode.")
            changes["cable.plasticity.mode"] = mode
            if history_settings.get("generator") == "helical":
                if mode != "bend":
                    raise ValueError("Helical residual shapes require bend plasticity.")
                for _attempt in range(history_settings.get("max_shape_attempts", 64)):
                    template = sample_template(rng["plastic_history"], length, history_settings, _sample)
                    changes["cable.plasticity.initial_residual_shape"] = template
                    variant = self.library.variant(product, changes, variant_id=f"episode_wire_{index:03d}")
                    try:
                        residual = resolve_shape(variant, _loaded_frames)
                        break
                    except ValueError as exc:
                        reason = str(exc)
                else:
                    raise ValueError(f"Could not sample a valid helical residual shape: {reason}")
                history = {
                    "shape": "helical",
                    "generator_version": 1,
                    "sampling_attempt": _attempt,
                    "template": template,
                    "resolved": residual,
                    "basis": "Prescribed effective residual shape; new loading starts with zero accumulated plastic measure. No prior loading history is reconstructed.",
                }
            else:
                profile, history = _plastic_history(rng["plastic_history"], length, history_settings)
                changes["cable.plasticity.initial_plastic_curvature_profile"] = profile
        variant = self.library.variant(product, changes, variant_id=f"episode_wire_{index:03d}")
        return {
            "id": f"wire_{index:03d}",
            "product_id": product,
            "config": variant.data,
            "resource_directory": str(variant.directory.resolve()),
            **({"plastic_history": history} if history is not None else {}),
            "derived": {
                "jacket_mass_kg": length * variant.data["cable"]["linear_density_kg_m"],
                "section": "circular",
                **(
                    {"material_profile": product, "plastic_parameter_scale": plastic_scale} if material_settings else {}
                ),
                "surface_family": "braided" if c["surface"]["finish"] == "braided" else "PVC/TPE preset",
                "discretization": "EA/ell, GA/ell [N/m]; EI/ell, GJ/ell [N m/rad]; ell is dual cell length; damping = stiffness * time",
            },
        }

    def _layout(self, rng, level):
        for _ in range(self.settings["max_attempts"]):
            try:
                return self._sample_layout(rng, level)
            except ValueError as error:
                if str(error) not in (
                    "Fixture leaves board boundary.",
                    "Fixture installation/operation envelopes overlap.",
                ):
                    raise
        raise ValueError("No fixture layout fits the board and configured operation margins.")

    def _sample_layout(self, rng, level):
        data = RoutingLayout.load().data
        data["table"]["height_m"] = self.settings["table_height_m"]
        mount_bench = RoutingBench(RoutingLayout(data))
        if self.settings.get("robots", {}).get("enabled", False):
            source = _ROOT / "configs/routing/compact_dual_arm.json"
            arms = copy.deepcopy(json.loads(source.read_text())["arms"])
            bench = RoutingBench(RoutingLayout(data))
            clearance = self.settings["robots"].get("routing_mount_clearance_m", 0.05)
            base_y = max(arms[0]["base_xy_m"][1], float(bench.offset[1] + bench.size[1] / 2 + 0.095 + clearance))
            for spec in arms:
                delta_y = base_y - spec["base_xy_m"][1]
                spec["base_xy_m"][1] = base_y
                spec["home_tcp_above_table_m"][1] += delta_y
            data["arms"] = arms
            data["table"]["size_m"] = np.maximum(bench.table_size, [bench.table_size[0], 2 * (base_y + 0.115)]).tolist()
        fixtures = []
        sampling = self.settings["fixture_sampling"]
        authored = self.settings.get("harness", {}).get("fixtures")
        for index in range(0 if authored is not None else level["fixture_count"]):
            module = [int(index // 3), int(index % 3)]
            kind = _sample(rng["fixture"], sampling["type"])
            item = copy.deepcopy(data["fixtures"][0])
            item.pop("asset", None)
            item.pop("local_xy_m", None)
            item.update(
                id=f"F{index:02d}",
                type=kind,
                module=module,
                hole=[_sample(rng["fixture"], sampling["hole_x"]), _sample(rng["fixture"], sampling["hole_y"])],
                yaw_deg=_sample(rng["fixture"], sampling["yaw_deg"]),
            )
            item["wrap_start_deg"], item["wrap_end_deg"] = (-110, 110) if rng["fixture"].random() < 0.5 else (110, -110)
            fixtures.append(item)
        # Permute module assignment independently of the task order.
        modules = rng["fixture"].permutation(9)
        for item, module in zip(fixtures, modules, strict=False):
            item["module"] = [int(module // 3), int(module % 3)]
            replacements = {"c": "clip_Xiaolong_v1", "peg": "round_clip_v1", "base": "clip_support_v1"}
            if item["type"] in replacements:
                position = mount_bench.fixture_pose(item)[:3]
                origin = mount_bench.module_origin(item["module"])
                item.pop("hole")
                item["local_xy_m"] = (position[:2] - origin[:2]).tolist()
                item["asset"] = replacements[item["type"]]
        if authored is not None:
            fixtures = copy.deepcopy(authored)
            if len(fixtures) != level["fixture_count"]:
                raise ValueError("Authored harness fixture count differs from difficulty settings.")
            fixtures = _jitter_authored_fixtures(
                fixtures,
                rng["fixture"],
                self.settings["harness"].get("translation_range_m", 0.0),
                self.settings["harness"].get("yaw_range_deg", 0.0),
            )
        data["fixtures"] = fixtures
        data["route"]["fixture_ids"] = [f["id"] for f in fixtures]
        bench = RoutingBench(RoutingLayout(data))
        _validate_fixture_envelopes(bench, fixtures, sampling["operation_margin_m"])
        return data, {}

    def _route(self, layout, wire, rng, level):
        bench = RoutingBench(RoutingLayout(layout))
        config = EpisodeRecord.config(wire)
        c = config.data["cable"]
        fixtures = layout["fixtures"]
        # Keep installed models random, but only route through rigid channels
        # that admit this jacket and at least one plug. Elastic entry is absent.
        eligible, base_count = [], 0
        for index in rng.permutation(len(fixtures)):
            item = fixtures[int(index)]
            kind = item["type"]
            if kind in ("c", "u", "y"):
                clearance = fixture_clearance(item)
                if c["radius_m"] + 0.0003 >= clearance:
                    continue
                if kind != "y":
                    plug = min(
                        float(np.linalg.norm(config.connector(end)["dimensions_m"]["housing"][:2])) for end in (0, 1)
                    )
                    if plug + 0.0006 >= 2 * clearance:
                        continue
            if kind == "base":
                if base_count == 2:
                    continue
                base_count += 1
            eligible.append(int(index))
        order = eligible[: level["route_fixtures"]]
        authored_order = self.settings.get("harness", {}).get("routing_order")
        if authored_order is not None:
            by_id = {item["id"]: index for index, item in enumerate(fixtures)}
            if len(authored_order) != len(set(authored_order)) or set(authored_order) - by_id.keys():
                raise ValueError("Harness routing_order requires unique installed fixture IDs.")
            order = [by_id[name] for name in authored_order]
            if len(order) != level["route_fixtures"] or set(order) - set(eligible):
                raise ValueError("Authored harness route is incompatible with this cable.")
        if len(order) < level["route_fixtures"]:
            raise ValueError("Too few installed fixtures admit this cable and its plugs.")
        # F5 is an endpoint fixture. At most two selected bases become route
        # endpoints; other installed bases remain background fixtures.
        bases = [int(i) for i in order if fixtures[int(i)]["type"] == "base"]
        if len(bases) > 2:
            raise ValueError("A route can use at most two base-connector endpoints.")
        middle = [int(i) for i in order if fixtures[int(i)]["type"] != "base"]
        order = bases[:1] + middle + bases[1:]
        constraints, path = [], []
        for index in order:
            item = fixtures[int(index)]
            pose = bench.fixture_poses[item["id"]]
            kind = item["type"]
            if kind == "peg":
                stem, height = fixture_wrap(item)
                r = max(item.get("routing_radius_m", 0.0), stem + c["radius_m"] + 0.002, 5 * c["radius_m"])
                angles = np.deg2rad(np.linspace(item["wrap_start_deg"], item["wrap_end_deg"], 40))
                local = np.c_[r * np.cos(angles), r * np.sin(angles), np.full(len(angles), height)]
                constraint = {
                    "kind": "wrap",
                    "radius_m": r,
                    "direction": int(np.sign(angles[-1] - angles[0])),
                    "minimum_sweep_rad": float(abs(angles[-1] - angles[0]) * 0.75),
                    "height_m": height,
                }
                if authored_order is not None:
                    constraint["arc_midpoint_rad"] = float((angles[0] + angles[-1]) / 2)
                    constraint["arc_midpoint_tolerance_rad"] = 0.35
                    constraint["radial_bounds_m"] = [stem + c["radius_m"] - 0.00015, r + 0.008]
            elif kind == "base":
                # The benchmark allows hovering above the terminal F5. This
                # geometric target does not assert connector insertion.
                center = [0, 0, 0.04]
                spec = fixture_spec(item)
                if spec:
                    center[2] = spec["bounds_m"][1][2] + c["radius_m"] + 0.005
                local = np.tile(center, (12, 1))
                local[:, 0] += np.linspace(-0.035, 0.035, len(local))
                constraint = {
                    "kind": "hover",
                    "center_local_m": center,
                    "tolerance_m": 0.012,
                    "entry_mode": "above_connector_without_insertion",
                }
            else:
                clearance = fixture_clearance(item)
                if c["radius_m"] + 0.0003 >= clearance:
                    raise ValueError("Jacket does not fit fixture channel.")
                center, axis = fixture_guide(item)
                local = np.tile(center, (12, 1))
                local[:, axis] += np.linspace(-0.035, 0.035, len(local))
                constraint = {
                    "kind": "passage",
                    "center_local_m": center.tolist(),
                    "axis": axis,
                    "channel_radius_m": clearance,
                    "half_span_m": 0.009,
                    "entry_mode": "open_fork" if kind == "y" else "axial_threading",
                }
                if item.get("force_aware", False):
                    constraint["force_aware"] = True
                if kind != "y":
                    # Conservative arbitrary-roll bounding circle for each plug transverse section.
                    plug_diameter = min(
                        float(np.linalg.norm(config.connector(end)["dimensions_m"]["housing"][:2])) for end in (0, 1)
                    )
                    if plug_diameter + 0.0006 >= 2 * clearance:
                        raise ValueError("Neither plug conservatively fits required axial passage.")
                    constraint["plug_bounding_diameter_m"] = plug_diameter
            world = rotate(pose[3:], local) + pose[:3]
            # A quintic transfer preserves the exit/entry tangents. Raised middle
            # controls give clearance without introducing right-angle corners.
            if path:
                a, b = path[-1], world[0]
                ta, tb = a - path[-2], world[1] - world[0]
                ta, tb = ta / np.linalg.norm(ta), tb / np.linalg.norm(tb)
                handle = min(0.12, max(0.045, np.linalg.norm(b - a) * 0.18))
                lift = np.array([0.0, 0.0, 0.10])
                controls = np.array(
                    [a, a + handle * ta, a + 2 * handle * ta + lift, b - 2 * handle * tb + lift, b - handle * tb, b]
                )
                t = np.linspace(0, 1, 100)[1:-1]
                weights = np.stack([math.comb(5, k) * (1 - t) ** (5 - k) * t**k for k in range(6)], axis=1)
                path.extend(weights @ controls)
            path.extend(world)
            constraints.append({"fixture_id": item["id"], "type": kind, "pose_m_xyzw": pose.tolist(), **constraint})
        p = np.asarray(path)
        start = p[0] - (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * 0.07
        finish = p[-1] + (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2]) * 0.07
        p = np.vstack((start, p, finish))
        u, v = p[1:-1] - p[:-2], p[2:] - p[1:-1]
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        curvature = (
            2
            * cross
            / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(u + v, axis=1), 1e-20)
        )
        minimum_bend_radius = float(1 / max(curvature.max(), 1e-20))
        required_bend_radius = 4 * c["radius_m"]
        if minimum_bend_radius < required_bend_radius:
            raise ValueError("Target violates configured four-radius minimum bend envelope.")
        required = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        if c["length_m"] < 1.08 * required:
            raise ValueError(f"Insufficient length: need {1.08 * required:.3f} m.")
        # Segment-sample the entire witness against every fixture's signed CAD distance.
        dense = []
        for a, b in pairwise(p):
            dense.extend(np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / 0.002)))))
        for label, name, pose, _, _ in bench.visuals:
            if label.startswith(("M", "alignment/")):
                continue
            local = rotate(inverse(pose[3:]), np.asarray(dense) - pose[:3])
            if float(mesh_clearance(name, local).min()) < c["radius_m"] + 0.00015:
                raise ValueError("Target witness intersects a fixture.")
        vectors = np.diff(p, axis=0)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        turning = float(np.arccos(np.clip(np.sum(vectors[1:] * vectors[:-1], axis=1), -1, 1)).sum())
        return {
            "constraints": constraints,
            "target_polyline_m": p.tolist(),
            "required_path_length_m": required,
            "start_region_m": [start.tolist(), 0.08],
            "goal_region_m": [finish.tolist(), 0.06],
            "hold_seconds": self.settings["hold_seconds"],
            "hold_max_speed_m_s": 0.08,
            "modules_crossed": len({tuple(fixtures[int(i)]["module"]) for i in order}),
            "total_turning_rad": turning,
            "bend_check": {
                "minimum_path_radius_m": minimum_bend_radius,
                "required_minimum_radius_m": required_bend_radius,
                "maximum_elastic_bending_moment_Nm": float(
                    max(c["section_rigidities"].get("bend_axes_Nm2", [c["section_rigidities"]["bend_Nm2"]]))
                    / minimum_bend_radius
                ),
                "basis": "Discrete circumcircle curvature; four jacket radii is an uncalibrated simulation feasibility envelope, not manufacturer bend rating.",
            },
            "start_end": 0,
            "finish_end": 1,
        }
