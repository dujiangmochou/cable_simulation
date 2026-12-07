# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolve episode configuration without sampling or constructing physics."""

import copy
import hashlib
import json
import math
from pathlib import Path

_CONFIG_ROOT = Path(__file__).parent / "configs"


def _merge(base, patch):
    """Merge mappings, replace distributions/lists, and delete null fields."""
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and "distribution" not in value:
            previous = result.get(key, {})
            result[key] = _merge(previous if isinstance(previous, dict) else {}, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_settings(path, *, ancestors=()):
    """Load v1 unchanged or flatten a v2 profile with relative inheritance."""
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError(f"Episode config inheritance cycle at {path}.")
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] not in (1, 2)
    ):
        raise ValueError("Episode config schema_version must be 1 (legacy) or 2 (strict).")
    if data["schema_version"] == 1:
        if "extends" in data or "catalog" in data:
            raise ValueError("Config inheritance and the catalog field require schema_version=2.")
        return data
    parent = data.pop("extends", None)
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise ValueError("extends must be a nonempty config path.")
    if "catalog" in data:
        catalog = data["catalog"]
        if not isinstance(catalog, str) or not catalog:
            raise ValueError("catalog must name cable_templates or a catalog directory.")
        if catalog != "cable_templates":
            data["catalog"] = str((path.parent / catalog).resolve())
    evaluation = data.get("evaluation")
    if isinstance(evaluation, dict) and evaluation.get("manifest") is not None:
        if not isinstance(evaluation["manifest"], str) or not evaluation["manifest"]:
            raise ValueError("evaluation.manifest must be a nonempty path.")
        evaluation["manifest"] = str((path.parent / evaluation["manifest"]).resolve())
    base = load_settings(path.parent / parent, ancestors=(*ancestors, path)) if parent else {}
    return _merge(base, data)


def catalog_directory(settings, override=None):
    """Resolve built-in names or an explicitly supplied directory."""
    name = override if override is not None else settings.get("catalog", "cable_templates")
    if not isinstance(name, str | Path) or not str(name):
        raise ValueError("Require a nonempty catalog directory or built-in catalog name.")
    return _CONFIG_ROOT / str(name) if str(name) == "cable_templates" else Path(name).resolve()


def _count_spec(spec):
    """Validate a removal count distribution with an integer lower bound of three."""
    if not isinstance(spec, dict):
        raise ValueError("removal.wire_count must be an explicit count distribution.")
    kind = spec.get("distribution")
    if kind == "by_difficulty":
        values = spec.get("values", {})
        if not isinstance(values, dict) or set(values) != {"simple", "medium", "complex"}:
            raise ValueError("by_difficulty counts must define simple, medium and complex.")
        if {"range", "value", "mean", "standard_deviation", "batch_bands"}.intersection(spec):
            raise ValueError("by_difficulty counts cannot include unused flat distribution fields.")
        for item in values.values():
            if not isinstance(item, dict) or item.get("distribution") == "by_difficulty":
                raise ValueError("by_difficulty entries must be ordinary count distributions.")
            _count_spec(item)
        return
    if kind == "constant":
        bounds = [spec.get("value")] * 2
    elif kind in ("uniform_integer", "truncated_normal_integer"):
        bounds = spec.get("range", [])
    else:
        raise ValueError("removal.wire_count requires constant, uniform_integer, or truncated_normal_integer.")
    unused = {"range", "mean", "standard_deviation", "batch_bands"} if kind == "constant" else {"value"}
    if kind == "uniform_integer":
        unused.update(("mean", "standard_deviation", "batch_bands"))
    if unused.intersection(spec):
        raise ValueError(f"removal.wire_count contains fields unused by {kind}: {sorted(unused.intersection(spec))}")
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or any(type(v) is not int for v in bounds)
        or not 3 <= bounds[0] <= bounds[1]
    ):
        raise ValueError("removal.wire_count requires integer bounds and at least 3 cables.")
    if kind == "truncated_normal_integer":
        mean, std = spec.get("mean"), spec.get("standard_deviation")
        if (
            type(mean) not in (int, float)
            or type(std) not in (int, float)
            or not math.isfinite(mean)
            or not math.isfinite(std)
            or std <= 0
        ):
            raise ValueError("Truncated count distribution requires finite mean and positive standard_deviation.")


def count_distribution(settings, difficulty):
    """Select the effective removal count distribution without consuming RNG."""
    spec = settings.get("removal", {}).get("wire_count")
    if spec is not None and spec.get("distribution") == "by_difficulty":
        _count_spec(spec)
        return spec["values"][difficulty]
    return spec


def evaluation_split(settings, library, ids):
    """Validate disjoint authored product splits and retain their exact manifest."""
    spec = settings.get("evaluation")
    if spec is None:
        return {"status": "not_configured"}
    if not isinstance(spec, dict) or spec.get("split") not in ("train", "held_out"):
        raise ValueError("evaluation.split must be train or held_out.")
    if not isinstance(spec.get("manifest"), str) or not spec["manifest"]:
        raise ValueError("evaluation.manifest must be a nonempty path.")
    path = Path(spec["manifest"])
    manifest = json.loads(path.read_text())
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("axis") != "product_id"
    ):
        raise ValueError("Evaluation manifest requires schema_version=1 and axis=product_id.")
    splits = manifest.get("splits", {})
    if set(splits) != {"train", "held_out"}:
        raise ValueError("Evaluation manifest must define train and held_out products.")
    for name, entries in splits.items():
        if (
            not isinstance(entries, list)
            or not entries
            or any(not isinstance(v, str) for v in entries)
            or len(set(entries)) != len(entries)
            or set(entries) - set(library.names)
        ):
            raise ValueError(f"Invalid evaluation product list: {name}.")
    if set(splits["train"]) & set(splits["held_out"]):
        raise ValueError("Train and held_out product IDs overlap.")
    if set(ids) - set(splits[spec["split"]]):
        raise ValueError("cable.product contains IDs outside the selected evaluation split.")
    return {
        "status": "configured",
        "split": spec["split"],
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "manifest": manifest,
        "scope": "Disjoint product IDs; parameter ranges and layouts may overlap. Task success is evaluated separately.",
    }


def resolve_settings(settings, library, scene, difficulty):
    """Describe effective settings and reject conflicting v2 authoring."""
    version = settings.get("schema_version", 1)
    strict = version == 2
    if scene not in ("routing", "removal") or difficulty not in settings["difficulty"]:
        raise ValueError("Unknown scene or difficulty.")
    if strict and settings.get("scene", scene) != scene:
        raise ValueError(f"This config is for scene={settings['scene']!r}, not {scene!r}.")
    if strict and catalog_directory(settings).resolve() != library.directory.resolve():
        raise ValueError("catalog changed after construction; create a new EpisodeGenerator for the selected catalog.")
    product = settings["cable"]["product"]
    if product.get("distribution") == "choice":
        ids = product.get("values", [])
    elif product.get("distribution") == "constant":
        ids = [product.get("value")]
    else:
        raise ValueError("cable.product requires choice or constant asset IDs.")
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("cable.product must explicitly select at least one asset ID.")
    unknown = sorted(set(ids) - set(library.names))
    if unknown:
        raise ValueError(f"Unknown cable.product IDs in catalog {library.directory}: {unknown}")
    if strict and len(set(ids)) != len(ids):
        raise ValueError("Duplicate cable.product IDs are not allowed in strict configs.")
    evaluation = evaluation_split(settings, library, ids)

    level = settings["difficulty"][difficulty]
    benchmark = settings.get("benchmark")
    if benchmark is not None:
        if not isinstance(benchmark, dict) or benchmark.get("version") != 1:
            raise ValueError("benchmark requires version=1.")
        expected = "Harness-Core" if scene == "routing" else "Removal-Core"
        if benchmark.get("variant") != expected:
            raise ValueError(f"benchmark.variant must be {expected} for scene={scene}.")
        for key in (
            "control_hz",
            "timeout_s",
            "hold_max_speed_m_s",
            "separation_clearance_m",
            "regrasp_min_distance_m",
            "clip_force_limit_N",
            "release_opening_m",
        ):
            value = benchmark.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"benchmark.{key} must be positive and finite.")
        if not 0 < benchmark.get("clip_min_load_N", 0) < benchmark["clip_force_limit_N"]:
            raise ValueError("Require 0 < clip_min_load_N < clip_force_limit_N.")
        if scene == "removal" and level["cut_budget"] != 0:
            raise ValueError("Removal-Core prohibits cutting.")
        bin_spec = benchmark.get("collection_bin")
        if bin_spec:
            for key in ("wall_m", "wall_height_m"):
                value = bin_spec.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"collection_bin.{key} must be positive and finite.")
    count = settings.get("removal", {}).get("wire_count") if scene == "removal" else None
    if strict and scene == "removal":
        _count_spec(count)
        for name, item in settings["difficulty"].items():
            if "wire_count" in item or "wire_count_range" in item:
                raise ValueError(
                    f"Conflicting count sources: difficulty.{name}.wire_count and removal.wire_count; "
                    "strict configs use removal.wire_count only."
                )
    if count is not None:
        count_source = "removal.wire_count"
        effective_count = count_distribution(settings, difficulty)
    elif scene == "removal":
        count_source = f"difficulty.{difficulty}"
        effective_count = (
            {"distribution": "uniform_integer", "range": level["wire_count_range"]}
            if "wire_count_range" in level
            else {"distribution": "constant", "value": level["wire_count"]}
        )
    else:
        count_source = f"1 + difficulty.{difficulty}.background_wires"
        effective_count = (
            {"distribution": "uniform_integer", "range": [v + 1 for v in level["background_wires_range"]]}
            if "background_wires_range" in level
            else {"distribution": "constant", "value": 1 + level["background_wires"]}
        )

    plasticity = settings["plasticity"]
    base_mode = plasticity["mode"]
    history = settings.get("plastic_history", {})
    if strict:
        if not isinstance(history, dict) or type(history.get("enabled", False)) is not bool:
            raise ValueError("plastic_history.enabled must be a JSON boolean.")
        scenes = history.get("scenes", ["removal"])
        if not isinstance(scenes, list) or any(s not in ("routing", "removal") for s in scenes):
            raise ValueError("plastic_history.scenes must be a list of routing/removal scene names.")
    history_enabled = history.get("enabled", False) and scene in history.get("scenes", ["removal"])
    if history.get("generator", "legacy") not in ("legacy", "helical"):
        raise ValueError("plastic_history.generator must be legacy or helical.")
    if history_enabled and history.get("generator") == "helical":
        if base_mode != "bend" or history.get("mode", base_mode) != "bend":
            raise ValueError("Helical residual shapes require explicit bend plasticity.")
        for key in ("natural_bend_per_m", "natural_twist_per_m"):
            spec = settings["reference"][key]
            if spec.get("distribution") != "constant" or spec.get("value") != 0:
                raise ValueError("Helical residual shapes require a straight untwisted natural reference.")
        if any(plasticity.get("initial_plastic_curvature_per_m", [0, 0, 0])) or any(
            plasticity.get(key) is not None for key in ("initial_plastic_curvature_profile", "initial_residual_shape")
        ):
            raise ValueError("Helical sampling cannot combine multiple initial plastic sources.")
        if type(history.get("max_shape_attempts", 64)) is not int or history.get("max_shape_attempts", 64) < 1:
            raise ValueError("Helical max_shape_attempts must be a positive integer.")
    history_mode = history.get("mode", base_mode if strict else "bend")
    mode = history_mode if history_enabled else base_mode
    if strict:
        if base_mode not in ("off", "bend", "bend-twist"):
            raise ValueError("plasticity.mode must be off, bend, or bend-twist.")
        if history_enabled and (base_mode == "off" or history_mode != base_mode):
            raise ValueError(
                "plastic_history conflicts with plasticity.mode; enable the same explicit plasticity mode."
            )
        initial = plasticity.get("initial_plastic_curvature_per_m", [0, 0, 0])
        profile_spec = plasticity.get("initial_plastic_curvature_profile")
        if profile_spec is not None and not isinstance(profile_spec, dict):
            raise ValueError("initial_plastic_curvature_profile must be an object.")
        profile = (profile_spec or {}).get("curvature_per_m", [])
        if not isinstance(profile, list) or any(
            not isinstance(row, list)
            or len(row) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
            for row in [initial, *profile]
        ):
            raise ValueError("Initial plastic curvature requires finite three-component material vectors [1/m].")
        if base_mode == "off" and (any(initial) or any(any(row) for row in profile)):
            raise ValueError("Nonzero initial plastic history conflicts with plasticity.mode=off.")
        if base_mode == "bend" and any(row[2] for row in [initial, *profile]):
            raise ValueError("Initial plastic twist requires plasticity.mode=bend-twist.")
    simulation = settings["simulation"]
    overrides = []
    if not strict and history_enabled and mode != base_mode:
        overrides.append(f"plastic_history.mode overrides plasticity.mode: {base_mode} -> {mode}")
    if not strict and count is not None and ("wire_count" in level or "wire_count_range" in level):
        overrides.append("removal.wire_count overrides difficulty wire_count")
    return copy.deepcopy(
        {
            "config_schema_version": version,
            "scene": scene,
            "difficulty": difficulty,
            "catalog": {
                "directory": str(library.directory.resolve()),
                "manifest_sha256": hashlib.sha256((library.directory / "catalog.json").read_bytes()).hexdigest(),
                "allowed_ids": ids,
            },
            "wire_count": {"source": count_source, "distribution": effective_count},
            "evaluation": evaluation,
            "difficulty_validation": {
                "status": "uncalibrated",
                "basis": "Authored count, fixture and mixing settings; no monotonic execution-difficulty claim.",
                "minimum_mixed_pairs": level.get(
                    "minimum_mixed_pairs",
                    settings.get("initialization", {}).get("mixing", {}).get("minimum_mixed_pairs"),
                )
                if scene == "removal"
                else None,
            },
            "plasticity": {
                "mode": mode,
                "base_mode": base_mode,
                "initial_history_enabled": history_enabled,
                "hardening": "per_template"
                if settings.get("material_randomization", {}).get("use_template_material")
                else plasticity.get("hardening"),
                "hardening_randomized": bool(settings.get("material_randomization", {}).get("use_template_material")),
                "yield_curvature_per_m": "per_template"
                if settings.get("material_randomization", {}).get("use_template_material")
                else plasticity.get("yield_curvature_per_m"),
                **(
                    {"coupled_parameter_scale": settings["material_randomization"]["plastic_scale"]}
                    if settings.get("material_randomization", {}).get("use_template_material")
                    else {}
                ),
            },
            "simulation": {
                "iterations": simulation.get(f"{scene}_iterations", simulation["iterations"]),
                "substeps": simulation["substeps"],
            },
            "compatibility_overrides": overrides,
            "generator_config": settings,
        }
    )
