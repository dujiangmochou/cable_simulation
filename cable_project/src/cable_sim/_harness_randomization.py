# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply an existing episode material sample to the stock Z cable."""

import copy

import numpy as np


def apply_material_sample(cable, sample):
    """Apply a resolved episode wire's material fields and return friction.

    The Z task retains its own length, connector geometry and endpoint modes.
    Reference and plastic-history fields use the existing cable-library path.
    """
    if not isinstance(sample, dict) or not isinstance(sample.get("config"), dict):
        raise ValueError("A resolved episode wire sample with config is required.")
    data = sample["config"]
    source = data.get("cable", {})
    plastic = source.get("plasticity", {})
    reference = source.get("reference", {})
    if not isinstance(plastic, dict) or not isinstance(reference, dict):
        raise ValueError("Cable plasticity and reference settings must be objects.")
    names = ("radius_m", "linear_density_kg_m", "section_rigidities", "damping_time_s", "strain_relief", "plasticity")
    missing = [name for name in names if name not in source]
    if missing:
        raise ValueError(f"Resolved cable material sample is missing {missing}.")
    friction = data.get("simulation", {}).get("friction")
    if isinstance(friction, bool) or not isinstance(friction, int | float) or not np.isfinite(friction) or friction < 0:
        raise ValueError("Resolved cable friction must be finite and nonnegative.")
    for name in names:
        cable.data["cable"][name] = copy.deepcopy(source[name])
    if "reference" in source:
        cable.data["cable"]["reference"] = copy.deepcopy(reference)
    return float(friction)


def apply_intrinsic_config(cable, intrinsic):
    """Apply explicit existing reference/plasticity fields to the Z cable."""
    if not isinstance(intrinsic, dict) or set(intrinsic) - {"reference", "plasticity"}:
        raise ValueError("cable_intrinsic accepts only reference and plasticity objects.")
    supported = {
        "reference": {"natural_curvature_per_m", "rest_shear_stretch", "default_initialization"},
        "plasticity": {
            "mode",
            "yield_curvature_per_m",
            "hardening",
            "initial_plastic_curvature_per_m",
            "initial_plastic_curvature_profile",
            "initial_residual_shape",
        },
    }
    for name, settings in intrinsic.items():
        if not isinstance(settings, dict):
            raise ValueError(f"cable_intrinsic.{name} must be an object.")
        unknown = set(settings) - supported[name]
        if unknown:
            raise ValueError(f"Unsupported cable_intrinsic.{name} fields: {sorted(unknown)}.")
        cable.data["cable"].setdefault(name, {}).update(copy.deepcopy(settings))


def uses_independent_reference(cable, mode):
    """Select the library reference path without silently discarding strain."""
    if mode not in ("auto", "legacy", "independent"):
        raise ValueError("cable_reference_mode must be auto, legacy or independent.")
    c = cable.data["cable"]
    reference, plastic = c.get("reference", {}), c.get("plasticity", {})
    has_history = bool(
        np.any(plastic.get("initial_plastic_curvature_per_m", [0, 0, 0]))
        or plastic.get("initial_plastic_curvature_profile") is not None
        or plastic.get("initial_residual_shape") is not None
    )
    if has_history:
        missing = {"yield_curvature_per_m", "hardening"} - plastic.keys()
        if missing:
            raise ValueError(f"Initial plastic history requires explicit material fields: {sorted(missing)}.")
    needs_reference = bool(
        np.any(reference.get("natural_curvature_per_m", [0, 0, 0]))
        or reference.get("rest_shear_stretch", [0, 0, 1]) != [0, 0, 1]
        or reference.get("default_initialization", "straight") != "straight"
        or has_history
    )
    if mode == "legacy" and needs_reference:
        raise ValueError("Legacy Z reference cannot apply intrinsic curvature or plastic history.")
    return mode == "independent" or needs_reference
