# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read and apply the existing Z-harness radial contact parameters unchanged."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cable_sim.examples.cable._routing_contact import fixture_stiffness_for_resolution


def load_profile(path):
    """Return source configuration and its identity; never infer a new modulus."""
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    return config, hashlib.sha256(raw).hexdigest()


def apply_profile(asset, config, fixture_shapes):
    """Match the shared scene's jacket and Y resolution mixing [N/m]."""
    stiffness = asset.model.shape_material_ke.numpy().copy()
    jacket = config["rod_contact_stiffness_N_m"]
    stiffness[asset.rod_shapes] = jacket
    reference = config["y_contact_resolution"]
    fixture, pair = fixture_stiffness_for_resolution(
        jacket,
        reference["reference_pair_stiffness_N_m"],
        float(np.mean(asset.lengths)),
        reference["reference_segment_length_m"],
    )
    stiffness[fixture_shapes] = fixture
    asset.model.shape_material_ke.assign(stiffness)
    return {
        "jacket_stiffness_N_m": jacket,
        "fixture_coefficient_N_m": fixture,
        "jacket_fixture_pair_stiffness_N_m": pair,
        "mean_segment_length_m": float(np.mean(asset.lengths)),
        "core": config["cable_contact_core"],
        "reference": reference,
    }
