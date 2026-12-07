# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reproducible fixture and insertion-target sampling for the stock Z task.

This samples the existing route's geometry, not a new route topology. The
envelope checks are screening only and do not prove IK or task feasibility.
"""

import copy

import numpy as np

from cable_sim.episodes import EpisodeGenerator, _jitter_authored_fixtures, _sample, _validate_fixture_envelopes
from cable_sim.routing import RoutingBench, RoutingLayout


def sample_geometry(stock, *, seed, fixture_translation_m, fixture_yaw_deg, target_translation_m):
    """Resolve independent fixture and socket XY samples from stock geometry."""
    values = (fixture_translation_m, fixture_yaw_deg, target_translation_m)
    if type(seed) is not int or seed < 0 or any(type(x) not in (int, float) for x in values):
        raise ValueError("INVALID_HARNESS_GEOMETRY_RANDOMIZATION")
    if not np.isfinite(values).all() or min(values) < 0:
        raise ValueError("INVALID_HARNESS_GEOMETRY_RANDOMIZATION")
    spec = {
        "version": 1,
        "seed": seed,
        "fixture_translation_m": fixture_translation_m,
        "fixture_yaw_deg": fixture_yaw_deg,
        "target_translation_m": target_translation_m,
    }
    generator = EpisodeGenerator()
    seeds, rng, _ = generator._sampling_context("routing", seed, "simple", None)
    layout = copy.deepcopy(stock["layout"])
    layout["fixtures"] = _jitter_authored_fixtures(layout["fixtures"], rng["fixture"], *values[:2])
    target = copy.deepcopy(stock["socket_position_m"])
    distribution = {"distribution": "uniform", "range": [-target_translation_m, target_translation_m]}
    for axis in range(2):
        target[axis] += _sample(rng["task"], distribution)
    return {
        "layout": layout,
        "socket_position_m": target,
        "harness_geometry_randomization": spec,
        "subseeds": {name: seeds[name] for name in ("fixture", "task")},
    }


def validate_geometry(scene, stock):
    """Verify the sample and screen fixtures and the target center against the board."""
    spec = scene.get("harness_geometry_randomization")
    if (
        not isinstance(spec, dict)
        or set(spec) != {"version", "seed", "fixture_translation_m", "fixture_yaw_deg", "target_translation_m"}
        or spec["version"] != 1
    ):
        raise ValueError("INVALID_HARNESS_GEOMETRY_RANDOMIZATION")
    resolved = sample_geometry(stock, **{key: spec[key] for key in spec if key != "version"})
    if any(scene.get(name) != resolved[name] for name in ("layout", "socket_position_m")):
        raise ValueError("HARNESS_GEOMETRY_SAMPLE_MISMATCH")
    bench = RoutingBench(RoutingLayout(scene["layout"]))
    _validate_fixture_envelopes(bench, scene["layout"]["fixtures"], 0.0)
    if np.any(np.abs(np.asarray(scene["socket_position_m"][:2]) - bench.offset) > bench.size / 2):
        raise ValueError("HARNESS_TARGET_CENTER_OUTSIDE_BOARD")
    return resolved["subseeds"]
