# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Describe episode sampling, initialization and execution with explicit denominators."""

import copy
import math
from collections import Counter

import numpy as np


def execution_feasibility(validation):
    """Treat a successful execution as evidence, and policy failure as inconclusive."""
    execution = validation.get("reference_execution", "not_run")
    return {
        "status": "verified_feasible" if execution == "passed" else "unknown",
        "execution_status": execution,
        "basis": "A successful reference execution is a witness. A failed or unrun policy does not establish infeasibility.",
    }


def _measurement_json(value):
    """Keep nonfinite diagnostic values as missing measurements in saved failures."""
    if isinstance(value, dict):
        return {k: _measurement_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_measurement_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def initialization_attempt(record, attempt, *, passed, reused=False, error=None, candidate_id=None):
    """Capture one attempt before resampling overwrites its validation metadata."""
    validation = record.data["validation"]
    return copy.deepcopy(
        {
            "scene": record.data["scene"],
            "difficulty": record.data["difficulty"],
            "seed": record.data["seed"],
            "candidate_id": candidate_id,
            "evaluation_split": record.data.get("resolved_config", {})
            .get("evaluation", {})
            .get("split", "unspecified"),
            "initialization_sub_seed": record.data["sub_seeds"]["initialization"],
            "attempt": attempt,
            "passed": passed,
            "source": "snapshot_replay" if reused else "simulation",
            "diagnostics": _measurement_json(validation.get("initialization", {})),
            "penetration_limit_m": record.data["generator_config"]["simulation"]["max_penetration_m"],
            "rejection_reasons": validation.get("rejection_reasons", []) or ([error] if error else []),
        }
    )


def episode_observation(record):
    """Extract measurements without equating geometry acceptance with physics validity."""
    data, validation = record.data, record.data["validation"]
    evaluation = copy.deepcopy(data.get("resolved_config", {}).get("evaluation", {"status": "not_configured"}))
    if evaluation.get("status") == "configured":
        allowed = evaluation["manifest"]["splits"][evaluation["split"]]
        evaluation["sampled_membership_passed"] = all(w["product_id"] in allowed for w in data["wires"])
    return {
        "physics_initialized": validation.get("status") == "physics_initialized",
        "physics_fingerprint": record.physics_fingerprint,
        "initialization_diagnostics": copy.deepcopy(validation.get("initialization", {})),
        "workspace_check": copy.deepcopy(validation.get("workspace_check", {"status": "not_run"})),
        "task_feasibility": execution_feasibility(validation),
        "evaluation": evaluation,
        "sampled_wire_count": len(data["wires"]),
        "task_variant": data["task"].get("benchmark", {}).get("variant", "legacy_unspecified"),
        "material_profiles": [
            {
                "cable_id": wire["id"],
                "profile": wire["product_id"],
                "length_m": wire["config"]["cable"]["length_m"],
                "radius_m": wire["config"]["cable"]["radius_m"],
                "linear_density_kg_m": wire["config"]["cable"]["linear_density_kg_m"],
                "rigidities": wire["config"]["cable"]["section_rigidities"],
                "plasticity_mode": wire["config"]["cable"]["plasticity"]["mode"],
                "yield_curvature_per_m": wire["config"]["cable"]["plasticity"]["yield_curvature_per_m"],
                "hardening": wire["config"]["cable"]["plasticity"]["hardening"],
                "friction": wire["config"]["simulation"]["friction"],
            }
            for wire in data["wires"]
        ],
        "sampled_products": dict(Counter(w["product_id"] for w in data["wires"])),
        "residual_templates": [
            copy.deepcopy(w["plastic_history"]["resolved"]["diagnostics"])
            for w in data["wires"]
            if w.get("plastic_history", {}).get("shape") == "helical"
        ],
    }


def _rate(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _distribution(values):
    values = [v for v in values if _finite(v)]
    return {
        "measured": len(values),
        "minimum": min(values) if values else None,
        "median": float(np.median(values)) if values else None,
        "p95": float(np.quantile(values, 0.95)) if values else None,
        "maximum": max(values) if values else None,
    }


def summarize_randomization(rows, attempts, plans):
    """Summarize every attempted candidate, retaining missing measurements as null.

    Penetration rates concern final states of initialization attempts, not the
    transient maximum during drops or mixing. Replays are counted separately
    from new simulations and never inflate initialization pass-rate denominators.
    """
    groups = []
    keys = {(p["scene"], p["difficulty"], p.get("evaluation", {}).get("split", "unspecified")) for p in plans}
    for scene, difficulty, split in sorted(keys):
        candidates = [
            r
            for r in rows
            if (r["scene"], r["difficulty"], r.get("evaluation", {}).get("split", "unspecified"))
            == (scene, difficulty, split)
        ]
        all_trials = [
            a
            for a in attempts
            if (a["scene"], a["difficulty"], a.get("evaluation_split", "unspecified")) == (scene, difficulty, split)
        ]
        trials = [a for a in all_trials if a["source"] == "simulation"]
        first_by_candidate = {}
        for attempt in sorted(trials, key=lambda a: a["attempt"]):
            first_by_candidate.setdefault(attempt.get("candidate_id") or attempt["seed"], attempt)
        first = list(first_by_candidate.values())
        simulated = {a.get("candidate_id") or a["seed"] for a in trials}
        passed = {a.get("candidate_id") or a["seed"] for a in trials if a["passed"]}
        measured = [a for a in trials if _finite(a["diagnostics"].get("max_penetration_m"))]
        exceeded = sum(a["diagnostics"]["max_penetration_m"] > a["penetration_limit_m"] for a in measured)
        positive = sum(a["diagnostics"]["max_penetration_m"] > 0 for a in measured)
        accepted = [r for r in candidates if r.get("accepted") and r.get("physics_initialized")]
        physical = [r for r in candidates if r.get("physics_initialized")]
        screened = [
            r for r in physical if r.get("workspace_check", {}).get("status") in ("passed_screen", "failed_screen")
        ]
        executions = [
            r for r in physical if r.get("task_feasibility", {}).get("execution_status") in ("passed", "failed")
        ]
        reasons = Counter(reason.split("=")[0] for a in trials if not a["passed"] for reason in a["rejection_reasons"])
        groups.append(
            {
                "scene": scene,
                "difficulty": difficulty,
                "evaluation_split": split,
                "candidates_attempted": len(candidates),
                "sampling_rejected": sum(r["status"] == "sampling_rejected" for r in candidates),
                "geometry_candidates": sum(r["status"] == "geometry_candidate" for r in candidates),
                "physics_initialized": sum(bool(r.get("physics_initialized")) for r in candidates),
                "accepted_physical_episodes": len(accepted),
                "initialization_attempts": len(trials),
                "snapshot_replays": sum(a["source"] == "snapshot_replay" for a in all_trials),
                "first_initialization_pass_rate": _rate(sum(a["passed"] for a in first), len(first)),
                "eventual_initialization_pass_rate": _rate(len(passed), len(simulated)),
                "initialization_attempt_pass_rate": _rate(sum(a["passed"] for a in trials), len(trials)),
                "penetration_positive_rate": _rate(positive, len(measured)),
                "penetration_above_limit_rate": _rate(exceeded, len(measured)),
                "attempts_without_penetration_measurement": len(trials) - len(measured),
                "initialization_penetration_m": _distribution(
                    a["diagnostics"].get("max_penetration_m") for a in trials
                ),
                "accepted_penetration_m": _distribution(
                    r["initialization_diagnostics"].get("max_penetration_m") for r in accepted
                ),
                "rejection_reasons": dict(reasons),
                "workspace_screen_pass_rate": _rate(
                    sum(r["workspace_check"]["status"] == "passed_screen" for r in screened), len(screened)
                ),
                "workspace_screen_coverage": _rate(len(screened), len(physical)),
                "execution_success_rate": _rate(
                    sum(r["task_feasibility"]["execution_status"] == "passed" for r in executions), len(executions)
                ),
                "execution_coverage": _rate(len(executions), len(physical)),
                "verified_feasible_episodes": sum(
                    r.get("task_feasibility", {}).get("status") == "verified_feasible" for r in physical
                ),
                "wire_counts": _distribution(r.get("sampled_wire_count") for r in candidates),
                "mixed_order_pairs": _distribution(
                    r.get("initialization_diagnostics", {}).get("mixed_order_pairs") for r in accepted
                ),
                "residual_shapes": {
                    "sampled_templates": sum(len(r.get("residual_templates", [])) for r in candidates),
                    "valid_templates": sum(
                        shape.get("residual_shape_valid") is True
                        for r in candidates
                        for shape in r.get("residual_templates", [])
                    ),
                    "template_clearance_m": _distribution(
                        shape.get("minimum_surface_clearance_m")
                        for r in candidates
                        for shape in r.get("residual_templates", [])
                    ),
                    "measured": sum(
                        len(r.get("initialization_diagnostics", {}).get("residual_shapes", [])) for r in physical
                    ),
                    "settling_curvature_change_per_m": _distribution(
                        shape.get("rms_plastic_curvature_change_per_m")
                        for r in physical
                        for shape in r.get("initialization_diagnostics", {}).get("residual_shapes", [])
                    ),
                },
            }
        )
    split_rows = [r for r in rows if r.get("evaluation", {}).get("status") == "configured"]
    train = {r.get("physics_fingerprint") for r in split_rows if r["evaluation"]["split"] == "train"}
    held_out = {r.get("physics_fingerprint") for r in split_rows if r["evaluation"]["split"] == "held_out"}
    products = {
        name: {p for r in split_rows if r["evaluation"]["split"] == name for p in r.get("sampled_products", {})}
        for name in ("train", "held_out")
    }
    product_overlap = sorted(products["train"] & products["held_out"])
    duplicates = sorted((train & held_out) - {None})
    membership_failures = sum(r["evaluation"].get("sampled_membership_passed") is False for r in split_rows)
    manifests = {r["evaluation"]["manifest_sha256"] for r in split_rows}
    violated = bool(product_overlap or duplicates or membership_failures or len(manifests) > 1)
    return {
        "schema_version": 1,
        "scope": "Final initialization states; unmeasured rates are null. Workspace screening and task execution are separate.",
        "penetration_protocol": {
            "objects": "All cable-cell self pairs excluding adjacent/next-adjacent cells, cross-cable cell pairs, and detected rigid contacts (including plugs, fixtures, robots and support).",
            "measurement": "Maximum geometric overlap [m] at the end of each initialization attempt; not a transient maximum.",
            "failure_threshold": "Per-attempt simulation.max_penetration_m (default 0.002 m). Positive contact compression below the threshold is not an invalid sample.",
            "denominator": "Simulation initialization attempts with a finite max_penetration_m measurement; rejected attempts included, snapshot replays excluded. Missing measurements are reported separately.",
        },
        "groups": groups,
        "held_out": {
            "configured_candidates": len(split_rows),
            "membership_measured": sum("sampled_membership_passed" in r["evaluation"] for r in split_rows),
            "membership_failures": membership_failures,
            "train_candidates": sum(r["evaluation"]["split"] == "train" for r in split_rows),
            "held_out_candidates": sum(r["evaluation"]["split"] == "held_out" for r in split_rows),
            "cross_split_physics_duplicates": duplicates,
            "cross_split_products": product_overlap,
            "manifest_protocol_count": len(manifests),
            "manifests": [p["evaluation"] for p in plans if p.get("evaluation", {}).get("status") == "configured"],
            "status": "violations_detected" if violated else ("not_configured" if not split_rows else "configured"),
        },
    }
