# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolve an existing helical B-spline history for a Z-Harness scene."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from cable_sim._harness_randomization import apply_material_sample
from cable_sim._residual_shape import resolve_shape, sample_template
from cable_sim.cable_library import _loaded_frames
from cable_sim.data_cable import CableAssetConfig
from cable_sim.episodes import EpisodeGenerator, _sample

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "src/cable_sim/configs/routing/z_harness.json"
DEFAULT_PROFILE = ROOT / "src/cable_sim/configs/episodes/removal_helical.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Existing helical history settings JSON.")
    parser.add_argument("--seed", type=int, required=True, help="Independent nonnegative residual-shape seed.")
    parser.add_argument("--segments", type=int, default=192, help="Z rod count used for template validation.")
    parser.add_argument("--output", type=Path, required=True, help="New resolved Z scene JSON.")
    args = parser.parse_args()
    if args.seed < 0 or args.segments < 4:
        parser.error("Require a nonnegative seed and at least four segments.")
    attempts_path = args.output.with_suffix(args.output.suffix + ".attempts.jsonl")
    if args.output.exists() or attempts_path.exists():
        parser.error("Output or attempts file already exists; choose a new path.")
    scene = json.loads(args.scene.read_text())
    profile = EpisodeGenerator(args.profile).settings
    settings = profile["plastic_history"]
    if settings.get("generator") != "helical":
        parser.error("The profile must specify the existing helical history generator.")
    if scene.get("initialization", {}).get("kind") != "random_spatial_bights":
        parser.error("This command requires the existing random spatial bights Z initialization.")
    if "cable_intrinsic" in scene:
        parser.error("The input already contains cable_intrinsic; preserve it and use a new input scene.")
    cable = CableAssetConfig.load()
    if "cable_material_sample" in scene:
        apply_material_sample(cable, scene["cable_material_sample"])
    c = cable.data["cable"]
    plastic = c.setdefault("plasticity", {})
    reference = c.get("reference", {})
    if (
        np.any(reference.get("natural_curvature_per_m", [0, 0, 0]))
        or reference.get("rest_shear_stretch", [0, 0, 1]) != [0, 0, 1]
        or reference.get("default_initialization", "straight") != "straight"
        or np.any(plastic.get("initial_plastic_curvature_per_m", [0, 0, 0]))
        or plastic.get("initial_plastic_curvature_profile") is not None
        or plastic.get("initial_residual_shape") is not None
    ):
        parser.error("Helical history requires a straight reference without other initial plastic sources.")
    c.update(length_m=scene["initialization"]["length_m"], segments=args.segments)
    plastic["mode"] = "bend"
    for name in ("yield_curvature_per_m", "hardening", "initial_plastic_curvature_per_m"):
        if name not in plastic and name in profile["plasticity"]:
            plastic[name] = copy.deepcopy(profile["plasticity"][name])
    cable.validate()
    rng = np.random.default_rng(args.seed)
    limit = settings.get("max_shape_attempts", 64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accepted = None
    with attempts_path.open("x") as log:
        for attempt in range(limit):
            template = None
            try:
                template = sample_template(rng, c["length_m"], settings, _sample)
                plastic["initial_residual_shape"] = template
                cable.validate()
                resolved = resolve_shape(cable, _loaded_frames)
                record = {
                    "attempt": attempt,
                    "status": "accepted",
                    "template": template,
                    "diagnostics": resolved["diagnostics"],
                }
                accepted = template
            except ValueError as error:
                record = {"attempt": attempt, "status": "rejected", "reason": str(error), "template": template}
            except Exception as error:
                log.write(
                    json.dumps(
                        {"attempt": attempt, "status": "error", "reason": str(error), "template": template},
                        allow_nan=False,
                    )
                    + "\n"
                )
                log.flush()
                raise
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if accepted is not None:
                break
    if accepted is None:
        raise SystemExit(f"No valid residual template in {limit} attempts; attempts saved to {attempts_path}")
    scene["cable_intrinsic"] = {
        "plasticity": {
            name: copy.deepcopy(plastic[name])
            for name in (
                "mode",
                "yield_curvature_per_m",
                "hardening",
                "initial_plastic_curvature_per_m",
                "initial_residual_shape",
            )
            if name in plastic
        }
    }
    scene["cable_reference_mode"] = "independent"
    scene["prestrain_sampling"] = {
        "seed": args.seed,
        "generator": "cable_sim._residual_shape.sample_template",
        "profile": str(args.profile),
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "resolved_history_settings": copy.deepcopy(settings),
        "resolved_plasticity_defaults": copy.deepcopy(profile["plasticity"]),
        "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "residual_shape_source_sha256": hashlib.sha256(
            (ROOT / "src/cable_sim/_residual_shape.py").read_bytes()
        ).hexdigest(),
        "distribution_source_sha256": hashlib.sha256((ROOT / "src/cable_sim/episodes.py").read_bytes()).hexdigest(),
        "segments_validated": args.segments,
        "attempts": attempt + 1,
        "attempts_file": str(attempts_path),
        "basis": settings.get("basis"),
    }
    with args.output.open("x") as stream:
        json.dump(scene, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"scene": str(args.output), "attempts": str(attempts_path), "accepted_attempt": attempt}))


if __name__ == "__main__":
    main()
