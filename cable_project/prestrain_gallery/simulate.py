# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Simulate the gallery using existing cable reference and residual-shape paths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._residual_shape import resolve_shape, sample_template
from cable_sim.cable_library import CableLibrary, _loaded_frames
from cable_sim.data_cable import CableAsset
from cable_sim.episodes import EpisodeGenerator, _sample
from scripts.validate_residual_shapes import _pull_and_damp, _shape_error, make_config

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def planar_points(kind, cfg):
    """Sample constant-length cells; angles define the prescribed rest tangents."""
    n, length = cfg["segments"], cfg["length_m"]
    u = (np.arange(n) + 0.5) / n
    if kind == "P1":
        angle = np.zeros(n)
    elif kind == "P2":
        angle = 2 * np.pi * cfg["circle_turns"] * u
    elif kind == "P3":
        angle = cfg["s_bend_angle_rad"] * np.cos(2 * np.pi * u)
    else:
        angle = cfg["zigzag_angle_rad"] * np.where((np.arange(n) // (n // 4)) % 2 == 0, 1, -1)
    edges = length / n * np.column_stack((np.cos(angle), np.sin(angle), np.zeros(n)))
    return np.vstack((np.zeros(3), np.cumsum(edges, axis=0)))


def specimen(cfg, case):
    library = CableLibrary(ROOT / "src/cable_sim/configs/products")
    config = library.load(cfg["product"])
    config.data["cable"].update(length_m=cfg["length_m"], segments=cfg["segments"])
    config.data["simulation"]["iterations"] = cfg["iterations"]
    if case in ("P5", "P5_base"):
        generator = EpisodeGenerator(ROOT / "src/cable_sim/configs/episodes/removal_helical_train.json")

        class Args:
            length = cfg["length_m"]
            radius = cfg["helix_radius_m"]
            pitch = cfg["helix_pitch_m"]
            iterations = cfg["iterations"]
            seed = cfg["seed"]

        config = make_config(generator, Args, cfg["segments"], 0)
        spec = config.data["cable"]["plasticity"]["initial_residual_shape"]
        controls = cfg["helix_radius_controls"]
        # Use the existing sample_template to obtain a valid open-uniform knot vector.
        settings = generator.settings["plastic_history"].copy()
        settings["local_variation"] = dict(settings["local_variation"])
        settings["local_variation"]["control_spacing_m"] = {
            "distribution": "constant",
            "value": cfg["length_m"] / (len(controls) - 3),
        }
        template = sample_template(np.random.default_rng(cfg["seed"]), cfg["length_m"], settings, _sample)
        spec["variation"].update(template["variation"])
        spec["variation"].update(
            radius_ratio=cfg["helix_radius_ratio"] if case == "P5" else 0,
            pitch_ratio=0,
            axis_ratio=0,
            radius_controls=controls,
            pitch_controls=[0] * len(controls),
            axis_controls=[[0, 0] for _ in controls],
        )
        resolved = resolve_shape(config, _loaded_frames)
        rest = np.asarray(resolved["points_m"])
        u = np.linspace(0, 1, cfg["segments"] + 1)
        initial = rest.copy()
        initial[:, 2] += cfg["initial_offset_m"] * np.sin(np.pi * u)
        asset = library.create(config, initial_points=initial, gravity=0, ground=False, device="cpu", use_graph=True)
        return asset, rest, initial, spec
    rest = planar_points(case, cfg)
    u = np.linspace(0, 1, cfg["segments"] + 1)
    initial = rest.copy()
    initial[:, 2] += cfg["initial_offset_m"] * np.sin(np.pi * u)
    asset = CableAsset(config, rest, ground=False, gravity=0, device="cpu", use_graph=True)
    library.initialize(asset, initial)
    return asset, rest, initial, {"reference_nodes_m": rest.tolist()}


def run(case, cfg, *, make_specimen=specimen, output=HERE):
    asset, rest, initial, parameters = make_specimen(cfg, case)
    # Segment centers avoid choosing one of two generally noncoincident joint anchors.
    reference = (rest[:-1] + rest[1:]) / 2
    initial_plastic = asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints].copy()
    times, centers, poses_history, speeds, shifts = [], [], [], [], []
    previous = None
    consecutive = 0
    stable = False
    for step in range(cfg["maximum_steps"] + 1):
        if step % cfg["sample_every_steps"] == 0 or step == cfg["maximum_steps"]:
            poses = asset.state.body_q.numpy()
            velocity = asset.state.body_qd.numpy()
            current = poses[asset.rod_bodies, :3].copy()
            linear = float(np.linalg.norm(velocity[:, :3], axis=1).max())
            angular = float(np.linalg.norm(velocity[:, 3:], axis=1).max())
            shift = float(np.linalg.norm(current - previous, axis=1).max()) if previous is not None else 0.0
            if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
                raise RuntimeError(f"{case}: nonfinite state at step {step}")
            times.append(step * cfg["dt_s"])
            centers.append(current)
            poses_history.append(poses.copy())
            speeds.append([linear, angular])
            shifts.append(shift)
            if (
                step >= cfg["minimum_steps"]
                and linear < cfg["stationarity_max_linear_speed_m_s"]
                and angular < cfg["stationarity_max_angular_speed_rad_s"]
                and shift < cfg["stationarity_max_center_displacement_m"]
            ):
                consecutive += 1
            else:
                consecutive = 0
            previous = current
            if consecutive >= cfg["stationarity_consecutive_samples"]:
                stable = True
                break
        if step == cfg["maximum_steps"]:
            break
        asset.state.clear_forces()
        wp.launch(
            _pull_and_damp,
            asset.model.body_count,
            inputs=[
                asset.state.body_q,
                asset.state.body_qd,
                asset.model.body_mass,
                asset.model.body_inertia,
                asset.plug_bodies[0],
                asset.plug_bodies[1],
                wp.vec3(0),
                0.0,
                cfg["ambient_drag_rate_per_s"],
                0.0,
            ],
            outputs=[asset.state.body_f],
            device=asset.model.device,
        )
        asset.step(cfg["dt_s"])
    asset.solver.check_cosserat_status()
    plastic = asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints]
    np.savez_compressed(
        output / f"{case}.npz",
        time_s=times,
        centerline_m=centers,
        body_q=poses_history,
        reference_centers_m=reference,
        rest_nodes_m=rest,
        initial_nodes_m=initial,
        speed=speeds,
        sample_displacement_m=shifts,
        initial_plastic_angles_rad=initial_plastic,
        final_plastic_angles_rad=plastic,
    )
    record = {
        "case": case,
        "length_m": cfg["length_m"],
        "segments": cfg["segments"],
        "steps": step,
        "time_s": times[-1],
        "stationary": stable,
        "finite": True,
        "max_linear_speed_m_s": speeds[-1][0],
        "max_angular_speed_rad_s": speeds[-1][1],
        "max_sample_displacement_m": shifts[-1],
        "aligned_rms_m": _shape_error(centers[-1], reference),
        "plastic_angle_change_max_rad": float(np.linalg.norm(plastic - initial_plastic, axis=1).max()),
        "parameters": parameters,
        "asset_config": asset.config.data,
        "resource_directory": str(asset.config.directory),
    }
    (output / f"{case}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(case, "steps", step, "stationary", stable, "speed", speeds[-1], "rms", record["aligned_rms_m"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["P1", "P2", "P3", "P4", "P5_base", "P5"])
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    wp.config.log_level = wp.LOG_WARNING
    for case in args.cases:
        run(case, cfg)
    files = [HERE / f"{case}.json" for case in ("P1", "P2", "P3", "P4", "P5_base", "P5")]
    if all(p.exists() for p in files):
        rows = [json.loads(p.read_text()) for p in files]
        keys = [
            "case",
            "length_m",
            "segments",
            "steps",
            "time_s",
            "stationary",
            "finite",
            "max_linear_speed_m_s",
            "max_angular_speed_rad_s",
            "max_sample_displacement_m",
            "aligned_rms_m",
            "plastic_angle_change_max_rad",
            "parameters_json",
            "centerline_file",
        ]
        with (HERE / "diagnostics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                row["parameters_json"] = json.dumps(row["parameters"], separators=(",", ":"))
                row["centerline_file"] = row["case"] + ".npz"
                writer.writerow({k: row[k] for k in keys})


if __name__ == "__main__":
    main()
