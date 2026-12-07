# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure live routing drift and force/release response without changing physics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import newton
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import EpisodeGenerator, EpisodeRecord


def _digest(array):
    return hashlib.sha256(array.numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--idle-seconds", type=float, default=10)
    parser.add_argument(
        "--measure-unsettled",
        action="store_true",
        help="Measure a rejected state as a failed diagnostic, never as an accepted start.",
    )
    parser.add_argument("--output", type=Path, default=Path("../runs/routing_idle"))
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    record = EpisodeRecord.load(args.episode) if args.episode else EpisodeGenerator().generate("routing", args.seed)
    if record.data["scene"] != "routing" or args.idle_seconds <= 0:
        parser.error("Require a routing episode and positive idle duration.")
    if (
        args.initial_state
        and record.data["validation"]["status"] != "physics_initialized"
        and not args.measure_unsettled
    ):
        parser.error("An initial snapshot must come from an accepted physical initialization.")
    last_progress = -1.0

    def progress(runtime):
        nonlocal last_progress
        if runtime.time - last_progress >= 2:
            print(
                json.dumps(
                    {"initialization_time_s": runtime.time, "rest": record.data["validation"].get("routing_rest")}
                ),
                flush=True,
            )
            last_progress = runtime.time

    runtime = EpisodeRuntime(
        record, device=args.device, initialize=False, initial_state=args.initial_state, initialization_observer=progress
    )
    if args.initial_state is None:
        try:
            runtime.initialize()
        except (ValueError, RuntimeError):
            record.save(args.output / "episode.json")
            runtime.save_state(args.output, "rejected_initial")
            if not args.measure_unsettled:
                raise
    initialization_accepted = record.data["validation"]["status"] == "physics_initialized" and record.data[
        "validation"
    ].get("routing_rest", {}).get("passed", False)
    runtime.control_start_time = runtime.time
    asset = runtime.asset
    ids = np.array([body for view in runtime.views for body in view.rod_bodies + view.plug_bodies])
    monitored = {
        "reference_poses": asset.model.body_q,
        "masses": asset.model.body_mass,
        "inertia": asset.model.body_inertia,
        "body_flags": asset.model.body_flags,
        "shape_flags": asset.model.shape_flags,
        "shape_types": asset.model.shape_type,
        "joint_enabled": asset.model.joint_enabled,
        "linear_stiffness": asset.model.vbd.cosserat_linear_stiffness,
        "angular_stiffness": asset.model.vbd.cosserat_angular_stiffness,
        "contact_stiffness": asset.model.shape_material_ke,
        "contact_damping": asset.model.shape_material_kd,
        "friction": asset.model.shape_material_mu,
        "dahl_envelope": asset.model.vbd.dahl_eps_max,
        "dahl_transition": asset.model.vbd.dahl_tau,
        "gravity": asset.model.gravity,
    }
    fingerprints = {name: _digest(array) for name, array in monitored.items()}
    if np.any(asset.model.body_flags.numpy()[ids] & int(newton.BodyFlags.KINEMATIC)):
        raise AssertionError("Routing cables must remain dynamic.")
    if runtime.tool is not None or asset.tools:
        raise AssertionError("Routing must not contain scissors.")
    record.save(args.output / "episode.json")
    runtime.save_state(args.output, "initial" if initialization_accepted else "unsettled")
    samples, velocities, rows = [], [], []
    count = int(np.ceil(args.idle_seconds * 60))
    sample_dt = args.idle_seconds / count
    idle_start = runtime.time
    for index in range(count + 1):
        poses = asset.state.body_q.numpy()[ids].copy()
        samples.append(poses)
        velocity = asset.state.body_qd.numpy()[ids].copy()
        velocities.append(velocity)
        rows.append(
            {
                "time_s": runtime.time - idle_start,
                "max_displacement_m": float(np.linalg.norm(poses[:, :3] - samples[0][:, :3], axis=1).max()),
                "max_speed_m_s": float(np.linalg.norm(velocity[:, :3], axis=1).max()),
            }
        )
        if index < count:
            runtime.advance(sample_dt, detect=True, monitor=False)
    # A bounded spring applies an actual wrench to a dynamic rod; release
    # removes only that external wrench and continues the same integrator.
    s = 0.5 * runtime.views[0].config.data["cable"]["length_m"]
    point, _ = runtime.section(0, s)
    runtime.grasp(0, s, point + np.array([0, 0, 0.04]))
    runtime.advance(0.5, detect=True, monitor=False)
    raised, _ = runtime.section(0, s)
    runtime.save_state(args.output, "after_force")
    runtime.holding = None
    runtime.advance(1.0, detect=True, monitor=False)
    released, _ = runtime.section(0, s)
    runtime.save_state(args.output, "after_release")
    unchanged = {name: _digest(array) == fingerprints[name] for name, array in monitored.items()}
    report = {
        "mode": "Continuous dynamics, no sleep, freezing, velocity clamp or material redefinition",
        "initialization": record.data["validation"],
        "initialization_accepted": initialization_accepted,
        "contact_matching": asset.pipeline.contact_matching,
        "board_collision": record.data["layout"]["board"]["collision"],
        "all_cable_bodies_dynamic": True,
        "no_cutting_tools": True,
        "physical_inputs_unchanged": unchanged,
        "idle_samples": rows,
        "held_lift_m": float(raised[2] - point[2]),
        "fall_after_release_m": float(raised[2] - released[2]),
        "wall_seconds": time.monotonic() - started,
    }
    checks = {
        "initialization_accepted": initialization_accepted,
        "idle_drift_below_0_05_mm": max(row["max_displacement_m"] for row in rows) < 0.00005,
        "force_lifts_cable": report["held_lift_m"] > 0.005,
        "release_falls": report["fall_after_release_m"] > 0.002,
        "physical_inputs_unchanged": all(unchanged.values()),
    }
    report["checks"] = checks
    report["passed"] = all(checks.values())
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output / "idle.npz",
        poses=np.array(samples),
        velocities=np.array(velocities),
        body_ids=ids,
        body_mass=asset.model.body_mass.numpy()[ids],
        body_inertia=asset.model.body_inertia.numpy()[ids],
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
