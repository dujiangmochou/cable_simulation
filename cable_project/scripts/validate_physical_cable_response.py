# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Isolate gravity, elastic response and contact friction with negative controls.

These are controlled solver tests, not claimed robot manipulation outcomes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim.cable_library import CableLibrary


def advance(asset, seconds, dt=1 / 2400):
    for _ in range(round(seconds / dt)):
        asset.state.clear_forces()
        asset.step(dt)
    asset.solver.check_cosserat_status()


def com(asset):
    masses = asset.model.body_mass.numpy()
    positions = asset.state.body_q.numpy()[:, :3]
    return np.sum(masses[:, None] * positions, axis=0) / masses.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("../runs/ten_cable_cut/physical_validation.json"))
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    library = CableLibrary()
    config = library.load("usb_cc_60w_pvc_1m_white")
    n = config.data["cable"]["segments"]
    h = config.data["cable"]["length_m"] / n
    radius = 0.11
    angle = np.arange(n + 1) * 2 * np.arcsin(h * np.sqrt(0.99) / (2 * radius))
    curved = np.c_[radius * np.cos(angle), radius * np.sin(angle), 1.0 + 0.1 * h * np.arange(n + 1)]
    rows = []
    for gravity in (0.0, -9.81):
        asset = library.create(config, initial_points=curved, gravity=gravity, device=args.device, use_graph=True)
        before = com(asset)
        initial = asset.state.body_q.numpy()[:, :3].copy()
        advance(asset, 0.3)
        after = com(asset)
        final = asset.state.body_q.numpy()[:, :3]
        deformation = np.linalg.norm((final - after) - (initial - before), axis=1).mean()
        rows.append(
            {
                "case": "gravity",
                "gravity_m_s2": gravity,
                "com_displacement_m": (after - before).tolist(),
                "mean_shape_change_m": float(deformation),
                "finite": bool(np.isfinite(final).all()),
            }
        )
    for friction in (0.0, 0.65):
        points = np.c_[np.linspace(-0.5, 0.5, n + 1), np.zeros(n + 1), np.full(n + 1, 0.03)]
        asset = library.create(config, initial_points=points, device=args.device, use_graph=True)
        asset.model.shape_material_mu.fill_(friction)
        advance(asset, 0.4)
        velocities = asset.state.body_qd.numpy()
        velocities[:, :3] = [0.15, 0, 0]
        for state in (asset.state, asset.output):
            state.body_qd.assign(velocities)
        before = com(asset)
        advance(asset, 0.25)
        mass = asset.model.body_mass.numpy()
        speed = float(np.sum(mass * asset.state.body_qd.numpy()[:, 0]) / mass.sum())
        rows.append(
            {
                "case": "friction",
                "mu": friction,
                "com_travel_x_m": float(com(asset)[0] - before[0]),
                "final_com_speed_x_m_s": speed,
            }
        )
    checks = {
        "gravity_moves_com_down": rows[1]["com_displacement_m"][2] < -0.35,
        "zero_gravity_control_stays": abs(rows[0]["com_displacement_m"][2]) < 0.005,
        "elastic_shape_response": rows[0]["mean_shape_change_m"] > 0.001,
        "friction_reduces_sliding": abs(rows[3]["final_com_speed_x_m_s"]) < 0.3 * abs(rows[2]["final_com_speed_x_m_s"]),
    }
    result = {"mode": "Controlled physical solver validation, not an animation.", "rows": rows, "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
