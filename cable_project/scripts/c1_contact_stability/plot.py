# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Plot CSV results using an environment with matplotlib and numpy installed."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/c1-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(sys.argv[1])
    manifest = json.loads((root / "manifest.json").read_text())
    settings = "Baseline: USB-C; dt=4.17 ms, 12 segments, 12 iterations, μ=0.35, k=18 kN/m"
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.dpi": 300})

    def save(name):
        plt.tight_layout()
        for suffix in ("png", "pdf"):
            plt.savefig(root / f"{name}.{suffix}")
        plt.close()

    def history(case):
        with (root / case / "history.csv").open() as f:
            return list(csv.DictReader(f))

    _, ax = plt.subplots(figsize=(6.5, 4))
    for case, label in [("A_plane", "plane"), ("B_fixture", "fixture")]:
        rows = history(case)
        if rows:
            ax.plot(
                [float(r["time_s"]) for r in rows], [1000 * float(r["max_penetration_m"]) for r in rows], label=label
            )
    ax.set(
        xlabel="Simulation time [s]",
        ylabel="Maximum sampled penetration [mm]",
        title="Contact penetration\n" + settings,
        ylim=(0, None),
    )
    ax.legend()
    save("penetration")

    rows = history("B_fixture")
    _, ax = plt.subplots(figsize=(6.5, 4))
    if rows:
        pull = [r for r in rows if r["phase"] == "pull"]
        ax.plot([1000 * float(r["actual_displacement_m"]) for r in pull], [float(r["pull_force_x_N"]) for r in pull])
    ax.set(
        xlabel="Grasped segment displacement [mm]",
        ylabel="Applied grasp force, x [N]",
        title="Fixture pull\n" + settings,
    )
    save("force_displacement")

    results = manifest["results"]
    base = results[0]
    for key, name, xlabel, ylabel, value, scale in [
        (
            "iterations",
            "iteration_diagnostic",
            "VBD iterations per step",
            "Maximum sampled penetration [mm]",
            "max_penetration_m",
            1000,
        ),
        ("dt_s", "timestep_stability", "Time step [ms]", "Maximum sampled penetration [mm]", "max_penetration_m", 1000),
        (
            "segments",
            "resolution_runtime",
            "Cable segments [count]",
            "Mean solve + state read time [ms/step]",
            "mean_step_runtime_s",
            1000,
        ),
    ]:
        data = [base] + [r for r in results if r.get("sweep_parameter") == key]
        data = [r for r in data if r[value] is not None]
        data.sort(key=lambda r: r[key])
        _, ax = plt.subplots(figsize=(6.5, 4))
        xs = [r[key] * (1000 if key == "dt_s" else 1) for r in data]
        ax.plot(xs, [r[value] * scale for r in data], "o-")
        for x, r in zip(xs, data, strict=True):
            ax.annotate(r["status"], (x, r[value] * scale), xytext=(4, 5), textcoords="offset points", fontsize=8)
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            title=("Iteration sensitivity, not a residual" if key == "iterations" else "Controlled parameter sweep")
            + "\n"
            + settings,
        )
        save(name)

    snapshot_cases = ["A_plane", "B_fixture"] + [r["id"] for r in results if r.get("sweep_parameter") == "iterations"]
    for case in snapshot_cases:
        case_settings = next(r for r in results if r["id"] == case)
        frames = np.asarray(json.loads((root / case / "frames.json").read_text())["rod_centers_m"])
        _, ax = plt.subplots(figsize=(7, 4))
        if frames.size:
            for i in np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int):
                ax.plot(frames[i, :, 0] * 1000, frames[i, :, 2] * 1000, label=f"snapshot {i + 1}")
        ax.axhline(0, color="black", lw=1, label="ground")
        if case == "B_fixture":
            ax.fill_between([-40, 40], [0, 0], [20, 20], color="gray", alpha=0.3, label="fixture box")
        ax.set(
            xlabel="x [mm]",
            ylabel="z [mm]",
            title=f"{case} side view; iterations={case_settings['iterations']}, dt={1000 * case_settings['dt_s']:.2f} ms\n"
            f"{case_settings['segments']} segments, μ={case_settings['friction']}, k={case_settings['stiffness_N_m'] / 1000:g} kN/m",
        )
        ax.legend(fontsize=8, ncol=2)
        save(case + "_snapshots")


if __name__ == "__main__":
    main()
