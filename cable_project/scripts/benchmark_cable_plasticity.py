# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure elastic and angular-plastic cable drops using the same forward setup.

Run ``uv run --no-sync python scripts/benchmark_cable_plasticity.py``.
Use ``--plot-only`` with matplotlib to draw existing measurements.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import warp as wp
from benchmark_cable_drop_scalability import _parser
from benchmark_cable_forward import _measure, _save

_VARIANTS = {
    "newton": ("newton", "off"),
    "elastic": ("cosserat", "off"),
    "bend": ("cosserat", "bend"),
    "bend-twist": ("cosserat", "bend-twist"),
}


def _save_comparison(report, output):
    _save(report, output)
    rows = report["measurements"]
    elastic = {(row["substeps"], row["iterations"]): row for row in rows if row["variant"] == "elastic"}
    for row in rows:
        baseline = elastic.get((row["substeps"], row["iterations"]))
        if baseline is None:
            continue
        row["wall_time_ratio_to_elastic"] = row["elapsed_median_s"] / baseline["elapsed_median_s"]
        if not row["complete_validation"] or not baseline["complete_validation"]:
            continue
        current = np.load(output / row["trajectory_file"])["poses"][-1, :, :3].astype(np.float64)
        target = np.load(output / baseline["trajectory_file"])["poses"][-1, :, :3].astype(np.float64)
        row["final_center_change_from_elastic_rmse_m"] = float(
            np.sqrt(np.mean(np.sum((current - target) ** 2, axis=1)))
        )
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    columns = (
        "variant",
        "substeps",
        "iterations",
        "per_world_realtime_factor",
        "elapsed_median_s",
        "wall_time_ratio_to_elastic",
        "freefall_com_rmse_m",
        "max_ground_penetration_m",
        "max_joint_anchor_gap_m",
        "accepted",
        "final_center_change_from_elastic_rmse_m",
    )
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"newton": "#d07022", "elastic": "#2858bf", "bend": "#239354", "bend-twist": "#a24ba1"}
    names = {
        "newton": "Newton elastic",
        "elastic": "Our elastic",
        "bend": "Our bend plastic",
        "bend-twist": "Our bend/twist plastic",
    }
    rows = report["measurements"]
    settings = sorted({(row["substeps"], row["iterations"]) for row in rows})
    lookup = {(row["variant"], row["substeps"], row["iterations"]): row for row in rows}
    variants = report["configuration"]["variants"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), layout="constrained")
    width = 0.8 / len(variants)
    for index, variant in enumerate(variants):
        selected = [lookup.get((variant, *setting)) for setting in settings]
        values = [row["elapsed_median_s"] if row else np.nan for row in selected]
        bars = axes[0].bar(
            np.arange(len(settings)) + (index - (len(variants) - 1) / 2) * width,
            values,
            width=width,
            label=names[variant],
            color=colors[variant],
        )
        for bar, row in zip(bars, selected, strict=True):
            if row is not None and not row["accepted"]:
                bar.set_hatch("///")
        row = lookup.get((variant, 20, 5))
        if row is not None and row["complete_validation"]:
            positions = np.load(output / row["trajectory_file"])["poses"][-1, :, :3]
            axes[1].plot(
                positions[:, 0], positions[:, 2], ".-", color=colors[variant], label=names[variant], markersize=3
            )
    axes[0].set_xticks(np.arange(len(settings)), [f"{s}/{i}" for s, i in settings], rotation=35)
    axes[0].set(xlabel="Substeps / iterations", ylabel="Wall time for 2 simulated seconds [s]", yscale="log")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Forward wall time · hatched bars fail numerical checks")
    axes[1].set(xlabel="x [m]", ylabel="z [m]", title="Segment centers after 2 s · 20 substeps / 5 iterations")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].grid(alpha=0.25)
    fig.suptitle("32-segment cable drop · plasticity enabled with positive yield thresholds · Dahl off")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"plasticity_comparison.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = _parser()
    parser.description = __doc__
    parser.set_defaults(output=Path("../runs/cable_plastic_forward"), world_counts=[1], repeats=3, capture_mode="frame")
    parser.add_argument("--variants", nargs="+", choices=tuple(_VARIANTS), default=list(_VARIANTS))
    parser.add_argument("--substep-counts", type=int, nargs="+", default=[2, 5, 10, 20, 40])
    parser.add_argument("--iteration-counts", type=int, nargs="+", default=[5, 16])
    args = parser.parse_args()
    output = args.output
    if args.plot_only:
        _plot(json.loads((output / "results.json").read_text()), output)
        return
    if args.world_counts != [1]:
        parser.error("This comparison uses one world; use the scalability benchmark for batching.")
    output.mkdir(parents=True, exist_ok=True)
    args.graph_mode = args.capture_mode
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("A CUDA device is required.")
    source_root = Path(__file__).resolve().parent
    sources = [
        source_root / name
        for name in (Path(__file__).name, "benchmark_cable_forward.py", "benchmark_cable_drop_scalability.py")
    ]
    report = {
        "completed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "hardware": {"gpu": device.name, "warp": wp.__version__},
        "protocol": {
            "shared": "Same 32-segment drop, all six elastic directions, original Newton contact, drag and damping.",
            "timing": "Three reset rollouts per case, synchronized CUDA graph forward timing; JIT, warmup, reset, validation and IO excluded.",
            "plasticity": "Bend thresholds [0.06,0.10] rad; optional twist threshold 0.10 rad; directional hardening [0.02,0.04,0], flow 1. Illustrative parameters.",
            "cost": "Wall time changes include changed deformation and contact work; this is an end-to-end benchmark.",
            "ground_truth": "Free-fall analytic COM motion verifies integration only; final shape differences are not accuracy scores.",
        },
        "source_hashes": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "measurements": [],
    }
    if args.resume and (output / "results.json").exists():
        previous = json.loads((output / "results.json").read_text())
        for key, value in report["configuration"].items():
            if key not in ("resume", "plot_only") and previous["configuration"].get(key) != value:
                parser.error(f"Cannot resume with changed {key}.")
        report["measurements"] = previous["measurements"]
    completed = {(row["variant"], row["substeps"], row["iterations"]) for row in report["measurements"]}
    for path in sources:
        (output / path.name).write_bytes(path.read_bytes())
    with wp.ScopedDevice(device):
        for substeps in args.substep_counts:
            for iterations in args.iteration_counts:
                for variant in args.variants:
                    if (variant, substeps, iterations) in completed:
                        continue
                    backend, args.plasticity = _VARIANTS[variant]
                    args.output = output / variant
                    args.output.mkdir(exist_ok=True)
                    row = _measure(args, backend, 1, substeps, iterations)
                    row["variant"] = variant
                    row["trajectory_file"] = str(Path(variant) / row["trajectory_file"])
                    report["measurements"].append(row)
                    _save_comparison(report, output)
    report["completed"] = True
    _save_comparison(report, output)
    print(f"Saved comparison to {output}", flush=True)


if __name__ == "__main__":
    main()
