# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run, measure and visualize the dynamic cube-edge penetration benchmark.

uv run --no-sync --with matplotlib python scripts/validate_cable_cube_edge.py \
    --device cuda:0 --output ../runs/cube_edge/default.json

Then increase loading with --levels 0.002 0.005 0.01 0.02 0.04 0.08 0.16.
Loading levels are additional displacement per clamp, after slow seating.
"""

import csv
import json
import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim.examples.cable._cube_edge_geometry import segment_box_minimum_host
from cable_sim.examples.cable.example_cable_cube_edge import COLUMNS, Example, create_example
from newton.viewer import ViewerNull


def capsule_axes(poses, lengths):
    """Return the actual capsule-axis endpoints, without joining body centers [m]."""
    centers, q = poses[2:, :3], poses[2:, 3:]
    axes = np.column_stack(
        (
            2 * (q[:, 0] * q[:, 2] + q[:, 1] * q[:, 3]),
            2 * (q[:, 1] * q[:, 2] - q[:, 0] * q[:, 3]),
            1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2),
        )
    )
    return np.stack((centers - 0.5 * lengths[:, None] * axes, centers + 0.5 * lengths[:, None] * axes), axis=1)


def analyze(path):
    report = json.loads(path.read_text())
    archive = np.load(path.with_suffix(".npz"))
    rows = archive["measurements"]
    settings = report["settings"]
    radius, tolerance = settings["radius"], settings["soft_tolerance"]

    def event(mask):
        indices = np.flatnonzero(mask)
        if not len(indices):
            return None
        index = int(indices[0])
        row = rows[index]
        return {
            "step": index + 1,
            "time_s": row[0],
            "phase": report["phase_labels"][int(row[19])],
            "command_from_initial_m": row[1],
            "loading_displacement_per_clamp_m": row[1] - settings["preload"],
            "actual_displacement_A_m": row[2],
            "actual_displacement_B_m": row[3],
            "tension_A_N": row[4],
            "tension_B_N": row[5],
            "reaction_A_N": row[6],
            "reaction_B_N": row[7],
            "max_penetration_m": row[8],
            "capsule_penetration_m": row[9],
            "max_joint_gap_m": row[11],
            "coupling_force_residual_N": row[12],
            "coupling_torque_residual_Nm": row[13],
            "witness_xyz_m": row[14:17].tolist(),
        }

    report["first_soft_tolerance_exceedance"] = event(rows[:, 8] > tolerance)
    mask = rows[:, 8] > tolerance
    width = max(1, math.ceil(settings.get("persistence_time", 0.02) / settings["dt"]))
    run_length = np.zeros(len(rows), dtype=np.int64)
    for i, value in enumerate(mask):
        if value:
            run_length[i] = (run_length[i - 1] if i else 0) + 1
    report["first_persistent_excessive_indentation"] = event(run_length >= width)
    report["first_centerline_entry"] = event(rows[:, 8] > 1.01 * radius)
    report["first_capsule_centerline_entry"] = event(rows[:, 10] < -0.01 * radius)
    report["first_clear_penetration"] = event(rows[:, 8] >= settings["failure_depth"])
    report["first_capsule_clear_penetration"] = event(rows[:, 9] >= settings["failure_depth"])
    report["first_full_cross_section_inside"] = event(rows[:, 8] >= 2 * radius)
    report["first_capsule_cross_section_inside"] = event(rows[:, 10] <= -radius)
    report["first_abrupt_penetration_increase"] = event(np.r_[False, np.diff(rows[:, 8]) > 0.5 * radius])
    report["first_joint_separation"] = event(rows[:, 11] >= 2 * radius)
    force_reference = rows[:, 6:8].max(axis=1)
    if report.get("clamp_type") == "dual_franka_friction":
        grasp = archive["grasp_measurements"]
        gripped = rows[:, 19] >= 1
        report["max_material_drift_A_B_m"] = grasp[gripped, :2].max(axis=0).tolist()
        report["minimum_loaded_finger_forces_N"] = grasp[gripped, 2:6].min(axis=0).tolist()
        report["first_grasp_contact_loss"] = event(gripped & (grasp[:, 2:6].min(axis=1) < 0.1))
        report["first_grasp_slip"] = event(gripped & (grasp[:, :2].max(axis=1) > 0.5 * settings["grip_tail"]))
        report["grip_chord_always_crosses_cube"] = bool(np.all(grasp[:, 8] < 0))
        # The residual is the worst individual finger wrench. Opposed normal
        # forces cancel in the net arm tension, so compare like with like.
        force_reference = grasp[:, 2:6].max(axis=1)
        report["coupling_warning_force_reference"] = "maximum individual finger contact force"
    coupling_warning = rows[:, 12] > np.maximum(0.1, 0.02 * force_reference)
    monitored = np.ones(len(rows), dtype=bool)
    if report.get("clamp_type") == "dual_franka_friction":
        # Closing contact is a separate transient. Monitor every step after
        # grasp closure, including low-speed seating; retain the startup event.
        monitored = rows[:, 19] >= 1
        report["first_startup_coupling_warning"] = event(coupling_warning & ~monitored)
        report["max_loaded_coupling_force_residual_N"] = float(rows[monitored, 12].max())
    report["first_coupling_warning"] = event(coupling_warning & monitored)
    report["first_departure_from_middle_of_edge"] = event(rows[:, 17] > settings["side"] / 4)
    report["endpoint_chord_always_crosses_cube"] = bool(np.all(rows[:, 18] < 0))
    report["finite"] = bool(np.isfinite(rows).all())
    report["max_capsule_penetration_m"] = float(rows[:, 9].max())
    report["max_joint_gap_m"] = float(rows[:, 11].max())
    report["max_coupling_force_residual_N"] = float(rows[:, 12].max())
    report["max_coupling_torque_residual_Nm"] = float(rows[:, 13].max())
    report["max_reaction_A_N"] = float(rows[:, 6].max())
    report["max_reaction_B_N"] = float(rows[:, 7].max())
    report["soft_contact_tolerance_m"] = tolerance
    report["clear_penetration_depth_m"] = settings["failure_depth"]
    report["audit"] = (
        "Analytic minimum sharp-box SDF along every capsule axis and every joint-gap bridge, each physical step; g=SDF-radius. No temporal swept CCD."
    )
    seat = report["phase_labels"].index("seat_hold")
    seat_rows = rows[rows[:, 19].astype(int) == seat]
    tail = seat_rows[-max(1, int(0.1 / settings["dt"])) :]
    report["seated_contact_fraction"] = float(np.mean(tail[:, 10] <= radius + tolerance)) if len(tail) else 0.0
    report["seating_tension_A_B_N"] = tail[-1, 4:6].tolist() if len(tail) else None
    report["levels_summary"] = []
    for i, label in enumerate(report["phase_labels"]):
        if not label.startswith("hold_"):
            continue
        selected = rows[(rows[:, 19] >= i - 1) & (rows[:, 19] <= i)]
        held = rows[rows[:, 19].astype(int) == i]
        if not len(selected):
            continue
        tail = held[-max(1, len(held) // 2) :] if len(held) else selected[-1:]
        report["levels_summary"].append(
            {
                "level_m": float(label.removeprefix("hold_").removesuffix("m")),
                "max_penetration_m": float(selected[:, 8].max()),
                "max_capsule_penetration_m": float(selected[:, 9].max()),
                "peak_reactions_A_B_N": selected[:, 6:8].max(axis=0).tolist(),
                "actual_displacements_A_B_m": selected[-1, 2:4].tolist(),
                "hold_penetration_peak_to_peak_m": float(np.ptp(tail[:, 8])),
                "hold_penetration_std_m": float(np.std(tail[:, 8])),
                "hold_reaction_std_A_B_N": np.std(tail[:, 6:8], axis=0).tolist(),
            }
        )
    failure = report["first_clear_penetration"]
    if failure is not None:
        failure["location"] = (
            "capsule_axis" if failure["capsule_penetration_m"] >= settings["failure_depth"] else "joint_gap_bridge"
        )
        point = np.array(failure["witness_xyz_m"])
        q = np.abs(point - 0.5 * (archive["lower"] + archive["upper"])) - 0.5 * (archive["upper"] - archive["lower"])
        exact = np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0)
        failure["float64_surface_penetration_at_witness_m"] = float(max(0, radius - exact))
    captured = failure if "first_failure_step" in archive else report["first_capsule_clear_penetration"]
    if captured is not None and len(archive["first_failure_poses"]):
        axes = capsule_axes(archive["first_failure_poses"], archive["lengths"])
        exact = min(segment_box_minimum_host(a, b, archive["lower"], archive["upper"])[0] for a, b in axes)
        captured["float64_rechecked_capsule_penetration_m"] = float(max(0, radius - exact))
        captured["capsule_detector_recheck_error_m"] = abs(captured["capsule_penetration_m"] - max(0, radius - exact))
        pose = archive["first_failure_poses"]
        connectors = [(pose[0, :3], axes[0, 0]), (axes[-1, 1], pose[1, :3])]
        connectors.extend((left[1], right[0]) for left, right in pairwise(axes))
        entire = min(
            exact, *(segment_box_minimum_host(a, b, archive["lower"], archive["upper"])[0] for a, b in connectors)
        )
        captured["float64_rechecked_entire_path_penetration_m"] = float(max(0, radius - entire))
        captured["entire_path_detector_recheck_error_m"] = abs(captured["max_penetration_m"] - max(0, radius - entire))
    report["contact_status"] = (
        "clear_geometric_penetration"
        if failure is not None
        else "excessive_indentation"
        if report["first_persistent_excessive_indentation"]
        else "within_soft_contact_tolerance"
    )
    report["contact_passed"] = report["contact_status"] == "within_soft_contact_tolerance"
    reference_step = failure["step"] if failure else len(rows) + 1
    confounds = [
        key
        for key in (
            "first_joint_separation",
            "first_coupling_warning",
            "first_departure_from_middle_of_edge",
            "first_grasp_contact_loss",
            "first_grasp_slip",
        )
        if report.get(key) is not None and report[key]["step"] <= reference_step
    ]
    report["confounds_before_first_clear_penetration"] = confounds
    for key in ("first_clear_penetration", "first_capsule_centerline_entry", "first_capsule_clear_penetration"):
        if report[key] is not None:
            report[key]["prior_validity_events"] = [
                name
                for name in (
                    "first_joint_separation",
                    "first_coupling_warning",
                    "first_departure_from_middle_of_edge",
                    "first_grasp_contact_loss",
                    "first_grasp_slip",
                )
                if report.get(name) is not None and report[name]["step"] <= report[key]["step"]
            ]
    report["centerline_definition"] = (
        "Actual capsule axes connected by straight spans across material-joint gaps; capsule-only values are separate."
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with path.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return report, archive


def plot_curves(path, report, archive):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = archive["measurements"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    t = data[:, 0]
    axes[0].plot(t, 1000 * data[:, 8], label="Entire reconstructed cable")
    axes[0].plot(t, 1000 * data[:, 9], "--", label="Physical capsules")
    axes[0].axhline(1000 * report["soft_contact_tolerance_m"], color="gray", linestyle=":", label="Allowed indentation")
    axes[0].axhline(1000 * report["clear_penetration_depth_m"], color="red", linestyle=":", label="Clear penetration")
    axes[0].set_ylabel("Penetration [mm]")
    for side, label in enumerate(("A", "B")):
        axes[1].plot(t, data[:, 4 + side], label=f"Axial reaction {label}")
        axes[2].plot(t, 1000 * data[:, 2 + side], label=f"Actual clamp {label}")
    axes[1].set_ylabel("Clamp tension [N]")
    axes[2].plot(t, 1000 * data[:, 1], "k--", label="PD target")
    axes[2].set_ylabel("Displacement [mm]")
    axes[3].plot(t, 1000 * data[:, 11], label="Maximum joint separation [mm]")
    axes[3].plot(t, data[:, 12], label="Coupling force residual [N]")
    axes[3].set_ylabel("Validity diagnostics")
    axes[3].set_xlabel("Time [s]")
    for axis in axes:
        for phase, row in zip(report["phase_labels"], report["schedule"], strict=True):
            if "hold" in phase:
                axis.axvspan(row[0], min(row[1], t[-1]), color="gray", alpha=0.08)
        if report["first_clear_penetration"]:
            axis.axvline(report["first_clear_penetration"]["time_s"], color="red", alpha=0.5)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="upper left")
    fig.savefig(path.with_name(path.stem + "_curves.png"), dpi=170)
    fig.savefig(path.with_name(path.stem + "_curves.pdf"))
    plt.close(fig)


def colored_segments(axes, radius, lower, upper):
    """Split an axis at surface-gap zeroes; color only its penetrating interval red."""
    pieces, colors = [], []

    def gap(point):
        q = np.abs(point - 0.5 * (lower + upper)) - 0.5 * (upper - lower)
        return np.linalg.norm(np.maximum(q, 0)) + min(float(q.max()), 0) - radius

    for start, end in axes:
        value, fraction = segment_box_minimum_host(start, end, lower, upper)
        if value >= radius:
            pieces.append([start, end])
            colors.append("#1767bd")
            continue
        low, high = 0.0, fraction
        if gap(start) < 0:
            left = 0.0
        else:
            for _ in range(24):
                middle = (low + high) / 2
                if gap(start + middle * (end - start)) < 0:
                    high = middle
                else:
                    low = middle
            left = high
        low, high = fraction, 1.0
        if gap(end) < 0:
            right = 1.0
        else:
            for _ in range(24):
                middle = (low + high) / 2
                if gap(start + middle * (end - start)) < 0:
                    low = middle
                else:
                    high = middle
            right = low
        for a, b, color in ((0, left, "#1767bd"), (left, right, "#d81b24"), (right, 1, "#1767bd")):
            if b > a:
                pieces.append([start + a * (end - start), start + b * (end - start)])
                colors.append(color)
    return np.asarray(pieces), colors


def animate(path, report, archive):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: PLC0415
    from PIL import Image

    poses, times, data = archive["poses"], archive["times"], archive["measurements"]
    radius, lengths, lower, upper = float(archive["radius"]), archive["lengths"], archive["lower"], archive["upper"]
    indices = np.unique(np.linspace(0, len(times) - 1, min(100, len(times))).astype(int))
    samples = [(float(times[i]), poses[i]) for i in indices]
    failure = (
        report["first_clear_penetration"]
        if "first_failure_step" in archive
        else report["first_capsule_clear_penetration"]
    )
    if failure and len(archive["first_failure_poses"]):
        samples.append((failure["time_s"], archive["first_failure_poses"]))
        samples.sort(key=lambda item: item[0])
    fig = plt.figure(figsize=(11, 5), constrained_layout=True)
    overview, detail = fig.add_subplot(121, projection="3d"), fig.add_subplot(122)
    corners = np.array(
        [[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])]
    )
    edges = [
        [corners[i], corners[j]]
        for i in range(8)
        for j in range(i + 1, 8)
        if np.count_nonzero(corners[i] != corners[j]) == 1
    ]
    overview.add_collection3d(Line3DCollection(edges, colors="#60656d", linewidths=1))
    faces = [
        [corners[i] for i in range(8) if corners[i, axis] == value]
        for axis in range(3)
        for value in (lower[axis], upper[axis])
    ]
    # Draw only the edge lines and a translucent cross-section to keep cable entry visible.
    overview.add_collection3d(Poly3DCollection([faces[2]], alpha=0.05, facecolor="gray"))
    all_points = poses[:, :, :3]
    overview.set(
        xlim=(all_points[..., 0].min() - 0.02, all_points[..., 0].max() + 0.02),
        ylim=(lower[1], upper[1]),
        zlim=(all_points[..., 2].min() - 0.02, all_points[..., 2].max() + 0.02),
        xlabel="x [m]",
        ylabel="y [m]",
        zlabel="z [m]",
        title="Dynamic clamps and cable",
    )
    overview.view_init(elev=16, azim=-65)
    overview.plot([0, 0], [lower[1], upper[1]], [0, 0], color="#d79900", linewidth=2)
    overview.scatter([0], [0], [0], color="#d79900", s=18)
    zoom = 7 * radius
    detail.add_patch(
        Rectangle(
            (0, -report["settings"]["side"]),
            report["settings"]["side"],
            report["settings"]["side"],
            facecolor="#d8dadd",
            edgecolor="#4b5058",
            linewidth=1.5,
        )
    )
    detail.set(
        xlim=(-zoom, zoom),
        ylim=(-zoom, zoom),
        xlabel="x [m]",
        ylabel="z [m]",
        aspect="equal",
        title="Edge midsection y=0; red: g < 0",
    )
    detail.grid(alpha=0.2)
    wire3d = Line3DCollection(capsule_axes(poses[0], lengths), linewidths=2.7)
    overview.add_collection3d(wire3d)
    wire2d = LineCollection([], capstyle="round")
    detail.add_collection(wire2d)
    joins3d = Line3DCollection(capsule_axes(poses[0], lengths), linewidths=1.5, linestyles="dashed")
    overview.add_collection3d(joins3d)
    joins2d = LineCollection([], linewidths=1.5, linestyles="dashed", zorder=5)
    detail.add_collection(joins2d)
    detail.text(0.02, 0.02, "Dashed: joint-gap connectors", transform=detail.transAxes, fontsize=8)
    clamps = overview.scatter([], [], [], c="#188344", s=45, marker="s")
    fig.canvas.draw()
    wire2d.set_linewidth(2 * radius * detail.bbox.height / (2 * zoom) * 72 / fig.dpi)
    frames = []
    for t, pose in samples:
        segments = capsule_axes(pose, lengths)
        pieces, colors = colored_segments(segments, radius, lower, upper)
        wire3d.set_segments(pieces)
        wire3d.set_color(colors)
        wire2d.set_segments(pieces[:, :, [0, 2]])
        wire2d.set_color(colors)
        connectors = np.concatenate(
            (
                np.array([[pose[0, :3], segments[0, 0]]]),
                np.stack((segments[:-1, 1], segments[1:, 0]), axis=1),
                np.array([[segments[-1, 1], pose[1, :3]]]),
            )
        )
        joined, join_colors = colored_segments(connectors, radius, lower, upper)
        joins3d.set_segments(joined)
        joins3d.set_color(join_colors)
        joins2d.set_segments(joined[:, :, [0, 2]])
        joins2d.set_color(join_colors)
        clamps._offsets3d = (pose[:2, 0], pose[:2, 1], pose[:2, 2])
        i = min(max(round(t / report["settings"]["dt"]) - 1, 0), len(data) - 1)
        row = data[i]
        phase = "initial" if t == 0 else report["phase_labels"][int(row[19])]
        fig.suptitle(
            f"t={t:.4f} s | {phase} | reactions={row[6]:.2f}, {row[7]:.2f} N | penetration={1000 * row[8]:.3f} mm"
        )
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    durations = [max(20, round(1000 * (samples[i + 1][0] - samples[i][0]))) for i in range(len(samples) - 1)]
    durations.append(500)
    frames[0].save(
        path.with_name(path.stem + ".gif"), save_all=True, append_images=frames[1:], duration=durations, loop=0
    )
    frames[-1].save(path.with_name(path.stem + "_final.png"))
    frames[0].crop((frames[0].width // 2, 0, frames[0].width, frames[0].height)).resize((320, 320)).save(
        path.with_name(path.stem + "_screenshot.jpg"), quality=92
    )
    plt.close(fig)


def main():
    parser = Example.create_parser()
    parser.set_defaults(viewer="null", output=Path("runs/cube_edge/default.json"))
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-visuals", action="store_true")
    parser.add_argument(
        "--persistence-time", type=float, default=0.02, help="Duration defining persistent excess indentation [s]."
    )
    args = parser.parse_args()
    if not args.analyze_only:
        with wp.ScopedDevice(args.device or wp.get_device()):
            started = time.perf_counter()
            example = create_example(ViewerNull(), args)
            previous_phase = -1
            next_progress_time = 0.0
            try:
                while example.executed_steps < example.total_steps:
                    example.step()
                    row = example.latest.numpy()
                    phase = int(row[19])
                    if phase != previous_phase or row[0] >= next_progress_time:
                        previous_phase = phase
                        next_progress_time = row[0] + 1.0
                        print(
                            f"t={row[0]:.3f}s {example.phase_labels[phase]}: depth={1000 * row[8]:.4f}mm F={row[6]:.3f},{row[7]:.3f}N",
                            flush=True,
                        )
                example.test_final()
            finally:
                report, _data = example.save_report()
                report["wall_time_s"] = time.perf_counter() - started
                report["simulation_complete"] = example.executed_steps == example.total_steps
                args.output.write_text(json.dumps(report, indent=2) + "\n")
    report, archive = analyze(args.output)
    if not args.skip_visuals:
        plot_curves(args.output, report, archive)
        animate(args.output, report, archive)
    print(
        json.dumps(
            {
                "contact_status": report["contact_status"],
                "max_penetration_m": report["max_penetration_m"],
                "first_clear_penetration": report["first_clear_penetration"],
                "confounds": report["confounds_before_first_clear_penetration"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
