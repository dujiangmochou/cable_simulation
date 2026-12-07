# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure GPU throughput for independent, identical vertical cable drops.

Run from the repository root:
    uv run --no-sync --with matplotlib python scripts/benchmark_cable_drop_scalability.py \
        --output ../runs/cable_drop_scalability

Use --smoke-test for a short impact/replication check. Use --plot-only to redraw
saved measurements without running the simulator. Rendering, validation, reset,
kernel compilation and graph capture are outside the timed region.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._config import material_attributes
from cable_sim.examples.cable.example_cosserat_cable_drop import Example as CableDrop
from cable_sim.solvers import SolverVBD
from newton.viewer import ViewerNull


class DropBatch(CableDrop):
    """Reuse the drop example's forces, contact, capture and physical checks."""

    def _capture(self):
        if self.args.capture_mode == "substep":
            super()._capture()
            return
        with wp.ScopedCapture(device=self.model.device) as capture:
            for _ in range(self.args.substeps):
                self._substep()
            if self.args.substeps % 2:
                self.state_1.assign(self.state_0)
                self.state_0, self.state_1 = self.state_1, self.state_0
        self.graph = capture.graph

    def _build(self):
        args = self.args
        solver_type = newton.solvers.SolverVBD if args.backend == "newton" else SolverVBD
        self.radius = args.radius
        self.cable_length = args.length
        if args.length / args.segments <= 2 * args.radius:
            raise ValueError("Segments must exceed the cable diameter.")
        template = newton.ModelBuilder()
        solver_type.register_custom_attributes(template)
        template.rigid_gap = 0.006
        cfg = template.ShapeConfig(density=1000, ke=args.contact_stiffness, kd=args.contact_damping, mu=args.friction)
        template.add_ground_plane(cfg=cfg)
        points = self._cable_points(0, 0)
        length = args.length / args.segments
        joints = []
        for i in range(args.segments):
            body = template.add_link(
                xform=wp.transform(wp.vec3(0.5 * (points[i] + points[i + 1])), wp.quat_identity()),
                label=f"segment_{i}",
            )
            template.add_shape_capsule(body, radius=args.radius, half_height=length / 2, cfg=cfg)
            if i:
                joints.append(
                    template.add_joint_rod(
                        body - 1,
                        body,
                        parent_xform=wp.transform(wp.vec3(0, 0, length / 2)),
                        child_xform=wp.transform(wp.vec3(0, 0, -length / 2)),
                        stretch_stiffness=args.stretch_stiffness,
                        shear_stiffness=args.shear_stiffness,
                        bend_stiffness=args.bend_stiffness,
                        twist_stiffness=args.twist_stiffness,
                        stretch_damping=args.stretch_damping,
                        shear_damping=args.shear_damping,
                        bend_damping=args.bend_damping,
                        twist_damping=args.twist_damping,
                        custom_attributes=material_attributes(args) if args.backend == "cosserat" else {},
                    )
                )
        template.add_articulation(joints)
        builder = newton.ModelBuilder()
        solver_type.register_custom_attributes(builder)
        builder.rigid_gap = template.rigid_gap
        # Each world has its own plane and collision domain. Keeping coordinates
        # at the origin avoids changing float32 precision with batch size.
        builder.replicate(template, world_count=args.worlds)
        builder.color()
        self.model = builder.finalize()
        self.collision_pipeline = newton.CollisionPipeline(self.model, contact_matching="sticky")
        self.contacts = self.collision_pipeline.contacts()
        material_options = (
            {
                "cosserat_gradient_mode": "off",
                "cosserat_plasticity": args.plasticity,
                "cosserat_stiffness": args.cosserat_stiffness,
            }
            if args.backend == "cosserat"
            else {}
        )
        self.solver = solver_type(
            self.model,
            iterations=args.iterations,
            rigid_compliant_alm=True,
            rigid_body_contact_buffer_size=args.contact_capacity,
            rigid_contact_history=True,
            **material_options,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        velocity = np.zeros((self.model.body_count, 6), dtype=np.float32)
        velocity[:, 0] = args.lateral_speed
        self.state_0.body_qd.assign(velocity)
        self.state_1.assign(self.state_0)
        self.solver.reset(self.state_0, flags=0)
        self.solver.reset(self.state_1, flags=0)
        self.lengths = wp.full(self.model.body_count, length, dtype=float, device=self.model.device)
        self.drag_rates = wp.array([args.linear_drag, args.angular_drag], dtype=float, device=self.model.device)
        self.measurements = wp.empty((self.model.body_count, 6), dtype=float, device=self.model.device)
        if self.model.world_count != args.worlds or self.model.body_count != args.worlds * args.segments:
            raise AssertionError("Replication produced an unexpected world/body count.")
        np.testing.assert_array_equal(self.model.body_world.numpy(), np.repeat(np.arange(args.worlds), args.segments))

    def prepare(self):
        """Save release state and instantiate the example's substep graph."""
        self.initial = self.model.state()
        self.initial.assign(self.state_0)
        self.solver.reset(self.initial, flags=0)
        if self.graph is None:
            raise RuntimeError("This benchmark requires a CUDA graph.")
        wp.capture_launch(self.graph)
        self.reset_episode()

    def reset_episode(self):
        self.state_0.assign(self.initial)
        self.state_1.assign(self.initial)
        self.solver.reset(self.state_0, flags=0)
        self.solver.reset(self.state_1, flags=0)
        self.collision_pipeline.reset_contact_matching()
        self.sim_time = 0.0
        self.history.clear()

    def frame(self):
        launches = self.args.substeps if self.args.capture_mode == "substep" else 1
        for _ in range(launches):
            wp.capture_launch(self.graph)

    def check_status(self):
        """Check extension-specific status only for the Cosserat backend."""
        if self.args.backend == "cosserat":
            self.solver.check_cosserat_status()


def _scene_args(args, worlds):
    scene_args = CableDrop.create_parser().parse_args([])
    for name in (
        "segments",
        "length",
        "radius",
        "drop_height",
        "lateral_speed",
        "substeps",
        "iterations",
        "stretch_stiffness",
        "shear_stiffness",
        "bend_stiffness",
        "twist_stiffness",
        "stretch_damping",
        "shear_damping",
        "bend_damping",
        "twist_damping",
        "contact_stiffness",
        "contact_damping",
        "friction",
        "linear_drag",
        "angular_drag",
        "contact_capacity",
    ):
        setattr(scene_args, name, getattr(args, name))
    scene_args.worlds = worlds
    scene_args.backend = args.backend
    scene_args.capture_mode = args.capture_mode
    scene_args.rod_model = "der" if args.backend == "newton" else "cosserat"
    scene_args.plasticity = args.plasticity if args.backend == "cosserat" else "off"
    scene_args.stiffness = args.stiffness
    scene_args.disable_stiffness = args.disable_stiffness
    scene_args.bend_yield_angles = args.bend_yield_angles
    scene_args.twist_yield_angle = args.twist_yield_angle
    scene_args.device = args.device
    scene_args.viewer = "null"
    return scene_args


def _check_contacts(scene):
    count = int(scene.contacts.rigid_contact_count.numpy()[0])
    if count >= scene.contacts.rigid_contact_max:
        raise AssertionError("Rigid contact buffer is full or overflowed.")
    if count == 0:
        return np.empty(0, dtype=int)
    first = scene.contacts.rigid_contact_shape0.numpy()[:count]
    second = scene.contacts.rigid_contact_shape1.numpy()[:count]
    worlds = scene.model.shape_world.numpy()
    np.testing.assert_array_equal(worlds[first], worlds[second], err_msg="Cross-world collision detected.")
    body_contacts = scene.solver.body_body_contact_counts.numpy()
    if body_contacts.max() >= scene.args.contact_capacity:
        raise AssertionError("Per-body contact buffer is full or overflowed.")
    return np.unique(worlds[first])


def _validate(scene, frames, preview_worlds=16):
    """Replay outside timing and check every frame, including ground impact."""
    scene.reset_episode()
    scene._record()
    initial_height = scene.state_0.body_q.numpy()[:, 2].mean()
    touched = np.zeros(scene.args.worlds, dtype=bool)
    times, poses = [0.0], [scene.state_0.body_q.numpy()[: preview_worlds * scene.args.segments]]
    max_contacts = 0
    first_contact = None
    for frame in range(1, frames + 1):
        scene.frame()
        scene.sim_time = frame * scene.frame_dt
        scene.check_status()
        scene._record()
        contacted_worlds = _check_contacts(scene)
        if len(contacted_worlds):
            touched[contacted_worlds] = True
            first_contact = first_contact or scene.sim_time
        max_contacts = max(max_contacts, int(scene.contacts.rigid_contact_count.numpy()[0]))
        if frame % max(1, frames // 40) == 0 or frame == frames:
            times.append(scene.sim_time)
            poses.append(scene.state_0.body_q.numpy()[: preview_worlds * scene.args.segments])
    scene.test_final()
    final_pose = scene.state_0.body_q.numpy()
    final_velocity = scene.state_0.body_qd.numpy()
    if not np.isfinite(final_velocity).all():
        raise AssertionError("Nonfinite cable velocities.")
    if not touched.all():
        raise AssertionError("Every world must experience contact; increase --frames or reduce --drop-height.")
    if final_pose[:, 2].mean() >= initial_height - 0.01:
        raise AssertionError("The cable did not fall under gravity.")
    return (
        {
            "passed": True,
            "worlds_with_contact": int(touched.sum()),
            "cross_world_contacts": 0,
            "first_contact_s": first_contact,
            "max_contacts_at_frame_boundaries": max_contacts,
            "rigid_contact_capacity": scene.contacts.rigid_contact_max,
            "min_ground_clearance_m": min(row["min_ground_clearance_m"] for row in scene.history),
            "max_joint_gap_m": max(row["max_joint_gap_m"] for row in scene.history),
            "final_mean_height_m": float(final_pose[:, 2].mean()),
            "initial_mean_height_m": float(initial_height),
            "sampling": "Physics and contact checks at every frame boundary; not every substep.",
        },
        np.array(times),
        np.array(poses),
    )


def _measure(args, worlds, output):
    print(f"Building {worlds} independent worlds on {args.device}", flush=True)
    started = time.perf_counter()
    scene = DropBatch(ViewerNull(), _scene_args(args, worlds))
    scene.prepare()
    for _ in range(args.warmup_frames):
        scene.frame()
    wp.synchronize_device(scene.model.device)
    setup_s = time.perf_counter() - started
    # Every repetition starts at release and includes the same impact window.
    # Compilation/clock warmup is followed by a full physical-history reset.
    elapsed = []
    reference_final = None
    repeat_max_error = 0.0
    repeat_max_center_distance = 0.0
    final_checks = []
    for repeat in range(args.repeats):
        scene.reset_episode()
        wp.synchronize_device(scene.model.device)
        start = time.perf_counter()
        for _ in range(args.frames):
            scene.frame()
        wp.synchronize_device(scene.model.device)
        elapsed.append(time.perf_counter() - start)
        scene.sim_time = args.frames * scene.frame_dt
        scene.check_status()
        final = scene.state_0.body_q.numpy()
        if not np.isfinite(final).all():
            raise AssertionError("Nonfinite timed rollout.")
        scene._record()
        scene.test_final()
        _check_contacts(scene)
        final_checks.append(scene.history[-1].copy())
        if reference_final is None:
            reference_final = final.copy()
        else:
            error = float(np.max(np.abs(reference_final - final)))
            repeat_max_error = max(repeat_max_error, error)
            repeat_max_center_distance = max(
                repeat_max_center_distance,
                float(np.linalg.norm(reference_final[:, :3] - final[:, :3], axis=1).max()),
            )
        print(f"  repeat {repeat + 1}/{args.repeats}: {elapsed[-1]:.3f} s", flush=True)
    validation, times, poses = _validate(scene, args.frames)
    # Store a small actual-trajectory preview for each size, never fabricate scenes.
    np.savez_compressed(
        output / f"trajectory_{worlds:04d}.npz",
        times=times,
        poses=poses,
        segments=args.segments,
        radius=args.radius,
        segment_length=args.length / args.segments,
    )
    throughput = worlds * args.frames / np.array(elapsed)
    row = {
        "worlds": worlds,
        "bodies": scene.model.body_count,
        "joints": scene.model.joint_count,
        "setup_and_warmup_s": setup_s,
        "elapsed_s": elapsed,
        "throughput_env_frames_s": throughput.tolist(),
        "throughput_median": float(np.median(throughput)),
        "throughput_min": float(throughput.min()),
        "throughput_max": float(throughput.max()),
        "batch_frame_ms_median": float(np.median(elapsed) * 1000 / args.frames),
        "aggregate_simulated_seconds_per_wall_second": float(np.median(throughput) / scene.fps),
        "repeat_final_pose_max_abs_error": repeat_max_error,
        "repeat_final_center_max_distance_m": repeat_max_center_distance,
        "timed_repeat_final_checks": final_checks,
        "validation": validation,
    }
    print(f"  {worlds} worlds: {row['throughput_median']:.1f} env-frames/s; physical checks passed", flush=True)
    del scene
    gc.collect()
    return row


def _save(report, output):
    rows = report["measurements"]
    substeps = report["configuration"]["substeps"]
    report["protocol"]["cable_step_definition"] = (
        "One cable advanced by one physical substep; cable-steps/s = env-frames/s * substeps per frame."
    )
    report["protocol"]["material"] = (
        f"Cosserat stiffness groups={report['configuration'].get('stiffness', ['all'])}; "
        f"disabled={report['configuration'].get('disable_stiffness')}; "
        f"plasticity={report['configuration'].get('plasticity', 'off')}."
    )
    baseline = next((row["throughput_median"] for row in rows if row["worlds"] == 1), None)
    for row in rows:
        row["speedup_vs_one_world"] = row["throughput_median"] / baseline if baseline else None
        row["parallel_efficiency"] = row["speedup_vs_one_world"] / row["worlds"] if baseline else None
        row["env_frames_s_median"] = row["throughput_median"]
        row["env_frames_s_min"] = row["throughput_min"]
        row["env_frames_s_max"] = row["throughput_max"]
        row["cable_steps_s_median"] = row["throughput_median"] * substeps
        row["cable_steps_s_min"] = row["throughput_min"] * substeps
        row["cable_steps_s_max"] = row["throughput_max"] * substeps
        row["throughput_cable_steps_s"] = [value * substeps for value in row["throughput_env_frames_s"]]
        for check in row.get("timed_repeat_final_checks", []):
            check["time_s"] = report["configuration"]["frames"] * report["protocol"]["frame_dt_s"]
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fields = [
        "worlds",
        "bodies",
        "joints",
        "env_frames_s_median",
        "env_frames_s_min",
        "env_frames_s_max",
        "cable_steps_s_median",
        "cable_steps_s_min",
        "cable_steps_s_max",
        "batch_frame_ms_median",
        "speedup_vs_one_world",
        "parallel_efficiency",
        "aggregate_simulated_seconds_per_wall_second",
    ]
    with (output / "throughput.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _centerlines(poses, segments, segment_length):
    values = poses.reshape(-1, segments, 7)
    q = values[:, :, 3:]
    # Rotation of the capsule's local +z axis by a unit quaternion (x,y,z,w).
    axis = np.stack(
        [
            2 * (q[:, :, 0] * q[:, :, 2] + q[:, :, 3] * q[:, :, 1]),
            2 * (q[:, :, 1] * q[:, :, 2] - q[:, :, 3] * q[:, :, 0]),
            1 - 2 * (q[:, :, 0] ** 2 + q[:, :, 1] ** 2),
        ],
        axis=-1,
    )
    endpoints = values[:, :, :3] - segment_length / 2 * axis
    last = values[:, -1:, :3] + segment_length / 2 * axis[:, -1:]
    return np.concatenate([endpoints, last], axis=1)


def _plot(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, ScalarFormatter

    rows = report["measurements"]
    if not rows:
        return
    plot_counts = {1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096}
    selected = [row for row in rows if row["worlds"] in plot_counts]
    if len(selected) >= 2:
        rows = selected
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "pdf.fonttype": 42})
    cfg = report["configuration"]
    counts = np.array([row["worlds"] for row in rows])
    median = np.array([row["throughput_median"] for row in rows]) * cfg["substeps"]
    lo = np.array([row["throughput_min"] for row in rows]) * cfg["substeps"]
    hi = np.array([row["throughput_max"] for row in rows]) * cfg["substeps"]
    fig, ax = plt.subplots(figsize=(7.6, 6.8), layout="constrained")
    ax.plot(counts, median, "o-", markersize=7, linewidth=2.4, color="#204de3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(counts)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.set_xlabel("parallel cables")
    ax.set_ylabel("throughput [cable-steps / s]")
    ax.tick_params(axis="x", labelsize=10)
    ax.grid(which="both", color="#b8b8b8", linewidth=0.8, alpha=0.38)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"throughput.{suffix}", dpi=220, bbox_inches="tight")
    ax.errorbar(counts, median, yerr=[median - lo, hi - median], fmt="none", capsize=3, color="#204de3")
    fig.savefig(output / "throughput_with_trial_ranges.pdf", bbox_inches="tight")
    plt.close(fig)

    preview = min(rows, key=lambda row: (abs(row["worlds"] - 16), row["worlds"]))
    data = np.load(output / f"trajectory_{preview['worlds']:04d}.npz")
    times, poses = data["times"], data["poses"]
    n = poses.shape[1] // cfg["segments"]
    side = int(np.ceil(np.sqrt(n)))
    spacing = 0.65
    fig = plt.figure(figsize=(10.5, 3.6), layout="constrained")
    for panel, index in enumerate((0, int(np.argmin(abs(times - preview["validation"]["first_contact_s"]))), -1)):
        ax = fig.add_subplot(1, 3, panel + 1, projection="3d")
        lines = _centerlines(poses[index], cfg["segments"], cfg["length"] / cfg["segments"])
        for world, line in enumerate(lines):
            offset = np.array([(world % side) * spacing, (world // side) * spacing, 0])
            xyz = line + offset
            ax.plot(*xyz.T, linewidth=1.7, color=plt.cm.viridis(0.15 + 0.75 * world / max(n - 1, 1)))
        ax.set(
            xlim=(-0.3, side * spacing - 0.2),
            ylim=(-0.3, side * spacing - 0.2),
            zlim=(0, cfg["drop_height"] + cfg["length"] + 0.1),
        )
        ax.set_title(f"t = {times[index]:.2f} s", fontsize=10)
        ax.set_xlabel("x [m]", labelpad=0)
        ax.set_ylabel("y [m]", labelpad=0)
        ax.set_zlabel("z [m]", labelpad=0)
        ax.view_init(elev=22, azim=-55)
        ax.tick_params(labelsize=7, pad=0)
    fig.suptitle(
        f"{n} independent cable-drop scenes · saved GPU trajectories\nGrid offsets are applied for display only",
        fontsize=11,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"parallel_scenes.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_section(report, output):
    rows = report["measurements"]
    if not rows:
        return
    cfg = report["configuration"]
    rod_name = "Newton native rod" if cfg.get("backend") == "newton" else "Cosserat cable"
    plasticity = cfg.get("plasticity", "off") if cfg.get("backend", "cosserat") == "cosserat" else "off"
    plasticity_text = (
        "Plastic flow is disabled in this benchmark. "
        if plasticity == "off"
        else f"Angular plasticity is enabled in {plasticity} mode. "
    )
    best = max(rows, key=lambda row: row["throughput_median"])
    first = next((row for row in rows if row["worlds"] == 1), None)
    outcome = (
        f"Throughput increased from {first['throughput_median'] * cfg['substeps']:.1f} cable-steps/s at one scene "
        f"to {best['throughput_median'] * cfg['substeps']:.1f} at {best['worlds']} scenes "
        f"({best['speedup_vs_one_world']:.1f} times the single-scene throughput). "
        if first
        else f"The highest measured throughput was {best['throughput_median'] * cfg['substeps']:.1f} cable-steps/s. "
    )
    largest = max(rows, key=lambda row: row["worlds"])
    anchors = [row for row in rows if row["worlds"] <= largest["worlds"] / 8]
    if anchors:
        anchor = max(anchors, key=lambda row: row["worlds"])
        if largest["throughput_median"] < 2 * anchor["throughput_median"]:
            outcome += (
                f"Increasing the batch from {anchor['worlds']} to {largest['worlds']} scenes changed throughput "
                f"from {anchor['throughput_median'] * cfg['substeps']:.1f} to "
                f"{largest['throughput_median'] * cfg['substeps']:.1f} cable-steps/s, "
                "showing diminishing throughput returns over this range. "
            )
    section = (
        "\\subsection{Parallel cable-drop throughput}\n"
        "We evaluate whether batching independent cable simulations increases aggregate throughput on a "
        "graphics processing unit (GPU) when the per-scene workload is held fixed. "
        "Each scene contains one initially vertical, free-ended "
        f"{rod_name} of length {cfg['length']:g} m and radius {cfg['radius']:g} m, discretized into "
        f"{cfg['segments']} rigid segments. The lower capsule tip starts {cfg['drop_height']:g} m above "
        f"a horizontal plane, with an initial horizontal speed of {cfg['lateral_speed']:g} m/s. "
        f"{plasticity_text}"
        "Gravity causes free fall followed by cable--plane impact and deformation. "
        "Each replicated scene has its own plane and collision domain.\n\n"
        f"We vary the number of scenes, $N$, from {min(row['worlds'] for row in rows)} "
        f"to {max(row['worlds'] for row in rows)} "
        f"on an {report['hardware']['gpu_name']}. All scenes use a 60 Hz frame rate, "
        f"{cfg['substeps']} substeps per frame and {cfg['iterations']} vertex block descent (VBD) iterations per substep, "
        "with identical material, damping and contact settings. We time forward simulation with CUDA graphs "
        f"over {cfg['frames']} frames ({cfg['frames'] / 60:g} s of simulated time), resetting both state "
        f"and solver/contact history before each of {cfg['repeats']} trials. GPU synchronization brackets "
        "each timing window. Initialization, kernel compilation, graph capture, episode reset, validation "
        "and rendering are excluded. For a batch of $N$ cables, $F$ frames per cable and $S$ physical "
        "substeps per frame, throughput is $T=NFS/t_{\\mathrm{wall}}$, where $t_{\\mathrm{wall}}$ "
        "is the synchronized wall-clock duration in seconds. A cable-step advances one cable by one "
        "physical substep of duration $1/(60S)$ seconds. "
        "Figure~\\ref{fig:cable-drop-throughput} reports the median across trials at selected batch sizes. "
        "The accompanying data include every trial and the observed minimum--maximum range.\n\n"
        + outcome
        + "An untimed replay checks finite states, contact occurrence in every scene, collision isolation, "
        "ground clearance and joint separation at each frame boundary, requiring penetration below "
        "3 mm and joint separation below 10 mm. "
        f"The largest observed penetration was {max(0, -min(row['validation']['min_ground_clearance_m'] for row in rows)) * 1000:.2f} mm "
        f"and the largest joint gap was {max(row['validation']['max_joint_gap_m'] for row in rows) * 1000:.2f} mm. "
        "These measurements characterize forward batching for this cable-drop workload on one GPU. "
        "They do not establish backward-pass throughput or scalability for interacting cable piles.\n\n"
        "\\begin{figure}[t]\n\\centering\n"
        "\\includegraphics[width=\\linewidth]{throughput.pdf}\n"
        "\\caption{Aggregate forward throughput versus the number of independent cable-drop scenes. "
        f"Markers show medians across {cfg['repeats']} trials. A cable-step is one physical substep.}}\n"
        "\\label{fig:cable-drop-throughput}\n\\end{figure}\n"
    )
    (output / "experiment_section.tex").write_text(section)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("cosserat", "newton"), default="cosserat")
    parser.add_argument("--capture-mode", choices=("substep", "frame"), default="substep")
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument(
        "--stiffness", nargs="+", choices=("all", "none", "stretch", "shear", "bend", "twist"), default=["all"]
    )
    groups.add_argument("--disable-stiffness", nargs="+", choices=("stretch", "shear", "bend", "twist"))
    parser.add_argument("--plasticity", choices=("off", "bend", "bend-twist"), default="off")
    parser.add_argument("--bend-yield-angles", type=float, nargs=2, default=(0.06, 0.1))
    parser.add_argument("--twist-yield-angle", type=float, default=0.1)
    parser.add_argument("--world-counts", type=int, nargs="+", default=[1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("../runs/cable_drop_scalability"))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Keep completed batch sizes if physical/timing settings match."
    )
    parser.add_argument("--smoke-test", action="store_true")
    defaults = CableDrop.create_parser().parse_args([])
    defaults.contact_damping = 150.0
    defaults.angular_drag = 32.0
    for name in (
        "segments",
        "length",
        "radius",
        "drop_height",
        "lateral_speed",
        "substeps",
        "iterations",
        "stretch_stiffness",
        "shear_stiffness",
        "bend_stiffness",
        "twist_stiffness",
        "stretch_damping",
        "shear_damping",
        "bend_damping",
        "twist_damping",
        "contact_stiffness",
        "contact_damping",
        "friction",
        "linear_drag",
        "angular_drag",
        "contact_capacity",
    ):
        value = getattr(defaults, name)
        kind = int if name in ("segments", "substeps", "iterations", "contact_capacity") else float
        parser.add_argument("--" + name.replace("_", "-"), type=kind, default=value)
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.plot_only:
        report = json.loads((args.output / "results.json").read_text())
        _save(report, args.output)
        _plot(report, args.output)
        _write_section(report, args.output)
        return
    if args.smoke_test:
        args.world_counts = [1, 4]
        args.segments, args.length, args.drop_height = 8, 0.8, 0.02
        args.substeps, args.iterations = 12, 8
        args.frames, args.repeats, args.warmup_frames = 18, 2, 2
    if min(*args.world_counts, args.frames, args.repeats, args.warmup_frames) < 1:
        parser.error("World counts, frames, repeats and warmup frames must be positive.")
    args.world_counts = sorted(set(args.world_counts))
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("A CUDA GPU is required; CPU fallback is disabled.")
    args.output.mkdir(parents=True, exist_ok=True)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.draw,temperature.gpu", "--format=csv"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    report = {
        "completed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "hardware": {
            "gpu_name": device.name,
            "device": str(device),
            "nvidia_smi_before": gpu,
            "platform": platform.platform(),
            "python": sys.version,
            "warp": wp.__version__,
            "git_revision": revision,
            "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "protocol": {
            "frame_dt_s": 1 / 60,
            "substep_dt_s": 1 / (60 * args.substeps),
            "throughput_definition": "worlds * frames / synchronized wall seconds (env-frames/s)",
            "timed": "Forward CUDA-graph simulation, collision detection, contact/friction, drag and state copies.",
            "excluded": "Construction, JIT, graph capture, warmup, reset, validation, D2H transfer, rendering and file IO.",
            "world_coordinates": "Identical coordinates, separate world collision domains and per-world planes.",
            "cuda_graph": args.capture_mode,
            "validation_limits": "Untimed full replay checks each frame boundary, not every substep.",
            "repeat_validation": "Every timed trial checks finite final state, joint gap, ground clearance and contact buffers; final-pose variation is recorded, not assumed zero.",
            "timing_scope": "One GPU shared with the desktop. No backward pass or inter-scene collisions.",
        },
        "measurements": [],
    }
    results_path = args.output / "results.json"
    if args.resume and results_path.exists():
        previous = json.loads(results_path.read_text())
        previous.setdefault("initial_configuration", previous["configuration"].copy())
        ignored = {"world_counts", "output", "resume", "plot_only"}
        for key, value in configuration.items():
            if key not in ignored and previous["configuration"].get(key) != value:
                parser.error(f"Cannot resume with changed --{key.replace('_', '-')}: {value!r}")
        previous.setdefault("continuations", []).append(
            {"created_at_utc": report["created_at_utc"], "hardware": report["hardware"], "configuration": configuration}
        )
        previous["configuration"]["world_counts"] = args.world_counts
        previous["completed"] = False
        report = previous
    completed_counts = {row["worlds"] for row in report["measurements"]}
    _save(report, args.output)
    with wp.ScopedDevice(device):
        for worlds in args.world_counts:
            if worlds in completed_counts:
                print(f"Reusing completed measurement for {worlds} worlds", flush=True)
                continue
            report["measurements"].append(_measure(args, worlds, args.output))
            report["measurements"].sort(key=lambda row: row["worlds"])
            _save(report, args.output)
    if args.smoke_test:
        single = np.load(args.output / "trajectory_0001.npz")["poses"]
        batched = np.load(args.output / "trajectory_0004.npz")["poses"][:, : args.segments]
        np.testing.assert_allclose(single, batched, atol=5e-4, rtol=1e-4)
        report["smoke_single_vs_batched_max_pose_error"] = float(np.max(np.abs(single - batched)))
    report["completed"] = True
    _save(report, args.output)
    _plot(report, args.output)
    _write_section(report, args.output)
    print(f"Saved measured throughput, plots, trajectories and experiment text to {args.output}", flush=True)


if __name__ == "__main__":
    main()
