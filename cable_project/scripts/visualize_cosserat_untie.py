# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render recorded knot physics without resimulation.

uv run --no-sync --with matplotlib python scripts/visualize_cosserat_untie.py \
    runs/untie.json --output runs/untie_preview
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.viewer import ViewerGL


def plot_history(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["history"]
    times = [r["time_s"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True, constrained_layout=True)
    axes[0].plot(times, [r["xy_crossings"] for r in rows], label="XY diagram crossings")
    axes[0].plot(times, [r["crossing_measure"] for r in rows], label="Regularized crossing measure")
    axes[0].set_ylabel("Crossings / measure")
    axes[1].plot(times, [1000 * r["min_clearance_m"] for r in rows], label="Capsule clearance")
    axes[1].plot(times, [1000 * r["minimum_swept_bound_m"] for r in rows], label="Smallest swept bound so far")
    axes[1].axhline(0, color="black", linestyle=":")
    axes[1].set_ylabel("Surface clearance [mm]")
    axes[2].plot(times, [1000 * r["max_joint_gap_m"] for r in rows], label="Largest rod anchor gap")
    axes[2].plot(times, [1000 * r["maximum_substep_anchor_gap_m"] for r in rows], label="Largest substep gap so far")
    axes[2].set_ylabel("Anchor error [mm]")
    axes[2].set_xlabel("Simulation time [s]")
    for action in report["actions"]:
        for ax in axes:
            ax.axvline(action["time_s"], color="gray", alpha=0.3)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(output / "validation.png", dpi=150)
    plt.close(fig)


def render(path, report, output, stride):
    from PIL import Image, ImageDraw

    data = np.load(path.with_suffix(".npz"))
    poses, times, lengths = data["poses"], data["times"], data["lengths"]
    radius = float(data["radius"])
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    for i, pose in enumerate(poses[0]):
        body = builder.add_link(xform=wp.transform(pose[:3], pose[3:]), is_kinematic=True)
        builder.add_shape_capsule(
            body,
            radius=radius,
            half_height=float(lengths[i] / 2),
            cfg=cfg,
            color=(0.15 + 0.65 * i / len(lengths), 0.45, 0.85 - 0.6 * i / len(lengths)),
        )
    model = builder.finalize()
    state = model.state()
    viewer = ViewerGL(width=640, height=640, headless=True)
    viewer.set_model(model)
    low, high = poses[:, :, :3].min(axis=(0, 1)), poses[:, :, :3].max(axis=(0, 1))
    center = (low + high) / 2
    height = max(high[0] - low[0], high[1] - low[1]) * 1.6 + 0.1
    viewer.set_camera(pos=wp.vec3(center[0], center[1] - 0.001, center[2] + height), pitch=-89.9, yaw=90)
    viewer.camera.fov = 40
    points = wp.zeros(2, dtype=wp.vec3, device=model.device)
    colors = wp.array([(0.9, 0.65, 0.05), (0.8, 0.1, 0.3)], dtype=wp.vec3, device=model.device)
    frames = []
    indices = sorted({*range(0, len(times), stride), len(times) - 1})
    try:
        for index in indices:
            t = float(times[index])
            actions = [a for a in report["actions"] if a["time_s"] <= t + 1e-7]
            action = actions[-1]
            state.body_q.assign(poses[index])
            points.assign(poses[index, action["segments"], :3])
            viewer.begin_frame(t)
            viewer.log_state(state)
            viewer.log_points("ideal_grasps", points=points, radii=0.012, colors=colors)
            viewer.end_frame()
            frame = Image.fromarray(viewer.get_frame().numpy())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 640, 48), fill=(248, 248, 248))
            row = min(report["history"], key=lambda r: abs(r["time_s"] - t))
            draw.text(
                (12, 10),
                f"Overhand knot | t={t:.2f}s | {action['phase']} | crossings={row['xy_crossings']}",
                fill=(20, 20, 20),
            )
            legend = (
                "Ideal grasps: yellow holds; pink pulls the inner strand"
                if action["phase"] == "hold_pull"
                else "Ideal grasps: yellow and pink spread the endpoints"
            )
            draw.text((12, 28), legend, fill=(40, 40, 40))
            frames.append(frame)
        # A separate close view makes the initial crossing order legible in
        # the documentation thumbnail; the GIF retains one fixed scene scale.
        low_initial, high_initial = poses[0, :, :3].min(axis=0), poses[0, :, :3].max(axis=0)
        center_initial = (low_initial + high_initial) / 2
        zoom_height = max(high_initial[0] - low_initial[0], high_initial[1] - low_initial[1]) * 1.7 + 0.1
        viewer.set_camera(
            pos=wp.vec3(center_initial[0], center_initial[1] - 0.001, center_initial[2] + zoom_height),
            pitch=-89.9,
            yaw=90,
        )
        state.body_q.assign(poses[0])
        points.assign(poses[0, report["actions"][0]["segments"], :3])
        viewer.begin_frame(0.0)
        viewer.log_state(state)
        viewer.log_points("ideal_grasps", points=points, radii=0.012, colors=colors)
        viewer.end_frame()
        zoomed = Image.fromarray(viewer.get_frame().numpy())
    finally:
        viewer.close()
    delays = [max(20, round(1000 * dt)) for dt in np.diff(times[indices])]
    delays.append(1000)
    frames[0].save(output / "untying.gif", save_all=True, append_images=frames[1:], duration=delays, loop=0)
    zoomed.save(output / "initial.png")
    frames[-1].save(output / "final.png")
    zoomed.resize((320, 320), Image.Resampling.LANCZOS).save(output / "screenshot.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    report = json.loads(args.report.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    plot_history(report, args.output)
    render(args.report, report, args.output, args.stride)


if __name__ == "__main__":
    main()
