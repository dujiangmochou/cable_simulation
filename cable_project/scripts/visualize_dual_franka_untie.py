# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render saved dual-Franka knot poses without rerunning physics.

uv run --no-sync --with matplotlib python scripts/visualize_dual_franka_untie.py \
    ../runs/franka_untie.json --output ../runs/franka_untie_preview
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.utils
from cable_sim.examples.cable.example_dual_franka_untie import add_fingertip_extensions
from newton.viewer import ViewerGL


def display_model(data):
    """Rebuild URDF visuals with the same body ordering as the saved rollout."""
    builder = newton.ModelBuilder()
    base_height = float(data["robot_base_height"]) if "robot_base_height" in data else -0.1
    half_width = float(data["table_half_width"]) if "table_half_width" in data else 0.52
    asset = newton.utils.download_asset("franka_emika_panda")
    for side, x in enumerate((-0.65, 0.65)):
        arm = newton.ModelBuilder()
        arm.add_urdf(
            asset / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform(wp.vec3(x, -0.45, base_height), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), side * np.pi)),
            floating=False,
            collapse_fixed_joints=True,
            enable_self_collisions=False,
        )
        builder.add_builder(arm)
    add_fingertip_extensions(builder, str(data["fingertips"]) if "fingertips" in data else "stock")
    cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    for i, length in enumerate(data["lengths"]):
        body = builder.add_link(is_kinematic=True)
        builder.add_shape_capsule(
            body,
            radius=float(data["radius"]),
            half_height=float(length / 2),
            cfg=cfg,
            color=(0.15 + 0.65 * i / len(data["lengths"]), 0.45, 0.85 - 0.6 * i / len(data["lengths"])),
        )
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0, -0.45, 0.3)),
        hx=half_width,
        hy=0.4,
        hz=0.02,
        cfg=cfg,
        color=(0.5, 0.4, 0.3),
    )
    for x in (-half_width + 0.03, half_width - 0.03):
        for y in (-0.79, -0.11):
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(x, y, 0.09)),
                hx=0.015,
                hy=0.015,
                hz=0.19,
                cfg=cfg,
                color=(0.3, 0.3, 0.32),
            )
    builder.add_ground_plane(height=-0.1, cfg=cfg)
    if base_height > -0.1:
        for x in (-0.65, 0.65):
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(x, -0.45, (base_height - 0.1) / 2)),
                hx=0.09,
                hy=0.09,
                hz=(base_height + 0.1) / 2,
                cfg=cfg,
                color=(0.35, 0.35, 0.38),
            )
    return builder.finalize()


def plot_history(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["history"]
    t = [r["time_s"] for r in rows]
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    axes[0].plot(t, [r["xy_crossings"] for r in rows], label="XY crossings")
    if "knot_crossings" in rows[0]:
        axes[0].plot(t, [r["knot_crossings"] for r in rows], label="Crossings after isolated curl reduction")
    axes[0].plot(t, [r["active_rope_pairs"] for r in rows], label="Active rope contacts")
    axes[0].set_ylabel("Count")
    axes[1].plot(t, [1000 * r["core_span_m"] for r in rows], label="Crossing core span")
    axes[1].plot(t, [1000 * r["min_clearance_m"] for r in rows], label="Smallest surface clearance")
    axes[1].set_ylabel("Distance [mm]")
    for side, label in enumerate(("Left", "Right")):
        axes[2].plot(t, [r["gripper_force_N"][side] for r in rows], label=label + " finger force")
        axes[3].plot(
            t,
            [1000 * r.get("selected_segment_distance_m", r["grasp_displacement_m"])[side] for r in rows],
            label=label + " selected segment distance",
        )
    axes[2].set_ylabel("Force [N]")
    axes[3].set_ylabel("Distance to TCP [mm]")
    axes[3].set_xlabel("Simulation time [s]")
    for ax in axes:
        for action in report["actions"]:
            ax.axvline(action["time_s"], color="gray", alpha=0.2)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(output / "validation.png", dpi=150)
    plt.close(fig)


def render(path, report, output, stride):
    from PIL import Image, ImageDraw

    data = np.load(path.with_suffix(".npz"))
    model = display_model(data)
    state = model.state()
    viewer = ViewerGL(width=640, height=640, headless=True)
    viewer.set_model(model)
    viewer.set_camera(pos=wp.vec3(1.15, -1.8, 1.2), pitch=-27, yaw=128)
    viewer.camera.fov = 48
    frames = []
    indices = sorted({*range(0, len(data["times"]), stride), len(data["times"]) - 1})
    try:
        for i in indices:
            t = float(data["times"][i])
            state.body_q.assign(data["poses"][i])
            viewer.begin_frame(t)
            viewer.log_state(state)
            viewer.end_frame()
            frame = Image.fromarray(viewer.get_frame().numpy())
            row = min(report["history"], key=lambda r: abs(r["time_s"] - t))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 640, 28), fill=(245, 245, 245))
            draw.text((10, 8), f"t={t:.2f}s | {row['phase']} | crossings={row['xy_crossings']}", fill=(20, 20, 20))
            frames.append(frame)
        frames[0].save(output / "initial.png")
        frames[-1].save(output / "final.png")
        frames[-1].resize((320, 320), Image.Resampling.LANCZOS).convert("RGB").save(
            output / "screenshot.jpg", quality=90
        )
        scope = report.get("validation_scope")
        animation = (
            "grasp.gif"
            if scope == "straight_strand_grasp_trial"
            else "trial.gif"
            if scope == "trial"
            else "untying.gif"
        )
        frames[0].save(output / animation, save_all=True, append_images=frames[1:], duration=100 * stride, loop=0)
        # Inspect physical crossing clearance with a close view, without altering
        # the recorded coordinates or magnifying the rope radius.
        for label, phase in (("tight", "tight_hold"), ("close", "close_tighten")):
            rows = [r for r in report["history"] if r["phase"] == phase]
            if not rows:
                continue
            t = rows[-1]["time_s"]
            i = int(np.argmin(np.abs(data["times"] - t)))
            viewer.set_camera(pos=wp.vec3(0, -0.65, 0.85), pitch=-70, yaw=90)
            viewer.camera.fov = 48
            state.body_q.assign(data["poses"][i])
            viewer.begin_frame(t)
            viewer.log_state(state)
            viewer.end_frame()
            Image.fromarray(viewer.get_frame().numpy()).save(output / f"{label}.png")
    finally:
        viewer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text())
    plot_history(report, args.output)
    render(args.report, report, args.output, args.stride)


if __name__ == "__main__":
    main()
