# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render saved pile or vertical-drop poses and plot kinetic energy without resimulation.

uv run --no-sync --with matplotlib python scripts/visualize_cosserat_pile.py \
    runs/pile.json --output runs/pile_preview --reference runs/pile_viscous_off.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.viewer import ViewerGL


def plot_measurements(report, reference, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    for data, label in ((report, "Viscous damping on"), (reference, "Viscous damping off (friction retained)")):
        if data is None:
            continue
        history = data["history"]
        t = [row["time_s"] for row in history]
        energy = np.array([row["kinetic_energy_J"] for row in history])
        speed = np.array([row["rms_speed_m_s"] for row in history])
        angular_speed = np.array([row["rms_angular_speed_rad_s"] for row in history])
        axes[0].semilogy(t, np.where(energy > 0, energy, np.nan), label=label)
        axes[1].semilogy(t, np.where(speed > 0, speed, np.nan), label=label)
        axes[2].semilogy(t, np.where(angular_speed > 0, angular_speed, np.nan), label=label)
    axes[0].set_ylabel("Kinetic energy [J]")
    axes[1].set_ylabel("RMS linear speed [m/s]")
    axes[2].set_ylabel("RMS angular speed [rad/s]")
    axes[2].set_xlabel("Simulation time [s]")
    axes[1].axhline(0.01, color="gray", linestyle=":", label="1 cm/s")
    axes[2].axhline(0.1, color="gray", linestyle=":", label="0.1 rad/s")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"{report['cables']} Cosserat cables / {report['bodies']} rigid segments")
    fig.savefig(output / "dissipation.png", dpi=160)
    plt.close(fig)


def render_trajectory(path, report, output, stride, device):
    from PIL import Image, ImageDraw

    samples = np.load(path.with_suffix(".npz"))
    poses, times = samples["poses"], samples["times"]
    lengths, radius, segments = samples["lengths"], float(samples["radius"]), int(samples["segments"])
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        builder.add_ground_plane(cfg=cfg)
        layers, lanes = report["settings"]["layers"], report["settings"]["lanes"]
        for i, pose in enumerate(poses[0]):
            layer = i // (segments * lanes)
            color = (0.15 + 0.6 * layer / max(layers - 1, 1), 0.4, 0.85 - 0.5 * layer / max(layers - 1, 1))
            body = builder.add_link(xform=wp.transform(pose[:3], pose[3:]), is_kinematic=True)
            builder.add_shape_capsule(body, radius=radius, half_height=float(lengths[i] / 2), cfg=cfg, color=color)
        model = builder.finalize()
        state = model.state()
        viewer = ViewerGL(width=640, height=640, headless=True)
        viewer.set_model(model)
        camera = report.get("camera", {"position": [3.2, -3.2, 2.2], "pitch": -23.0, "yaw": 135.0, "fov": 40.0})
        viewer.set_camera(pos=wp.vec3(camera["position"]), pitch=camera["pitch"], yaw=camera["yaw"])
        viewer.camera.fov = camera["fov"]
        frames = []
        indices = sorted({*range(0, len(times), stride), len(times) - 1})
        try:
            for index in indices:
                state.body_q.assign(poses[index])
                viewer.begin_frame(float(times[index]))
                viewer.log_state(state)
                viewer.end_frame()
                frame = Image.fromarray(viewer.get_frame().numpy())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 640, 36), fill=(248, 248, 248))
                label = (
                    "Vertical Cosserat cable drop"
                    if "drop_height" in report["settings"]
                    else f"{report['cables']} Cosserat cables"
                )
                draw.text(
                    (12, 12),
                    f"{label}  |  t = {times[index]:.2f} s  |  damping scale = {report['settings']['damping_scale']:g}",
                    fill=(20, 20, 20),
                )
                frames.append(frame)
        finally:
            viewer.close()
    delays = [max(20, int(1000 * dt)) for dt in np.diff(times[indices])]
    delays.append(delays[-1] if delays else 100)
    frames[0].save(output / "falling.gif", save_all=True, append_images=frames[1:], duration=delays, loop=0)
    frames[-1].save(output / "settled.png")
    preview = frames[0] if "drop_height" in report["settings"] else frames[-1]
    preview.resize((320, 320), Image.Resampling.LANCZOS).save(output / "screenshot.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--reference", type=Path, help="Viscous-off JSON measurements for comparison.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2, help="Render every N saved poses.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    report = json.loads(args.report.read_text())
    reference = json.loads(args.reference.read_text()) if args.reference else None
    args.output.mkdir(parents=True, exist_ok=True)
    plot_measurements(report, reference, args.output)
    render_trajectory(args.report, report, args.output, args.stride, wp.get_device(args.device))
    print(f"Saved actual trajectory GIF, screenshot and measurements plot to {args.output}")


if __name__ == "__main__":
    main()
