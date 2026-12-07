# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render the saved physical states without advancing the solver."""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import warp as wp
from run_fixed_cable_route_y import ROOT, ApprovedExperiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+", help="Ordered recordings; subsequent runs are cold restores")
    parser.add_argument("--preview", type=Path, default=ROOT / "outputs/fixed_cable_y_peg_initial_1m_01")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--playback-speed", type=float, default=1.0,
                        help="Simulation seconds shown per video second")
    parser.add_argument("--closeup", action="store_true", help="Show fixture and cable in a picture-in-picture view")
    parser.add_argument("--show-phase", action="store_true", help="Overlay recorded action phase and status")
    parser.add_argument("--y-start-s", type=float, default=59.9, help="Switch the close-up from peg to Y at this time")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new")
    args.output.mkdir(parents=True)
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    from PIL import Image, ImageDraw, ImageFont

    import newton.viewer  # noqa: PLC0415
    from cable_sim.data_cable import CableSurface  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter  # noqa: PLC0415

    if args.fps <= 0 or not np.isfinite(args.playback_speed) or args.playback_speed <= 0:
        parser.error("--fps and --playback-speed must be positive")
    e = ApprovedExperiment(args.preview, "cpu")
    ffmpeg = glob.glob(str(Path.home() / ".cache/uv/archive-v0/**/ffmpeg-linux-*"), recursive=True)
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    viewer = newton.viewer.ViewerGL(headless=True, width=960, height=600)
    viewer.set_model(e.asset.model)
    viewer.camera.near, viewer.camera.fov = 0.001, 48
    renderer = CableRenderer(viewer, e.asset, CableSurface(e.asset), render_table=False)
    state = e.asset.model.state()
    center = ((e.bench.fixture_poses["Y1"][:3] + e.bench.fixture_poses["PEG"][:3]) / 2
              if "Y1" in e.bench.fixture_poses else e.bench.fixture_poses["PEG"][:3].copy())
    center[2] += 0.05
    overview_camera = center + np.array([0.48, -0.34, 0.50])
    writer = VideoWriter(args.output / "harness.mp4", args.fps, executable=ffmpeg[0])
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    next_time = None
    try:
        for segment, run in enumerate(args.run):
            actions = []
            if args.show_phase and (run / "actions.jsonl").exists():
                with (run / "actions.jsonl").open() as stream:
                    actions = [json.loads(line) for line in stream]
            action_times = np.asarray([row["time_s"] for row in actions])
            with np.load(run / "recording.npz") as recorded:
                times, poses = recorded["time_s"], recorded["body_q"]
                if len(times) != len(poses) or not len(times) or np.any(np.diff(times) <= 0):
                    raise ValueError("INVALID_RECORDING_TIMES")
                if next_time is None:
                    next_time = float(times[0])
                elif abs(float(times[0]) - next_time) > args.playback_speed / args.fps + 0.05:
                    raise ValueError("RECORDING_SEGMENTS_NOT_CONTIGUOUS")
                count = 0
                while next_time <= float(times[-1]) + 1e-6:
                    index = int(np.clip(np.searchsorted(times, next_time), 0, len(times) - 1))
                    if index and abs(times[index - 1] - next_time) < abs(times[index] - next_time):
                        index -= 1
                    pose, t = poses[index], float(times[index])
                    state.body_q.assign(pose)
                    viewer.set_camera(pos=wp.vec3(overview_camera))
                    viewer.camera.look_at(center)
                    viewer.begin_frame(t)
                    viewer.log_state(state)
                    e.bench.render(viewer)
                    renderer.render(pose)
                    viewer.end_frame()
                    frame = Image.fromarray(viewer.get_frame().numpy())
                    if args.closeup:
                        fixture_name = "PEG" if t < args.y_start_s or "Y1" not in e.bench.fixture_poses else "Y1"
                        close_center = e.bench.fixture_poses[fixture_name][:3].copy()
                        close_center[2] += 0.018 if fixture_name == "PEG" else 0.012
                        close_offset = ([0.13, -0.14, 0.15] if fixture_name == "PEG" else [0.055, -0.06, 0.06])
                        viewer.set_camera(pos=wp.vec3(close_center + np.asarray(close_offset)))
                        viewer.camera.look_at(close_center)
                        viewer.begin_frame(t)
                        viewer.log_state(state)
                        e.bench.render(viewer)
                        renderer.render(pose)
                        viewer.end_frame()
                        close = Image.fromarray(viewer.get_frame().numpy()).resize((384, 240), Image.Resampling.LANCZOS)
                        frame.paste(close, (frame.width - close.width - 10, 10))
                    draw = ImageDraw.Draw(frame)
                    draw.text((15, 15), f"Simulation time: {t:.2f} s", fill="white", font=font,
                              stroke_width=2, stroke_fill="black")
                    if args.playback_speed != 1.0:
                        draw.text((15, 61), f"Playback: {args.playback_speed:g}x", fill="white", font=font,
                                  stroke_width=2, stroke_fill="black")
                    if actions and t >= action_times[0]:
                        action = actions[max(0, int(np.searchsorted(action_times, t, side="right") - 1))]
                        child = action.get("metrics", {}).get("child", {}).get("phase")
                        label = f"{action['phase']} / {child}" if child else action["phase"]
                        draw.text((15, 38), f"{label}  {action['status']} {action.get('reason', '')}",
                                  fill="white", font=font, stroke_width=2, stroke_fill="black")
                    if args.closeup:
                        x = frame.width - 394
                        draw.rectangle((x - 1, 9, frame.width - 9, 250), outline="white", width=2)
                        draw.text((x + 8, 18), f"{fixture_name} and cable", fill="white", stroke_width=2, stroke_fill="black")
                    if segment and count < 3 * args.fps:
                        draw.text((15, 35), f"COLD RESTORE {segment}: contact history not restored",
                                  fill="yellow", stroke_width=2, stroke_fill="black")
                    writer.write(np.asarray(frame))
                    count += 1
                    if count % (args.fps * 10) == 0:
                        print(f"segment={segment + 1}/{len(args.run)} sim_time={t:.1f}s", flush=True)
                    next_time += args.playback_speed / args.fps
            print(f"segment={segment + 1}/{len(args.run)} complete: {count} frames", flush=True)
        if args.show_phase and actions and actions[-1]["status"] != "RUNNING":
            terminal = actions[-1]
            draw = ImageDraw.Draw(frame)
            draw.rectangle((10, 85, frame.width - 10, 118), fill="black")
            draw.text((15, 90), f"Final: {terminal['status']} {terminal.get('reason', '')}", fill="white", font=font)
            for _ in range(args.fps * 2):
                writer.write(np.asarray(frame))
        frame.save(args.output / "final.png")
    finally:
        writer.close()
        viewer.close()


if __name__ == "__main__":
    main()
