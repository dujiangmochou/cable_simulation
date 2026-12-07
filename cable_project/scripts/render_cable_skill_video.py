# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render actual recorded skill poses, without physics or pose interpolation."""

import argparse
import hashlib
import json
import shutil
import time as wall_time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
from run_cable_skill import _load_z

import newton.viewer
from cable_sim._data_cable_geometry import rotate
from cable_sim._scissor_surface import CableCutSurface
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.skills._profiles import _context


def main():
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--fps", type=int, choices=(10, 15, 30), default=15)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--detail-view", action="store_true", help="Render a second camera for every frame.")
    args = parser.parse_args()
    if args.width < 640 or args.height < 400 or args.width % 2 or args.height % 2:
        parser.error("Video dimensions must be even and at least 640 by 400")
    started = wall_time.perf_counter()
    renderer_source = Path(__file__).read_bytes()
    if args.output.exists():
        parser.error("Use a new video path")
    if not args.ffmpeg:
        candidates = sorted(
            Path.home().glob(".cache/uv/archive-v0/*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*")
        )
        if not candidates:
            parser.error("ffmpeg is required")
        args.ffmpeg = str(candidates[0])
    recording = args.run / "recording.npz"
    with np.load(recording, allow_pickle=False) as saved:
        poses, times, phases = saved["poses"], saved["times"], saved["phases"]
    if not len(times) or len(poses) != len(times) or len(phases) != len(times):
        parser.error("Recording is empty or inconsistent")
    if not np.isfinite(poses).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        parser.error("Recording contains invalid poses or times")
    sources = json.loads((args.run / "sources.json").read_text())
    task_report_path = args.run / "task_report.json"
    task_report = json.loads(task_report_path.read_text()) if task_report_path.exists() else {}
    title = args.run.name
    if task_report:
        title += f" | final: {task_report['state']}"
    elif (args.run / "report.json").exists():
        report = json.loads((args.run / "report.json").read_text())
        if report.get("results"):
            result = report["results"][-1]
            title += f" | final: {result['status']} {result['reason']}"
        elif report.get("error"):
            title += " | interrupted"
    is_z = sources.get("mode") == "cold_contact_continuation" and not (args.run / "episode.json").exists()
    rows = [json.loads(line) for line in (args.run / "actions.jsonl").read_text().splitlines()]
    observation_times = np.asarray([row["sim_time_s"] for row in rows])
    if not rows:
        parser.error("Recording has no action observations")
    viewer = newton.viewer.ViewerGL(headless=True, width=args.width, height=args.height, vsync=False)
    writer = VideoWriter(args.output, args.fps, executable=args.ffmpeg)
    context = None
    try:
        if is_z:
            assembly = args.output.with_suffix(".assembly")
            if assembly.exists():
                parser.error("Use a new video assembly path")
            context = _load_z(
                SimpleNamespace(
                    z_checkpoint=Path(sources["checkpoint"]),
                    z_time=sources["time_s"],
                    output=assembly,
                    device=args.device,
                )
            )
            e = context.experiment
            asset = e.asset
            from cable_sim.data_cable import CableSurface  # noqa: PLC0415

            renderers = [CableRenderer(viewer, asset, CableSurface(asset), render_table=False)]
            events = []
        else:
            record = EpisodeRecord.load(args.run / "episode.json")
            context = _context(record, device=args.device, checkpoint=args.run / "start.npz")
            asset = context.runtime.asset
            events = json.loads((args.run / "events.json").read_text())
            pending_events = sorted((ev for ev in events if ev["time_s"] > times[0]), key=lambda ev: ev["time_s"])

            def episode_renderers():
                return [
                    CableRenderer(viewer, view, CableCutSurface(controller), prefix=f"wire_{i}", render_table=False)
                    for i, (view, controller) in enumerate(
                        zip(context.runtime.views, context.runtime.controllers, strict=True)
                    )
                ]

            renderers = episode_renderers()
        viewer.set_model(asset.model)
        viewer.show_collision = False
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        frame_count = 0
        # A terminal sample may be off the 30 Hz grid. Select the preceding
        # real sample and hold the final state for inspection; never interpolate.
        playback_times = np.arange(times[0], times[-1] + 2.0, 1 / args.fps)
        for playback_time in playback_times:
            index = min(len(times) - 1, int(np.searchsorted(times, playback_time + 1e-8, side="right") - 1))
            q, time, phase = poses[index], float(times[index]), str(phases[index])
            right = min(len(rows) - 1, int(np.searchsorted(observation_times, time)))
            left = max(0, right - 1)
            row_index = left if abs(observation_times[left] - time) <= abs(observation_times[right] - time) else right
            row = rows[row_index]
            goal, metrics = row["goal"], row["metrics"]
            if not is_z:
                while pending_events and pending_events[0]["time_s"] <= time:
                    event = pending_events.pop(0)
                    if event["trigger"] != "command":
                        raise ValueError("Replay requires recorded existing-connection cuts")
                    wire = next(i for i, w in enumerate(record.data["wires"]) if w["id"] == event["cable_id"])
                    context.runtime.time = event["time_s"]
                    context.runtime.cut_connection(wire, event["material_s_m"])
                    asset = context.runtime.asset
                    viewer.set_model(asset.model)
                    renderers = episode_renderers()
            if q.shape != (asset.model.body_count, 7):
                raise ValueError("Recorded topology does not match the scene")
            asset.state.body_q.assign(q)
            if is_z:
                eye, target = (0.02, -0.55, e.bench.top + 1.15), (0, -0.09, e.bench.top + 0.03)
            else:
                eye, target = (-2.0, -2.3, 2.0), (-0.35, -0.10, 0.85)
            viewer.set_camera(pos=wp.vec3(eye))
            viewer.camera.look_at(target)
            viewer.camera.fov = 43
            viewer.begin_frame(time)
            viewer.log_state(asset.state)
            if is_z:
                e.bench.render(viewer)
            else:
                context.runtime.robots.workcell.render(renderers[0], asset.model)
                context.basket.render(renderers[0])
            for renderer in renderers:
                renderer.render(q)
            viewer.end_frame()
            image = Image.fromarray(viewer.get_frame().numpy()).convert("RGB")
            if is_z and row["skill_id"] == "SeatInFixture":
                fixture = e.bench.fixture_poses[goal["fixture_id"]]
                target = np.asarray(fixture[:3]) + np.array([0, 0, 0.023])
                offset = rotate(fixture[3:], [0.16 if goal["fixture_id"] == "Y1" else -0.16, 0, 0.055])
            elif is_z and row["skill_id"] in ("RouteAroundPeg", "RouteCable"):
                target = np.asarray(e.bench.fixture_poses["PEG"][:3]) + np.array([0, 0, 0.012])
                offset = np.array([0.10, 0.11, 0.085])
            elif is_z:
                target, offset = np.asarray(e.socket.pose[:3]), np.array([-0.10, -0.10, 0.065])
            elif row["skill_id"] == "ReleaseCable":
                target = np.r_[context.basket.center, 0.80]
                offset = np.array([-0.65, -0.70, 0.75])
            else:
                handle = goal.get("handle", goal)
                identity = handle.get("cable_id")
                site = metrics.get("cut_material_s_m", goal.get("material_s_m", handle.get("material_s_m", 0.0)))
                if identity:
                    wire_index = next(i for i, wire in enumerate(record.data["wires"]) if wire["id"] == identity)
                    cells = context.runtime.controllers[wire_index].topology.cells
                    cell = next(cell for cell in cells if cell.lo - 1e-8 <= site <= cell.hi + 1e-8)
                    target = q[cell.body, :3] + rotate(q[cell.body, 3:], [0, 0, site - (cell.lo + cell.hi) / 2])
                else:
                    target = np.asarray(goal.get("target_pose", row["observation"]["tcp"][goal.get("arm", 0)])[:3])
                offset = np.array([0.20, -0.24, 0.20])
            if args.detail_view:
                viewer.set_camera(pos=wp.vec3(np.asarray(target) + offset))
                viewer.camera.look_at(target)
                viewer.camera.fov = 40
                viewer.begin_frame(time)
                viewer.end_frame()
                detail = Image.fromarray(viewer.get_frame().numpy()).resize(
                    (args.width // 2, args.height // 2), Image.Resampling.LANCZOS
                )
                image.paste(detail, (18, 48))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, args.height - 45, args.width, args.height), fill=(22, 29, 38))
            draw.text(
                (18, args.height - 35), f"{phase} | t={time:.3f}s | actual recorded poses", font=font, fill="white"
            )
            draw.rectangle((0, 0, args.width, 42), fill=(22, 29, 38))
            draw.text((18, 10), title, font=font, fill="white")
            if is_z and row["skill_id"] == "InsertConnector":
                socket = row["observation"]["socket"]
                draw.rectangle((18, 460, 635, 550), fill=(22, 29, 38))
                draw.text(
                    (30, 470),
                    f"Depth: {socket['insertion_depth_m'] * 1000:.2f} mm | seated: {socket['seated']}",
                    font=font,
                    fill="white",
                )
                draw.text(
                    (30, 510),
                    f"Shell/aperture checks: {socket['mechanical']['geometry_valid']}",
                    font=font,
                    fill="white",
                )
            elif is_z and row["skill_id"] == "SeatInFixture":
                channel = row["observation"]["routing"][goal["fixture_id"]]
                draw.rectangle((18, 455, 850, 500), fill=(22, 29, 38))
                draw.text(
                    (18, 465),
                    f"{goal['fixture_id']} | in straight slot: {channel['in_straight_slot']}",
                    font=font,
                    fill="white",
                )
            elif is_z and row["skill_id"] in ("RouteAroundPeg", "RouteCable"):
                branch = (
                    metrics.get("material_route", {})
                    if row["skill_id"] == "RouteAroundPeg"
                    else metrics.get("verification", {})
                )
                passed = (
                    branch.get("correct_branch", False)
                    if row["skill_id"] == "RouteAroundPeg"
                    else branch.get("passed", False)
                )
                draw.rectangle((18, 455, 850, 500), fill=(22, 29, 38))
                draw.text(
                    (18, 465),
                    f"PEG | measured cable wrap condition: {passed}",
                    font=font,
                    fill="white",
                )
            elif row["skill_id"] == "CutCable":
                count = sum(event["time_s"] <= time for event in events)
                draw.rectangle((18, 455, 850, 500), fill=(22, 29, 38))
                draw.text(
                    (18, 465),
                    f"Existing connection cuts: {count} | direct constraint disconnection",
                    font=font,
                    fill="white",
                )
            writer.write(np.asarray(image))
            frame_count += 1
            if frame_count == 1 or playback_time >= playback_times[-1]:
                image.save(args.output.with_name(f"{args.output.stem}_{'start' if frame_count == 1 else 'final'}.png"))
    finally:
        writer.close()
        viewer.close()
        if context and is_z:
            context.experiment.history_stream.close()
            context.experiment.viewer.close()
    args.output.with_suffix(".renderer.py").write_bytes(renderer_source)
    args.output.with_suffix(".render.json").write_text(
        json.dumps(
            {
                "recording": str(recording.resolve()),
                "recording_sha256": hashlib.sha256(recording.read_bytes()).hexdigest(),
                "actions_sha256": hashlib.sha256((args.run / "actions.jsonl").read_bytes()).hexdigest(),
                "renderer_sha256": hashlib.sha256(renderer_source).hexdigest(),
                "frames": frame_count,
                "fps": args.fps,
                "duration_s": frame_count / args.fps,
                "width": args.width,
                "height": args.height,
                "detail_view": args.detail_view,
                "wall_seconds": wall_time.perf_counter() - started,
                "sample_selection": "Preceding actual sample; terminal state held for 2 s",
                "physics_steps": 0,
                "pose_interpolation": False,
                "detail_camera": "Goal-scoped location; same recorded state as overview" if args.detail_view else None,
                "sources": sources,
                "final_task_state": task_report.get("state"),
                "final_task_reason": task_report.get("reason"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
