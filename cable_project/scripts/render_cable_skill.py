# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render a saved action boundary without advancing or editing physical state."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._scissor_surface import CableCutSurface
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._data_cable_render import CableRenderer
from cable_sim.skills._profiles import _context


def main():
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="final.npz", help="Snapshot path relative to the run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--focus-cable")
    parser.add_argument("--focus-s", type=float, default=0, help="Original material coordinate [m] for a detail view")
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--focus-only", action="store_true", help="Render just the requested cable detail camera")
    parser.add_argument("--focus-offset", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Detail camera offset [m]")
    args = parser.parse_args()
    if args.width < 320 or args.height < 240 or (args.focus_only and not args.focus_cable):
        parser.error("Use at least 320x240, and provide --focus-cable for --focus-only")
    if args.focus_offset is not None and (
        not args.focus_cable or not np.isfinite(args.focus_offset).all() or np.linalg.norm(args.focus_offset) < 0.01
    ):
        parser.error("Use a finite detail camera offset of at least 0.01 m with --focus-cable")
    if args.output.exists():
        parser.error("Use a new image path")
    started = time.perf_counter()
    c = _context(
        EpisodeRecord.load(args.run / "episode.json"), device=args.device, checkpoint=args.run / args.checkpoint
    )
    a = c.runtime.asset
    v = newton.viewer.ViewerGL(headless=True, width=args.width, height=args.height, vsync=False)
    try:
        v.set_model(a.model)
        v.show_collision = False
        renderers = [
            CableRenderer(v, view, CableCutSurface(controller), prefix=f"wire_{i}", render_table=False)
            for i, (view, controller) in enumerate(zip(c.runtime.views, c.runtime.controllers, strict=True))
        ]
        frames = []
        cameras = [
            ((-2.0, -2.3, 2.0), (-0.35, -0.10, 0.85)),
            ((-1.4, -1.2, 2.35), (-0.50, -0.10, 0.65)),
        ]
        if args.focus_cable:
            wire = next(i for i, w in enumerate(c.runtime.record.data["wires"]) if w["id"] == args.focus_cable)
            target = c.runtime.section(wire, args.focus_s)[0]
            offset = [0.01, -0.01, 0.65] if target[2] < 0.75 else [0.18, -0.22, 0.20]
            if args.focus_offset is not None:
                offset = args.focus_offset
            if args.focus_only:
                cameras = []
            cameras.append((target + np.asarray(offset), target))
        for position, target in cameras:
            v.set_camera(pos=wp.vec3(position))
            v.camera.look_at(target)
            v.camera.fov = 43
            v.begin_frame(c.time)
            v.log_state(a.state)
            c.runtime.robots.workcell.render(renderers[0], a.model)
            c.basket.render(renderers[0])
            poses = a.state.body_q.numpy()
            for renderer in renderers:
                renderer.render(poses)
            v.end_frame()
            frame = Image.fromarray(v.get_frame().numpy()).convert("RGB")
            ImageDraw.Draw(frame).text((18, 18), f"{args.run.name} / {args.checkpoint} / t={c.time:.3f}s", fill="white")
            frames.append(frame)
        canvas = Image.fromarray(np.concatenate([np.asarray(frame) for frame in frames], axis=0))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.output)
        args.output.with_suffix(".json").write_text(
            json.dumps(
                {
                    "physics_steps": 0,
                    "time_s": c.time,
                    "run": str(args.run.resolve()),
                    "checkpoint_sha256": hashlib.sha256((args.run / args.checkpoint).read_bytes()).hexdigest(),
                    "focus_cable": args.focus_cable,
                    "focus_material_s_m": args.focus_s,
                    "camera_positions_m": [np.asarray(position).tolist() for position, _ in cameras],
                    "camera_targets_m": [np.asarray(target).tolist() for _, target in cameras],
                    "frame_count": len(frames),
                    "frame_size": [args.width, args.height],
                    "elapsed_wall_seconds": time.perf_counter() - started,
                    "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        v.close()


if __name__ == "__main__":
    main()
