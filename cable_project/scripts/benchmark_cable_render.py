# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure cable rendering separately from physics, with explicit GPU completion.

Run with an existing --recording to isolate rendering. Omit it to measure live
physics, and repeat with --mode no-render to measure the same physics alone.
The window is hidden; materials, shadows and antialiasing remain enabled.
"""

import argparse
import cProfile
import ctypes
import importlib
import json
import pstats
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", choices=("cable_showcase", "franka_usb_insert", "dual_franka_tangled_cut"), required=True
    )
    parser.add_argument("--recording", help="Use unchanged recorded poses instead of live physics.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--profile-frames", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--mode", choices=("full", "no-surface-update", "no-shadows", "no-render"), default="full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--example-args", nargs=argparse.REMAINDER, default=[], help="Extra example arguments, placed last."
    )
    options = parser.parse_args()
    if min(options.frames, options.width, options.height) < 1 or min(options.warmup, options.profile_frames) < 0:
        parser.error("Require positive frames/dimensions and nonnegative warmup/profile frames.")
    wp.config.log_level = wp.LOG_WARNING
    if options.device:
        wp.set_device(options.device)
    module = importlib.import_module(f"cable_sim.examples.cable.example_{options.example}")
    if options.example == "dual_franka_tangled_cut" and options.recording:
        parser.error("The tangled workcell benchmark currently measures live simulation only.")
    args = module.Example.create_parser().parse_args(options.example_args)
    args.recording, args.device, args.headless = options.recording, options.device, True
    args.viewer = "null" if options.mode == "no-render" else "gl"
    start = time.perf_counter()
    viewer = (
        newton.viewer.ViewerNull(num_frames=options.frames + options.warmup)
        if args.viewer == "null"
        else newton.viewer.ViewerGL(width=options.width, height=options.height, headless=True, vsync=False)
    )
    example = None
    try:
        example = module.Example(viewer, args)
        wp.synchronize_device()
        setup = time.perf_counter() - start
        samples = {}

        def instrument(obj, attr, *, finish=False):
            original = getattr(obj, attr)
            key = f"{type(obj).__name__}.{attr}"

            def measured(*a, **kw):
                t0 = time.perf_counter()
                result = original(*a, **kw)
                if finish:
                    viewer.renderer.gl.glFinish()
                samples.setdefault(key, []).append((time.perf_counter() - t0) * 1000)
                return result

            setattr(obj, attr, measured)

        renderer_name = None
        if args.viewer != "null":
            gl = viewer.renderer.gl
            renderer_name = ctypes.cast(gl.glGetString(gl.GL_RENDERER), ctypes.c_char_p).value.decode()
            instrument(viewer, "end_frame", finish=True)
            if options.example == "dual_franka_tangled_cut":
                instrument(example, "_render_scene")
                if options.mode == "no-surface-update":
                    example.render()
                    for cable_renderer in (example.renderer, *example.background_renderers):
                        cable_renderer.render = lambda poses: None
            if options.mode == "no-shadows":
                viewer.renderer.draw_shadows = False
            if options.example == "franka_usb_insert":
                if options.mode == "no-surface-update":
                    example.render()
                    example.renderer.render = lambda poses: None
                else:
                    instrument(example.renderer, "render")
                    instrument(example.renderer.surface, "update")

        def frame():
            t0 = time.perf_counter()
            example.step()
            wp.synchronize_device()
            samples.setdefault("step", []).append((time.perf_counter() - t0) * 1000)
            if args.viewer != "null":
                t0 = time.perf_counter()
                example.render()
                samples.setdefault("render", []).append((time.perf_counter() - t0) * 1000)

        for _ in range(options.warmup):
            frame()
        samples.clear()
        start = time.perf_counter()
        for _ in range(options.frames):
            frame()
        elapsed = time.perf_counter() - start
        stats = {
            "settings": {**vars(options), "output": str(options.output)},
            "example_settings": vars(args).copy(),
            "gl_renderer": renderer_name,
            "setup_seconds": setup,
            "fps": options.frames / elapsed,
            "timings_ms": {
                key: {
                    "mean": float(np.mean(values)),
                    "p50": float(np.median(values)),
                    "p95": float(np.percentile(values, 95)),
                }
                for key, values in samples.items()
            },
        }
        path = options.output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=2) + "\n")
        if options.profile_frames:
            profiler = cProfile.Profile()
            profiler.enable()
            for _ in range(options.profile_frames):
                frame()
            profiler.disable()
            with path.with_suffix(".profile.txt").open("w") as stream:
                pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(45)
        if options.example == "dual_franka_tangled_cut":
            example.test_final()
        if args.viewer != "null":
            from PIL import Image

            Image.fromarray(viewer.get_frame().numpy()).save(path.with_suffix(".png"))
        print(json.dumps(stats, indent=2))
    finally:
        if example is not None and options.example == "dual_franka_tangled_cut":
            example.save_report()
        viewer.close()


if __name__ == "__main__":
    main()
