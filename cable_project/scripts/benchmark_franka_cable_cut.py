# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure actual pick/cut physics and optional GL rendering, including device completion."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim.examples.cable.example_dual_franka_cable_cut import Example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--viewer", choices=("gl", "null"), default="null")
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--frames", type=int, default=480)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--substeps", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-grasp", action="store_true")
    parser.add_argument("--no-cut", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if min(options.frames, options.substeps, options.iterations) < 1 or options.warmup < 0:
        parser.error("Require positive frames/substeps/iterations and nonnegative warmup.")
    wp.config.log_level = wp.LOG_WARNING
    wp.set_device(options.device)
    args = Example.create_parser().parse_args([])
    for key in ("device", "viewer", "substeps", "iterations", "no_graph", "no_grasp", "no_cut"):
        setattr(args, key, getattr(options, key))
    args.headless = not options.visible
    args.report = str(options.output.with_name(options.output.stem + "_state.json"))
    started = time.perf_counter()
    viewer = (
        newton.viewer.ViewerNull(num_frames=options.frames)
        if args.viewer == "null"
        else newton.viewer.ViewerGL(headless=args.headless, vsync=False)
    )
    example = None
    try:
        example = Example(viewer, args)
        if hasattr(viewer, "hide_loading_splash"):
            viewer.hide_loading_splash()
            viewer.register_ui_callback(example.gui, position="side")
        wp.synchronize_device()
        setup = time.perf_counter() - started
        samples, phases = [], {}
        for frame in range(options.frames + options.warmup):
            if not viewer.is_running():
                break
            phase = example._phase()
            t0 = time.perf_counter()
            example.step()
            wp.synchronize_device()
            t1 = time.perf_counter()
            if args.viewer != "null":
                example.render()
                viewer.renderer.gl.glFinish()
            t2 = time.perf_counter()
            if frame >= options.warmup:
                samples.append([t1 - t0, t2 - t1, t2 - t0])
                phases.setdefault(phase, []).append(t2 - t0)
        example.test_final()
        data = np.asarray(samples)
        result = {
            "settings": {**vars(options), "output": str(options.output)},
            "setup_seconds": setup,
            "frames": len(data),
            "fps": float(1 / data[:, 2].mean()),
            "simulation_speed": float(example.frame_dt / data[:, 2].mean()),
            "timings_ms": {
                key: {"mean": float(values.mean() * 1000), "p95": float(np.percentile(values, 95) * 1000)}
                for key, values in zip(("physics", "render", "frame"), data.T, strict=True)
            },
            "phase_fps": {key: float(1 / np.mean(values)) for key, values in phases.items()},
            "batch_graph_captures": example.stepper.captures,
            "batch_graph_frames": example.stepper.frames,
            "graphs_enabled": bool(example.asset.use_graph),
            "cut_count": len(example.cutting.events),
            "fragment_count": len(example.cutting.topology.fragments),
            "checks_passed": True,
        }
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.viewer != "null":
            from PIL import Image

            Image.fromarray(viewer.get_frame(render_ui=options.visible).numpy()).save(
                options.output.with_suffix(".jpg")
            )
        print(json.dumps(result, indent=2))
    finally:
        if example is not None:
            example.save_report()
        viewer.close()


if __name__ == "__main__":
    main()
