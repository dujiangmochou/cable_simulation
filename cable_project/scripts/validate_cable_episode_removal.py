# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a mouse-force reference removal; verify real cutting and collection.

This reference controller is for the simple seed-101 configuration. It uses
known material coordinates, not SAM3 perception or a general robot planner.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import rotate
from cable_sim.episodes import EpisodeGenerator
from cable_sim.examples.cable.example_episode_removal import Example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--config")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("../runs/episode_removal_reference"))
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.set_device(args.device)
    # This is explicitly the material-force reference, not the Franka policy.
    settings = EpisodeGenerator(args.config).settings
    settings["robots"]["enabled"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    reference_config = args.output / "material_reference_config.json"
    reference_config.write_text(json.dumps(settings, indent=2) + "\n")
    config = Example.create_parser().parse_args([])
    config.device, config.seed, config.config = args.device, args.seed, str(reference_config)
    config.output, config.capture = str(args.output), args.rgb
    config.viewer, config.headless = ("gl" if args.rgb else "null"), True
    viewer = newton.viewer.ViewerGL(headless=True) if args.rgb else newton.viewer.ViewerNull()
    demo = Example(viewer, config)
    runtime = demo.runtime
    record = demo.record
    i = next(i for i, w in enumerate(record.data["wires"]) if w["id"] == record.data["task"]["target_ids"][0])
    length = runtime.controllers[i].topology.length
    baseline = [c.topology.invariants() for c in runtime.controllers]
    try:
        s = 0.505 * length
        point, _ = runtime.section(i, s)
        runtime.grasp(i, s, point + np.array([0, 0, 0.18]))
        runtime.advance(1.0, monitor=False)
        runtime.aim_scissors(i, s)
        runtime.step(0.0001)
        runtime.save_state(args.output, "before_cut")
        if args.rgb:
            demo.render()
            demo.capture("before_cut")
        # The existing detector sweeps the full closure before the next solve.
        # This is an instantaneous material model, not a cutting-force model.
        runtime.tool.command(angle=-0.2)
        runtime.step(0.0001)
        runtime.asset.solver.check_cosserat_status()
        if len(runtime.events) != 1:
            raise AssertionError(f"Expected one physical target cut, found {len(runtime.events)}.")
        runtime.save_state(args.output, "after_cut")
        if args.rgb:
            demo.render()
            demo.capture("after_cut")
        runtime.tool.command(mount_pose=(0, 0, -2, 0, 0, 0, 1), angle=0.8)
        runtime.advance(0.03, monitor=False)
        runtime.holding = None
        lower, upper = np.asarray(record.data["task"]["collection_bounds_m"])
        goal = (lower + upper) / 2
        goal[0] = min(0.50, upper[0] - 0.05)
        goal[2] = lower[2] + 0.03
        for fragment in runtime.fragments(i):
            lo, hi = fragment["interval_m"]
            material_s = (lo + hi) / 2
            point, _ = runtime.section(i, material_s)
            for fraction in np.linspace(0, 1, 90):
                runtime.grasp(i, material_s, (1 - fraction) * point + fraction * goal)
                runtime.advance(1 / 30, monitor=False)
            runtime.holding = None
            runtime.advance(0.7, monitor=False)
        # Pull a housing that remains just outside the rim. The decision uses
        # the actual collision support, then applies only the same grasp force.
        for _ in range(3):
            corrected = False
            for end, body in enumerate(runtime.views[i].plug_bodies):
                pose = runtime.asset.state.body_q.numpy()[body]
                support = []
                for proxy in runtime.views[i].specs[end]["collision"]:
                    points, radii = proxy_samples(proxy)
                    world = pose[:3] + rotate(pose[3:], points)
                    support.extend((world - radii[:, None], world + radii[:, None]))
                support = np.concatenate(support)
                shift = np.maximum(lower[:2] + 0.025 - support[:, :2].min(0), 0) - np.maximum(
                    support[:, :2].max(0) - upper[:2] + 0.025, 0
                )
                if np.linalg.norm(shift) < 0.001:
                    continue
                corrected = True
                material_s = 0.012 if end == 0 else length - 0.012
                point, _ = runtime.section(i, material_s)
                target = point + np.r_[2 * shift, 0.01]
                for fraction in np.linspace(0, 1, 30):
                    runtime.grasp(i, material_s, (1 - fraction) * point + fraction * target)
                    runtime.advance(1 / 30, monitor=False)
                runtime.holding = None
                runtime.advance(0.4, monitor=False)
            if not corrected:
                break
        runtime.advance(0.6)
        for before, controller in zip(baseline, runtime.controllers, strict=True):
            after = controller.topology.invariants()
            np.testing.assert_allclose(before["cable_mass_kg"], after["cable_mass_kg"], rtol=1e-6)
            np.testing.assert_allclose(before["reference_length_m"], after["reference_length_m"], atol=1e-8)
        final_name = "removed" if runtime.monitor.result["success"] else "incomplete_transfer"
        runtime.save_state(args.output, final_name)
        if args.rgb:
            demo.render()
            demo.capture(final_name)
        record.data["validation"]["reference_execution"] = "passed" if runtime.monitor.result["success"] else "failed"
        record.data["validation"]["reference_controller"] = (
            "Known-material mouse-force lift, instantaneous registered-scissor closure, separate fragment deposit; not robot planning."
        )
        print(json.dumps(runtime.monitor.result), flush=True)
        if not runtime.monitor.result["success"]:
            raise AssertionError("Physical reference did not collect all required target material.")
    except Exception as exc:
        record.data["validation"].update(reference_execution="failed", reference_error=str(exc))
        raise
    finally:
        demo.save_report()
        viewer.close()


if __name__ == "__main__":
    main()
