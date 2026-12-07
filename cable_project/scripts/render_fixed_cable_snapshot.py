# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render alternate views of a recorded physical state without physics."""

import argparse
import os
from pathlib import Path

import numpy as np
import warp as wp
from run_fixed_cable_route_y import ROOT, ApprovedExperiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, default=ROOT / "outputs/fixed_cable_y_peg_initial_1m_01")
    parser.add_argument("--live", action="store_true", help="Render the latest atomically saved live pose")
    parser.add_argument("--fixture-close", action="store_true", help="Use close views centered on Y1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new")
    args.output.mkdir(parents=True)
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    from PIL import Image, ImageDraw

    import newton.viewer  # noqa: PLC0415
    from cable_sim.data_cable import CableSurface  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer  # noqa: PLC0415

    e = ApprovedExperiment(args.preview, "cpu")
    recorded = np.load(args.run / ("live_pose.npz" if args.live else "recording.npz"))
    poses, t = (
        (recorded["body_q"], float(recorded["time_s"]))
        if args.live
        else (recorded["body_q"][-1], float(recorded["time_s"][-1]))
    )
    state = e.asset.model.state()
    state.body_q.assign(poses)
    viewer = newton.viewer.ViewerGL(headless=True, width=1440, height=900)
    viewer.set_model(e.asset.model)
    viewer.camera.near, viewer.camera.fov = 0.001, 45
    renderer = CableRenderer(viewer, e.asset, CableSurface(e.asset), render_table=False)
    center = ((e.bench.fixture_poses["Y1"][:3] + e.bench.fixture_poses["PEG"][:3]) / 2
              if "Y1" in e.bench.fixture_poses else e.bench.fixture_poses["PEG"][:3].copy())
    center[2] += 0.03
    offsets = ([0.48, -0.34, 0.50], [-0.48, -0.32, 0.50], [0.40, 0.30, 0.48])
    if args.fixture_close:
        center = e.bench.fixture_poses["Y1" if "Y1" in e.bench.fixture_poses else "PEG"][:3].copy()
        center[2] += 0.012
        offsets = ([0.09, -0.10, 0.10], [-0.10, -0.08, 0.09], [0.0, 0.0, 0.15])
    for i, offset in enumerate(offsets):
        viewer.set_camera(pos=wp.vec3(center + np.asarray(offset)))
        viewer.camera.look_at(center)
        viewer.begin_frame(t)
        viewer.log_state(state)
        e.bench.render(viewer)
        renderer.render(poses)
        viewer.end_frame()
        frame = Image.fromarray(viewer.get_frame().numpy())
        ImageDraw.Draw(frame).text((15, 15), f"recorded sim t = {t:.2f} s", fill="white", stroke_width=2, stroke_fill="black")
        frame.save(args.output / f"view_{i + 1}.png")
    viewer.close()


if __name__ == "__main__":
    main()
