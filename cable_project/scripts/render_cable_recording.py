# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render one recorded material-response scene in a fresh GL process.

Replays unmodified simulation poses; never integrates or interpolates them.
Use one process per recording so GL resources cannot leak across contexts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface
from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter
from cable_sim.examples.cable.example_data_cable import initial_path


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = json.loads(args.recording.read_text())
    config = CableAssetConfig(report["config"])
    name = report["case"]
    n = config.data["cable"]["segments"]
    if name == "drop":
        points, _, _ = initial_path(config, "drop")
    else:
        points = np.zeros((n + 1, 3))
        points[:, 0] = np.linspace(0, config.data["cable"]["length_m"], n + 1)
        points[:, 2] = 0.8
    asset = CableAsset(config, points, device=args.device, ground=name == "drop")
    with np.load(args.recording.with_suffix(".npz"), allow_pickle=False) as data:
        poses, times = data["poses"], data["times"]
    if poses.shape[1:] != (asset.model.body_count, 7):
        raise ValueError("Recorded poses do not match the configured cable.")
    viewer = newton.viewer.ViewerGL(headless=True, width=1920, height=1080)
    viewer.set_model(asset.model)
    viewer.show_collision = False
    if name == "drop":
        eye, target, fov = (0.36, -0.55, 0.51), (0, -0.02, 0.055), 36
    elif name == "swing":
        eye, target, fov = (0.12, -1.85, 0.72), (0.04, 0, 0.50), 37
    else:
        eye, target, fov = (0.40, -0.85, 1.02), (0.29, 0, 0.80), 28
    viewer.set_camera(pos=wp.vec3(eye))
    viewer.camera.fov, viewer.camera.near = fov, 0.001
    viewer.camera.look_at(target)
    renderer = CableRenderer(viewer, asset, CableSurface(asset))
    writer = VideoWriter(args.video, 60, executable=args.ffmpeg)
    try:
        for i, (q, time) in enumerate(zip(poses, times, strict=True)):
            asset.state.body_q.assign(q)
            viewer.begin_frame(float(time))
            viewer.log_state(asset.state)
            renderer.render(q)
            viewer.end_frame()
            frame = viewer.get_frame().numpy()
            writer.write(frame)
            if i in (0, 60, 180, len(poses) - 1):
                Image.fromarray(frame).save(args.video.with_name(f"{args.video.stem}_{i:04d}.png"))
    finally:
        writer.close()
        viewer.close()
    metadata = {
        "recording": str(args.recording.resolve()),
        "recording_sha256": hashlib.sha256(args.recording.with_suffix(".npz").read_bytes()).hexdigest(),
        "frame_count": len(poses),
        "mode": "Unmodified recorded poses, full materials, no collision proxies or debug views",
    }
    args.video.with_suffix(".render.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
