# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check a free cable face hitting the basket, independently of robot control."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.data_cable import CableAsset
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.scissors import ScissorTool


class BasketFixture:
    def build(self, builder, _cfg):
        CollectionBasket().build(builder, builder.ShapeConfig(is_visible=False, mu=0.65))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("../runs/ten_cable_cut/random_initial/episode.json"))
    parser.add_argument("--output", type=Path, default=Path("../runs/ten_cable_cut/bare_impact_validation.json"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    episode = EpisodeRecord.load(args.initial)
    config = episode.config(episode.data["wires"][2])
    original_length = config.data["cable"]["length_m"]
    h = original_length / config.data["cable"]["segments"]
    cut_s = 0.5929446135668363
    lengths = np.r_[29 * h - cut_s, np.full(16, h)]
    config.data["cable"].update(length_m=float(lengths.sum()), segments=len(lengths))
    config.data["cable"]["reference"]["natural_curvature_per_m"] = [0, 0, 0]
    nodes = np.c_[np.full(18, -0.82), np.full(18, -0.20), 0.755 + np.r_[0, np.cumsum(lengths)]]
    rows = []
    for substeps in (24, 128, 256):
        asset = CableAsset(
            config,
            nodes,
            ground=False,
            device=args.device,
            tools=[ScissorTool(mount_pose=(0, 0, -20, 0, 0, 0, 1))],
            fixtures=[BasketFixture()],
            use_graph=True,
        )
        # Initial test boundary: one free material face and one original plug.
        # No test body state is changed after the first integration step.
        asset.builder.joint_enabled[asset.endpoint_joints[0]] = False
        for shape in asset.plug_shapes[0]:
            asset.builder.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        asset.builder.body_flags[asset.plug_bodies[0]] = int(newton.BodyFlags.KINEMATIC)
        asset._build_runtime(args.device)
        bodies = [*asset.rod_bodies, asset.plug_bodies[1]]
        initial_height = float(asset.state.body_q.numpy()[bodies, 2].mean())
        peak_speed, minimum_height = 0.0, 10.0
        for step in range(round(0.75 * 60 * substeps)):
            asset.state.clear_forces()
            asset.step(1 / (60 * substeps))
            if step % substeps == 0:
                poses = asset.state.body_q.numpy()[bodies]
                speeds = np.linalg.norm(asset.state.body_qd.numpy()[bodies, :3], axis=1)
                peak_speed = max(peak_speed, float(speeds.max()))
                minimum_height = min(minimum_height, float(poses[:, 2].min()))
        final_centroid = asset.state.body_q.numpy()[bodies, :3].mean(0)
        gravity_moved = initial_height - final_centroid[2] > 0.20
        row = {
            "substeps": substeps,
            "max_speed_m_s": peak_speed,
            "min_center_z_m": minimum_height,
            "final_centroid_m": final_centroid.tolist(),
            "gravity_moved": bool(gravity_moved),
            "stable": bool(gravity_moved and peak_speed < 5 and minimum_height >= CollectionBasket.floor - 0.002),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(
        json.dumps({"mode": "Controlled bare-face impact; no robot task success claim.", "rows": rows}, indent=2) + "\n"
    )
    if not rows[1]["stable"]:
        raise SystemExit("The selected 128-substep impact setting did not pass.")


if __name__ == "__main__":
    main()
