# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise routing integration and measure the actual saved simulation skin.

Each case runs in its own process so GL/CUDA model resources have a bounded
lifetime. Geometry tests live in cable_sim.tests.test_routing.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._routing_geometry import cad_mesh, mesh_clearance
from cable_sim.examples.cable.example_cable_routing import Example
from cable_sim.routing import RoutingLayout


def surface_metrics(example, poses):
    """Measure rendered skin and original plug proxies against fixed surfaces."""
    example.skin.update(poses)
    cable_points = example.skin.points
    plug_points, plug_radii = [], []
    for end, spec in enumerate(example.asset.specs):
        body = poses[example.asset.plug_bodies[end]]
        for proxy in spec["collision"]:
            points, radii = proxy_samples(proxy)
            plug_points.extend(body[:3] + rotate(body[3:], points))
            plug_radii.extend(radii)
    points = np.vstack((cable_points, plug_points))
    radii = np.r_[np.zeros(len(cable_points)), plug_radii]
    minimum = {"board": 1.0, "fixture": 1.0, "table": 1.0}
    witnesses = {}
    for label, name, pose, _material, _contact in example.bench.visuals:
        mesh = cad_mesh(name)
        local = rotate(inverse(pose[3:]), points - pose[:3])
        lower, upper = mesh.vertices.min(0), mesh.vertices.max(0)
        nearby = np.all(local >= lower - radii[:, None] - 0.001, axis=1) & np.all(
            local <= upper + radii[:, None] + 0.001, axis=1
        )
        if not nearby.any():
            continue
        gap = mesh_clearance(name, local[nearby]) - radii[nearby]
        kind = "board" if label.startswith("M") else "fixture"
        value = float(gap.min())
        if value < minimum[kind]:
            minimum[kind] = value
            witnesses[kind] = {"asset": label, "world_point_m": points[np.flatnonzero(nearby)[gap.argmin()]].tolist()}
    center, half = example.bench.boxes[0][1:3]
    delta = np.abs(points - center) - half
    distance = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(1), 0) - radii
    minimum["table"] = float(distance.min())
    return {"max_penetration_m": {k: max(0.0, -v) for k, v in minimum.items()}, "witnesses": witnesses}


class _UI:
    """Exercise every editor widget and route button through the real callback."""

    def __init__(self, button=""):
        self.clicked = button

    def text(self, value):
        pass

    text_wrapped = text

    def same_line(self):
        pass

    def collapsing_header(self, label):
        return True

    def button(self, label):
        return label == self.clicked

    def combo(self, label, value, choices):
        return False, value

    def checkbox(self, label, value):
        return False, value

    def input_float(self, label, value):
        return False, value

    input_int = input_float
    input_text = input_float
    color_edit3 = input_float

    def slider_float(self, label, value, lower, upper):
        return False, value


def controls(example):
    """Exercise real picking, reset, layout persistence, and intact cable topology."""
    from PIL import Image

    example.gui(_UI())
    switched = ["usb_ac_usb2_1m_white", "hdmi_18gbps_1m_black", "cat6_utp_2m_yellow", "schuko_c13_2m_black"]
    for identity in switched:
        example._switch(asset_id=identity, mode="initial")
        if example.asset.config.data["id"] != identity:
            raise AssertionError("Live product switching did not load the selected library asset.")
        example.render()
        Image.fromarray(example.viewer.get_frame().numpy()).save(example.output / f"live_{identity}.png")
    initial = example.state.body_q.numpy().copy()
    body = example.asset.rod_bodies[len(example.asset.rod_bodies) // 2]
    point = initial[body, :3]
    example.pick(example.state, wp.vec3(point + np.array([0, 0, 0.15])), wp.vec3(0, 0, -1))
    if not example.picking.is_picking():
        raise AssertionError("Existing ray picking did not select the cable.")
    picked = int(example.picking.pick_body.numpy()[0])
    if picked not in example.asset.rod_bodies + example.asset.plug_bodies:
        raise AssertionError("Picking selected a fixed bench part.")
    settings = example.picking.pick_state.numpy()
    settings["picking_target_world"] += np.array([0.02, 0, 0.04])
    example.picking.pick_state.assign(settings)
    example._advance(6)
    motion = float(np.linalg.norm(example.state.body_q.numpy()[picked, :3] - initial[picked, :3]))
    if motion < 1e-5:
        raise AssertionError("Picked cable did not respond to the existing mouse spring.")
    example._release_mouse()
    example.reset_instances()
    np.testing.assert_allclose(example.state.body_q.numpy(), initial, atol=3e-5)
    count = len(example.layout.data["fixtures"])
    example.gui(_UI("Duplicate fixture"))
    if len(example.layout.data["fixtures"]) != count + 1:
        raise AssertionError("Duplicate button did not add a fixture.")
    example.selected_fixture = count
    extra = example.layout.data["fixtures"][-1]
    extra.update(module=[0, 0], hole=[8, 8], yaw_deg=90)
    example.layout.data["table"]["height_m"] = 0.81
    example.gui(_UI("Apply layout and reset"))
    identity = extra["id"]
    np.testing.assert_allclose(rotate(example.bench.fixture_poses[identity][3:], [1, 0, 0]), [0, 1, 0], atol=1e-7)
    example.gui(_UI("Save layout"))
    saved = RoutingLayout.load(example.layout_path)
    if saved.data != example.layout.data:
        raise AssertionError("Saved layout differs from the current editor.")
    example.gui(_UI("Delete fixture"))
    example.gui(_UI("Reload layout"))
    if len(example.layout.data["fixtures"]) != count + 1 or example.bench.height != 0.81:
        raise AssertionError("Reload did not restore the saved fixture and table height.")
    if example.asset.tools:
        raise AssertionError("Routing must not register cutting tools.")
    example.render()
    return {
        "live_gl_preset_switches": switched,
        "mouse_drag_displacement_m": motion,
        "reset": True,
        "add_rotate_delete_save_reload": True,
        "no_cutting_tools": True,
    }


def case(args):
    """Run a preset, controls, or raw-recording inspection."""
    output = args.output / args.case
    output.mkdir(parents=True, exist_ok=True)
    is_controls = args.case == "controls"
    is_recording = args.case == "recording"
    options = [
        "--viewer",
        "gl" if is_controls else "null",
        "--headless",
        "--num-frames",
        "1",
        "--settle-seconds",
        "0" if is_recording else "0.1",
        "--output",
        str(output),
        "--state",
        "target" if is_recording else "initial",
    ]
    if not is_recording:
        options += ["--segments", "96"]
    if not is_controls and not is_recording:
        options += ["--asset", args.case]
    settings = Example.create_parser().parse_args(options)
    viewer = newton.viewer.ViewerGL(headless=True) if is_controls else newton.viewer.ViewerNull()
    started = time.perf_counter()
    example = Example(viewer, settings)
    try:
        if is_controls:
            result = controls(example)
        elif is_recording:
            result = {"sampled_frames": {}}
            with np.load(args.recording, allow_pickle=False) as archive:
                keys = sorted(archive.files)
                for index in sorted({0, len(keys) // 4, len(keys) // 2, 3 * len(keys) // 4, len(keys) - 1}):
                    result["sampled_frames"][str(index)] = surface_metrics(example, archive[keys[index]])
            result["recorded_frame_count"] = len(keys)
        else:
            for _ in range(18):
                example.step()
            example.test_final()
            result = surface_metrics(example, example.state.body_q.numpy())
            result["product_length_m"] = example.asset.config.data["cable"]["length_m"]
            result["product_diameter_m"] = example.asset.config.data["cable"]["radius_m"] * 2
            result["no_cutting_tools"] = not example.asset.tools
        result["wall_seconds"] = time.perf_counter() - started
        (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"case": args.case, **result}), flush=True)
        records = result.get("sampled_frames", {"final": result}).values()
        for row in records:
            if "max_penetration_m" in row and max(row["max_penetration_m"].values()) > 0.0015:
                raise AssertionError(f"Over 1.5 mm surface penetration in {args.case}: {row}")
    finally:
        viewer.close()
        example.save_report()


def main():
    """Run cases independently and write a machine-readable acceptance result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, default=Path("../runs/cable_routing/validation"))
    parser.add_argument("--recording", type=Path, default=Path("../runs/cable_routing/final/demo/recording.npz"))
    args = parser.parse_args()
    if args.case:
        case(args)
        return
    presets = RoutingLayout.load().data["cable"]["presets"]
    cases = [*presets, "controls", "recording"]
    args.output.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    for name in cases:
        with (args.output / f"{name}.log").open("w") as log:
            command = [
                sys.executable,
                __file__,
                "--case",
                name,
                "--output",
                str(args.output),
                "--recording",
                str(args.recording),
            ]
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        outcomes[name] = result.returncode == 0
        print(name, "PASS" if result.returncode == 0 else "FAIL", flush=True)
    (args.output / "summary.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    if not all(outcomes.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
