# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render a fixed-end, random-plasticity Y/peg scene without stepping physics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._routing_geometry import Y_CLIP_ROOTS
from cable_sim.cable_library import CableLibrary
from cable_sim.episodes import EpisodeGenerator, _plastic_history
from cable_sim.examples.cable._routing_dynamic import DynamicArms
from cable_sim.examples.cable._routing_initialization import sample_random_placement
from cable_sim.routing import RoutingBench, RoutingLayout

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--center-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--fixed-end-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--template", default="usb_cc_60w_pvc_0p5m_black")
    parser.add_argument("--segments", type=int, default=64)
    parser.add_argument("--substeps", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--peg-only", action="store_true", help="Remove Y from the generated scene")
    args = parser.parse_args()
    if args.substeps < 1 or args.iterations < 1:
        parser.error("substeps and iterations must be positive")
    if args.output.exists():
        parser.error("output directory must not already exist")
    args.output.mkdir(parents=True)
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("LP_NUM_THREADS", "2")
    from _y_board_press_scene import contact_geometry  # noqa: PLC0415
    from PIL import Image, ImageDraw, ImageFont

    import newton  # noqa: PLC0415
    import newton.viewer  # noqa: PLC0415
    from cable_sim.data_cable import CableSurface  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer  # noqa: PLC0415

    Y_CLIP_ROOTS["Y-Clip-v1-slot3p0"] = ROOT / "src/cable_sim/assets/user_y_clip_v1_slot3p0"
    source = json.loads((ROOT / "src/cable_sim/configs/routing/y_peg_fixed_end.json").read_text())
    layout = source["layout"]
    y = next(item for item in layout["fixtures"] if item["id"] == "Y1")
    peg = next(item for item in layout["fixtures"] if item["id"] == "PEG")
    y["contact"].update(ke_N_m=18000, kd_Ns_m=15, friction=0.35)
    if y["module"] != peg["module"]:
        raise ValueError("Fixture offset calculation requires a common module")
    delta = np.asarray(peg["local_xy_m"]) - np.asarray(y["local_xy_m"])
    # The Y straight channel is local +Y. Align it with the Y-to-peg vector.
    y["yaw_deg"] = float(np.degrees(np.arctan2(delta[1], delta[0])) - 90.0) % 360
    if args.peg_only:
        layout["fixtures"] = [peg]
        layout["route"]["fixture_ids"] = ["PEG", "PEG"]
    bench = RoutingBench(RoutingLayout(layout))

    library = CableLibrary(ROOT / "src/cable_sim/configs/cable_templates")
    cable = library.load(args.template)
    cable.data["cable"]["segments"] = args.segments
    cable.data["simulation"].update(
        iterations=args.iterations,
        substeps=args.substeps,
        contact_matching="sticky",
        contact_history=True,
        rigid_body_contact_buffer_size=512,
        rigid_contact_max=8192,
        rigid_joint_linear_ke=1e6,
        rigid_joint_angular_ke=1e5,
        contact_stiffness_N_m=18000,
        contact_damping_Ns_m=15,
        friction=0.35,
        collision_gap_m=0.0002,
        contact_color_domains=["dynamic_arm0/", "dynamic_arm1/"],
    )
    plastic_seed = args.seed + 1
    history_settings = EpisodeGenerator().settings["plastic_history"]
    plastic_profile, plastic_details = _plastic_history(
        np.random.default_rng(plastic_seed), cable.data["cable"]["length_m"], history_settings
    )
    cable.data["cable"]["plasticity"].update(mode="bend", initial_plastic_curvature_profile=plastic_profile)
    center = (
        np.asarray(args.center_xy)
        if args.center_xy is not None
        else bench.fixture_poses["PEG"][:2] + np.array([0.18, 0.02]) if args.peg_only
        else (bench.fixture_poses["Y1"][:2] + bench.fixture_poses["PEG"][:2]) / 2 + [0.055, 0.035]
    )
    points, placement = sample_random_placement(
        cable, {"center_xy_m": center.tolist(), "release_clearance_m": 0.018}, seed=args.seed, board_top_m=bench.top
    )
    if args.fixed_end_xyz is not None:
        translation = np.asarray(args.fixed_end_xyz) - points[0]
        points += translation
        center += translation[:2]
        placement["resolved_points_world_m"] = points.tolist()
        placement["fixed_end_translation_m"] = translation.tolist()
    homes = [
        np.r_[[-0.25, 0.15, bench.top + 0.28], [1, 0, 0, 0]],
        np.r_[[0.24, 0.10, bench.top + 0.28], [1, 0, 0, 0]],
    ]
    arms = DynamicArms(source["robot_bases_m"], homes, openings=(0.035, 0.035))
    asset = library.create(
        cable,
        initial_points=points,
        modes=["kinematic", "dynamic"],
        ground=False,
        fixtures=[bench, arms],
        device=args.device,
    )
    arms.bind(asset.model)
    body_flags = asset.model.body_flags.numpy()
    if not body_flags[asset.plug_bodies[0]] & int(newton.BodyFlags.KINEMATIC):
        raise RuntimeError("The fixed connector is not kinematic")
    plastic = asset.state.vbd.cosserat_plastic.numpy()[asset.material_joints]
    if not np.any(np.abs(plastic) > 1e-8):
        raise RuntimeError("Random plastic history was not written to the solver state")
    if not np.allclose(asset.output.vbd.cosserat_plastic.numpy()[asset.material_joints], plastic):
        raise RuntimeError("Plastic history differs between ping-pong states")

    audit = newton.CollisionPipeline(asset.model, contact_matching="disabled", rigid_contact_max=8192)
    contacts = audit.contacts()
    audit.collide(asset.state, contacts)
    s0, s1, depth = contact_geometry(asset.model, asset.state.body_q.numpy(), contacts)
    shape_bodies = asset.model.shape_body.numpy()
    cable_bodies = asset.rod_bodies + asset.plug_bodies
    hits = []
    for fixture_id in (("PEG", "board_surface") if args.peg_only else ("Y1", "PEG", "board_surface")):
        shape = bench.shapes[fixture_id]
        mask = ((s0 == shape) & np.isin(shape_bodies[s1], cable_bodies)) | (
            (s1 == shape) & np.isin(shape_bodies[s0], cable_bodies)
        )
        hits.append({"fixture_id": fixture_id, "max_penetration_m": float(depth[mask].max(initial=0))})

    viewer = newton.viewer.ViewerGL(headless=True, width=1440, height=900)
    viewer.set_model(asset.model)
    viewer.camera.near = 0.001
    viewer.camera.fov = 48
    renderer = CableRenderer(viewer, asset, CableSurface(asset), render_table=False)
    poses = asset.state.body_q.numpy()
    look = np.r_[center, bench.top + 0.03]
    for name, offset in (("initial_oblique.png", [0.05, -0.57, 0.62]), ("initial_top.png", [0, -0.005, 0.85])):
        viewer.set_camera(pos=wp.vec3(look + np.asarray(offset)))
        viewer.camera.look_at(look)
        viewer.begin_frame(0.0)
        viewer.log_state(asset.state)
        bench.render(viewer)
        renderer.render(poses)
        viewer.end_frame()
        Image.fromarray(viewer.get_frame().numpy()).save(args.output / name)
    viewer.close()
    plan = Image.new("RGB", (1200, 1050), "#f8f8f4")
    draw = ImageDraw.Draw(plan)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    scale = 1450
    center_xy = bench.offset

    def pixel(pos):
        p = (np.asarray(pos) - center_xy) * scale
        return (int(600 + p[0]), int(550 - p[1]))

    lo, hi = bench.offset - bench.size / 2, bench.offset + bench.size / 2
    draw.rectangle((*pixel([lo[0], hi[1]]), *pixel([hi[0], lo[1]])), fill="#c5dfed", outline="#4281a2", width=3)
    draw.line([pixel(p[:2]) for p in points], fill="#202020", width=5)

    def marker(pos, color, label, text_offset=(12, -14)):
        x, y_pos = pixel(pos)
        draw.ellipse((x - 8, y_pos - 8, x + 8, y_pos + 8), fill=color, outline="white", width=2)
        draw.text((x + text_offset[0], y_pos + text_offset[1]), label, fill=color, font=font, stroke_width=3, stroke_fill="#f8f8f4")

    peg_pos = bench.fixture_poses["PEG"][:2]
    if not args.peg_only:
        y_pos = bench.fixture_poses["Y1"][:2]
        direction = delta / np.linalg.norm(delta)
        draw.line((pixel(y_pos), pixel(y_pos + direction * 0.055)), fill="#812798", width=5)
        marker(y_pos, "#812798", "Y")
    marker(peg_pos, "#9b6500", "Routing")
    marker(points[0, :2], "#c62323", "Fixed end 0", (-165, 20))
    marker(points[-1, :2], "#168234", "Free end 1", (12, -24))
    draw.text((55, 35), "Initial state: top view, no simulation", fill="#202020", font=font)
    if not args.peg_only:
        draw.text((55, 985), "Purple line: Y channel toward routing fixture", fill="#812798", font=font)
    plan.save(args.output / "initial_plan.png")
    np.savez_compressed(
        args.output / "initial_state.npz",
        body_q=asset.state.body_q.numpy(),
        body_qd=asset.state.body_qd.numpy(),
        cosserat_plastic=asset.state.vbd.cosserat_plastic.numpy(),
    )
    library.save(cable, args.output / "cable.json")
    (args.output / "scene.json").write_text(json.dumps(source, indent=2) + "\n")
    report = {
        "physics_steps": 0,
        "held_end": None,
        "fixed_end": 0,
        "fixed_end_mode": "kinematic connector",
        "fixed_connector_body_flags": int(body_flags[asset.plug_bodies[0]]),
        "fixed_end_position_m": points[0].tolist(),
        "template": args.template,
        "length_m": cable.data["cable"]["length_m"],
        "radius_m": cable.data["cable"]["radius_m"],
        "segments": len(asset.rod_bodies),
        "y_fixture_asset": None if args.peg_only else y["asset"],
        "y_yaw_deg": None if args.peg_only else y["yaw_deg"],
        "y_position_m": None if args.peg_only else bench.fixture_poses["Y1"][:3].tolist(),
        "peg_position_m": bench.fixture_poses["PEG"][:3].tolist(),
        "y_to_peg_distance_m": None if args.peg_only else float(np.linalg.norm(delta)),
        "placement_seed": args.seed,
        "placement_center_xy_m": center.tolist(),
        "placement": placement,
        "plastic_seed": plastic_seed,
        "plastic_history": plastic_details,
        "plastic_joint_max_rad": float(np.max(np.abs(plastic))),
        "initial_fixture_penetration": hits,
        "solver": {"substeps": args.substeps, "iterations": args.iterations},
        "initial_note": "Sampled placement above the board, ungrasped and not settled; no physics has been stepped.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("physics_steps", "template", "length_m", "fixed_end_position_m", "y_yaw_deg", "plastic_joint_max_rad")}))


if __name__ == "__main__":
    main()
