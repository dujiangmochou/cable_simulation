# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test whether two low friction grippers can seat cable by horizontal pulling.

Run with ``uv run --no-sync python scripts/probe_fixture_horizontal_pull.py``.
This is an experimental component scene with dynamic linear-stage grippers,
not a robot-arm demonstration or a calibrated model of jacket compression.
"""

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import rotate
from cable_sim._fixture_z_profile import apply_profile, load_profile
from cable_sim._routing_geometry import cad_mesh, rod_channel_span
from cable_sim.data_cable import CableAsset, CableAssetConfig, CableSurface, _cpu_graphs_available
from cable_sim.examples.cable._routing_contact import CableContactCore


def section(asset, poses, y_plane=0.0):
    """Intersect rod centre lines and their finite, physically stretched joints."""
    centers = poses[asset.rod_bodies, :3]
    direction = rotate(poses[asset.rod_bodies, 3:], [0, 0, 1])
    halves = np.asarray(asset.lengths)[:, None] * direction / 2
    ends = np.stack((centers - halves, centers + halves), axis=1).reshape(-1, 3)
    hits = []
    for i, (start, end) in enumerate(itertools.pairwise(ends)):
        if i % 2 and np.linalg.norm(end - start) > 0.002:
            continue
        if abs(end[1] - start[1]) < 1e-10:
            continue
        u = (y_plane - start[1]) / (end[1] - start[1])
        if 0 <= u <= 1:
            point = start + (end - start) * u
            if abs(point[0]) < 0.020:
                hits.append(point)
    return None if not hits else min(hits, key=lambda p: abs(p[0])).tolist()

@wp.kernel(enable_backward=False)
def motors(
    bodies: wp.array[int],
    dofs: wp.array[int],
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    goals: wp.array[float],
    effort: wp.array[float],
):
    side = wp.tid()
    sign = float(2 * side - 1)
    k = side * 3
    carrier = bodies[k]
    travel = sign * wp.transform_get_translation(poses[carrier])[1] - goals[0]
    speed = sign * velocity[carrier][1]
    # Hold the horizontal origin while closing, then ramp outward force.
    if goals[3] < 0.5:
        force = -2000.0 * travel - 8.0 * speed
    else:
        force = goals[1] - 5.0 * speed
    effort[dofs[k]] = wp.clamp(force, -10.0, 10.0)
    for finger in range(2):
        b = bodies[k + 1 + finger]
        direction = float(2 * finger - 1)
        opening = direction * wp.transform_get_translation(poses[b])[0] - 0.008
        speed_x = direction * velocity[b][0]
        force_x = -goals[2] - 2.0 * speed_x
        if goals[4] > 0.5:
            force_x = 1500.0 * (0.008 - opening) - 6.0 * speed_x
        effort[dofs[k + 1 + finger]] = wp.clamp(force_x, -10.0, 10.0)


class Station:
    """Constrain carriage Z mechanically; expose only horizontal actuator DOFs."""

    def __init__(self, distance, height):
        self.distance, self.height = distance, height

    def build(self, builder, cfg):
        cfg = cfg.copy()
        cfg.is_visible = True
        self.fixture = builder.add_shape_mesh(-1, mesh=cad_mesh("Y-Clip"), cfg=cfg, color=(0.65, 0.67, 0.72))
        self.table = builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0, 0, -0.01)),
            hx=0.12,
            hy=0.23,
            hz=0.01,
            cfg=cfg,
            color=(0.20, 0.39, 0.51),
        )
        self.bodies, self.joints = [], []
        for side, sign in enumerate((-1, 1)):
            origin = wp.vec3(0, sign * self.distance, self.height)
            carrier = builder.add_link(
                xform=wp.transform(origin),
                mass=0.05,
                inertia=wp.diag(wp.vec3(2e-6)),
                lock_inertia=True,
                label=f"gripper{side}/carrier",
            )
            joint = builder.add_joint_prismatic(
                -1,
                carrier,
                parent_xform=wp.transform(origin),
                axis=wp.vec3(0, sign, 0),
                target_ke=0,
                target_kd=0,
                limit_lower=-0.005,
                limit_upper=0.035,
            )
            joints = [joint]
            self.bodies.append(carrier)
            self.joints.append(joint)
            builder.add_shape_box(
                carrier,
                xform=wp.transform(wp.vec3(0, 0, 0.023)),
                hx=0.023,
                hy=0.010,
                hz=0.007,
                cfg=cfg,
                color=(0.80, 0.82, 0.85),
            )
            finger_cfg = cfg.copy()
            finger_cfg.mu = 0.8
            for direction in (-1, 1):
                jaw = builder.add_link(
                    xform=wp.transform(origin + wp.vec3(direction * 0.008, 0, 0)),
                    mass=0.020,
                    inertia=wp.diag(wp.vec3(2e-7)),
                    lock_inertia=True,
                    label=f"gripper{side}/jaw{direction}",
                )
                # Short tips reach a table-supported cable without intersecting the table.
                builder.add_shape_box(jaw, hx=0.004, hy=0.006, hz=0.0025, cfg=finger_cfg, color=(0.28, 0.30, 0.33))
                builder.add_shape_box(
                    jaw,
                    xform=wp.transform(wp.vec3(direction * 0.005, 0, 0.010)),
                    hx=0.002,
                    hy=0.006,
                    hz=0.010,
                    cfg=cfg,
                    color=(0.7, 0.72, 0.76),
                )
                j = builder.add_joint_prismatic(
                    carrier,
                    jaw,
                    parent_xform=wp.transform(wp.vec3(direction * 0.008, 0, 0)),
                    axis=wp.vec3(direction, 0, 0),
                    target_ke=0,
                    target_kd=0,
                    limit_lower=-0.006,
                    limit_upper=0.010,
                )
                self.bodies.append(jaw)
                self.joints.append(j)
                joints.append(j)
            builder.add_articulation(joints)


def build_scene(args):
    """Place free cable tails on the table and the midpoint over the CAD mouth."""
    station = Station(args.grip_distance_m, args.grip_height_m)
    y = np.linspace(-0.14, 0.14, args.segments + 1)
    u = np.clip(1 - np.abs(y) / (args.grip_distance_m - 0.015), 0, 1)
    z = 0.0032 + 0.024 * u * u * (3 - 2 * u)
    points = np.column_stack((np.zeros_like(y), y, z))
    config = CableAssetConfig.load()
    config.data["cable"].update(
        length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), segments=args.segments
    )
    config.data["cable"]["surface"]["color"] = [0.95, 0.32, 0.04]
    config.data["cable"]["internal_friction"].update(curvature_envelope_per_m=0, transition_curvature_per_m=0)
    config.data["simulation"].update(
        iterations=args.iterations,
        substeps=getattr(args, "substeps", 16),
        contact_matching="sticky",
        contact_history=True,
        contact_history_retention=1.0,
        rigid_body_contact_buffer_size=512,
        rigid_contact_max=1024,
        rigid_joint_linear_ke=1e6,
        rigid_joint_angular_ke=1e5,
        contact_stiffness_N_m=args.contact_ke,
        contact_damping_Ns_m=15,
        friction=0.35,
        collision_gap_m=0.0002,
    )
    z_path = getattr(args, "z_config", None)
    profile, source_hash = load_profile(z_path) if z_path else (None, None)
    fixtures = [station]
    if profile:
        # Robot pads/table keep Z's 18000 N/m; only jacket and Y use the soft law.
        config.data["simulation"]["contact_stiffness_N_m"] = 18000
        core = profile["cable_contact_core"]
        fixtures.append(CableContactCore(core["radius_m"], core["stiffness_N_m"]))
    asset = CableAsset(config, points, modes=["dynamic", "dynamic"], fixtures=fixtures, ground=False, device="cpu")
    asset.fixture_z_profile = (
        None
        if not profile
        else {
            "source": str(z_path),
            "sha256": source_hash,
            **apply_profile(asset, profile, [station.fixture]),
        }
    )
    return asset, station


def observe(asset, station, previous):
    """Read contact forces [N] and depth; a downward clamp load is not a seating certificate."""
    poses = asset.state.body_q.numpy()
    c = asset.contacts
    n = int(c.rigid_contact_count.numpy()[0])
    sb = asset.model.shape_body.numpy()
    s0, s1 = c.rigid_contact_shape0.numpy()[:n], c.rigid_contact_shape1.numpy()[:n]
    b0, b1 = sb[s0], sb[s1]
    w0, w1 = np.isin(b0, asset.rod_bodies), np.isin(b1, asset.rod_bodies)
    # Reconstruct the complete final contact force, including compliance and damping.
    dt = 1 / (60 * getattr(asset, "fixture_substeps", 16))
    _, _, _, _, force, _ = asset.solver.collect_rigid_contact_forces(asset.state.body_q, previous, c, dt)
    lam = force.numpy()[:n]
    normal = c.rigid_contact_normal.numpy()[:n]
    loads = np.maximum(0, np.sum(lam * normal, axis=1))
    forces, jaw_loads = [], []
    for side in range(2):
        ids = station.bodies[side * 3 + 1 : side * 3 + 3]
        j0, j1 = np.isin(b0, ids), np.isin(b1, ids)
        forces.append((-lam[w0 & j1].sum(axis=0) + lam[w1 & j0].sum(axis=0)).tolist())
        jaw_loads.append([float(loads[(w0 & (b1 == j)) | (w1 & (b0 == j))].sum()) for j in ids])
    fixture_pair = (w0 & (s1 == station.fixture)) | (w1 & (s0 == station.fixture))
    fixture_force = -lam[w0 & (s1 == station.fixture)].sum(axis=0) + lam[w1 & (s0 == station.fixture)].sum(axis=0)
    witness = []
    for ids, local in ((b0, c.rigid_contact_point0), (b1, c.rigid_contact_point1)):
        world = local.numpy()[:n].copy()
        moving = ids >= 0
        world[moving] = poses[ids[moving], :3] + rotate(poses[ids[moving], 3:], world[moving])
        witness.append(world)
    gap = np.sum((witness[1] - witness[0]) * normal, axis=1)
    gap -= c.rigid_contact_margin0.numpy()[:n] + c.rigid_contact_margin1.numpy()[:n]
    tangents = rotate(poses[asset.rod_bodies, 3:], [0, 0, 1])
    span = rod_channel_span(poses[asset.rod_bodies, :3], tangents, asset.lengths)
    return {
        "center_m": section(asset, poses),
        "channel_span_seated": span is not None,
        "grip_points_m": [section(asset, poses, float(poses[station.bodies[k], 1])) for k in (0, 3)],
        "carriage_yz_m": poses[np.asarray(station.bodies)[[0, 3]], 1:3].tolist(),
        "wire_force_from_grippers_N": forces,
        "outward_tension_N": [-forces[0][1], forces[1][1]],
        "net_downward_gripper_force_N": float(-forces[0][2] - forces[1][2]),
        "fixture_force_on_wire_N": fixture_force.tolist(),
        "jaw_normal_N": jaw_loads,
        "fixture_normal_load_N": float(loads[fixture_pair].sum()),
        "fixture_penetration_m": float(np.maximum(0, -gap[fixture_pair]).max(initial=0)),
    }


def run(args, force, name):
    """Simulate with joint forces only and save measured states without pose editing."""
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    asset, station = build_scene(args)
    substeps = getattr(args, "substeps", 16)
    dt = 1 / (60 * substeps)
    asset.fixture_substeps = substeps
    bodies = wp.array(station.bodies, dtype=int, device="cpu")
    dofs = wp.array(asset.model.joint_qd_start.numpy()[station.joints], dtype=int, device="cpu")
    goals = wp.array([args.grip_distance_m, 0, args.jaw_force_n, 0, 0], dtype=float, device="cpu")
    control = asset.model.control()
    initial_flags = asset.model.body_flags.numpy().copy()
    initial_mass = asset.model.body_mass.numpy().copy()
    previous = wp.empty_like(asset.state.body_q)

    def step():
        asset.state.clear_forces()
        wp.copy(previous, asset.solver.body_q_prev)
        wp.launch(
            motors,
            2,
            inputs=[bodies, dofs, asset.state.body_q, asset.state.body_qd, goals],
            outputs=[control.joint_f],
            device="cpu",
        )
        asset.solver.step(asset.state, asset.output, control, None, dt)
        asset.state, asset.output = asset.output, asset.state

    # Warmup and capture execute real settling steps, recorded separately in the report.
    for _ in range(substeps):
        step()
    rows, recording, velocities = [], [], []
    graph = None
    if _cpu_graphs_available():
        with wp.ScopedCapture(device="cpu") as capture:
            for _ in range(substeps):
                step()
        graph = capture.graph
    for frame in range(round(args.seconds * 60)):
        t = frame / 60
        opened = t >= 8
        phase = (
            "close and settle"
            if t < 2
            else "horizontal pull"
            if t < 6
            else "hold tension"
            if t < 8
            else "open jaws; retention"
        )
        ramp = np.clip((t - 2) / 4, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        goals.assign(
            [args.grip_distance_m, force * ramp if not opened else 0, args.jaw_force_n, float(t >= 2), float(opened)]
        )
        if graph is None:
            for _ in range(substeps):
                step()
        else:
            wp.capture_launch(graph)
        poses, velocity = asset.state.body_q.numpy(), asset.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise RuntimeError("Nonfinite physical state")
        row = observe(asset, station, previous)
        row.update(time_s=(frame + 1) / 60, phase=phase, pull_command_N=float(force * ramp if not opened else 0))
        rows.append(row)
        if frame % 60 == 0:
            print(name, json.dumps(row), flush=True)
        if frame % 2 == 1:
            recording.append(poses.copy())
            velocities.append(velocity.copy())
    pulling = [r for r in rows if 6 <= r["time_s"] < 8]
    released = [r for r in rows if r["time_s"] >= 9]
    summary = {
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("output", "replay")
        },
        "z_profile": asset.fixture_z_profile,
        "scope": "Dynamic contact grippers on horizontal linear stages; fixed Y CAD; free cable and connector ends.",
        "pull_command_N": force,
        "grip_height_m": args.grip_height_m,
        "mean_hold_tension_N": np.mean([r["outward_tension_N"] for r in pulling], axis=0).tolist() if pulling else None,
        "mean_hold_downward_gripper_force_N": float(np.mean([r["net_downward_gripper_force_N"] for r in pulling]))
        if pulling
        else None,
        "mean_hold_center_height_m": float(np.mean([r["center_m"][2] for r in pulling if r["center_m"] is not None]))
        if pulling
        else None,
        "seated_during_pull": any(r["channel_span_seated"] for r in rows if 2 < r["time_s"] < 8),
        "retained_after_release": bool(released and all(r["channel_span_seated"] for r in released)),
        "mean_hold_fixture_vertical_force_N": float(np.mean([r["fixture_force_on_wire_N"][2] for r in pulling]))
        if pulling
        else None,
        "maximum_fixture_penetration_m": max(r["fixture_penetration_m"] for r in rows),
        "maximum_carriage_height_error_m": float(
            np.max(np.abs(np.asarray([r["carriage_yz_m"] for r in rows])[:, :, 1] - args.grip_height_m))
        ),
        "dynamic_flags_unchanged": bool(np.array_equal(initial_flags, asset.model.body_flags.numpy())),
        "masses_unchanged": bool(np.array_equal(initial_mass, asset.model.body_mass.numpy())),
        "dt_s": dt,
        "warmup_s": substeps * (1 if graph is None else 2) * dt,
        "limitations": "Illustrative material and friction; penalty overlap is not a resolved jacket deformation model. Channel certificate tests centerline only; interpret with overlap. No calibrated insertion-force claim.",
        "final": rows[-1],
    }
    (out / "report.json").write_text(json.dumps({**summary, "history": rows}, indent=2) + "\n")
    (out / "cable.json").write_text(json.dumps(asset.config.data, indent=2) + "\n")
    np.savez_compressed(out / "states.npz", poses=recording, velocities=velocities)
    if args.render:
        # Some EGL backends cannot recreate a viewer after its first context closes.
        command = [sys.executable, str(Path(__file__).resolve()), "--replay", str(out)]
        if args.ffmpeg:
            command.extend(["--ffmpeg", args.ffmpeg])
        subprocess.run(command, check=True)
    return summary


def render(args, asset, rows, recording, out):
    """Render the recorded physical poses, including a side camera for depth."""
    import pyglet
    from PIL import Image, ImageDraw

    pyglet.options["headless"] = True
    import newton.viewer  # noqa: PLC0415
    from cable_sim.examples.cable._data_cable_render import CableRenderer, VideoWriter  # noqa: PLC0415

    viewer = newton.viewer.ViewerGL(headless=True, width=640, height=480)
    viewer.set_model(asset.model)
    viewer.camera.near = 0.001
    renderer = CableRenderer(viewer, asset, CableSurface(asset), render_table=False)
    frames = []
    executable = args.ffmpeg or os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    writer = VideoWriter(out / "horizontal_pull.mp4", 10, executable=executable) if executable else None
    try:
        for i in range(0, len(recording), 3):
            pose = recording[i]
            row = rows[i * 2 + 1]
            panels = []
            for camera in ((0.20, -0.23, 0.19), (0.24, 0, 0.065)):
                viewer.set_camera(pos=wp.vec3(*camera))
                viewer.camera.look_at((0, 0, 0.012))
                asset.state.body_q.assign(pose)
                viewer.begin_frame(row["time_s"])
                viewer.log_state(asset.state)
                renderer.render(pose)
                viewer.end_frame()
                panels.append(Image.fromarray(viewer.get_frame().numpy()).convert("RGB"))
            image = Image.new("RGB", (1280, 530), (23, 29, 38))
            image.paste(panels[0], (0, 0))
            image.paste(panels[1], (640, 0))
            draw = ImageDraw.Draw(image)
            z = "missing" if row["center_m"] is None else f"{1000 * row['center_m'][2]:.2f} mm"
            draw.text((12, 485), f"t={row['time_s']:.2f}s | {row['phase']} | middle z={z}", fill="white")
            draw.text(
                (12, 505),
                f"pull L/R={row['outward_tension_N'][0]:.2f}/{row['outward_tension_N'][1]:.2f} N | downward={row['net_downward_gripper_force_N']:.3f} N | seated={row['channel_span_seated']}",
                fill=(250, 204, 130),
            )
            frames.append(image)
            if writer:
                writer.write(np.asarray(image))
        for i, label in ((0, "initial"), (min(65, len(frames) - 1), "pull"), (-1, "released")):
            frames[i].save(out / f"{label}.png")
        frames[0].save(out / "horizontal_pull.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
        (out / "render.json").write_text(
            json.dumps(
                {
                    "source_recording_sha256": hashlib.sha256((out / "states.npz").read_bytes()).hexdigest(),
                    "renderer_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "pose_processing": "Unmodified recorded physical poses; no interpolation or reintegration.",
                    "fps": 10,
                    "frame_count": len(frames),
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        if writer:
            writer.close()
        viewer.close()


def main():
    """Compare external pull with the same low-grip, gravity-only control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/fixture_horizontal_pull"))
    parser.add_argument("--pull-force-n", type=float, default=1.5)
    parser.add_argument("--jaw-force-n", type=float, default=2)
    parser.add_argument("--grip-distance-m", type=float, default=0.07)
    parser.add_argument("--grip-height-m", type=float, default=0.0032)
    parser.add_argument("--contact-ke", type=float, default=18000)
    parser.add_argument("--segments", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=48)
    parser.add_argument("--substeps", type=int, default=16)
    parser.add_argument("--z-config", type=Path, help="Load Z-harness jacket, core and resolution parameters")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--ffmpeg", help="Optional ffmpeg executable for an MP4 alongside the GIF")
    parser.add_argument("--replay", type=Path, help="Render a saved trial directory without integrating physics")
    args = parser.parse_args()
    if args.replay:
        report = json.loads((args.replay / "report.json").read_text())
        replay_args = argparse.Namespace(**report["settings"])
        replay_args.ffmpeg = args.ffmpeg
        asset, _ = build_scene(replay_args)
        with np.load(args.replay / "states.npz", allow_pickle=False) as saved:
            render(replay_args, asset, report["history"], saved["poses"], args.replay)
        return
    for name in ("pull_force_n", "jaw_force_n", "grip_distance_m", "grip_height_m", "contact_ke", "seconds"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    if (
        args.segments < 16
        or args.iterations < 1
        or args.substeps < 2
        or args.substeps % 2
        or not 0.04 <= args.grip_distance_m <= 0.10
        or args.grip_height_m < 0.0026
    ):
        parser.error("Require segments >= 16, iterations >= 1, distance in [0.04, 0.10] and height >= 0.0026 m")
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    (args.output / "source.py").write_bytes(source)
    results = {"pull": run(args, args.pull_force_n, "pull")}
    if not args.skip_control:
        results["no_pull"] = run(args, 0, "no_pull")
    results["source_sha256"] = hashlib.sha256(source).hexdigest()
    (args.output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
