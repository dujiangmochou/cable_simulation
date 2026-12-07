# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise real gallery mouse events, fixed camera, release and reset in GL."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._data_cable_render import VideoWriter
from cable_sim.examples.cable.example_cable_library import Example as LibraryExample
from cable_sim.examples.cable.example_cable_showcase import Example


def initial_contact_gap(scene):
    """Measure signed surface gaps, including nonadjacent plug/rod contacts."""
    for index in range(len(scene.items)):
        scene.wake(index)
    contacts = scene.solver.contacts
    scene.pipeline.collide(scene.state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    if count == 0:
        return 0.0
    q = scene.state.body_q.numpy()
    world = []
    for end in (0, 1):
        shapes = getattr(contacts, f"rigid_contact_shape{end}").numpy()[:count]
        bodies = scene.model.shape_body.numpy()[shapes]
        points = getattr(contacts, f"rigid_contact_point{end}").numpy()[:count]
        dynamic = bodies >= 0
        points[dynamic] = q[bodies[dynamic], :3] + rotate(q[bodies[dynamic], 3:], points[dynamic])
        world.append(points)
    normal = contacts.rigid_contact_normal.numpy()[:count]
    distance = np.einsum("ij,ij->i", world[1] - world[0], normal)
    distance -= contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
    return float(distance.min())


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--demo", choices=("showcase", "library"), default="showcase")
    parser.add_argument("--all-products", action="store_true", help="Stress all library jackets and power plugs.")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_WARNING
    example_class = LibraryExample if options.demo == "library" else Example
    args = example_class.create_parser().parse_args(["--headless"])
    if options.demo == "library":
        args.output = str(options.output)
    viewer = newton.viewer.ViewerGL(headless=True)
    video = VideoWriter(options.video, 60, executable=options.ffmpeg) if options.video else None
    try:
        import pyglet

        example = example_class(viewer, args)
        scene, window = example.scene, viewer.renderer.window
        camera = viewer.camera.get_view_matrix().copy()
        frame_count, step_times = 0, []

        def project(point):
            view = viewer.camera.get_view_matrix().reshape(4, 4, order="F")
            projection = viewer.camera.get_projection_matrix().reshape(4, 4, order="F")
            clip = projection @ view @ np.r_[point, 1]
            return (clip[:2] / clip[3] + 1) * np.array(window.get_size()) / 2

        def event(name, *values):
            window.dispatch_event(name, *values)
            window.dispatch_events()

        def frame(*, record=False):
            nonlocal frame_count
            t0 = time.perf_counter()
            example.step()
            example.render()
            if scene.awake.any():
                step_times.append((time.perf_counter() - t0) * 1000)
            np.testing.assert_array_equal(viewer.camera.get_view_matrix(), camera)
            if record:
                frame_count += 1
                if video:
                    video.write(viewer.get_frame().numpy())

        for _ in range(20):
            frame()
        initial_gap = None
        if options.demo == "library":
            initial_gap = initial_contact_gap(scene)
            assert initial_gap > -0.0001, f"Initial catalog contains {initial_gap} m contact penetration."
            example.reset_instances()
        initial = scene.state.body_q.numpy().copy()
        self_mass = sum(asset.model.body_mass.numpy().sum() for asset, _, _ in example.items)
        np.testing.assert_allclose(scene.model.body_mass.numpy().sum(), self_mass, rtol=1e-6)
        self_tests = []
        for index, (asset, _, _) in enumerate(example.items):
            for label, local_body in (
                ("plug_0", asset.plug_bodies[0]),
                ("plug_1", asset.plug_bodies[1]),
                ("jacket", asset.rod_bodies[len(asset.rod_bodies) // 2]),
            ):
                body_index = scene.spans[index].start + local_body
                pose = initial[body_index]
                point = pose[:3] + rotate(pose[3:], asset.model.body_com.numpy()[local_body])
                x, y = project(point)
                event("on_mouse_press", float(x), float(y), pyglet.window.mouse.LEFT, 0)
                picked = int(scene.picking.pick_body.numpy()[0])
                if picked < 0 or scene.owner[picked] != index:
                    raise AssertionError(f"Mouse could not select {index}/{label}: body {picked}.")
                self_tests.append({"cable": index, "part": label, "body": picked})
                event("on_mouse_release", float(x), float(y), pyglet.window.mouse.LEFT, 0)
                assert not scene.picking.is_picking()
        event("on_key_press", pyglet.window.key.R, 0)
        assert not scene.awake.any()
        np.testing.assert_array_equal(scene.state.body_q.numpy(), initial)
        Image.fromarray(viewer.get_frame().numpy()).save(options.output / "overview.png")
        for _ in range(30):
            frame(record=True)
        movement = []
        selected_index = 4 if options.demo == "library" else 0
        asset = example.items[selected_index][0]
        for label, local_body, delta in (
            ("plug", asset.plug_bodies[0], np.array([72.0, 110.0])),
            ("jacket", asset.rod_bodies[len(asset.rod_bodies) // 2], np.array([-50.0, 80.0])),
        ):
            pose = scene.state.body_q.numpy()[scene.spans[selected_index].start + local_body]
            point = pose[:3] + rotate(pose[3:], asset.model.body_com.numpy()[local_body])
            x, y = project(point)
            event("on_mouse_press", float(x), float(y), pyglet.window.mouse.LEFT, 0)
            assert scene.picking.is_picking()
            picked = int(scene.picking.pick_body.numpy()[0])
            local_pick = scene.picking.pick_state.numpy()["picked_point_local"][0].copy()
            before = scene.state.body_q.numpy().copy()
            for i in range(90):
                px, py = np.array([x, y]) + delta * (i + 1) / 90
                event("on_mouse_drag", float(px), float(py), float(delta[0] / 90), float(delta[1] / 90), 1, 0)
                frame(record=True)
            held = scene.state.body_q.numpy().copy()
            distance = float(np.linalg.norm(held[picked, :3] - before[picked, :3]))
            assert distance > 0.03
            untouched = scene.spans[3] if options.demo == "library" else slice(scene.spans[1].start, None)
            np.testing.assert_allclose(held[untouched], before[untouched], atol=2e-7)
            Image.fromarray(viewer.get_frame().numpy()).save(options.output / f"drag_{label}.png")
            event("on_mouse_release", float(px), float(py), pyglet.window.mouse.LEFT, 0)
            assert not scene.picking.is_picking()
            for i in range(360):
                frame(record=True)
                if i >= 60 and not scene.awake.any():
                    break
            after = scene.state.body_q.numpy().copy()
            if options.demo == "showcase":
                assert not scene.awake.any(), "Released cable did not return to sleep."
            else:
                span = scene.spans[selected_index]
                assert after[span, 2].max() < 0.5, "Released cable left the tabletop workspace."
                assert np.linalg.norm(scene.state.body_qd.numpy()[span, :3], axis=1).max() < 0.3
            held_point = held[picked, :3] + rotate(held[picked, 3:], local_pick)
            after_point = after[picked, :3] + rotate(after[picked, 3:], local_pick)
            print(
                "Release heights",
                label,
                held_point[2],
                after_point[2],
                "body",
                held[picked, 2],
                after[picked, 2],
                flush=True,
            )
            assert after_point[2] < held_point[2] - 0.01
            example.test_final()
            movement.append(
                {
                    "part": label,
                    "displacement_m": distance,
                    "held_height_m": float(held_point[2]),
                    "released_height_m": float(after_point[2]),
                    "release_frames": i + 1,
                    "sleeping_after_release": not scene.awake.any(),
                }
            )
            print(json.dumps(movement[-1]), flush=True)
            event("on_key_press", pyglet.window.key.R, 0)
            np.testing.assert_array_equal(scene.state.body_q.numpy(), initial)
            for _ in range(15):
                frame(record=True)
        event("on_mouse_press", float(x), float(y), pyglet.window.mouse.LEFT, 0)
        assert scene.picking.is_picking()
        event("on_deactivate")
        assert not scene.picking.is_picking()
        jerks = []
        if options.demo == "library":
            cases = []
            indices = range(len(example.items)) if options.all_products else [selected_index]
            for index in indices:
                a = example.items[index][0]
                cases.append((index, "jacket", a.rod_bodies[len(a.rod_bodies) // 2], pyglet.window.mouse.LEFT))
                if index == selected_index:
                    cases.append((index, "jacket", a.rod_bodies[len(a.rod_bodies) // 2], pyglet.window.mouse.RIGHT))
                if options.all_products and index >= 6:
                    cases.append((index, "plug", a.plug_bodies[0], pyglet.window.mouse.LEFT))
            for index, part, local_body, button in cases:
                event("on_key_press", pyglet.window.key.R, 0)
                body = scene.spans[index].start + local_body
                point = scene.state.body_q.numpy()[body, :3]
                x, y = project(point)
                event("on_mouse_press", float(x), float(y), button, 0)
                assert scene.picking.is_picking()
                event("on_mouse_drag", float(x + 900), float(y + 700), 900.0, 700.0, button, 0)
                max_height = 0.0
                max_speed = 0.0
                for _ in range(90):
                    frame(record=True)
                    q = scene.state.body_q.numpy()
                    v = scene.state.body_qd.numpy()[:, :3]
                    max_height = max(max_height, float(q[:, 2].max()))
                    max_speed = max(max_speed, float(np.linalg.norm(v, axis=1).max()))
                event("on_mouse_release", float(x + 900), float(y + 700), button, 0)
                for _ in range(120):
                    frame(record=True)
                    q = scene.state.body_q.numpy()
                    v = scene.state.body_qd.numpy()[:, :3]
                    max_height = max(max_height, float(q[:, 2].max()))
                    max_speed = max(max_speed, float(np.linalg.norm(v, axis=1).max()))
                assert max_height < 0.65, f"Fast mouse motion launched the cable to {max_height} m."
                # A free end can whip faster than the cursor during this 900 px
                # teleport. Bound runaway motion separately from the stopping
                # criterion below; normal tracking has its own response checks.
                assert max_speed < 5.0, f"Fast mouse motion generated a {max_speed} m/s velocity spike."
                stopped_speed = float(np.linalg.norm(scene.state.body_qd.numpy()[:, :3], axis=1).max())
                assert stopped_speed < 0.1, f"Released cable kept moving at {stopped_speed} m/s after 2 s."
                jerks.append(
                    {
                        "asset": example.items[index][0].config.data["id"],
                        "part": part,
                        "button": int(button),
                        "max_height_m": max_height,
                        "max_speed_m_s": max_speed,
                        "speed_2s_after_release_m_s": stopped_speed,
                    }
                )
                print("Jerk", jerks[-1], flush=True)
            event("on_key_press", pyglet.window.key.R, 0)
        viewer.camera.orbit(delta_yaw=4, delta_pitch=2)
        manual_camera = viewer.camera.get_view_matrix().copy()
        example.render()
        np.testing.assert_array_equal(viewer.camera.get_view_matrix(), manual_camera)
        report = {
            "demo": options.demo,
            "mouse_hits": self_tests,
            "camera_unchanged_without_input": True,
            "manual_camera_preserved": True,
            "focus_loss_releases_mouse": True,
            "initial_contact_gap_m": initial_gap,
            "movement": movement,
            "fast_mouse_jumps": jerks,
            "video_frames": frame_count,
            "active_frame_mean_ms": float(np.mean(step_times)),
            "body_count": scene.model.body_count,
            "mass_kg": float(scene.model.body_mass.numpy().sum()),
            "substeps": args.substeps,
            "iterations": args.iterations,
        }
        (options.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        if video:
            video.close()
        viewer.close()


if __name__ == "__main__":
    main()
