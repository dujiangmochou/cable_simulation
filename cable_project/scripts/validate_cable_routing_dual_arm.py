# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the compact station's arms, real picking, cuts and scene reset."""

import argparse
import json
from pathlib import Path

import numpy as np

import newton.viewer
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable.example_cable_routing_dual_arm import Example
from cable_sim.routing import RoutingLayout


def main():
    """Run actual GL/physics integration, storing all evidence outside source assets."""
    import pyglet
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../runs/cable_routing_dual_arm/validation"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--window", action="store_true", help="Also exercise camera/GUI events in a visible GL window.")
    parser.add_argument(
        "--hide-window", action="store_true", help="Keep the native GUI window hidden during automation."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    options = Example.create_parser().parse_args(
        [
            "--viewer",
            "gl",
            "--headless",
            "--state",
            "target",
            "--settle-seconds",
            "0",
            "--device",
            args.device,
            "--output",
            str(args.output),
        ]
    )
    viewer = newton.viewer.ViewerGL(headless=not args.window, width=1920, height=1080)
    if args.window and args.hide_window:
        viewer.renderer.window.set_visible(False)
    example = Example(viewer, options)
    window = viewer.renderer.window
    if args.window:
        viewer.hide_loading_splash()
        viewer.register_ui_callback(example.gui, position="side")

    def event(name, *values):
        window.dispatch_event(name, *values)
        window.dispatch_events()
        if args.window:
            example.render()

    def project(point):
        view = viewer.camera.get_view_matrix().reshape(4, 4, order="F")
        projection = viewer.camera.get_projection_matrix().reshape(4, 4, order="F")
        clip = projection @ view @ np.r_[point, 1]
        return (clip[:2] / clip[3] + 1) * np.array(window.get_size()) / 2

    def hover_body(body):
        pose = example.state.body_q.numpy()[body]
        point = pose[:3] + rotate(pose[3:], example.model.body_com.numpy()[body])
        x, y = map(float, project(point))
        event("on_mouse_motion", x, y, 0, 0)
        for _ in range(2):
            example.render()
        if viewer.gui is not None and viewer.gui.should_ignore_mouse_input():
            raise AssertionError(f"Test cable body {body} is covered by GUI.")
        return x, y

    def mouse_drag_body(body, button, *, frames=12, distance_px=18):
        x, y = hover_body(body)
        camera = viewer.camera.get_view_matrix().copy()
        event("on_mouse_press", x, y, button, 0)
        if not example.picking.is_picking():
            raise AssertionError(f"Screen mouse event did not select cable body {body}.")
        picked = int(example.picking.pick_body.numpy()[0])
        if body in example.asset.plug_bodies and picked != body:
            raise AssertionError(f"Screen picking hit body {picked} instead of plug {body}.")
        before = example.state.body_q.numpy()[picked, :3].copy()
        dy = distance_px / frames
        for index in range(frames):
            event("on_mouse_drag", x, y + dy * (index + 1), 0, dy, button, 0)
            example._advance()
        motion = float(np.linalg.norm(example.state.body_q.numpy()[picked, :3] - before))
        event("on_mouse_release", x, y + distance_px, button, 0)
        if example.picking.is_picking() or example.mouse_dragging:
            raise AssertionError("Mouse release retained an active cable drag.")
        np.testing.assert_array_equal(viewer.camera.get_view_matrix(), camera)
        if motion < 0.002:
            raise AssertionError("Mouse-selected cable did not move under the actual spring force.")
        return motion

    def left_look(x, y):
        camera = viewer.camera.get_view_matrix().copy()
        position = np.array(viewer.camera.pos)
        event("on_mouse_press", x, y, 1, 0)
        if example.picking.is_picking():
            raise AssertionError("Left mouse started picking instead of native camera look.")
        event("on_mouse_drag", x + 40, y + 20, 40, 20, 1, 0)
        event("on_mouse_release", x + 40, y + 20, 1, 0)
        if np.array_equal(camera, viewer.camera.get_view_matrix()):
            raise AssertionError("Left drag did not change the camera view direction.")
        np.testing.assert_array_equal(viewer.camera.pos, position)

    def snapshot(name):
        example.render()
        Image.fromarray(viewer.get_frame().numpy()).save(args.output / f"{name}.png")

    result = {}
    try:
        np.testing.assert_array_equal(example.bench.table_size, [1, 1])
        if example.asset.modes != ["dynamic", "dynamic"]:
            raise AssertionError("Both target plugs must be dynamic and draggable by default.")
        result["target_plugs_dynamic_by_default"] = True
        initial = example.state.body_q.numpy().copy()
        initial_tcp = example.arms.arms[0].tcp().copy()
        example._set_camera("top")
        snapshot("top")
        example._set_camera("oblique")
        snapshot("oblique")
        if args.window:
            for _ in range(3):
                example.render()
            x, y = np.array(window.get_size()) * [0.60, 0.90]
            event("on_mouse_motion", float(x), float(y), 0, 0)
            for _ in range(2):
                example.render()
            if viewer.gui.should_ignore_mouse_input():
                raise AssertionError("The empty-viewport test point is covered by GUI.")
            x, y = float(x), float(y)
            left_look(x, y)
            result["native_left_look"] = True
            pivot = np.array(viewer.camera.pivot)
            position = np.array(viewer.camera.pos)
            event("on_mouse_press", x, y, 2, 0)
            event("on_mouse_drag", x + 40, y + 20, 40, 20, 2, 0)
            event("on_mouse_release", x + 40, y + 20, 2, 0)
            if np.array_equal(position, viewer.camera.pos):
                raise AssertionError("Native middle drag did not orbit the camera.")
            np.testing.assert_allclose(viewer.camera.pivot, pivot)
            result["native_middle_orbit"] = True
            pivot = np.array(viewer.camera.pivot)
            position = np.array(viewer.camera.pos)
            event("on_mouse_press", x, y, 2, pyglet.window.key.MOD_SHIFT)
            event("on_mouse_drag", x + 10, y + 15, 10, 15, 2, pyglet.window.key.MOD_SHIFT)
            event("on_mouse_release", x + 10, y + 15, 2, pyglet.window.key.MOD_SHIFT)
            translation = np.array(viewer.camera.pos) - position
            if np.linalg.norm(translation) < 0.001:
                raise AssertionError("Native Shift+middle drag did not pan.")
            np.testing.assert_allclose(np.array(viewer.camera.pivot) - pivot, translation)
            result["native_shift_middle_pan"] = True
            distance = viewer.camera.pivot_distance
            event("on_mouse_scroll", x, y, 0, 1)
            if viewer.camera.pivot_distance >= distance:
                raise AssertionError("Native scroll did not dolly toward the pivot.")
            result["native_scroll_zoom"] = True
            example._set_camera("oblique")
            left_look(*hover_body(example.demo_body))
            result["left_on_cable_looks_without_picking"] = True
            example._set_camera("oblique")
            x, y = 40.0, float(window.height - 40)
            event("on_mouse_motion", x, y, 0, 0)
            for _ in range(2):
                example.render()
            if not viewer.gui.is_mouse_capturing():
                raise AssertionError("The GUI hover precondition did not capture mouse input.")
            event("on_key_press", pyglet.window.key.H, 0)
            for _ in range(2):
                example.render()
            if viewer.show_ui or viewer.gui.should_ignore_mouse_input():
                raise AssertionError("Hidden GUI retained mouse capture after H.")
            left_look(*hover_body(example.demo_body))
            example._set_camera("oblique")
            x, y = hover_body(example.demo_body)
            event("on_mouse_press", x, y, 4, 0)
            if not example.picking.is_picking():
                raise AssertionError("Hidden GUI blocked cable picking.")
            event("on_mouse_release", x, y, 4, 0)
            event("on_key_press", pyglet.window.key.H, 0)
            for _ in range(2):
                example.render()
            if not viewer.show_ui:
                raise AssertionError("H did not restore the hidden GUI.")
            result["hidden_panel_releases_input"] = True
        fixture_shapes = [example.bench.shapes[item["id"]] for item in example.layout.data["fixtures"]]
        np.testing.assert_array_equal(example.model.shape_body.numpy()[fixture_shapes], -1)
        result.update(
            table_size_m=example.bench.table_size.tolist(),
            board_size_m=example.bench.size.tolist(),
            original_board_segments=9,
            fixed_rigid_fixtures=True,
        )

        example.arms.command_tcp(0, example.arms.goals[0] + np.array([-0.025, 0, 0.02]))
        example.arms.commands[0][-2:] = 0.02
        for _ in range(60):
            example.step()
        tcp_motion = float(np.linalg.norm(example.arms.arms[0].tcp()[:3] - initial_tcp[:3]))
        if tcp_motion < 0.02:
            raise AssertionError("Arm target did not move the actual link poses.")
        np.testing.assert_allclose(example.arms.arms[0].q[-2:], 0.02, atol=1e-6)
        snapshot("arm_target")
        result["left_tcp_motion_m"] = tcp_motion

        result["right_drag_cable_motion_m"] = mouse_drag_body(example.demo_body, 4)
        x, y = hover_body(example.demo_body)
        event("on_mouse_press", x, y, 4, 0)
        if not example.picking.is_picking():
            raise AssertionError("Cable re-pick failed before focus loss.")
        event("on_deactivate")
        if example.picking.is_picking() or example.mouse_dragging:
            raise AssertionError("Focus loss retained the cable spring.")
        result["focus_loss_releases_drag"] = True
        result["target_plug_drag_motion_m"] = [
            mouse_drag_body(body, 4, frames=60, distance_px=60) for body in example.asset.plug_bodies
        ]
        if min(result["target_plug_drag_motion_m"]) < 0.01:
            raise AssertionError(f"Target plug drags moved only {result['target_plug_drag_motion_m']} m.")
        snapshot("dragged")
        example.layout.save(args.output / "layout.json")
        if RoutingLayout.load(args.output / "layout.json").data != example.layout.data:
            raise AssertionError("The compact board/arm layout did not round-trip.")
        example.reset_instances()
        np.testing.assert_allclose(example.state.body_q.numpy(), initial, atol=3e-5)
        result["layout_reload_and_reset"] = True

        example._switch(hold_plugs=True)
        held = example.state.body_q.numpy()[example.asset.plug_bodies].copy()
        if example.asset.modes != ["kinematic", "kinematic"]:
            raise AssertionError("Explicit plug holding did not build fixed endpoints.")
        x, y = hover_body(example.asset.plug_bodies[1])
        event("on_mouse_press", x, y, 4, 0)
        if example.picking.is_picking() or "held" not in example.message:
            raise AssertionError("Opt-in held plugs did not explain their fixed constraint.")
        event("on_mouse_release", x, y, 4, 0)
        example._advance(8)
        np.testing.assert_array_equal(example.state.body_q.numpy()[example.asset.plug_bodies], held)
        example.layout.save(args.output / "held_layout.json")
        if RoutingLayout.load(args.output / "held_layout.json").data["cable"]["hold_plugs"] is not True:
            raise AssertionError("Saving the layout lost the explicit hold setting.")
        example._switch(hold_plugs=False)
        if example.asset.modes != ["dynamic", "dynamic"]:
            raise AssertionError("Disabling plug holding did not release both endpoints.")
        result["opt_in_hold_and_release"] = True

        example._switch(asset_id="usb_ac_usb2_1m_white", mode="initial")
        for _ in range(18):
            example.step()
        example.test_final()
        snapshot("usb_initial")
        result["live_preset_switch"] = example.asset_id
        result["initial_plug_drag_motion_m"] = mouse_drag_body(example.asset.plug_bodies[0], 4)
        if example.asset.tools:
            raise AssertionError("Routing must not register cutting tools.")
        example.test_final()
        result.update(
            no_cutting_tools=True,
            passed=True,
            limitations="Prescribed arms and contact fingers; fixed guide fixtures; authored target.",
        )
        (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
