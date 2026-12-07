# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise real ImGui inputs in the visible tangled-cable viewer."""

import argparse
import gc
import json
from pathlib import Path

import warp as wp

import newton.viewer
from cable_sim.examples.cable.example_dual_franka_endpoint_cut import Example as EndpointExample
from cable_sim.examples.cable.example_dual_franka_tangled_cut import Example


class TrackedUI:
    def __init__(self, ui, rectangles, counts):
        self.ui, self.rectangles, self.counts = ui, rectangles, counts

    def __getattr__(self, name):
        function = getattr(self.ui, name)
        if name not in ("button", "checkbox", "slider_float", "collapsing_header"):
            return function

        def widget(label, *args, **kwargs):
            result = function(label, *args, **kwargs)
            lo, hi = self.ui.get_item_rect_min(), self.ui.get_item_rect_max()
            self.rectangles[label] = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2)
            self.counts[label] = self.counts.get(label, 0) + 1
            return result

        return widget


def main():
    from imgui_bundle import imgui
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("../runs/tangled_workcell"))
    parser.add_argument("--endpoint", action="store_true", help="Exercise the SAM3 endpoint-control variant.")
    parser.add_argument(
        "--hidden-window", action="store_true", help="Keep the real ImGui window hidden during automated input checks."
    )
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    wp.set_device(options.device)
    wp.config.log_level = wp.LOG_WARNING
    example_class = Example
    if options.endpoint:
        example_class = EndpointExample
    args = example_class.create_parser().parse_args(["--viewer", "gl", "--device", options.device, "--start-paused"])
    if options.endpoint:
        args.perception_output = str(options.output / "perception")
    viewer = newton.viewer.ViewerGL(
        headless=False, vsync=False, width=1024 if options.endpoint else 1920, height=1024 if options.endpoint else 1080
    )
    if options.hidden_window:
        viewer.renderer.window.set_visible(False)
    example = example_class(viewer, args)
    rectangles, counts = {}, {}

    def track(active):
        original = active._panel
        active._panel = lambda ui: original(TrackedUI(ui, rectangles, counts))

    def frame():
        counts.clear()
        example.step()
        example.render()
        if counts.get("Run extract / cut / deposit") != 1:
            raise AssertionError("Workcell controls are missing or duplicated.")

    def click(label):
        x, y = rectangles[label]
        io = imgui.get_io()
        io.add_mouse_pos_event(x, y)
        frame()
        io.add_mouse_button_event(0, True)
        frame()
        io.add_mouse_button_event(0, False)
        frame()
        frame()

    results = {}
    try:
        track(example)
        for _ in range(4):
            frame()
        click("Run extract / cut / deposit")
        if not example.playing or example.motion_time <= 0:
            raise AssertionError("Play checkbox did not respond.")
        click("Run extract / cut / deposit")
        if example.playing:
            raise AssertionError("Pause checkbox did not respond.")
        results["play_pause"] = True
        click("Cable close-up")
        if args.camera != "work":
            raise AssertionError("Close-up button did not switch the camera.")
        Image.fromarray(viewer.get_frame(render_ui=False).numpy()).save(options.output / "closeup.png")
        click("Overhead RGB camera")
        if args.camera != "overhead" or abs(viewer.camera.get_front().z + 1) > 1e-8:
            raise AssertionError("Overhead button did not select the calibrated downward camera.")
        if abs(viewer.camera.get_up().y - 1) > 1e-8:
            raise AssertionError("Overhead image-up direction is incorrect.")
        Image.fromarray(viewer.get_frame(render_ui=False).numpy()).save(options.output / "overhead.png")
        results["overhead_camera"] = True
        click("Workcell camera")
        if args.camera != "overview" or viewer.camera.up_axis != 2:
            raise AssertionError("Overview button did not switch the camera.")
        results["camera_buttons"] = True
        click("Gripper [m]")
        if example.manual_finger is None or example.playing:
            raise AssertionError("Gripper slider did not pause and set a manual position.")
        if abs(example.left.q[-1] - example.manual_finger) > 1e-6:
            raise AssertionError("Gripper command did not reach the robot fingers.")
        click("Scissors [rad]")
        if example.manual_blade is None or example.playing:
            raise AssertionError("Scissor slider did not pause and set a manual opening.")
        if abs(example.tool.angle - example.manual_blade) > 1e-6:
            raise AssertionError("Scissor command did not reach the blades.")
        results["manual_gripper_and_scissors"] = True
        click("Resume automatic sequence")
        if not example.playing or example.manual_finger is not None or example.manual_blade is not None:
            raise AssertionError("Resume button did not clear the manual commands.")
        results["resume"] = True
        click("Wire types and loaded prestrain")
        Image.fromarray(viewer.get_frame(render_ui=True).numpy()).save(options.output / "interactive_ui.png")
        # Same public scene replacement used by the viewer's native Reset.
        viewer.clear_all_layers()
        viewer._tangled_active = None
        example = None
        gc.collect()
        example = example_class(viewer, args)
        track(example)
        for _ in range(4):
            frame()
        if viewer._tangled_active is not example:
            raise AssertionError("Reset kept the previous workcell's controls.")
        results["reset_rebinds_one_control_panel"] = True
        Image.fromarray(viewer.get_frame(render_ui=True).numpy()).save(options.output / "reset_ui.png")
        (options.output / "ui_validation.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results), flush=True)
    except BaseException as error:
        (options.output / "ui_failure.json").write_text(
            json.dumps(
                {"completed": results, "error": type(error).__name__, "viewer_running": viewer.is_running()}, indent=2
            )
            + "\n"
        )
        raise AssertionError("UI validation did not complete; inspect ui_failure.json.") from error
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
