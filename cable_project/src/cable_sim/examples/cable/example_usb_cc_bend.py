# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drag a USB-C/C cable and compare selectable elastic bending rigidities."""

from pathlib import Path

import numpy as np

import newton.examples
from cable_sim.examples.cable.example_cable_library import Example as LibraryExample


class Example(LibraryExample):
    """Reuse the catalog viewer with a single cable and bending controls."""

    def __init__(self, viewer, args):
        self.bend_scale = args.bend_scale
        self.requested_scale = args.bend_scale
        super().__init__(viewer, args)

    def _build(self, override=None):
        if not np.isfinite(self.bend_scale) or not 0.01 <= self.bend_scale <= 1000:
            raise ValueError("Bend scale must be between 0.01 and 1000.")
        base = self.library.load(self.args.asset)
        rigidities = base.data["cable"]["section_rigidities"]
        self.base_ei = rigidities["bend_Nm2"]
        config = self.library.variant(
            self.args.asset,
            {
                "cable.section_rigidities.bend_Nm2": self.base_ei * self.bend_scale,
                "cable.section_rigidities.bend_axes_Nm2": [
                    value * self.bend_scale for value in rigidities["bend_axes_Nm2"]
                ],
                # The gallery solver uses elastic rods; reflect that in exports.
                "cable.plasticity.mode": "off",
            },
            variant_id="usb_cc_bend_demo",
        )
        super()._build(config)

    def _apply_scale(self, scale):
        if not np.isfinite(scale) or not 0.01 <= scale <= 1000:
            self.message = "Choose a bend scale between 0.01 and 1000."
            return
        self.bend_scale = self.requested_scale = scale
        self._build()
        self.message = f"Bending {scale:g}x; reset to the same starting coil."

    def _draw_controls(self, ui):
        ui.text("USB-C to USB-C | 1 m | OD 3.6 mm")
        ui.text("Left / right drag: cable or either plug")
        ui.text("Middle: orbit | Wheel: zoom")
        ui.text("Shift+middle: pan | Space: pause | R: reset")
        ui.separator()
        ui.text(f"Bending EI: {self.base_ei * self.bend_scale:.3g} N m^2")
        ui.text(f"Library EI: {self.base_ei:.3g} N m^2")
        for index, scale in enumerate((1, 10, 30, 100)):
            if index:
                ui.same_line()
            if ui.button(f"{scale}x"):
                self._apply_scale(float(scale))
        _, self.requested_scale = ui.input_float("Bend multiplier", float(self.requested_scale), format="%.3g")
        if ui.button("Apply multiplier and reset"):
            self._apply_scale(self.requested_scale)
        if ui.button("Reset cable (R)"):
            self.reset_instances()
            self.scene.wake(0)
        if ui.button("Release / simulate"):
            self.scene.wake(0)
        ui.separator()
        ui.text("Elastic bending comparison; plasticity is off.")
        ui.text("Multipliers are trials, not measured cable values.")
        ui.text("Changing stiffness resets the pose for comparison.")
        _, self.save_path = ui.input_text("Save path", self.save_path)
        if ui.button("Save current configuration"):
            try:
                self.library.save(self.items[0][0].config, self.save_path)
                self.message = "Saved " + self.save_path
            except OSError as error:
                self.message = str(error)
        ui.text(self.message)

    def test_final(self):
        """Check the active simulation and rendered geometry remain finite."""
        super().test_final()
        if not np.isfinite(self.scene.state.body_q.numpy()).all():
            raise AssertionError("Nonfinite USB-C/C simulation state")

    @staticmethod
    def create_parser():
        parser = LibraryExample.create_parser()
        parser.set_defaults(
            catalog=str(Path(__file__).resolve().parents[2] / "configs/cable_templates"),
            asset="usb_cc_60w_pvc_1m_white",
            single=True,
            release_first=True,
            segments=32,
            substeps=12,
            iterations=64,
            output="runs/usb_cc_bend",
        )
        parser.add_argument(
            "--bend-scale", type=float, default=1.0, help="Trial multiplier of the original bending EI."
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
