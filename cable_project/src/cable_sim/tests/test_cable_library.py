# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check product provenance, independent state and physical parameter conversion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cable_sim.cable_library import CableLibrary
from cable_sim.data_cable import CableAssetConfig
from cable_sim.examples.cable._data_cable_render import CableRenderer
from cable_sim.scissors import CableCutSurface, CableScissors, ScissorTool


class TestCableLibrary(unittest.TestCase):
    def setUp(self):
        """Load the offline catalog without constructing a viewer."""
        self.library = CableLibrary()

    def config(self, name="cat6_utp_2m_yellow"):
        """Reduce cell count for deterministic CPU checks."""
        c = self.library.load(name)
        c.data["cable"]["segments"] = 8
        c.data["simulation"]["iterations"] = 16
        return c

    def test_catalog_templates_and_mass_partition(self):
        """Load all templates and retain their configured mass partition."""
        self.assertEqual(len(self.library.names), 44)
        for name in self.library.names:
            c = self.library.load(name)
            c.validate()
            expected = c.data["cable"]["linear_density_kg_m"] * c.data["cable"]["length_m"] + sum(
                c.connector(i)["mass_kg"] for i in (0, 1)
            )
            self.assertGreater(expected, 0)
            self.assertEqual(c.data["id"], name)

    def test_variant_roundtrip_outside_source_directory(self):
        """Reload a resized variant and retain original product evidence and deviations."""
        base = self.library.load("cat6_utp_2m_yellow")
        c = self.library.variant(
            "cat6_utp_2m_yellow",
            {"cable.length_m": 1.5, "cable.radius_m": 0.0033, "ends.0.type": "usb_c"},
            variant_id="custom_yellow",
        )
        self.assertAlmostEqual(
            c.data["cable"]["section_rigidities"]["bend_Nm2"],
            base.data["cable"]["section_rigidities"]["bend_Nm2"] * 1.1**4,
        )
        self.assertAlmostEqual(c.data["cable"]["linear_density_kg_m"], base.data["cable"]["linear_density_kg_m"] * 1.1**2)
        self.assertEqual(c.connector(0)["type"], "usb_c")
        self.assertFalse(any(path.startswith("ends.0.materials.clear") for path in c.data["provenance"]["parameters"]))
        self.assertAlmostEqual(c.data["provenance"]["parameters"]["ends.0.mass_kg"]["value"], c.connector(0)["mass_kg"])
        self.assertEqual(c.data["product"]["model"], base.data["product"]["model"])
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "variant.json"
            self.library.save(c, p)
            loaded = CableAssetConfig.load(p)
            self.assertEqual(loaded.data["variant"], c.data["variant"])
            self.assertEqual(loaded.data["product"], base.data["product"])
            self.assertEqual(loaded.data["cable"], c.data["cable"])
        self.assertEqual(self.library.load("cat6_utp_2m_yellow").data, base.data)

    def test_continuum_conversion_and_loaded_reference_separation(self):
        """Preserve EA/GA/EI/GJ per dual length and a straight natural reference."""
        c = self.config()
        c.data["cable"]["section_rigidities"].update(stretch_N=50000, shear_N=200, bend_Nm2=0.002, twist_Nm2=0.0005)
        c.data["cable"]["strain_relief"]["stiffness_scale"] = 1.0
        c.data["cable"]["section_rigidities"]["shear_axes_N"] = [200, 350]
        c.data["cable"]["section_rigidities"]["bend_axes_Nm2"] = [0.002, 0.003]
        a = self.library.create(c, device="cpu", ground=False, gravity=0, initial_twist_rad=0.6)
        dual = np.r_[a.lengths[0] / 2, (a.lengths[:-1] + a.lengths[1:]) / 2, a.lengths[-1] / 2]
        material = a.solver._cosserat
        np.testing.assert_allclose(
            material.linear_stiffness.numpy()[a.material_joints] * dual[:, None], [[50000, 200, 350]] * 9, rtol=1e-6
        )
        np.testing.assert_allclose(
            material.angular_stiffness.numpy()[a.material_joints] * dual[:, None],
            [[0.002, 0.003, 0.0005]] * 9,
            rtol=1e-6,
        )
        self.assertGreater(np.linalg.norm(a.state.body_q.numpy() - a.model.body_q.numpy()), 0.1)
        reference = a.model.body_q.numpy().copy()
        for _ in range(4):
            a.step(0.0001)
        np.testing.assert_array_equal(a.model.body_q.numpy(), reference)
        np.testing.assert_array_equal(a.state.vbd.cosserat_plastic.numpy(), 0)

    def test_independent_motion_and_plastic_history(self):
        """Keep one instance's edits and material memory out of a second instance."""
        c = self.config()
        c.data["cable"]["plasticity"].update(mode="bend-twist", yield_curvature_per_m=[2, 2, 1])
        a = self.library.create(c, device="cpu", ground=False, gravity=0)
        b = self.library.create(c, device="cpu", ground=False, gravity=0)
        q = b.state.body_q.numpy().copy()
        v = a.state.body_qd.numpy()
        v[:, 0] = 0.2
        a.state.body_qd.assign(v)
        history = a.state.vbd.cosserat_plastic.numpy()
        history[1, 0] = 0.02
        a.state.vbd.cosserat_plastic.assign(history)
        c.data["cable"]["surface"]["color"][0] = 0
        a.step(0.0001)
        np.testing.assert_array_equal(b.state.body_q.numpy(), q)
        np.testing.assert_array_equal(b.state.body_qd.numpy(), 0)
        np.testing.assert_array_equal(b.state.vbd.cosserat_plastic.numpy(), 0)
        self.assertNotEqual(a.config.data["cable"]["surface"]["color"][0], 0)

    def test_cut_keeps_color_uv_and_other_instance(self):
        """Cut through the detector and retain jacket materials and a separate instance."""
        c = self.config()
        tool = ScissorTool(mount_pose=(0.05, 0, 0, 0, 0, 0, 1), angle=0.8)
        a = self.library.create(
            c, origin=(0.105, 0, -0.5), direction=(0, 0, 1), device="cpu", ground=False, gravity=0, tools=[tool]
        )
        b = self.library.create(c, device="cpu", ground=False, gravity=0)
        initial = b.state.body_q.numpy().copy()
        cutting = CableScissors(a, [tool])
        tool.command(angle=-0.16)
        events = cutting._detect(a.state.body_q.numpy())
        self.assertTrue(events)
        for event in events:
            cutting.topology.apply(event)
        self.assertEqual(cutting.topology.revision, 1)
        surface = CableCutSurface(cutting)
        surface.update(a.state.body_q.numpy())
        self.assertGreater(len(surface.cap_triangles), 0)
        np.testing.assert_array_equal(surface.settings["color"], c.data["cable"]["surface"]["color"])
        np.testing.assert_array_equal(b.state.body_q.numpy(), initial)
        self.assertFalse(hasattr(b, "cutting"))

        class Viewer:
            def __init__(self):
                self.calls = []

            def log_mesh(self, name, *args, **kwargs):
                self.calls.append((name, kwargs))

        viewer = Viewer()
        renderer = CableRenderer(viewer, a, surface)
        renderer.render(a.state.body_q.numpy())
        clear = [kw["opacity"] for name, kw in viewer.calls if name.startswith("plug_")]
        self.assertTrue(clear)
        self.assertTrue(any(name == "cable/caps" and kw["texture"] is not None for name, kw in viewer.calls))

    def test_natural_curvature_and_initial_plastic_memory(self):
        """Initialize independent natural curvature and plastic history in SI units."""
        c = self.config()
        c.data["cable"]["reference"]["natural_curvature_per_m"] = [0.5, 0, 0]
        c.data["cable"]["plasticity"].update(mode="bend", initial_plastic_curvature_per_m=[0.2, 0, 0])
        a = self.library.create(c, device="cpu", gravity=0, ground=False)
        dual = np.r_[a.lengths[0] / 2, (a.lengths[:-1] + a.lengths[1:]) / 2, a.lengths[-1] / 2]
        np.testing.assert_allclose(a.state.vbd.cosserat_plastic.numpy()[a.material_joints, 0], dual * 0.2)
        self.assertGreater(np.ptp(a.model.body_q.numpy()[a.rod_bodies, 1:], axis=0)[:2].max(), 0.1)

    def test_display_coil_does_not_preload_axial_springs(self):
        """Bend the display without accidentally stretching its stiff rod cells."""
        from cable_sim._data_cable_geometry import rotate  # noqa: PLC0415
        from cable_sim.examples.cable.example_cable_library import coil_points  # noqa: PLC0415

        for name in self.library.names:
            config = self.library.load(name)
            c = config.data["cable"]
            c["segments"] = int(np.ceil(c["length_m"] * 24))
            points = coil_points(config)
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(points, axis=0), axis=1), c["length_m"] / c["segments"], rtol=1e-10
            )
        # The longest, stiffest product showed the largest spurious velocity.
        asset = self.library.create(config, initial_points=points, ground=False, device="cpu")
        model, joints = asset.model, asset.material_joints
        q = asset.state.body_q.numpy()
        parent, child = model.joint_parent.numpy()[joints], model.joint_child.numpy()[joints]
        pa = q[parent, :3] + rotate(q[parent, 3:], model.joint_X_p.numpy()[joints, :3])
        pc = q[child, :3] + rotate(q[child, 3:], model.joint_X_c.numpy()[joints, :3])
        np.testing.assert_allclose(pa, pc, atol=2e-7)

    def test_viewer_edit_save_and_reload(self):
        """Exercise the viewer's parameter controls and standalone reload path."""
        import newton.viewer  # noqa: PLC0415
        from cable_sim.examples.cable.example_cable_library import Example  # noqa: PLC0415

        class UI:
            def __init__(self):
                self.pressed = "Apply custom variant"

            def combo(self, _label, current, _options):
                return False, current

            def text(self, _text):
                pass

            def input_float(self, label, value, **_kwargs):
                return False, 1.2 if label == "Length [m]" else value

            def color_edit3(self, _label, value):
                return False, value

            def input_text(self, _label, value):
                return False, value

            def button(self, label):
                return label == self.pressed

            def collapsing_header(self, label):
                return label == "Edit parameters"

        with tempfile.TemporaryDirectory() as root:
            args = Example.create_parser().parse_args(
                ["--viewer", "null", "--asset", "cat6_utp_2m_yellow", "--output", root]
            )
            args.device = "cpu"
            viewer = newton.viewer.ViewerNull(num_frames=1)
            try:
                example = Example(viewer, args)
                ui = UI()
                example._draw_controls(ui)
                self.assertAlmostEqual(example.custom.data["cable"]["length_m"], 1.2)
                ui.pressed = "Save configuration"
                example._draw_controls(ui)
                self.assertTrue(Path(example.save_path).exists())
                ui.pressed = "Reload configuration"
                example._draw_controls(ui)
                self.assertIn("Reloaded", example.message)
                self.assertEqual(example.items[0][0].config.data["product"]["model"], "cat6_utp_2m_yellow")
            finally:
                viewer.close()


if __name__ == "__main__":
    unittest.main()
