# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check selectable material forces, plastic axes and their derivatives."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._config import material_attributes, resolve_material_modes
from cable_sim.examples.cable.example_cosserat_cable_pile import Example as Pile
from cable_sim.examples.cable.example_cosserat_untie import Example as Untie
from cable_sim.examples.cable.example_dual_franka_rope_bending import Example as Bending
from cable_sim.examples.cable.example_dual_franka_untie import Example as FrankaUntie
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_differentiable import _empty_state, state_arrays
from cable_sim.tests.test_rod_cosserat import _builder, _forces
from cable_sim.tests.test_rod_cosserat_gradients import _initial, _loss, _scene
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _masks(mask):
    return np.array([bool(mask & 1), bool(mask & 2), bool(mask & 2)]), np.array(
        [bool(mask & 4), bool(mask & 4), bool(mask & 8)]
    )


def test_stiffness_combinations(test, device):
    """Verify all 16 combinations against analytical forces and zeroed material coefficients."""
    builder = _builder(
        kinematic=True,
        attributes={
            "linear_stiffness": wp.vec3(11, 23, 37),
            "angular_stiffness": wp.vec3(41, 53, 67),
            "linear_damping": wp.vec3(0.01, 0.02, 0.03),
            "angular_damping": wp.vec3(0.04, 0.05, 0.06),
        },
    )
    builder.color()
    model = builder.finalize(device=device)
    authored = model.vbd.cosserat_angular_stiffness.numpy().copy()
    for mask in range(16):
        solver = SolverVBD(model, cosserat_stiffness=mask, cosserat_plasticity="off", rigid_compliant_alm=True)
        linear, angular = _masks(mask)
        test.assertEqual(solver.cosserat_stiffness, mask)
        for name, expected in (
            ("linear_stiffness", np.array([11, 23, 37]) * linear),
            ("angular_stiffness", np.array([41, 53, 67]) * angular),
            ("linear_damping", np.array([0.01, 0.02, 0.03]) * linear),
            ("angular_damping", np.array([0.04, 0.05, 0.06]) * angular),
        ):
            np.testing.assert_allclose(getattr(solver._cosserat, name).numpy()[0], expected, rtol=1e-7)
        for axis in range(3):
            state = model.state()
            poses = state.body_q.numpy()
            offset = np.eye(3)[axis] * 0.04
            poses[0, :3] = offset
            state.body_q.assign(poses)
            force, _ = _forces(model, solver, state)
            np.testing.assert_allclose(force[0], -np.array([23, 37, 11]) * linear[[1, 2, 0]] * offset, atol=1e-6)
            poses[0, :3] = 0
            poses[0, 3:] = np.array(wp.quat_from_axis_angle(wp.vec3(np.eye(3)[axis]), 0.3))
            state.body_q.assign(poses)
            force, _ = _forces(model, solver, state)
            np.testing.assert_allclose(force[1], -np.array([41, 53, 67]) * angular * np.eye(3)[axis] * 0.3, atol=3e-6)
    np.testing.assert_array_equal(model.vbd.cosserat_angular_stiffness.numpy(), authored)


def test_material_mode_gradients(test, device):
    """Retain enabled coefficient derivatives and zero disabled stiffness/damping derivatives."""
    model, _ = _scene(device, plastic=False)
    model.vbd.cosserat_linear_stiffness.assign(np.tile([80, 30, 45], (model.joint_count, 1)))
    initial = _initial(model)
    for mask in (0, 1, 2, 4, 8, 5, 10, 15):
        solver = SolverVBD(
            model, iterations=3, rigid_compliant_alm=True, cosserat_stiffness=mask, cosserat_plasticity="off"
        )
        output = _empty_state(initial, requires_grad=True)
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            solver.step(initial, output, None, None, 0.015)
            wp.launch(
                _loss,
                1,
                inputs=list(state_arrays(output)),
                outputs=[loss],
                device=device,
            )
        tape.backward(loss)
        linear, angular = _masks(mask)
        for name, enabled in (
            ("linear_stiffness", linear),
            ("linear_damping", linear),
            ("angular_stiffness", angular),
            ("angular_damping", angular),
        ):
            gradient = getattr(model.vbd, f"cosserat_{name}").grad.numpy()
            test.assertTrue(np.isfinite(gradient).all())
            np.testing.assert_array_equal(gradient[:, ~enabled], 0)
            if enabled.any():
                test.assertGreater(np.linalg.norm(gradient[:, enabled]), 1e-10)
        test.assertTrue(np.isfinite(output.body_q.numpy()).all())
        tape.zero()


def test_plastic_axis_modes(test, device):
    """Freeze forbidden plastic axes and preserve existing history across all forward backends."""
    for backend in ("native", "out-of-place", "newton"):
        builder = _builder(kinematic=True, attributes={"yield_angles": wp.vec3(0.06, 0.1, 0.08)})
        builder.color()
        model = builder.finalize(device=device)
        for mode, mask, active in (
            ("off", 15, [False, False, False]),
            ("bend", 15, [True, True, False]),
            ("bend-twist", 15, [True, True, True]),
            ("bend", 11, [False, False, False]),
            ("bend-twist", 7, [True, True, False]),
            ("bend-twist", 8, [False, False, True]),
        ):
            solver = SolverVBD(
                model,
                iterations=1,
                rigid_compliant_alm=True,
                cosserat_plasticity=mode,
                cosserat_stiffness=mask,
                cosserat_gradient_mode="full" if backend == "out-of-place" else "off",
                cosserat_contact_mode="newton" if backend == "newton" else "auto",
            )
            test.assertEqual(solver.cosserat_plasticity_mode.value, mode)
            initial = model.state()
            poses = initial.body_q.numpy()
            q = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.4, 0.3, 0.5)), 0.7)
            poses[0, 3:] = np.array(q)
            initial.body_q.assign(poses)
            before = np.array([[0.01, 0.02, 0.03]], dtype=np.float32)
            if backend == "native":
                solver.rod_plastic_strain.assign(before)
            else:
                initial.vbd.cosserat_plastic.assign(before)
            output = model.state()
            solver.step(initial, output, None, None, 0.01)
            result = solver.rod_plastic_strain.numpy() if backend == "native" else output.vbd.cosserat_plastic.numpy()
            enabled_axes = np.array(active)
            np.testing.assert_array_equal(result[:, ~enabled_axes], before[:, ~enabled_axes])
            if enabled_axes.any():
                test.assertGreater(np.linalg.norm(result[:, enabled_axes] - before[:, enabled_axes]), 0.01)
            else:
                measure = solver.rod_plastic_measure if backend == "native" else output.vbd.cosserat_measure
                np.testing.assert_array_equal(measure.numpy(), 0)


def test_plastic_mode_gradients(test, device):
    """Keep derivatives through frozen torsional history and suppress forbidden yield derivatives."""
    builder = _builder(kinematic=True, attributes={"yield_angles": wp.vec3(0.06, 0.1, 0.08)})
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    for mode in ("bend", "bend-twist"):
        solver = SolverVBD(model, iterations=1, rigid_compliant_alm=True, cosserat_plasticity=mode)
        initial, output = model.state(), model.state()
        poses = initial.body_q.numpy()
        poses[0, 3:] = np.array(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.4, 0.3, 0.5)), 0.7))
        initial.body_q.assign(poses)
        initial.vbd.cosserat_plastic.assign([[0.01, 0.02, 0.03]])
        tape = wp.Tape()
        with tape:
            solver.step(initial, output, None, None, 0.01)
        tape.backward(
            grads={output.vbd.cosserat_plastic: wp.ones_like(output.vbd.cosserat_plastic, requires_grad=False)}
        )
        gradients = model.vbd.cosserat_yield_angles.grad.numpy()
        test.assertTrue(np.isfinite(gradients).all())
        test.assertGreater(np.linalg.norm(gradients[0, :2]), 1e-4)
        if mode == "bend":
            np.testing.assert_array_equal(gradients[:, 2], 0)
            np.testing.assert_array_equal(initial.vbd.cosserat_plastic.grad.numpy()[:, 2], 1)
        else:
            test.assertGreater(abs(gradients[0, 2]), 1e-4)
        tape.zero()


def test_mask_refresh(test, device):
    """Keep coefficient masks and bending-only yield selection after model notifications."""
    builder = _builder(attributes={"yield_angles": wp.vec3(0.1, 0.2, 0.3)})
    builder.color()
    model = builder.finalize(device=device)
    solver = SolverVBD(model, cosserat_stiffness=5, cosserat_plasticity="bend", rigid_compliant_alm=True)
    model.joint_target_ke.assign([31, 37, 41, 43])
    model.vbd.cosserat_yield_angles.assign([[0.2, 0.3, 0.4]])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_array_equal(solver._cosserat.linear_stiffness.numpy(), [[31, 0, 0]])
    np.testing.assert_array_equal(solver._cosserat.angular_stiffness.numpy(), [[41, 41, 0]])
    np.testing.assert_allclose(solver._cosserat.yield_angles.numpy(), [[0.2, 0.3, 0]], rtol=1e-7)
    with test.assertRaises(ValueError):
        SolverVBD(model, cosserat_stiffness=16, rigid_compliant_alm=True)
    with test.assertRaises(ValueError):
        SolverVBD(model, cosserat_stiffness=-1, rigid_compliant_alm=True)
    with test.assertRaises(ValueError):
        SolverVBD(model, cosserat_plasticity="typo", rigid_compliant_alm=True)
    with test.assertRaises(AttributeError):
        solver.cosserat_stiffness = 0
    with test.assertRaises(AttributeError):
        solver.cosserat_plasticity_mode = "off"


class TestRodMaterialModes(unittest.TestCase):
    def test_demo_material_options(self):
        """Resolve common options in every cable demo, preserving the existing defaults."""
        for example, default in ((Bending, "bend"), (Pile, "off"), (Untie, "off"), (FrankaUntie, "off")):
            args = example.create_parser().parse_args([])
            resolve_material_modes(args)
            self.assertEqual(args.cosserat_stiffness, 15)
            self.assertEqual(args.plasticity, default)
            for options, expected in (
                (["--stiffness", "stretch", "bend"], 5),
                (["--disable-stiffness", "shear", "twist"], 5),
                (["--stiffness", "none"], 0),
            ):
                args = example.create_parser().parse_args([*options, "--plasticity", "bend-twist"])
                resolve_material_modes(args)
                self.assertEqual(args.cosserat_stiffness, expected)
                np.testing.assert_allclose(material_attributes(args)["vbd:cosserat_yield_angles"], [0.06, 0.1, 0.1])
        for options in (
            ["--stiffness", "all", "bend"],
            ["--stiffness", "none", "twist"],
            ["--elastic", "--plasticity", "bend-twist"],
            ["--plasticity", "bend", "--bend-yield-angles", "0", "0.1"],
        ):
            with self.assertRaises(ValueError):
                resolve_material_modes(Bending.create_parser().parse_args(options))
        with self.assertRaises(ValueError):
            resolve_material_modes(Pile.create_parser().parse_args(["--rod-model", "der", "--plasticity", "bend"]))
        for options in (["--elastic"], ["--plasticity", "off"]):
            args = Bending.create_parser().parse_args(options)
            resolve_material_modes(args)
            self.assertEqual(args.plasticity, "off")


for function in (
    test_stiffness_combinations,
    test_material_mode_gradients,
    test_plastic_axis_modes,
    test_plastic_mode_gradients,
    test_mask_refresh,
):
    add_function_test(TestRodMaterialModes, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
