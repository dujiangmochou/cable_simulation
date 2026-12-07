# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cost policies preserve contact physics and select explicit gradient semantics."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable.example_cosserat_cable_pile import Example as Pile
from cable_sim.examples.cable.example_dual_franka_rope_bending import Example as Bending
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_differentiable import _empty_state, state_arrays
from cable_sim.tests.test_franka_cable_coupling import _scene as coupling_scene
from cable_sim.tests.test_rod_contact_gradients import _objective
from cable_sim.tests.test_rod_cosserat_gradients import _initial as material_initial
from cable_sim.tests.test_rod_cosserat_gradients import _scene as material_scene
from cable_sim.tests.test_rod_static_friction import _scene as friction_scene
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _solver(model, mode, *, contact=False, plasticity=True):
    return SolverVBD(
        model,
        iterations=3,
        rigid_compliant_alm=True,
        cosserat_self_contact=contact,
        cosserat_static_friction=contact,
        cosserat_gradient_mode=mode,
        cosserat_plasticity=plasticity,
        friction_epsilon=0.03,
    )


def _advance(model, solver, initial, *, grad=False, steps=3):
    current = initial
    for _ in range(steps):
        output = _empty_state(initial, requires_grad=grad)
        current.body_f = initial.body_f
        solver.step(current, output, None, None, 0.005)
        current = output
    return current


def test_forward_modes(test, device):
    model, _, initial = friction_scene(device, requires_grad=False)
    results = []
    for mode in SolverVBD.CosseratGradientMode:
        solver = _solver(model, mode, contact=True)
        result = _advance(model, solver, initial)
        results.append([a.numpy() for a in state_arrays(result)])
        buffers = solver._cosserat_differentiable._forward_buffers
        addresses = {name: a.ptr for name, a in buffers.items()}
        _advance(model, solver, initial)
        test.assertEqual(addresses, {name: a.ptr for name, a in buffers.items()})
        test.assertTrue(all(not a.requires_grad for a in buffers.values()))
    for result in results[1:]:
        for a, b in zip(results[0], result, strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-7)


def test_gradient_modes(test, device):
    """Frozen contact keeps forces but removes friction/material-shape derivatives."""
    model, _, _ = friction_scene(device)
    model.vbd.cosserat_linear_stiffness.assign(np.tile([0.1, 0.2, 0.3], (model.joint_count, 1)))
    results = []
    for mode in ("full", "frozen-contact"):
        solver = _solver(model, mode, contact=True)
        initial = model.state()
        forces = np.zeros((model.body_count, 6), dtype=np.float32)
        forces[0, :3] = [0.02, 0.01, 8.0]
        initial.body_f.assign(forces)
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            output = _advance(model, solver, initial, grad=True)
            wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        material_grad = model.vbd.cosserat_linear_stiffness.grad.numpy().copy()
        friction_grad = model.shape_material_mu.grad.numpy().copy()
        test.assertTrue(np.isfinite(material_grad).all())
        test.assertGreater(np.linalg.norm(material_grad), 1e-10)
        if mode == "full":
            test.assertGreater(np.linalg.norm(friction_grad), 1e-8)
        else:
            np.testing.assert_array_equal(friction_grad, 0)
        results.append(output.body_q.numpy())
        tape.zero()
    np.testing.assert_allclose(*results, rtol=2e-6, atol=2e-7)


def test_checkpoint_frozen_contact(test, device):
    model, _, initial = friction_scene(device)
    gradients = []
    primals = []
    for checkpoint in (None, 2):
        solver = _solver(model, "frozen-contact", contact=True)
        tape = wp.Tape()
        loss = wp.zeros(1, device=device, requires_grad=True)
        if checkpoint is None:
            with tape:
                output = _advance(model, solver, initial, grad=True)
        else:
            output = _empty_state(initial, requires_grad=True)
            solver.rollout(initial, output, steps=3, dt=0.005, checkpoint_interval=checkpoint, tape=tape)
        with tape:
            wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        primals.append(output.body_q.numpy())
        gradients.append(initial.body_f.grad.numpy().copy())
        test.assertGreater(np.linalg.norm(gradients[-1]), 1e-5)
        tape.zero()
    np.testing.assert_allclose(*primals, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(*gradients, rtol=2e-5, atol=2e-6)


def test_material_gradients(test, device):
    """Without contact, frozen and full policies produce the same gradients."""
    model, _ = material_scene(device)
    initial = material_initial(model)
    gradients = []
    for mode in ("full", "frozen-contact"):
        solver = _solver(model, mode)
        tape = wp.Tape()
        loss = wp.zeros(1, device=device, requires_grad=True)
        with tape:
            output = _advance(model, solver, initial, grad=True)
            wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        gradients.append(model.vbd.cosserat_angular_stiffness.grad.numpy().copy())
        test.assertGreater(np.linalg.norm(gradients[-1]), 1e-8)
        tape.zero()
    np.testing.assert_allclose(*gradients, rtol=1e-6, atol=1e-7)


def test_plasticity_switch(test, device):
    model, _ = material_scene(device)
    initial = material_initial(model)
    initial.vbd.cosserat_plastic.assign(np.full((model.joint_count, 3), 0.001, dtype=np.float32))
    solver = _solver(model, "full", plasticity=False)
    tape = wp.Tape()
    with tape:
        output = _advance(model, solver, initial, grad=True)
    for a, b in zip(state_arrays(initial)[2:5], state_arrays(output)[2:5], strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    seed = wp.ones_like(output.vbd.cosserat_plastic, requires_grad=False)
    tape.backward(grads={output.vbd.cosserat_plastic: seed})
    np.testing.assert_array_equal(initial.vbd.cosserat_plastic.grad.numpy(), 1)
    enabled = _advance(model, _solver(model, "full"), initial)
    test.assertGreater(
        np.linalg.norm(enabled.vbd.cosserat_plastic.numpy() - initial.vbd.cosserat_plastic.numpy()), 1e-5
    )

    # The native in-place solver also skips plastic flow.
    model, _ = material_scene(device, requires_grad=False)
    solver = _solver(model, "off", plasticity=False)
    solver.rod_plastic_strain.assign(np.full((model.joint_count, 3), 0.001, dtype=np.float32))
    before = solver.rod_plastic_strain.numpy().copy()
    _advance(model, solver, material_initial(model), steps=1)
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), before)


def test_off_and_configuration(test, device):
    model, _, initial = friction_scene(device)
    solver = _solver(model, "off", contact=True)
    output = model.state()
    with wp.Tape():
        with test.assertRaisesRegex(ValueError, "cannot record"):
            solver.step(initial, output, None, None, 0.005)
    with test.assertRaisesRegex(ValueError, "cannot record"):
        solver.rollout(initial, output, steps=2, dt=0.005, tape=wp.Tape())
    with test.assertRaises(ValueError):
        _solver(model, "typo", contact=True)
    with test.assertRaises(AttributeError):
        solver.cosserat_gradient_mode = SolverVBD.CosseratGradientMode.FULL
    with test.assertRaises(AttributeError):
        solver.cosserat_plasticity = True


def test_captured_forward(test, device):
    model, _, initial = friction_scene(device, requires_grad=False)
    solver = _solver(model, "off", contact=True, plasticity=False)
    output = _advance(model, solver, initial, steps=1)
    expected = output.body_q.numpy().copy()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, output, None, None, 0.005)
    for _ in range(2):
        wp.capture_launch(capture.graph)
        solver.check_cosserat_status()
        np.testing.assert_allclose(output.body_q.numpy(), expected, rtol=2e-6, atol=2e-7)


def test_native_contact(test, device):
    """Native contact moves tools, exports reactions and preserves physical trial inputs."""
    model, _, initial = friction_scene(device, requires_grad=False)
    solver = SolverVBD(
        model, iterations=4, rigid_compliant_alm=True, cosserat_contact_mode="newton", cosserat_plasticity=False
    )
    test.assertIsNone(solver._cosserat_differentiable)
    test.assertIsNotNone(solver.collision_pipeline)
    test.assertEqual(solver.cosserat_gradient_mode, SolverVBD.CosseratGradientMode.OFF)
    poses = initial.body_q.numpy().copy()
    targets = poses.copy()
    targets[1, 1] += 0.003
    targets[2, 1] -= 0.003
    targets = wp.array(targets, dtype=wp.transform, device=device)
    wrenches = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
    results = []
    for _ in range(2):
        output = model.state()
        solver.step(initial, output, None, None, 0.005, kinematic_targets=targets, cosserat_contact_wrenches=wrenches)
        np.testing.assert_array_equal(initial.body_q.numpy(), poses)
        np.testing.assert_allclose(output.body_q.numpy()[1:], targets.numpy()[1:], atol=1e-7)
        test.assertGreater(np.linalg.norm(wrenches.numpy()), 1e-6)
        np.testing.assert_allclose(wrenches.numpy()[:, :3].sum(axis=0), 0, atol=1e-6)
        results.append((output.body_q.numpy(), wrenches.numpy()))
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
    with wp.Tape():
        with test.assertRaisesRegex(ValueError, "cannot record"):
            solver.step(initial, model.state(), None, None, 0.005)
    with test.assertRaises(ValueError):
        SolverVBD(model, rigid_compliant_alm=True, cosserat_contact_mode="newton", cosserat_gradient_mode="full")


def test_captured_native_contact(test, device):
    model, _, initial = friction_scene(device, requires_grad=False)
    solver = SolverVBD(
        model, iterations=3, rigid_compliant_alm=True, cosserat_contact_mode="newton", cosserat_plasticity=False
    )
    targets = initial.body_q.numpy().copy()
    targets[1, 1] += 0.003
    targets[2, 1] -= 0.003
    targets = wp.array(targets, dtype=wp.transform, device=device)
    wrenches = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
    output = model.state()
    solver.step(initial, output, None, None, 0.005, kinematic_targets=targets, cosserat_contact_wrenches=wrenches)
    expected = output.body_q.numpy().copy()
    expected_wrenches = wrenches.numpy().copy()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, output, None, None, 0.005, kinematic_targets=targets, cosserat_contact_wrenches=wrenches)
    wp.capture_launch(capture.graph)
    solver.check_cosserat_status()
    np.testing.assert_allclose(output.body_q.numpy(), expected, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(wrenches.numpy(), expected_wrenches, rtol=2e-5, atol=2e-6)


def test_native_coupling(test, device):
    with wp.ScopedDevice(device):
        coupling, _ = coupling_scene(device)
        coupling.cable_solver = SolverVBD(
            coupling.cable_model,
            iterations=4,
            rigid_compliant_alm=True,
            cosserat_contact_mode="newton",
            cosserat_plasticity=False,
        )
        robot, cable = coupling.robot_model.state(), coupling.cable_model.state()
        robot.joint_q.assign(np.array([0.003, -0.003], dtype=np.float32))
        newton.eval_fk(coupling.robot_model, robot.joint_q, robot.joint_qd, robot)
        before = [a.numpy().copy() for a in coupling.arrays(robot, cable)]
        output, cable_out, reactions, _, residual = coupling.step(robot, cable, coupling.robot_model.control(), 0.005)
        test.assertFalse(output.joint_q.requires_grad)
        test.assertFalse(cable_out.body_q.requires_grad)
        test.assertGreater(np.linalg.norm(reactions.numpy()), 1e-6)
        test.assertTrue(np.isfinite(residual.numpy()).all())
        snapshot = coupling.snapshot(output, cable_out)
        for a, b in zip(coupling.arrays(*snapshot), coupling.arrays(output, cable_out), strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
        for a, b in zip(coupling.arrays(robot, cable), before, strict=True):
            np.testing.assert_array_equal(a.numpy(), b)


def test_native_plastic_history(test, device):
    model, reference = material_scene(device, requires_grad=False)
    initial = material_initial(model)
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True, cosserat_contact_mode="newton")
    expected = model.state()
    reference.step(material_initial(model), expected, None, None, 0.015)
    outputs = []
    for _ in range(2):
        output = model.state()
        solver.step(initial, output, None, None, 0.015)
        outputs.append(output.vbd.cosserat_plastic.numpy())
        np.testing.assert_allclose(output.body_q.numpy(), expected.body_q.numpy(), rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(
            output.vbd.cosserat_plastic.numpy(), reference.rod_plastic_strain.numpy(), rtol=2e-6, atol=2e-7
        )
    test.assertGreater(np.linalg.norm(outputs[0]), 1e-5)
    np.testing.assert_array_equal(*outputs)
    np.testing.assert_array_equal(initial.vbd.cosserat_plastic.numpy(), 0)
    following = model.state()
    solver.step(output, following, None, None, 0.015)
    test.assertTrue(np.all(following.vbd.cosserat_measure.numpy() >= output.vbd.cosserat_measure.numpy()))


class TestRodModes(unittest.TestCase):
    def test_example_switches(self):
        args = Pile.create_parser().parse_args(["--rod-model", "der", "--contact-mode", "newton"])
        self.assertEqual(args.rod_model, "der")
        self.assertEqual(args.gradient_mode, "off")
        for arguments in (
            ["--contact-mode", "newton", "--gradient-mode", "full"],
            ["--gradient-mode", "off", "--check-gradients"],
            ["--gradient-mode", "frozen-contact", "--check-gradients"],
            ["--elastic", "--plasticity", "on"],
        ):
            args = Bending.create_parser().parse_args(arguments)
            with self.assertRaises(ValueError):
                Bending(None, args)


for function in (
    test_forward_modes,
    test_gradient_modes,
    test_checkpoint_frozen_contact,
    test_material_gradients,
    test_plasticity_switch,
    test_off_and_configuration,
    test_native_contact,
    test_native_coupling,
    test_native_plastic_history,
):
    add_function_test(TestRodModes, function.__name__, function, devices=get_test_devices())
add_function_test(TestRodModes, "test_captured_forward", test_captured_forward, devices=get_cuda_test_devices())
add_function_test(
    TestRodModes, "test_captured_native_contact", test_captured_native_contact, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
