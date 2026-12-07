# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validate Cosserat Dahl hysteresis, history ownership and trajectory adjoints."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_cosserat import dahl_response
from cable_sim.solvers.vbd.rod_differentiable import _empty_state, state_arrays
from cable_sim.tests.test_rod_cosserat import _builder
from cable_sim.tests.test_rod_cosserat_gradients import _initial, _scene
from cable_sim.tests.test_rod_static_friction import _scene as contact_scene
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.kernel(enable_backward=False)
def _small_dahl_reversals(result: wp.array[float]):
    stress, increment = wp.vec3(0.00015, 0.0, 0.0), wp.vec3(2e-7, 0.0, 0.0)
    for i in range(10000):
        delta = 2e-7 if i % 2 == 0 else -2e-7
        stress, _tangent, increment = dahl_response(
            wp.vec3(delta, 0.0, 0.0), wp.vec3(0.0), wp.vec3(0.003), stress, increment, 0.1, 0.05
        )
    result[0] = stress[0]


def test_small_reversals_relax_stored_stress(test, device):
    """Resolve sub-microradian reversals without amplifying stored Dahl stress."""
    stress = 0.00015
    for i in range(10000):
        delta = 2e-7 if i % 2 == 0 else -2e-7
        direction = 1 if delta > 0 else -1
        stress += (direction * 0.0003 - stress) * -np.expm1(-abs(delta) / 0.05)
    result = wp.empty(1, dtype=float, device=device)
    wp.launch(_small_dahl_reversals, 1, outputs=[result], device=device)
    test.assertAlmostEqual(float(result.numpy()[0]), stress, delta=2e-8)
    test.assertLess(float(result.numpy()[0]), 0.00015)


def _enable(model, solver, eps=0.08, tau=0.06):
    model.vbd.dahl_eps_max.fill_(eps)
    model.vbd.dahl_tau.fill_(tau)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)


def _kinematic(device, *, mode="full", stiffness=SolverVBD.CosseratStiffness.ALL, plastic=False):
    builder = _builder(
        kinematic=True,
        attributes={
            "angular_stiffness": wp.vec3(2.0, 3.0, 4.0),
            "yield_angles": wp.vec3(0.12, 0.15, 0.18) if plastic else wp.vec3(0.0),
        },
    )
    builder.color()
    model = builder.finalize(device=device, requires_grad=mode == "full")
    model.vbd.dahl_eps_max.fill_(0.08)
    model.vbd.dahl_tau.fill_(0.06)
    solver = SolverVBD(
        model,
        iterations=2,
        rigid_compliant_alm=True,
        cosserat_gradient_mode="off" if mode == "newton" else mode,
        cosserat_contact_mode="newton" if mode == "newton" else "auto",
        cosserat_stiffness=stiffness,
    )
    return model, solver


def _prescribed(model, solver, state, angle, *, axis=0, dt=0.01):
    target = state.body_q.numpy().copy()
    target[0, 3:] = wp.quat_from_axis_angle(wp.vec3(np.eye(3)[axis]), float(angle))
    out = model.state()
    if solver._cosserat_differentiable is None and solver._cosserat_native is None:
        state.body_q.assign(target)
        solver.step(state, out, None, None, dt)
    else:
        solver.step(
            state, out, None, None, dt, kinematic_targets=wp.array(target, dtype=wp.transform, device=model.device)
        )
    return out


def test_cyclic_hysteresis(test, device):
    """Retain rate-independent cyclic dissipation and angular stress envelopes without plastic flow."""
    angles = np.r_[np.linspace(0, 0.4, 21), np.linspace(0.4, -0.4, 41)[1:], np.linspace(-0.4, 0.4, 41)[1:]]
    histories = []
    for dt in (0.01, 0.05):
        model, solver = _kinematic(device)
        state = model.state()
        stress = []
        for angle in angles:
            state = _prescribed(model, solver, state, angle, dt=dt)
            stress.append(state.vbd.cosserat_dahl_stress.numpy()[0, 0])
        stress = np.asarray(stress)
        test.assertLessEqual(np.max(np.abs(stress)), 0.160001)
        # The complete -0.4 -> +0.4 -> -0.4 cycle has positive dissipated work.
        work = np.sum(0.5 * (stress[20:-1] + stress[21:]) * np.diff(angles[20:]))
        test.assertGreater(work, 0.15)
        np.testing.assert_array_equal(state.vbd.cosserat_plastic.numpy(), 0.0)
        histories.append(stress)
    np.testing.assert_allclose(*histories, rtol=1e-6, atol=1e-7)


def test_forward_backends(test, device):
    """Match committed bending/torsional memory across native, out-of-place and native-contact paths."""
    for axis in (0, 2):
        reference = None
        for mode in ("off", "full", "newton"):
            model, solver = _kinematic(device, mode=mode, plastic=True)
            state = model.state()
            values = []
            for angle in (0.0, 0.09, 0.24, 0.41, 0.27, -0.12, -0.31, 0.1):
                state = _prescribed(model, solver, state, angle, axis=axis)
                material = solver._cosserat if mode == "off" else state.vbd
                prefix = "" if mode == "off" else "cosserat_"
                values.append(
                    np.r_[
                        getattr(material, prefix + "dahl_stress").numpy()[0],
                        getattr(material, prefix + "plastic").numpy()[0],
                    ]
                )
            if reference is None:
                reference = values
            else:
                np.testing.assert_allclose(values, reference, rtol=2e-5, atol=2e-6)
            test.assertGreater(np.max(np.abs(np.asarray(values)[:, axis])), 0.1)


def test_fresh_baseline_and_dynamic_response(test, device):
    """Start a pre-bent specimen stress-free and apply internal moments to dynamic rods."""
    model, solver = _kinematic(device)
    initial = model.state()
    poses = initial.body_q.numpy()
    poses[0, 3:] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.25)
    initial.body_q.assign(poses)
    current = _prescribed(model, solver, initial, 0.25)
    np.testing.assert_array_equal(current.vbd.cosserat_dahl_stress.numpy(), 0.0)
    current = _prescribed(model, solver, current, 0.30)
    expected = 0.16 * (1.0 - np.exp(-0.05 / 0.06))
    np.testing.assert_allclose(current.vbd.cosserat_dahl_stress.numpy()[0, 0], expected, rtol=2e-6)
    model, solver = _scene(device, plastic=False)
    initial = _initial(model)
    baseline = _advance(model, solver, initial)
    _enable(model, solver)
    with_friction = _advance(model, solver, initial)
    test.assertGreater(np.linalg.norm(with_friction.body_q.numpy() - baseline.body_q.numpy()), 1e-4)


def test_dynamic_backend_parity(test, device):
    """Preserve elastic/plastic dynamic trajectories when switching the differentiation backend."""
    for plastic in (False, True):
        model, solver = _scene(device, plastic=plastic)
        forward_model, forward_solver = _scene(device, plastic=plastic, requires_grad=False)
        _enable(model, solver)
        _enable(forward_model, forward_solver)
        result = _advance(model, solver, _initial(model))
        expected = _advance(forward_model, forward_solver, _initial(forward_model))
        np.testing.assert_allclose(result.body_q.numpy(), expected.body_q.numpy(), rtol=3e-5, atol=3e-6)
        np.testing.assert_allclose(result.body_qd.numpy(), expected.body_qd.numpy(), rtol=3e-4, atol=3e-5)
        np.testing.assert_allclose(
            result.vbd.cosserat_dahl_stress.numpy(), forward_solver.rod_dahl_stress.numpy(), rtol=3e-5, atol=3e-6
        )


@wp.kernel
def _loss(poses: wp.array[wp.transform], stress: wp.array[wp.vec3], loss: wp.array[float]):
    value = float(0.0)
    for i in range(poses.shape[0]):
        q = wp.transform_get_rotation(poses[i])
        value += q[0] + 0.3 * q[1] + 0.2 * q[2]
    for j in range(stress.shape[0]):
        value += wp.dot(stress[j], wp.vec3(0.2, -0.3, 0.1))
    loss[0] = value


def _advance(model, solver, initial, *, steps=5):
    current = initial
    for _ in range(steps):
        output = _empty_state(initial, requires_grad=model.requires_grad)
        current.body_f = initial.body_f
        solver.step(current, output, None, None, 0.015)
        current = output
    return current


def _value(model, solver, initial):
    final = _advance(model, solver, initial)
    loss = wp.zeros(1, device=model.device)
    wp.launch(_loss, 1, inputs=[final.body_q, final.vbd.cosserat_dahl_stress], outputs=[loss], device=model.device)
    return float(loss.numpy()[0])


def test_gradients_and_checkpoint(test, device):
    """Match material/history finite differences and preserve complete checkpoint adjoints."""
    for plastic in (False, True):
        model, solver = _scene(device, plastic=plastic)
        _enable(model, solver)
        initial = _initial(model)
        initial.vbd.cosserat_dahl_stress.fill_(wp.vec3(0.02, -0.03, 0.01))
        initial.vbd.cosserat_dahl_increment.fill_(wp.vec3(0.03, -0.02, 0.01))
        initial.vbd.cosserat_dahl_initialized.fill_(1.0)
        parameters = [
            model.vbd.dahl_eps_max,
            model.vbd.dahl_tau,
            model.vbd.cosserat_angular_stiffness,
            initial.vbd.cosserat_dahl_stress,
            initial.body_f,
        ]
        saved = [a.numpy().copy() for a in state_arrays(initial)]
        loss = wp.zeros(1, device=device, requires_grad=True)
        with wp.Tape() as tape:
            final = _advance(model, solver, initial)
            wp.launch(_loss, 1, inputs=[final.body_q, final.vbd.cosserat_dahl_stress], outputs=[loss], device=device)
        tape.backward(loss)
        expected_gradients = [a.grad.numpy().copy() for a in parameters]
        expected_values = [a.numpy().copy() for a in state_arrays(final)]
        rng = np.random.default_rng(41)
        for array, gradient in zip(parameters, expected_gradients, strict=True):
            original = array.numpy().copy()
            direction = rng.normal(size=original.shape).astype(np.float32)
            direction /= max(float(np.linalg.norm(direction)), 1.0)
            eps = 3.0e-4
            array.assign(original + eps * direction)
            plus = _value(model, solver, initial)
            array.assign(original - eps * direction)
            minus = _value(model, solver, initial)
            array.assign(original)
            np.testing.assert_allclose(np.sum(gradient * direction), (plus - minus) / (2 * eps), rtol=0.03, atol=8e-4)
        test.assertGreater(np.linalg.norm(expected_gradients[0]), 1e-3)
        test.assertGreater(np.linalg.norm(expected_gradients[1]), 1e-3)
        tape.zero()
        for interval in (1, 3):
            output = model.state()
            loss = wp.zeros(1, device=device, requires_grad=True)
            replay = wp.Tape()
            solver.rollout(initial, output, steps=5, dt=0.015, checkpoint_interval=interval, tape=replay)
            with replay:
                wp.launch(
                    _loss, 1, inputs=[output.body_q, output.vbd.cosserat_dahl_stress], outputs=[loss], device=device
                )
            replay.backward(loss)
            for a, value in zip(state_arrays(output), expected_values, strict=True):
                np.testing.assert_allclose(a.numpy(), value, rtol=1e-6, atol=1e-7)
            for a, gradient in zip(parameters, expected_gradients, strict=True):
                np.testing.assert_allclose(a.grad.numpy(), gradient, rtol=2e-4, atol=2e-5)
            replay.zero()
        for a, before in zip(state_arrays(initial), saved, strict=True):
            np.testing.assert_array_equal(a.numpy(), before)


def test_masks_reset_and_refresh(test, device):
    """Clear selected-world memory and respect disabled axes and runtime authoring changes."""
    builder = newton.ModelBuilder()
    template = _builder(kinematic=True)
    for _ in range(2):
        builder.begin_world()
        builder.add_builder(template)
        builder.end_world()
    builder.color()
    model = builder.finalize(device=device)
    model.vbd.dahl_eps_max.fill_(0.08)
    model.vbd.dahl_tau.fill_(0.06)
    solver = SolverVBD(
        model,
        iterations=2,
        rigid_compliant_alm=True,
        cosserat_gradient_mode="full",
        cosserat_stiffness=SolverVBD.CosseratStiffness.ALL & ~SolverVBD.CosseratStiffness.TWIST,
    )
    state = model.state()
    state.vbd.cosserat_dahl_stress.fill_(wp.vec3(0.1, -0.1, 0.2))
    state.vbd.cosserat_dahl_initialized.fill_(1.0)
    out = model.state()
    solver.step(state, out, None, None, 0.01)
    np.testing.assert_array_equal(out.vbd.cosserat_dahl_stress.numpy()[:, 2], 0.0)
    before = out.vbd.cosserat_dahl_stress.numpy().copy()
    solver.reset(out, world_mask=wp.array([True, False, False], dtype=bool, device=device))
    np.testing.assert_array_equal(out.vbd.cosserat_dahl_stress.numpy()[0], 0.0)
    np.testing.assert_array_equal(out.vbd.cosserat_dahl_stress.numpy()[1], before[1])
    _enable(model, solver, eps=0.0)
    final = model.state()
    solver.step(out, final, None, None, 0.01)
    np.testing.assert_array_equal(final.vbd.cosserat_dahl_stress.numpy(), 0.0)
    _enable(model, solver)
    test.assertTrue(solver._cosserat.dahl_enabled)
    model.vbd.dahl_tau.fill_(float("nan"))
    with test.assertRaisesRegex(ValueError, "dahl_tau"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)


def test_contact_history_composition(test, device):
    """Replay internal hysteresis and external sticking/sliding histories together."""
    model, solver, initial = contact_scene(device, iterations=4)
    model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(0.02, 0.03, 0.01))
    forces = initial.body_f.numpy()
    forces[0, 3] = 0.01
    initial.body_f.assign(forces)
    _enable(model, solver)
    reference = None
    for checkpoint in (False, True):
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        if checkpoint:
            final = model.state()
            solver.rollout(initial, final, steps=4, dt=0.002, checkpoint_interval=2, tape=tape)
        else:
            current = initial
            with tape:
                for _ in range(4):
                    output = model.state()
                    current.body_f = initial.body_f
                    solver.step(current, output, None, None, 0.002)
                    current = output
            final = current
        with tape:
            wp.launch(_loss, 1, inputs=[final.body_q, final.vbd.cosserat_dahl_stress], outputs=[loss], device=device)
        tape.backward(loss)
        values = [a.numpy().copy() for a in state_arrays(final)]
        gradient = model.vbd.dahl_eps_max.grad.numpy().copy()
        test.assertGreater(np.linalg.norm(final.vbd.cosserat_friction_multiplier.numpy()), 1e-5)
        test.assertGreater(np.linalg.norm(final.vbd.cosserat_dahl_stress.numpy()), 1e-6)
        test.assertGreater(np.linalg.norm(gradient), 1e-6)
        if reference is None:
            reference = values, gradient
        else:
            for actual, expected in zip(values, reference[0], strict=True):
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)
            np.testing.assert_allclose(gradient, reference[1], rtol=3e-4, atol=1e-6)
        tape.zero()


def test_captured_history(test, device):
    """Repeat captured steps without accumulating memory from rejected trial evaluations."""
    model, solver = _scene(device, requires_grad=False)
    _enable(model, solver)
    # Explicit full mode uses the out-of-place implementation without a Tape.
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True, cosserat_gradient_mode="full")
    initial, output = _initial(model), model.state()
    solver.step(initial, output, None, None, 0.015)
    expected = [a.numpy().copy() for a in state_arrays(output)]
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, output, None, None, 0.015)
    for _ in range(2):
        wp.capture_launch(capture.graph)
        solver.check_cosserat_status()
        for a, value in zip(state_arrays(output), expected, strict=True):
            np.testing.assert_array_equal(a.numpy(), value)


class TestRodDahl(unittest.TestCase):
    pass


for _test in (
    test_small_reversals_relax_stored_stress,
    test_cyclic_hysteresis,
    test_forward_backends,
    test_fresh_baseline_and_dynamic_response,
    test_dynamic_backend_parity,
    test_gradients_and_checkpoint,
    test_masks_reset_and_refresh,
    test_contact_history_composition,
):
    add_function_test(TestRodDahl, _test.__name__, _test, devices=get_test_devices())
add_function_test(TestRodDahl, "test_captured_history", test_captured_history, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
