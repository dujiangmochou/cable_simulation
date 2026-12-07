# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check cable adjoints against finite differences and the forward solver."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_cosserat import rotation_log
from cable_sim.solvers.vbd.rod_differentiable import _empty_state, _forces_at, _solve, state_arrays
from cable_sim.tests.test_rod_cosserat import _builder
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _scene(device, *, requires_grad=True, plastic=True, count=3):
    builder = newton.ModelBuilder(gravity=(0.0, -0.3, 0.0))
    SolverVBD.register_custom_attributes(builder)
    joints = []
    for i in range(count):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0, 0, 0.2 * (i + 0.5)), wp.quat_identity()),
            mass=0.2,
            inertia=wp.diag(wp.vec3(0.003, 0.004, 0.005)),
        )
        joints.append(
            builder.add_joint_rod(
                i - 1,
                body,
                parent_xform=wp.transform(wp.vec3(0, 0, 0.1 if i else 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0, 0, -0.1), wp.quat_identity()),
                stretch_stiffness=80,
                shear_stiffness=30,
                bend_stiffness=2,
                twist_stiffness=1,
                custom_attributes={
                    "vbd:cosserat_enabled": True,
                    "vbd:cosserat_angular_stiffness": wp.vec3(2, 3, 1),
                    "vbd:cosserat_linear_damping": wp.vec3(0.02, 0.03, 0.04),
                    "vbd:cosserat_angular_damping": wp.vec3(0.002, 0.003, 0.001),
                    "vbd:cosserat_yield_angles": wp.vec3(0.07, 0.1, 0) if plastic else wp.vec3(0),
                    "vbd:cosserat_hardening": wp.vec3(0.2, 0.3, 0.1),
                    "vbd:cosserat_hardening_iso": 0.15,
                    "vbd:cosserat_flow": 0.8,
                },
            )
        )
    builder.add_articulation(joints)
    builder.color()
    model = builder.finalize(device=device, requires_grad=requires_grad)
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True)
    return model, solver


def _initial(model):
    state = model.state()
    poses = state.body_q.numpy()
    for i in range(model.body_count):
        q = wp.normalize(wp.quat(0.15 + i * 0.08, -0.09 - i * 0.03, 0.04, 1.0))
        poses[i, 3:] = np.array(q)
    state.body_q.assign(poses)
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    forces[:, 0] = 0.13
    forces[:, 3] = 0.09
    state.body_f.assign(forces)
    return state


@wp.kernel
def _loss(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    plastic: wp.array[wp.vec3],
    measure: wp.array[float],
    axes: wp.array[wp.vec3],
    rotation_history: wp.array[wp.vec3],
    dahl_stress: wp.array[wp.vec3],
    dahl_increment: wp.array[wp.vec3],
    dahl_initialized: wp.array[float],
    result: wp.array[float],
):
    # One writer: loss storage is never read during the forward pass.
    value = float(0.0)
    for i in range(poses.shape[0]):
        position = wp.transform_get_translation(poses[i])
        rotation = wp.transform_get_rotation(poses[i])
        value = value + wp.dot(position, wp.vec3(0.2, 0.3, 0.1))
        value = value + rotation[0] + 0.4 * rotation[1] + 0.2 * rotation[2]
        value = value + 0.01 * wp.dot(wp.spatial_bottom(velocities[i]), wp.vec3(0.2, 0.1, 0.3))
    for j in range(plastic.shape[0]):
        value = value + wp.dot(plastic[j], wp.vec3(0.3, -0.2, 0.1))
        value = value + 0.1 * measure[j] + wp.dot(axes[j], wp.vec3(0.1, 0.2, 0.3))
    result[0] = value


def _roll(model, solver, initial, *, steps=5):
    current = initial
    for _ in range(steps):
        output = _empty_state(initial, requires_grad=model.requires_grad)
        output.body_f = initial.body_f
        solver.step(current, output, None, None, 0.015)
        current = output
    return current


def _value(model, solver, initial):
    output = _roll(model, solver, initial)
    result = wp.zeros(1, device=model.device, requires_grad=True)
    wp.launch(_loss, 1, inputs=list(state_arrays(output)), outputs=[result], device=model.device)
    return float(result.numpy()[0])


def test_rollout_gradients(test, device):
    """Match multi-step gradients for state, forces, inherited stiffness and plastic parameters."""
    for plastic, twist in ((False, False), (True, False), (True, True)):
        model, solver = _scene(device, plastic=plastic)
        model.vbd.cosserat_linear_stiffness.fill_(wp.vec3(80, 35, -1))
        if twist:
            model.vbd.cosserat_yield_angles.fill_(wp.vec3(0.07, 0.1, 0.025))
        initial = _initial(model)
        if plastic:
            initial.vbd.cosserat_plastic.fill_(wp.vec3(0.01, -0.005, 0))
            initial.vbd.cosserat_measure.fill_(0.03)
            initial.vbd.cosserat_measure_axes.fill_(wp.vec3(0.02))
        loss = wp.zeros(1, device=device, requires_grad=True)
        saved = [a.numpy().copy() for a in state_arrays(initial)]
        tape = wp.Tape()
        with tape:
            output = _roll(model, solver, initial)
            wp.launch(_loss, 1, inputs=list(state_arrays(output)), outputs=[loss], device=device)
        tape.backward(loss)
        for array, before in zip(state_arrays(initial), saved, strict=True):
            np.testing.assert_array_equal(array.numpy(), before)
        rng = np.random.default_rng(17)
        parameters = [
            model.vbd.cosserat_angular_stiffness,
            model.joint_target_ke,
            initial.body_f,
            initial.body_q,
            initial.body_qd,
            model.vbd.cosserat_angular_damping,
            model.vbd.cosserat_linear_stiffness,
            model.vbd.cosserat_linear_damping,
        ]
        if plastic:
            parameters += [
                model.vbd.cosserat_yield_angles,
                model.vbd.cosserat_hardening,
                model.vbd.cosserat_hardening_iso,
                model.vbd.cosserat_flow,
                *state_arrays(initial)[2:],
            ]
        for parameter_index, array in enumerate(parameters):
            original = array.numpy().copy()
            direction = rng.normal(size=original.shape).astype(np.float32)
            # Keep the disabled torsional threshold exactly zero.
            if array is model.vbd.cosserat_yield_angles and not twist:
                direction[:, 2] = 0
            if array is model.vbd.cosserat_linear_stiffness:
                direction[:, 2] = 0
            if array is initial.body_q:
                for index in range(model.body_count):
                    omega = wp.vec3(direction[index, 3:6])
                    q = wp.quat(original[index, 3:])
                    direction[index, 3:] = np.array(0.5 * wp.quat(omega[0], omega[1], omega[2], 0.0) * q)
            direction /= max(float(np.linalg.norm(direction)), 1.0)
            epsilon = 5.0e-4
            if array is model.joint_target_ke or array is model.vbd.cosserat_linear_stiffness:
                epsilon = 0.03
            elif array is model.vbd.cosserat_angular_damping:
                # Smaller differences lose precision in float32 multi-step rollouts.
                epsilon = 2.0e-4
            analytical = float(np.sum(array.grad.numpy() * direction))
            plus = original + epsilon * direction
            minus = original - epsilon * direction
            if array is initial.body_q:
                plus[:, 3:] /= np.linalg.norm(plus[:, 3:], axis=1, keepdims=True)
                minus[:, 3:] /= np.linalg.norm(minus[:, 3:], axis=1, keepdims=True)
            array.assign(plus)
            positive = _value(model, solver, initial)
            array.assign(minus)
            negative = _value(model, solver, initial)
            array.assign(original)
            numerical = (positive - negative) / (2 * epsilon)
            np.testing.assert_allclose(
                analytical,
                numerical,
                rtol=0.025,
                atol=0.001,
                err_msg=f"plastic={plastic}, twist={twist}, parameter={parameter_index}, gradient={analytical}/{numerical}",
            )


def test_cached_color_adjoint(test, device):
    """Caching assembly preserves the full matrix, material and plastic-state VJP."""
    model, solver = _scene(device)
    initial = _initial(model)
    initial.vbd.cosserat_plastic.fill_(wp.vec3(0.01, -0.005, 0))
    initial.vbd.cosserat_measure.fill_(0.03)
    initial.vbd.cosserat_measure_axes.fill_(wp.vec3(0.02))
    parameters = [
        *state_arrays(initial),
        initial.body_f,
        model.vbd.cosserat_angular_stiffness,
        model.vbd.cosserat_linear_stiffness,
        model.vbd.cosserat_angular_damping,
        model.vbd.cosserat_linear_damping,
        model.vbd.cosserat_yield_angles,
        model.vbd.cosserat_hardening,
        model.vbd.cosserat_hardening_iso,
        model.vbd.cosserat_flow,
        model.joint_target_ke,
        model.body_mass,
        model.body_inertia,
        model.body_com,
    ]
    parameters = [array for array in parameters if array.requires_grad]
    reference = None
    for cached in (False, True):
        solver._cosserat_differentiable._cache_color_terms = cached
        loss = wp.zeros(1, device=device, requires_grad=True)
        with wp.Tape() as tape:
            final = _roll(model, solver, initial, steps=3)
            wp.launch(_loss, 1, inputs=list(state_arrays(final)), outputs=[loss], device=device)
        tape.backward(loss)
        values = [array.numpy().copy() for array in state_arrays(final)]
        gradients = [array.grad.numpy().copy() for array in parameters]
        if reference is None:
            reference = values, gradients
        else:
            for actual, expected in zip(values, reference[0], strict=True):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(gradients, reference[1], strict=True):
                np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=2e-6)
        tape.zero()


def test_forward_parity(test, device):
    """Preserve elastic and plastic forward trajectories over several coupled-body steps."""
    for plastic in (False, True):
        model, solver = _scene(device, plastic=plastic)
        reference_model, reference_solver = _scene(device, requires_grad=False, plastic=plastic)
        initial, reference = _initial(model), _initial(reference_model)
        result = _roll(model, solver, initial)
        expected = _roll(reference_model, reference_solver, reference)
        np.testing.assert_allclose(result.body_q.numpy(), expected.body_q.numpy(), rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(result.body_qd.numpy(), expected.body_qd.numpy(), rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(
            result.vbd.cosserat_plastic.numpy(), reference_solver.rod_plastic_strain.numpy(), atol=2e-6
        )


@wp.kernel
def _solve_loss(
    ll: wp.array[wp.mat33],
    aa: wp.array[wp.mat33],
    al: wp.array[wp.mat33],
    linear: wp.array[wp.vec3],
    angular: wp.array[wp.vec3],
    result: wp.array[float],
):
    value = _solve(ll[0], aa[0], al[0], linear[0], angular[0])
    result[0] = wp.dot(value, wp.spatial_vector(0.1, -0.2, 0.4, -0.3, 0.5, 0.6))


def test_local_solve_gradient(test, device):
    """Differentiate both matrix blocks and right-hand sides of the regularized solve."""
    rng = np.random.default_rng(8)
    factor = rng.normal(size=(6, 6))
    matrix = factor @ factor.T + np.eye(6) * 3
    arrays = [
        wp.array([v], dtype=t, device=device, requires_grad=True)
        for v, t in (
            (matrix[:3, :3], wp.mat33),
            (matrix[3:, 3:], wp.mat33),
            (matrix[3:, :3], wp.mat33),
            (rng.normal(size=3), wp.vec3),
            (rng.normal(size=3), wp.vec3),
        )
    ]
    loss = wp.zeros(1, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(_solve_loss, 1, inputs=arrays, outputs=[loss], device=device)
    tape.backward(loss)
    for a in arrays:
        values = a.numpy().copy()
        direction = rng.normal(size=values.shape).astype(np.float32)
        analytical = np.sum(a.grad.numpy() * direction)
        a.assign(values + 0.002 * direction)
        wp.launch(_solve_loss, 1, inputs=arrays, outputs=[loss], device=device)
        plus = loss.numpy()[0]
        a.assign(values - 0.002 * direction)
        wp.launch(_solve_loss, 1, inputs=arrays, outputs=[loss], device=device)
        minus = loss.numpy()[0]
        a.assign(values)
        np.testing.assert_allclose(analytical, (plus - minus) / 0.004, rtol=0.002, atol=2e-5)


def test_checkpoint_gradients(test, device):
    """Match full unrolling across uneven segments, including history, controls and shared parameter sums."""
    model, solver = _scene(device)
    initial = _initial(model)
    initial.vbd.cosserat_plastic.fill_(wp.vec3(0.01, -0.005, 0))
    initial.vbd.cosserat_measure.fill_(0.03)
    initial.vbd.cosserat_measure_axes.fill_(wp.vec3(0.02, 0.01, 0))
    for prescribed in (False, True):
        forces = None
        if prescribed:
            data = np.tile(initial.body_f.numpy(), (7, 1, 1))
            data[3:, :, 3] = -0.6  # Reverse the applied torque after loading.
            forces = wp.array(data, dtype=wp.spatial_vector, device=device, requires_grad=True)
        parameters = [
            model.vbd.cosserat_angular_stiffness,
            model.joint_target_ke,
            model.vbd.cosserat_yield_angles,
            model.vbd.cosserat_hardening,
            model.vbd.cosserat_hardening_iso,
            model.vbd.cosserat_flow,
            *state_arrays(initial),
            forces if prescribed else initial.body_f,
        ]
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        current = initial
        for step in range(7):
            output = _empty_state(initial, requires_grad=True)
            if not prescribed:
                current.body_f = initial.body_f
            with tape:
                if prescribed:
                    # Never overwrite the initial force, which other tests differentiate.
                    current.body_f = wp.zeros_like(initial.body_f, requires_grad=True)
                    wp.launch(
                        _forces_at, model.body_count, inputs=[forces, step], outputs=[current.body_f], device=device
                    )
                solver.step(current, output, None, None, 0.015)
            current = output
        with tape:
            wp.launch(_loss, 1, inputs=list(state_arrays(current)), outputs=[loss], device=device)
        tape.backward(loss)
        expected_state = [a.numpy().copy() for a in state_arrays(current)]
        expected_gradients = [a.grad.numpy().copy() for a in parameters]
        expected_loss = loss.numpy().copy()
        tape.zero()
        for interval in (1, 3, 20):
            destination = model.state()
            checkpoint_tape = wp.Tape()
            solver.rollout(
                initial,
                destination,
                steps=7,
                dt=0.015,
                checkpoint_interval=interval,
                body_forces=forces,
                tape=checkpoint_tape,
            )
            with checkpoint_tape:
                wp.launch(_loss, 1, inputs=list(state_arrays(destination)), outputs=[loss], device=device)
            checkpoint_tape.backward(loss)
            np.testing.assert_allclose(loss.numpy(), expected_loss, atol=1e-6)
            for array, expected in zip(state_arrays(destination), expected_state, strict=True):
                np.testing.assert_allclose(array.numpy(), expected, atol=1e-6)
            for array, expected in zip(parameters, expected_gradients, strict=True):
                np.testing.assert_allclose(array.grad.numpy(), expected, rtol=3e-4, atol=3e-5)
            checkpoint_tape.zero()
            # Repeated optimization passes must not retain hidden material or adjoint state.
            checkpoint_tape.backward(loss)
            for array, expected in zip(parameters, expected_gradients, strict=True):
                np.testing.assert_allclose(array.grad.numpy(), expected, rtol=3e-4, atol=3e-5)
            checkpoint_tape.zero()


@wp.kernel
def _log_loss(tangent: wp.array[wp.vec3], sign: float, result: wp.array[float]):
    v = tangent[0]
    q = sign * wp.normalize(wp.quat(0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1.0))
    result[0] = wp.dot(rotation_log(q), wp.vec3(0.2, -0.3, 0.4))


def test_identity_rotation(test, device):
    """Keep identity rotation derivatives finite and invariant under quaternion sign."""
    for sign in (1.0, -1.0):
        tangent = wp.zeros(1, dtype=wp.vec3, device=device, requires_grad=True)
        result = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_log_loss, 1, inputs=[tangent, sign], outputs=[result], device=device)
        tape.backward(result)
        np.testing.assert_allclose(tangent.grad.numpy(), [[0.2, -0.3, 0.4]], atol=1e-7)
    model, solver = _scene(device, plastic=False)
    initial = model.state()
    loss = wp.zeros(1, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        out = _roll(model, solver, initial)
        wp.launch(_loss, 1, inputs=list(state_arrays(out)), outputs=[loss], device=device)
    tape.backward(loss)
    test.assertTrue(np.isfinite(initial.body_q.grad.numpy()).all())
    test.assertGreater(float(np.linalg.norm(initial.body_q.grad.numpy())), 0.1)


def test_array_access_and_scope(test, device):
    """Detect array overwrites and reject unsupported calls before running a taped step."""
    model, solver = _scene(device)
    initial = _initial(model)
    previous = wp.config.verify_autograd_array_access
    wp.config.verify_autograd_array_access = True
    try:
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        # Allocate states before recording; initialization is not part of the rollout.
        states = [initial] + [model.state() for _ in range(4)]
        with tape:
            for index in range(4):
                solver.step(states[index], states[index + 1], None, None, 0.015)
            wp.launch(_loss, 1, inputs=list(state_arrays(states[-1])), outputs=[loss], device=device)
        tape.backward(loss)
        tape.zero()
        destination = model.state()
        checkpoint_tape = wp.Tape()
        solver.rollout(initial, destination, steps=5, dt=0.015, checkpoint_interval=2, tape=checkpoint_tape)
        with checkpoint_tape:
            wp.launch(_loss, 1, inputs=list(state_arrays(destination)), outputs=[loss], device=device)
        checkpoint_tape.backward(loss)
    finally:
        wp.config.verify_autograd_array_access = previous
    with test.assertRaisesRegex(ValueError, "distinct"):
        solver.step(initial, initial, None, None, 0.015)
    with test.assertRaisesRegex(ValueError, "Control"):
        solver.step(initial, model.state(), model.control(), None, 0.015)
    with test.assertRaisesRegex(ValueError, "positive"):
        solver.step(initial, model.state(), None, None, 0)
    with test.assertRaisesRegex(RuntimeError, "outside"):
        with wp.Tape():
            solver.rollout(initial, model.state(), steps=2, dt=0.015)
    initial.vbd.cosserat_plastic.fill_(wp.vec3(0.1))
    initial.vbd.cosserat_measure.fill_(0.2)
    initial.vbd.cosserat_measure_axes.fill_(wp.vec3(0.1))
    before = initial.body_q.numpy().copy()
    solver.reset(initial, flags=0)
    np.testing.assert_array_equal(initial.body_q.numpy(), before)
    for array in state_arrays(initial)[2:]:
        np.testing.assert_array_equal(array.numpy(), 0)


@wp.kernel
def _sum_losses(first: wp.array[float], second: wp.array[float], total: wp.array[float]):
    total[0] = first[0] + 0.5 * second[0]


def test_checkpoint_composition(test, device):
    """Propagate through chained checkpoint callbacks and an intermediate-state loss."""
    model, solver = _scene(device)
    initial = _initial(model)
    first = wp.zeros(1, device=device, requires_grad=True)
    second = wp.zeros(1, device=device, requires_grad=True)
    total = wp.zeros(1, device=device, requires_grad=True)
    parameters = [initial.body_q, initial.body_f, model.vbd.cosserat_yield_angles, model.vbd.cosserat_angular_stiffness]
    states = [initial] + [model.state() for _ in range(7)]
    for state in states:
        state.body_f = initial.body_f
    tape = wp.Tape()
    with tape:
        for index in range(7):
            solver.step(states[index], states[index + 1], None, None, 0.015)
        wp.launch(_loss, 1, inputs=list(state_arrays(states[3])), outputs=[first], device=device)
        wp.launch(_loss, 1, inputs=list(state_arrays(states[7])), outputs=[second], device=device)
        wp.launch(_sum_losses, 1, inputs=[first, second], outputs=[total], device=device)
    tape.backward(total)
    gradients = [a.grad.numpy().copy() for a in parameters]
    expected = total.numpy().copy()
    tape.zero()
    middle, final = model.state(), model.state()
    middle.body_f = initial.body_f
    tape = wp.Tape()
    solver.rollout(initial, middle, steps=3, dt=0.015, checkpoint_interval=2, tape=tape)
    with tape:
        wp.launch(_loss, 1, inputs=list(state_arrays(middle)), outputs=[first], device=device)
    solver.rollout(middle, final, steps=4, dt=0.015, checkpoint_interval=3, tape=tape)
    with tape:
        wp.launch(_loss, 1, inputs=list(state_arrays(final)), outputs=[second], device=device)
        wp.launch(_sum_losses, 1, inputs=[first, second], outputs=[total], device=device)
    tape.backward(total)
    np.testing.assert_allclose(total.numpy(), expected, atol=1e-6)
    for array, gradient in zip(parameters, gradients, strict=True):
        np.testing.assert_allclose(array.grad.numpy(), gradient, rtol=3e-4, atol=3e-5)


def test_world_isolation_and_reset(test, device):
    """Keep batched-world gradients isolated and reset only selected material histories."""
    scene = _builder(attributes={"yield_angles": wp.vec3(0.07, 0.1, 0), "hardening": wp.vec3(0.2)})
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    builder.add_world(scene)
    builder.add_world(scene)
    builder.add_builder(scene)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True)
    initial = _initial(model)
    initial.vbd.cosserat_plastic.fill_(wp.vec3(0.01))
    initial.vbd.cosserat_measure.fill_(0.03)
    initial.vbd.cosserat_measure_axes.fill_(wp.vec3(0.02))
    # One inactive material and one fixed kinematic body exercise pass-through.
    model.joint_enabled.assign([True, False, True])
    model.body_flags.assign(
        [int(newton.BodyFlags.DYNAMIC), int(newton.BodyFlags.DYNAMIC), int(newton.BodyFlags.KINEMATIC)]
    )
    final = model.state()
    tape = wp.Tape()
    solver.rollout(initial, final, steps=5, dt=0.015, checkpoint_interval=2, tape=tape)
    seed = np.zeros((3, 7), dtype=np.float32)
    seed[0, 3] = 1
    tape.backward(grads={final.body_q: wp.array(seed, dtype=wp.transform, device=device)})
    test.assertGreater(float(np.linalg.norm(initial.body_q.grad.numpy()[0])), 0.1)
    np.testing.assert_array_equal(initial.body_q.grad.numpy()[1:], 0)
    np.testing.assert_array_equal(model.vbd.cosserat_yield_angles.grad.numpy()[1:], 0)
    np.testing.assert_array_equal(final.vbd.cosserat_plastic.numpy()[1], initial.vbd.cosserat_plastic.numpy()[1])
    np.testing.assert_allclose(final.body_q.numpy()[2], initial.body_q.numpy()[2], atol=1e-7)
    history = [a.numpy().copy() for a in state_arrays(final)[2:]]
    mask = wp.array([False, True, False], dtype=bool, device=device)
    solver.reset(final, world_mask=mask, flags=0)
    for array, before in zip(state_arrays(final)[2:], history, strict=True):
        expected = before.copy()
        expected[1] = 0
        np.testing.assert_array_equal(array.numpy(), expected)


class TestRodCosseratGradients(unittest.TestCase):
    pass


for _test in (
    test_local_solve_gradient,
    test_cached_color_adjoint,
    test_forward_parity,
    test_rollout_gradients,
    test_checkpoint_gradients,
    test_identity_rotation,
    test_array_access_and_scope,
    test_checkpoint_composition,
    test_world_isolation_and_reset,
):
    add_function_test(TestRodCosseratGradients, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
