# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check finite bending, continuous torsion, plastic return and replay across pi."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rigid_vbd_kernels import compute_cosserat_kappa_and_jacobian
from cable_sim.solvers.vbd.rod_differentiable import _snapshot, state_arrays
from cable_sim.tests.test_rod_cosserat import _builder, _evaluate
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _scene(device, backend, *, plastic=False):
    builder = _builder(
        kinematic=True,
        attributes={
            "angular_stiffness": wp.vec3(2, 3, 4),
            "angular_damping": wp.vec3(0),
            "yield_angles": wp.vec3(0.08, 0.13, 0.11) if plastic else wp.vec3(0),
            "hardening": wp.vec3(0.03, 0.05, 0.02),
        },
    )
    builder.color()
    model = builder.finalize(device=device, requires_grad=backend == "differentiable")
    solver = SolverVBD(
        model,
        iterations=2,
        rigid_compliant_alm=True,
        cosserat_contact_mode="newton" if backend == "newton" else "auto",
        cosserat_plasticity="bend-twist" if plastic else "off",
    )
    return model, solver


def _history(solver, state, name):
    if solver._cosserat_differentiable is not None or solver._cosserat_native is not None:
        return getattr(state.vbd, f"cosserat_{name}")
    return getattr(solver._cosserat, name)


def _advance(model, solver, state, axis, angle, *, sign=1):
    pose = state.body_q.numpy()
    pose[0, 3:] = sign * np.asarray(wp.quat_from_axis_angle(wp.vec3(axis), float(angle)))
    state.body_q.assign(pose)
    output = model.state()
    solver.step(state, output, None, None, 0.01)
    return output


def _torque(model, solver, state):
    material = solver._cosserat
    if solver._cosserat_differentiable is not None:
        material = solver._cosserat_differentiable.material(state, requires_grad=False)
    force = wp.empty(2, dtype=wp.vec3, device=model.device)
    blocks = wp.empty(3, dtype=wp.mat33, device=model.device)
    wp.launch(
        _evaluate,
        1,
        inputs=[
            state.body_q,
            state.body_q,
            model.body_q,
            model.body_com,
            model.joint_enabled,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            material,
        ],
        outputs=[force, blocks],
        device=model.device,
    )
    test_values = force.numpy(), blocks.numpy()
    if not all(np.isfinite(value).all() for value in test_values):
        raise AssertionError("Nonfinite force or local matrix at the rotation branch.")
    return test_values[0][1]


def test_elastic_pi_crossing(test, device):
    """Keep elastic restoring moments continuous across pi in both rotation directions."""
    for backend in ("native", "differentiable", "newton"):
        for component in range(3):
            axis = np.eye(3)[component]
            for direction in (-1, 1):
                model, solver = _scene(device, backend)
                state = model.state()
                degrees = (
                    [150, 170, 179, 180, 181, 190, 210, 190, 181, 180, 179, 150]
                    if component == 2
                    else [30, 60, 90, 120, 150, 120, 90, 60, 30]
                )
                angles = direction * np.deg2rad(degrees)
                for index, angle in enumerate(angles):
                    state = _advance(model, solver, state, axis, angle, sign=(-1) ** index)
                    expected = -(component + 2) * angle * axis
                    np.testing.assert_allclose(_torque(model, solver, state), expected, atol=3e-5, rtol=2e-6)


def test_plastic_pi_crossing(test, device):
    """Preserve directional plastic strain and hardening when total rotation crosses pi."""
    for backend in ("native", "differentiable", "newton"):
        for component in range(3):
            axis = np.eye(3)[component]
            for direction in (-1, 1):
                model, solver = _scene(device, backend, plastic=True)
                state = model.state()
                threshold = (0.08, 0.13, 0.11)[component]
                hardening = (0.03, 0.05, 0.02)[component]
                degrees = [150, 170, 179, 180, 181, 190, 210] if component == 2 else [30, 60, 90, 120, 150]
                for index, angle in enumerate(direction * np.deg2rad(degrees)):
                    state = _advance(model, solver, state, axis, angle, sign=(-1) ** index)
                    magnitude = (abs(angle) - threshold) / (1 + hardening)
                    expected = direction * magnitude * axis
                    np.testing.assert_allclose(_history(solver, state, "plastic").numpy()[0], expected, atol=3e-6)
                    np.testing.assert_allclose(_history(solver, state, "measure").numpy()[0], magnitude, atol=3e-6)
                    np.testing.assert_allclose(
                        _history(solver, state, "measure_axes").numpy()[0], magnitude * axis, atol=3e-6
                    )
                    np.testing.assert_allclose(
                        _torque(model, solver, state), -(component + 2) * (angle * axis - expected), atol=3e-5
                    )


def test_dynamic_pi_crossing(test, device):
    """Release a twisting body through half and full turns with the same elastic torque."""
    for backend in ("native", "differentiable", "newton"):
        for start in (179, 359, 719):
            for direction in (-1, 1):
                model, solver = _scene(device, backend)
                state = model.state()
                for angle in np.deg2rad([*range(0, start, 60), start]):
                    state = _advance(model, solver, state, [0, 0, 1], direction * angle)
                model.body_flags.fill_(int(newton.BodyFlags.DYNAMIC))
                solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
                state.body_qd.assign([[0, 0, 0, 0, 0, direction * 5]])
                output = model.state()
                solver.step(state, output, None, None, 0.01)
                rotation = float(_history(solver, output, "rotation").numpy()[0, 2])
                test.assertGreater(direction * rotation, np.deg2rad(start + 1))
                expected = direction * (np.deg2rad(start) + 0.05) / (1 + 4 * 0.01**2)
                test.assertAlmostEqual(rotation, expected, delta=0.0001)
                test.assertLess(direction * float(_torque(model, solver, output)[2]), 0)
                np.testing.assert_array_equal(_history(solver, output, "plastic").numpy(), 0)


@wp.kernel
def _energy(
    perturbation: wp.array[float],
    angle: float,
    axis: wp.vec3,
    direction: wp.vec3,
    reference: wp.vec3,
    result: wp.array[float],
    moment: wp.array[wp.vec3],
):
    orientation = wp.quat_from_axis_angle(direction, perturbation[0]) * wp.quat_from_axis_angle(axis, angle)
    rotation, jacobian, _valid = compute_cosserat_kappa_and_jacobian(
        wp.quat_identity(), orientation, wp.quat_identity(), wp.quat_identity(), reference
    )
    elastic = rotation - wp.vec3(0.2, -0.1, 0.3)
    weighted = wp.cw_mul(wp.vec3(2, 3, 4), elastic)
    result[0] = 0.5 * wp.dot(elastic, weighted)
    moment[0] = jacobian * weighted


def test_pi_chart_gradients(test, device):
    """Match anisotropic energy derivatives and moment Jacobians on both sides of pi."""
    axis = np.array([0.6, -0.3, 0.74])
    axis /= np.linalg.norm(axis)
    reference = wp.vec3(axis * np.deg2rad(170))
    for angle in np.deg2rad([179, 180, 181]):
        for direction in np.eye(3):
            delta = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            moment = wp.empty(1, dtype=wp.vec3, device=device)
            with wp.Tape() as tape:
                wp.launch(
                    _energy,
                    1,
                    inputs=[delta, float(angle), wp.vec3(axis), wp.vec3(direction), reference],
                    outputs=[loss, moment],
                    device=device,
                )
            tape.backward(loss)
            derivative = float(delta.grad.numpy()[0])
            test.assertTrue(np.isfinite(derivative))
            test.assertAlmostEqual(derivative, float(moment.numpy()[0] @ direction), delta=3e-5)
            values = []
            for sign in (-1, 1):
                delta.fill_(sign * 0.001)
                wp.launch(
                    _energy,
                    1,
                    inputs=[delta, float(angle), wp.vec3(axis), wp.vec3(direction), reference],
                    outputs=[loss, moment],
                    device=device,
                )
                values.append(float(loss.numpy()[0]))
            test.assertAlmostEqual(derivative, (values[1] - values[0]) / 0.002, delta=0.005)


@wp.kernel
def _angle_targets(angles: wp.array[float], targets: wp.array2d[wp.transform]):
    i = wp.tid()
    targets[i, 0] = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), angles[i]))


@wp.kernel
def _history_loss(
    plastic: wp.array[wp.vec3], measure: wp.array[float], rotation: wp.array[wp.vec3], loss: wp.array[float]
):
    loss[0] = plastic[0][2] + 0.3 * measure[0] + 0.2 * rotation[0][2]


def _checkpoint_gradients(test, device, degrees):
    """Replay complete rotation history and match control adjoints through pi crossings."""
    model, solver = _scene(device, "differentiable", plastic=True)
    initial = model.state()
    # Keep the final unloading away from yield activation; finite differences
    # should probe rotation continuation rather than straddle a yield switch.
    angles = wp.array(np.deg2rad(degrees), dtype=float, device=device, requires_grad=True)
    expected = None
    for interval in (None, 1, 3, 8):
        targets = wp.empty((angles.size, 1), dtype=wp.transform, device=device, requires_grad=True)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_angle_targets, angles.size, inputs=[angles], outputs=[targets], device=device)
        if interval is None:
            current = initial
            with tape:
                for index in range(angles.size):
                    output = model.state()
                    solver.step(current, output, None, None, 0.01, kinematic_targets=targets[index])
                    current = output
        else:
            current = model.state()
            solver.rollout(
                initial,
                current,
                steps=angles.size,
                dt=0.01,
                checkpoint_interval=interval,
                kinematic_targets=targets,
                tape=tape,
            )
        with tape:
            wp.launch(
                _history_loss,
                1,
                inputs=[current.vbd.cosserat_plastic, current.vbd.cosserat_measure, current.vbd.cosserat_rotation],
                outputs=[loss],
                device=device,
            )
        tape.backward(loss)
        values = [a.numpy().copy() for a in state_arrays(current)]
        gradient = angles.grad.numpy().copy()
        test.assertTrue(np.isfinite(gradient).all())
        test.assertGreater(np.linalg.norm(gradient), 0.1)
        if expected is None:
            expected = values, gradient
        else:
            for actual, reference in zip(values, expected[0], strict=True):
                np.testing.assert_allclose(actual, reference, atol=2e-6)
            np.testing.assert_allclose(gradient, expected[1], atol=3e-6)
        np.testing.assert_array_equal(initial.vbd.cosserat_rotation.numpy(), 0)
        np.testing.assert_allclose(current.vbd.cosserat_rotation.numpy()[0], [0, 0, np.deg2rad(degrees[-1])], atol=3e-6)
        copied = _snapshot(current, requires_grad=True)
        np.testing.assert_array_equal(copied.vbd.cosserat_rotation.numpy(), current.vbd.cosserat_rotation.numpy())
        tape.zero()

    base = angles.numpy().copy()
    direction = np.random.default_rng(73).normal(size=angles.size)
    direction /= np.linalg.norm(direction)
    values = []
    for sign in (-1, 1):
        angles.assign(base + sign * 0.002 * direction)
        targets = wp.empty((angles.size, 1), dtype=wp.transform, device=device)
        wp.launch(_angle_targets, angles.size, inputs=[angles], outputs=[targets], device=device)
        current = model.state()
        solver.rollout(initial, current, steps=angles.size, dt=0.01, kinematic_targets=targets)
        loss = wp.zeros(1, dtype=float, device=device)
        wp.launch(
            _history_loss,
            1,
            inputs=[current.vbd.cosserat_plastic, current.vbd.cosserat_measure, current.vbd.cosserat_rotation],
            outputs=[loss],
            device=device,
        )
        values.append(float(loss.numpy()[0]))
    test.assertAlmostEqual(float(expected[1] @ direction), (values[1] - values[0]) / 0.004, delta=0.001)


def test_pi_checkpoint_gradients(test, device):
    """Replay state and control adjoints through a torsional half-turn and unloading."""
    _checkpoint_gradients(test, device, [150, 170, 179, 180, 181, 190, 180, 168])


def test_rotation_world_reset(test, device):
    """Clear only selected worlds' rotation branches while preserving other trajectories."""
    scene = _builder(kinematic=True)
    for backend in ("native", "differentiable", "newton"):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        builder.add_world(scene)
        builder.add_world(scene)
        builder.add_builder(scene)
        builder.color()
        model = builder.finalize(device=device, requires_grad=backend == "differentiable")
        solver = SolverVBD(
            model,
            rigid_compliant_alm=True,
            cosserat_plasticity="off",
            cosserat_contact_mode="newton" if backend == "newton" else "auto",
        )
        state = model.state()
        for angle in np.deg2rad([150, 179, 181]):
            poses = state.body_q.numpy()
            poses[:, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle)))
            state.body_q.assign(poses)
            output = model.state()
            solver.step(state, output, None, None, 0.01)
            state = output
        solver.reset(state, wp.array([True, False, False], dtype=bool, device=device), flags=0)
        np.testing.assert_allclose(
            _history(solver, state, "rotation").numpy()[:, 2], np.deg2rad([0, 181, 181]), atol=1e-6
        )


def test_pi_captured_native(test, device):
    """Preserve accepted rotation and plastic history through repeated native graph launches."""
    model, solver = _scene(device, "newton", plastic=True)
    initial = _advance(model, solver, model.state(), [0, 0, 1], np.deg2rad(179))
    eager = model.state()
    eager.assign(initial)
    output = model.state()
    targets = wp.array(
        [wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(np.deg2rad(181))))],
        dtype=wp.transform,
        device=device,
    )
    solver.step(initial, output, None, None, 0.01, kinematic_targets=targets)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, output, None, None, 0.01, kinematic_targets=targets)
    for angle in np.deg2rad([181, 190, 180, 179]):
        targets.assign([wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle)))])
        reference = model.state()
        solver.step(eager, reference, None, None, 0.01, kinematic_targets=targets)
        wp.capture_launch(capture.graph)
        solver.check_cosserat_status()
        for actual, expected in zip(state_arrays(output), state_arrays(reference), strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        np.testing.assert_allclose(output.vbd.cosserat_rotation.numpy()[0], [0, 0, angle], atol=1e-6)
        initial.assign(output)
        eager = reference


class TestRodRotationHistory(unittest.TestCase):
    pass


for function in (
    test_elastic_pi_crossing,
    test_plastic_pi_crossing,
    test_dynamic_pi_crossing,
    test_pi_chart_gradients,
    test_pi_checkpoint_gradients,
    test_rotation_world_reset,
):
    add_function_test(TestRodRotationHistory, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestRodRotationHistory, "test_pi_captured_native", test_pi_captured_native, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
