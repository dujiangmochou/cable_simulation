# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check separated bending strain and continuous multi-turn torsion."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers.vbd.rigid_vbd_kernels import compute_cosserat_kappa_and_jacobian
from cable_sim.tests.test_rod_rotation_history import _advance, _checkpoint_gradients, _history, _scene, _torque
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def test_twist_revolutions(test, device):
    """Preserve restoring torque through full turns, negative turns and unloading."""
    degrees = np.r_[np.arange(0, 1081, 30), np.arange(1050, -1081, -30), np.arange(-1050, 1, 30)]
    for backend in ("native", "differentiable", "newton"):
        model, solver = _scene(device, backend)
        state = model.state()
        for index, angle in enumerate(np.deg2rad(degrees)):
            state = _advance(model, solver, state, [0, 0, 1], angle, sign=(-1) ** index)
            np.testing.assert_allclose(_history(solver, state, "rotation").numpy()[0], [0, 0, angle], atol=2e-5)
            np.testing.assert_allclose(_torque(model, solver, state), [0, 0, -4 * angle], atol=8e-5)


def test_twist_plastic_revolutions(test, device):
    """Keep directional torsional hardening through exact identities and reverse yielding."""
    for backend in ("native", "differentiable", "newton"):
        model, solver = _scene(device, backend, plastic=True)
        state = model.state()
        plastic = 0.0
        measure = 0.0
        degrees = np.r_[np.arange(0, 1081, 30), np.arange(1050, -1081, -30)]
        for index, angle in enumerate(np.deg2rad(degrees)):
            # Independent one-dimensional elastoplastic consistency solution.
            trial = angle - plastic
            radius = 0.11 + 0.02 * measure
            increment = np.sign(trial) * max(0, abs(trial) - radius) / 1.02
            plastic += increment
            measure += abs(increment)
            state = _advance(model, solver, state, [0, 0, 1], angle, sign=(-1) ** index)
            np.testing.assert_allclose(_history(solver, state, "plastic").numpy()[0], [0, 0, plastic], atol=3e-5)
            np.testing.assert_allclose(_history(solver, state, "measure").numpy()[0], measure, atol=3e-5)
            np.testing.assert_allclose(_history(solver, state, "measure_axes").numpy()[0], [0, 0, measure], atol=3e-5)
            np.testing.assert_allclose(_torque(model, solver, state), [0, 0, -4 * (angle - plastic)], atol=1.5e-4)


@wp.kernel
def _strain_energy(
    perturbation: wp.array[float],
    parent: wp.quat,
    orientation: wp.quat,
    direction: wp.vec3,
    reference: wp.vec3,
    result: wp.array[float],
    strains: wp.array[wp.vec3],
    moments: wp.array[wp.vec3],
):
    child = wp.quat_from_axis_angle(direction, perturbation[0]) * parent * orientation
    strain, jacobian, _valid = compute_cosserat_kappa_and_jacobian(
        parent, child, wp.quat_identity(), wp.quat_identity(), reference
    )
    weighted = wp.cw_mul(wp.vec3(2, 3, 4), strain)
    result[0] = 0.5 * wp.dot(strain, weighted)
    strains[0] = strain
    moments[0] = jacobian * weighted


def test_bent_twist_gradients(test, device):
    """Match three tangent derivatives at full twist turns with mixed anisotropic bending."""
    bend = np.array([0.4, -0.7, 0.0])
    swing = wp.quat_from_axis_angle(wp.vec3(bend / np.linalg.norm(bend)), float(np.linalg.norm(bend)))
    parent = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 0.3, 0.4)), 0.8)
    for angle in np.deg2rad([179, 180, 181, 359, 360, 361, 719, 720, 721]):
        orientation = swing * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle))
        reference = wp.vec3(bend[0], bend[1], float(angle - 0.1))
        for direction in np.eye(3):
            delta = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            result = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            strains = wp.empty(1, dtype=wp.vec3, device=device)
            moments = wp.empty(1, dtype=wp.vec3, device=device)
            inputs = [delta, parent, orientation, wp.vec3(direction), reference]
            with wp.Tape() as tape:
                wp.launch(_strain_energy, 1, inputs=inputs, outputs=[result, strains, moments], device=device)
            tape.backward(result)
            np.testing.assert_allclose(strains.numpy()[0], [bend[0], bend[1], angle], atol=3e-6)
            derivative = float(delta.grad.numpy()[0])
            test.assertTrue(np.isfinite(derivative))
            test.assertAlmostEqual(derivative, float(moments.numpy()[0] @ direction), delta=1e-4)
            values = []
            for sign in (-1, 1):
                delta.fill_(sign * 0.003)
                wp.launch(_strain_energy, 1, inputs=inputs, outputs=[result, strains, moments], device=device)
                values.append(float(result.numpy()[0]))
            np.testing.assert_allclose(derivative, (values[1] - values[0]) / 0.006, atol=0.035, rtol=0.002)


def _advance_bent(model, solver, state, bend, twist):
    norm = float(np.linalg.norm(bend))
    swing = wp.quat_identity() if norm == 0 else wp.quat_from_axis_angle(wp.vec3(bend / norm), norm)
    pose = state.body_q.numpy()
    pose[0, 3:] = np.asarray(swing * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(twist)))
    state.body_q.assign(pose)
    output = model.state()
    solver.step(state, output, None, None, 0.01)
    return output


def test_elastic_path_independence(test, device):
    """Return identical elastic strain and torque for different paths with identical winding."""
    for backend in ("native", "differentiable", "newton"):
        results = []
        for route in (0, 1):
            model, solver = _scene(device, backend)
            state = model.state()
            for index, twist in enumerate(np.linspace(0, 4 * np.pi, 25)):
                t = index / 24
                bend = np.array([0.37 * t, -0.22 * t, 0.0])
                if route:
                    bend += np.array([0.8 * np.sin(np.pi * t), 0.4 * np.sin(2 * np.pi * t), 0.0])
                state = _advance_bent(model, solver, state, bend, twist)
            results.append((_history(solver, state, "rotation").numpy(), _torque(model, solver, state)))
            np.testing.assert_allclose(results[-1][0][0], [0.37, -0.22, 4 * np.pi], atol=3e-6)
            # Unload along another mixed-axis route, without activating plasticity.
            for t in np.linspace(1, 0, 25):
                state = _advance_bent(model, solver, state, np.array([0.37 * t, -0.22 * t, 0]), 4 * np.pi * t)
            np.testing.assert_allclose(_torque(model, solver, state), 0, atol=3e-6)
            np.testing.assert_array_equal(_history(solver, state, "plastic").numpy(), 0)
            np.testing.assert_array_equal(_history(solver, state, "measure").numpy(), 0)
        for a, b in zip(*results, strict=True):
            np.testing.assert_allclose(a, b, atol=5e-6)


def test_bending_chart_rejection(test, device):
    """Reject antiparallel bending and unsampled branch crossings without poisoning later steps."""
    for backend in ("native", "differentiable", "newton"):
        for component in (0, 1):
            for direction in (-1, 1):
                model, solver = _scene(device, backend)
                axis = np.eye(3)[component]
                state = _advance(model, solver, model.state(), axis, direction * np.deg2rad(170))
                before = _history(solver, state, "rotation").numpy().copy()
                for degrees in (180, 190):
                    with test.assertRaisesRegex(ValueError, "antiparallel"):
                        _advance(model, solver, state, axis, direction * np.deg2rad(degrees))
                    np.testing.assert_array_equal(_history(solver, state, "rotation").numpy(), before)
                state = _advance(model, solver, state, axis, direction * np.deg2rad(160))
                np.testing.assert_allclose(
                    _torque(model, solver, state), -(component + 2) * direction * np.deg2rad(160) * axis, atol=4e-5
                )
                model.joint_enabled.fill_(False)
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                state = _advance(model, solver, state, axis, np.pi)
                np.testing.assert_array_equal(_torque(model, solver, state), 0)


def test_full_turn_checkpoint_gradients(test, device):
    """Match unrolled gradients and checkpoint replay through two full turns and unloading."""
    _checkpoint_gradients(
        test, device, [150, 210, 270, 330, 359, 360, 361, 420, 480, 540, 600, 660, 719, 720, 721, 750, 728]
    )


@wp.kernel
def _rest_objectivity(
    common: wp.array[wp.quat],
    orientation: wp.quat,
    reference: wp.vec3,
    strains: wp.array[wp.vec3],
    moments: wp.array[wp.vec3],
):
    i = wp.tid()
    rest_parent = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, -0.3, 0.4)), 0.7)
    relative_rest = wp.quat_from_axis_angle(wp.normalize(wp.vec3(-0.1, 0.5, 0.2)), 0.9)
    parent = common[i] * rest_parent
    strain, jacobian, _valid = compute_cosserat_kappa_and_jacobian(
        parent,
        parent * orientation * relative_rest,
        rest_parent,
        rest_parent * relative_rest,
        reference,
    )
    strains[i] = strain
    moments[i] = jacobian * wp.cw_mul(wp.vec3(2, 3, 4), strain)


def test_rigid_rotation_objectivity(test, device):
    """Preserve strain and rotate moments under common rigid motion with nontrivial rest frames."""
    quaternions = [wp.quat_identity()]
    for axis in np.eye(3):
        quaternions.extend(
            wp.quat_from_axis_angle(wp.vec3(axis), float(a)) for a in np.deg2rad([179, 180, 181, 360, 720])
        )
    common = wp.array(quaternions, dtype=wp.quat, device=device)
    strains = wp.empty(len(quaternions), dtype=wp.vec3, device=device)
    moments = wp.empty_like(strains)
    for deformed in (False, True):
        bend = np.array([0.4, -0.7, 0.0]) if deformed else np.zeros(3)
        twist = 4 * np.pi if deformed else 0.0
        swing = (
            wp.quat_identity()
            if not deformed
            else wp.quat_from_axis_angle(wp.vec3(bend / np.linalg.norm(bend)), float(np.linalg.norm(bend)))
        )
        orientation = swing * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(twist))
        expected = np.array([bend[0], bend[1], twist])
        wp.launch(
            _rest_objectivity,
            len(quaternions),
            inputs=[common, orientation, wp.vec3(expected)],
            outputs=[strains, moments],
            device=device,
        )
        np.testing.assert_allclose(strains.numpy(), np.tile(expected, (len(quaternions), 1)), atol=3e-6)
        values = moments.numpy()
        for index, q in enumerate(quaternions):
            np.testing.assert_allclose(values[index], wp.quat_rotate(q, wp.vec3(values[0])), atol=2e-5)
        if not deformed:
            np.testing.assert_allclose(values, 0, atol=2e-6)


def test_captured_chart_error(test, device):
    """Latch an invalid intermediate bend even when a later captured step is valid."""
    model, solver = _scene(device, "newton")
    initial = _advance(model, solver, model.state(), [1, 0, 0], np.deg2rad(170))
    middle, output = model.state(), model.state()

    def target(degrees):
        return wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), float(np.deg2rad(degrees))))

    first = wp.array([target(150)], dtype=wp.transform, device=device)
    second = wp.array([target(160)], dtype=wp.transform, device=device)
    solver.step(initial, middle, None, None, 0.01, kinematic_targets=first)
    solver.step(middle, output, None, None, 0.01, kinematic_targets=second)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, middle, None, None, 0.01, kinematic_targets=first)
        solver.step(middle, output, None, None, 0.01, kinematic_targets=second)
    first.assign([target(180)])
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(ValueError, "antiparallel"):
        solver.check_cosserat_status()
    solver.check_cosserat_status()
    first.assign([target(150)])
    wp.capture_launch(capture.graph)
    solver.check_cosserat_status()
    np.testing.assert_allclose(output.vbd.cosserat_rotation.numpy()[0], [np.deg2rad(160), 0, 0], atol=2e-6)


class TestRodBendTwist(unittest.TestCase):
    pass


for function in (
    test_twist_revolutions,
    test_twist_plastic_revolutions,
    test_bent_twist_gradients,
    test_elastic_path_independence,
    test_bending_chart_rejection,
    test_full_turn_checkpoint_gradients,
    test_rigid_rotation_objectivity,
):
    add_function_test(TestRodBendTwist, function.__name__, function, devices=get_test_devices())

add_function_test(
    TestRodBendTwist, "test_captured_chart_error", test_captured_chart_error, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
