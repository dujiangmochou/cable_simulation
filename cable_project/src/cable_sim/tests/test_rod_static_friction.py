# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify Coulomb sticking, sliding, contact memory and differentiable replay."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_contact import (
    FrictionHistory,
    RodContacts,
    _barrier,
    _friction_limit_slope,
    _friction_projection,
    _pair_geometry,
    _pose,
)
from cable_sim.solvers.vbd.rod_differentiable import _snapshot, state_arrays
from cable_sim.tests.test_rod_contact_gradients import _objective, _wrenches
from cable_sim.tests.test_rod_contact_gradients import _scene as contact_scene
from cable_sim.tests.test_rod_gripper_gradients import _run as moving_run
from cable_sim.tests.test_rod_gripper_gradients import _scene as moving_scene
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _scene(device, *, static=True, worlds=1, iterations=8, requires_grad=True, anchor_memory=True):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=100, kd=0.0, mu=0.6, gap=0.004)
    pose = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    rod = builder.add_link(xform=pose, mass=0.02, inertia=wp.diag(wp.vec3(1e-5)))
    builder.add_shape_capsule(rod, radius=0.008, half_height=0.015, cfg=cfg)
    joint = builder.add_joint_rod(
        -1,
        rod,
        parent_xform=pose,
        stretch_stiffness=0,
        shear_stiffness=0,
        bend_stiffness=0,
        twist_stiffness=0,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    builder.add_articulation([joint])
    for sign in (-1, 1):
        finger = builder.add_link(xform=wp.transform(wp.vec3(0, sign * 0.018, 0)), is_kinematic=True)
        builder.add_shape_capsule(finger, radius=0.008, half_height=0.2, cfg=cfg)
    if worlds > 1:
        template = builder
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for _ in range(worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=device, requires_grad=requires_grad)
    solver = SolverVBD(
        model,
        iterations=iterations,
        cosserat_self_contact=True,
        cosserat_static_friction=static,
        cosserat_friction_anchor_memory=anchor_memory,
        rigid_compliant_alm=True,
        friction_epsilon=0.03,
    )
    initial = model.state()
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    forces[::3, 2] = 0.1
    initial.body_f.assign(forces)
    return model, solver, initial


def _run(model, solver, initial, *, steps=4, dt=0.005, tape=None, checkpoint=None):
    if checkpoint is not None:
        final = model.state()
        solver.rollout(initial, final, steps=steps, dt=dt, checkpoint_interval=checkpoint, tape=tape)
        return final
    current = initial
    for _ in range(steps):
        output = model.state()
        current.body_f = initial.body_f
        solver.step(current, output, None, None, dt)
        current = output
    return current


def test_hold_and_slide(test, device):
    """Hold a sub-threshold load without sustained creep and slide above the Coulomb limit."""
    positions = []
    for static in (False, True):
        model, solver, initial = _scene(device, static=static, requires_grad=False)
        middle = _run(model, solver, initial, steps=32)
        middle.body_f = initial.body_f
        final = _run(model, solver, middle, steps=64)
        drift = float(final.body_q.numpy()[0, 2] - middle.body_q.numpy()[0, 2])
        positions.append(drift)
        if static:
            test.assertLess(abs(drift), 2e-7)
            test.assertLess(abs(float(final.body_qd.numpy()[0, 2])), 2e-5)
            test.assertGreater(np.linalg.norm(final.vbd.cosserat_friction_multiplier.numpy()), 0.01)
    test.assertGreater(positions[0], 5e-5)
    model, solver, initial = _scene(device, requires_grad=False)
    forces = initial.body_f.numpy().copy()
    forces[0, 2] = 8.0
    initial.body_f.assign(forces)
    final = _run(model, solver, initial, steps=10, dt=0.002)
    test.assertGreater(float(final.body_q.numpy()[0, 2]), 0.005)


def test_static_gradients(test, device):
    """Match sticking and sliding gradients with finite differences and checkpoint replay."""
    for load in (0.1, 8.0):
        model, solver, initial = _scene(device, iterations=5)
        forces = initial.body_f.numpy().copy()
        forces[0, 2] = load
        initial.body_f.assign(forces)
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            final = _run(model, solver, initial, dt=0.002)
            wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        expected = [array.grad.numpy().copy() for array in (initial.body_f, model.shape_material_mu)]
        for array, index, eps in ((initial.body_f, (0, 2), 0.01), (model.shape_material_mu, 0, 0.002)):
            base = array.numpy().copy()
            ad = float(array.grad.numpy()[index])
            values = []
            for sign in (1, -1):
                altered = base.copy()
                altered[index] += sign * eps
                array.assign(altered)
                result = _run(model, solver, initial, dt=0.002)
                wp.launch(_objective, 1, inputs=[result.body_q, result.body_qd], outputs=[loss], device=device)
                values.append(float(loss.numpy()[0]))
            array.assign(base)
            fd = (values[0] - values[1]) / (2 * eps)
            test.assertAlmostEqual(ad, fd, delta=max(5e-5, abs(fd) * 0.04), msg=f"load {load}: AD {ad}, FD {fd}")
        tape.zero()
        for interval in (1, 3, 8):
            replay = wp.Tape()
            result = _run(model, solver, initial, dt=0.002, checkpoint=interval, tape=replay)
            with replay:
                wp.launch(_objective, 1, inputs=[result.body_q, result.body_qd], outputs=[loss], device=device)
            replay.backward(loss)
            for array, value in zip((initial.body_f, model.shape_material_mu), expected, strict=True):
                np.testing.assert_allclose(array.grad.numpy(), value, rtol=5e-4, atol=2e-6)
            for actual, reference in zip(state_arrays(result), state_arrays(final), strict=True):
                np.testing.assert_allclose(actual.numpy(), reference.numpy(), rtol=1e-5, atol=1e-7)
            replay.zero()


@wp.kernel
def _velocity_objective(poses: wp.array[wp.transform], loss: wp.array[wp.float64]):
    loss[0] = wp.float64(poses[0][2])


def test_velocity_friction_rollout(test, device):
    """Retain static support and differentiate a long velocity-level friction rollout."""
    model, solver, initial = _scene(device, anchor_memory=False)
    loss = wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
    tape = wp.Tape()
    final = _run(model, solver, initial, steps=96, checkpoint=8, tape=tape)
    with tape:
        wp.launch(_velocity_objective, 1, inputs=[final.body_q], outputs=[loss], device=device)
    tape.backward(loss)
    ad = float(initial.body_f.grad.numpy()[0, 2])
    test.assertGreater(abs(ad), 1e-6)
    test.assertLess(abs(float(final.body_qd.numpy()[0, 2])), 2e-5)
    tape.zero()
    forces = initial.body_f.numpy().copy()
    # Smaller load perturbations produce displacements of only tens of nm;
    # use two resolvable perturbations, both within the sticking region.
    for epsilon in (0.03, 0.01):
        values = []
        for sign in (1, -1):
            perturbed = forces.copy()
            perturbed[0, 2] += sign * epsilon
            initial.body_f.assign(perturbed)
            result = _run(model, solver, initial, steps=96)
            values.append(float(result.body_q.numpy()[0, 2]))
        initial.body_f.assign(forces)
        fd = (values[0] - values[1]) / (2 * epsilon)
        test.assertAlmostEqual(ad, fd, delta=max(2e-7, abs(fd) * 0.03))
    final.body_f = initial.body_f
    held = _run(model, solver, final, steps=64)
    test.assertLess(abs(float(held.body_q.numpy()[0, 2] - final.body_q.numpy()[0, 2])), 2e-7)


def _check_moving_tool(test, device, kind):
    model, _, initial, targets = moving_scene(device, kind=kind)
    solver = SolverVBD(
        model, iterations=6, cosserat_self_contact=True, cosserat_static_friction=True, rigid_compliant_alm=True
    )
    tape = wp.Tape()
    result = moving_run(model, solver, initial, targets, tape=tape)
    loss = wp.zeros(1, device=device, requires_grad=True)
    with tape:
        wp.launch(_objective, 1, inputs=[result.body_q, result.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    expected = targets.grad.numpy().copy()
    test.assertGreater(np.linalg.norm(expected[:, 1]), 1e-5)
    base = targets.numpy().copy()
    direction = np.zeros_like(base)
    direction[:, 1, 2] = [0.2, 0.6, 1.0]
    ad = float(np.sum(expected * direction))
    values = []
    for sign in (1, -1):
        targets.assign(base + sign * 2e-5 * direction)
        output = moving_run(model, solver, initial, targets)
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
        values.append(float(loss.numpy()[0]))
    targets.assign(base)
    fd = (values[0] - values[1]) / 4e-5
    test.assertAlmostEqual(ad, fd, delta=max(0.002, abs(fd) * 0.04))
    tape.zero()
    replay = wp.Tape()
    output = moving_run(model, solver, initial, targets, checkpoint=2, tape=replay)
    with replay:
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    replay.backward(loss)
    np.testing.assert_allclose(targets.grad.numpy(), expected, rtol=5e-4, atol=2e-6)


def test_static_moving_tools(test, device):
    """Differentiate material anchors on moving capsule and analytic SDF tools."""
    for kind in ("capsule", "box", "plane"):
        _check_moving_tool(test, device, kind)


def test_static_moving_mesh(test, device):
    """Differentiate a rigid mesh SDF gripper with sticking history."""
    _check_moving_tool(test, device, "mesh")


def test_history_release_and_reset(test, device):
    """Discard released contact memory and reset only the selected world's anchors."""
    model, solver, initial = _scene(device, worlds=2)
    warm = _run(model, solver, initial, steps=3)
    saved = warm.vbd.cosserat_friction_multiplier.numpy().copy()
    test.assertGreater(np.linalg.norm(saved), 0.01)
    row_size = saved.shape[0] // 2
    solver.reset(warm, world_mask=wp.array([True, False, False], dtype=bool, device=device), flags=0)
    np.testing.assert_array_equal(warm.vbd.cosserat_friction_multiplier.numpy()[:row_size], 0)
    np.testing.assert_array_equal(warm.vbd.cosserat_friction_multiplier.numpy()[row_size:], saved[row_size:])
    copied = model.state()
    solver.reset(copied, flags=0)
    copied.assign(warm)
    for actual, expected in zip(state_arrays(copied), state_arrays(warm), strict=True):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    np.testing.assert_array_equal(
        copied.vbd.cosserat_friction_partners.numpy(), warm.vbd.cosserat_friction_partners.numpy()
    )
    # Move the fingers clear, retaining the second world's warm memory to test release.
    target = warm.body_q.numpy().copy()
    target[1::3, 1], target[2::3, 1] = -0.1, 0.1
    released = model.state()
    solver.step(
        warm, released, None, None, 0.005, kinematic_targets=wp.array(target, dtype=wp.transform, device=device)
    )
    np.testing.assert_array_equal(released.vbd.cosserat_friction_multiplier.numpy(), 0)
    np.testing.assert_array_equal(released.vbd.cosserat_friction_normal.numpy(), 0)
    # Re-contact must agree with a cold copy of the same released configuration.
    cold = model.state()
    solver.reset(cold, flags=0)
    cold.assign(released)
    solver.reset(cold, flags=0)
    target[1::3, 1], target[2::3, 1] = -0.018, 0.018
    targets = wp.array(target, dtype=wp.transform, device=device)
    outputs = [model.state(), model.state()]
    for source, output in zip((released, cold), outputs, strict=True):
        solver.step(source, output, None, None, 0.005, kinematic_targets=targets)
    for actual, expected in zip(state_arrays(outputs[0]), state_arrays(outputs[1]), strict=True):
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-5, atol=1e-7)


def test_sparse_history_adjoint(test, device):
    """Exact zero-seed pruning retains warm-history, geometry and material gradients."""
    model, solver, initial = _scene(device, iterations=4)
    friction = solver._cosserat_differentiable.friction
    warm = _snapshot(_run(model, solver, initial, steps=2), requires_grad=True)
    warm.body_f = initial.body_f
    parameters = [*state_arrays(warm), warm.body_f, *friction.contact.gradient_arrays()]
    parameters = [array for array in parameters if array.requires_grad]
    rng = np.random.default_rng(234)
    for scale in (0.001, 1e-20):
        reference = None
        seeds = None
        for sparse in (False, True):
            friction._sparse_adjoint = sparse
            with wp.Tape() as tape:
                final = _run(model, solver, warm, steps=3)
            final_arrays = state_arrays(final)
            if seeds is None:
                seeds = []
                for array in final_arrays:
                    seed = (scale * rng.normal(size=array.numpy().shape)).astype(np.float32)
                    seed[1::2] = 0
                    seeds.append(wp.array(seed, dtype=array.dtype, device=device))
            tape.backward(grads=dict(zip(final_arrays, seeds, strict=True)))
            values = [array.numpy().copy() for array in final_arrays]
            gradients = [array.grad.numpy().copy() for array in parameters]
            if reference is None:
                reference = values, gradients
            else:
                for actual, expected in zip(values, reference[0], strict=True):
                    np.testing.assert_array_equal(actual, expected)
                for actual, expected in zip(gradients, reference[1], strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=scale * 1e-4)
            tape.zero()


def test_history_adjoint_and_access(test, device):
    """Differentiate a warm state's anchors and preserve history through repeated replay."""
    previous = wp.config.verify_autograd_array_access
    wp.config.verify_autograd_array_access = True
    try:
        model, solver, initial = _scene(device, iterations=4)
        warm = _snapshot(_run(model, solver, initial, steps=2), requires_grad=True)
        warm.body_f = initial.body_f
        saved = [array.numpy().copy() for array in state_arrays(warm)]
        tape = wp.Tape()
        with tape:
            final = _run(model, solver, warm, steps=3)
        loss = wp.zeros(1, device=device, requires_grad=True)
        with tape:
            wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        expected = [array.grad.numpy().copy() for array in state_arrays(warm)]
        anchor_gradient = warm.vbd.cosserat_friction_anchor_a.grad.numpy().copy()
        test.assertGreater(np.linalg.norm(anchor_gradient), 1e-5)
        tape.zero()
        anchors = warm.vbd.cosserat_friction_anchor_a
        base = anchors.numpy().copy()
        index = np.unravel_index(np.argmax(np.abs(anchor_gradient)), base.shape)
        values = []
        for sign in (1, -1):
            altered = base.copy()
            altered[index] += sign * 2e-6
            anchors.assign(altered)
            output = _run(model, solver, warm, steps=3)
            wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
            values.append(float(loss.numpy()[0]))
        anchors.assign(base)
        fd = (values[0] - values[1]) / 4e-6
        test.assertAlmostEqual(float(anchor_gradient[index]), fd, delta=max(0.002, abs(fd) * 0.04))
        replay = wp.Tape()
        result = _run(model, solver, warm, steps=3, checkpoint=1, tape=replay)
        with replay:
            wp.launch(_objective, 1, inputs=[result.body_q, result.body_qd], outputs=[loss], device=device)
        for _ in range(2):
            replay.backward(loss)
            for array, value, original in zip(state_arrays(warm), expected, saved, strict=True):
                np.testing.assert_allclose(array.grad.numpy(), value, rtol=5e-4, atol=2e-6)
                np.testing.assert_array_equal(array.numpy(), original)
            replay.zero()
    finally:
        wp.config.verify_autograd_array_access = previous


def test_static_self_contact_balance(test, device):
    """Both dynamic cable sides share friction memory and balanced contact wrenches."""
    model, _ = contact_scene(device)
    solver = SolverVBD(
        model, iterations=6, cosserat_self_contact=True, cosserat_static_friction=True, rigid_compliant_alm=True
    )
    initial = model.state()
    velocities = np.zeros((2, 6), dtype=np.float32)
    velocities[0, :3] = [0.1, -0.2, 0.03]
    initial.body_qd.assign(velocities)
    warm = _run(model, solver, initial, steps=2, dt=0.001)
    contact = solver._cosserat_differentiable.contact
    friction = solver._cosserat_differentiable.friction
    data = contact.candidates(warm.body_q, validate=True)
    friction.prepare(data, friction.ensure(warm), warm.body_q, requires_grad=False)
    wrench = wp.empty(2, dtype=wp.spatial_vector, device=device)
    wp.launch(_wrenches, 2, inputs=[data, warm.body_q, initial.body_q, model.body_com], outputs=[wrench], device=device)
    with_friction = wrench.numpy().copy()
    model.shape_material_mu.zero_()
    wp.launch(_wrenches, 2, inputs=[data, warm.body_q, initial.body_q, model.body_com], outputs=[wrench], device=device)
    test.assertGreater(np.linalg.norm(with_friction - wrench.numpy()), 1e-5)
    np.testing.assert_allclose(with_friction[:, :3].sum(axis=0), 0, atol=1e-6)
    q, com = warm.body_q.numpy(), model.body_com.numpy()
    centers = np.array([wp.transform_point(wp.transform(*q[i]), wp.vec3(com[i])) for i in range(2)])
    torque = with_friction[:, 3:].sum(axis=0) + np.cross(centers, with_friction[:, :3]).sum(axis=0)
    np.testing.assert_allclose(torque, 0, atol=1e-6)


def test_static_world_isolation_and_zero_mu(test, device):
    """Batching preserves each trajectory and adjoint; zero friction retains the normal response."""
    model, solver, initial = _scene(device, worlds=2)
    tape = wp.Tape()
    with tape:
        final = _run(model, solver, initial)
        loss = wp.zeros(1, device=device, requires_grad=True)
        wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    test.assertGreater(np.linalg.norm(initial.body_f.grad.numpy()[:3]), 1e-6)
    np.testing.assert_array_equal(initial.body_f.grad.numpy()[3:], 0)
    np.testing.assert_array_equal(model.shape_material_mu.grad.numpy()[3:], 0)
    single_model, single_solver, single_initial = _scene(device)
    single = _run(single_model, single_solver, single_initial)
    for batch, reference in zip(state_arrays(final), state_arrays(single), strict=True):
        values = batch.numpy().reshape((2, *reference.numpy().shape))
        for world in values:
            np.testing.assert_allclose(world, reference.numpy(), rtol=2e-5, atol=1e-7)
    results = []
    for static in (False, True):
        zero_model, zero_solver, zero_initial = _scene(device, static=static)
        zero_model.shape_material_mu.zero_()
        results.append(_run(zero_model, zero_solver, zero_initial).body_q.numpy().copy())
    np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=1e-7)


@wp.kernel
def _threshold_history(
    data: RodContacts, poses: wp.array[wp.transform], slip: float, offset: float, output: FrictionHistory
):
    i = wp.tid()
    partner = data.friction.partners[i]
    row = i // data.neighbors.shape[1]
    if row == 0 and partner > row:
        a, b = data.shapes[row], data.shapes[partner]
        gap, gradient, point = _pair_geometry(data, poses, a, b)
        fn, _kn = _barrier(gap, data.gap[a] + data.gap[b], 0.5 * (data.ke[a] + data.ke[b]))
        limit = 0.5 * (data.mu[a] + data.mu[b]) * fn * wp.length(gradient)
        xa = _pose(poses, data.shape_body[a], wp.transform_identity())
        xb = _pose(poses, data.shape_body[b], wp.transform_identity())
        # A valid sticking material point need not coincide with today's witness.
        point = point + wp.vec3(offset, 0.0, 0.0)
        output.anchor_a[i] = wp.transform_point(wp.transform_inverse(xa), point + wp.vec3(0.0, 0.0, slip))
        output.anchor_b[i] = wp.transform_point(wp.transform_inverse(xb), point)
        output.multiplier[i] = wp.transform_vector(wp.transform_inverse(xa), wp.vec3(0.0, 0.0, limit))


def test_sliding_anchor_continuity(test, device):
    """Cross the slip threshold without teleporting the contact lever arm or torque."""
    model, solver, initial = _scene(device)
    contact = solver._cosserat_differentiable.contact
    friction = solver._cosserat_differentiable.friction
    anchors, torques = [], []
    for slip in (-1e-7, 1e-7):
        data = contact.candidates(initial.body_q, validate=True)
        history = friction.prepare(data, friction.ensure(initial), initial.body_q, requires_grad=False)
        wp.launch(
            _threshold_history,
            history.partners.size,
            inputs=[data, initial.body_q, slip, 0.001],
            outputs=[history],
            device=device,
        )
        output = friction.update(data, initial.body_q, initial.body_q, 0.005, finish=True, requires_grad=False)
        anchors.append(output.anchor_a.numpy().copy())
        friction.prepare(data, output, initial.body_q, requires_grad=False)
        wrench = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
        wp.launch(
            _wrenches,
            model.body_count,
            inputs=[data, initial.body_q, initial.body_q, model.body_com],
            outputs=[wrench],
            device=device,
        )
        torques.append(wrench.numpy()[0, 3:].copy())
    test.assertLess(float(np.max(np.abs(anchors[0] - anchors[1]))), 1e-5)
    test.assertLess(float(np.linalg.norm(torques[0] - torques[1])), 1e-5)


def test_contact_history_fade(test, device):
    """Lose an old contact patch continuously at the matching distance cutoff."""
    _model, solver, initial = _scene(device)
    contact = solver._cosserat_differentiable.contact
    friction = solver._cosserat_differentiable.friction
    results = []
    for offset in (0.008 - 1e-7, 0.008 + 1e-7):
        data = contact.candidates(initial.body_q, validate=True)
        history = friction.prepare(data, friction.ensure(initial), initial.body_q, requires_grad=False)
        wp.launch(
            _threshold_history,
            history.partners.size,
            inputs=[data, initial.body_q, 0.0, offset],
            outputs=[history],
            device=device,
        )
        remapped = friction.prepare(data, history, initial.body_q, requires_grad=False)
        results.append(remapped.multiplier.numpy().copy())
    test.assertLess(float(np.max(np.abs(results[0] - results[1]))), 1e-5)


@wp.kernel
def _projection_values(trials: wp.array[float], limits: wp.array[float], width: float, output: wp.array[float]):
    i = wp.tid()
    projected = _friction_projection(wp.vec3(trials[i], 0.0, 0.0), limits[i], width)
    output[i] = projected[0]


@wp.kernel
def _limit_slopes(trials: wp.array[float], limits: wp.array[float], output: wp.array[float]):
    i = wp.tid()
    output[i] = _friction_limit_slope(wp.abs(trials[i]), limits[i], 0.05)


def test_coulomb_transition_derivatives(test, device):
    """Match finite differences on both transition joins and at zero tangential force."""
    base = np.array([-1.06, -1.05, -1.0, -0.95, -0.94, 0, 0.94, 0.95, 1.0, 1.05, 1.06], dtype=np.float32)
    trials = wp.array(base, device=device, requires_grad=True)
    limits = wp.ones(len(base), device=device, requires_grad=True)
    values = wp.empty_like(trials)
    tape = wp.Tape()
    with tape:
        wp.launch(_projection_values, len(base), inputs=[trials, limits, 0.05], outputs=[values], device=device)
    tape.backward(grads={values: wp.ones_like(values)})
    slopes = wp.empty_like(values)
    wp.launch(_limit_slopes, len(base), inputs=[trials, limits], outputs=[slopes], device=device)
    np.testing.assert_allclose(slopes.numpy(), np.abs(limits.grad.numpy()), atol=2e-6)
    np.testing.assert_allclose(trials.grad.numpy()[[1, 2, 3, 5, 7, 8, 9]], [0, 0.5, 1, 1, 1, 0.5, 0], atol=2e-6)
    test.assertLessEqual(float(np.max(np.abs(values.numpy()))), 1.0 + 1e-6)
    for array in (trials, limits):
        reference = array.numpy().copy()
        results = []
        for sign in (1, -1):
            array.assign(reference + sign * 1e-4)
            wp.launch(_projection_values, len(base), inputs=[trials, limits, 0.05], outputs=[values], device=device)
            results.append(values.numpy().copy())
        array.assign(reference)
        np.testing.assert_allclose(array.grad.numpy(), (results[0] - results[1]) / 2e-4, rtol=0.002, atol=0.001)


def test_contact_creation_continuity(test, device):
    """Do not lock in a different material anchor on opposite sides of contact activation."""
    model, solver, initial = _scene(device)
    poses = initial.body_q.numpy().copy()
    poses[1, 1], poses[2, 1] = -0.026, 0.026
    initial.body_q.assign(poses)
    finals = []
    for offset in (-1e-6, 1e-6):
        current = initial
        for step in range(3):
            target = poses.copy()
            half_opening = 0.024 + offset if step == 0 else 0.018
            target[1, 1], target[2, 1] = -half_opening, half_opening
            output = model.state()
            current.body_f = initial.body_f
            solver.step(
                current,
                output,
                None,
                None,
                0.005,
                kinematic_targets=wp.array(target, dtype=wp.transform, device=device),
            )
            current = output
        finals.append(current)
    np.testing.assert_allclose(finals[0].body_q.numpy(), finals[1].body_q.numpy(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(finals[0].body_qd.numpy(), finals[1].body_qd.numpy(), atol=2e-5, rtol=0)


class TestRodStaticFriction(unittest.TestCase):
    pass


for function in (
    test_hold_and_slide,
    test_static_gradients,
    test_velocity_friction_rollout,
    test_static_moving_tools,
    test_history_release_and_reset,
    test_sparse_history_adjoint,
    test_history_adjoint_and_access,
    test_static_self_contact_balance,
    test_static_world_isolation_and_zero_mu,
    test_sliding_anchor_continuity,
    test_contact_history_fade,
    test_coulomb_transition_derivatives,
    test_contact_creation_continuity,
):
    add_function_test(TestRodStaticFriction, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestRodStaticFriction, "test_static_moving_mesh", test_static_moving_mesh, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main()
