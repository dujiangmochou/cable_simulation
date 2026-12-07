# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check Cosserat self-contact geometry, friction, motion bounds and adjoints."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_contact import RodContacts, _interpolate, contact_terms
from cable_sim.solvers.vbd.rod_differentiable import _empty_state, state_arrays
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _scene(
    device, *, requires_grad=True, mu=0.4, capacity=64, worlds=1, duplicate=False, filtered=False, obstacle=None
):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    joints = []
    cfg = builder.ShapeConfig(ke=30.0, kd=0.03, mu=mu, gap=0.01)
    for i, axis in enumerate((wp.vec3(0, 1, 0), wp.vec3(1, 0, 0))):
        pose = wp.transform(wp.vec3(0.02 * i, 0.015 * i, 0.05 * i), wp.quat_from_axis_angle(axis, 1.2))
        if i == 1 and obstacle == "world":
            builder.add_shape_capsule(-1, xform=pose, radius=0.015, half_height=0.09, cfg=cfg)
            continue
        body = builder.add_link(
            xform=pose,
            mass=0.2,
            inertia=wp.diag(wp.vec3(0.003, 0.004, 0.005)),
            is_kinematic=i == 1 and obstacle == "kinematic",
        )
        builder.add_shape_capsule(body, radius=0.015, half_height=0.09, cfg=cfg)
        if duplicate and i == 0:
            builder.add_shape_capsule(body, radius=0.015, half_height=0.09, cfg=cfg)
        joints.append(
            builder.add_joint_rod(
                -1,
                body,
                parent_xform=pose,
                stretch_stiffness=0.0,
                shear_stiffness=0.0,
                bend_stiffness=0.0,
                twist_stiffness=0.0,
                custom_attributes={"vbd:cosserat_enabled": True},
            )
        )
    builder.add_articulation(joints)
    if filtered:
        builder.add_shape_collision_filter_pair(0, 1)
    if worlds > 1:
        template = builder
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for _ in range(worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=device, requires_grad=requires_grad)
    solver = SolverVBD(
        model,
        iterations=4,
        rigid_compliant_alm=True,
        cosserat_self_contact=True,
        rigid_body_contact_buffer_size=capacity,
        friction_epsilon=0.03,
    )
    return model, solver


@wp.kernel
def _objective(poses: wp.array[wp.transform], velocities: wp.array[wp.spatial_vector], loss: wp.array[float]):
    p = wp.transform_get_translation(poses[0])
    q = wp.transform_get_rotation(poses[0])
    loss[0] = (
        wp.dot(p, wp.vec3(0.7, -0.3, 1.1))
        + 0.1 * q[0]
        + 0.05 * q[1]
        + 0.03 * wp.dot(wp.spatial_top(velocities[0]), wp.vec3(0.2, 0.5, 0.1))
    )


def _initial(model):
    state = model.state()
    state.body_qd.assign(
        np.array([[0.16, 0.05, 0.1, 0.2, -0.1, 0.3], [-0.04, 0.01, -0.1, -0.1, 0.2, 0.0]], dtype=np.float32)
    )
    return state


def _run(model, solver, initial, *, steps=3, tape=None, checkpoint=None):
    if checkpoint is not None:
        output = _empty_state(initial, requires_grad=True)
        solver.rollout(initial, output, steps=steps, dt=0.01, checkpoint_interval=checkpoint, tape=tape)
    else:
        output = initial
        for _ in range(steps):
            following = _empty_state(initial, requires_grad=True)
            output.body_f = initial.body_f
            solver.step(output, following, None, None, 0.01)
            output = following
    return output


def _value(model, solver, initial):
    output = _run(model, solver, initial)
    loss = wp.zeros(1, dtype=float, device=model.device)
    wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=model.device)
    return float(loss.numpy()[0])


def test_contact_gradients(test, device):
    """Match state, shape and friction gradients against complete rerun differences."""
    model, solver = _scene(device)
    initial = _initial(model)
    loss = wp.zeros(1, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        output = _run(model, solver, initial)
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    rng = np.random.default_rng(9)
    for array, eps in (
        (initial.body_q, 2e-5),
        (initial.body_qd, 2e-4),
        (initial.body_f, 1e-3),
        (model.shape_material_mu, 2e-3),
        (model.shape_material_ke, 0.02),
        (model.shape_material_kd, 1e-3),
        (model.shape_scale, 2e-5),
        (model.shape_gap, 2e-5),
        (model.shape_margin, 2e-5),
        (model.shape_transform, 2e-5),
    ):
        original = array.numpy().copy()
        direction = rng.normal(size=original.shape).astype(np.float32)
        if array.dtype == wp.transform:
            direction[:, 3:] -= np.sum(direction[:, 3:] * original[:, 3:], axis=1)[:, None] * original[:, 3:]
        if array is model.shape_scale:
            direction[:, 2] = 0.0
        direction /= np.linalg.norm(direction)
        ad = float(np.sum(array.grad.numpy() * direction))
        array.assign(original + eps * direction)
        plus = _value(model, solver, initial)
        array.assign(original - eps * direction)
        minus = _value(model, solver, initial)
        array.assign(original)
        fd = (plus - minus) / (2 * eps)
        test.assertTrue(np.isfinite(ad))
        test.assertAlmostEqual(ad, fd, delta=max(8e-4, abs(fd) * 0.025), msg=f"{array.dtype}: ad={ad}, fd={fd}")


def _distance(a0, a1, b0, b1):
    """Compute an independent double-precision segment-distance reference."""
    u, v = a1 - a0, b1 - b0
    candidates = []
    for p in (a0, a1):
        q = b0 + np.clip(np.dot(p - b0, v) / np.dot(v, v), 0, 1) * v
        candidates.append(np.linalg.norm(p - q))
    for p in (b0, b1):
        q = a0 + np.clip(np.dot(p - a0, u) / np.dot(u, u), 0, 1) * u
        candidates.append(np.linalg.norm(p - q))
    st = np.linalg.lstsq(np.column_stack([u, -v]), b0 - a0, rcond=None)[0]
    if np.all(st >= 0) and np.all(st <= 1):
        candidates.append(np.linalg.norm(a0 + st[0] * u - b0 - st[1] * v))
    return min(candidates)


def _path_gap(model, start, end, fraction):
    poses = start.copy()
    poses[:, :3] = (1 - fraction) * start[:, :3] + fraction * end[:, :3]
    q = end[:, 3:].copy()
    q[np.sum(start[:, 3:] * q, axis=1) < 0] *= -1
    angle = np.arccos(np.clip(np.sum(start[:, 3:] * q, axis=1), -1, 1))
    nonzero = angle > 1e-6
    weights = np.full((len(q), 2), [1 - fraction, fraction], dtype=np.float64)
    weights[nonzero, 0] = np.sin((1 - fraction) * angle[nonzero]) / np.sin(angle[nonzero])
    weights[nonzero, 1] = np.sin(fraction * angle[nonzero]) / np.sin(angle[nonzero])
    poses[:, 3:] = weights[:, :1] * start[:, 3:] + weights[:, 1:] * q
    poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1)[:, None]
    scale = model.shape_scale.numpy()
    local = model.shape_transform.numpy()
    ends = []
    for i in range(2):
        pose = wp.transform(*poses[i]) * wp.transform(*local[i])
        ends.append(
            [
                np.array(wp.transform_point(pose, wp.vec3(0, 0, sign * scale[i, 1])), dtype=np.float64)
                for sign in (-1, 1)
            ]
        )
    return _distance(*ends[0], *ends[1]) - scale[:, 0].sum() - model.shape_margin.numpy().sum()


@wp.kernel
def _interpolation_probe(start: wp.array[wp.transform], end: wp.array[wp.transform], output: wp.array[wp.transform]):
    prefix = _interpolate(start[0], end[0], 0.37)
    output[0] = prefix
    output[1] = _interpolate(start[0], prefix, 0.61)
    output[2] = _interpolate(start[0], end[0], 0.37 * 0.61)


def test_rotation_path(test, device):
    """Truncated coupled motion follows the checked path and has a finite identity adjoint."""
    q0 = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.4)
    axis = wp.normalize(wp.vec3(0.2, 0.4, 0.7))
    for angle in (0.0, 2.8):
        start = wp.array([wp.transform(wp.vec3(0.1, -0.2, 0), q0)], dtype=wp.transform, device=device)
        end = wp.array(
            [wp.transform(wp.vec3(-0.3, 0.2, 0.1), q0 * wp.quat_from_axis_angle(axis, angle))],
            dtype=wp.transform,
            device=device,
            requires_grad=True,
        )
        output = wp.empty(3, dtype=wp.transform, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_interpolation_probe, 1, inputs=[start, end], outputs=[output], device=device)
        result = output.numpy()
        np.testing.assert_allclose(result[1], result[2], atol=2e-7)
        reference = q0 * wp.quat_from_axis_angle(axis, angle * 0.37 * 0.61)
        np.testing.assert_allclose(result[2, 3:], np.array(reference), atol=2e-7)
        weights = np.zeros((3, 7), dtype=np.float32)
        weights[2] = [0.2, -0.1, 0.3, 0.4, 0.3, 0.7, -0.2]
        tape.backward(grads={output: wp.array(weights, dtype=wp.transform, device=device)})
        direction = np.array([[0, 0, 0, 0, 0, 1, 0]], dtype=np.float32)
        ad = float(np.sum(end.grad.numpy() * direction))
        original = end.numpy().copy()
        values = []
        eps = 1e-3
        for sign in (1, -1):
            end.assign(original + sign * eps * direction)
            wp.launch(_interpolation_probe, 1, inputs=[start, end], outputs=[output], device=device)
            values.append(float(np.sum(output.numpy().astype(np.float64) * weights)))
        fd = (values[0] - values[1]) / (2 * eps)
        test.assertGreater(abs(ad), 1e-3)
        test.assertAlmostEqual(ad, fd, delta=1e-4)


def test_swept_contact(test, device):
    """Prevent both translation tunneling and curved rotational crossings, including their adjoints."""
    for rotating in (False, True):
        model, solver = _scene(device)
        contact = solver._cosserat_differentiable.contact
        start = model.body_q.numpy().copy()
        start[0] = np.array(wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 1.5707963)))
        start[1] = np.array(
            wp.transform(
                wp.vec3(0.2, 0, 0) if rotating else wp.vec3(0, 0, 0.15),
                wp.quat_identity() if rotating else wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 1.5707963),
            )
        )
        end = start.copy()
        if rotating:
            scale = model.shape_scale.numpy()
            scale[1, 1] = 0.3
            model.shape_scale.assign(scale)
            end[1, 3:] = np.array(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 2.8))
            end[1, 1:3] = [0.03, 0.02]
        else:
            end[1, 2] = -0.15
        test.assertGreater(_path_gap(model, start, end, 0), 0)
        test.assertGreater(_path_gap(model, start, end, 1), 0)
        test.assertLess(min(_path_gap(model, start, end, a) for a in np.linspace(0, 1, 101)), 0)
        q0 = wp.array(start, dtype=wp.transform, device=device, requires_grad=True)
        q1 = wp.array(end, dtype=wp.transform, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            result = contact.limit(q0, q1, requires_grad=True)
        weights = np.arange(14, dtype=np.float32).reshape(2, 7) / 14
        tape.backward(grads={result: wp.array(weights, dtype=wp.transform, device=device)})
        minimum = min(_path_gap(model, start, result.numpy(), a) for a in np.linspace(0, 1, 101))
        test.assertGreater(minimum, 1e-4)
        direction = np.zeros_like(start)
        direction[1, :3] = [0.4, 0.1, -0.2]
        ad = float(np.sum(q0.grad.numpy() * direction))
        eps = 2e-5
        values = []
        for sign in (1, -1):
            q0.assign(start + sign * eps * direction)
            values.append(float(np.sum(contact.limit(q0, q1, requires_grad=False).numpy() * weights)))
        fd = (values[0] - values[1]) / (2 * eps)
        test.assertAlmostEqual(ad, fd, delta=max(2e-3, abs(fd) * 0.03))


@wp.kernel
def _wrenches(
    data: RodContacts,
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    result: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    f, t, _ll, _al, _aa = contact_terms(i, data, poses, previous, com, 0.01)
    result[i] = wp.spatial_vector(f, t)


def test_friction_and_momentum(test, device):
    """Check dissipation and equal-and-opposite contact wrenches, including spin friction."""
    model, solver = _scene(device)
    state = model.state()
    data = solver._cosserat_differentiable.contact.candidates(state.body_q, validate=True)
    old = state.body_q.numpy().copy()
    old[0, :3] -= np.array([0.001, -0.002, 0.0])
    previous = wp.array(old, dtype=wp.transform, device=device)
    result = wp.empty(2, dtype=wp.spatial_vector, device=device)
    wp.launch(_wrenches, 2, inputs=[data, state.body_q, previous, model.body_com], outputs=[result], device=device)
    with_friction = result.numpy().copy()
    model.shape_material_mu.zero_()
    wp.launch(_wrenches, 2, inputs=[data, state.body_q, previous, model.body_com], outputs=[result], device=device)
    friction = with_friction - result.numpy()
    test.assertGreater(np.linalg.norm(friction), 1e-5)
    test.assertLess(float(np.dot(friction[0, :3], [0.1, -0.2, 0])), 0)
    np.testing.assert_allclose(with_friction[:, :3].sum(axis=0), 0, atol=1e-6)
    q = state.body_q.numpy()
    centers = np.array([wp.transform_point(wp.transform(*q[i]), wp.vec3(model.body_com.numpy()[i])) for i in range(2)])
    net_torque = with_friction[:, 3:].sum(axis=0) + np.cross(centers, with_friction[:, :3]).sum(axis=0)
    np.testing.assert_allclose(net_torque, 0, atol=1e-6)
    # Spin a capsule around its own centerline. A centerline-only friction
    # velocity would miss this motion entirely.
    model.shape_material_mu.fill_(0.4)
    old = q.copy()
    rotation = wp.quat(*q[0, 3:]) * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), -0.01)
    old[0, 3:] = np.array(rotation)
    previous.assign(old)
    wp.launch(_wrenches, 2, inputs=[data, state.body_q, previous, model.body_com], outputs=[result], device=device)
    spin = result.numpy().copy()
    model.shape_material_mu.zero_()
    wp.launch(_wrenches, 2, inputs=[data, state.body_q, previous, model.body_com], outputs=[result], device=device)
    friction_torque = spin[0, 3:] - result.numpy()[0, 3:]
    axis = np.array(wp.quat_rotate(wp.quat(*q[0, 3:]), wp.vec3(0, 0, 1)))
    test.assertLess(float(np.dot(friction_torque, axis)), -1e-7)


def test_checkpoint_and_access(test, device):
    """Replay contact trajectories without overwrites and accumulate parameter gradients once."""
    old_verify = wp.config.verify_autograd_array_access
    wp.config.verify_autograd_array_access = True
    try:
        model, solver = _scene(device)
        initial = _initial(model)
        arrays = [initial.body_q, initial.body_qd, initial.body_f, model.shape_material_mu, model.shape_scale]
        expected = None
        for interval in (None, 1, 2, 8):
            tape = wp.Tape()
            loss = wp.zeros(1, device=device, requires_grad=True)
            if interval is None:
                with tape:
                    output = _run(model, solver, initial)
            else:
                output = _run(model, solver, initial, tape=tape, checkpoint=interval)
            with tape:
                wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
            tape.backward(loss)
            actual = [a.grad.numpy().copy() for a in arrays]
            if expected is None:
                expected = actual
                final = [a.numpy().copy() for a in state_arrays(output)]
            else:
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)
                for a, b in zip(state_arrays(output), final, strict=True):
                    np.testing.assert_allclose(a.numpy(), b, atol=1e-6)
            tape.zero()
            tape.backward(loss)
            for array, reference in zip(arrays, expected, strict=True):
                np.testing.assert_allclose(array.grad.numpy(), reference, rtol=2e-4, atol=2e-5)
            tape.zero()
    finally:
        wp.config.verify_autograd_array_access = old_verify


def test_worlds_and_scope(test, device):
    """Isolate coincident worlds, preserve filtering, and reject infeasibility and overflow."""
    model, solver = _scene(device, worlds=2)
    initial = model.state()
    initial.body_qd.assign(np.tile([[0.1, 0, 0.1, 0, 0, 0], [-0.1, 0, -0.1, 0, 0, 0]], (2, 1)).astype(np.float32))
    tape = wp.Tape()
    loss = wp.zeros(1, device=device, requires_grad=True)
    with tape:
        output = _run(model, solver, initial)
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    np.testing.assert_array_equal(initial.body_q.grad.numpy()[2:], 0)
    np.testing.assert_array_equal(model.shape_material_mu.grad.numpy()[2:], 0)
    model, solver = _scene(device, filtered=True)
    data = solver._cosserat_differentiable.contact.candidates(model.body_q)
    np.testing.assert_array_equal(data.counts.numpy(), 0)
    model, solver = _scene(device, duplicate=True, capacity=1)
    with test.assertRaisesRegex(RuntimeError, "overflow"):
        solver.step(model.state(), model.state(), None, None, 0.01)
    model, solver = _scene(device)
    initial = model.state()
    q = initial.body_q.numpy()
    q[1, :3] = q[0, :3]
    initial.body_q.assign(q)
    with test.assertRaisesRegex(ValueError, "strictly separated"):
        solver.step(initial, model.state(), None, None, 0.01)


def test_forward_parity(test, device):
    """Use identical contact physics with and without model gradients."""
    outputs = []
    for requires_grad in (False, True):
        model, solver = _scene(device, requires_grad=requires_grad)
        initial = _initial(model)
        outputs.append([a.numpy().copy() for a in state_arrays(_run(model, solver, initial))])
    for a, b in zip(*outputs, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_fixed_capsules(test, device):
    """Match world-fixed and kinematic obstacle responses and their friction adjoints."""
    responses = []
    for obstacle in ("world", "kinematic"):
        model, solver = _scene(device, obstacle=obstacle)
        initial = model.state()
        forces = np.zeros((model.body_count, 6), dtype=np.float32)
        forces[0, :3] = [0.1, 0.2, 0.1]
        initial.body_f.assign(forces)
        tape = wp.Tape()
        loss = wp.zeros(1, device=device, requires_grad=True)
        with tape:
            output = _run(model, solver, initial)
            wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        gradient = model.shape_material_mu.grad.numpy()
        test.assertGreater(np.linalg.norm(gradient), 1e-6)
        if obstacle == "kinematic":
            np.testing.assert_allclose(output.body_q.numpy()[1], initial.body_q.numpy()[1], atol=1e-7)
        responses.append((output.body_q.numpy()[0], gradient))
    for a, b in zip(*responses, strict=True):
        np.testing.assert_allclose(a, b, rtol=5e-4, atol=2e-6)


def test_captured_candidate_overflow(test, device):
    """An early overflowing query survives a later empty query and clears after checking."""
    model, solver = _scene(device, duplicate=True, capacity=1)
    contact = solver._cosserat_differentiable.contact
    first = wp.clone(model.body_q)
    separated = model.body_q.numpy().copy()
    separated[1, 0] += 2
    valid = wp.array(separated, dtype=wp.transform, device=device)
    with test.assertRaisesRegex(RuntimeError, "overflow"):
        contact.candidates(first)
    with wp.ScopedCapture(device=device) as capture:
        contact.candidates(first)
        contact.candidates(valid)
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(RuntimeError, "overflow"):
        solver.check_cosserat_status()
    wp.copy(first, valid)
    wp.capture_launch(capture.graph)
    solver.check_cosserat_status()


class TestRodContactGradients(unittest.TestCase):
    pass


for function in (
    test_contact_gradients,
    test_rotation_path,
    test_swept_contact,
    test_friction_and_momentum,
    test_checkpoint_and_access,
    test_worlds_and_scope,
    test_forward_parity,
    test_fixed_capsules,
):
    add_function_test(TestRodContactGradients, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestRodContactGradients,
    "test_captured_candidate_overflow",
    test_captured_candidate_overflow,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
