# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check moving tools, contact-limited trajectories and their reverse derivatives."""

import unittest
from contextlib import nullcontext

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd import rod_contact, rod_differentiable
from cable_sim.solvers.vbd.rod_contact import RodContacts, _interpolate, _shapes_geometry
from cable_sim.tests.test_rod_contact_gradients import _objective
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _scene(device, *, kind="box", worlds=1, requires_grad=True):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=40, kd=0.02, mu=0.6, gap=0.012)
    pose = wp.transform(wp.vec3(0.014, 0.003, 0.032), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 1.1))
    rod = builder.add_link(xform=pose, mass=0.08, inertia=wp.diag(wp.vec3(0.0003)))
    builder.add_shape_capsule(rod, radius=0.01, half_height=0.02, cfg=cfg)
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
    tool = builder.add_link(is_kinematic=True)
    if kind == "box":
        builder.add_shape_box(tool, xform=wp.transform(wp.vec3(0, 0, -0.03)), hx=0.12, hy=0.1, hz=0.03, cfg=cfg)
    elif kind == "mesh":
        mesh = newton.Mesh.create_box(0.12, 0.1, 0.03, duplicate_vertices=False)
        mesh.build_sdf(device=device, max_resolution=16, texture_format="float32")
        builder.add_shape_mesh(tool, xform=wp.transform(wp.vec3(0, 0, -0.03)), mesh=mesh, cfg=cfg)
    elif kind == "capsule":
        builder.add_shape_capsule(
            tool, xform=wp.transform(wp.vec3(0, 0, -0.015)), radius=0.015, half_height=0.0, cfg=cfg
        )
    elif kind == "plane":
        builder.add_shape_plane(body=tool, width=0, length=0, cfg=cfg)
    if worlds > 1:
        template = builder
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for _ in range(worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=device, requires_grad=requires_grad)
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True, cosserat_self_contact=True, friction_epsilon=0.03)
    initial = model.state()
    velocities = np.zeros((model.body_count, 6), dtype=np.float32)
    velocities[::2] = [0.03, 0.02, -0.05, 0.1, -0.2, 0.1]
    initial.body_qd.assign(velocities)
    targets = np.tile(model.body_q.numpy(), (3, 1, 1))
    for step in range(3):
        targets[step, 1::2, :3] += np.array([0.001, 0.0005, 0.0015]) * (step + 1)
        targets[step, 1::2, 3:] = np.asarray(
            wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 0.8, 0.1)), 0.02 * (step + 1))
        )
    return model, solver, initial, wp.array(targets, dtype=wp.transform, device=device, requires_grad=requires_grad)


def _run(model, solver, initial, targets, *, checkpoint=None, tape=None):
    if checkpoint is not None:
        final = model.state()
        solver.rollout(
            initial,
            final,
            steps=targets.shape[0],
            dt=0.01,
            checkpoint_interval=checkpoint,
            kinematic_targets=targets,
            tape=tape,
        )
        return final
    states = [initial] + [model.state() for _ in range(targets.shape[0])]
    inputs = [wp.empty_like(initial.body_q, requires_grad=True) for _ in range(targets.shape[0])]
    with tape if tape is not None else nullcontext():
        for step, target in enumerate(inputs):
            wp.launch(
                rod_differentiable._targets_at,
                model.body_count,
                inputs=[targets, step],
                outputs=[target],
                device=model.device,
            )
            solver.step(states[step], states[step + 1], None, None, 0.01, kinematic_targets=target)
    return states[-1]


def _value(model, solver, initial, targets):
    output = _run(model, solver, initial, targets)
    loss = wp.zeros(1, device=model.device)
    wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=model.device)
    return float(loss.numpy()[0])


def _check_gradient(test, device, kind):
    model, solver, initial, targets = _scene(device, kind=kind)
    tape = wp.Tape()
    final = _run(model, solver, initial, targets, tape=tape)
    loss = wp.zeros(1, device=device, requires_grad=True)
    with tape:
        wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    expected = targets.grad.numpy().copy()
    test.assertGreater(np.linalg.norm(expected[:, 1]), 1e-5)
    np.testing.assert_array_equal(expected[:, 0], 0)
    rng = np.random.default_rng(12)
    for array, eps in ((targets, 2e-5), (initial.body_q, 8e-5), (model.shape_material_mu, 2e-3)):
        base = array.numpy().copy()
        direction = rng.normal(size=base.shape).astype(np.float32)
        if array.dtype == wp.transform:
            direction[..., 3:] -= np.sum(direction[..., 3:] * base[..., 3:], axis=-1)[..., None] * base[..., 3:]
        direction /= np.linalg.norm(direction)
        ad = float(np.sum(array.grad.numpy() * direction))
        values = []
        for sign in (1, -1):
            array.assign(base + sign * eps * direction)
            values.append(_value(model, solver, initial, targets))
        array.assign(base)
        fd = (values[0] - values[1]) / (2 * eps)
        test.assertAlmostEqual(ad, fd, delta=max(1e-3, abs(fd) * 0.035), msg=f"{kind}: AD {ad}, FD {fd}")
    tape.zero()
    for interval in (1, 2, 8):
        replay = wp.Tape()
        result = _run(model, solver, initial, targets, checkpoint=interval, tape=replay)
        with replay:
            wp.launch(_objective, 1, inputs=[result.body_q, result.body_qd], outputs=[loss], device=device)
        for _ in range(2):
            replay.backward(loss)
            np.testing.assert_allclose(targets.grad.numpy(), expected, rtol=5e-4, atol=2e-6)
            np.testing.assert_allclose(result.body_q.numpy(), final.body_q.numpy(), rtol=1e-6, atol=1e-7)
            replay.zero()


def test_moving_tool_gradients(test, device):
    """Match translating and rotating tool derivatives and checkpoint replay."""
    for kind in ("capsule", "box", "plane"):
        _check_gradient(test, device, kind)


def test_moving_mesh_gradients(test, device):
    """Differentiate the trajectory of an authored mesh SDF tool."""
    _check_gradient(test, device, "mesh")


def test_forward_replay_arithmetic(test, device):
    """Keep contact, friction and plastic primals identical when replay enables AD."""
    for kind in ("box", "capsule", "plane"):
        model, _, initial, targets = _scene(device, kind=kind)
        model.vbd.cosserat_linear_stiffness.fill_(wp.vec3(13, 17, 31))
        model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(0.13, 0.17, 0.31))
        model.vbd.cosserat_yield_angles.fill_(wp.vec3(0.001, 0.002, 0))
        solver = SolverVBD(
            model,
            iterations=5,
            rigid_compliant_alm=True,
            cosserat_self_contact=True,
            cosserat_static_friction=True,
            cosserat_friction_anchor_memory=False,
        )
        # Exercise the cached path on CPU too; CUDA enables it by default.
        solver._cosserat_differentiable._cache_color_terms = True
        solver.reset(initial, flags=0)
        initial.body_f.assign([[0.231, 0.137, -0.473, 0.0031, -0.0027, 0.0019], [0] * 6])
        reference = []
        for grad in (False, True):
            current = rod_differentiable._snapshot(initial, requires_grad=grad)
            tape = wp.Tape() if grad else None
            with tape if grad else nullcontext():
                for step in range(targets.shape[0]):
                    output = model.state(requires_grad=grad)
                    current.body_f = initial.body_f
                    target = wp.empty_like(current.body_q, requires_grad=grad)
                    wp.launch(
                        rod_differentiable._targets_at,
                        model.body_count,
                        inputs=[targets, step],
                        outputs=[target],
                        device=device,
                    )
                    solver.step(current, output, None, None, 0.01, kinematic_targets=target)
                    arrays = rod_differentiable.state_arrays(output)
                    if not grad:
                        reference.append(
                            ([a.numpy().copy() for a in arrays], output.vbd.cosserat_friction_partners.numpy().copy())
                        )
                    else:
                        for actual, expected in zip(arrays, reference[step][0], strict=True):
                            np.testing.assert_array_equal(actual.numpy(), expected, err_msg=f"{kind}, step {step}")
                        np.testing.assert_array_equal(output.vbd.cosserat_friction_partners.numpy(), reference[step][1])
                    current = output
        test.assertGreater(np.linalg.norm(current.vbd.cosserat_friction_multiplier.numpy()), 0)


@wp.kernel
def _sweep_gaps(data: RodContacts, start: wp.array[wp.transform], end: wp.array[wp.transform], gaps: wp.array[float]):
    i = wp.tid()
    fraction = float(i) / float(gaps.shape[0] - 1)
    a = _interpolate(start[0], end[0], fraction) * data.transform[0]
    b = _interpolate(start[1], end[1], fraction) * data.transform[1]
    gap, _normal, _point = _shapes_geometry(data, a, b, 0, 1)
    gaps[i] = gap


def test_rotating_plane_guard(test, device):
    """Stop a rotating infinite plane before it sweeps through a distant rod."""
    _model, solver, initial, _targets = _scene(device, kind="plane")
    q = initial.body_q.numpy().copy()
    q[0, :3] = [1, 0, 0.05]
    initial.body_q.assign(q)
    q[1, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -0.3))
    target = wp.array(q, dtype=wp.transform, device=device, requires_grad=True)
    contact = solver._cosserat_differentiable.contact
    final = contact.limit(initial.body_q, target, requires_grad=True)
    gaps = wp.empty(101, device=device)
    wp.launch(_sweep_gaps, gaps.size, inputs=[contact.data, initial.body_q, final], outputs=[gaps], device=device)
    test.assertGreater(float(gaps.numpy().min()), 0)
    test.assertGreater(np.linalg.norm(final.numpy()[1] - target.numpy()[1]), 0.01)
    # The unclipped target really would pass through the cable.
    wp.launch(_sweep_gaps, gaps.size, inputs=[contact.data, initial.body_q, target], outputs=[gaps], device=device)
    test.assertLess(float(gaps.numpy().min()), 0)


@wp.kernel
def _tool_objective(poses: wp.array[wp.transform], loss: wp.array[float]):
    q = wp.transform_get_rotation(poses[1])
    loss[0] = wp.dot(wp.transform_get_translation(poses[1]), wp.vec3(0.3, 0.2, 1.0)) + 0.2 * q[1]


def test_active_guard_gradients(test, device):
    """Differentiate a truncated moving-plane command through conservative advancement."""
    _model, solver, initial, _targets = _scene(device, kind="plane")
    q = initial.body_q.numpy().copy()
    q[0, :3] = [1, 0, 0.05]
    initial.body_q.assign(q)
    q[1, :3] = [0.01, 0.002, 0.01]
    q[1, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -0.3))
    target = wp.array(q, dtype=wp.transform, device=device, requires_grad=True)
    contact = solver._cosserat_differentiable.contact
    loss = wp.zeros(1, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        output = contact.limit(initial.body_q, target, requires_grad=True)
        wp.launch(_tool_objective, 1, inputs=[output], outputs=[loss], device=device)
    tape.backward(loss)
    rng = np.random.default_rng(14)
    for array in (initial.body_q, target):
        base = array.numpy().copy()
        direction = rng.normal(size=base.shape).astype(np.float32)
        direction[:, 3:] -= np.sum(direction[:, 3:] * base[:, 3:], axis=1)[:, None] * base[:, 3:]
        direction /= np.linalg.norm(direction)
        ad = float(np.sum(array.grad.numpy() * direction))
        values = []
        for sign in (1, -1):
            array.assign(base + sign * 1e-4 * direction)
            result = contact.limit(initial.body_q, target, requires_grad=False)
            wp.launch(_tool_objective, 1, inputs=[result], outputs=[loss], device=device)
            values.append(float(loss.numpy()[0]))
        array.assign(base)
        fd = (values[0] - values[1]) / 2e-4
        test.assertAlmostEqual(ad, fd, delta=max(2e-4, abs(fd) * 0.01))


def test_translating_tool_sweep(test, device):
    """Reject a tool sweep through a rod even when both endpoint configurations are clear."""
    _model, solver, initial, _targets = _scene(device, kind="capsule")
    q = initial.body_q.numpy().copy()
    q[0] = [0, 0, 0, 0, 0, 0, 1]
    q[1, :3] = [-0.08, 0, 0.015]
    initial.body_q.assign(q)
    q[1, 0] = 0.08
    target = wp.array(q, dtype=wp.transform, device=device)
    contact = solver._cosserat_differentiable.contact
    contact.candidates(target, validate=True)
    output = contact.limit(initial.body_q, target, requires_grad=False)
    gaps = wp.empty(101, device=device)
    wp.launch(_sweep_gaps, gaps.size, inputs=[contact.data, initial.body_q, output], outputs=[gaps], device=device)
    test.assertGreater(float(gaps.numpy().min()), 0)
    test.assertLess(float(output.numpy()[1, 0]), -0.025)


def test_batched_tools(test, device):
    """Keep coincident-world trajectory gradients separate and preserve omitted targets."""
    model, solver, initial, targets = _scene(device, worlds=4)
    tape = wp.Tape()
    final = _run(model, solver, initial, targets, checkpoint=2, tape=tape)
    loss = wp.zeros(1, device=device, requires_grad=True)
    with tape:
        wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    test.assertGreater(np.linalg.norm(targets.grad.numpy()[:, 1]), 1e-5)
    np.testing.assert_array_equal(targets.grad.numpy()[:, 2:], 0)
    q = final.body_q.numpy().reshape(4, 2, 7)
    np.testing.assert_allclose(q, np.tile(q[:1], (4, 1, 1)), atol=1e-7)
    stationary = model.state()
    solver.step(final, stationary, None, None, 0.01)
    np.testing.assert_allclose(stationary.body_q.numpy()[1::2], final.body_q.numpy()[1::2], atol=1e-7)
    np.testing.assert_allclose(stationary.body_qd.numpy()[1::2], 0, atol=1e-6)


def test_target_validation_and_parity(test, device):
    """Reject invalid and aliased targets and match forward-only tool motion."""
    model, solver, initial, targets = _scene(device)
    output = model.state()
    with test.assertRaisesRegex(ValueError, "shape"):
        solver.step(initial, output, None, None, 0.01, kinematic_targets=targets)
    with test.assertRaisesRegex(ValueError, "alias"):
        solver.step(initial, output, None, None, 0.01, kinematic_targets=output.body_q)
    with test.assertRaisesRegex(ValueError, "alias"):
        solver.rollout(
            initial, output, steps=1, dt=0.01, kinematic_targets=output.body_q.reshape((1, model.body_count))
        )
    for component, value in ((0, np.nan), (6, 0.0)):
        invalid = model.body_q.numpy().copy()
        invalid[1, component] = value
        with test.assertRaisesRegex(ValueError, "finite"):
            solver.step(
                initial,
                output,
                None,
                None,
                0.01,
                kinematic_targets=wp.array(invalid, dtype=wp.transform, device=device),
            )
    before = [array.numpy().copy() for array in rod_differentiable.state_arrays(initial)]
    expected = _run(model, solver, initial, targets)
    for array, original in zip(rod_differentiable.state_arrays(initial), before, strict=True):
        np.testing.assert_array_equal(array.numpy(), original)
    m, s, x, u = _scene(device, requires_grad=False)
    actual = _run(m, s, x, u)
    np.testing.assert_allclose(actual.body_q.numpy(), expected.body_q.numpy(), atol=2e-7)
    np.testing.assert_allclose(actual.body_qd.numpy(), expected.body_qd.numpy(), atol=2e-5)


def test_target_array_access(test, device):
    """Preserve all taped target and state arrays through backward."""
    previous = wp.config.verify_autograd_array_access
    wp.config.verify_autograd_array_access = True
    try:
        model, solver, initial, targets = _scene(device)
        tape = wp.Tape()
        final = _run(model, solver, initial, targets, tape=tape)
        loss = wp.zeros(1, device=device, requires_grad=True)
        with tape:
            wp.launch(_objective, 1, inputs=[final.body_q, final.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        test.assertTrue(np.all(np.isfinite(targets.grad.numpy())))
    finally:
        wp.config.verify_autograd_array_access = previous


def test_contact_free_targets(test, device):
    """Reach unconstrained commands exactly and compute their actual velocities."""
    model, _, initial, targets = _scene(device)
    solver = SolverVBD(model, iterations=2, rigid_compliant_alm=True)
    final = _run(model, solver, initial, targets)
    np.testing.assert_allclose(final.body_q.numpy()[1], targets.numpy()[-1, 1], atol=1e-7)
    np.testing.assert_allclose(final.body_qd.numpy()[1, :3], [0.1, 0.05, 0.15], atol=1e-6)


def test_cpu_capture_rejected(test, device):
    """Prevent unsupported CPU graph replay from returning incorrect adjoints."""
    model, solver, initial, _ = _scene(device)
    output = model.state()
    with test.assertRaisesRegex(RuntimeError, "CPU graph capture"):
        with wp.ScopedCapture(device=device):
            solver.step(initial, output, None, None, 0.01)


def test_captured_validation(test, device):
    """Latch early target and contact errors through later successful queries."""
    model, solver, initial, _ = _scene(device)
    target = wp.clone(model.body_q)
    output = model.state()
    solver.step(initial, output, None, None, 0.01, kinematic_targets=target)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(initial, output, None, None, 0.01, kinematic_targets=target)
        # A valid second check must not clear the first check's status.
        solver._cosserat_differentiable.validate_targets(model.body_q, model.body_q.shape, output)
    invalid = model.body_q.numpy().copy()
    invalid[1, 3:] = 0
    target.assign(invalid)
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(ValueError, "finite"):
        solver.check_cosserat_status()
    target.assign(model.body_q)
    wp.capture_launch(capture.graph)
    solver.check_cosserat_status()

    contact = solver._cosserat_differentiable.contact
    poses = wp.clone(initial.body_q)
    with wp.ScopedCapture(device=device) as capture:
        contact.candidates(poses, validate=True)
        contact.candidates(initial.body_q, validate=True)
    overlap = initial.body_q.numpy().copy()
    overlap[0, 2] -= 0.1
    poses.assign(overlap)
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(ValueError, "strictly separated"):
        solver.check_cosserat_status()
    poses.assign(initial.body_q)
    wp.capture_launch(capture.graph)
    solver.check_cosserat_status()


def test_fused_guard_adjoint(test, device, fixed_geometry=False, kind="box"):
    """Match fused CCD values and all geometric adjoints to sixteen AD launches."""
    model, solver, initial, _ = _scene(device, requires_grad=not fixed_geometry, kind=kind)
    initial.body_q.requires_grad = True
    contact = solver._cosserat_differentiable.contact
    commands = initial.body_q.numpy().copy()
    commands[0, 0] += 0.02
    commands[1, 2] += 0.08
    end = wp.array(commands, dtype=wp.transform, device=device, requires_grad=True)
    arrays = [
        a
        for a in (initial.body_q, end, model.shape_transform, model.shape_scale, model.shape_margin)
        if a.requires_grad
    ]
    values, gradients = [], []
    for fused in (False, True):
        loss = wp.zeros(1, device=device, requires_grad=True)
        with wp.Tape() as tape:
            if fused:
                result = contact.limit(initial.body_q, end, requires_grad=True)
            else:
                data = contact.candidates(initial.body_q, end)
                fractions = wp.empty((data.shapes.size, contact.capacity), device=device, requires_grad=True)
                motion = wp.empty(fractions.shape, dtype=wp.vec2, device=device, requires_grad=True)
                wp.launch(
                    rod_contact._fractions,
                    fractions.shape,
                    inputs=[data, initial.body_q, end],
                    outputs=[motion, fractions],
                    device=device,
                )
                for _ in range(16):
                    following = wp.empty_like(fractions, requires_grad=True)
                    wp.launch(
                        rod_contact._advance_fractions,
                        fractions.shape,
                        inputs=[data, initial.body_q, end, motion, fractions],
                        outputs=[following],
                        device=device,
                    )
                    fractions = following
                indices = wp.empty(model.world_count + 1, dtype=wp.vec2i, device=device)
                wp.launch(
                    rod_contact._argmin,
                    indices.size,
                    inputs=[data, model.shape_world, fractions],
                    outputs=[indices],
                    device=device,
                    record_tape=False,
                )
                result = wp.empty_like(end, requires_grad=True)
                wp.launch(
                    rod_contact._apply_fraction,
                    result.size,
                    inputs=[initial.body_q, end, model.body_world, indices, fractions],
                    outputs=[result],
                    device=device,
                )
            wp.launch(_objective, 1, inputs=[result, initial.body_qd], outputs=[loss], device=device)
        tape.backward(loss)
        values.append(result.numpy().copy())
        gradients.append([a.grad.numpy().copy() for a in arrays])
        tape.zero()
    test.assertGreater(float(np.linalg.norm(values[0] - commands)), 1e-3)
    test.assertGreater(float(np.linalg.norm(gradients[0][1])), 1e-3)
    np.testing.assert_array_equal(values[0], values[1])
    for original, fused in zip(gradients[0], gradients[1], strict=True):
        np.testing.assert_allclose(fused, original, rtol=2e-5, atol=2e-6)


class TestRodGripperGradients(unittest.TestCase):
    pass


for function in (
    test_moving_tool_gradients,
    test_forward_replay_arithmetic,
    test_batched_tools,
    test_rotating_plane_guard,
    test_active_guard_gradients,
    test_translating_tool_sweep,
    test_target_validation_and_parity,
    test_target_array_access,
    test_contact_free_targets,
    test_fused_guard_adjoint,
):
    add_function_test(TestRodGripperGradients, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestRodGripperGradients, "test_moving_mesh_gradients", test_moving_mesh_gradients, devices=get_cuda_test_devices()
)
add_function_test(
    TestRodGripperGradients, "test_captured_validation", test_captured_validation, devices=get_cuda_test_devices()
)
add_function_test(
    TestRodGripperGradients,
    "test_cpu_capture_rejected",
    test_cpu_capture_rejected,
    devices=[device for device in get_test_devices() if device.is_cpu],
)
add_function_test(
    TestRodGripperGradients,
    "test_fused_fixed_geometry_adjoint",
    test_fused_guard_adjoint,
    devices=get_test_devices(),
    fixed_geometry=True,
)
add_function_test(
    TestRodGripperGradients,
    "test_fused_fixed_mesh_adjoint",
    test_fused_guard_adjoint,
    devices=get_cuda_test_devices(),
    fixed_geometry=True,
    kind="mesh",
)


if __name__ == "__main__":
    unittest.main()
