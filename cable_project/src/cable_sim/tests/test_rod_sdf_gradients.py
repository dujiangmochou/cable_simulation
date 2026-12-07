# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise environment distance fields and coincident-world contact batches."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rod_contact import RodContacts, contact_terms
from cable_sim.solvers.vbd.rod_sdf import SDFGrid, _grid, _soft_plane, _soft_samples, capsule_sdf
from cable_sim.tests.test_rod_contact_gradients import _objective, _run, _scene, _value
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _builder(kind, device=None):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=30, kd=0.03, mu=0.4, gap=0.015)
    if kind == "plane":
        builder.add_shape_plane(width=0, length=0, cfg=cfg)
    elif kind == "sphere":
        builder.add_shape_sphere(-1, xform=wp.transform(wp.vec3(0, 0, -0.12)), radius=0.12, cfg=cfg)
    elif kind == "box":
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0, 0, -0.08)), hx=0.1, hy=0.1, hz=0.08, cfg=cfg)
    elif kind == "cylinder":
        builder.add_shape_cylinder(-1, xform=wp.transform(wp.vec3(0, 0, -0.08)), radius=0.12, half_height=0.08, cfg=cfg)
    elif kind == "mesh":
        mesh = newton.Mesh.create_box(0.1, 0.1, 0.08, duplicate_vertices=False)
        mesh.build_sdf(device=device, max_resolution=16, texture_format="float32")
        builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0, 0, -0.08)), mesh=mesh, cfg=cfg)
    pose = wp.transform(
        wp.vec3(0.021, 0.027, 0.055), wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 0.8, 0.1)), 1.1)
    )
    body = builder.add_link(xform=pose, mass=0.2, inertia=wp.diag(wp.vec3(0.003)))
    builder.add_shape_capsule(body, radius=0.015, half_height=0.03, cfg=cfg)
    joint = builder.add_joint_rod(
        -1,
        body,
        parent_xform=pose,
        stretch_stiffness=0,
        shear_stiffness=0,
        bend_stiffness=0,
        twist_stiffness=0,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    builder.add_articulation([joint])
    return builder


def _environment(device, kind, *, worlds=1, shared=False):
    template = _builder(None if shared else kind, device=device)
    if worlds == 1:
        builder = template
    else:
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        if shared:
            builder.add_shape_plane(width=0, length=0, cfg=builder.ShapeConfig(ke=30, kd=0.03, mu=0.4, gap=0.015))
        for _ in range(worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=device, requires_grad=True)
    solver = SolverVBD(
        model,
        iterations=3,
        rigid_compliant_alm=True,
        cosserat_self_contact=True,
        rigid_body_contact_buffer_size=8,
        friction_epsilon=0.03,
    )
    initial = model.state()
    initial.body_qd.assign(np.tile([[0.1, 0.04, -0.1, 0.2, -0.1, 0.1]], (model.body_count, 1)).astype(np.float32))
    return model, solver, initial


def _check_gradients(test, device, kind, *, smoothing=0.0):
    model, solver, initial = _environment(device, kind)
    solver._cosserat_differentiable.contact.data.sdf_smoothing = smoothing
    candidates = solver._cosserat_differentiable.contact.candidates(initial.body_q)
    test.assertAlmostEqual(candidates.sdf_smoothing, smoothing)
    loss = wp.zeros(1, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        output = _run(model, solver, initial)
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    test.assertGreater(np.linalg.norm(model.shape_material_mu.grad.numpy()), 1e-7)
    rng = np.random.default_rng(8)
    for array, eps in (
        (initial.body_q, 5e-5),
        (initial.body_f, 2e-3),
        (model.shape_transform, 5e-5),
        (model.shape_scale, 5e-5),
        (model.shape_material_mu, 2e-3),
    ):
        base = array.numpy().copy()
        direction = rng.normal(size=base.shape).astype(np.float32)
        if array.dtype == wp.transform:
            direction[:, 3:] -= np.sum(direction[:, 3:] * base[:, 3:], axis=1)[:, None] * base[:, 3:]
        if array is model.shape_scale:
            direction[-1, 2] = 0
            if kind == "plane":
                direction[0] = 0
            if kind == "mesh":
                # Stay off the tied minimum-scale branch used by conservative scaling.
                direction[0] = direction[0, 0]
        direction /= np.linalg.norm(direction)
        ad = float(np.sum(array.grad.numpy() * direction))
        values = []
        for sign in (1, -1):
            array.assign(base + sign * eps * direction)
            values.append(_value(model, solver, initial))
        array.assign(base)
        fd = (values[0] - values[1]) / (2 * eps)
        test.assertAlmostEqual(ad, fd, delta=max(1e-3, abs(fd) * 0.03), msg=f"{kind}: {array.dtype}: AD {ad}, FD {fd}")
    expected = model.shape_material_mu.grad.numpy().copy()
    tape.zero()
    checkpoint_tape = wp.Tape()
    output = _run(model, solver, initial, tape=checkpoint_tape, checkpoint=2)
    with checkpoint_tape:
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    checkpoint_tape.backward(loss)
    np.testing.assert_allclose(model.shape_material_mu.grad.numpy(), expected, rtol=3e-4, atol=1e-5)


def test_analytic_sdf_gradients(test, device):
    """Check full-rollout state, geometry and friction derivatives for analytic obstacles."""
    for kind in ("plane", "sphere", "box", "cylinder"):
        _check_gradients(test, device, kind)


def test_mesh_sdf_gradients(test, device):
    """Build an authored mesh SDF and check its contact and replay gradients."""
    _check_gradients(test, device, "mesh")


@wp.kernel
def _witness(
    angle: wp.array[float],
    smoothing: float,
    grids: wp.array[SDFGrid],
    loss: wp.array[float],
    witness: wp.array[wp.vec3],
):
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi + angle[0])
    gap, normal, point = capsule_sdf(
        wp.transform(wp.vec3(0.0, 0.0, 0.02), rotation),
        wp.transform(wp.vec3(0.0, 0.0, -0.02)),
        0.02,
        0.008,
        0.0,
        int(newton.GeoType.BOX),
        wp.vec3(0.1, 0.1, 0.02),
        -1,
        wp.vec3(1.0),
        grids,
        16,
        smoothing,
    )
    loss[0] = gap + 0.4 * point[0] + 0.2 * normal[0]
    witness[0] = wp.vec3(gap, point[0], point[2])


def test_smooth_sdf_witness(test, device):
    """Remove the finite contact-point jump at parallel capsule/box contact and check its derivative."""
    with wp.ScopedDevice(device):
        angle = wp.array([0.0], dtype=float, requires_grad=True)
        grids = wp.empty(0, dtype=SDFGrid)
        loss = wp.zeros(1, requires_grad=True)
        witness = wp.empty(1, dtype=wp.vec3)

        def evaluate(value, smoothing):
            angle.assign([value])
            wp.launch(_witness, 1, inputs=[angle, smoothing, grids], outputs=[loss, witness])
            return float(loss.numpy()[0]), witness.numpy()[0].copy()

        hard = [evaluate(sign * 2e-6, 0.0)[1] for sign in (-1, 1)]
        smooth = [evaluate(sign * 2e-6, 0.0002)[1] for sign in (-1, 1)]
        test.assertGreater(abs(hard[0][1] - hard[1][1]), 0.03)
        test.assertLess(abs(smooth[0][1] - smooth[1][1]), 1e-5)
        for exact, softened in zip(hard, smooth, strict=True):
            test.assertLessEqual(softened[0], exact[0] + 1e-7)
            test.assertLessEqual(exact[0] - softened[0], 0.0002 * np.log(17) + 1e-7)
        angle.assign([0.0])
        with wp.Tape() as tape:
            wp.launch(_witness, 1, inputs=[angle, 0.0002, grids], outputs=[loss, witness])
        tape.backward(loss)
        ad = float(angle.grad.numpy()[0])
        fd = (evaluate(1e-4, 0.0002)[0] - evaluate(-1e-4, 0.0002)[0]) / 2e-4
        test.assertAlmostEqual(ad, fd, delta=max(1e-4, 0.02 * abs(fd)))
        tape.zero()
        for kind in ("plane", "box", "cylinder"):
            _check_gradients(test, device, kind, smoothing=0.0002)


@wp.kernel
def _parallel_pose(angle: wp.array[float], poses: wp.array[wp.transform]):
    poses[0] = wp.transform(
        wp.vec3(0.0, 0.0, 0.025), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.pi / 2.0 + angle[0])
    )


@wp.kernel
def _parallel_contact(
    data: RodContacts,
    poses: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    torque: wp.array[float],
    metric: wp.array[wp.mat33],
):
    _f, t, _ll, _al, aa = contact_terms(0, data, poses, poses, com, 0.005)
    torque[0] = t[1]
    metric[0] = aa


def test_smooth_sdf_rotation_metric(test, device):
    """Cover witness-motion curvature when the mean normal-force lever is zero."""
    with wp.ScopedDevice(device):
        model, solver, initial = _environment(device, "plane")
        model.shape_material_mu.zero_()
        contact = solver._cosserat_differentiable.contact
        contact.data.sdf_smoothing = 0.0002
        angle = wp.array([0.0], dtype=float, requires_grad=True)
        poses = wp.empty_like(initial.body_q, requires_grad=True)
        torque = wp.zeros(1, requires_grad=True)
        metric = wp.empty(1, dtype=wp.mat33, requires_grad=True)
        wp.launch(_parallel_pose, 1, inputs=[angle], outputs=[poses])
        data = contact.candidates(poses)
        with wp.Tape() as tape:
            wp.launch(_parallel_pose, 1, inputs=[angle], outputs=[poses])
            wp.launch(_parallel_contact, 1, inputs=[data, poses, model.body_com], outputs=[torque, metric])
        tape.backward(torque)
        derivative = float(angle.grad.numpy()[0])
        curvature = float(metric.numpy()[0, 1, 1])
        test.assertLess(derivative, -0.01)
        test.assertGreaterEqual(curvature, abs(derivative) * 0.999)
        test.assertLess(curvature, 3.1 * abs(derivative))
        values = []
        for sign in (1, -1):
            angle.assign([sign * 1e-4])
            wp.launch(_parallel_pose, 1, inputs=[angle], outputs=[poses])
            wp.launch(_parallel_contact, 1, inputs=[data, poses, model.body_com], outputs=[torque, metric])
            values.append(float(torque.numpy()[0]))
        test.assertAlmostEqual(derivative, (values[0] - values[1]) / 2e-4, delta=0.01 * abs(derivative))


@wp.kernel
def _grid_objective(grid: SDFGrid, points: wp.array[wp.vec3], output: wp.array[float]):
    value, gradient = _grid(grid, points[0])
    output[0] = value + wp.dot(wp.normalize(gradient), wp.vec3(0.2, -0.3, 0.1))


def test_grid_derivatives(test, device):
    """Differentiate interpolated normals and exterior tangential derivatives."""
    coordinates = np.meshgrid(*([np.linspace(0, 1, 4)] * 3), indexing="ij")
    x, y, z = coordinates
    values = z + 0.1 * x * y + 0.05 * y * z + 0.03 * x * y * z
    grid = SDFGrid()
    grid.values = wp.array(values.astype(np.float32), dtype=float, device=device)
    grid.lower, grid.upper, grid.inverse_spacing, grid.lipschitz = wp.vec3(0), wp.vec3(1), wp.vec3(3), 2.0
    for point in ([0.32, 0.23, 0.41], [1.2, 0.34, 0.5]):
        p = wp.array([point], dtype=wp.vec3, device=device, requires_grad=True)
        loss = wp.zeros(1, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(_grid_objective, 1, inputs=[grid, p], outputs=[loss], device=device)
        tape.backward(loss)
        gradient = p.grad.numpy()[0]
        for axis in range(3):
            values = []
            for sign in (1, -1):
                displaced = np.array(point, dtype=np.float32)
                displaced[axis] += sign * 1e-3
                p.assign([displaced])
                wp.launch(_grid_objective, 1, inputs=[grid, p], outputs=[loss], device=device)
                values.append(loss.numpy()[0])
            test.assertAlmostEqual(float(gradient[axis]), float((values[0] - values[1]) / 2e-3), delta=1e-4)


def test_batched_candidates(test, device):
    """Match segmented SAP to BVH and avoid shared-obstacle capacity growth with world count."""
    model, solver = _scene(device, worlds=8)
    contact = solver._cosserat_differentiable.contact
    actual = contact.candidates(model.body_q)
    contact.sap = None
    expected = contact.candidates(model.body_q)
    np.testing.assert_array_equal(actual.counts.numpy(), expected.counts.numpy())
    for i, count in enumerate(actual.counts.numpy()):
        np.testing.assert_array_equal(actual.neighbors.numpy()[i, :count], expected.neighbors.numpy()[i, :count])
    model, solver, initial = _environment(device, "plane", worlds=80, shared=True)
    contact = solver._cosserat_differentiable.contact
    data = contact.candidates(initial.body_q, validate=True)
    np.testing.assert_array_equal(data.counts.numpy()[1:], 1)
    test.assertEqual(data.counts.numpy()[0], 0)
    output = model.state()
    tape = wp.Tape()
    loss = wp.zeros(1, device=device, requires_grad=True)
    with tape:
        solver.step(initial, output, None, None, 0.01)
        wp.launch(_objective, 1, inputs=[output.body_q, output.body_qd], outputs=[loss], device=device)
    tape.backward(loss)
    np.testing.assert_array_equal(initial.body_q.grad.numpy()[1:], 0)
    np.testing.assert_array_equal(model.shape_material_mu.grad.numpy()[2:], 0)
    test.assertGreater(abs(model.shape_material_mu.grad.numpy()[0]), 1e-8)
    poses = output.body_q.numpy()
    np.testing.assert_allclose(poses, np.tile(poses[0], (80, 1)), atol=2e-6)


def test_sdf_sweep(test, device):
    """Stop a capsule that crosses a thin obstacle despite separated endpoints."""
    _model, solver, initial = _environment(device, "box")
    contact = solver._cosserat_differentiable.contact
    q0 = initial.body_q.numpy().copy()
    q0[0] = np.array(wp.transform(wp.vec3(-0.3, 0.0, -0.06), wp.quat_identity()))
    q1 = q0.copy()
    q1[0, 0] = 0.3
    start = wp.array(q0, dtype=wp.transform, device=device, requires_grad=True)
    end = wp.array(q1, dtype=wp.transform, device=device, requires_grad=True)
    result = contact.limit(start, end, requires_grad=True).numpy()
    # Independent box face at x=-0.1, capsule radius 0.015.
    test.assertLess(result[0, 0], -0.115)
    test.assertGreater(result[0, 0], q0[0, 0])


def test_finite_sdf_bounds(test, device):
    """Cull distant analytic fields without losing contacts from the soft-min clearance allowance."""
    for kind in ("box", "sphere", "cylinder"):
        model, solver, initial = _environment(device, kind)
        contact = solver._cosserat_differentiable.contact
        far = initial.body_q.numpy().copy()
        far[0, 0] += 2.0
        poses = wp.array(far, dtype=wp.transform, device=device)
        test.assertEqual(int(contact.candidates(poses).counts.numpy().sum()), 0)
        contact._finite_environment_bounds = False
        test.assertGreater(int(contact.candidates(poses).counts.numpy().sum()), 0)
        reference = _run(model, solver, initial)
        contact._finite_environment_bounds = True
        actual = _run(model, solver, initial)
        np.testing.assert_array_equal(actual.body_q.numpy(), reference.body_q.numpy())
        np.testing.assert_array_equal(actual.body_qd.numpy(), reference.body_qd.numpy())

    model, solver, initial = _environment(device, "box")
    contact = solver._cosserat_differentiable.contact
    contact.data.sdf_smoothing = 0.0002
    # At a flat face, all samples attain the same distance. This contact lies
    # outside the old AABB but inside the conservatively softened clearance.
    height = 0.015 + 0.03 + 0.03 / 16 + 0.5 * 0.0002 * np.log(17)
    pose = wp.transform(wp.vec3(0, 0, height), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    initial.body_q.assign(np.asarray([pose], dtype=np.float32))
    initial.body_qd.zero_()
    test.assertGreater(int(contact.candidates(initial.body_q).counts.numpy().sum()), 0)
    forces = wp.empty(model.body_count, dtype=wp.spatial_vector, device=device)
    solver.step(initial, model.state(), None, None, 0.01, cosserat_contact_wrenches=forces)
    test.assertGreater(float(forces.numpy()[0, 2]), 1e-7)


@wp.kernel
def _plane_reference(
    p: wp.array[wp.vec3],
    q: wp.array[wp.vec3],
    grids: wp.array[SDFGrid],
    fast: bool,
    intervals: int,
    temperature: float,
    values: wp.array[wp.vec4],
    loss: wp.array[float],
):
    i = wp.tid()
    value, _gradient, point = float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if fast:
        value, _gradient, point = _soft_plane(p[i], q[i], intervals, temperature)
    else:
        value, _gradient, point = _soft_samples(
            int(newton.GeoType.PLANE), wp.vec3(0.0), p[i], q[i], -1, wp.vec3(1.0), grids, intervals, temperature
        )
    values[i] = wp.vec4(value, point[0], point[1], point[2])
    loss[i] = value + 0.04 * point[0] + 0.02 * point[2]


def test_analytic_soft_plane(test, device):
    """Match explicit sampling values, witness points and adjoints across the series branch."""
    with wp.ScopedDevice(device):
        for intervals in (4, 16, 64):
            slopes = np.array([0, 1e-5, 0.01, 0.499, 0.501, 2, 10, 200], dtype=np.float32)
            slopes = np.r_[slopes, -slopes[1:]] * (intervals / (intervals + 1)) * 0.0001
            a = np.column_stack((np.full(len(slopes), -0.01), np.zeros(len(slopes)), 0.004 - slopes / 2))
            b = np.column_stack((np.full(len(slopes), 0.01), np.zeros(len(slopes)), 0.004 + slopes / 2))
            grids = wp.empty(0, dtype=SDFGrid)
            results = []
            for fast in (False, True):
                p = wp.array(a, dtype=wp.vec3, requires_grad=True)
                q = wp.array(b, dtype=wp.vec3, requires_grad=True)
                values = wp.empty(len(a), dtype=wp.vec4)
                loss = wp.empty(len(a), dtype=float, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(
                        _plane_reference, len(a), inputs=[p, q, grids, fast, intervals, 0.0001], outputs=[values, loss]
                    )
                tape.backward(grads={loss: wp.ones_like(loss)})
                results.append((values.numpy(), p.grad.numpy(), q.grad.numpy()))
                tape.zero()
            for reference, actual in zip(*results, strict=True):
                np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=2e-6)
            test.assertTrue(np.all(np.isfinite(results[1][1])))


class TestRodSDFGradients(unittest.TestCase):
    pass


for function in (
    test_smooth_sdf_witness,
    test_smooth_sdf_rotation_metric,
    test_analytic_sdf_gradients,
    test_grid_derivatives,
    test_batched_candidates,
    test_sdf_sweep,
    test_finite_sdf_bounds,
    test_analytic_soft_plane,
):
    add_function_test(TestRodSDFGradients, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestRodSDFGradients, "test_mesh_sdf_gradients", test_mesh_sdf_gradients, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
