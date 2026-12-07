# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise migrated Cosserat elasticity, plastic history, and VBD integration."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD
from cable_sim.solvers.vbd.rigid_vbd_kernels import evaluate_cosserat_rod_force_hessian
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial, cable_angular_return
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _builder(*, kinematic=False, attributes=None, enabled=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=kinematic)
    attrs = {"vbd:cosserat_enabled": enabled}
    attrs.update({f"vbd:cosserat_{k}": v for k, v in (attributes or {}).items()})
    joint = builder.add_joint_rod(
        -1,
        body,
        stretch_stiffness=13.0,
        shear_stiffness=17.0,
        bend_stiffness=19.0,
        twist_stiffness=23.0,
        custom_attributes=attrs,
    )
    builder.add_articulation([joint])
    return builder


def _model_solver(device, *, iterations=3, alm=True, **kwargs):
    builder = _builder(**kwargs)
    builder.color()
    model = builder.finalize(device=device)
    return model, SolverVBD(model, iterations=iterations, rigid_compliant_alm=alm)


def _prescribe(model, solver, rotation, *, translation=(0.0, 0.0, 0.0)):
    state = model.state()
    angle = np.linalg.norm(rotation)
    q = (
        wp.quat_identity()
        if angle == 0
        else wp.quat_from_axis_angle(wp.vec3(np.asarray(rotation) / angle), float(angle))
    )
    poses = state.body_q.numpy()
    poses[0] = np.array(wp.transform(wp.vec3(translation), q))
    state.body_q.assign(poses)
    out = model.state()
    solver.step(state, out, None, None, 0.01)
    return out


@wp.kernel
def _evaluate(
    poses: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    force: wp.array[wp.vec3],
    blocks: wp.array[wp.mat33],
):
    i = wp.tid()
    f, t, ll, al, aa = evaluate_cosserat_rod_force_hessian(
        i, 0, poses, previous, rest, com, enabled, parents, children, xp, xc, material, 0.01
    )
    force[2 * i] = f
    force[2 * i + 1] = t
    blocks[3 * i] = ll
    blocks[3 * i + 1] = al
    blocks[3 * i + 2] = aa


def _forces(model, solver, state):
    f = wp.empty(model.body_count * 2, dtype=wp.vec3, device=model.device)
    h = wp.empty(model.body_count * 3, dtype=wp.mat33, device=model.device)
    wp.launch(
        _evaluate,
        dim=model.body_count,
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
            solver._cosserat,
        ],
        outputs=[f, h],
        device=model.device,
    )
    return f.numpy(), h.numpy()


@wp.kernel
def _return_map(
    trial: wp.array[wp.vec3],
    thresholds: wp.array[wp.vec3],
    hardening: wp.array[wp.vec3],
    axes: wp.array[wp.vec3],
    flow: float,
    result: wp.array[wp.vec4],
):
    i = wp.tid()
    result[i] = cable_angular_return(trial[i], thresholds[i], hardening[i], 0.2, 0.1, axes[i], flow)


def test_six_elastic_directions(test, device):
    """Resolve each shear and bend stiffness independently and retain finite pure-axis angles."""
    model, solver = _model_solver(
        device,
        kinematic=True,
        attributes={
            "linear_stiffness": wp.vec3(11.0, 23.0, 37.0),
            "angular_stiffness": wp.vec3(41.0, 53.0, 67.0),
        },
    )
    for axis in range(3):
        offset = np.eye(3)[axis] * 0.04
        state = _prescribe(model, solver, np.zeros(3), translation=offset)
        f, h = _forces(model, solver, state)
        np.testing.assert_allclose(f[0], -np.array([23.0, 37.0, 11.0]) * offset, atol=1e-6)
        np.testing.assert_allclose(h[0], np.diag([23.0, 37.0, 11.0]), atol=1e-6)
        rotation = np.eye(3)[axis] * 0.9
        state = _prescribe(model, solver, rotation)
        f, h = _forces(model, solver, state)
        np.testing.assert_allclose(f[1], -np.array([41.0, 53.0, 67.0]) * rotation, atol=2e-5)
        test.assertGreater(np.linalg.eigvalsh(h[2]).min(), 0.0)
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), 0.0)


def test_directional_return(test, device):
    """Enforce the updated ellipsoid under mixed loading and preserve disabled and elastic branches."""
    rng = np.random.default_rng(42)
    trial = rng.uniform(-0.8, 0.8, (32, 3)).astype(np.float32)
    thresholds = rng.uniform(0.05, 0.2, (32, 3)).astype(np.float32)
    hardening = rng.uniform(0.0, 1.0, (32, 3)).astype(np.float32)
    axes = rng.uniform(0.0, 0.05, (32, 3)).astype(np.float32)

    def run(t, y, flow=1.0):
        arrays = [wp.array(v, dtype=wp.vec3, device=device) for v in (t, y, hardening, axes)]
        result = wp.empty(32, dtype=wp.vec4, device=device)
        wp.launch(_return_map, dim=32, inputs=[*arrays, flow], outputs=[result], device=device)
        return result.numpy()

    mapped = run(trial, thresholds)
    delta = trial - mapped[:, :3]
    radii = thresholds + 0.2 * (0.1 + np.linalg.norm(delta, axis=1, keepdims=True))
    radii += hardening * (axes + np.abs(delta))
    np.testing.assert_allclose(np.sum((mapped[:, :3] / radii) ** 2, axis=1), 1.0, atol=1e-6)
    test.assertTrue(np.all(np.sum(mapped[:, :3] * delta, axis=1) >= 0.0))
    np.testing.assert_allclose(trial - run(trial, thresholds, 0.25)[:, :3], 0.25 * delta, atol=1e-7)
    np.testing.assert_array_equal(run(trial * 0.001, thresholds)[:, :3], trial * 0.001)
    np.testing.assert_array_equal(run(trial, np.zeros_like(thresholds))[:, :3], trial)
    thresholds[:, 2] = 0
    np.testing.assert_array_equal(run(trial, thresholds)[:, 2], trial[:, 2])


def test_history_loading(test, device):
    """Commit plastic flow once per step and retain directional history through unloading and reversal."""
    histories = []
    for iterations, alm in ((1, False), (9, True)):
        model, solver = _model_solver(
            device,
            iterations=iterations,
            alm=alm,
            kinematic=True,
            attributes={
                "yield_angles": wp.vec3(0.1, 0.25, 0.0),
                "hardening": wp.vec3(0.3, 0.1, 0.0),
            },
        )
        _prescribe(model, solver, [0.5, 0, 0])
        p = solver.rod_plastic_strain.numpy().copy()
        np.testing.assert_allclose(p[0], [0.4 / 1.3, 0, 0], atol=1e-7)
        _prescribe(model, solver, [0.45, 0, 0])
        np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), p)
        _prescribe(model, solver, p[0])
        np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), p)
        _prescribe(model, solver, [-0.5, 0, 0])
        test.assertLess(solver.rod_plastic_strain.numpy()[0, 0], 0)
        test.assertGreater(solver.rod_plastic_measure.numpy()[0], p[0, 0])
        histories.append(solver.rod_plastic_strain.numpy())
    np.testing.assert_allclose(histories[0], histories[1], atol=1e-7)


def test_optional_twist_and_equilibrium(test, device):
    """Keep default twist elastic and release an explicitly plastic rod at its residual equilibrium."""
    model, solver = _model_solver(device, kinematic=True, attributes={"yield_angles": wp.vec3(0.1, 0.25, 0.0)})
    _prescribe(model, solver, [0, 0, 0.5])
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), 0)
    model.vbd.cosserat_yield_angles.assign([[0.1, 0.25, 0.15]])
    model.vbd.cosserat_hardening.assign([[0.3, 0.1, 0.4]])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    _prescribe(model, solver, [0, 0, 0.5])
    np.testing.assert_allclose(solver.rod_plastic_strain.numpy(), [[0, 0, 0.25]], atol=1e-7)
    model.body_flags.fill_(int(newton.BodyFlags.DYNAMIC))
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    state = _prescribe(model, solver, [0, 0, 0.25])
    expected = state.body_q.numpy().copy()
    state.body_qd.zero_()
    solver.reset(state, flags=0)
    # reset intentionally erases plastic history; restore a saved episode snapshot.
    solver.rod_plastic_strain.assign([[0, 0, 0.25]])
    out = model.state()
    for _ in range(8):
        solver.step(state, out, None, None, 0.01)
        state, out = out, state
    np.testing.assert_allclose(state.body_q.numpy(), expected, atol=2e-6)


def test_inherit_refresh_disable(test, device):
    """Refresh inherited coefficients without losing history and freeze plasticity on disabled joints."""
    model, solver = _model_solver(device, kinematic=True, attributes={"yield_angles": wp.vec3(0.1, 0.2, 0)})
    np.testing.assert_allclose(solver._cosserat.linear_stiffness.numpy(), [[13, 17, 17]])
    np.testing.assert_allclose(solver._cosserat.angular_stiffness.numpy(), [[19, 19, 23]])
    _prescribe(model, solver, [0.5, 0, 0])
    p = solver.rod_plastic_strain.numpy().copy()
    pointer = solver.rod_plastic_strain.ptr
    model.joint_target_ke.assign([31, 37, 41, 43])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    test.assertEqual(pointer, solver.rod_plastic_strain.ptr)
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), p)
    np.testing.assert_allclose(solver._cosserat.angular_stiffness.numpy(), [[41, 41, 43]])
    model.joint_enabled.fill_(False)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    state = _prescribe(model, solver, [-1, 0, 0])
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), p)
    f, h = _forces(model, solver, state)
    np.testing.assert_array_equal(f, 0)
    np.testing.assert_array_equal(h, 0)


def test_world_reset(test, device):
    """Replicate material authoring and selectively reset independent world and global histories."""
    scene = _builder(kinematic=True, attributes={"yield_angles": wp.vec3(0.1, 0.2, 0)})
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(2):
        builder.add_world(scene)
    builder.add_builder(scene)
    builder.color()
    model = builder.finalize(device=device)
    solver = SolverVBD(model, rigid_compliant_alm=True)
    state, out = model.state(), model.state()
    poses = state.body_q.numpy()
    poses[:, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.4))
    state.body_q.assign(poses)
    solver.step(state, out, None, None, 0.01)
    np.testing.assert_allclose(solver.rod_plastic_strain.numpy()[:, 0], 0.3, atol=1e-7)
    mask = wp.array([True, False, False], dtype=bool, device=device)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            solver.reset(out, mask, flags=0)
        wp.capture_launch(capture.graph)
    else:
        solver.reset(out, mask, flags=0)
    np.testing.assert_allclose(solver.rod_plastic_strain.numpy()[:, 0], [0, 0.3, 0.3], atol=1e-7)
    solver.reset(out, wp.array([False, False, True], dtype=bool, device=device), flags=0)
    np.testing.assert_allclose(solver.rod_plastic_measure.numpy(), [0, 0.3, 0], atol=1e-7)
    solver.reset(out)
    np.testing.assert_array_equal(solver.rod_plastic_measure_axes.numpy(), 0)


def test_dynamic_release_and_graph(test, device):
    """Exercise repeated dynamic elastic steps, including a captured CUDA rollout."""
    model, solver = _model_solver(device, attributes={"angular_damping": wp.vec3(2.0)})
    state, out = model.state(), model.state()
    state.body_q.assign([wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.4))])
    solver.step(state, out, None, None, 0.01)
    state, out = out, state
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, out, None, None, 0.01)
            solver.step(out, state, None, None, 0.01)
        for _ in range(30):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(60):
            solver.step(state, out, None, None, 0.01)
            state, out = out, state
    test.assertLess(abs(state.body_q.numpy()[0, 3]), 0.15)
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy(), 0)


def test_mixed_der_cosserat(test, device):
    """Preserve an upstream DER joint while a neighboring Cosserat joint yields."""
    builder = _builder(enabled=False)
    builder.add_builder(
        _builder(
            attributes={
                "yield_angles": wp.vec3(0.1, 0.2, 0),
                "linear_stiffness": wp.vec3(2, 3, 4),
            }
        )
    )
    builder.color()
    model = builder.finalize(device=device)
    solver = SolverVBD(model, iterations=3, rigid_compliant_alm=True)
    ref_model, ref_solver = _model_solver(device, enabled=False)
    state, out = model.state(), model.state()
    poses = state.body_q.numpy()
    poses[:, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.5))
    state.body_q.assign(poses)
    solver.step(state, out, None, None, 0.01)
    ref = _prescribe(ref_model, ref_solver, [0.5, 0, 0])
    np.testing.assert_allclose(out.body_q.numpy()[0], ref.body_q.numpy()[0], atol=1e-7)
    np.testing.assert_array_equal(solver.rod_plastic_strain.numpy()[0], 0)
    test.assertGreater(solver.rod_plastic_strain.numpy()[1, 0], 0.35)
    np.testing.assert_allclose(solver.body_structural_k.numpy(), [17, 4], atol=1e-7)
    model.vbd.cosserat_linear_stiffness.assign([[-1, -1, -1], [5, 6, 7]])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_allclose(solver.body_structural_k.numpy(), [17, 7], atol=1e-7)


def test_plastic_graph_replay(test, device):
    """Advance partial plastic returns on every graph replay with stable history buffers."""
    model, solver = _model_solver(
        device,
        kinematic=True,
        attributes={
            "yield_angles": wp.vec3(0.1, 0.2, 0),
            "flow": 0.25,
        },
    )
    state = _prescribe(model, solver, [0.5, 0, 0])
    out = model.state()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, out, None, None, 0.01)
        for _ in range(6):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(6):
            solver.step(state, out, None, None, 0.01)
    expected = 0.4 * (1.0 - 0.75**7)
    np.testing.assert_allclose(solver.rod_plastic_strain.numpy()[0], [expected, 0, 0], atol=1e-7)


class TestRodCosserat(unittest.TestCase):
    def test_invalid_material(self):
        """Reject invalid coefficients, unsupported features, and live mode changes."""
        for attrs in (
            {"yield_angles": wp.vec3(-0.1)},
            {"linear_stiffness": wp.vec3(-2)},
            {"angular_damping": wp.vec3(float("nan"))},
            {"flow": 1.2},
        ):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                _model_solver("cpu", attributes=attrs)
        builder = _builder()
        builder.color()
        model = builder.finalize(device="cpu", requires_grad=True)
        SolverVBD(model, rigid_compliant_alm=True)
        model, solver = _model_solver("cpu")
        model.vbd.cosserat_enabled.fill_(False)
        with self.assertRaisesRegex(ValueError, "new SolverVBD"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)


for _test in (
    test_six_elastic_directions,
    test_directional_return,
    test_history_loading,
    test_optional_twist_and_equilibrium,
    test_inherit_refresh_disable,
    test_world_reset,
    test_dynamic_release_and_graph,
    test_mixed_der_cosserat,
    test_plastic_graph_replay,
):
    add_function_test(TestRodCosserat, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
