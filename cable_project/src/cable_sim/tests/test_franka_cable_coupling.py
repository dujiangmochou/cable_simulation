# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test same-step articulated contact and complete checkpoint state transfer."""

import unittest
from contextlib import nullcontext

import numpy as np
import warp as wp

import newton
from cable_sim.examples.cable._franka_coupling import (
    CapturedCouplingSegment,
    FrankaCableCoupling,
    _aitken,
    _transfer,
    checkpointed_rollout,
)
from cable_sim.solvers import SolverFeatherstone, SolverVBD
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.kernel
def _control(parameter: wp.array[float], forces: wp.array[float]):
    i = wp.tid()
    forces[i] = parameter[0] * (1.0 if i == 0 else -1.0)


@wp.kernel
def _loss(q: wp.array[float], poses: wp.array[wp.transform], loss: wp.array[wp.float64]):
    wp.atomic_add(loss, 0, wp.float64(q[0]) + wp.float64(poses[2][2]))


@wp.kernel
def _terminal_pose_loss(poses: wp.array[wp.transform], loss: wp.array[wp.float64]):
    wp.atomic_add(loss, 0, wp.float64(poses[0][1]))


def _scene(device, *, anchor_memory=True):
    robot = newton.ModelBuilder(gravity=(0, 0, 0))
    cable = newton.ModelBuilder(gravity=(0, 0, -2))
    SolverVBD.register_custom_attributes(cable)
    cfg = cable.ShapeConfig(density=0, ke=100, kd=0, mu=0.6, gap=0.004)
    for sign in (-1, 1):
        pose = wp.transform(wp.vec3(0, sign * 0.018, 0))
        body = robot.add_link(xform=pose, mass=0.1, inertia=wp.diag(wp.vec3(0.001)))
        joint = robot.add_joint_prismatic(-1, body, parent_xform=pose, axis=newton.Axis.Y, armature=0.1)
        robot.add_articulation([joint])
        proxy = cable.add_link(xform=pose, is_kinematic=True)
        cable.add_shape_capsule(proxy, radius=0.008, half_height=0.2, cfg=cfg)
    pose = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2))
    rod = cable.add_link(xform=pose, mass=0.02, inertia=wp.diag(wp.vec3(1e-5)))
    cable.add_shape_capsule(rod, radius=0.008, half_height=0.015, cfg=cfg)
    joint = cable.add_joint_rod(
        -1,
        rod,
        parent_xform=pose,
        stretch_stiffness=0,
        shear_stiffness=0,
        bend_stiffness=0,
        twist_stiffness=0,
        custom_attributes={"vbd:cosserat_enabled": True},
    )
    cable.add_articulation([joint])
    cable.color()
    rm, cm = robot.finalize(device=device), cable.finalize(device=device)
    rs = SolverFeatherstone(rm)
    cs = SolverVBD(
        cm,
        iterations=4,
        rigid_compliant_alm=True,
        cosserat_self_contact=True,
        cosserat_static_friction=True,
        cosserat_friction_anchor_memory=anchor_memory,
    )
    coupling = FrankaCableCoupling(rm, cm, rs, cs, iterations=5)
    initial = rm.state(requires_grad=True), cm.state(requires_grad=True)
    cs.reset(initial[1], flags=0)
    return coupling, initial


def test_same_substep_feedback(test, device):
    """React immediately to contact and commit friction history only once."""
    with wp.ScopedDevice(device):
        coupling, (robot, cable) = _scene(device)
        before = [a.numpy().copy() for a in coupling.arrays(robot, cable)]
        control = coupling.robot_model.control()
        result, cable_out, reactions, targets, residual = coupling.step(robot, cable, control, 0.005)
        # A zero delayed-force buffer would leave both joints stationary.
        test.assertGreater(abs(float(result.joint_q.numpy()[0])), 1e-5)
        test.assertGreater(float(np.linalg.norm(reactions.numpy()[:2, :3])), 0.01)
        test.assertLess(float(np.linalg.norm(residual.numpy()[:2, :3])), 0.002)
        once = coupling.cable_model.state()
        coupling.cable_solver.step(cable, once, None, None, 0.005, kinematic_targets=targets)
        for actual, expected in zip(
            coupling.arrays(result, cable_out)[3:], coupling.arrays(result, once)[3:], strict=True
        ):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        for actual, expected in zip(coupling.arrays(robot, cable), before, strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected)


def test_wrench_reference_point(test, device):
    """Preserve the moment about the world origin when the reference COM moves."""
    with wp.ScopedDevice(device):
        com = wp.array([wp.vec3(0.03, -0.01, 0.02)], dtype=wp.vec3)
        source = wp.array(
            [wp.transform(wp.vec3(0.2, 0.1, 0.3), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.4))], dtype=wp.transform
        )
        reference = wp.array([wp.transform(wp.vec3(0.15, 0.08, 0.25))], dtype=wp.transform)
        wrench = wp.array([[2.0, -3.0, 1.0, 0.1, 0.2, -0.3]], dtype=wp.spatial_vector)
        result = wp.empty_like(wrench)
        wp.launch(_transfer, 1, inputs=[wrench, source, reference, com], outputs=[result])
        before, after = wrench.numpy()[0], result.numpy()[0]
        source_com = np.asarray(wp.transform_point(wp.transform(*source.numpy()[0]), wp.vec3(com.numpy()[0])))
        reference_com = np.asarray(wp.transform_point(wp.transform(*reference.numpy()[0]), wp.vec3(com.numpy()[0])))
        np.testing.assert_array_equal(before[:3], after[:3])
        np.testing.assert_allclose(
            before[3:] + np.cross(source_com, before[:3]), after[3:] + np.cross(reference_com, after[:3]), atol=1e-7
        )


def test_relaxation_gradient(test, device):
    """Differentiate the adaptive coefficient through its dynamic residual reduction."""
    with wp.ScopedDevice(device):
        base = np.array([[2.0, -1.0, 0, 0, 0, 0]], dtype=np.float32)
        previous = wp.array(base, dtype=wp.spatial_vector, requires_grad=True)
        current = wp.array([[0.6, -0.8, 0, 0, 0, 0]], dtype=wp.spatial_vector)
        old_weight = wp.array([0.5], dtype=float)
        weight = wp.zeros(1, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_aitken, 1, inputs=[previous, current, old_weight, 1, 0.1, 1.0], outputs=[weight])
        tape.backward(weight)
        ad = previous.grad.numpy()[0, 0]
        values = []
        for sign in (-1, 1):
            perturbed = base.copy()
            perturbed[0, 0] += sign * 0.001
            previous.assign(perturbed)
            wp.launch(_aitken, 1, inputs=[previous, current, old_weight, 1, 0.1, 1.0], outputs=[weight])
            values.append(float(weight.numpy()[0]))
        fd = (values[1] - values[0]) / 0.002
        test.assertGreater(abs(fd), 0.01)
        test.assertAlmostEqual(float(ad), fd, delta=1e-4)
        tape.zero()


def test_stiff_contact_relaxation(test, device):
    """An optimal weight below 0.1 stabilizes a stiff scalar contact response."""
    with wp.ScopedDevice(device):
        previous = wp.array([[1, 0, 0, 0, 0, 0]], dtype=wp.spatial_vector)
        current = wp.array([[-19, 0, 0, 0, 0, 0]], dtype=wp.spatial_vector)
        old_weight = wp.array([0.5], dtype=float)
        weight = wp.zeros(1, dtype=float)
        wp.launch(_aitken, 1, inputs=[previous, current, old_weight, 1, 0.001, 1.0], outputs=[weight])
        alpha = float(weight.numpy()[0])
        test.assertLess(abs(-19 + alpha * 40 * 19), 1e-5)
        wp.launch(_aitken, 1, inputs=[previous, current, old_weight, 1, 0.1, 1.0], outputs=[weight])
        alpha = float(weight.numpy()[0])
        test.assertGreater(abs(-19 + alpha * 40 * 19), 19)


def test_coupled_checkpoint_gradient(test, device, anchor_memory=True, capture=False):
    """Match replay to full tapes and finite differences without detaching robot or friction states."""
    with wp.ScopedDevice(device):
        coupling, initial = _scene(device, anchor_memory=anchor_memory)
        captured_segments = {}

        def evaluate(value, *, backward=False, interval=None):
            parameter = wp.array([value], dtype=float, requires_grad=backward)

            def advance(state, begin, end, tape, parameters=None):
                robot, cable = state
                loss = wp.zeros(1, dtype=wp.float64, requires_grad=tape is not None)
                with tape if tape is not None else nullcontext():
                    for _ in range(begin, end):
                        control = coupling.robot_model.control()
                        control.joint_f = wp.empty_like(control.joint_f, requires_grad=tape is not None)
                        wp.launch(
                            _control,
                            2,
                            inputs=[parameter if parameters is None else parameters[0]],
                            outputs=[control.joint_f],
                        )
                        robot, cable, _, _, _ = coupling.step(
                            robot, cable, control, 0.005, requires_grad=tape is not None
                        )
                        wp.launch(_loss, 1, inputs=[robot.joint_q, cable.body_q], outputs=[loss])
                return (robot, cable), loss

            tape = wp.Tape() if backward else None
            if interval is None:
                final, loss = advance(initial, 0, 7, tape)
            else:
                captured = None
                if capture:

                    def get_segment(count):
                        if count not in captured_segments:
                            captured_segments[count] = CapturedCouplingSegment(
                                coupling,
                                initial,
                                [parameter],
                                lambda state, tape, parameters: advance(state, 0, count, tape, parameters),
                            )
                        return captured_segments[count]

                    captured = get_segment, lambda segment, begin, end: None
                final, loss = checkpointed_rollout(
                    coupling,
                    initial,
                    advance,
                    [parameter],
                    steps=7,
                    checkpoint_interval=interval,
                    tape=tape,
                    captured=captured,
                    verify_replay=True,
                )
            with tape if backward else nullcontext():
                wp.launch(_terminal_pose_loss, 1, inputs=[final[0].body_q], outputs=[loss])
            gradients = None
            if backward:
                for repeat in range(2):
                    tape.backward(loss)
                    current = [
                        parameter.grad.numpy().copy(),
                        *[a.grad.numpy().copy() for a in coupling.arrays(*initial)],
                    ]
                    if repeat:
                        for a, b in zip(current, gradients, strict=True):
                            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
                    gradients = current
                    tape.zero()
            return float(loss.numpy()[0]), gradients, [a.numpy().copy() for a in coupling.arrays(*final)]

        value, gradient, final = evaluate(0.3, backward=True)
        fd = (evaluate(0.303)[0] - evaluate(0.297)[0]) / 0.006
        test.assertGreater(abs(float(gradient[0][0])), 1e-5)
        test.assertAlmostEqual(float(gradient[0][0]), fd, delta=max(2e-5, 0.02 * abs(fd)))
        for interval in (1, 3, 10):
            replay_value, replay_gradient, replay_final = evaluate(0.3, backward=True, interval=interval)
            test.assertAlmostEqual(value, replay_value, delta=1e-9)
            for a, b in zip(final, replay_final, strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(gradient, replay_gradient, strict=True):
                np.testing.assert_allclose(a, b, rtol=5e-4, atol=3e-6)


class TestFrankaCableCoupling(unittest.TestCase):
    pass


for function in (
    test_same_substep_feedback,
    test_wrench_reference_point,
    test_relaxation_gradient,
    test_stiff_contact_relaxation,
    test_coupled_checkpoint_gradient,
):
    add_function_test(TestFrankaCableCoupling, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestFrankaCableCoupling,
    "test_coupled_velocity_checkpoint_gradient",
    test_coupled_checkpoint_gradient,
    devices=get_test_devices(),
    anchor_memory=False,
)
for anchor_memory in (False, True):
    add_function_test(
        TestFrankaCableCoupling,
        "test_captured_checkpoint_gradient" + ("_anchor_memory" if anchor_memory else "_velocity"),
        test_coupled_checkpoint_gradient,
        devices=get_cuda_test_devices(),
        anchor_memory=anchor_memory,
        capture=True,
    )


if __name__ == "__main__":
    unittest.main()
