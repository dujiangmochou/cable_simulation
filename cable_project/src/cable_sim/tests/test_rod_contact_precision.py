# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check local contact arithmetic independently of world translation."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim.solvers.vbd.rigid_vbd_kernels import evaluate_cosserat_rod_force_hessian
from cable_sim.solvers.vbd.rod_contact import _point_velocity
from cable_sim.solvers.vbd.rod_cosserat import CosseratRodMaterial
from cable_sim.solvers.vbd.rod_sdf import SDFGrid, capsule_sdf
from cable_sim.tests.test_rod_cosserat_gradients import _initial, _scene
from newton.tests.unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _stationary_velocity(poses: wp.array[wp.transform], points: wp.array[wp.vec3], velocity: wp.array[wp.vec3]):
    i = wp.tid()
    velocity[i] = _point_velocity(poses, poses, i, points[i], 1.0 / 360.0)


@wp.kernel
def _distance(poses: wp.array[wp.transform], grids: wp.array[SDFGrid], gap: wp.array[float], normal: wp.array[wp.vec3]):
    value, gradient, _point = capsule_sdf(
        poses[0],
        poses[1],
        0.04,
        0.008,
        0.0,
        newton.GeoType.BOX,
        wp.vec3(0.03, 0.02, 0.015),
        -1,
        wp.vec3(1.0),
        grids,
        16,
        0.0002,
    )
    gap[0] = value
    normal[0] = gradient


@wp.kernel
def _elastic_wrench(
    poses: wp.array[wp.transform],
    rest: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    enabled: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    material: CosseratRodMaterial,
    wrench: wp.array[wp.spatial_vector],
):
    force, torque, _ll, _al, _aa = evaluate_cosserat_rod_force_hessian(
        2, 2, poses, poses, rest, com, enabled, parents, children, xp, xc, material, 0.01
    )
    wrench[0] = wp.spatial_vector(force, torque)


def test_stationary_point_velocity(test, device):
    """An unchanged rotated body must have exactly zero contact-point velocity."""
    with wp.ScopedDevice(device):
        poses = []
        points = []
        for shift in (0.0, 1.0, 8.0):
            pose = wp.transform(wp.vec3(shift, -2.0 * shift, 3.0 * shift), wp.normalize(wp.quat(0.2, -0.3, 0.4, 0.8)))
            poses.append(pose)
            points.append(wp.transform_point(pose, wp.vec3(0.031, -0.017, 0.023)))
        velocity = wp.empty(3, dtype=wp.vec3)
        wp.launch(
            _stationary_velocity,
            3,
            inputs=[wp.array(poses, dtype=wp.transform), wp.array(points, dtype=wp.vec3)],
            outputs=[velocity],
        )
        np.testing.assert_array_equal(velocity.numpy(), 0.0)


def test_sdf_translation_invariance(test, device):
    """Representable common translations preserve the clearance and its VJP."""
    with wp.ScopedDevice(device):
        base = np.array(
            [
                [0.15625, 0.28125, 0.40625, *wp.normalize(wp.quat(0.1, 0.3, -0.2, 0.9))],
                [0.125, 0.25, 0.375, *wp.normalize(wp.quat(-0.2, 0.1, 0.3, 0.9))],
            ],
            dtype=np.float32,
        )
        reference = None
        for shift in (np.zeros(3), np.array([8, -16, 32])):
            values = base.copy()
            values[:, :3] += shift
            poses = wp.array(values, dtype=wp.transform, requires_grad=True)
            gap = wp.empty(1, requires_grad=True)
            normal = wp.empty(1, dtype=wp.vec3)
            with wp.Tape() as tape:
                wp.launch(_distance, 1, inputs=[poses, wp.empty(0, dtype=SDFGrid)], outputs=[gap, normal])
            tape.backward(gap)
            actual = gap.numpy().copy(), normal.numpy().copy(), poses.grad.numpy().copy()
            if reference is None:
                reference = actual
            else:
                for a, b in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(a, b)
            tape.zero()


def test_elastic_translation_invariance(test, device):
    """Internal rod forces and torques must not depend on a common translation."""
    with wp.ScopedDevice(device):
        model, solver = _scene(device, plastic=False)
        initial = _initial(model)
        base = initial.body_q.numpy().copy()
        base[:, :3] = [[0.125, 0.25, 0.125], [0.125, 0.25, 0.375], [0.125, 0.25, 0.625]]
        material = solver._cosserat_differentiable.material(initial)
        reference = None
        for shift in (np.zeros(3), np.array([8, -16, 32])):
            values = base.copy()
            values[:, :3] += shift
            poses = wp.array(values, dtype=wp.transform, requires_grad=True)
            wrench = wp.empty(1, dtype=wp.spatial_vector, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(
                    _elastic_wrench,
                    1,
                    inputs=[
                        poses,
                        model.body_q,
                        model.body_com,
                        model.joint_enabled,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        material,
                    ],
                    outputs=[wrench],
                )
            tape.backward(grads={wrench: wp.array([[0.3, -0.2, 0.1, 0.2, 0.4, 0.3]], dtype=wp.spatial_vector)})
            actual = wrench.numpy().copy(), poses.grad.numpy().copy()
            if reference is None:
                reference = actual
            else:
                for a, b in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(a, b)
            tape.zero()


class TestRodContactPrecision(unittest.TestCase):
    pass


for function in (test_stationary_point_velocity, test_sdf_translation_invariance, test_elastic_translation_invariance):
    add_function_test(TestRodContactPrecision, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
