# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check finite-box contacts for a cut-sized cylinder near a basket corner."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.solvers import SolverVBD
from newton._src.geometry.mpr import _cylinder_box_face, create_solve_mpr
from newton._src.geometry.support_function import GenericShapeData, SupportMapDataProvider, support_map


@wp.kernel
def _overhanging_nearest_face(result: wp.array[wp.vec3], distance: wp.array[float]):
    i = wp.tid()
    axis = wp.normalize(wp.vec3(1.0, 0.001, 0.0))
    found, _box, _cylinder, normal, gap = _cylinder_box_face(
        wp.vec3(0.01, 0.005, 0.01),
        0.002,
        0.01,
        wp.vec3(-0.01 + float(i - 4) * 1e-7, 0.00683, 0.0),
        axis,
    )
    result[i] = normal
    distance[2 * i] = gap
    distance[2 * i + 1] = float(found)


@wp.kernel
def _wall_edge_face(result: wp.array[wp.vec3], distance: wp.array[float]):
    q = wp.normalize(wp.quat(0.7020007372, 0.1983785778, 0.5229135752, -0.4409106970))
    axis = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    hit, box, cylinder, normal, gap = _cylinder_box_face(
        wp.vec3(0.004, 0.225, 0.175),
        0.00193852745,
        0.01035674648,
        wp.vec3(-0.01058702707, -0.1776615560, -0.1737364805),
        axis,
    )
    result[0] = box
    result[1] = cylinder
    result[2] = normal
    distance[0] = gap
    distance[1] = float(hit)


@wp.kernel
def _face_witnesses(rotation: wp.quat, center: wp.vec3, result: wp.array2d[wp.vec3], depths: wp.array[float]):
    i = wp.tid()
    cylinder = GenericShapeData()
    cylinder.shape_type = int(newton.GeoType.CYLINDER)
    cylinder.scale = wp.vec3(0.00193852745, 0.9113936902 / 44.0 / 2.0, 0.0)
    box = GenericShapeData()
    box.shape_type = int(newton.GeoType.BOX)
    box.scale = wp.vec3(0.275, 0.225, 0.003)
    provider = SupportMapDataProvider()
    if i == 0:
        _hit, pa, pb, n, depth = wp.static(create_solve_mpr(support_map).core)(
            box, cylinder, rotation, center, 0.0001, provider
        )
        result[i, 0] = pa - n * 0.00005
        result[i, 1] = pb + n * 0.00005
        result[i, 2] = n
        depths[i] = depth - 0.0001
    else:
        inverse = wp.quat_inverse(rotation)
        _hit, pa, pb, n, depth = wp.static(create_solve_mpr(support_map).core)(
            cylinder, box, inverse, wp.quat_rotate(inverse, -center), 0.0001, provider
        )
        result[i, 0] = wp.quat_rotate(rotation, pb + n * 0.00005) + center
        result[i, 1] = wp.quat_rotate(rotation, pa - n * 0.00005) + center
        result[i, 2] = -wp.quat_rotate(rotation, n)
        depths[i] = depth - 0.0001


class TestBasketImpact(unittest.TestCase):
    def test_uncertified_nearest_face_does_not_select_a_deep_side_face(self):
        """Keep a shallow edge contact from switching to a deep side overlap."""
        result = wp.empty(8, dtype=wp.vec3, device="cpu")
        distance = wp.empty(16, dtype=float, device="cpu")
        wp.launch(_overhanging_nearest_face, 8, inputs=[result, distance], device="cpu")
        gaps = distance.numpy().reshape(-1, 2)
        np.testing.assert_array_equal(gaps[:, 1], 0)
        np.testing.assert_allclose(gaps[:, 0], -0.00018, atol=1e-7)
        np.testing.assert_allclose(result.numpy(), np.tile([0, 1, 0], (8, 1)), atol=1e-7)

    def test_wall_face_remains_valid_when_cylinder_overhangs_bottom_edge(self):
        """Certify the supporting face when its actual witness lies within the face."""
        result = wp.empty(3, dtype=wp.vec3, device="cpu")
        distance = wp.empty(2, dtype=float, device="cpu")
        wp.launch(_wall_edge_face, 1, inputs=[result, distance], device="cpu")
        self.assertEqual(float(distance.numpy()[1]), 1.0)
        self.assertAlmostEqual(float(distance.numpy()[0]), -0.00081190284, delta=2e-7)
        box, cylinder, normal = result.numpy()
        np.testing.assert_allclose(normal, [-1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(cylinder - box, distance.numpy()[0] * normal, atol=1e-7)
        self.assertTrue(np.all(np.abs(box) <= np.array([0.004, 0.225, 0.175]) + 1e-7))

    def test_finite_face_witnesses_stay_on_the_cylinder_in_both_orders(self):
        """Return the actual shallow face overlap with bounded witnesses."""
        q = np.array([-0.28971612, -0.01273823, 0.9570071, -0.00630673])
        q /= np.linalg.norm(q)
        center = np.array([0.2626134, 0.04863275, 0.01208717])
        result = wp.empty((2, 3), dtype=wp.vec3, device="cpu")
        depths = wp.empty(2, dtype=float, device="cpu")
        wp.launch(_face_witnesses, 2, inputs=[wp.quat(q), wp.vec3(center), result, depths], device="cpu")
        points = result.numpy()
        axis = rotate(q, [0, 0, 1])
        radius, half_height = 0.00193852745, 0.9113936902 / 44 / 2
        overlap = 0.003 - center[2] + half_height * abs(axis[2]) + radius * np.sqrt(1 - axis[2] ** 2)
        np.testing.assert_allclose(depths.numpy(), overlap, atol=2e-7)
        for row in points:
            np.testing.assert_allclose(row[2], [0, 0, 1], atol=1e-6)
            self.assertAlmostEqual(float(row[0, 2]), 0.003, delta=2e-7)
            inverse = q.copy()
            inverse[:3] *= -1
            local = rotate(inverse, row[1] - center)
            self.assertLessEqual(abs(local[2]), half_height + 2e-7)
            self.assertLessEqual(float(np.linalg.norm(local[:2])), radius + 2e-7)

    def test_corner_contact_does_not_create_mechanical_energy(self):
        """Dissipate a small impact without launching a free cylinder."""
        wp.config.log_level = wp.LOG_WARNING
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        radius, half_height = 0.00193852745, 0.9113936902 / 44 / 2
        mass = 0.00068687496
        inertia = np.diag([2.5203873e-8, 2.5203873e-8, 1.2905998e-9])
        pose = np.array([-0.7723866, -0.15136725, 0.39408717, -0.28971612, -0.01273823, 0.9570071, -0.00630673])
        pose[3:] /= np.linalg.norm(pose[3:])
        body = builder.add_link(
            xform=wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:])),
            mass=mass,
            inertia=wp.mat33(inertia),
            lock_inertia=True,
        )
        cfg = builder.ShapeConfig(density=0, ke=100000, kd=60, mu=0.617697, gap=0.0008)
        builder.add_shape_cylinder(body, radius=radius, half_height=half_height, cfg=cfg)
        CollectionBasket().build(builder, builder.ShapeConfig(is_visible=False, mu=0.65))
        builder.color()
        model = builder.finalize(device="cpu")
        model.joint_dof_dim = wp.empty((0, 2), dtype=int, device="cpu")
        pipeline = newton.CollisionPipeline(model)
        solver = SolverVBD(model, iterations=12, rigid_compliant_alm=True, collision_pipeline=pipeline)
        state, output = model.state(), model.state()
        state.body_qd.assign(np.array([[1, 0, -1, 0, 0, 0]], dtype=np.float32))
        solver.reset(state, flags=0)
        axis = rotate(pose[3:], [0, 0, 1])
        extent = half_height * np.abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
        floor_overlap = max(0, CollectionBasket.floor - (pose[2] - extent[2]))
        wall_x = CollectionBasket.center[0] + CollectionBasket.size[0] / 2 - CollectionBasket.wall / 2
        wall_overlap = max(0, pose[0] + extent[0] - wall_x)
        # Use the larger cylinder stiffness as a conservative bound on the
        # arithmetic-mean pair stiffness (basket defaults are no larger).
        available = mass + 0.5 * 100000 * (floor_overlap**2 + wall_overlap**2)
        maximum = 0.0
        for _ in range(32):
            solver.step(state, output, None, None, 1 / 7680)
            state, output = output, state
            velocity = state.body_qd.numpy()[0].astype(float)
            inverse = state.body_q.numpy()[0, 3:].copy()
            inverse[:3] *= -1
            omega = rotate(inverse, velocity[3:])
            kinetic = 0.5 * mass * (velocity[:3] @ velocity[:3]) + 0.5 * omega @ inertia @ omega
            maximum = max(maximum, float(kinetic))
        self.assertLessEqual(maximum, 1.1 * available + 1e-5)


if __name__ == "__main__":
    unittest.main()
