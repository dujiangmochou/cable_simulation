# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the finite pad face encountered by a physically pinched cable."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate


class TestCapsulePadFace(unittest.TestCase):
    def test_shallow_overhanging_capsule_uses_flat_pad_normal(self):
        # Reproduced from the main pad at 2 s, expressed in pad coordinates.
        # One rod end overhangs x=-8.75 mm; the other is over the flat face.
        radius, half_length = 0.0022, 0.005848958157
        center = np.array([-0.005977881928, -0.009548157024, 0.000848403239])
        rotation = np.array([0.622871081, -0.360989633, 0.599925554, -0.349009424])
        rotation /= np.linalg.norm(rotation)
        for offset in (-1e-6, 0, 1e-6):
            builder = newton.ModelBuilder(gravity=(0, 0, 0))
            cfg = builder.ShapeConfig(gap=0.0002, density=0)
            rod = builder.add_link(
                xform=wp.transform(wp.vec3(center + np.array([offset, 0, 0])), wp.quat(rotation)),
                mass=0.02,
                inertia=wp.diag(wp.vec3(1e-6)),
            )
            capsule = builder.add_shape_capsule(rod, radius=radius, half_height=half_length, cfg=cfg)
            box = builder.add_shape_box(-1, hx=0.00875, hy=0.0076, hz=0.00925, cfg=cfg)
            model = builder.finalize(device="cpu")
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(count, 0)
            shapes = contacts.rigid_contact_shape0.numpy()[:count]
            normals = contacts.rigid_contact_normal.numpy()[:count]
            from_capsule = np.where(shapes == capsule, 1, -1)
            normals *= from_capsule[:, None]
            np.testing.assert_allclose(normals, np.tile([0, 1, 0], (count, 1)), atol=2e-5)
            # The inner capsule end is within the finite face. The deepest
            # overlap must match its supporting sphere, not an extrapolation.
            axis = rotate(rotation, [0, 0, 1])
            expected = radius + 0.0076 - abs(center[1]) + half_length * abs(axis[1])
            poses = model.state().body_q.numpy()
            world = []
            for side in (0, 1):
                ids = getattr(contacts, f"rigid_contact_shape{side}").numpy()[:count]
                points = getattr(contacts, f"rigid_contact_point{side}").numpy()[:count].copy()
                mask = ids != box
                points[mask] = poses[rod, :3] + rotate(poses[rod, 3:], points[mask])
                world.append(points)
            normal = contacts.rigid_contact_normal.numpy()[:count]
            depth = contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
            depth -= np.sum((world[1] - world[0]) * normal, axis=1)
            self.assertAlmostEqual(float(depth.max()), expected, delta=2e-6)


if __name__ == "__main__":
    unittest.main()
