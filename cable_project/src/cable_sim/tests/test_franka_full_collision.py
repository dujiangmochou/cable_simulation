# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regress the formerly invisible arm/cable collision geometry."""

import unittest

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._franka_fixture import FrankaFixture


class TestFrankaFullCollision(unittest.TestCase):
    def build_arm(self, enabled):
        """Build the same arm with and without its link collision geometry."""
        arm = FrankaFixture(
            base=[-0.32, 0.27, 1.18],
            base_rotation=[2**-0.5, 0, 0, 2**-0.5],
            gripper=True,
            label="grasp_arm",
            device="cpu",
            full_collisions=enabled,
        )
        builder = newton.ModelBuilder()
        arm.build(builder, builder.ShapeConfig())
        return arm, builder

    def test_every_arm_link_has_collision(self):
        """Enable real shape contacts on all seven links instead of only pads."""
        arm, builder = self.build_arm(True)
        for body in arm.bodies[:7]:
            colliders = [
                i
                for i, b in enumerate(builder.shape_body)
                if b == body and builder.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
            ]
            self.assertTrue(colliders, body)
            self.assertTrue(any(builder.shape_type[i] == newton.GeoType.MESH for i in colliders))

    def test_disabled_control_reproduces_missing_arm_shapes(self):
        """Keep the diagnostic negative control capable of exposing the old bug."""
        arm, builder = self.build_arm(False)
        bodies = np.asarray(builder.shape_body)
        flags = np.asarray(builder.shape_flags)
        self.assertFalse(np.any(np.isin(bodies, arm.bodies[:7]) & (flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)))
        self.assertEqual(len(arm.pads), 2)

    def test_preserve_assembly_filters(self):
        """Filter internal assembly contacts without disabling cable contacts."""
        _arm, builder = self.build_arm(True)
        self.assertGreater(len(builder.shape_collision_filter_pairs), 20)

    def test_cylinder_contacts_link_mesh(self):
        """Detect an actual cable-sized cylinder against a link, with a negative control."""
        contact_counts = []
        for enabled in (False, True):
            arm, builder = self.build_arm(enabled)
            shape = next(
                i
                for i, b in enumerate(arm.raw.shape_body)
                if b == 4
                and arm.raw.shape_type[i] == newton.GeoType.MESH
                and arm.raw.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
            )
            transform = np.asarray(arm.raw.shape_transform[shape])
            mesh = arm.raw.shape_source[shape]
            local = np.asarray(mesh.vertices)[0].copy()
            local *= np.asarray(arm.raw.shape_scale[shape])
            local = transform[:3] + rotate(transform[3:], local)
            pose = arm._poses[4]
            position = pose[:3] + rotate(pose[3:], local)
            rod = builder.add_body(xform=wp.transform(position))
            probe = builder.add_shape_cylinder(rod, radius=0.003, half_height=0.006)
            model = builder.finalize(device="cpu")
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            a = contacts.rigid_contact_shape0.numpy()[:count]
            b = contacts.rigid_contact_shape1.numpy()[:count]
            bodies = model.shape_body.numpy()
            # The probe straddles a joint seam and can touch either neighbour.
            links = arm.bodies[:7]
            contact_counts.append(
                int(np.sum(((a == probe) & np.isin(bodies[b], links)) | ((b == probe) & np.isin(bodies[a], links))))
            )
        self.assertEqual(contact_counts[0], 0)
        self.assertGreater(contact_counts[1], 0)


if __name__ == "__main__":
    unittest.main()
