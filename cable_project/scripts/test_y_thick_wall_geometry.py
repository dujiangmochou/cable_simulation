# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the collision-only thickening of the audited 3 mm Y slot."""

import unittest
from pathlib import Path

import numpy as np
import warp as wp
from _y_thick_wall_geometry import thickened_y_collision_mesh

from cable_sim._routing_geometry import Y_CLIP_ROOTS, _distance, cad_mesh


class TestThickWall(unittest.TestCase):
    def test_preserve_slot_and_extend_the_outer_solid(self):
        """Keep the inner surface while moving the outer walls outward."""
        Y_CLIP_ROOTS["Y-Clip-v1-slot3p0"] = (
            Path(__file__).resolve().parents[1] / "src/cable_sim/assets/user_y_clip_v1_slot3p0"
        )
        base = cad_mesh("Y-Clip-v1-slot3p0")
        thick = thickened_y_collision_mesh(base, 0.004)
        before, after = np.asarray(base.vertices), np.asarray(thick.vertices)
        inner = np.abs(before[:, 0]) <= 0.0015 + 1e-7
        np.testing.assert_array_equal(after[inner], before[inner])
        np.testing.assert_array_equal(thick.indices, base.indices)
        np.testing.assert_array_equal(after[:, 1:], before[:, 1:])
        faces = np.asarray(thick.indices).reshape(-1, 3)
        edges = np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        query = np.array([[x, 0, 0.0071] for x in (-6.5e-3, -5e-3, -3e-3, -2e-3, 0, 2e-3, 3e-3, 5e-3, 6.5e-3)])
        points = wp.array(query, dtype=wp.vec3, device="cpu")
        values = []
        for mesh in (base, thick):
            source = wp.Mesh(
                points=wp.array(mesh.vertices, dtype=wp.vec3, device="cpu"),
                indices=wp.array(mesh.indices, dtype=int, device="cpu"),
                support_winding_number=True,
            )
            result = wp.empty(len(query), dtype=float, device="cpu")
            wp.launch(_distance, len(query), inputs=[source.id, points], outputs=[result], device="cpu")
            values.append(result.numpy())
        original, extended = values
        self.assertGreater(original[2], 0)
        self.assertLess(extended[2], 0)
        self.assertLess(extended[1], 0)
        self.assertAlmostEqual(extended[3], original[3], delta=2e-6)
        self.assertAlmostEqual(extended[4], original[4], delta=2e-6)
        self.assertAlmostEqual(extended[5], original[5], delta=2e-6)
        self.assertLess(extended[6], 0)
        self.assertLess(extended[7], 0)


if __name__ == "__main__":
    unittest.main()
