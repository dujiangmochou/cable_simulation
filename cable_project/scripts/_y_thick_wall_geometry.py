# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build an outer-thickened collision-only derivative of the 3 mm Y clip."""

import numpy as np

import newton


def thickened_y_collision_mesh(mesh, extra_m):
    """Move exterior upright vertices outwards while keeping slot surfaces fixed.

    This is specific to the audited Y-Clip-v1-slot3p0 mesh. The root seam and
    outside face move together; the inner slot, lip and mounting-hole vertices
    retain their positions. The approximation adds invisible solid volume and
    is not a model of actual clip deformation.
    """
    if not np.isfinite(extra_m) or not 0 <= extra_m <= 0.004:
        raise ValueError("Y collision wall extension must be between 0 and 4 mm")
    vertices = np.asarray(mesh.vertices).copy()
    original = vertices.copy()
    x, z = original[:, 0], original[:, 2]
    root_or_wall = (z >= 0.004 - 1e-7) & (z < 0.014 - 1e-7) & (np.abs(x) >= 0.0025 - 1e-7)
    root_or_wall &= (z > 0.004 + 1e-7) | np.isclose(np.abs(x), 0.0035, atol=1e-7)
    outer_guide = np.isclose(z, 0.018188, atol=2e-6) & np.isclose(np.abs(x), 0.005415, atol=2e-6)
    moved = root_or_wall | outer_guide
    if int(moved.sum()) != 52:
        raise ValueError(f"Unexpected Y fixture geometry: selected {int(moved.sum())} exterior vertices")
    vertices[moved, 0] += np.sign(x[moved]) * extra_m
    return newton.Mesh(vertices, np.asarray(mesh.indices).copy(), compute_inertia=False)
