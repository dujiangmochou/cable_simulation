# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure actual connector collision surfaces against container planes."""

import numpy as np
import warp as wp

from newton._src.geometry.support_function import GenericShapeData, SupportMapDataProvider, pack_mesh_ptr, support_map


@wp.kernel
def _support_bounds(
    types: wp.array[int],
    scales: wp.array[wp.vec3],
    sources: wp.array[wp.uint64],
    transforms: wp.array[wp.transform],
    bodies: wp.array[int],
    poses: wp.array[wp.transform],
    ids: wp.array[int],
    bounds: wp.array2d[wp.vec3],
):
    i = wp.tid()
    shape = ids[i]
    transform = transforms[shape]
    if bodies[shape] >= 0:
        transform = poses[bodies[shape]] * transform
    geometry = GenericShapeData()
    geometry.shape_type = types[shape]
    geometry.scale = scales[shape]
    geometry.auxiliary = pack_mesh_ptr(sources[shape])
    geometry.shape_index = shape
    rotation = wp.transform_get_rotation(transform)
    lower, upper = wp.vec3(0.0), wp.vec3(0.0)
    for axis in range(3):
        direction = wp.vec3(0.0)
        direction[axis] = 1.0
        local = wp.quat_rotate_inv(rotation, direction)
        point = wp.transform_point(transform, support_map(geometry, local, SupportMapDataProvider()))
        upper[axis] = point[axis]
        point = wp.transform_point(transform, support_map(geometry, -local, SupportMapDataProvider()))
        lower[axis] = point[axis]
    bounds[i, 0] = lower
    bounds[i, 1] = upper


class ConnectorBounds:
    """Read exact support bounds without modifying any physical state."""

    def __init__(self, model, shape_ids):
        self.model = model
        self.shape_ids = sorted(set(shape_ids))
        self.ids = wp.array(self.shape_ids, dtype=int, device=model.device)
        self.poses = wp.empty(model.body_count, dtype=wp.transform, device=model.device)
        self.bounds = wp.empty((len(self.shape_ids), 2), dtype=wp.vec3, device=model.device)

    def measure(self, poses):
        self.poses.assign(np.asarray(poses))
        model = self.model
        wp.launch(
            _support_bounds,
            len(self.shape_ids),
            inputs=[
                model.shape_type,
                model.shape_scale,
                model.shape_source_ptr,
                model.shape_transform,
                model.shape_body,
                self.poses,
                self.ids,
                self.bounds,
            ],
            device=model.device,
        )
        return dict(zip(self.shape_ids, self.bounds.numpy(), strict=True))
