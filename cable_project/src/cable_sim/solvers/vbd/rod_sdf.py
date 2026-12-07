# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Body-local fields with explicit, differentiable spatial interpolation.

Mesh textures are sampled once into a continuous trilinear grid. Its measured
Lipschitz bound and capsule sampling allowance give conservative clearances
for the represented field, not a geometric certificate for the source mesh.
"""

import numpy as np
import warp as wp

from newton._src.geometry.kernels import sdf_box, sdf_box_grad, sdf_cylinder, sdf_cylinder_grad
from newton._src.geometry.sdf_texture import TextureSDFData, texture_sample_sdf_at_voxel
from newton._src.geometry.types import GeoType


@wp.struct
class SDFGrid:
    values: wp.array3d[float]
    lower: wp.vec3
    upper: wp.vec3
    inverse_spacing: wp.vec3
    lipschitz: float


@wp.func
def _grid(grid: SDFGrid, point: wp.vec3):
    clamped = wp.min(wp.max(point, grid.lower), grid.upper)
    f = wp.cw_mul(clamped - grid.lower, grid.inverse_spacing)
    i = wp.clamp(int(wp.floor(f[0])), 0, grid.values.shape[0] - 2)
    j = wp.clamp(int(wp.floor(f[1])), 0, grid.values.shape[1] - 2)
    k = wp.clamp(int(wp.floor(f[2])), 0, grid.values.shape[2] - 2)
    x, y, z = f[0] - float(i), f[1] - float(j), f[2] - float(k)
    v000, v100 = grid.values[i, j, k], grid.values[i + 1, j, k]
    v010, v110 = grid.values[i, j + 1, k], grid.values[i + 1, j + 1, k]
    v001, v101 = grid.values[i, j, k + 1], grid.values[i + 1, j, k + 1]
    v011, v111 = grid.values[i, j + 1, k + 1], grid.values[i + 1, j + 1, k + 1]
    a, b = wp.lerp(v000, v100, x), wp.lerp(v010, v110, x)
    c, d = wp.lerp(v001, v101, x), wp.lerp(v011, v111, x)
    value = wp.lerp(wp.lerp(a, b, y), wp.lerp(c, d, y), z)
    gx = wp.lerp(wp.lerp(v100 - v000, v110 - v010, y), wp.lerp(v101 - v001, v111 - v011, y), z)
    gy = wp.lerp(b - a, d - c, z)
    gz = wp.lerp(c - a, d - b, y)
    gradient = wp.cw_mul(wp.vec3(gx, gy, gz), grid.inverse_spacing)
    outside = point - clamped
    distance = wp.length(outside)
    if distance > 0.0:
        # Retain tangential derivatives of the clamped boundary value as well
        # as the extrapolation derivative. Both enter the friction normal AD.
        mask = wp.vec3(
            float(point[0] >= grid.lower[0] and point[0] <= grid.upper[0]),
            float(point[1] >= grid.lower[1] and point[1] <= grid.upper[1]),
            float(point[2] >= grid.lower[2] and point[2] <= grid.upper[2]),
        )
        gradient = wp.cw_mul(gradient, mask) + outside / distance
        value = value + distance
    return value, gradient


@wp.func
def _field(geo: int, scale: wp.vec3, point: wp.vec3, index: int, reference: wp.vec3, grids: wp.array[SDFGrid]):
    value, gradient = point[2], wp.vec3(0.0, 0.0, 1.0)
    if geo == GeoType.SPHERE:
        value, gradient = wp.length(point) - scale[0], wp.normalize(point)
    elif geo == GeoType.BOX:
        value = sdf_box(point, scale[0], scale[1], scale[2])
        gradient = sdf_box_grad(point, scale[0], scale[1], scale[2])
    elif geo == GeoType.CYLINDER:
        value = sdf_cylinder(point, scale[0], scale[1], 2, -1.0, 0.0)
        gradient = sdf_cylinder_grad(point, scale[0], scale[1], 2, -1.0, 0.0)
    elif geo == GeoType.MESH or geo == GeoType.CONVEX_MESH:
        ratio = wp.cw_div(scale, reference)
        minimum = wp.min(ratio)
        value, gradient = _grid(grids[index], wp.cw_div(point, ratio))
        value = minimum * value
        gradient = minimum * wp.cw_div(gradient, ratio)
    return value, gradient


@wp.func
def _sample_index(
    geo: int,
    scale: wp.vec3,
    p: wp.vec3,
    q: wp.vec3,
    index: int,
    reference: wp.vec3,
    grids: wp.array[SDFGrid],
    samples: int,
):
    best, selected = float(1.0e30), int(0)
    # Only the integer argmin leaves this function. Re-evaluate its field value
    # below so no mutable floating-point loop state is needed by backward.
    for sample in range(samples + 1):
        point = wp.lerp(p, q, float(sample) / float(samples))
        value, _gradient = _field(geo, scale, point, index, reference, grids)
        if value < best:
            best, selected = value, sample
    return selected


@wp.func
def _soft_sample_sums(
    geo: int,
    scale: wp.vec3,
    p: wp.vec3,
    q: wp.vec3,
    index: int,
    reference: wp.vec3,
    grids: wp.array[SDFGrid],
    samples: int,
    temperature: float,
    minimum: float,
):
    total = float(0.0)
    point_sum = wp.vec3(0.0)
    gradient_sum = wp.vec3(0.0)
    for sample in range(samples + 1):
        point = wp.lerp(p, q, float(sample) / float(samples))
        value, gradient = _field(geo, scale, point, index, reference, grids)
        weight = wp.exp((minimum - value) / temperature)
        total += weight
        point_sum += weight * point
        gradient_sum += weight * gradient
    return total, gradient_sum, point_sum


@wp.func
def _soft_samples(
    geo: int,
    scale: wp.vec3,
    p: wp.vec3,
    q: wp.vec3,
    index: int,
    reference: wp.vec3,
    grids: wp.array[SDFGrid],
    samples: int,
    temperature: float,
):
    selected = _sample_index(geo, scale, p, q, index, reference, grids, samples)
    minimum, _normal = _field(geo, scale, wp.lerp(p, q, float(selected) / float(samples)), index, reference, grids)
    # A function boundary replays the dynamic reduction before its nonlinear
    # consumers during reverse AD (a same-function loop leaves zero totals).
    total, gradient_sum, point_sum = _soft_sample_sums(
        geo,
        scale,
        p,
        q,
        index,
        reference,
        grids,
        samples,
        temperature,
        minimum,
    )
    # Unnormalized log-sum-exp is a lower bound on the sampled minimum.
    return minimum - temperature * wp.log(total), gradient_sum / total, point_sum / total


@wp.func
def _soft_plane(p: wp.vec3, q: wp.vec3, samples: int, temperature: float):
    """Sum the plane's equally spaced soft-min samples as a geometric series.

    The centered series removes cancellation and preserves the rotation
    derivative at a horizontal capsule. Its sixth-order truncation slightly
    overestimates log-sum-exp, retaining the conservative distance direction.
    """
    # The witness derivative subtracts two terms of order 1/rate. Double
    # precision here avoids cancellation when many samples are nearly level;
    # the returned field and its input/output arrays remain float32.
    n = wp.float64(samples)
    count = n + wp.float64(1.0)
    t = wp.float64(temperature)
    rate = (wp.float64(q[2]) - wp.float64(p[2])) / (n * t)
    value, fraction = wp.float64(0.0), wp.float64(0.5)
    if wp.abs(count * rate) < wp.float64(0.5):
        r2 = rate * rate
        c2 = count * count
        c4, c6 = c2 * c2, c2 * c2 * c2
        centered = (
            wp.log(count)
            + (c2 - wp.float64(1.0)) * r2 / wp.float64(24.0)
            - (c4 - wp.float64(1.0)) * r2 * r2 / wp.float64(2880.0)
        )
        centered += (c6 - wp.float64(1.0)) * r2 * r2 * r2 / wp.float64(181440.0)
        value = wp.float64(0.5) * (wp.float64(p[2]) + wp.float64(q[2])) - t * centered
        fraction = wp.float64(0.5) - (c2 - wp.float64(1.0)) * rate / (wp.float64(12.0) * n)
        fraction += (c4 - wp.float64(1.0)) * rate * r2 / (wp.float64(720.0) * n)
        fraction -= (c6 - wp.float64(1.0)) * rate * r2 * r2 / (wp.float64(30240.0) * n)
    else:
        r = wp.abs(rate)
        a, b = wp.exp(-r), wp.exp(-count * r)
        total = (wp.float64(1.0) - b) / (wp.float64(1.0) - a)
        value = wp.float64(wp.min(p[2], q[2])) - t * wp.log(total)
        mean = a / (wp.float64(1.0) - a) - count * b / (wp.float64(1.0) - b)
        fraction = mean / n
        if rate < wp.float64(0.0):
            fraction = wp.float64(1.0) - fraction
    return float(value), wp.vec3(0.0, 0.0, 1.0), wp.lerp(p, q, float(fraction))


@wp.func
def capsule_sdf(
    capsule: wp.transform,
    environment: wp.transform,
    half_length: float,
    radius: float,
    margin: float,
    geo: int,
    scale: wp.vec3,
    index: int,
    reference: wp.vec3,
    grids: wp.array[SDFGrid],
    samples: int,
    smoothing: float = 0.0,
):
    # Subtract world positions before rotating. Inverse-transform composition
    # rotates two large positions separately and loses the small clearance.
    inverse = wp.quat_inverse(wp.transform_get_rotation(environment))
    local = wp.transform(
        wp.quat_rotate(inverse, wp.transform_get_translation(capsule) - wp.transform_get_translation(environment)),
        inverse * wp.transform_get_rotation(capsule),
    )
    p = wp.transform_point(local, wp.vec3(0.0, 0.0, -half_length))
    q = wp.transform_point(local, wp.vec3(0.0, 0.0, half_length))
    if smoothing > 0.0 and geo != GeoType.SPHERE:
        value, gradient, point = float(0.0), wp.vec3(0.0), wp.vec3(0.0)
        if geo == GeoType.PLANE:
            value, gradient, point = _soft_plane(p, q, samples, smoothing)
        else:
            value, gradient, point = _soft_samples(geo, scale, p, q, index, reference, grids, samples, smoothing)
        allowance = half_length / float(samples)
        if geo == GeoType.PLANE:
            allowance = 0.0
        elif index >= 0:
            allowance *= grids[index].lipschitz
        world_gradient = wp.transform_vector(environment, gradient)
        surface_point = wp.transform_point(environment, point) - radius * wp.normalize(world_gradient)
        return value - radius - margin - allowance, world_gradient, surface_point
    fraction, allowance = float(0.5), float(0.0)
    if geo == GeoType.PLANE:
        if p[2] < q[2]:
            fraction = 0.0
        elif q[2] < p[2]:
            fraction = 1.0
    elif geo == GeoType.SPHERE:
        edge = q - p
        if wp.dot(edge, edge) > 1.0e-20:
            fraction = wp.clamp(-wp.dot(p, edge) / wp.dot(edge, edge), 0.0, 1.0)
    else:
        fraction = float(_sample_index(geo, scale, p, q, index, reference, grids, samples)) / float(samples)
        # Every centerline point lies within half a sample interval. The grid
        # bound also covers nonuniform runtime scaling by its minimum factor.
        allowance = half_length / float(samples)
        if index >= 0:
            allowance = allowance * grids[index].lipschitz
    point = wp.lerp(p, q, fraction)
    value, gradient = _field(geo, scale, point, index, reference, grids)
    world_gradient = wp.transform_vector(environment, gradient)
    surface_point = wp.transform_point(environment, point) - radius * wp.normalize(world_gradient)
    return value - radius - margin - allowance, world_gradient, surface_point


@wp.kernel(enable_backward=False)
def _extract(table: wp.array[TextureSDFData], index: int, values: wp.array3d[float]):
    i, j, k = wp.tid()
    values[i, j, k] = texture_sample_sdf_at_voxel(table[index], i, j, k)


def build_grids(model, shapes):
    """Snapshot authored mesh SDFs; retain references to their immutable arrays."""
    indices = np.full(model.shape_count, -1, dtype=np.int32)
    reference = np.ones((model.shape_count, 3), dtype=np.float32)
    kinds = model.shape_type.numpy()
    meshes = [s for s in shapes if kinds[s] in (GeoType.MESH, GeoType.CONVEX_MESH)]
    grids, cache = [], {}
    if meshes:
        if not model.device.is_cuda:
            raise ValueError("Mesh SDF construction requires CUDA; analytic Cosserat SDFs also support CPU.")
        source_indices = model._shape_sdf_index.numpy()
        metadata = model._texture_sdf_data.numpy()
        scales = model.shape_scale.numpy()
        for shape in meshes:
            source = int(source_indices[shape])
            if source < 0:
                raise ValueError("Mesh environment needs an SDF authored with mesh.build_sdf().")
            description = metadata[source]
            if description["scale_baked"]:
                reference[shape] = scales[shape]
            if source not in cache:
                texture = model._texture_sdf_coarse_textures[source]
                if texture is None:
                    raise ValueError("Mesh environment has no usable texture SDF.")
                subdivisions = int(description["subgrid_size"])
                dimensions = tuple((v - 1) * subdivisions + 1 for v in (texture.width, texture.height, texture.depth))
                if np.prod(dimensions) > 2_200_000:
                    raise ValueError(
                        "Cosserat mesh SDF exceeds 2.2 million samples; reduce the authored SDF resolution."
                    )
                values = wp.empty(dimensions, dtype=float, device=model.device)
                wp.launch(
                    _extract,
                    dimensions,
                    inputs=[model._texture_sdf_data, source],
                    outputs=[values],
                    device=model.device,
                    record_tape=False,
                )
                host = values.numpy()
                if not np.all(np.isfinite(host)):
                    raise ValueError("Mesh SDF contains non-finite samples.")
                if any(np.min(np.take(host, face, axis=axis)) <= 0 for axis in range(3) for face in (0, -1)):
                    raise ValueError(
                        "Mesh SDF needs a strictly positive outer boundary; increase SDF construction padding."
                    )
                grid = SDFGrid()
                grid.values = values
                grid.lower = wp.vec3(description["sdf_box_lower"])
                grid.upper = wp.vec3(description["sdf_box_upper"])
                inverse = np.array(description["inv_sdf_dx"], dtype=np.float64)
                grid.inverse_spacing = wp.vec3(inverse)
                slopes = [
                    np.max(np.abs(np.diff(host.astype(np.float64), axis=axis))) * inverse[axis] for axis in range(3)
                ]
                # Bound each trilinear partial by its grid-edge differences.
                # The extra 1 covers the exterior distance extrapolation.
                grid.lipschitz = float(np.sqrt(np.dot(slopes, slopes) + 1.0) * (1.0 + 1e-5))
                cache[source] = len(grids)
                grids.append(grid)
            indices[shape] = cache[source]
    return (
        wp.array(indices, dtype=int, device=model.device),
        wp.array(reference, dtype=wp.vec3, device=model.device),
        wp.array(grids, dtype=SDFGrid, device=model.device),
        grids,
    )
