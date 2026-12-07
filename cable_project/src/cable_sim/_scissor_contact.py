# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Route the ideal cutting-edge sweep separately from ordinary surface contact."""

import numpy as np
import warp as wp

import newton


@wp.func
def _edge_contact(
    a: int,
    b: int,
    p: wp.vec3,
    blade: wp.array[int],
    side: wp.array[float],
    params: wp.array[wp.vec3],
    active_radius: wp.array2d[float],
):
    if a < 0 or b < 0 or blade[a] < 0:
        return False
    r = active_radius[blade[a], b]
    sign = side[a]
    bounds = params[a]
    y = sign * p[1]
    return (
        r > 0.0
        and p[0] > bounds[0]
        and p[0] < bounds[1]
        and y >= -1.0e-6
        and y <= 2.0 * r + 1.0e-6
        and sign * p[2] < bounds[2] - 1.0e-6
    )


@wp.kernel(enable_backward=False)
def _compact(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point_id: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    offset0: wp.array[wp.vec3],
    offset1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    tids: wp.array[int],
    force: wp.array[wp.vec3],
    blade: wp.array[int],
    side: wp.array[float],
    params: wp.array[wp.vec3],
    active_radius: wp.array2d[float],
    removed: wp.array[int],
):
    out = int(0)
    for i in range(count[0]):
        s0, s1 = shape0[i], shape1[i]
        skip = _edge_contact(s0, s1, point0[i], blade, side, params, active_radius) or _edge_contact(
            s1, s0, point1[i], blade, side, params, active_radius
        )
        if not skip:
            shape0[out] = s0
            shape1[out] = s1
            point_id[out] = point_id[i]
            point0[out] = point0[i]
            point1[out] = point1[i]
            offset0[out] = offset0[i]
            offset1[out] = offset1[i]
            normal[out] = normal[i]
            margin0[out] = margin0[i]
            margin1[out] = margin1[i]
            tids[out] = tids[i]
            force[out] = force[i]
            out += 1
    removed[0] = count[0] - out
    count[0] = out


class ScissorCollisionPipeline(newton.CollisionPipeline):
    """Keep noncutting contacts while an armed, closing edge sweeps the section.

    The binary model has no cutting-force law. Applying an ordinary solid-body
    penetration penalty at a validated cutting edge instead models an uncuttable
    gripper, preventing completion of the geometric sweep. Suppress only those
    edge contacts for the captured strand; never suppress the general blade,
    guide, side or back contacts. Unarmed/stationary/open tools use full contact.
    """

    def __init__(self, model):
        super().__init__(model, contact_matching="disabled")
        self._configured = False
        self.removed = wp.zeros(1, dtype=int, device=model.device)

    def configure(self, tools, cells, armed, closing):
        n = self.model.shape_count
        blade = np.full(n, -1, dtype=np.int32)
        side = np.zeros(n, dtype=np.float32)
        params = np.zeros((n, 3), dtype=np.float32)
        active = np.zeros((len(tools), n), dtype=np.float32)
        for i, tool in enumerate(tools):
            for shape, sign in zip(tool.blade_shapes, (1, -1), strict=True):
                blade[shape], side[shape] = i, sign
                params[shape] = [tool.heel, tool.tip, tool.thickness / 2]
            if closing[tool]:
                for cell in cells:
                    if any(cell.lo - cell.radius <= s <= cell.hi + cell.radius for s in armed[tool]):
                        active[i, cell.shape] = cell.radius
        self._configured = bool(np.any(active))
        if self._configured:
            for name, values, dtype in (
                ("blade", blade, int),
                ("side", side, float),
                ("params", params, wp.vec3),
                ("active", active, float),
            ):
                previous = getattr(self, name, None)
                if previous is None or previous.shape != (values.shape[:-1] if dtype == wp.vec3 else values.shape):
                    setattr(self, name, wp.array(values, dtype=dtype, device=self.model.device))
                else:
                    previous.assign(values)

    def collide(self, state, contacts, **kwargs):
        super().collide(state, contacts, **kwargs)
        self.removed.zero_()
        if self._configured:
            wp.launch(
                _compact,
                1,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point_id,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_offset0,
                    contacts.rigid_contact_offset1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    contacts.rigid_contact_tids,
                    contacts.rigid_contact_force,
                    self.blade,
                    self.side,
                    self.params,
                    self.active,
                    self.removed,
                ],
                device=self.model.device,
            )
