# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static collection basket geometry for the physical workcell."""

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import box_mesh, normals


class CollectionBasket:
    """Keep discarded pieces in a separate, visible container on the left."""

    center = np.array([-1.035, -0.20])
    size = np.array([0.55, 0.45])
    floor = 0.385
    rim = 0.735
    wall = 0.008
    drop_xy = np.array([-0.90, -0.20])
    table_bounds = ((-0.75, -0.55, 0.714), (0.75, 0.30, 0.75))

    @property
    def boxes(self):
        x, y = self.center
        hx, hy = self.size / 2
        half_height = (self.rim - self.floor) / 2
        mid = (self.rim + self.floor) / 2
        parts = [
            ("basket/floor", [x, y, self.floor - 0.003], [hx, hy, 0.003]),
            ("basket/left", [x - hx, y, mid], [self.wall / 2, hy, half_height]),
            ("basket/right", [x + hx, y, mid], [self.wall / 2, hy, half_height]),
            ("basket/front", [x, y - hy, mid], [hx, self.wall / 2, half_height]),
            ("basket/back", [x, y + hy, mid], [hx, self.wall / 2, half_height]),
        ]
        edge = self.table_bounds[0][0]
        for i, py in enumerate((y - 0.14, y + 0.14)):
            parts.extend(
                [
                    (f"basket/hook_top_{i}", [edge, py, 0.755], [0.026, 0.012, 0.004]),
                    (f"basket/hook_outer_{i}", [edge - 0.022, py, 0.727], [0.004, 0.012, 0.028]),
                    (f"basket/hook_inner_{i}", [edge + 0.022, py, 0.735], [0.004, 0.012, 0.020]),
                ]
            )
        return parts

    def build(self, builder, cfg):
        for name, center, half in self.boxes:
            builder.add_shape_box(
                -1, xform=wp.transform(center), hx=half[0], hy=half[1], hz=half[2], cfg=cfg, label=name
            )

    def render(self, renderer):
        dark = (0.08, 0.20, 0.25)
        blue = (0.14, 0.37, 0.46)
        x, y = self.center
        hx, hy = self.size / 2
        # A solid liner matches the collision walls; the exterior grid is trim.
        parts = [
            (name.rsplit("/", 1)[-1], center, half, (0.5, 0.55, 0.6) if "hook" in name else dark)
            for name, center, half in self.boxes
        ]
        for z in np.linspace(self.floor + 0.008, self.rim, 5):
            thickness = 0.005 if z == self.rim else 0.003
            parts.extend(
                (f"rim_x{sign}_{z}", [x, y + sign * hy, z], [hx, thickness, thickness], blue) for sign in (-1, 1)
            )
            parts.extend(
                (f"rim_y{sign}_{z}", [x + sign * hx, y, z], [thickness, hy, thickness], blue) for sign in (-1, 1)
            )
        middle = (self.floor + self.rim) / 2
        half_height = (self.rim - self.floor) / 2
        for i, px in enumerate(np.linspace(x - hx, x + hx, 11)):
            for sign in (-1, 1):
                parts.append((f"vertical_x{i}_{sign}", [px, y + sign * hy, middle], [0.003, 0.004, half_height], blue))
        for i, py in enumerate(np.linspace(y - hy, y + hy, 8)):
            for sign in (-1, 1):
                parts.append((f"vertical_y{i}_{sign}", [x + sign * hx, py, middle], [0.004, 0.003, half_height], blue))
        for name, center, half, color in parts:
            vertices, triangles = box_mesh(half)
            vertices += center
            renderer._mesh(
                f"basket/{name}", vertices, triangles, normals(vertices, triangles), {"color": color, "roughness": 0.65}
            )

    def contains(self, points, *, margin=0, tolerance=0):
        lower = self.center - self.size / 2 + self.wall / 2
        upper = self.center + self.size / 2 - self.wall / 2
        return bool(
            np.all(points[:, :2] >= lower + margin - tolerance)
            and np.all(points[:, :2] <= upper - margin + tolerance)
            and points[:, 2].min() >= self.floor - tolerance
            and points[:, 2].max() <= self.rim + 0.025 + tolerance
        )

    def contains_rods(self, segments, radii, *, capsules=None, tolerance=0.0005):
        """Check collision-proxy surfaces against the actual inner wall faces."""
        direction = segments[:, 1] - segments[:, 0]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        extent = np.asarray(radii)[:, None] * np.sqrt(np.maximum(0, 1 - direction**2))
        if capsules is not None:
            extent = np.where(np.asarray(capsules)[:, None], np.asarray(radii)[:, None], extent)
        lower = segments.min(axis=1) - extent
        upper = segments.max(axis=1) + extent
        box_lower = np.r_[self.center - self.size / 2 + self.wall / 2, self.floor]
        box_upper = np.r_[self.center + self.size / 2 - self.wall / 2, self.rim + 0.025]
        return bool(np.all(lower >= box_lower - tolerance) and np.all(upper <= box_upper + tolerance))
