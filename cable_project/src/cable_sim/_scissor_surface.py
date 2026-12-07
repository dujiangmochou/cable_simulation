# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent material sweeps and oriented free-face caps after separation."""

import numpy as np

from cable_sim._data_cable_geometry import multiply, normals, rotate, slerp


class CableCutSurface:
    """Experimental fragment-aware jacket skin for a scissors-controlled asset.

    Rings keep their original material UV coordinates. Each fragment has its
    own interpolation knots, endpoint frames, triangles and two oriented caps.
    The surface is visual geometry; native rigid proxies own contact.
    """

    def __init__(self, cutting):
        self.cutting, self.asset = cutting, cutting.asset
        self.settings = self.asset.config.data["cable"]["surface"]
        self.angle = np.linspace(0, 2 * np.pi, self.settings["sides"] + 1)
        self.revision = -1

    def update(self, poses):
        """Update independent fragment vertices [m], normals, UVs and closed caps."""
        top, a = self.cutting.topology, self.asset
        width = len(self.angle)
        points, centers, frames, material_s, triangles, seams = [], [], [], [], [], []
        caps_p, caps_n, caps_t, caps_uv = [], [], [], []
        vertex_fragment = []
        vertex_offset = 0
        spacing = top.length / a.config.data["cable"]["segments"] / self.settings["rings_per_segment"]
        ring_tolerance = max(1.0e-7, top.length * 1.0e-6)
        for fi, fragment in enumerate(top.fragments):
            lo, hi = fragment[0].lo, fragment[-1].hi
            # Keep global grid rings and insert an exact independent ring at each face.
            grid = np.arange(np.floor(lo / spacing) + 1, np.ceil(hi / spacing)) * spacing
            # A cut numerically coincident with a global ring must replace it.
            # Keeping both collapses a face after the float32 vertex conversion.
            s = np.r_[lo, grid[(grid > lo + ring_tolerance) & (grid < hi - ring_tolerance)], hi]
            rod = poses[[c.body for c in fragment]]
            pa = rod[0, :3] + rotate(rod[0, 3:], [0, 0, -fragment[0].length / 2])
            pb = rod[-1, :3] + rotate(rod[-1, 3:], [0, 0, fragment[-1].length / 2])
            qa, qb = rod[0, 3:].copy(), rod[-1, 3:].copy()
            for end in (0, 1):
                if (end == 0 and fi != 0) or (end == 1 and fi != len(top.fragments) - 1):
                    continue
                plug = poses[a.plug_bodies[end]]
                mount = a.specs[end]["mount"]
                p = plug[:3] + rotate(plug[3:], mount["position_m"])
                q = multiply(plug[3:], mount["quaternion_xyzw"])
                if end:
                    pb, qb = p, multiply(q, np.array([0.0, 1, 0, 0]))
                else:
                    pa, qa = p, q
            knots = np.r_[lo, [(c.lo + c.hi) / 2 for c in fragment], hi]
            kp = np.vstack((pa, rod[:, :3], pb))
            kq = np.vstack((qa, rod[:, 3:], qb))
            i = np.clip(np.searchsorted(knots, s, side="right") - 1, 0, len(knots) - 2)
            t = ((s - knots[i]) / (knots[i + 1] - knots[i]))[:, None]
            p0, p1 = kp[i], kp[i + 1]
            scale = np.linalg.norm(p1 - p0, axis=1, keepdims=True)
            d0 = rotate(kq[i], np.array([0.0, 0, 1])) * scale
            d1 = rotate(kq[i + 1], np.array([0.0, 0, 1])) * scale
            center = (
                (2 * t**3 - 3 * t**2 + 1) * p0
                + (t**3 - 2 * t**2 + t) * d0
                + (-2 * t**3 + 3 * t**2) * p1
                + (t**3 - t**2) * d1
            )
            q = slerp(kq[i], kq[i + 1], t)
            cross = (
                a.radius_at(s)[:, None, None]
                * np.stack((np.cos(self.angle), np.sin(self.angle), np.zeros(width)), axis=-1)[None]
            )
            p = (center[:, None] + rotate(q[:, None], cross)).reshape(-1, 3)
            j = np.arange(len(s) - 1)[:, None] * width + np.arange(width - 1)
            face = np.stack(
                (np.stack((j, j + 1, j + width), axis=-1), np.stack((j + 1, j + width + 1, j + width), axis=-1)),
                axis=-2,
            ).reshape(-1, 3)
            triangles.append(face + vertex_offset)
            seams.append(
                (np.arange(len(s)) * width + vertex_offset, np.arange(len(s)) * width + width - 1 + vertex_offset)
            )
            points.append(p)
            centers.append(center)
            frames.append(q)
            material_s.append(s)
            vertex_fragment.extend([fi] * len(p))
            for end, ring in ((0, p[:width]), (1, p[-width:])):
                off = sum(len(v) for v in caps_p)
                cp = np.vstack((center[0 if end == 0 else -1], ring))
                cn = rotate(q[0 if end == 0 else -1], [0, 0, -1 if end == 0 else 1])
                k = np.arange(1, width)
                ct = np.stack(
                    (np.zeros(len(k), dtype=int), k + 1 if end == 0 else k, k if end == 0 else k + 1), axis=-1
                )
                caps_p.append(cp)
                caps_n.append(np.tile(cn, (len(cp), 1)))
                caps_t.append(ct + off)
                caps_uv.append(
                    np.column_stack(
                        (
                            np.r_[0.5, self.angle / (2 * np.pi)],
                            np.full(width + 1, (lo if end == 0 else hi) / self.settings["repeat_length_m"]),
                        )
                    )
                )
            vertex_offset += len(p)
        self.points = np.concatenate(points).astype(np.float32)
        self.triangles = np.concatenate(triangles).astype(np.int32)
        self.seam = tuple(np.concatenate([v[k] for v in seams]) for k in (0, 1))
        self.normals = normals(self.points, self.triangles, seam=self.seam).astype(np.float32)
        self.centers, self.frames, self.s = np.concatenate(centers), np.concatenate(frames), np.concatenate(material_s)
        self.uv = (
            np.stack(
                np.broadcast_arrays(
                    self.angle[None, :] / (2 * np.pi), self.s[:, None] / self.settings["repeat_length_m"]
                ),
                axis=-1,
            )
            .reshape(-1, 2)
            .astype(np.float32)
        )
        self.vertex_fragment = np.array(vertex_fragment)
        self.cap_points = np.concatenate(caps_p).astype(np.float32)
        self.cap_normals = np.concatenate(caps_n).astype(np.float32)
        self.cap_triangles = np.concatenate(caps_t).astype(np.int32)
        self.cap_uv = np.concatenate(caps_uv).astype(np.float32)
        self.revision = top.revision
        return self.points, self.normals
