# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private collision geometry shared by episode sampling and diagnostics."""

import numpy as np


def _segment_distances(a, b):
    """All clamped segment/segment distances, including parallel axes [m]."""
    p, q = a[:, 0, None], b[None, :, 0]
    u, v = (a[:, 1] - a[:, 0])[:, None], (b[:, 1] - b[:, 0])[None]
    w = p - q
    aa, bb = np.sum(u * u, axis=-1), np.sum(u * v, axis=-1)
    cc, dd, ee = np.sum(v * v, axis=-1), np.sum(u * w, axis=-1), np.sum(v * w, axis=-1)
    den = aa * cc - bb * bb
    s = np.clip(np.divide(bb * ee - cc * dd, den, out=np.zeros_like(den), where=den > 1e-16), 0, 1)
    t = np.clip((bb * s + ee) / np.maximum(cc, 1e-20), 0, 1)
    s = np.clip((bb * t - dd) / np.maximum(aa, 1e-20), 0, 1)
    t = np.clip((bb * s + ee) / np.maximum(cc, 1e-20), 0, 1)
    distance = np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)
    # Test endpoints too, giving the exact parallel/degenerate boundary solution.
    for endpoint in (0, 1):
        rel = a[:, endpoint, None] - b[None, :, 0]
        beta = np.clip(np.sum(rel * v, axis=-1) / np.maximum(cc, 1e-20), 0, 1)
        distance = np.minimum(distance, np.linalg.norm(rel - beta[..., None] * v, axis=-1))
        rel = b[None, :, endpoint] - a[:, 0, None]
        alpha = np.clip(np.sum(rel * u, axis=-1) / np.maximum(aa, 1e-20), 0, 1)
        distance = np.minimum(distance, np.linalg.norm(rel - alpha[..., None] * u, axis=-1))
    return distance


def crossing_order(a, b, minimum_height):
    """Spatial over/under counts at XY crossings, not a knot invariant."""
    p, q = a[:, 0, None], b[None, :, 0]
    u, v = (a[:, 1] - a[:, 0])[:, None], (b[:, 1] - b[:, 0])[None]
    w = q - p

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    den = cross(u, v)
    safe = np.abs(den) > 1e-12
    s = np.divide(cross(w, v), den, out=np.zeros_like(den), where=safe)
    t = np.divide(cross(w, u), den, out=np.zeros_like(den), where=safe)
    valid = safe & (s > 0) & (s < 1) & (t > 0) & (t < 1)
    dz = p[..., 2] + s * u[..., 2] - q[..., 2] - t * v[..., 2]
    over = int(np.count_nonzero(valid & (dz > minimum_height)))
    under = int(np.count_nonzero(valid & (dz < -minimum_height)))
    return {"over": over, "under": under, "mixed": over > 0 and under > 0}
