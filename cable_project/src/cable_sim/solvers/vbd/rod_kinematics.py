# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared target validation, compiled without loading rod/contact adjoints."""

import warp as wp

from newton._src.sim import BodyFlags


@wp.kernel(enable_backward=False)
def _check_targets(
    targets: wp.array[wp.transform],
    flags: wp.array[int],
    worlds: wp.array[int],
    local_worlds: bool,
    error: wp.array[int],
):
    entry = wp.tid()
    body = entry % flags.shape[0]
    if (flags[body] & BodyFlags.KINEMATIC) != 0:
        pose = targets[entry]
        norm = wp.length(wp.transform_get_rotation(pose))
        if not wp.isfinite(wp.transform_get_translation(pose)) or not wp.isfinite(norm) or norm < 1.0e-12:
            wp.atomic_max(error, 0, 1)
        if local_worlds and worlds[body] < 0:
            wp.atomic_max(error, 0, 2)
