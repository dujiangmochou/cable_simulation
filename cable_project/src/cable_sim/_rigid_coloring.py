# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Separate rigid solve groups across known, strongly coupled contacts."""

import numpy as np


def separate_contact_color_domains(builder, prefixes):
    """Keep structural colors and separate selected bodies from other bodies.

    Joint-only coloring can put a stiff rod endpoint and its gripping jaws in
    the same Jacobi batch. Strong tangential rows then fail to converge even
    when the static friction load is small. Splitting known contact domains
    makes those updates Gauss-Seidel without changing any physical property.
    Call after builder.color() and before model finalization.
    """
    prefixes = tuple(prefixes)
    if not prefixes or any(not isinstance(p, str) or not p for p in prefixes):
        raise ValueError("Contact color domains require nonempty body-label prefixes.")
    selected = np.array([label.startswith(prefixes) for label in builder.body_label], dtype=bool)
    if not selected.any() or selected.all():
        raise ValueError("Contact color domains must select some but not all bodies.")
    groups = []
    for domain in (False, True):
        for group in builder.body_color_groups:
            indices = np.asarray(group, dtype=np.int32)
            subset = indices[selected[indices] == domain]
            if len(subset):
                groups.append(subset)
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(builder.body_count)):
        raise ValueError("Structural coloring must include every rigid body exactly once.")
    builder.body_color_groups = groups
