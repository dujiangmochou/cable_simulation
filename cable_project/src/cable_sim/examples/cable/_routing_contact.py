# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Concentric contact layers for the routing experiment's compressible jacket."""

from itertools import pairwise

import numpy as np

import newton


class CableContactCore:
    """Append harder, massless contact proxies to the existing dynamic rods.

    The outer surface remains the compliant jacket. The smaller capsule models
    its inner bundle, which must react before the center crosses a fixture wall.
    Both layers act on the same body, with normal reactions and Coulomb friction.
    This is a radial contact approximation, not a resolved solid jacket model.
    """

    def __init__(self, radius_m, stiffness_N_m=18000):
        if not np.isfinite(radius_m) or radius_m <= 0:
            raise ValueError("Core radius must be finite and positive [m].")
        if not np.isfinite(stiffness_N_m) or stiffness_N_m <= 0:
            raise ValueError("Core stiffness must be finite and positive [N/m].")
        self.radius, self.stiffness = float(radius_m), float(stiffness_N_m)
        self.shapes = []

    def build(self, builder, cfg):
        """Keep mass/inertia and propagate genuine assembly collision filters."""
        rods = [i for i, label in enumerate(builder.body_label) if label.startswith("cable_segment_")]
        original = {}
        for body in rods:
            candidates = [
                s
                for s in range(builder.shape_count)
                if builder.shape_body[s] == body and builder.shape_type[s] == newton.GeoType.CAPSULE
            ]
            if len(candidates) != 1:
                raise ValueError("Contact core requires exactly one original capsule per rod.")
            original[body] = candidates[0]
            if self.radius >= builder.shape_scale[candidates[0]][0]:
                raise ValueError("Core radius must be smaller than every jacket radius.")
        filters = tuple(builder.shape_collision_filter_pairs)
        material = cfg.copy()
        material.density, material.ke, material.is_visible = 0, self.stiffness, False
        cores = {}
        for body, shape in original.items():
            core = builder.add_shape_capsule(
                body,
                radius=self.radius,
                half_height=float(builder.shape_scale[shape][1]),
                xform=builder.shape_transform[shape],
                cfg=material,
                label=builder.body_label[body] + "/contact_core",
            )
            cores[shape] = core
            self.shapes.append(core)
            builder.add_shape_collision_filter_pair(shape, core)
        for first, second in filters:
            for a in (first, cores.get(first)):
                for b in (second, cores.get(second)):
                    if a is not None and b is not None:
                        builder.add_shape_collision_filter_pair(a, b)
        # Neighboring capsules represent overlapping samples of one continuous
        # material. Their interior layers must not collide with each other.
        for first, second in pairwise(rods):
            for a in (original[first], cores[original[first]]):
                for b in (original[second], cores[original[second]]):
                    builder.add_shape_collision_filter_pair(a, b)


def fixture_stiffness_for_resolution(rod_ke, reference_pair_ke, length, reference_length):
    """Preserve compliant guide stiffness per unit length under rod subdivision.

    Native contact uses the arithmetic mean of both surface coefficients.
    The fixed guide's coefficient is a contribution to that pair law, not
    structural guide elasticity. A zero contribution still gives positive
    contact stiffness and Coulomb friction when rod_ke is positive.
    """
    if min(rod_ke, reference_pair_ke, length, reference_length) <= 0:
        raise ValueError("Resolution normalization requires positive reference values.")
    pair = reference_pair_ke * length / reference_length
    fixture = 2 * pair - rod_ke
    if fixture < -1e-8:
        raise ValueError("This resolution needs a per-pair material law beyond native arithmetic mixing.")
    return max(0.0, fixture), pair
