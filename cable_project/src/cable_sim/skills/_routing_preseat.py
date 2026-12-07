# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Layout-based cable paths and rest-length budgets for routing to a Y clip."""

import math

import numpy as np


def _tangent_path(anchor, entry, center, radius, direction, height, *, minimum_sweep_rad=0.0, samples=48):
    """Return a directed tangent/arc/tangent centerline and its 3-D length [m]."""
    a = np.asarray(anchor, dtype=float)
    b = np.asarray(entry, dtype=float)
    center = np.asarray(center, dtype=float)
    if direction not in ("clockwise", "counterclockwise"):
        raise ValueError("INVALID_ROUTING_DIRECTION")
    if radius <= 0 or not np.isfinite(np.r_[a, b, center, radius, height]).all():
        raise ValueError("INVALID_PEG_GEOMETRY")
    av, bv = a[:2] - center[:2], b[:2] - center[:2]
    ra, rb = np.linalg.norm(av), np.linalg.norm(bv)
    if min(ra, rb) <= radius:
        raise ValueError("ROUTE_ENDPOINT_INSIDE_PEG")
    sign = 1 if direction == "counterclockwise" else -1
    first = math.atan2(av[1], av[0]) + sign * math.acos(radius / ra)
    last = math.atan2(bv[1], bv[0]) - sign * math.acos(radius / rb)
    sweep = (sign * (last - first)) % (2 * math.pi)
    if sweep < minimum_sweep_rad:
        sweep += 2 * math.pi * math.ceil((minimum_sweep_rad - sweep) / (2 * math.pi))
    count = max(samples, math.ceil(samples * sweep / (2 * math.pi)))
    angles = first + sign * np.linspace(0, sweep, count + 1)
    arc = np.column_stack((center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles),
                           np.full(len(angles), height)))
    distance = float(np.linalg.norm(a - arc[0]) + radius * sweep + np.linalg.norm(b - arc[-1]))
    return {"entry_tangent_m": arc[0], "exit_tangent_m": arc[-1], "arc_m": arc,
            "sweep_rad": sweep, "length_m": distance}


def _preseat_candidates(geometry, *, direction=None, d_values_m=(0.04, 0.06, 0.08), helper_offset_m=0.06,
                        margin_manipulation_m=0.02, local_margin_m=0.01, press_horizontal_m=0.03,
                        minimum_sweep_rad=math.pi / 2):
    """Generate feasible material paths; all distances and lengths are in metres.

    Length is based on the unstrained material coordinate, not the current
    centerline length. The local allocation puts remaining slack downstream of
    the planned helper point. The actual allocation must be measured later.
    """
    anchor = np.asarray(geometry["fixed_point_m"], dtype=float)
    center = np.asarray(geometry["center_m"], dtype=float)
    y = np.asarray(geometry["y_pre_m"], dtype=float)
    axis = np.asarray(geometry["y_axis_world"], dtype=float)
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (anchor, center, y, axis)):
        raise ValueError("INVALID_PRESEAT_GEOMETRY")
    axis[2] = 0.0
    if np.linalg.norm(axis) < 1e-9:
        raise ValueError("Y_SLOT_AXIS_INVALID")
    axis /= np.linalg.norm(axis)
    if np.dot(axis, y - center) < 0:
        axis = -axis
    available = float(geometry["available_material_length_m"])
    radius = float(geometry["peg_radius_m"] + geometry["cable_radius_m"])
    peg_height = float(geometry["peg_contact_height_m"])
    peg_top = float(geometry["peg_top_m"])
    press_height = float(geometry["y_press_height_m"])
    numbers = [available, helper_offset_m, margin_manipulation_m, local_margin_m, press_horizontal_m,
               minimum_sweep_rad, radius, peg_height, peg_top, press_height, *d_values_m]
    if not np.isfinite(numbers).all() or available <= 0 or helper_offset_m <= 0 or min(d_values_m) <= 0:
        raise ValueError("INVALID_PRESEAT_BUDGET")
    if min(margin_manipulation_m, local_margin_m, press_horizontal_m, minimum_sweep_rad) < 0:
        raise ValueError("INVALID_PRESEAT_BUDGET")
    if minimum_sweep_rad > 2 * math.pi or press_height > y[2]:
        raise ValueError("INVALID_PRESEAT_BUDGET")
    if not center[2] + geometry["cable_radius_m"] <= peg_height <= peg_top - geometry["cable_radius_m"]:
        raise ValueError("PEG_CONTACT_HEIGHT_OUTSIDE_STEM")
    directions = (direction,) if direction is not None else ("clockwise", "counterclockwise")
    if any(side not in ("clockwise", "counterclockwise") for side in directions):
        raise ValueError("INVALID_ROUTING_DIRECTION")
    pre_entry = y - helper_offset_m * axis
    rows = []
    for side in directions:
        try:
            tangent = _tangent_path(anchor, pre_entry, center, radius, side, peg_height,
                                    minimum_sweep_rad=minimum_sweep_rad)
        except ValueError:
            continue
        for candidate_d in d_values_m:
            d = float(candidate_d)
            held_endpoint = y + d * axis
            required = tangent["length_m"] + helper_offset_m + d
            slack = available - required
            descent = abs(float(y[2] - press_height))
            local_pre = helper_offset_m + d
            local_press = math.hypot(helper_offset_m + press_horizontal_m, descent) + math.hypot(
                d + press_horizontal_m, descent
            )
            delta_press = max(0.0, local_press - local_pre)
            local_available = available - tangent["length_m"]
            local_slack = local_available - local_pre
            row = {
                "direction": side, "d_m": d, "available_material_length_m": available,
                "required_pre_length_m": required, "slack_pre_m": slack,
                "delta_L_press_m": delta_press, "margin_manipulation_m": margin_manipulation_m,
                "local_available_m": local_available, "local_required_pre_m": local_pre,
                "local_slack_m": local_slack, "local_margin_m": local_margin_m,
                "y_pre_m": y.tolist(), "helper_point_m": pre_entry.tolist(),
                "held_cable_endpoint_m": held_endpoint.tolist(), "y_out_direction": axis.tolist(),
                "peg_contact_radius_m": radius, "peg_sweep_rad": tangent["sweep_rad"],
                "entry_tangent_m": tangent["entry_tangent_m"].tolist(),
                "exit_tangent_m": tangent["exit_tangent_m"].tolist(),
                "target_cable_path_m": np.vstack((anchor, tangent["arc_m"], pre_entry, y, held_endpoint)).tolist(),
            }
            row["feasible"] = bool(slack >= delta_press + margin_manipulation_m and
                                   local_slack >= delta_press + local_margin_m)
            rows.append(row)
    return rows
