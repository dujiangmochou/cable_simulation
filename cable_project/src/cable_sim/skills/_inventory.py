# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Account for original materials and connectors against the physical basket."""

from itertools import pairwise

import numpy as np

from cable_sim._data_cable_geometry import rotate
from cable_sim.examples.cable._physical_workcell import collection_inventory


def material_inventory(context):
    """Measure all descendant intervals and original connector destinations."""
    r = context.runtime
    geometry = collection_inventory(r, context.basket)
    poses = r.asset.state.body_q.numpy()
    records, conservative = [], True
    for i, (wire, view, controller) in enumerate(zip(r.record.data["wires"], r.views, r.controllers, strict=True)):
        fragments = r.fragments(i)
        intervals = sorted(f["interval_m"] for f in fragments)
        bodies = [body for f in fragments for body in f["body_ids"]]
        ends = [end for f in fragments for end in f["plug_ends"]]
        covers = bool(
            intervals
            and abs(intervals[0][0]) < 1e-9
            and abs(intervals[-1][1] - controller.topology.length) < 1e-9
            and all(abs(a[1] - b[0]) < 1e-9 for a, b in pairwise(intervals))
            and all(hi > lo for lo, hi in intervals)
        )
        conserved = (
            covers
            and len(bodies) == len(set(bodies))
            and set(bodies) == set(view.rod_bodies)
            and sorted(ends) == [0, 1]
        )
        conservative &= conserved
        records.append(
            {
                "cable_id": wire["id"],
                "material_conserved": conserved,
                "original_length_m": controller.topology.length,
                "descendant_length_m": sum(hi - lo for lo, hi in intervals),
                "original_connector_ends": sorted(ends),
                "connectors": [
                    {"end": end, "body_id": body, "pose_m_xyzw": poses[body].tolist()}
                    for end, body in enumerate(view.plug_bodies)
                ],
                "descendants": [
                    {**f, "physical_basket": g}
                    for f, g in zip(fragments, geometry["wires"][i]["fragments"], strict=True)
                ],
            }
        )
    return {
        "time_s": r.time,
        "all_original_material_conserved": bool(conservative),
        "finite": bool(np.isfinite(poses).all() and np.isfinite(r.asset.state.body_qd.numpy()).all()),
        "original_connector_count": sum(len(w["original_connector_ends"]) for w in records),
        "physical_collection": geometry,
        "materials": records,
        "contact_history": {
            "matching": r.asset.pipeline.contact_matching,
            "solver_history_enabled": r.asset.solver.rigid_contact_history,
            "note": "Disabled matching has no persistent friction cache to restore; current contact rows are saved separately.",
        },
        "contact_capacity": getattr(r, "contact_capacity", None),
    }


def save_contact_rows(context, path):
    """Save solved contact feedback without rerunning collision detection."""
    a = context.runtime.asset
    n = int(a.contacts.rigid_contact_count.numpy()[0])
    arrays = {
        name: getattr(a.contacts, "rigid_contact_" + name).numpy()[:n]
        for name in (
            "shape0",
            "shape1",
            "point0",
            "point1",
            "normal",
            "margin0",
            "margin1",
        )
    }
    arrays["lambda"] = a.solver.body_body_contact_lambda.numpy()[:n]
    arrays["count"] = np.array([n])
    np.savez_compressed(path, **arrays)


def numerical_feedback(context):
    """Measure current solved contact geometry without another collision query."""
    a = context.runtime.asset
    poses, velocities = context._poses, context._velocities
    contacts = a.contacts
    count = int(contacts.rigid_contact_count.numpy()[0])
    maximum = 0.0
    if count:
        bodies = a.model.shape_body.numpy()
        world = []
        for side in (0, 1):
            shapes = getattr(contacts, f"rigid_contact_shape{side}").numpy()[:count]
            points = getattr(contacts, f"rigid_contact_point{side}").numpy()[:count].copy()
            selected = bodies[shapes]
            dynamic = selected >= 0
            points[dynamic] = poses[selected[dynamic], :3] + rotate(poses[selected[dynamic], 3:], points[dynamic])
            world.append(points)
        normal = contacts.rigid_contact_normal.numpy()[:count]
        margins = contacts.rigid_contact_margin0.numpy()[:count] + contacts.rigid_contact_margin1.numpy()[:count]
        maximum = max(0.0, float((margins - np.sum((world[1] - world[0]) * normal, axis=1)).max()))
    material = [b for view in context.runtime.views for b in view.rod_bodies + view.plug_bodies]
    robot_bodies = [body for arm in context.runtime.robots.arms for body in arm.bodies]
    return {
        "finite": bool(np.isfinite(poses).all() and np.isfinite(velocities).all()),
        "max_contact_penetration_m": maximum,
        "contact_count": count,
        "max_absolute_material_coordinate_m": float(np.max(np.abs(poses[material, :3]))),
        "max_robot_body_speed_m_s": float(np.linalg.norm(velocities[robot_bodies, :3], axis=1).max()),
        "max_robot_body_angular_speed_rad_s": float(np.linalg.norm(velocities[robot_bodies, 3:], axis=1).max()),
    }
