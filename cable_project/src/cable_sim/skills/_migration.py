# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Migrate uncut material into the existing dynamic dual-Franka installation.

This is a model-construction operation, never a robot action or a checkpoint
restore across incompatible models. Material identities determine every copied
row. The accepted source snapshot and episode remain unchanged.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.episodes import EpisodeRecord
from cable_sim.examples.cable._tangled_workcell import SCENE_PATH
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

from ._profiles import _context, _SkillTray


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _model_fingerprint(runtime):
    """Hash assembled physical arrays and mesh geometry, excluding device pointers."""
    model = runtime.asset.model
    names = (
        "body_mass",
        "body_inertia",
        "body_com",
        "body_flags",
        "gravity",
        "shape_type",
        "shape_body",
        "shape_scale",
        "shape_transform",
        "shape_flags",
        "shape_margin",
        "shape_gap",
        "shape_material_ke",
        "shape_material_kd",
        "shape_material_mu",
        "joint_type",
        "joint_enabled",
        "joint_parent",
        "joint_child",
        "joint_X_p",
        "joint_X_c",
        "joint_axis",
        "joint_target_ke",
        "joint_target_kd",
        "joint_limit_lower",
        "joint_limit_upper",
    )
    arrays = {name: _digest(getattr(model, name).numpy()) for name in names}
    for name in (
        "enabled",
        "linear_stiffness",
        "angular_stiffness",
        "linear_damping",
        "angular_damping",
        "yield_angles",
        "hardening",
        "hardening_iso",
        "flow",
    ):
        array = getattr(model.vbd, "cosserat_" + name, None)
        if array is not None:
            arrays["cosserat_" + name] = _digest(array.numpy())
    meshes = {}
    for index, source in enumerate(runtime.asset.builder.shape_source):
        if source is None:
            continue
        geometry = {}
        for name in ("vertices", "indices"):
            value = getattr(source, name, None)
            if value is not None:
                geometry[name] = _digest(value.numpy() if hasattr(value, "numpy") else np.asarray(value))
        if not geometry:
            raise ValueError("UNHASHED_SHAPE_GEOMETRY:" + str(index))
        meshes[str(index)] = geometry
    physical = {
        "arrays": arrays,
        "mesh_geometry": meshes,
        "substeps": runtime.settings["substeps"],
        "iterations": runtime.asset.solver.iterations,
        "body_contact_capacity": runtime.asset.solver.body_body_contact_buffer_pre_alloc,
        "collision_filter_pairs": sorted(
            [[int(a), int(b)] for a, b in runtime.asset.builder.shape_collision_filter_pairs]
        ),
    }
    return {"sha256": hashlib.sha256(json.dumps(physical, sort_keys=True).encode()).hexdigest(), **physical}


def _identities(runtime):
    """Index bodies by material interval/end and joints by their attachments."""
    bodies, joints = {}, {}
    model = runtime.asset.model
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    for wire, view, controller in zip(runtime.record.data["wires"], runtime.views, runtime.controllers, strict=True):
        cable = wire["id"]
        local = {c.body: (cable, "cell", float(c.lo), float(c.hi)) for c in controller.topology.cells}
        local.update({body: (cable, "connector", end) for end, body in enumerate(view.plug_bodies)})
        for body, identity in local.items():
            if identity in bodies:
                raise ValueError("DUPLICATE_MATERIAL_BODY_IDENTITY")
            bodies[identity] = body
        for joint in view.material_joints:
            identity = (
                cable,
                "connection",
                local[int(parent[joint])],
                local[int(child[joint])],
                tuple(float(v) for v in xp[joint]),
                tuple(float(v) for v in xc[joint]),
            )
            if identity in joints:
                raise ValueError("DUPLICATE_MATERIAL_CONNECTION_IDENTITY")
            joints[identity] = joint
    return bodies, joints


def _pair_rows(source, target):
    if source.keys() != target.keys():
        raise ValueError("MATERIAL_IDENTITIES_DIFFER")
    return np.array(list(source.values()), dtype=int), np.array([target[k] for k in source], dtype=int)


def _install_record(source, installation):
    record = EpisodeRecord(copy.deepcopy(source.data))
    if record.data["scene"] != "removal" or record.data.get("robots"):
        raise ValueError("UNCUT_ROBOT_FREE_REMOVAL_SOURCE_REQUIRED")
    scene = json.loads(SCENE_PATH.read_text())
    z = record.data["generator_config"]["table_height_m"]
    if abs(z - scene["table_top_m"]) > 1e-9:
        raise ValueError("SOURCE_TABLE_HEIGHT_DIFFERS_FROM_INSTALLATION")
    record.data["robots"] = {
        "kind": "removal",
        "robot_contact_gap_m": 0.0004,
        "rig": copy.deepcopy(scene["rig"]),
        "table_bounds_m": [[-0.75, -0.55, z - 0.036], [0.75, 0.30, z]],
    }
    record.data["generator_config"]["robots"]["enabled"] = True
    rig = record.data["robots"]["rig"]
    original_mounts = copy.deepcopy({name: rig[name] for name in ("grasp_arm", "scissor_arm")})
    if "arm_base_spacing_m" in installation:
        spacing = float(installation["arm_base_spacing_m"])
        beam_x, beam_width = float(rig["beam_center_m"][0]), float(rig["beam_size_m"][0])
        # The existing mounting plates are 170 mm wide. Keep them on the beam.
        if not np.isfinite(spacing) or spacing < 0.17 or spacing / 2 + 0.085 > beam_width / 2 + 1e-9:
            raise ValueError("ARM_BASE_SPACING_EXCEEDS_EXISTING_BEAM")
        rig["grasp_arm"]["base_m"][0] = beam_x - spacing / 2
        rig["scissor_arm"]["base_m"][0] = beam_x + spacing / 2
    if "scissor_mount_clock_deg" in installation:
        clock = float(installation["scissor_mount_clock_deg"])
        if not np.isfinite(clock):
            raise ValueError("INVALID_SCISSOR_MOUNT_CLOCK")
        old_clock = float(rig["scissor_arm"].get("mount_clock_deg", 180))
        half_angle = np.deg2rad(clock - old_clock) / 2
        rig["scissor_arm"]["rotation_xyzw"] = multiply(
            rig["scissor_arm"]["rotation_xyzw"], [0, 0, np.sin(half_angle), np.cos(half_angle)]
        ).tolist()
        rig["scissor_arm"]["mount_clock_deg"] = clock
    if "arm_base_spacing_m" in installation or "scissor_mount_clock_deg" in installation:
        old = original_mounts["scissor_arm"]
        new = rig["scissor_arm"]
        delta = multiply(new["rotation_xyzw"], inverse(old["rotation_xyzw"]))
        park = np.asarray(rig["scissor_park_pose"], dtype=float)
        park[:3] = np.asarray(new["base_m"]) + rotate(delta, park[:3] - np.asarray(old["base_m"]))
        park[3:] = multiply(delta, park[3:])
        rig["scissor_park_pose"] = park.tolist()
    if "initial_grasp_pose_m_xyzw" in installation:
        pose = np.asarray(installation["initial_grasp_pose_m_xyzw"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-5:
            raise ValueError("INVALID_INITIAL_GRASP_POSE")
        record.data["robots"]["rig"]["grasp_arm"]["initial_tcp_pose_m_xyzw"] = pose.tolist()
    tray = _SkillTray()
    lower = np.r_[tray.center - tray.size / 2 + tray.wall / 2, tray.floor]
    upper = np.r_[tray.center + tray.size / 2 - tray.wall / 2, tray.rim + 0.025]
    record.data["removal_installation"] = {
        "version": 1,
        "kind": "accepted_material_snapshot_dynamic_dual_franka",
        "tray_center_m": tray.center.tolist(),
        "basket_size_m": tray.size.tolist(),
        "basket_boxes": tray.boxes,
        "source_physics_fingerprint": source.physics_fingerprint,
        "source_collection_bounds_m": copy.deepcopy(record.data["task"]["collection_bounds_m"]),
        "collection_region_basis": "existing side basket inner faces, floor and existing containment rim allowance",
        "scene_sha256": hashlib.sha256(SCENE_PATH.read_bytes()).hexdigest(),
        "mount_layout_change": {
            "source_mounts": original_mounts,
            "resolved_mounts": {name: copy.deepcopy(rig[name]) for name in original_mounts},
            "reason": installation.get("layout_change_reason", "resolved_existing_installation"),
            "existing_beam_retained": True,
        },
        "rigid_body_contact_buffer_size": installation.get("rigid_body_contact_buffer_size", 576),
        "cutter_arm_clearance_m": installation.get("cutter_arm_clearance_m", 0.0),
        "ik_backend": installation.get("ik_backend", "newton"),
        "numeric_change_reason": "Explicit capacity after correcting the URDF contact candidate gap; per-body peak feedback is logged and exhaustion aborts execution.",
    }
    record.data["task"]["collection_bounds_m"] = [lower.tolist(), upper.tolist()]
    # The existing basket uses this geometric tolerance, including connectors.
    record.data["task"]["collection_tolerance_m"] = 0.0005
    record.data["validation"] = {"status": "material_migrated_requires_stability_check"}
    return record


def migrate_material(episode, snapshot, *, device, installation=None):
    """Return the installed context and an exact, identity-based migration audit.

    No dynamics run here. Saved source contact caches currently require a
    separate shape-identity remapper and are rejected rather than discarded.
    The accepted nine-array snapshot has no such caches; its cold contact start
    is explicit and must pass physical stability checks before task execution.
    """
    episode, snapshot = Path(episode), Path(snapshot)
    installation = installation or {}
    if set(installation) - {
        "initial_grasp_pose_m_xyzw",
        "rigid_body_contact_buffer_size",
        "cutter_arm_clearance_m",
        "arm_base_spacing_m",
        "scissor_mount_clock_deg",
        "layout_change_reason",
        "ik_backend",
    }:
        raise ValueError("UNSUPPORTED_INSTALLATION_OVERRIDE")
    if installation.get("ik_backend", "newton") not in ("newton", "frankik"):
        raise ValueError("UNKNOWN_IK_BACKEND")
    capacity = installation.get("rigid_body_contact_buffer_size", 576)
    if type(capacity) is not int or capacity < 576:
        raise ValueError("INVALID_INSTALLATION_CONTACT_CAPACITY")
    margin = installation.get("cutter_arm_clearance_m", 0.0)
    if not np.isfinite(margin) or not 0 <= margin <= 0.04:
        raise ValueError("INVALID_CUTTER_ARM_CLEARANCE")
    source = EpisodeRecord.load(episode)
    meta = json.loads(snapshot.with_suffix(".json").read_text())
    if meta.get("physics_fingerprint") != source.physics_fingerprint:
        raise ValueError("SOURCE_PHYSICS_FINGERPRINT_MISMATCH")
    if meta.get("robots") or meta.get("events") or any(len(f) != 1 for f in meta["fragments"]):
        raise ValueError("UNCUT_ROBOT_FREE_SNAPSHOT_REQUIRED")
    with np.load(snapshot, allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}
    expected = {"body_q", "body_qd", *(f"cosserat_{k}" for k in _HISTORY_FIELDS)}
    if set(arrays) != expected:
        raise ValueError("UNSUPPORTED_SOURCE_CONTACT_OR_STATE_FIELDS:" + str(sorted(set(arrays) ^ expected)))
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("NONFINITE_SOURCE_STATE")
    original = EpisodeRuntime(source, device="cpu", initialize=False)
    if [original.fragments(i) for i in range(len(original.views))] != meta["fragments"]:
        raise ValueError("SOURCE_MATERIAL_TOPOLOGY_DIFFERS")
    if arrays["body_q"].shape != (original.asset.model.body_count, 7) or arrays["body_qd"].shape != (
        original.asset.model.body_count,
        6,
    ):
        raise ValueError("SOURCE_BODY_TOPOLOGY_DIFFERS")
    if not np.allclose(np.linalg.norm(arrays["body_q"][:, 3:], axis=1), 1, atol=1e-4):
        raise ValueError("INVALID_SOURCE_ROTATIONS")
    for field in _HISTORY_FIELDS:
        if arrays[f"cosserat_{field}"].shape != getattr(original.asset.state.vbd, f"cosserat_{field}").numpy().shape:
            raise ValueError("SOURCE_HISTORY_TOPOLOGY_DIFFERS:" + field)
    record = _install_record(source, installation)
    context = _context(record, device=device)
    runtime = context.runtime
    old_bodies, old_joints = _identities(original)
    new_bodies, new_joints = _identities(runtime)
    sb, tb = _pair_rows(old_bodies, new_bodies)
    sj, tj = _pair_rows(old_joints, new_joints)
    mechanical = {}
    for name in ("body_mass", "body_inertia", "body_com"):
        a, b = getattr(original.asset.model, name).numpy()[sb], getattr(runtime.asset.model, name).numpy()[tb]
        mechanical[name] = bool(np.array_equal(a, b))
    if not all(mechanical.values()) or source.data["wires"] != record.data["wires"]:
        raise ValueError("MATERIAL_PHYSICAL_INPUTS_CHANGED")
    checks = {}
    for state in (runtime.asset.state, runtime.asset.output):
        for name in ("body_q", "body_qd"):
            target = getattr(state, name)
            values = target.numpy()
            values[tb] = arrays[name][sb]
            target.assign(values)
            checks[name] = {
                "equal": bool(np.array_equal(target.numpy()[tb], arrays[name][sb])),
                "material_sha256": _digest(arrays[name][sb]),
            }
        for field in _HISTORY_FIELDS:
            name = f"cosserat_{field}"
            target = getattr(state.vbd, name)
            values = target.numpy()
            values[tj] = arrays[name][sj]
            target.assign(values)
            getattr(runtime.asset.solver._cosserat, field).assign(values)
            checks[name] = {
                "equal": bool(np.array_equal(target.numpy()[tj], arrays[name][sj])),
                "material_sha256": _digest(arrays[name][sj]),
            }
    runtime.time = 0.0
    runtime.control_start_time = 0.0
    for controller in runtime.controllers:
        controller._previous_cable = runtime.asset.state.body_q.numpy().copy()
        controller._previous[runtime.tool] = (runtime.tool.mount_pose.copy(), runtime.tool.angle)
    poses = runtime.asset.state.body_q.numpy()
    depth, pair = context.guard.penetration(angle=context.desired_angle)
    if depth > 0.0002:
        raise ValueError("INITIAL_WORKCELL_COLLISION:" + str((depth, pair)))
    for i, controller in enumerate(runtime.controllers):
        for cell in controller.topology.cells:
            context.baseline_z[(i, cell.body)] = float(poses[cell.body, 2])
    record.data["removal_installation"]["baseline_material_z_m"] = [
        [wire["id"], cell.lo, cell.hi, context.baseline_z[(i, cell.body)]]
        for i, (wire, controller) in enumerate(zip(record.data["wires"], runtime.controllers, strict=True))
        for cell in controller.topology.cells
    ]
    audit = {
        "passed": all(c["equal"] for c in checks.values()),
        "source_episode": str(episode.resolve()),
        "source_snapshot": str(snapshot.resolve()),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (episode, snapshot, snapshot.with_suffix(".json"))
        },
        "source_physics_fingerprint": source.physics_fingerprint,
        "workcell_physics_fingerprint": record.physics_fingerprint,
        "assembled_workcell_model": _model_fingerprint(runtime),
        "installed_state_sha256": {
            name: _digest(getattr(runtime.asset.state, name).numpy()) for name in ("body_q", "body_qd")
        },
        "installation_sha256": hashlib.sha256(
            json.dumps(record.data["removal_installation"], sort_keys=True).encode()
        ).hexdigest(),
        "source_time_s": meta["time_s"],
        "new_task_time_s": runtime.time,
        "source_body_count": original.asset.model.body_count,
        "workcell_body_count": runtime.asset.model.body_count,
        "source_joint_count": original.asset.model.joint_count,
        "workcell_joint_count": runtime.asset.model.joint_count,
        "material_body_count": len(sb),
        "material_connection_count": len(sj),
        "mechanical_equal": mechanical,
        "material_state": checks,
        "bodies": [{"identity": k, "source": old_bodies[k], "target": new_bodies[k]} for k in old_bodies],
        "connections": [{"identity": k, "source": old_joints[k], "target": new_joints[k]} for k in old_joints],
        "contact_history": {
            "source_fields": [],
            "transferred_rows": 0,
            "mode": "cold_start_source_has_no_saved_contact_cache",
        },
        "robot_geometry_preflight": {"penetration_m": depth, "pair": pair, "device": "cpu"},
        "task_before": source.data["task"],
        "task_after": record.data["task"],
        "interventions": [
            "construction_only_identity_mapped_material_restore",
            "robot_installation",
            "collection_region_aligned_to_existing_basket",
        ],
    }
    return context, audit
