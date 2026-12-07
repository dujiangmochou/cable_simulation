# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Explicit three-wire fixtures for action verification, not random-policy tests."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cable_sim.episodes import EpisodeGenerator
from cable_sim.examples.cable._cut_collection_basket import CollectionBasket
from cable_sim.examples.cable._workcell_clearance import WorkcellClearance
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

from ._context import EpisodeSkillContext
from ._dynamics import _DynamicEpisodeRuntime


class _SkillTray(CollectionBasket):
    """Original side basket, with length matching the 0.85 m table side."""

    center = np.array([-1.035, -0.125])
    size = np.array([0.55, 0.85])


class _LegacySkillTray(CollectionBasket):
    center = np.array([-0.03, -0.015])
    size = np.array([0.68, 0.25])
    floor, rim, wall = 0.75, 0.82, 0.006

    @property
    def boxes(self):
        return [part for part in super().boxes if "hook" not in part[0]]


def _make_profile(name, seed):
    generator = EpisodeGenerator(catalog=Path(__file__).parents[1] / "configs/cable_templates")
    s = generator.settings
    s["removal"]["wire_count"] = {"distribution": "constant", "value": 3}
    s["removal"]["target_count"] = 1
    s["cable"]["product"] = {"distribution": "constant", "value": "usb_cc_60w_pvc_0p5m_black"}
    for key in (
        "length_scale",
        "length_scale_removal",
        "diameter_scale",
        "density_scale",
        "rigidity_scale",
        "relief_length_scale",
    ):
        s["cable"][key] = {"distribution": "constant", "value": 1.0}
    s["simulation"].update(substeps=32, iterations=32, removal_iterations=32, rigid_body_contact_buffer_size=512)
    record = generator.generate("removal", seed)
    placements = [([-0.28, -0.22, 0.78], [1, 0, 0]), ([-0.28, 0.24, 0.78], [1, 0, 0]), ([0.58, -0.40, 0.78], [0, 1, 0])]
    for wire, (start, direction) in zip(record.data["wires"], placements, strict=True):
        cable = wire["config"]["cable"]
        wire["config"]["simulation"]["rigid_body_contact_buffer_size"] = 512
        wire["initial_points_m"] = (
            np.asarray(start)
            + np.linspace(0, cable["length_m"], cable["segments"] + 1)[:, None] * np.asarray(direction)
        ).tolist()
        wire["initial_axial_prestrain"] = 0.0
        wire["initial_twist_rad"] = 0.0
        wire["initial_roll_rad"] = 0.0
        cable["plasticity"]["initial_plastic_curvature_per_m"] = [0, 0, 0]
        cable["plasticity"].pop("initial_plastic_curvature_profile", None)
        wire["initialization"] = {"kind": "authored_straight_action_fixture", "endpoint_policy": "exposed"}
    task = record.data["task"]
    task["target_ids"] = [record.data["wires"][0]["id"]]
    task["cut_budget"] = 0 if name == "core" else 1
    task["allowed_cut_intervals_fraction"] = [[0.10, 0.85]]
    task["constraints"] = []
    if name == "extended":
        task["constraints"] = [{"type": "fixed_endpoint", "cable_id": task["target_ids"][0], "end": 1}]
    task["collection_bounds_m"] = [[-1.306, -0.546, 0.383], [-0.764, 0.296, 0.76]]
    record.data["skill_fixture"] = {
        "profile": name,
        "distribution": "authored_separated_three_wire_action_fixture",
        "template": "usb_cc_60w_pvc_0p5m_black",
        "tray": "original_left_table_edge_basket",
        "fixture_version": 3,
        "tray_center_m": _SkillTray.center.tolist(),
        "basket_size_m": _SkillTray.size.tolist(),
        "layout_reason": "User requested the original side basket, with length matching the table side.",
        "no_random_core_policy_claim": True,
    }
    return record


def _context(record, *, device, checkpoint=None):
    installation = record.data.get("removal_installation")
    if "skill_fixture" not in record.data and not installation:
        raise ValueError("UNSUPPORTED_EPISODE_LAYOUT: expected an explicit skill fixture installation")
    if installation and installation.get("version") != 1:
        raise ValueError("UNSUPPORTED_REMOVAL_INSTALLATION")
    runtime = _DynamicEpisodeRuntime(record, device=device)
    poses = runtime.asset.state.body_q.numpy()
    velocities = runtime.asset.state.body_qd.numpy()
    histories = {name: getattr(runtime.asset.state.vbd, f"cosserat_{name}").numpy() for name in _HISTORY_FIELDS}
    fixture = installation or record.data["skill_fixture"]
    if installation and "rigid_body_contact_buffer_size" in installation:
        runtime.asset.config.data["simulation"]["rigid_body_contact_buffer_size"] = installation[
            "rigid_body_contact_buffer_size"
        ]
    version = fixture.get("fixture_version", 3 if installation else 1)
    tray = _LegacySkillTray() if version < 3 else _SkillTray()
    tray.center = np.asarray(fixture.get("tray_center_m", tray.center)).copy()
    tray.build(runtime.asset.builder, runtime.asset.builder.ShapeConfig(mu=0.65, is_visible=False))
    # Static fixture construction occurs before the first physical step only.
    runtime.asset._build_runtime(device)
    runtime.asset.solver.rigid_body_block_dim = 32
    runtime._sync(runtime.asset)
    for state in (runtime.asset.state, runtime.asset.output):
        state.body_q.assign(poses)
        state.body_qd.assign(velocities)
        for name, values in histories.items():
            getattr(state.vbd, f"cosserat_{name}").assign(values)
            getattr(runtime.asset.solver._cosserat, name).assign(values)
    runtime.robots.bind(runtime.asset.model)
    runtime._drive_warmed = False
    if checkpoint is not None:
        runtime.restore_state(checkpoint)
        runtime._pin_endpoints()
    guard = WorkcellClearance(
        *runtime.robots.arms,
        runtime.robots.spec["rig"],
        table_z=runtime.robots.table_z,
        basket=tray,
        table_bounds_m=runtime.robots.spec["table_bounds_m"],
        cutter_arm_clearance_m=record.data.get("removal_installation", {}).get("cutter_arm_clearance_m", 0.0),
    )
    context = EpisodeSkillContext(runtime, guard, basket=tray)
    context.servo.ik_backend = (installation or {}).get("ik_backend", "newton")
    baseline = record.data.get("removal_installation", {}).get("baseline_material_z_m")
    if baseline is not None:
        lookup = {(wire, lo, hi): z for wire, lo, hi, z in baseline}
        for i, (wire, controller) in enumerate(zip(record.data["wires"], runtime.controllers, strict=True)):
            for cell in controller.topology.cells:
                context.baseline_z[(i, cell.body)] = lookup[(wire["id"], cell.lo, cell.hi)]
    if checkpoint is not None:
        paired = Path(checkpoint).with_suffix(".controller.json")
        if paired.exists():
            encoded = json.loads(paired.read_text())
            if encoded.get("kind") == "mapping":
                from ._checkpoint import _unpack  # noqa: PLC0415

                data = _unpack(encoded)
                if data["snapshot_sha256"] != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest():
                    raise ValueError("PAIRED_BASELINE_SNAPSHOT_HASH_MISMATCH")
                context.baseline_z = data["context"]["baseline_z"]
                context.baseline_checkpoint_source = str(paired.resolve())
    return context
