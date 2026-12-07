# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Photo-layout fixtures and loaded curves for the tangled-wire workcell."""

import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._data_cable_geometry import box_mesh, loft, normals, rotate
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

SCENE_PATH = Path(__file__).parents[2] / "configs/scenes/dual_franka_tangled_cut.json"


def load_scene(path=None):
    scene = json.loads(Path(path or SCENE_PATH).read_text())
    if scene["schema_version"] != 1 or not scene["wires"]:
        raise ValueError("Require a version-1 scene with at least one wire.")
    if len({wire["id"] for wire in scene["wires"]}) != len(scene["wires"]):
        raise ValueError("Wire instance IDs must be unique.")
    for wire in scene["wires"]:
        values = [wire[k] for k in ("length_m", "mass_scale", "stiffness_scale")]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Wire length, mass and stiffness scales must be positive.")
        if not 0 <= wire["initial_axial_prestrain"] <= 0.02:
            raise ValueError("Initial axial prestrain must be in [0, 0.02].")
        windings = wire.get("initial_coil_windings", 2.0)
        if not np.isfinite(windings) or windings <= 0:
            raise ValueError("Initial coil windings must be finite and positive.")
        if "initial_xy_center_m" in wire:
            center = np.asarray(wire["initial_xy_center_m"])
            if center.shape != (2,) or not np.isfinite(center).all():
                raise ValueError("Initial XY center must contain two finite coordinates in metres.")
    if scene["target_id"] not in {wire["id"] for wire in scene["wires"]}:
        raise ValueError("Target ID must select a scene wire.")
    if "rig" not in scene:
        # Existing custom wire scenes inherit the current installation layout.
        scene["rig"] = json.loads(SCENE_PATH.read_text())["rig"]
    return scene


def wire_config(library, wire, *, segments_per_m, substeps, iterations, surface_sides=20, surface_rings=3):
    base = library.load(wire["product_id"])
    changes = {
        "cable.length_m": wire["length_m"],
        "cable.segments": max(12, int(np.ceil(wire["length_m"] * segments_per_m))),
        "cable.linear_density_kg_m": base.data["cable"]["linear_density_kg_m"] * wire["mass_scale"],
        "cable.plasticity.mode": "off",
        "cable.surface.sides": surface_sides,
        "cable.surface.rings_per_segment": surface_rings,
        "simulation.substeps": substeps,
        "simulation.iterations": iterations,
        "simulation.friction": 0.65,
        "simulation.rigid_body_contact_buffer_size": 256,
    }
    for key, value in base.data["cable"]["section_rigidities"].items():
        changes[f"cable.section_rigidities.{key}"] = (np.asarray(value) * wire["stiffness_scale"]).tolist()
    for end in (0, 1):
        changes[f"ends.{end}.mass_kg"] = base.connector(end)["mass_kg"] * wire["mass_scale"]
        inertia = base.connector(end)["inertia_kg_m2"]
        if inertia is not None:
            changes[f"ends.{end}.inertia_kg_m2"] = (np.asarray(inertia) * wire["mass_scale"]).tolist()
    if "natural_curvature_per_m" in wire:
        changes["cable.reference.natural_curvature_per_m"] = wire["natural_curvature_per_m"]
    if "color_rgb" in wire:
        changes["cable.surface.color"] = wire["color_rgb"]
        for end in (0, 1):
            for material in ("plastic", "boot"):
                if material in base.connector(end)["materials"]:
                    changes[f"ends.{end}.materials.{material}.color"] = wire["color_rgb"]
    return library.variant(wire["product_id"], changes, variant_id=f"workcell_{wire['id']}")


def loaded_curve(wire, config, index, table_z, *, target=False):
    """Interlaced loops with exactly prescribed loaded cell lengths.

    Curves start in separate height layers and settle through shared contacts.
    They are loaded states, not natural shapes inferred from a coiled photo.
    """
    t = np.linspace(0.22, 2 * np.pi - 0.22, 2401)
    phase = index * 0.91
    radius = 0.062 * (2 + 0.65 * np.cos(3 * t))
    winding = wire.get("initial_coil_windings", 2.0) * t
    raw = np.column_stack((radius * np.cos(winding), radius * np.sin(winding), 0.040 * np.sin(3 * t)))
    rotation = np.array([[np.cos(phase), -np.sin(phase), 0], [np.sin(phase), np.cos(phase), 0], [0, 0, 1]])
    raw = raw @ rotation.T
    raw += [0.06, -0.01, table_z + 0.055 + index * 0.025]
    # Open knot ends are exposed; these are not closed loops or welded ties.
    start_tangent = raw[1] - raw[0]
    start_tangent /= np.linalg.norm(start_tangent)
    end_tangent = raw[-1] - raw[-2]
    end_tangent /= np.linalg.norm(end_tangent)
    raw = np.vstack((raw[0] - 0.075 * start_tangent, raw, raw[-1] + 0.075 * end_tangent))
    if target:
        # A free leader outside the pile gives the stock hand access to a plug.
        leader = np.linspace([-0.26, -0.22, table_z + 0.028], [-0.02, -0.22, table_z + 0.006], 501)
        join = np.linspace(leader[-1], raw[0], 401)[1:]
        raw = np.concatenate((leader, join, raw[1:]))
        tail = np.linspace([-0.02, -0.07, table_z + 0.006], [-0.26, -0.07, table_z + 0.028], 501)
        raw = np.concatenate((raw, np.linspace(raw[-1], tail[0], 401)[1:], tail[1:]))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    n = config.data["cable"]["segments"]
    samples = np.linspace(0, arc[-1], n + 1)
    nodes = np.column_stack([np.interp(samples, arc, raw[:, axis]) for axis in range(3)])
    h = wire["length_m"] * (1 + wire["initial_axial_prestrain"]) / n
    edges = np.diff(nodes, axis=0)
    edges *= h / np.linalg.norm(edges, axis=1)[:, None]
    # Project onto equal loaded cell lengths, avoiding accidental axial preload.
    points = np.vstack((nodes[0], nodes[0] + np.cumsum(edges, axis=0)))
    if "initial_xy_center_m" in wire:
        # Recenter after the length projection, so different cable lengths
        # occupy the same pile rather than producing three separate coils.
        points[:, :2] += np.asarray(wire["initial_xy_center_m"]) - points[:, :2].mean(axis=0)
    return points


class BundleFixture:
    """Copy independent rod builders into one model, retaining state maps."""

    def __init__(self, assets):
        self.assets, self.bodies, self.shapes, self.joints = assets, [], [], []

    def build(self, builder, cfg):
        for asset in self.assets:
            offset, shape_offset, joint_offset = builder.body_count, builder.shape_count, builder.joint_count
            builder.add_builder(asset.builder, label_prefix=asset.config.data["id"])
            self.bodies.append(np.arange(asset.model.body_count) + offset)
            self.shapes.append(np.arange(asset.model.shape_count) + shape_offset)
            self.joints.append(np.arange(asset.model.joint_count) + joint_offset)

    def initialize(self, primary):
        poses = primary.state.body_q.numpy().copy()
        for asset, bodies in zip(self.assets, self.bodies, strict=True):
            poses[bodies] = asset.state.body_q.numpy()
        for state in (primary.state, primary.output):
            state.body_q.assign(poses)
            state.body_qd.zero_()
            for name in _HISTORY_FIELDS:
                field = getattr(state.vbd, f"cosserat_{name}")
                history = field.numpy()
                for asset, joints in zip(self.assets, self.joints, strict=True):
                    history[joints] = getattr(asset.state.vbd, f"cosserat_{name}").numpy()
                field.assign(history)


class Workcell:
    """Finite table and extrusion stand; dimensions are photo estimates [m]."""

    def __init__(self, table_z=0.75, *, rig=None, table_bounds_m=None, table_roughness=0.9):
        self.table_z = table_z
        self.rig = load_scene()["rig"] if rig is None else rig
        self.table_bounds_m, self.table_roughness = table_bounds_m, table_roughness
        self.boxes = []
        self.wheels = []
        self.uploaded_model = None

    def build(self, builder, cfg):
        z = self.table_z
        rig = self.rig
        column = np.asarray(rig["column_center_m"])
        column_half = np.asarray(rig["column_size_m"]) / 2
        beam = np.asarray(rig["beam_center_m"])
        beam_half = np.asarray(rig["beam_size_m"]) / 2
        silver = (0.61, 0.65, 0.68)
        self.boxes = [
            (
                "table/mat",
                (0, -0.12, z - 0.018),
                (0.62, 0.42, 0.018),
                tuple(rig.get("table_color_rgb", (0.90, 0.90, 0.90))),
                0.9,
                0.0,
            ),
            ("stand/column", column, column_half, silver, 0.32, 0.8),
            ("stand/beam", beam, beam_half, silver, 0.32, 0.8),
            ("stand/base_crossbeam", (0, column[1], 0.14), (0.45, 0.04, 0.04), silver, 0.35, 0.8),
        ]
        # Keep contact geometry around the manipulation area. The stand feet,
        # wheels and table legs are visual fixtures below the table.
        collision_names = {"table/mat", "stand/column", "stand/beam"}
        self.wheels = []
        for side in (-1, 1):
            x = side * 0.41
            name = f"stand/foot{side}"
            self.boxes.append((name, (x, -0.06, 0.14), (0.04, 0.57, 0.04), silver, 0.35, 0.8))
            for y in (-0.55, 0.43):
                self.boxes.append(
                    (f"stand/caster_mount{side}{y}", (x, y, 0.09), (0.026, 0.032, 0.022), silver, 0.4, 0.8)
                )
                self.wheels.append((f"stand/wheel{side}{y}", (x, y, 0.039)))
        # Both bases attach to the beam's front face, with local +Z toward -Y.
        for name in ("grasp_arm", "scissor_arm"):
            mount = np.asarray(rig[name]["base_m"])
            self.boxes.append(
                (f"stand/{name}_plate", np.add(mount, (0, 0.02, 0)), (0.085, 0.02, 0.10), (0.4, 0.44, 0.48), 0.4, 0.8)
            )
        for x in (-0.51, 0.51):
            for y in (-0.43, 0.18):
                self.boxes.append(
                    (
                        f"table/leg{x}{y}",
                        (x, y, (z - 0.04) / 2),
                        (0.027, 0.027, (z - 0.04) / 2),
                        (0.5, 0.54, 0.57),
                        0.35,
                        0.8,
                    )
                )
        # Extrusion grooves and horizontal table rails are visual geometry.
        for x in (-0.048, -0.016, 0.016, 0.048):
            self.boxes.append(
                (
                    f"stand/groove{x}",
                    np.add(column, (x, -column_half[1] - 0.001, 0)),
                    (0.003, 0.001, column_half[2] - 0.01),
                    (0.12, 0.15, 0.18),
                    0.7,
                    0.4,
                )
            )
        for dz in (-0.032, 0.032):
            self.boxes.append(
                (
                    f"stand/beam_groove{dz}",
                    np.add(beam, (0, -beam_half[1] - 0.001, dz)),
                    (beam_half[0] - 0.01, 0.001, 0.003),
                    (0.12, 0.15, 0.18),
                    0.7,
                    0.4,
                )
            )
        for y in (-0.44, 0.20):
            self.boxes.append((f"table/rail{y}", (0, y, z - 0.065), (0.54, 0.025, 0.025), (0.5, 0.54, 0.57), 0.4, 0.8))
        camera = rig.get("overhead_camera")
        if camera is not None:
            x, y, lens_z = camera["position_m"]
            boom_z = lens_z + 0.10
            column_top = column[2] + column_half[2]
            self.boxes.extend(
                [
                    (
                        "camera/riser",
                        (x, column[1], (column_top + boom_z) / 2),
                        (0.02, 0.02, (boom_z - column_top) / 2 + 0.02),
                        silver,
                        0.35,
                        0.8,
                    ),
                    (
                        "camera/boom",
                        (x, (y + column[1]) / 2, boom_z),
                        (0.02, abs(column[1] - y) / 2 + 0.02, 0.02),
                        silver,
                        0.35,
                        0.8,
                    ),
                    ("camera/housing", (x, y, lens_z + 0.055), (0.055, 0.04, 0.035), (0.09, 0.11, 0.14), 0.45, 0.3),
                    (
                        "camera/lens_barrel",
                        (x, y, lens_z + 0.015),
                        (0.019, 0.019, 0.012),
                        (0.025, 0.03, 0.035),
                        0.3,
                        0.5,
                    ),
                    (
                        "camera/lens_glass",
                        (x, y, lens_z + 0.002),
                        (0.015, 0.015, 0.001),
                        (0.035, 0.09, 0.13),
                        0.08,
                        0.6,
                    ),
                ]
            )
        if self.table_bounds_m is not None:
            lower, upper = np.asarray(self.table_bounds_m)
            self.boxes[0] = (
                "table/mat",
                (lower + upper) / 2,
                (upper - lower) / 2,
                tuple(rig["table_color_rgb"]),
                self.table_roughness,
                0.0,
            )
        for name, center, half, _color, _roughness, _metallic in self.boxes:
            if name not in collision_names:
                continue
            builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(center)), hx=half[0], hy=half[1], hz=half[2], cfg=cfg, label=name
            )
        builder.add_ground_plane(cfg=cfg)

    def render(self, renderer, model):
        if self.uploaded_model is model:
            return
        for name, center, half, color, roughness, metallic in self.boxes:
            p, t = box_mesh(half)
            p += center
            renderer._mesh(name, p, t, normals(p, t), {"color": color, "roughness": roughness, "metallic": metallic})
        for name, center in self.wheels:
            for part, radius, width, color, metallic in (
                ("tire", 0.038, 0.025, (0.06, 0.07, 0.08), 0.0),
                ("hub", 0.019, 0.027, (0.5, 0.54, 0.58), 0.8),
            ):
                p, t = loft([(-width / 2, 2 * radius, 2 * radius), (width / 2, 2 * radius, 2 * radius)], count=24)
                p = rotate((0, 2**-0.5, 0, 2**-0.5), p) + center
                renderer._mesh(
                    f"{name}/{part}", p, t, normals(p, t), {"color": color, "roughness": 0.65, "metallic": metallic}
                )
        self.uploaded_model = model
