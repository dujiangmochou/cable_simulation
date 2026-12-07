# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental plug library and open, colliding panel receptacles.

Coordinates use metres and xyzw quaternions. Socket local +Z points out of the
panel. Openings extend toward -Z. Geometry and clearances are illustrative.
Insertion resistance uses an optional state machine, not flexible contacts.
"""

import copy
import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._connector_precision import refine_spec, socket_details, socket_profile, socket_wall_meshes
from cable_sim._connector_resistance import SocketState, resistance_parameters
from cable_sim._connector_shapes import add_proxy, clipped_rect, convex_proxy, extrude, profile, ring_prisms
from cable_sim._data_cable_geometry import inverse, multiply, rotate

__all__ = ["ConnectorLibrary", "SocketAsset", "SocketState"]


class ConnectorLibrary:
    """Experimental reusable plug specifications with separate mating geometry."""

    def __init__(self, data: dict):
        if data.get("schema_version") != 1 or not isinstance(data.get("connectors"), dict):
            raise ValueError("Require a version 1 connector library.")
        self.data = copy.deepcopy(data)
        self.data["connectors"] = {name: refine_spec(spec) for name, spec in self.data["connectors"].items()}

    @classmethod
    def load(cls, path: str | Path | None = None):
        """Load bundled or user-supplied connector definitions."""
        if path is None:
            path = Path(__file__).parent / "configs/connectors/library.json"
        return cls(json.loads(Path(path).read_text()))

    @property
    def names(self):
        """All available cable-end types."""
        return tuple(self.data["connectors"])

    @property
    def socket_names(self):
        """Types with an implemented mating receptacle."""
        return tuple(k for k in self.names if k not in ("iec_c13", "iec_c7", "xlr_female"))

    def connector(self, name: str):
        """Return an independent editable plug specification."""
        return copy.deepcopy(self.data["connectors"][name])


class SocketAsset:
    """Experimental open socket with visible and physical walls, holes and stops.

    Mount pose is the world pose of the front opening [m, xyzw]. Plug local +Z
    and socket +Z align when mating. ``measure`` only reports geometry; it never
    attracts, welds or constrains a plug to a receptacle.

    ``panel_bounds_m`` optionally fits the mounting face to a port bank using
    ``(xmin, xmax, ymin, ymax)`` [m]. It must enclose the whole keyed opening.
    ``panel_screws=False`` omits decorative screws in a compact multiport bank.
    These options do not change the mating depth, tongue or latch channel.

    Experimental ``resistance`` overrides insertion, withdrawal and breakaway
    forces [N] and depth thresholds [m]. ``resistance_scale=0`` disables the
    state machine. Parameters are read when CableAsset builds its runtime.
    ``resistance_states`` and signed ``resistance_forces`` [N, positive outward]
    are device arrays indexed by cable end, available after building the asset.
    Force presets are task estimates; they are not product measurements.
    """

    def __init__(
        self,
        connector_type: str,
        *,
        library: ConnectorLibrary | None = None,
        pose=(0, 0, 0, 0, 0, 0, 1),
        clearance_m: float | None = None,
        label: str | None = None,
        panel_bounds_m: tuple[float, float, float, float] | None = None,
        panel_screws: bool = True,
        resistance: dict | None = None,
        resistance_scale: float = 1.0,
    ):
        library = library or ConnectorLibrary.load()
        if connector_type not in library.socket_names:
            raise ValueError(f"No mating receptacle for {connector_type!r}.")
        self._library = library
        self.spec = library.connector(connector_type)
        self.connector_type = connector_type
        self.mating = self.spec["mating"]
        self.resistance = resistance_parameters(connector_type, self.mating, resistance, resistance_scale)
        self.resistance_states = None
        self.resistance_forces = None
        if clearance_m is not None:
            self.mating["clearance_m"] = float(clearance_m)
        if not np.isfinite(self.mating["clearance_m"]) or self.mating["clearance_m"] <= 0:
            raise ValueError("Socket clearance must be finite and positive [m].")
        self.pose = np.asarray(pose, dtype=float)
        if self.pose.shape != (7,) or not np.isfinite(self.pose).all() or abs(np.linalg.norm(self.pose[3:]) - 1) > 1e-6:
            raise ValueError("Socket pose requires finite xyz and a unit xyzw quaternion.")
        self.label = label or f"socket_{connector_type}"
        self.panel_bounds = None if panel_bounds_m is None else np.asarray(panel_bounds_m, dtype=float)
        self.panel_screws = panel_screws
        if self.panel_bounds is not None and (
            self.panel_bounds.shape != (4,)
            or not np.isfinite(self.panel_bounds).all()
            or not self.panel_bounds[0] < 0 < self.panel_bounds[1]
            or not self.panel_bounds[2] < 0 < self.panel_bounds[3]
        ):
            raise ValueError("Panel bounds require finite xmin < 0 < xmax and ymin < 0 < ymax [m].")
        self.body = None
        self.shapes = []
        self.parts = []
        self.collision = []
        self._geometry()
        if self.spec["model"].get("geometry") != "legacy":
            socket_details(self)
        # Convex collision wedges share planar front faces. Keep their visual
        # normals flat rather than averaging a front normal with internal walls.
        self.parts = [
            (name, p[t].reshape(-1, 3), np.arange(t.size, dtype=np.int32).reshape(-1, 3), material)
            for name, p, t, material in self.parts
        ]

    def _visual(self, mesh, name, material, *, radial=False):
        p, t = mesh
        if radial:
            # Radial wedge boundaries are interior collision partition faces.
            # Excluding them from the skin prevents grazing-angle seam artifacts.
            t = np.delete(t, [0, 1, 4, 5], axis=0)
        self.parts.append((name, p, t, material))

    def _solid(self, mesh, name, material, *, radial=False):
        p, t = mesh
        self._visual(mesh, name, material, radial=radial)
        self.collision.append(convex_proxy(p, t))

    def _geometry(self):
        m = self.mating
        precise = self.spec["model"].get("geometry") != "legacy"
        metal = {"color": [0.58, 0.63, 0.69], "roughness": 0.3, "metallic": 1}
        plastic = {"color": [0.09, 0.12, 0.16], "roughness": 0.65, "metallic": 0}
        if self.connector_type == "hdmi":
            plastic = {"color": [0.20, 0.22, 0.25], "roughness": 0.65, "metallic": 0}
        if self.connector_type in ("schuko", "europlug"):
            plastic = {"color": [0.76, 0.77, 0.73], "roughness": 0.48, "metallic": 0}
        width = m["width_m"] + 2 * m["clearance_m"]
        height = m["height_m"] + 2 * m["clearance_m"]
        depth = m["depth_m"]
        outer = profile("rectangle", max(width + 0.012, 0.030), max(height + 0.012, 0.024))
        hole = (
            socket_profile(self.spec, width, height, count=12)
            if precise
            else profile(m["profile"], width, height, count=24)
        )
        if self.panel_bounds is not None:
            xmin, xmax, ymin, ymax = self.panel_bounds
            if np.any(hole.min(axis=0) <= [xmin, ymin]) or np.any(hole.max(axis=0) >= [xmax, ymax]):
                raise ValueError("Panel bounds must enclose the complete keyed opening, including the latch channel.")
            outer = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
        # Full-depth physical walls are partitioned around the opening, never
        # approximated by one solid plate covering the bore.
        wall_depth = m.get("recess_m", depth)
        walls = (
            socket_wall_meshes(outer, hole, wall_depth)
            if precise
            else ring_prisms(outer, hole, -wall_depth, 0, count=24)
        )
        for i, mesh in enumerate(walls):
            self._solid(mesh, f"wall_{i}", plastic, radial=True)
        rim_outer = socket_profile(self.spec, width + 0.0016, height + 0.0016)
        rim_inner = socket_profile(self.spec, width + 0.0007, height + 0.0007)
        for i, mesh in enumerate(ring_prisms(rim_outer, rim_inner, -0.0012, 0.0003, count=48)):
            # Thin decorative metal rim does not add duplicate collision rows.
            self._visual(mesh, f"rim_{i}", metal, radial=True)
        if self.connector_type in ("schuko", "europlug"):
            self._mains_floor(width, height, depth, wall_depth, plastic, metal)
        elif self.connector_type == "xlr":
            insulator = profile("circle", 0.0145, 0.0145, count=24)
            regions = [(-0.008, 0, -0.001, 0.008), (0, 0.008, -0.001, 0.008), (-0.008, 0.008, -0.008, -0.001)]
            for j, (center, bounds) in enumerate(zip(self.spec["pin_centers_m"], regions, strict=True)):
                cell = clipped_rect(insulator, bounds)
                pinhole = (
                    profile(
                        "circle",
                        2 * (self.spec["pin_radius_m"] + 0.0003),
                        2 * (self.spec["pin_radius_m"] + 0.0003),
                        count=12,
                    )
                    + center
                )
                for i, mesh in enumerate(ring_prisms(cell, pinhole, -depth + 0.001, -0.007, center=center, count=12)):
                    self._solid(mesh, f"contact_hole_{j}_{i}", plastic, radial=True)
        elif self.connector_type == "dc_barrel":
            r = m["center_pin_radius_m"]
            p, t = extrude(profile("circle", 2 * r, 2 * r, count=24), -depth + 0.001, -0.0015)
            self._solid((p, t), "center_pin", metal)
        elif self.connector_type == "hdmi":
            mw, mh, _ = self.spec["dimensions_m"]["metal"]
            tongue = extrude(profile("rectangle", mw * 0.70, mh * 0.36), -depth, -0.002)
            insulator = {"color": [0.065, 0.075, 0.09], "roughness": 0.72, "metallic": 0}
            self._solid(tongue, "contact_tongue", insulator)
            gold = {"color": [0.72, 0.48, 0.12], "roughness": 0.3, "metallic": 1}
            for side, count in ((1, 10), (-1, 9)):
                for i in range(count):
                    p, t = extrude(profile("rectangle", mw / 14 * 0.22, 0.00005), -depth + 0.001, -0.0022)
                    p += [(i - (count - 1) / 2) * mw / 14, side * (mh * 0.18 + 0.000025), 0]
                    self._visual((p, t), f"contact_{side}_{i}", gold)
        # Rear stop closes the back without blocking the insertion path.
        self._solid(extrude(outer, -depth - 0.002, -depth), "rear_stop", plastic)
        self.opening = hole
        self.panel_outline = outer

    def _mains_floor(self, width, height, depth, wall_depth, plastic, metal):
        """Keep two separate open pin bores behind the Schuko recess."""
        for side in (-1, 1):
            bounds = (
                (0, 0.5 * (width + 0.012), -0.5 * (height + 0.012), 0.5 * (height + 0.012))
                if side > 0
                else (-0.5 * (width + 0.012), 0, -0.5 * (height + 0.012), 0.5 * (height + 0.012))
            )
            cell = clipped_rect(profile("rectangle", width + 0.012, height + 0.012), bounds)
            center = np.array([side * 0.0095, 0])
            pinhole = profile("circle", 0.0055, 0.0055, count=16) + center
            for i, mesh in enumerate(ring_prisms(cell, pinhole, -depth + 0.002, -wall_depth, center=center, count=16)):
                self._solid(mesh, f"pin_hole_{side}_{i}", plastic, radial=True)
        for sign in (-1, 1):
            p, t = extrude(profile("rectangle", 0.009, 0.001), -0.014, -0.003)
            p[:, 1] += sign * (height / 2 - 0.0006)
            self.parts.append((f"earth_clip_{sign}", p, t, metal))

    def build(self, builder, cfg):
        """Add one kinematic rigid receptacle with massless compound geometry."""
        if self.body is not None:
            raise ValueError("A SocketAsset can be built into only one model.")
        self.body = builder.add_link(
            xform=wp.transform(wp.vec3(self.pose[:3]), wp.quat(self.pose[3:])),
            mass=0.1,
            inertia=wp.mat33(np.eye(3) * 1e-4),
            lock_inertia=True,
            is_kinematic=True,
            label=self.label,
        )
        cfg = cfg.copy()
        cfg.density = 0
        cfg.is_visible = False
        self.shapes = [add_proxy(builder, self.body, item, cfg) for item in self.collision]

    def measure(self, plug_pose, *, connector_type: str | None = None):
        """Return alignment and insertion depth [m, rad], without adding constraints."""
        p = np.asarray(plug_pose)
        qinv = inverse(self.pose[3:])
        local = rotate(qinv, p[:3] - self.pose[:3])
        q = multiply(qinv, p[3:])
        axis = rotate(q, np.array([0.0, 0.0, 1.0]))
        tilt = float(np.arccos(np.clip(axis[2], -1, 1)))
        roll = float(2 * np.arctan2(q[2], q[3]))
        roll = abs((roll + np.pi) % (2 * np.pi) - np.pi)
        if self.connector_type in ("usb_c", "schuko", "europlug"):
            roll = min(roll, abs(np.pi - roll))
        if self.mating["roll_free"]:
            roll = 0.0
        lateral = float(np.linalg.norm(local[:2]))
        plug_type = connector_type or self.connector_type
        compatible = plug_type in self.mating["accepted_types"]
        plug_mating = self._library.connector(plug_type)["mating"] if compatible else self.mating
        tip = local + rotate(q, np.array([0, 0, plug_mating["tip_z_m"]]))
        aligned = bool(compatible and lateral <= self.mating["clearance_m"] * 1.1 and tilt < 0.08 and roll < 0.12)
        seat_error = float(local[2] - plug_mating["seat_origin_z_m"])
        return {
            "compatible": compatible,
            "aligned": aligned,
            "lateral_offset_m": lateral,
            "tilt_rad": tilt,
            "roll_rad": roll,
            "insertion_depth_m": float(max(0, -tip[2])),
            "seat_error_m": seat_error,
            "seated": bool(aligned and abs(seat_error) < 0.0012),
        }
