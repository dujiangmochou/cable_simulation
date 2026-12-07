# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SW-008 CAD fixture assembled with eight existing, independently measured sockets."""

import json
from functools import cache
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim._connector_shapes import add_proxy
from cable_sim._data_cable_geometry import box_mesh, multiply, normals, rotate
from cable_sim.connectors import ConnectorLibrary, SocketAsset


@cache
def _geometry(directory):
    root = Path(directory)
    manifest = json.loads((root / "sw008.json").read_text())
    materials = {
        "case": {"color": [0.10, 0.12, 0.14], "roughness": 0.54, "metallic": 0},
        "pcb": {"color": [0.08, 0.25, 0.13], "roughness": 0.68, "metallic": 0},
        "terminal": {"color": [0.30, 0.60, 0.11], "roughness": 0.56, "metallic": 0},
        "component": {"color": [0.35, 0.38, 0.41], "roughness": 0.42, "metallic": 0.45},
    }
    with np.load(root / "sw008.npz", allow_pickle=False) as meshes:
        parts = [
            (
                item["name"],
                meshes[f"{item['name']}_vertices"],
                meshes[f"{item['name']}_triangles"],
                materials[item["material"]],
            )
            for item in manifest["parts"]
        ]
    return manifest, parts


class EthernetSwitch:
    """Local CAD fixture; +Z is up, banks face -Y and +Y, ports are numbered 1-8.

    Case mass and inertia are explicit simulation estimates. Every port keeps
    SocketAsset's own opening, rear stop, contact geometry and mating measure.
    """

    def __init__(self, directory, *, pose=(0, 0, 0, 0, 0, 0, 1), library=None):
        self.directory = Path(directory).resolve()
        self.manifest, geometry = _geometry(str(self.directory))
        self.pose = np.asarray(pose, dtype=float)
        if self.pose.shape != (7,) or not np.isfinite(self.pose).all() or abs(np.linalg.norm(self.pose[3:]) - 1) > 1e-6:
            raise ValueError("Switch pose requires finite xyz and a unit xyzw quaternion.")
        library = library or ConnectorLibrary.load()
        self.parts = list(geometry)
        self.collision, self.sockets = [], []
        self.body, self.shapes = None, []
        pitch = self.manifest["port_pitch_m"]
        self.panel_bounds = (-pitch / 2 + 0.0001, pitch / 2 - 0.0001, -0.0057, 0.0112)
        for index, port in enumerate(self.manifest["ports"]):
            p = self.pose[:3] + rotate(self.pose[3:], port["position_m"])
            q = multiply(self.pose[3:], port["quaternion_xyzw"])
            self.sockets.append(
                SocketAsset(
                    "rj45",
                    library=library,
                    pose=np.r_[p, q],
                    label=f"switch_port_{index + 1}",
                    panel_bounds_m=self.panel_bounds,
                    panel_screws=False,
                )
            )
        # The CAD body is hollow. Four shell slabs preserve its empty interior.
        # Vent slots and small electronics are retained in the visual mesh.
        for name, lower, upper in (
            ("case_floor", [-0.0387, -0.0482, 0], [0.0387, 0.0486, 0.0016]),
            ("case_lid", [-0.0387, -0.0482, 0.0255], [0.0387, 0.0486, 0.0271]),
            ("case_left", [-0.0387, -0.0482, 0.0016], [-0.0372, 0.0486, 0.0255]),
            ("case_right", [0.0372, -0.0482, 0.0016], [0.0387, 0.0486, 0.0255]),
        ):
            self._box(name, lower, upper, visible=False)
        for bank in (0, 1):
            ports = [p for p in self.manifest["ports"] if p["bank"] == bank]
            left, right = (
                ports[0]["position_m"][0] + self.panel_bounds[0],
                ports[-1]["position_m"][0] + self.panel_bounds[1],
            )
            mouth_y = ports[0]["position_m"][1]
            direction = -1 if bank == 0 else 1
            y0, y1 = sorted((mouth_y + direction * 0.00005, mouth_y - direction * 0.0012))
            for index, (x0, x1) in enumerate(((-0.03708, left), (right, 0.03708))):
                self._box(f"bank_{bank}_side_{index}", [x0, y0, 0.0017], [x1, y1, 0.0251])
            lower_port_edge = ports[0]["position_m"][2] + self.panel_bounds[2]
            self._box(f"bank_{bank}_lower", [left, y0, 0.0017], [right, y1, lower_port_edge])
        self.render_parts = [(name, p, t, normals(p, t), material) for name, p, t, material in self.parts]

    def _box(self, name, lower, upper, *, visible=True):
        lower, upper = np.asarray(lower), np.asarray(upper)
        center, half = (lower + upper) / 2, (upper - lower) / 2
        if np.any(half <= 0):
            raise ValueError("Switch faceplate partition has non-positive size.")
        self.collision.append({"shape": "box", "center_m": center.tolist(), "half_extents_m": half.tolist()})
        if visible:
            p, t = box_mesh(half)
            self.parts.append((name, p + center, t, {"color": [0.14, 0.17, 0.19], "roughness": 0.55, "metallic": 0}))

    def build(self, builder, cfg):
        """Build the fixed CAD case and filter contacts within its static assembly."""
        if self.body is not None or any(s.body is None for s in self.sockets):
            raise ValueError("Build the eight sockets before their owning switch fixture, once per model.")
        self.body = builder.add_link(
            xform=wp.transform(wp.vec3(self.pose[:3]), wp.quat(self.pose[3:])),
            mass=0.25,
            com=wp.vec3(0, 0, 0.01355),
            inertia=wp.mat33(np.diag([0.00022, 0.00015, 0.00032])),
            lock_inertia=True,
            is_kinematic=True,
            label="switch_sw008_case",
        )
        cfg = cfg.copy()
        cfg.density, cfg.is_visible = 0, False
        self.shapes = [add_proxy(builder, self.body, item, cfg) for item in self.collision]
        groups = [self.shapes, *(s.shapes for s in self.sockets)]
        for i, group in enumerate(groups):
            for other in groups[:i]:
                for a in group:
                    for b in other:
                        builder.add_shape_collision_filter_pair(a, b)

    def measure(self, plug_pose):
        """Measure a plug against all eight ports without adding any constraints."""
        return [socket.measure(plug_pose, connector_type="rj45") for socket in self.sockets]
