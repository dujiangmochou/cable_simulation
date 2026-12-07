# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental configurable ManipulationNet routing bench [m, degrees].

This composes the existing CableLibrary fixture interface. CAD meshes retain
their holes and concavities. Clips are fixed guides, with no elastic snap-in.
"""

import copy
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import box_mesh, multiply, normals, rotate
from cable_sim._routing_geometry import (
    ASSET_ROOT,
    FIXTURE_V1_ROOT,
    STEP_CLIP_ROOT,
    Y_CLIP_ROOTS,
    cad_mesh,
    fixture_asset,
    fixture_clearance,
    fixture_guide,
    fixture_spec,
    fixture_wrap,
)

__all__ = ["RoutingBench", "RoutingLayout"]

_TYPES = {"peg", "c", "u", "y", "base"}
_SEGMENTS = {"board_segment_" + part for part in ("bottom_left", "bottom_right", "upper_left", "upper_right")}


class RoutingLayout:
    """Experimental JSON layout with unique fixture IDs and board-hole mounts."""

    def __init__(self, data):
        self.data = copy.deepcopy(data)
        self.validate()

    @classmethod
    def load(cls, path: str | Path | None = None):
        """Read a standalone layout, using the bundled colored demo by default."""
        path = Path(path) if path else Path(__file__).parent / "configs/routing/demo.json"
        return cls(json.loads(path.read_text()))

    def save(self, path: str | Path):
        """Validate and save layout, colors, contact parameters and table height."""
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")

    def validate(self):
        """Reject ambiguous mounts, duplicate IDs and nonphysical dimensions."""
        data = self.data
        board = data["board"]
        if data.get("schema_version") != 1 or any(
            not isinstance(board[key], int) or board[key] < 1 for key in ("rows", "columns")
        ):
            raise ValueError("Require schema 1 and positive integer board rows/columns.")
        mode = board.get("tile_mode", "four_part_module")
        if mode not in ("four_part_module", "segment"):
            raise ValueError("tile_mode must be four_part_module or segment.")
        if board.get("collision", "mesh") not in ("mesh", "solid"):
            raise ValueError("Board collision must be mesh or solid.")
        if mode == "segment":
            segments = board["segments"]
            if len(segments) != board["rows"] or any(
                len(row) != board["columns"] or any(name not in _SEGMENTS for name in row) for row in segments
            ):
                raise ValueError("Specify one original board_segment asset per grid cell.")
            for index, row in enumerate(segments):
                if len({name.startswith("board_segment_bottom") for name in row}) != 1:
                    raise ValueError("Segments in a row must have the same physical height.")
                if index and row[0].startswith("board_segment_bottom"):
                    raise ValueError("Engraved lower pieces belong on the outer front row, not an internal seam.")
        values = [data["table"]["height_m"], data["table"]["thickness_m"], *data["table"]["margin_m"]]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Table height, thickness and margins must be finite and positive.")
        if data["table"]["height_m"] <= data["table"]["thickness_m"] + 0.1:
            raise ValueError("Table height must leave room for the support structure.")
        for value, label, positive in (
            (board.get("offset_xy_m", [0, 0]), "Board offset", False),
            (data["table"].get("size_m", [1, 1]), "Table size", True),
        ):
            if len(value) != 2 or not np.isfinite(value).all() or (positive and min(value) <= 0):
                raise ValueError(f"{label} requires two finite values" + (" > 0." if positive else "."))
        for value in data.get("simulation", {}).values():
            if not isinstance(value, int) or value < 1:
                raise ValueError("Layout simulation counts must be positive integers.")
        for key in ("initial_center_xy_m", "short_center_xy_m"):
            value = data["cable"].get(key, [0, 0])
            if len(value) != 2 or not np.isfinite(value).all():
                raise ValueError(f"{key} requires finite xy coordinates.")
        clearance = data["cable"].get("initial_clearance_m", 0)
        if not np.isfinite([clearance, data["cable"].get("short_yaw_deg", 0)]).all() or clearance < 0:
            raise ValueError("Initial clearance must be nonnegative and placement angles must be finite.")
        if data["cable"].get("initial_surface", "table") not in ("table", "board"):
            raise ValueError("initial_surface must be table or board.")
        if not isinstance(data["cable"].get("hold_plugs", False), bool):
            raise ValueError("hold_plugs must be a boolean.")
        if not 0 <= data["board"]["part_seam_m"] <= 0.001 or not 0 <= data["board"]["module_seam_m"] <= 0.004:
            raise ValueError("Part seams must be <= 1 mm and module seams <= 4 mm.")
        ids = set()
        for item in data["fixtures"]:
            if not item["id"] or item["id"] in ids or item["type"] not in _TYPES:
                raise ValueError("Require unique nonempty IDs and a supported fixture type.")
            ids.add(item["id"])
            fixture_asset(item)
            if fixture_spec(item) and "hole" in item:
                raise ValueError("Replacement fixture mounting pitch requires explicit local_xy_m placement.")
            if len(item["module"]) != 2 or any(
                int(x) != x or not 0 <= x < n
                for x, n in zip(item["module"], (board["rows"], board["columns"]), strict=True)
            ):
                raise ValueError("Module coordinates must be integer [row, column] inside the configured array.")
            if ("hole" in item) == ("local_xy_m" in item):
                raise ValueError("Specify exactly one mounting hole or local coordinate.")
            if fixture_asset(item) == "STEP-Clip" and "hole" in item:
                raise ValueError("STEP-Clip has no mounting holes; place its fixed base with local_xy_m.")
            if "hole" in item and (
                len(item["hole"]) != 2
                or any(
                    int(x) != x or not 0 <= x < n
                    for x, n in zip(item["hole"], (20, 15) if mode == "segment" else (40, 30), strict=True)
                )
            ):
                raise ValueError("A hole must be inside its tile: 20 x 15 for a segment, 40 x 30 for a full module.")
            position = item.get("local_xy_m", [0, 0])
            if (
                len(position) != 2
                or not np.isfinite([*position, item["yaw_deg"], item["height_m"]]).all()
                or item["height_m"] < 0
            ):
                raise ValueError("Require finite position, yaw and nonnegative installation height.")
            if "hole" in item and abs(item["yaw_deg"] / 90 - round(item["yaw_deg"] / 90)) > 1e-6:
                raise ValueError("Hole mounts support quarter-turn orientations; use local_xy_m for an adapter mount.")
            if "material" not in item or "contact" not in item:
                raise ValueError("Every fixture requires material and contact parameters.")
            mat, contact = item["material"], item["contact"]
            if (
                len(mat["color"]) != 3
                or not np.isfinite(mat["color"]).all()
                or min(mat["color"]) < 0
                or max(mat["color"]) > 1
            ):
                raise ValueError("Fixture RGB values must be in [0,1].")
            if not np.isfinite(list(contact.values())).all() or min(contact.values()) < 0 or contact["ke_N_m"] <= 0:
                raise ValueError("Require positive contact stiffness and nonnegative damping/friction/gap.")
        route = data["route"]["fixture_ids"]
        if len(route) < 2 or any(x not in ids for x in route):
            raise ValueError("The route must reference at least two existing fixture IDs.")
        for point in data["route"].get("tail_waypoints_xy_m", []):
            if len(point) != 2 or not np.isfinite(point).all():
                raise ValueError("Tail waypoints require finite xy coordinates in meters.")


class RoutingBench:
    """Experimental fixed bench with segment or four-part-module tiling."""

    def __init__(self, layout: RoutingLayout):
        self.layout = layout
        self.manifest = json.loads((ASSET_ROOT / "manifest.json").read_text())
        data = layout.data
        self.source_manifests = [str(ASSET_ROOT / "manifest.json")]
        if any(fixture_spec(item) for item in data["fixtures"]):
            self.source_manifests.append(str(FIXTURE_V1_ROOT / "manifest.json"))
        if any(fixture_asset(item) == "STEP-Clip" for item in data["fixtures"]):
            self.source_manifests.append(str(STEP_CLIP_ROOT / "manifest.json"))
        for name, root in Y_CLIP_ROOTS.items():
            if any(fixture_asset(item) == name for item in data["fixtures"]):
                self.source_manifests.append(str(root / "manifest.json"))
        self.height = data["table"]["height_m"]
        self.top = self.height + 0.00635
        self.rows, self.columns = data["board"]["rows"], data["board"]["columns"]
        self.tile_mode = data["board"].get("tile_mode", "four_part_module")
        self.offset = np.asarray(data["board"].get("offset_xy_m", [0, 0]), dtype=float)
        self.part_seam = data["board"]["part_seam_m"]
        seam = data["board"]["module_seam_m"]
        if self.tile_mode == "segment":
            self.module_size = np.array([0.2, 0.15])
            self.column_widths = np.full(self.columns, 0.2)
            self.row_heights = np.array(
                [0.18 if row[0].startswith("board_segment_bottom") else 0.15 for row in data["board"]["segments"]]
            )
        else:
            self.module_size = np.array([0.4 + self.part_seam, 0.33 + self.part_seam])
            self.column_widths = np.full(self.columns, self.module_size[0])
            self.row_heights = np.full(self.rows, self.module_size[1])
        self.pitch = self.module_size + seam
        self.size = np.array([self.column_widths.sum(), self.row_heights.sum()]) + seam * np.array(
            [self.columns - 1, self.rows - 1]
        )
        self.table_size = np.asarray(
            data["table"].get("size_m", self.size + np.asarray(data["table"]["margin_m"]) * 2), dtype=float
        )
        if np.any(np.abs(self.offset) + self.size / 2 > self.table_size / 2 + 1e-8):
            raise ValueError("The board outline and offset must fit inside the tabletop without rescaling CAD.")
        self.visuals, self.boxes, self.shapes, self.fixture_poses = [], [], {}, {}
        self._collision_mesh_overrides = {}
        self.uploaded = False
        self.proxy_display = None
        self._assemble()

    def module_origin(self, module):
        """Return a module's lower-left underside world coordinate [m]."""
        row, column = module
        seam = self.layout.data["board"]["module_seam_m"]
        shift = [self.column_widths[:column].sum() + column * seam, self.row_heights[:row].sum() + row * seam]
        return np.r_[self.offset - self.size / 2 + shift, self.height]

    def hole_position(self, module, hole):
        """Resolve the original 10 mm grid, including label strip and part seams."""
        x, y = hole
        if self.tile_mode == "segment":
            row, column = module
            bottom = self.layout.data["board"]["segments"][row][column].startswith("board_segment_bottom")
            return self.module_origin(module) + np.array(
                [0.005 + x * 0.01, (0.035 if bottom else 0.005) + y * 0.01, 0.00635]
            )
        return self.module_origin(module) + np.array(
            [
                0.005 + x * 0.01 + (x >= 20) * self.part_seam,
                0.035 + y * 0.01 + (y >= 15) * self.part_seam,
                0.00635,
            ]
        )

    def fixture_pose(self, item):
        """Resolve the mounting datum; no fixture is rescaled during placement."""
        angle = np.deg2rad(item["yaw_deg"])
        q = np.array([0, 0, np.sin(angle / 2), np.cos(angle / 2)])
        if "hole" in item:
            p = self.hole_position(item["module"], item["hole"])
            # C uses the middle of three screws; Y/base use two 30 mm-apart
            # screws. U uses a separate plate joining board and CAD hole pitch.
            offset = {"y": [0.015, 0, 0], "base": [0, 0.015, 0], "u": [0.015, 0, 0]}.get(item["type"], [0, 0, 0])
            if fixture_asset(item) in Y_CLIP_ROOTS:
                offset = [0.01, 0, 0]
            p += rotate(q, offset)
        else:
            p = self.module_origin(item["module"]) + np.array([*item["local_xy_m"], 0.00635])
        p[2] += item["height_m"] + (0.002 if item["type"] == "u" else 0)
        return np.r_[p, q]

    def _assemble(self):
        data = self.layout.data
        table = data["table"]
        thickness = table["thickness_m"]
        self.boxes.append(
            ("tabletop", [0, 0, self.height - thickness / 2], [*self.table_size / 2, thickness / 2], table["material"])
        )
        leg_height = self.height - thickness
        for x in (-1, 1):
            for y in (-1, 1):
                center = [x * (self.table_size[0] / 2 - 0.07), y * (self.table_size[1] / 2 - 0.07), leg_height / 2]
                self.boxes.append((f"leg_{x}_{y}", center, [0.025, 0.025, leg_height / 2], table["support_material"]))
        for y in (-1, 1):
            self.boxes.append(
                (
                    f"brace_{y}",
                    [0, y * (self.table_size[1] / 2 - 0.07), 0.20],
                    [self.table_size[0] / 2 - 0.07, 0.018, 0.025],
                    table["support_material"],
                )
            )
        for row in range(self.rows):
            for column in range(self.columns):
                origin = self.module_origin([row, column])
                mat = data["board"]["materials"][(row + column) % len(data["board"]["materials"])]
                if self.tile_mode == "segment":
                    self.visuals.append(
                        (
                            f"M{row}{column}/segment",
                            data["board"]["segments"][row][column],
                            np.r_[origin, 0, 0, 0, 1],
                            mat,
                            None,
                        )
                    )
                    continue
                for suffix, shift in (
                    ("bottom_left", [0, 0, 0]),
                    ("bottom_right", [0.2 + self.part_seam, 0, 0]),
                    ("upper_left", [0, 0.18 + self.part_seam, 0]),
                    ("upper_right", [0.2 + self.part_seam, 0.18 + self.part_seam, 0]),
                ):
                    self.visuals.append(
                        (
                            f"M{row}{column}/{suffix}",
                            f"board_segment_{suffix}",
                            np.r_[origin + shift, 0, 0, 0, 1],
                            mat,
                            None,
                        )
                    )
                clip = origin + np.array([0.2 + self.part_seam / 2, 0.18 + self.part_seam / 2, 0.00635])
                self.visuals.append(
                    (
                        f"M{row}{column}/alignment",
                        "board_alignment_clip",
                        np.r_[clip, 0, 0, 0, 1],
                        data["alignment_material"],
                        None,
                    )
                )
        if self.tile_mode == "segment":
            seam = data["board"]["module_seam_m"]
            for row in range(1, self.rows):
                for column in range(1, self.columns):
                    clip = self.module_origin([row, column]) + np.array([-seam / 2, -seam / 2, 0.00635])
                    self.visuals.append(
                        (
                            f"alignment/R{row}C{column}",
                            "board_alignment_clip",
                            np.r_[clip, 0, 0, 0, 1],
                            data["alignment_material"],
                            None,
                        )
                    )
        if data["display"].get("reference_assets", False):
            for i, name in enumerate(("U-Clip", "wire-to-base_adapter", "wire_harness")):
                pose = np.array([-self.size[0] / 2 - 0.12, -0.02 + i * 0.10, self.height, 0, 0, 0, 1])
                self.visuals.append(("reference/" + name, name, pose, data["alignment_material"], None))
        for item in data["fixtures"]:
            pose = self.fixture_pose(item)
            self.fixture_poses[item["id"]] = pose
            self.visuals.append((item["id"], fixture_asset(item), pose, item["material"], item["contact"]))
            if item["type"] == "u":
                base = pose.copy()
                base[2] -= 0.002
                adapter = "U-mount-adapter" if fixture_asset(item) == "U-Clip-wide" else "U-mount-adapter-original"
                self.visuals.append(
                    (item["id"] + "/adapter", adapter, base, data["alignment_material"], item["contact"])
                )
            elif item["type"] == "base" and fixture_asset(item) == "base_connector":
                # The adapter enters the open side of the base. Its keyed
                # axis is a quarter turn from the board-mounted base datum.
                adapter = np.r_[
                    pose[:3] + rotate(pose[3:], [-0.0017, 0, 0.002]),
                    multiply(pose[3:], [0, 0, -np.sqrt(0.5), np.sqrt(0.5)]),
                ]
                self.visuals.append(
                    (
                        item["id"] + "/wire_adapter",
                        "wire-to-base_adapter",
                        adapter,
                        data["alignment_material"],
                        item["contact"],
                    )
                )

    def build(self, builder, cfg):
        """Append fixed meshes and table shapes to the existing cable model."""
        for label, center, half, _mat in self.boxes:
            collision = cfg.copy()
            shape = builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(center)),
                hx=float(half[0]),
                hy=float(half[1]),
                hz=float(half[2]),
                cfg=collision,
                color=_mat["color"],
                label="bench/" + label,
            )
            self.shapes[label] = shape
        if self.layout.data["board"].get("collision", "mesh") == "solid":
            collision = cfg.copy()
            collision.gap = 0.00015
            points, triangles = box_mesh([*self.size / 2, 0.003175])
            # Keep the original mesh contact path, with no bore or seam edges.
            self.shapes["board_surface"] = builder.add_shape_mesh(
                -1,
                xform=wp.transform(wp.vec3(*self.offset, self.height + 0.003175)),
                mesh=newton.Mesh(points, triangles.reshape(-1), compute_inertia=False),
                cfg=collision,
                label="bench/board_surface",
            )
        for label, name, pose, _mat, contact in self.visuals:
            if name.startswith("board_segment") and "board_surface" in self.shapes:
                continue
            collision = cfg.copy()
            collision.gap = 0.00015
            if contact:
                collision.ke, collision.kd, collision.mu, collision.gap = (
                    contact[k] for k in ("ke_N_m", "kd_Ns_m", "friction", "gap_m")
                )
            self.shapes[label] = builder.add_shape_mesh(
                -1,
                xform=wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:])),
                mesh=self._collision_mesh_overrides.get(label, cad_mesh(name)),
                cfg=collision,
                color=_mat["color"],
                label="bench/" + label,
            )

    def route_points(self, config):
        """Author a loaded target; this is a geometric goal, not a routing policy.

        Guides get straight, coaxial passages. Pegs get sampled wrap arcs. The
        remaining material is a free end tail; product length is preserved.
        """
        c = config.data["cable"]
        fixtures = {f["id"]: f for f in self.layout.data["fixtures"]}
        waypoints = []
        for identity in self.layout.data["route"]["fixture_ids"]:
            item, pose = fixtures[identity], self.fixture_poses[identity]
            kind = item["type"]
            if kind == "peg":
                stem, height = fixture_wrap(item)
                radius = stem + c["radius_m"] + 0.0015
                angles = np.deg2rad(np.linspace(item.get("wrap_start_deg", -100), item.get("wrap_end_deg", 100), 30))
                local = np.c_[radius * np.cos(angles), radius * np.sin(angles), np.full(len(angles), height)]
            elif kind in ("c", "u", "y"):
                if fixture_clearance(item) <= c["radius_m"] + item["contact"]["gap_m"]:
                    raise ValueError(f"Jacket does not fit fixture {identity} ({fixture_asset(item)}).")
                center, axis = fixture_guide(item)
                local = np.tile(center, (5, 1))
                local[:, axis] += np.linspace(-0.035, 0.035, 5)
            else:
                spec = fixture_spec(item)
                height = spec["bounds_m"][1][2] + c["radius_m"] + 0.005 if spec else 0.035
                local = np.array([[0, 0, height]])
            waypoints.extend(pose[:3] + rotate(pose[3:], local))
        points = np.asarray(waypoints)
        # Straight leaders keep boots and bulky plugs out of the guide bodies.
        start = points[0] - (points[1] - points[0]) / np.linalg.norm(points[1] - points[0]) * 0.050
        # The jacket fits the low guide plane, but a Schuko housing does not.
        # The held start end has a raised leader so its original plug clears
        # the board; changing the cable's product geometry is unnecessary.
        start[2] = max(start[2], self.top + 0.045)
        points = np.vstack((start, points))
        required = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        remainder = c["length_m"] - required
        if remainder < 0.065:
            raise ValueError(
                f"Route needs at least {required + 0.065:.3f} m; this product is {c['length_m']:.3f} m. Use the initial state or select a longer product."
            )
        # A broad, planar tail uses the extra cable without rescaling the route.
        heading = points[-1] - points[-2]
        heading /= np.linalg.norm(heading)
        for xy in self.layout.data["route"].get("tail_waypoints_xy_m", []):
            delta = np.r_[xy, points[-1, 2]] - points[-1]
            distance = np.linalg.norm(delta)
            if distance < 1e-9:
                continue
            heading = delta / distance
            used = min(remainder, distance)
            points = np.vstack((points, points[-1] + used * heading))
            remainder -= used
            if remainder <= 1e-9:
                break
        if remainder > 1e-9:
            points = np.vstack((points, points[-1] + remainder * heading))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        sample = np.linspace(0, s[-1], c["segments"] + 1)
        return np.column_stack([np.interp(sample, s, points[:, i]) for i in range(3)])

    def compatibility(self, config):
        """Measure axial jacket clearance, separately from elastic clip entry."""
        result = {}
        radius = config.data["cable"]["radius_m"]
        for kind in ("c", "u", "y"):
            items = [f for f in self.layout.data["fixtures"] if f["type"] == kind]
            if not items:
                continue
            # Mixed legacy/replacement layouts must honor their tightest guide.
            item = min(items, key=lambda f: fixture_clearance(f) - f["contact"]["gap_m"])
            name = fixture_asset(item)
            clearance = fixture_clearance(item)
            result[kind] = {
                "asset": name,
                "fixture_id": item["id"],
                "channel_diameter_m": 2 * clearance,
                "jacket_diameter_m": 2 * radius,
                "radial_clearance_m": clearance - radius,
                "axial_passage": bool(clearance > radius + item["contact"]["gap_m"]),
                "entry": "axial threading / open fork only; elastic snap-in and plug threading are not inferred",
            }
        return result

    def render(self, viewer, *, show_proxies=False):
        """Instance the full colored CAD, sharing one prototype per part/material."""
        if self.uploaded and self.proxy_display == show_proxies:
            return
        for label, center, half, mat in self.boxes:
            points, triangles = box_mesh(half)
            points += center
            viewer.log_mesh(
                "bench/" + label,
                wp.array(points, dtype=wp.vec3, device="cpu"),
                wp.array(triangles.reshape(-1), dtype=int, device="cpu"),
                color=tuple(mat["color"]),
                roughness=mat["roughness"],
                metallic=mat.get("metallic", 0),
                hidden=show_proxies,
            )
        groups = {}
        for _label, name, pose, mat, _ in self.visuals:
            groups.setdefault((name, json.dumps(mat, sort_keys=True)), []).append(pose)
        for i, ((name, encoded), poses) in enumerate(groups.items()):
            mesh, mat = cad_mesh(name), json.loads(encoded)
            points, triangles = mesh.vertices, mesh.indices.reshape(-1, 3)
            # STL faces meet at sharp plate edges and screw bores. Averaging
            # their normals makes thin fixture feet look recessed in the board.
            # Split only render vertices; collision surfaces stay identical.
            points = points[triangles].reshape(-1, 3)
            triangles = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
            prototype = f"bench/prototype_{i}"
            viewer.log_mesh(
                prototype,
                wp.array(points, dtype=wp.vec3, device="cpu"),
                wp.array(triangles.reshape(-1), dtype=int, device="cpu"),
                normals=wp.array(normals(points, triangles), dtype=wp.vec3, device="cpu"),
                hidden=True,
                color=tuple(mat["color"]),
                roughness=mat["roughness"],
                metallic=mat.get("metallic", 0),
            )
            viewer.log_instances(
                f"bench/instances_{i}",
                prototype,
                wp.array(poses, dtype=wp.transform, device=viewer.device),
                None,
                wp.array([mat["color"]] * len(poses), dtype=wp.vec3, device=viewer.device),
                None,
                hidden=show_proxies,
            )
        self.uploaded = True
        self.proxy_display = show_proxies
