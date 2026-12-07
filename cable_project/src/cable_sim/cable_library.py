# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental cable templates, variants and independent instances.

Mechanical estimates are effective assembled-cable rigidities in SI units.
Every call to ``create`` allocates its own model, velocities and material history.
"""

import copy
import json
import re
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim._residual_shape import resolve_shape
from cable_sim.data_cable import CableAsset, CableAssetConfig

__all__ = ["CableLibrary"]


def _loaded_frames(points, radius, twist_rad, roll_rad=0.0):
    """Build the same transported frames for release bounds and loaded states."""
    n = len(points) - 1
    rod = newton.Rod(points, radius=radius)
    rod.compute_frames()
    frames = np.array(rod.quaternions)
    for i in range(n):
        # Reproject transported frames onto the actual tangent. Near-parallel
        # float32 edges can otherwise accumulate a small false swing, opening
        # material anchors even for an unstretched loaded centreline.
        z = points[i + 1] - points[i]
        z /= np.linalg.norm(z)
        x = rotate(frames[i], [1, 0, 0])
        x -= (x @ z) * z
        x /= np.linalg.norm(x)
        frames[i] = np.asarray(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
        angle = roll_rad + twist_rad * (i + 0.5) / n
        frames[i] = multiply(frames[i], [0, 0, np.sin(angle / 2), np.cos(angle / 2)])
    return frames


def _set(data, path, value):
    keys = path.split(".")
    current = data
    for key in keys[:-1]:
        current = current[int(key)] if isinstance(current, list) else current[key]
    if isinstance(current, list):
        current[int(keys[-1])] = copy.deepcopy(value)
    else:
        current[keys[-1]] = copy.deepcopy(value)


def _leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix, value


class CableLibrary:
    """Experimental cable catalog; returned configurations never share mutation."""

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory else Path(__file__).parent / "configs/cable_templates"
        self.manifest = json.loads((self.directory / "catalog.json").read_text())
        self._entries = {entry["id"]: entry for entry in self.manifest["assets"]}
        if len(self._entries) != len(self.manifest["assets"]):
            raise ValueError("Duplicate cable product IDs.")

    @property
    def names(self):
        """Stable product IDs in display order."""
        return tuple(self._entries)

    def load(self, asset_id: str) -> CableAssetConfig:
        """Read an independent resolved product configuration by ID."""
        config = CableAssetConfig.load(self.directory / self._entries[asset_id]["config"])
        if config.data["id"] != asset_id:
            raise ValueError("Catalog ID disagrees with product configuration.")
        return config

    def variant(self, asset_id: str, changes: dict, *, variant_id: str) -> CableAssetConfig:
        """Create a traceable variant with dotted configuration paths.

        Radius changes scale line mass, EA and GA by diameter squared, EI and
        GJ by diameter to the fourth power. These are similarity estimates,
        not manufacturer specifications. Explicit overrides take precedence.
        """
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", variant_id) or variant_id in self.names:
            raise ValueError("Use a new lowercase variant ID containing letters, digits, _ or -.")
        config = self.load(asset_id)
        original = copy.deepcopy(config.data)
        base = config.data["cable"]
        if "cable.radius_m" in changes:
            ratio = float(changes["cable.radius_m"]) / base["radius_m"]
            base["linear_density_kg_m"] *= ratio**2
            for key in ("stretch_N", "shear_N", "shear_axes_N", "bend_Nm2", "bend_axes_Nm2", "twist_Nm2"):
                if key in base["section_rigidities"]:
                    exponent = 2 if key.startswith(("stretch", "shear")) else 4
                    scaled = np.asarray(base["section_rigidities"][key]) * ratio**exponent
                    base["section_rigidities"][key] = scaled.tolist()
            base["strain_relief"]["radius_m"] *= ratio
        for path, value in changes.items():
            if not path.startswith(("cable.", "ends.", "simulation.")):
                raise ValueError("Variants may edit cable, ends or simulation fields only.")
            if path in ("ends.0.type", "ends.1.type"):
                index = int(path.split(".")[1])
                if value not in config.data["connector_library"]:
                    raise ValueError(f"Unknown connector {value!r}.")
                if config.data["ends"][index]["type"] != value:
                    config.data["ends"][index] = {"type": value}
            else:
                keys = path.split(".")
                if keys[0] == "ends" and len(keys) > 3:
                    index = int(keys[1])
                    if keys[2] not in config.data["ends"][index]:
                        # Templates may store only per-end overrides. Resolve
                        # inherited geometry before editing a nested field.
                        config.data["ends"][index] = config.connector(index)
                _set(config.data, path, value)
        # Retain both the published product identity and the actual changed values.
        deviations = []
        for section in ("cable", "ends", "simulation"):
            old_section = original[section]
            new_section = config.data[section]
            if section == "ends":
                old_section = {str(i): end for i, end in enumerate(original[section])}
                new_section = {str(i): config.connector(i) for i in (0, 1)}
            old = dict(_leaves(old_section, section))
            new = dict(_leaves(new_section, section))
            for path in old.keys() - new.keys():
                deviations.append({"path": path, "product_preset": old[path], "variant": None, "removed": True})
            for path, value in new.items():
                if value != old.get(path):
                    deviations.append({"path": path, "product_preset": old.get(path), "variant": value})
        config.data["id"] = variant_id
        config.data["name"] = f"{original['name']} / {variant_id}"
        config.data["variant"] = {
            "base_id": asset_id,
            "deviations": deviations,
            "scaling_basis": "Geometric similarity of the assembled cable; requires physical recalibration.",
            "original_records": copy.deepcopy(original["provenance"]["parameters"]),
        }
        for item in deviations:
            if item.get("removed"):
                config.data["provenance"]["parameters"].pop(item["path"], None)
                continue
            config.data["provenance"]["parameters"][item["path"]] = {
                "value": item["variant"],
                "unit": original["provenance"]["parameters"].get(item["path"], {}).get("unit", "configuration"),
                "status": "simulation_estimate",
                "confidence": "low",
                "sources": ["custom_variant"],
                "basis": "User override or geometric similarity scaling; deviates from base product preset.",
            }
        config.validate()
        return config

    @staticmethod
    def save(config: CableAssetConfig, path: str | Path):
        """Save a standalone configuration, resolving external paths before moving."""
        config.validate()
        path = Path(path)
        data = copy.deepcopy(config.data)
        for key in ("texture", "normal_map"):
            if data["cable"]["surface"].get(key):
                data["cable"]["surface"][key] = str((config.directory / data["cable"]["surface"][key]).resolve())
        for spec in data["connector_library"].values():
            if spec["model"]["source"] == "npz":
                spec["model"]["path"] = str((config.directory / spec["model"]["path"]).resolve())
        # Preserve local source/preview references when a configuration moves.
        data["resource_directory"] = str(config.directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    def create(
        self,
        asset: str | CableAssetConfig,
        *,
        origin=(0, 0, 0.5),
        direction=(1, 0, 0),
        initial_points=None,
        initial_twist_rad=0.0,
        initial_roll_rad=0.0,
        initial_material_frames=None,
        **kwargs,
    ) -> CableAsset:
        """Allocate a rod and two rigid plugs, with independent state [m, rad].

        Rest shear/stretch is [0,0,1]. Constant natural curvature [1/m] is
        integrated into reference frames. ``initial_points`` prescribes a
        loaded state without altering the reference or plastic history.
        ``plasticity.initial_plastic_curvature_profile`` adds residual bend
        and twist [1/m], interpolated at normalized material arclength knots.
        It adds to ``initial_plastic_curvature_per_m`` and requires plasticity.
        Experimental ``plasticity.initial_residual_shape`` instead prescribes
        a helical residual template, resolved at the actual cell count. It
        requires bend plasticity and a straight, untwisted natural reference.
        It excludes other initial plastic sources and leaves loaded poses
        independent. Hardening is unchanged; accumulated plastic measures
        start at zero rather than reconstructing a prior loading history.

        ``initial_material_frames`` optionally supplies one loaded xyzw frame
        per cell. Its +Z axis must follow the loaded centerline. It cannot be
        combined with ``initial_twist_rad`` or ``initial_roll_rad``.
        """
        if initial_material_frames is not None and (initial_points is None or initial_twist_rad or initial_roll_rad):
            raise ValueError("Explicit loaded frames require initial points and no additional twist or roll.")
        config = self.load(asset) if isinstance(asset, str) else CableAssetConfig(asset.data, directory=asset.directory)
        c = config.data["cable"]
        residual = (
            resolve_shape(config, _loaded_frames) if c.get("plasticity", {}).get("initial_residual_shape") else None
        )
        rest = c.get("reference", {})
        if rest.get("default_initialization", "straight") != "straight":
            raise ValueError("Use initial_points for loaded initialization; the natural default is straight.")
        if rest.get("rest_shear_stretch", [0, 0, 1]) != [0, 0, 1]:
            raise ValueError("This library supports unsheared, unit-stretch reference rods only.")
        direction, origin = np.asarray(direction, dtype=float), np.asarray(origin, dtype=float)
        if (
            direction.shape != (3,)
            or origin.shape != (3,)
            or not np.isfinite(np.r_[direction, origin]).all()
            or np.linalg.norm(direction) < 1e-12
        ):
            raise ValueError("Require finite origin and a nonzero direction.")
        direction /= np.linalg.norm(direction)
        seed = np.array([0.0, 1.0, 0.0]) if abs(direction[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(seed, direction)
        x /= np.linalg.norm(x)
        q = np.array(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(direction, x), direction)))))
        n, h = c["segments"], c["length_m"] / c["segments"]
        curvature = np.asarray(rest.get("natural_curvature_per_m", [0, 0, 0]), dtype=float)
        if curvature.shape != (3,) or not np.isfinite(curvature).all():
            raise ValueError("Natural curvature requires three finite material-frame values [1/m].")
        angle = np.linalg.norm(curvature) * h
        dq = np.r_[curvature / max(np.linalg.norm(curvature), 1e-30) * np.sin(angle / 2), np.cos(angle / 2)]
        half = np.r_[curvature / max(np.linalg.norm(curvature), 1e-30) * np.sin(angle / 4), np.cos(angle / 4)]
        points, frames = [origin], []
        for _ in range(n):
            frame = multiply(q, half)
            frames.append(frame)
            points.append(points[-1] + h * rotate(frame, [0, 0, 1]))
            q = multiply(q, dq)
        instance = CableAsset(config, np.asarray(points), material_frames=np.asarray(frames), **kwargs)
        instance._initial_residual_shape = residual
        if initial_points is not None or initial_twist_rad or initial_roll_rad:
            self.initialize(
                instance,
                np.asarray(points) if initial_points is None else initial_points,
                twist_rad=initial_twist_rad,
                roll_rad=initial_roll_rad,
                material_frames=initial_material_frames,
            )
        plastic = c.get("plasticity", {})
        initial = np.tile(plastic.get("initial_plastic_curvature_per_m", [0, 0, 0]), (n + 1, 1)).astype(float)
        if residual is not None:
            initial = np.asarray(residual["curvature_per_m"])
        profile = plastic.get("initial_plastic_curvature_profile")
        if profile is not None:
            values = np.asarray(profile["curvature_per_m"])
            # Sample by material arclength, independently of the loaded poses
            # and cell count. The profile adds to the legacy constant history.
            initial += np.column_stack(
                [
                    np.interp(instance.rest_s / instance.rest_s[-1], profile["s_fraction"], values[:, axis])
                    for axis in range(3)
                ]
            )
        if np.any(initial):
            if plastic.get("mode", "off") == "off":
                raise ValueError("Initial plastic history requires an enabled plasticity model.")
            history = np.zeros((instance.model.joint_count, 3), dtype=np.float32)
            dual = np.r_[
                instance.lengths[0] / 2, (instance.lengths[:-1] + instance.lengths[1:]) / 2, instance.lengths[-1] / 2
            ]
            history[instance.material_joints] = dual[:, None] * initial
            for state in (instance.state, instance.output):
                state.vbd.cosserat_plastic.assign(history)
        return instance

    @staticmethod
    def initialize(
        asset: CableAsset,
        points: np.ndarray,
        *,
        twist_rad: float = 0.0,
        roll_rad: float = 0.0,
        material_frames: np.ndarray | None = None,
    ):
        """Set loaded centreline poses and zero velocity; keep reference/history."""
        points = np.asarray(points, dtype=float)
        n = len(asset.rod_bodies)
        if (
            points.shape != (n + 1, 3)
            or not np.isfinite(points).all()
            or np.min(np.linalg.norm(np.diff(points, axis=0), axis=1)) < 1e-8
            or not np.isfinite(twist_rad)
            or not np.isfinite(roll_rad)
        ):
            raise ValueError("Loaded nodes must be finite, noncoincident, and match the rod cell count.")
        if material_frames is None:
            frames = _loaded_frames(points, asset.config.data["cable"]["radius_m"], twist_rad, roll_rad)
        else:
            if twist_rad or roll_rad:
                raise ValueError("Explicit loaded frames cannot be combined with twist or roll.")
            frames = np.asarray(material_frames, dtype=float)
            if frames.shape != (n, 4) or not np.isfinite(frames).all():
                raise ValueError("Loaded material frames require one finite xyzw quaternion per rod cell.")
            tangent = np.diff(points, axis=0)
            tangent /= np.linalg.norm(tangent, axis=1)[:, None]
            if not np.allclose(np.linalg.norm(frames, axis=1), 1, atol=1e-6) or not np.allclose(
                rotate(frames, [0, 0, 1]), tangent, atol=1e-6
            ):
                raise ValueError("Loaded frames must be unit quaternions with +Z along the cell tangent.")
        poses = asset.state.body_q.numpy().copy()
        poses[asset.rod_bodies, :3] = (points[:-1] + points[1:]) / 2
        poses[asset.rod_bodies, 3:] = frames
        for end in (0, 1):
            desired = frames[0] if end == 0 else multiply(frames[-1], [0, 1, 0, 0])
            spec = asset.specs[end]
            q = multiply(desired, inverse(spec["mount"]["quaternion_xyzw"]))
            poses[asset.plug_bodies[end]] = np.r_[
                points[0 if end == 0 else -1] - rotate(q, spec["mount"]["position_m"]), q
            ]
        for state in (asset.state, asset.output):
            state.body_q.assign(poses)
            state.body_qd.zero_()
