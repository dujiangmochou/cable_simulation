# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reusable visual assets; normal maps are sampled into material-frame normals."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

import newton.viewer
from cable_sim._data_cable_geometry import box_mesh, connector_meshes, loft, normals, rotate


def textures(settings, directory):
    """Return albedo and tangent normal images; generated assets are original."""
    size = 512
    u, v = np.meshgrid(np.arange(size) / size, np.arange(size) / size)
    if settings["finish"] == "braided":
        a = np.sin(2 * np.pi * (12 * u + 6 * v))
        b = np.sin(2 * np.pi * (12 * u - 6 * v))
        height = 0.5 * (a * a + b * b) + 0.1 * np.sin(2 * np.pi * 96 * u)
        intensity = 0.62 + 0.38 * height
    else:
        height = 0.04 * np.sin(2 * np.pi * 24 * u) * np.cos(2 * np.pi * 16 * v)
        intensity = 0.94 + height
    rgb = np.clip(intensity[..., None] * np.asarray(settings["color"]), 0, 1)
    albedo = np.uint8(rgb * 255)
    du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 6
    dv = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 6
    # Images use top-left origin; texture +V runs toward decreasing image rows.
    normal = np.stack((-du, dv, np.ones_like(du)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.uint8(np.clip(normal * 0.5 + 0.5, 0, 1) * 255)
    for key in ("texture", "normal_map"):
        if settings.get(key):
            path = Path(settings[key])
            image = np.asarray(Image.open(path if path.is_absolute() else directory / path).convert("RGB"))
            if key == "texture":
                albedo = image
            else:
                normal = image
    return albedo, normal


def _normal_map_samples(surface, image):
    """Sample the texture in material coordinates, independent of deformation."""
    uv = surface.uv % 1
    h, w = image.shape[:2]
    x, y = uv[:, 0] * w - 0.5, (1 - uv[:, 1]) * h - 0.5
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - ix)[:, None], (y - iy)[:, None]
    value = (
        (1 - fx) * (1 - fy) * image[iy % h, ix % w]
        + fx * (1 - fy) * image[iy % h, (ix + 1) % w]
        + (1 - fx) * fy * image[(iy + 1) % h, ix % w]
        + fx * fy * image[(iy + 1) % h, (ix + 1) % w]
    ) / 127.5 - 1
    value[:, :2] *= surface.settings["normal_strength"]
    return value


def mapped_normals(surface, image, *, samples=None):
    """Transform tangent-map samples into deformed world normals.

    This is a vertex-normal approximation for Newton viewers without a fragment
    normal-map input. It changes shading only, never collision or positions.
    """
    value = _normal_map_samples(surface, image) if samples is None else samples
    width = len(surface.angle)
    normal = surface.normals.astype(float)
    tangent = rotate(
        surface.frames[:, None],
        np.stack((-np.sin(surface.angle), np.cos(surface.angle), np.zeros(width)), axis=-1)[None],
    ).reshape(-1, 3)
    tangent -= (normal * tangent).sum(axis=1, keepdims=True) * normal
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-20)
    bitangent = np.cross(normal, tangent)
    result = tangent * value[:, 0:1] + bitangent * value[:, 1:2] + normal * np.maximum(value[:, 2:3], 0.05)
    return (result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-20)).astype(np.float32)


class CableRenderer:
    def __init__(self, viewer, asset, surface, *, cube=None, show_proxies=False, prefix="", render_table=True):
        self.viewer, self.asset, self.surface = viewer, asset, surface
        self.albedo, self.normal_map = textures(surface.settings, asset.config.directory)
        self.cube, self.show_proxies = cube, show_proxies
        self.prefix, self.render_table = prefix, render_table
        self.parts = []
        self.socket_parts = []
        self.buffers = {}
        self.topology = {}
        self.rigid_poses = {}
        self.table_uploaded = False
        self.cube_bounds = None
        self.rendered_model = asset.model
        self.normal_cache = None
        for end, spec in enumerate(asset.specs):
            if spec["model"]["source"] == "npz":
                path = asset.config.directory / spec["model"]["path"]
                with np.load(path, allow_pickle=False) as mesh:
                    parts = [("imported", mesh["vertices"], mesh["triangles"], spec["materials"]["plastic"])]
            else:
                parts = connector_meshes(spec)
            # Merge pieces sharing a material, including the contact pins.
            groups = {}
            for name, points, triangles, material in parts:
                key = json.dumps(material, sort_keys=True)
                groups.setdefault(key, []).append((points, triangles, name))
            for key, pieces in groups.items():
                points, triangles = [], []
                offset = 0
                for p, t, _name in pieces:
                    points.append(p)
                    triangles.append(t + offset)
                    offset += len(p)
                p, t = np.concatenate(points), np.concatenate(triangles)
                self.parts.append((end, f"plug_{end}/{pieces[0][2]}", p, t, normals(p, t), json.loads(key)))
        for socket in getattr(asset, "sockets", ()):
            groups = {}
            for _name, p, t, mat in socket.parts:
                groups.setdefault(json.dumps(mat, sort_keys=True), []).append((p, t))
            for i, (key, pieces) in enumerate(groups.items()):
                points, triangles, offset = [], [], 0
                for p, t in pieces:
                    points.append(p)
                    triangles.append(t + offset)
                    offset += len(p)
                p, t = np.concatenate(points), np.concatenate(triangles)
                self.socket_parts.append((socket.body, f"{socket.label}/{i}", p, t, normals(p, t), json.loads(key)))

    def _mesh(self, name, points, triangles, normal, material, *, uv=None, texture=None, hidden=False):
        # Surface and parametric rigid meshes are authored on the CPU. The GL
        # viewer can pack them there without a CPU -> CUDA -> CPU round-trip.
        device = "cpu" if isinstance(self.viewer, newton.viewer.ViewerGL) else self.asset.model.device
        if (
            name not in self.buffers
            or len(self.buffers[name][0]) != len(points)
            or len(self.buffers[name][1]) != triangles.size
        ):
            arrays = [
                wp.array(points, dtype=wp.vec3, device=device),
                wp.array(triangles.reshape(-1), dtype=wp.int32, device=device),
                wp.array(normal, dtype=wp.vec3, device=device),
                None if uv is None else wp.array(uv, dtype=wp.vec2, device=device),
            ]
            self.buffers[name] = arrays
            self.topology[name] = (np.asarray(triangles).copy(), None if uv is None else np.asarray(uv).copy())
        p, t, n, u = self.buffers[name]
        p.assign(np.asarray(points, dtype=np.float32))
        n.assign(np.asarray(normal, dtype=np.float32))
        old_triangles, old_uv = self.topology[name]
        if not np.array_equal(old_triangles, triangles):
            t.assign(np.asarray(triangles.reshape(-1), dtype=np.int32))
            self.topology[name] = (np.asarray(triangles).copy(), old_uv)
        if u is not None and not np.array_equal(old_uv, uv):
            u.assign(np.asarray(uv, dtype=np.float32))
            self.topology[name] = (self.topology[name][0], np.asarray(uv).copy())
        self.viewer.log_mesh(
            f"{self.prefix}/{name}" if self.prefix else name,
            p,
            t,
            normals=n,
            uvs=u,
            texture=texture,
            color=(1.0, 1.0, 1.0) if texture is not None else tuple(material["color"]),
            roughness=material["roughness"],
            metallic=material.get("metallic", 0),
            opacity=material.get("opacity", 1.0),
            hidden=hidden,
            backface_culling=True,
            dynamic=name.startswith("cable/"),
        )

    def _rigid_mesh(self, name, body, points, triangles, normal, material):
        previous = self.rigid_poses.get(name)
        # Do not upload a whole plug mesh for invisible solver jitter. Errors
        # are bounded against the last uploaded pose, so small motion accumulates.
        if previous is not None and previous[1] == self.show_proxies and np.max(np.abs(previous[0] - body)) <= 1e-5:
            return
        self._mesh(
            name,
            body[:3] + rotate(body[3:], points),
            triangles,
            rotate(body[3:], normal),
            material,
            hidden=self.show_proxies,
        )
        self.rigid_poses[name] = (body.copy(), self.show_proxies)

    def render(self, poses):
        # Cutting replaces the physics model and clears the viewer's meshes.
        # Re-upload fixed parts even when their world poses have not changed.
        if self.rendered_model is not self.asset.model:
            self.rigid_poses.clear()
            self.table_uploaded = False
            self.cube_bounds = None
            self.rendered_model = self.asset.model
        s = self.surface
        s.update(poses)
        cache = self.normal_cache
        if (
            cache is None
            or cache[0] is not self.normal_map
            or cache[1] != s.settings["normal_strength"]
            or not np.array_equal(cache[2], s.uv)
        ):
            cache = (
                self.normal_map,
                s.settings["normal_strength"],
                s.uv.copy(),
                _normal_map_samples(s, self.normal_map),
            )
            self.normal_cache = cache
        self._mesh(
            "cable/jacket",
            s.points,
            s.triangles,
            mapped_normals(s, self.normal_map, samples=cache[3]),
            s.settings,
            uv=s.uv,
            texture=self.albedo,
            hidden=self.show_proxies,
        )
        if hasattr(s, "cap_points"):
            self._mesh(
                "cable/caps",
                s.cap_points,
                s.cap_triangles,
                s.cap_normals,
                s.settings,
                uv=s.cap_uv,
                texture=self.albedo,
                hidden=self.show_proxies,
            )
        for end, name, p, t, n, mat in self.parts:
            body = poses[self.asset.plug_bodies[end]]
            self._rigid_mesh(name, body, p, t, n, mat)
        for body_id, name, p, t, n, mat in self.socket_parts:
            body = poses[body_id]
            self._rigid_mesh(name, body, p, t, n, mat)
        # Ground is the tabletop z=0. The visible slab lies entirely below it.
        if self.render_table and not self.table_uploaded:
            p, t = loft([(-0.026, 1.4, 1.05), (-0.001, 1.4, 1.05)], shape="box", count=48)
            self._mesh("scene/table", p, t, normals(p, t), {"color": [0.32, 0.35, 0.39], "roughness": 0.85})
            self.table_uploaded = True
        if self.cube is not None:
            lo, hi = self.cube
            bounds = np.asarray((lo, hi))
            if not np.array_equal(bounds, self.cube_bounds):
                p, t = box_mesh((hi - lo) / 2)
                p += (lo + hi) / 2
                self._mesh("scene/cube", p, t, normals(p, t), {"color": [0.45, 0.48, 0.52], "roughness": 0.55})
                self.cube_bounds = bounds.copy()


class VideoWriter:
    """Stream actual viewer RGB frames to ffmpeg, without a Python video package."""

    def __init__(self, path, fps, *, executable=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps, self.process = fps, None
        self.executable = executable or os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
        if not self.executable:
            raise ValueError("Video export requires ffmpeg on PATH, --ffmpeg, or FFMPEG_BINARY.")

    def write(self, frame):
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Video frames require RGB data.")
        if frame.max() < 5:
            raise RuntimeError(f"Refusing an empty black viewer frame in {self.path}.")
        if self.process is None:
            h, w = frame.shape[:2]
            self.process = subprocess.Popen(
                [
                    self.executable,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{w}x{h}",
                    "-framerate",
                    str(self.fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
            )
        self.process.stdin.write(frame.tobytes())

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed while writing {self.path}.")
            self.process = None
