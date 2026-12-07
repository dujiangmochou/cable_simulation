# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Local RGB-D observations and force-limited pulling for the workcell demo.

These experimental helpers consume pixels, camera calibration and gripper
feedback. No cable identity, material coordinate or hidden centreline is an
input to endpoint selection or local cut-point estimation.
"""

import ctypes
import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def image_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def camera_metadata(viewer):
    camera = viewer.camera
    width, height = viewer.renderer._screen_width, viewer.renderer._screen_height
    right, up, front = (np.asarray(v) for v in (camera.get_right(), camera.get_up(), camera.get_front()))
    rotation = np.stack((right, -up, front))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, -rotation @ np.asarray(camera.pos)
    focal = height / (2 * np.tan(np.deg2rad(camera.fov) / 2))
    return {
        "resolution_px": [width, height],
        "intrinsics_px": [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
        "world_to_camera": transform.tolist(),
        "depth_source": "Rendered opaque surface depth [m], optical +Z; no body IDs or centreline labels.",
        "near_m": camera.near,
        "far_m": camera.far,
    }


def read_rgbd(viewer):
    """Read the same rendered RGB and opaque surface depth, with top-left origin."""
    rgb = viewer.get_frame().numpy()
    width, height = rgb.shape[1], rgb.shape[0]
    # GL readback is kept here rather than extending Newton's public viewer API.
    gl = viewer.renderer.gl
    previous = gl.GLint()
    gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, ctypes.byref(previous))
    depth = np.empty((height, width), dtype=np.float32)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, viewer.renderer._frame_fbo)
    gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0)
    gl.glReadPixels(0, 0, width, height, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, depth.ctypes.data_as(ctypes.c_void_p))
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous.value)
    near, far = viewer.camera.near, viewer.camera.far
    depth = depth[::-1].copy()
    valid = depth < 1 - 1e-7
    depth = 2 * near * far / (far + near - (2 * depth - 1) * (far - near))
    depth[~valid] = np.nan
    return rgb, depth, camera_metadata(viewer)


def unproject(uv, depth, camera):
    """Convert pixels and optical depth [m] to world points [m]."""
    uv, depth = np.asarray(uv, dtype=float), np.asarray(depth, dtype=float)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(camera["intrinsics_px"]).T
    transform = np.asarray(camera["world_to_camera"])
    return (rays * depth[:, None] - transform[:3, 3]) @ transform[:3, :3]


def project(points, camera):
    transform = np.asarray(camera["world_to_camera"])
    points = np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]
    pixels = points @ np.asarray(camera["intrinsics_px"]).T
    return pixels[:, :2] / pixels[:, 2:3]


def endpoint_candidates(result_dir, rgb, depth, camera, *, table_z, threshold=0.35):
    """Rank SAM3 connector masks using local size, depth and left-hand access."""
    result_dir = Path(result_dir)
    result = json.loads((result_dir / "results.json").read_text())
    if result["status"] != "inference_complete":
        raise ValueError("Require completed SAM3 inference, never synthetic detections.")
    candidates, rejected = [], []
    for row in result["results"]:
        with np.load(result_dir / row["archive"], allow_pickle=False) as archive:
            for index, (mask, score) in enumerate(zip(archive["masks"], archive["scores"], strict=True)):
                if score < threshold:
                    continue
                if mask.shape != depth.shape:
                    raise ValueError("SAM3 masks and RGB-D camera dimensions differ.")
                yy, xx = np.nonzero(mask & np.isfinite(depth))
                entry = {"prompt": row["prompt"], "mask_index": index, "score": float(score)}
                if len(xx) < 12:
                    rejected.append({**entry, "reason": "insufficient_depth_support"})
                    continue
                pixels = np.c_[xx, yy]
                xyz = unproject(pixels, depth[yy, xx], camera)
                center = np.median(xyz, axis=0)
                _, axes = np.linalg.eigh(np.cov(xyz[:, :2], rowvar=False))
                axis = axes[:, -1]
                axis *= 1 if axis[0] >= 0 else -1
                transverse = xyz[:, :2] @ np.array([-axis[1], axis[0]])
                width = float(np.quantile(transverse, 0.95) - np.quantile(transverse, 0.05))
                extent = float(np.ptp(xyz[:, :2] @ axis))
                # This is the calibrated workspace of the existing left hand,
                # not a crop around a known connector or a product-specific ID.
                accessible = -0.32 <= center[0] <= -0.14 and -0.34 <= center[1] <= 0.06
                if not accessible or not table_z + 0.001 <= center[2] <= table_z + 0.040:
                    rejected.append({**entry, "reason": "outside_tabletop_grasp_workspace"})
                    continue
                if not 0.003 <= width <= 0.032 or not 0.016 <= extent <= 0.080:
                    rejected.append({**entry, "reason": "implausible_local_connector_size"})
                    continue
                # Erode the upper visible surface into the housing by half its
                # measured width. This is an explicit RGB-D geometric estimate.
                grasp = center.copy()
                grasp[2] -= width / 2
                candidates.append(
                    {
                        **entry,
                        "pixel_xy": np.median(pixels, axis=0).tolist(),
                        "surface_m": center.tolist(),
                        "grasp_center_m": grasp.tolist(),
                        "axis_world": [*axis.tolist(), 0.0],
                        "housing_width_m": width,
                        "housing_length_m": extent,
                        "rank": float(-center[0] + 0.02 * score),
                    }
                )
    candidates.sort(key=lambda c: c["rank"], reverse=True)
    unique = []
    for candidate in candidates:
        if all(np.linalg.norm(np.array(candidate["surface_m"]) - c["surface_m"]) > 0.015 for c in unique):
            unique.append(candidate)
    return {"candidates": unique, "rejected": rejected, "selected": unique[0] if unique else None}


def local_cut_observation(rgb, depth, camera, grasp, *, table_z, min_distance=0.075, max_distance=0.18):
    """Fit one isolated, elevated visible strand below the held endpoint.

    A local search tube points from the held endpoint toward the work area.
    It intentionally does not trace a strand through the pile or query its ID.
    """
    yy, xx = np.nonzero(np.isfinite(depth))
    xyz = unproject(np.c_[xx, yy], depth[yy, xx], camera)
    grasp = np.asarray(grasp)
    direction = np.array([0.06, -0.01, table_z + 0.025]) - grasp
    direction /= np.linalg.norm(direction)
    delta = xyz - grasp
    along = delta @ direction
    radial = np.linalg.norm(delta - along[:, None] * direction, axis=1)
    visible = (
        (along >= min_distance)
        & (along <= max_distance)
        & (radial < 0.035)
        & (xyz[:, 0] < -0.16)
        & (xyz[:, 2] > table_z + 0.055)
        & (xyz[:, 2] < grasp[2] - 0.035)
    )
    xyz, pixels = xyz[visible], np.c_[xx[visible], yy[visible]]
    if len(xyz) < 20:
        return None
    # A broad tool/robot surface is not an isolated cable. Keep the densest
    # straight local component; reject a second separated component nearby.
    center = np.median(xyz, axis=0)
    values, axes = np.linalg.eigh(np.cov(xyz, rowvar=False))
    tangent = axes[:, -1]
    tangent *= 1 if tangent @ direction > 0 else -1
    residual = np.linalg.norm((xyz - center) - np.outer((xyz - center) @ tangent, tangent), axis=1)
    keep = residual < 0.006
    if keep.mean() < 0.80 or np.sqrt(max(values[-2], 0)) > 0.008 or keep.sum() < 20:
        return None
    xyz, pixels = xyz[keep], pixels[keep]
    center = np.median(xyz, axis=0)
    # Visible front surface -> approximate circular section centre. The radius
    # is estimated from transverse RGB-D support and bounded for thin cables.
    planar = np.array([-tangent[1], tangent[0], 0.0])
    planar /= max(np.linalg.norm(planar), 1e-12)
    width = float(np.quantile(xyz @ planar, 0.95) - np.quantile(xyz @ planar, 0.05))
    radius = float(np.clip(width / 2, 0.001, 0.006))
    center[2] -= radius
    return {
        "point_m": center.tolist(),
        "tangent": tangent.tolist(),
        "support_pixels": len(xyz),
        "pixel_xy": np.median(pixels, axis=0).tolist(),
        "estimated_radius_m": radius,
        "source": "Local visible RGB-D surface; no material-coordinate lookup.",
    }


@dataclass
class PullMonitor:
    """Require pull intent, a stable grip, sustained force and little progress."""

    force_threshold: float = 8.0
    window_s: float = 0.45
    progress_limit_m: float = 0.003
    samples: deque = field(default_factory=deque)

    def update(self, time_s, progress_m, force_n, *, held, pulling):
        if not held or not pulling or not np.isfinite([time_s, progress_m, force_n]).all():
            self.samples.clear()
            return {"blocked": False, "reason": "no_stable_pull", "progress_m": None}
        self.samples.append((float(time_s), float(progress_m), float(force_n)))
        while len(self.samples) > 1 and self.samples[1][0] <= time_s - self.window_s:
            self.samples.popleft()
        duration = time_s - self.samples[0][0]
        progress = float(max(v[1] for v in self.samples) - min(v[1] for v in self.samples))
        force_min = min(v[2] for v in self.samples)
        blocked = (
            duration >= self.window_s - 1e-8 and force_min >= self.force_threshold and progress <= self.progress_limit_m
        )
        return {
            "blocked": bool(blocked),
            "window_s": float(duration),
            "progress_m": progress,
            "minimum_force_N": float(force_min),
            "reason": "sustained_resistance_and_low_progress" if blocked else "pulling_or_waiting_for_evidence",
        }
