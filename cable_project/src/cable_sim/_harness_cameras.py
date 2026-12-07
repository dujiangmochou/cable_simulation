# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private calibrated RGB recording for the experimental Z-harness runner.

Importing this module does not initialize Warp or OpenGL. Extrinsics place
OpenCV optical coordinates (+X right, +Y down, +Z forward) in the parent frame.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def look_at_transform(position, target, up):
    """Return optical-camera-to-parent transform from three parent-frame vectors."""
    position, target, up = (np.asarray(v, dtype=float) for v in (position, target, up))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (position, target, up)):
        raise ValueError("Camera vectors must be finite triples")
    forward = target - position
    right = np.cross(forward, up)
    if np.linalg.norm(forward) < 1e-8 or np.linalg.norm(right) < 1e-8:
        raise ValueError("Camera look-at direction and up must be nonzero and independent")
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((right, down, forward))
    result[:3, 3] = position
    return result


def pose_transform(pose):
    """Convert a measured position and xyzw quaternion to a rigid transform."""
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
        raise ValueError("Invalid measured TCP pose")
    x, y, z, w = pose[3:] / np.linalg.norm(pose[3:])
    result = np.eye(4)
    result[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    result[:3, 3] = pose[:3]
    return result


def load_rig(path):
    """Read camera settings and resolve pinhole intrinsics and local extrinsics."""
    rig = copy.deepcopy(json.loads(Path(path).read_text()))
    if rig["schema_version"] != 1:
        raise ValueError("Unsupported camera schema")
    control, capture = rig["control_hz"], rig["capture_hz"]
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (control, capture)):
        raise ValueError("Camera rates must be positive integers")
    if control not in (30, 60) or control % capture:
        raise ValueError("Capture frequency must divide a supported 30 or 60 Hz control frequency")
    rig["stride"] = control // capture
    ids, aspects = set(), set()
    if not rig["cameras"]:
        raise ValueError("At least one camera is required")
    for camera in rig["cameras"]:
        identity = camera["id"]
        if not identity or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identity
        ):
            raise ValueError("Invalid camera id")
        if identity in ids or camera["parent"] not in ("world", "tcp0", "tcp1"):
            raise ValueError("Duplicate camera id or invalid parent")
        ids.add(identity)
        width, height = camera["width"], camera["height"]
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (width, height)):
            raise ValueError("Camera dimensions must be positive integers")
        aspects.add(width / height)
        hfov = camera["horizontal_fov_deg"]
        near, far = camera["near_m"], camera["far_m"]
        if not np.isfinite([hfov, near, far]).all() or not (0 < hfov < 180 and 0 < near < far):
            raise ValueError("Invalid camera field of view or clipping planes")
        focal = width / (2 * math.tan(math.radians(hfov) / 2))
        camera["K"] = [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
        camera["distortion"] = [0.0] * 5
        camera["vertical_fov_deg"] = math.degrees(2 * math.atan(height / (2 * focal)))
        camera["T_parent_camera"] = look_at_transform(camera["position_m"], camera["look_at_m"], camera["up"]).tolist()
    if len(aspects) != 1:
        raise ValueError("Shared harness renderer requires identical camera aspect ratios")
    rig["config_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return rig


def world_transform(camera, tcp):
    """Compose the local optical pose with an integrated TCP pose."""
    local = np.asarray(camera["T_parent_camera"])
    parent = camera["parent"]
    return local if parent == "world" else pose_transform(tcp[int(parent[-1])]) @ local


class _PoseCamera:
    """Adapt a full optical pose to the viewer, retaining wrist roll."""

    def __init__(self, template, camera, transform):
        from pyglet.math import Vec3

        self._template = template
        self.transform = transform
        self.pos = Vec3(*transform[:3, 3])
        self.fov = camera["vertical_fov_deg"]
        self.near, self.far = camera["near_m"], camera["far_m"]
        self.pivot_distance = float(np.linalg.norm(np.subtract(camera["look_at_m"], camera["position_m"])))

    def __getattr__(self, name):
        return getattr(self._template, name)

    def get_up(self):
        from pyglet.math import Vec3

        return Vec3(*-self.transform[:3, 1])

    def get_view_matrix(self, scaling=1.0):
        from pyglet.math import Mat4, Vec3

        position = Vec3(*(self.transform[:3, 3] / scaling))
        return np.array(
            Mat4.look_at(position, position + Vec3(*self.transform[:3, 2]), self.get_up()), dtype=np.float32
        )

    def get_projection_matrix(self):
        from pyglet.math import Mat4

        return np.array(Mat4.perspective_projection(self.width / self.height, self.near, self.far, self.fov))


class _HarnessRenderer:
    def __init__(self, experiment, rig):
        import newton.viewer  # noqa: PLC0415

        largest = max(rig["cameras"], key=lambda c: c["width"])
        self.viewer = newton.viewer.ViewerGL(
            headless=True, width=largest["width"], height=largest["height"], vsync=False
        )
        self.closed = False
        self.template = self.viewer.camera
        self.rebind(experiment)

    def rebind(self, experiment):
        """Use another display model in the same OpenGL context."""
        from cable_sim.data_cable import CableSurface  # noqa: PLC0415
        from cable_sim.examples.cable._data_cable_render import CableRenderer  # noqa: PLC0415

        self.experiment = experiment
        self.viewer.renderer.update()
        self.viewer.camera = self.template
        self.viewer.set_model(experiment.asset.model)
        self.viewer.show_collision = False
        self.template = self.viewer.camera
        # RoutingBench caches uploads per instance, so each viewer needs its
        # own upload state even though the underlying geometry is shared.
        self.bench = copy.copy(experiment.bench)
        self.bench.uploaded = False
        self.bench.proxy_display = None
        self.renderer = CableRenderer(self.viewer, experiment.asset, CableSurface(experiment.asset), render_table=False)

    def __call__(self, camera, transform, poses, time_s):
        from PIL import Image

        viewer = self.viewer
        viewer.renderer.update()
        viewer.camera = _PoseCamera(self.template, camera, transform)
        viewer.begin_frame(time_s)
        viewer.log_state(self.experiment.asset.state)
        self.bench.render(viewer)
        self.renderer.render(poses)
        viewer.end_frame()
        image = Image.fromarray(viewer.get_frame().numpy())
        size = (camera["width"], camera["height"])
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image)

    def close(self):
        if not self.closed:
            self.closed = True
            self.viewer.close()


class HarnessCameraRecorder:
    """Record synchronized RGB views of one measured post-step state.

    These are ideal pinhole renders; camera housings and optical noise are not
    simulated. Only complete three-view groups are appended to frames.jsonl.
    """

    def __init__(self, experiment, config_path, *, renderer=None):
        self.rig = load_rig(config_path)
        self.experiment = experiment
        self.directory = experiment.args.output / "cameras"
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "rig.json").write_text(json.dumps(self.rig, indent=2, allow_nan=False) + "\n")
        self.renderer = renderer if renderer is not None else _HarnessRenderer(experiment, self.rig)
        self.stream = (self.directory / "frames.jsonl").open("x")
        self.last_frame = -1
        self.count = 0
        self.closed = False

    def capture(self, *, phase=None, observation_timing="post_step", force_snapshot=False):
        """Save views at the configured control-frame stride without stepping."""
        from PIL import Image

        e = self.experiment
        frame, time_s = int(e.frame), float(e.time)
        if self.closed or frame <= self.last_frame:
            raise ValueError("Closed recorder or non-increasing camera frame")
        if not np.isfinite(time_s) or not math.isclose(time_s, frame / self.rig["control_hz"], abs_tol=1e-6):
            raise ValueError("Camera frame and simulation time disagree")
        if observation_timing not in ("post_step", "initial", "offline_snapshot"):
            raise ValueError("Invalid camera observation timing")
        if force_snapshot and observation_timing != "offline_snapshot":
            raise ValueError("Only offline snapshots may bypass capture cadence")
        self.last_frame = frame
        if frame % self.rig["stride"] and not force_snapshot:
            return None
        poses = e.asset.state.body_q.numpy()
        tcp = [e.arms.tcp(i, e.asset.state, poses=poses) for i in range(2)]
        row = {
            "control_frame": frame,
            "time_s": time_s,
            "phase": phase,
            "observation_timing": observation_timing,
            "cadence": "explicit_snapshot" if force_snapshot else "control_frame_stride",
            "views": {},
        }
        for camera in self.rig["cameras"]:
            transform = world_transform(camera, tcp)
            pixels = self.renderer(camera, transform, poses, time_s)
            if pixels.shape != (camera["height"], camera["width"], 3) or pixels.dtype != np.uint8:
                raise ValueError("Renderer returned invalid RGB image: " + camera["id"])
            path = self.directory / camera["id"] / f"{frame:08d}.png"
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(pixels).save(path, compress_level=3)
            row["views"][camera["id"]] = {
                "path": str(path.relative_to(e.args.output)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "T_world_camera": transform.tolist(),
            }
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        self.count += 1
        return row

    def close(self):
        """Close the image journal and the owned renderer once."""
        if not self.closed:
            self.closed = True
            self.stream.close()
            self.renderer.close()
