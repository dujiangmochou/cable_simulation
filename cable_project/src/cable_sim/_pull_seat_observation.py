# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pixel geometry and read-only external-wrench adapters for Pull/Seat."""

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np


class FeedbackMode(str, Enum):
    VISION_ONLY = "vision_only"
    VISION_TORQUE = "vision_torque"


class ComparisonMode(str, Enum):
    PULL_GATE_ONLY = "pull_gate_only"
    FULL_FEEDBACK = "full_feedback"


class WrenchSource(str, Enum):
    REAL_FRANKA = "real_franka"
    SIM_PROXY = "sim_proxy"
    MOCK = "mock"


@dataclass(frozen=True)
class WrenchObservation:
    """External wrench at capture time, with force first [N, N·m].

    ``force_N`` is expressed in ``frame`` and uses the robot-on-environment
    convention. Missing or singular signals are invalid, never zero-filled.
    The timestamp must already be mapped to the runner's monotonic clock.
    """

    source: WrenchSource
    valid: bool
    captured_at_s: float
    frame: str
    calibration_version: str
    force_N: tuple | None
    torque_Nm: tuple | None = None
    units: str = "N,Nm"
    reason: str = ""
    tau_ext_hat_filtered_Nm: tuple | None = None
    near_singular: bool | None = None


def franka_wrench(state, *, captured_at_s, rotation_world_from_base, calibration_version,
                  load_verified, near_singular, clock_verified):
    """Adapt an SDK RobotState mapping; never connect or send motion commands.

    The caller verifies tool/load settings, timestamp mapping and the model's
    Jacobian conditioning. O_F_ext_hat_K is already in the robot base frame;
    EE_T_K must not be used to rotate it a second time. Moments remain about K.
    ``tau_J`` is deliberately not an accepted substitute.
    """
    force = state.get("O_F_ext_hat_K")
    reason = ""
    if force is None:
        reason = "EXTERNAL_ESTIMATE_MISSING"
    elif not load_verified:
        reason = "TOOL_LOAD_UNVERIFIED"
    elif not clock_verified:
        reason = "CLOCK_UNVERIFIED"
    elif near_singular is not False:
        reason = "SINGULARITY_UNKNOWN" if near_singular is None else "NEAR_SINGULAR"
    rotation = np.asarray(rotation_world_from_base, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1)):
        raise ValueError("INVALID_BASE_ROTATION")
    if not calibration_version or not np.isfinite(captured_at_s):
        reason = "CALIBRATION_OR_TIME_MISSING"
    value = None if force is None else np.asarray(force, dtype=float)
    if value is not None and (value.shape != (6,) or not np.isfinite(value).all()):
        reason, value = "INVALID_EXTERNAL_ESTIMATE", None
    tau = state.get("tau_ext_hat_filtered")
    return WrenchObservation(
        WrenchSource.REAL_FRANKA, not reason, captured_at_s, "world", calibration_version,
        None if value is None else tuple(rotation @ value[:3]),
        None if value is None else tuple(rotation @ value[3:]), reason=reason,
        tau_ext_hat_filtered_Nm=None if tau is None else tuple(tau), near_singular=near_singular,
    )


@dataclass(frozen=True)
class WrenchCalibration:
    """Pose/load-specific empirical force windows [N]; no universal defaults.

    Bias is in the same world frame and sign convention as the observation.
    Noise is the measured projected standard deviation [N], and delay includes
    filtering, communication and the clock alignment uncertainty [s].
    """

    version: str
    source: WrenchSource
    bias_N: tuple
    noise_std_N: float
    delay_s: float
    tension_low_N: float
    tension_high_N: float
    press_limit_N: float
    hysteresis_N: float
    evidence: str

    def __post_init__(self):
        numbers = [self.noise_std_N, self.delay_s, self.tension_low_N, self.tension_high_N,
                   self.press_limit_N, self.hysteresis_N]
        if (not self.version or not self.evidence or not np.isfinite(numbers).all()
                or min(numbers) < 0 or self.tension_high_N <= self.tension_low_N
                or self.tension_low_N <= 5 * self.noise_std_N
                or self.press_limit_N <= 5 * self.noise_std_N
                or self.hysteresis_N >= (self.tension_high_N - self.tension_low_N) / 2
                or np.asarray(self.bias_N).shape != (3,) or not np.isfinite(self.bias_N).all()):
            raise ValueError("FORCE_RANGE_NOT_CALIBRATED_OR_NOT_RESOLVABLE")

    def project(self, observation, direction):
        """Compute e dot (f_hat - b) [N] for a signed unit world direction e."""
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError("INVALID_PROJECTION_DIRECTION")
        if (not observation.valid or observation.frame != "world" or observation.units != "N,Nm"
                or observation.calibration_version != self.version or observation.source != self.source
                or observation.force_N is None or observation.near_singular is not False):
            raise ValueError("WRENCH_UNUSABLE:" + observation.reason)
        force = np.asarray(observation.force_N, dtype=float)
        if force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("INVALID_FORCE")
        return float(direction @ (force - self.bias_N))


class SimWrenchProxy:
    """Model a sensor from solved external contact forces on a hand assembly.

    Input is the net environment-on-hand force [N] in world coordinates, not
    rod tension, joint drive effort or gravity-inclusive body_f. This proxy
    lacks libfranka's observer/model error. Filters retain the original sample
    time so delayed observations cannot appear fresh.
    """

    def __init__(self, *, calibration_version, bias_N, noise_std_N, filter_tau_s, delay_s, seed=0):
        if (not calibration_version or np.asarray(bias_N).shape != (3,) or not np.isfinite(bias_N).all()
                or not np.isfinite([noise_std_N, filter_tau_s, delay_s]).all()
                or min(noise_std_N, filter_tau_s, delay_s) < 0):
            raise ValueError("INVALID_SENSOR_PROXY")
        self.version, self.bias = calibration_version, np.asarray(bias_N)
        self.noise, self.tau, self.delay = noise_std_N, filter_tau_s, delay_s
        self.rng, self.samples = np.random.default_rng(seed), deque()
        self.filtered, self.last_time = None, None

    def sample(self, environment_on_hand_N, captured_at_s):
        """Filter one physical sample without touching any actuator or solver."""
        force = np.asarray(environment_on_hand_N, dtype=float)
        if force.shape != (3,) or not np.isfinite(force).all() or not np.isfinite(captured_at_s):
            raise ValueError("INVALID_CONTACT_FORCE")
        if self.last_time is not None and captured_at_s <= self.last_time:
            raise ValueError("SENSOR_TIME_NOT_ADVANCING")
        value = -force + self.bias + self.rng.normal(0, self.noise, 3)
        dt = 0 if self.last_time is None else captured_at_s - self.last_time
        alpha = 1 if self.tau == 0 else -np.expm1(-dt / self.tau)
        self.filtered = value if self.filtered is None else self.filtered + alpha * (value - self.filtered)
        self.last_time = captured_at_s
        self.samples.append((captured_at_s, tuple(self.filtered)))
        eligible = None
        while self.samples and self.samples[0][0] <= captured_at_s - self.delay + 1e-9:
            eligible = self.samples.popleft()
        if eligible is not None:
            self.delivered = eligible
        stamp, value = getattr(self, "delivered", (captured_at_s, None))
        return WrenchObservation(WrenchSource.SIM_PROXY, value is not None, stamp, "world", self.version,
                                 value, reason="" if value is not None else "DELAY_WARMUP", near_singular=False)


def contact_force_on_hand(shape0, shape1, force_on_shape0_N, shape_body, hand_bodies):
    """Sum solved contact forces crossing a hand assembly boundary [N].

    Caller supplies the solver's force-on-shape0 sign convention. Internal
    finger/hand contacts cancel. Static body -1 is never used as an array index.
    """
    s0, s1, bodies = np.asarray(shape0), np.asarray(shape1), np.asarray(shape_body)
    force = np.asarray(force_on_shape0_N, dtype=float)
    if (s0.shape != s1.shape or force.shape != (len(s0), 3) or not np.isfinite(force).all()
            or np.any(s0 < 0) or np.any(s1 < 0) or np.any(s0 >= len(bodies)) or np.any(s1 >= len(bodies))):
        raise ValueError("INVALID_CONTACT_SNAPSHOT")
    a, b = np.isin(bodies[s0], hand_bodies), np.isin(bodies[s1], hand_bodies)
    return force[a & ~b].sum(axis=0) - force[b & ~a].sum(axis=0)


class PixelObservationFrontend:
    """Extract local RGB-D geometry and optional colored material markers.

    The caller supplies a mask detector (e.g. SAM3) or an RGB range, a local
    planning ROI and calibrated optical depth. No hidden cable geometry enters
    this class. RGB-D gives visible surface points, with surface/depth error;
    a single 2D projection alone cannot certify channel depth. Marker placement
    and identity are task inputs, not inferred material topology.
    """

    def __init__(self, *, camera, calibration_version, rgb_lower, rgb_upper, roi_world_m,
                 fixture_pose, region_fixture_m, marker_colors=(), marker_tolerance=25,
                 mask_detector=None, surface_margin_m=0.001, grasp_radius_m=0.012,
                 slip_limit_m=0.004, motion_evidence_m=0.002):
        self.camera, self.version = camera, calibration_version
        self.lower, self.upper = np.asarray(rgb_lower), np.asarray(rgb_upper)
        self.roi, self.region = np.asarray(roi_world_m), np.asarray(region_fixture_m)
        self.fixture = np.asarray(fixture_pose, dtype=float)
        self.colors, self.color_tolerance = marker_colors, marker_tolerance
        self.detector, self.margin = mask_detector, surface_margin_m
        self.radius, self.slip, self.motion_min = grasp_radius_m, slip_limit_m, motion_evidence_m
        self.reference, self.motion_start, self.motion_ok = {}, {}, set()
        self.last_stamp = None
        if (not calibration_version or self.roi.shape != (2, 3) or self.region.shape != (2, 3)
                or np.any(self.roi[0] >= self.roi[1]) or np.any(self.region[0] >= self.region[1])
                or self.fixture.shape != (7,) or not np.isfinite(self.fixture).all()
                or not np.isclose(np.linalg.norm(self.fixture[3:]), 1)
                or min(surface_margin_m, grasp_radius_m, slip_limit_m, motion_evidence_m) < 0):
            raise ValueError("INVALID_PIXEL_CALIBRATION")

    def observe(self, rgb, depth_m, *, captured_at_s, source, episode_id, target_id, fixture_id, tcp, openings_m):
        """Return the shared vision dictionary, independent of any force signal."""
        # Reuse the existing camera convention rather than adding a second one.
        from cable_sim.examples.cable._endpoint_perception import unproject  # noqa: PLC0415
        from cable_sim._data_cable_geometry import inverse, rotate  # noqa: PLC0415

        rgb, depth = np.asarray(rgb), np.asarray(depth_m)
        if (source not in ("real_camera", "render", "replay") or rgb.shape != (*depth.shape, 3)
                or depth.ndim != 2 or not np.isfinite(captured_at_s)):
            raise ValueError("INVALID_PIXEL_INPUT")
        fresh = self.last_stamp is None or captured_at_s > self.last_stamp
        self.last_stamp = captured_at_s
        finite = np.isfinite(depth) & (depth > 0)
        mask = np.all((rgb >= self.lower) & (rgb <= self.upper), axis=-1) if self.detector is None else self.detector(rgb)
        if np.asarray(mask).shape != depth.shape:
            raise ValueError("MASK_DEPTH_SHAPE_MISMATCH")
        yy, xx = np.nonzero(mask & finite)
        xyz = unproject(np.c_[xx, yy], depth[yy, xx], self.camera)
        xyz = xyz[np.all((xyz >= self.roi[0]) & (xyz <= self.roi[1]), axis=1)]
        points, straightness = [], None
        if len(xyz) >= 12:
            center = np.median(xyz, axis=0)
            _, _, vt = np.linalg.svd(xyz - center, full_matrices=False)
            axis = vt[0]
            along = (xyz - center) @ axis
            for low, high in zip(np.linspace(along.min(), along.max(), 17)[:-1],
                                 np.linspace(along.min(), along.max(), 17)[1:], strict=True):
                selected = xyz[(along >= low) & (along <= high)]
                if len(selected):
                    points.append(np.median(selected, axis=0))
            points = np.asarray(points)
            chord = np.linalg.norm(points[-1] - points[0])
            length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            straightness = float(chord / length) if length > 0.005 else None
        local = rotate(inverse(self.fixture[3:]), xyz - self.fixture[:3]) if len(xyz) else np.empty((0, 3))
        region = self.region.copy()
        region[0] += self.margin
        region[1] -= self.margin
        in_region = np.all((local >= region[0]) & (local <= region[1]), axis=1)
        # Require observations on both sides of the fixture's center along Y.
        retained = (np.count_nonzero(in_region) >= 12
                    and np.any(in_region & (local[:, 1] < -0.003))
                    and np.any(in_region & (local[:, 1] > 0.003)))
        marker_points = []
        for color in self.colors:
            marker = np.max(np.abs(rgb.astype(float) - color), axis=-1) <= self.color_tolerance
            my, mx = np.nonzero(marker & finite)
            marker_points.append(None if len(mx) < 3 else np.median(
                unproject(np.c_[mx, my], depth[my, mx], self.camera), axis=0).tolist())
        grasps = []
        for arm in range(2):
            point = marker_points[arm] if arm < len(marker_points) else None
            closed = openings_m[arm] is not None and openings_m[arm] < 0.015
            relative = None if point is None else np.asarray(point) - np.asarray(tcp[arm])[:3]
            visible = relative is not None and np.linalg.norm(relative) < self.radius and closed
            drift = None
            if visible:
                if arm not in self.reference:
                    self.reference[arm] = relative.copy()
                    self.motion_start[arm] = (np.asarray(point), np.asarray(tcp[arm])[:3])
                drift = float(np.linalg.norm(relative - self.reference[arm]))
                p0, t0 = self.motion_start[arm]
                dp, dt = np.asarray(point) - p0, np.asarray(tcp[arm])[:3] - t0
                if np.linalg.norm(dt) >= self.motion_min and np.linalg.norm(dp - dt) < self.slip:
                    self.motion_ok.add(arm)
                if drift >= self.slip:
                    self.motion_ok.discard(arm)
            else:
                self.reference.pop(arm, None)
                self.motion_start.pop(arm, None)
                self.motion_ok.discard(arm)
            grasps.append({"valid": bool(visible and arm in self.motion_ok and drift < self.slip),
                           "candidate": bool(visible), "relative_slip_m": drift,
                           "confidence": 1.0 if visible else 0.0})
        return {
            "source": source, "captured_at_s": captured_at_s, "valid": bool(fresh and straightness is not None),
            "frame": "world", "calibration_version": self.version, "geometry": "rgbd_visible_surface_3d",
            "episode_id": episode_id, "target_id": target_id, "fixture_id": fixture_id,
            "fixture_pose": self.fixture.tolist(), "line_points_m": np.asarray(points).tolist(),
            "straightness": straightness, "retained": bool(retained), "grasps": grasps,
            "marker_points_m": marker_points, "confidence": min(1.0, len(xyz) / 100),
            "depth_observable": True,
        }
