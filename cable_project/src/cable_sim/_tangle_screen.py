# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded endpoint-pull experiments without robots or rendering.

Failure applies only to the tested force, directions, orders and time limits.
It is not a topological certificate. A cut is an ideal material-connection
command; cutter access and robot grasping are outside this screening stage.
"""

import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import warp as wp

import newton
from cable_sim._connector_shapes import proxy_samples
from cable_sim._data_cable_geometry import rotate
from cable_sim._episode_geometry import _segment_distances
from cable_sim._episode_runtime import EpisodeRuntime
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

__all__ = []


def _stall_modes(window, tolerance):
    absolute = np.ptp([x[1] for x in window]) < tolerance
    relative = np.ptp(np.asarray([x[3] for x in window]), axis=0) < tolerance
    return absolute, relative


@wp.kernel
def _pull_force(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    body: int,
    goal: wp.vec3,
    stiffness: float,
    damping: float,
    limit: float,
    forces: wp.array[wp.spatial_vector],
    measured: wp.array[wp.vec3],
):
    position = wp.transform_get_translation(poses[body])
    force = stiffness * (goal - position) - damping * wp.spatial_top(velocities[body])
    force *= wp.min(1.0, limit / wp.max(wp.length(force), 1.0e-12))
    forces[body] += wp.spatial_vector(force, wp.vec3(0.0))
    measured[0] = force


@wp.kernel
def _controlled_pull(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    centers: wp.array[wp.vec3],
    control: wp.array[float],
    inertias: wp.array[wp.mat33],
    forces: wp.array[wp.spatial_vector],
    measured: wp.array[wp.vec3],
):
    body = int(control[0])
    goal = wp.vec3(control[1], control[2], control[3])
    force = control[4] * (goal - wp.transform_point(poses[body], centers[body]))
    force -= control[5] * wp.spatial_top(velocities[body])
    force *= wp.min(1.0, control[6] / wp.max(wp.length(force), 1.0e-12))
    torque = wp.vec3(0.0)
    if control.shape[0] >= 15:
        q = wp.transform_get_rotation(poses[body])
        goal_q = wp.quat(control[7], control[8], control[9], control[10])
        error = wp.mul(goal_q, wp.quat_inverse(q))
        sign = float(1.0)
        if error[3] < 0.0:
            sign = -1.0
        rotation = 2.0 * sign * wp.vec3(error[0], error[1], error[2])
        stiffness, damping, dt = control[11], control[12], control[14]
        local = stiffness * wp.quat_rotate_inv(q, rotation)
        local -= damping * wp.quat_rotate_inv(q, wp.spatial_bottom(velocities[body]))
        identity = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        inertia = inertias[body]
        local = wp.inverse(inertia + (damping * dt + stiffness * dt * dt) * identity) * (inertia * local)
        torque = wp.quat_rotate(q, local)
        torque *= wp.min(1.0, control[13] / wp.max(wp.length(torque), 1.0e-12))
    forces[body] += wp.spatial_vector(force, torque)
    measured[0] = force


@wp.kernel
def _holding_forces(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    centers: wp.array[wp.vec3],
    controls: wp.array2d[float],
    forces: wp.array[wp.spatial_vector],
):
    index = wp.tid()
    body = int(controls[index, 0])
    if body >= 0:
        goal = wp.vec3(controls[index, 1], controls[index, 2], controls[index, 3])
        force = controls[index, 4] * (goal - wp.transform_point(poses[body], centers[body]))
        force -= controls[index, 5] * wp.spatial_top(velocities[body])
        force *= wp.min(1.0, controls[index, 6] / wp.max(wp.length(force), 1.0e-12))
        forces[body] += wp.spatial_vector(force, wp.vec3(0.0))


class ScreenRuntime(EpisodeRuntime):
    """Batch unchanged solver substeps and keep mixing forces on the device."""

    def step(self, dt, *, forces=None, detect=True, monitor=False):
        if not self.asset._graph_warmed:
            self.asset._graph_targets.assign(self.asset.state.body_q)
        placement = self._placement_force
        if placement is None:
            return super().step(dt, forces=forces, detect=detect, monitor=monitor)
        if forces is not None or detect:
            raise ValueError("Device mixing requires a single force source with cutting detection disabled.")
        body, goal, stiffness, damping, limit = placement
        if not hasattr(self, "_mix_measured"):
            self._mix_measured = wp.zeros(1, dtype=wp.vec3, device=self.asset.model.device)

        def apply(asset):
            wp.launch(
                _pull_force,
                1,
                inputs=[asset.state.body_q, asset.state.body_qd, body, wp.vec3(*goal), stiffness, damping, limit],
                outputs=[asset.state.body_f, self._mix_measured],
                device=asset.model.device,
            )

        self._placement_force = None
        try:
            super().step(dt, forces=apply, detect=False, monitor=monitor)
        finally:
            self._placement_force = placement

    def batch(self, dt, steps, *, forces=None, force_key=None):
        """Replay a bounded group of substeps with stable input/output pointers."""
        asset = self.asset
        if steps % 2 or not asset.use_graph:
            for _ in range(steps):
                self.step(dt, forces=forces, detect=False)
            return
        if getattr(self, "_screen_graph_model", None) is not asset.model:
            self._screen_graphs = {}
            self._screen_graph_model = asset.model
        key = (asset.state.body_q.ptr, dt, steps, force_key)
        if key not in self._screen_graphs:
            # Ordinary force steps can warm the asset graph without ever
            # initializing targets. Native validation checks every quaternion.
            asset._graph_targets.assign(asset.state.body_q)
            if not asset._graph_warmed:
                checkpoint = Checkpoint(self)
                for _ in range(2):
                    self.step(dt, forces=forces, detect=False)
                checkpoint.restore(self)
            with wp.ScopedCapture(device=asset.model.device) as capture:
                for _ in range(steps):
                    asset.state.clear_forces()
                    if forces:
                        forces(asset)
                    asset.solver.step(asset.state, asset.output, None, None, dt, kinematic_targets=asset._graph_targets)
                    asset.state, asset.output = asset.output, asset.state
            self._screen_graphs[key] = capture.graph
        wp.capture_launch(self._screen_graphs[key])
        self.time += steps * dt
        self._sync(asset)

    def advance(self, seconds, **kwargs):
        if kwargs.get("detect", True) or kwargs.get("forces") or self._placement_force or self._placement_target:
            return super().advance(seconds, **kwargs)
        observer = kwargs.pop("observer", None)
        monitor = kwargs.pop("monitor", True)
        dt = 1 / (60 * self.settings["substeps"])
        remaining = int(np.ceil(seconds / dt))
        while remaining:
            steps = min(remaining, self.settings["substeps"])
            self.batch(dt, steps)
            remaining -= steps
            if observer is not None:
                observer(self)
        self.asset.solver.check_cosserat_status()
        if monitor:
            self.monitor.update(self, seconds)


@dataclass(frozen=True)
class PullSettings:
    """Uncalibrated screening controls in SI units."""

    maximum_force_n: float = 2.0
    maximum_torque_nm: float = 0.05
    angular_stiffness_nm_rad: float = 0.2
    stiffness_n_m: float = 40.0
    speed_m_s: float = 0.4
    maximum_pull_seconds: float = 12.0
    stall_seconds: float = 0.6
    stall_progress_m: float = 0.004
    separation_m: float = 0.035
    sample_hz: int = 20
    orders: int = 3
    maximum_trials: int = 240
    holding_force_n: float = 0.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "holding_force_n" and np.isfinite(value) and value == 0:
                continue
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for name in ("sample_hz", "orders", "maximum_trials"):
            if int(getattr(self, name)) != getattr(self, name):
                raise ValueError(f"{name} must be an integer.")
        if self.maximum_pull_seconds <= self.stall_seconds:
            raise ValueError("A pull must last longer than its stall window.")


@dataclass(frozen=True, order=True)
class Piece:
    wire: int
    lo: float
    hi: float


class Checkpoint:
    """Keep branch state in RAM, including material/friction history and flags."""

    def __init__(self, runtime):
        asset = runtime.asset
        self.poses = asset.state.body_q.numpy().copy()
        self.velocities = asset.state.body_qd.numpy().copy()
        self.history = {name: getattr(asset.state.vbd, f"cosserat_{name}").numpy().copy() for name in _HISTORY_FIELDS}
        native = asset.solver._cosserat_native
        self.contacts = native.snapshot_contact_history() if native is not None else {}
        self.flags = asset.model.body_flags.numpy().copy()
        self.time = runtime.time
        self.cuts = tuple(tuple(c.topology.cuts) for c in runtime.controllers)

    def restore(self, runtime):
        asset = runtime.asset
        if self.cuts != tuple(tuple(c.topology.cuts) for c in runtime.controllers):
            raise ValueError("A branch checkpoint cannot undo a topology change.")
        for state in (asset.state, asset.output):
            state.body_q.assign(self.poses)
            state.body_qd.assign(self.velocities)
            state.clear_forces()
            for name, values in self.history.items():
                getattr(state.vbd, f"cosserat_{name}").assign(values)
                getattr(asset.solver._cosserat, name).assign(values)
        asset.model.body_flags.assign(self.flags)
        asset.builder.body_flags[:] = self.flags.tolist()
        native = asset.solver._cosserat_native
        if native is not None:
            native.restore_contact_history(self.contacts)
        asset._graph_targets.assign(self.poses)
        runtime.time = self.time
        runtime.holding = runtime._placement_force = runtime._placement_target = None


class PullProbe:
    """Hold connector orientation with a bounded virtual gripper wrench."""

    def __init__(self, runtime, settings, *, deadline=float("inf"), observer=None):
        if runtime.robots or runtime.record.data["task"].get("constraints"):
            raise ValueError("Screening requires robot-free cables without endpoint constraints.")
        self.runtime, self.settings = runtime, settings
        self.deadline, self.observer = deadline, observer
        self.trials = []
        self.measured = wp.zeros(1, dtype=wp.vec3, device=runtime.asset.model.device)
        self.control = wp.zeros(15, dtype=float, device=runtime.asset.model.device)
        self.masses = runtime.asset.model.body_mass.numpy()
        self.inertias = runtime.asset.model.body_inertia.numpy()
        self.centers = runtime.asset.model.body_com.numpy()
        self.holding = wp.empty((2 * len(runtime.views), 7), dtype=float, device=runtime.asset.model.device)
        self.wire_masses = [float(self.masses[v.rod_bodies + v.plug_bodies].sum()) for v in runtime.views]
        self.plug_radii = {}
        for i, view in enumerate(runtime.views):
            for end, spec in enumerate(view.specs):
                bounds = []
                for shape in spec["collision"]:
                    samples, radii = proxy_samples(shape)
                    bounds.append(float(np.max(np.linalg.norm(samples, axis=1) + radii)))
                self.plug_radii[i, end] = max(bounds)

    def pieces(self):
        return [
            Piece(i, fragment[0].lo, fragment[-1].hi)
            for i, controller in enumerate(self.runtime.controllers)
            for fragment in controller.topology.fragments
        ]

    def bodies(self, piece):
        cells = [
            c for c in self.runtime.controllers[piece.wire].topology.cells if c.lo >= piece.lo and c.hi <= piece.hi
        ]
        plugs = []
        if piece.lo == 0:
            plugs.append((0, self.runtime.views[piece.wire].plug_bodies[0]))
        if piece.hi == self.runtime.controllers[piece.wire].topology.length:
            plugs.append((1, self.runtime.views[piece.wire].plug_bodies[1]))
        return cells, plugs

    def geometry(self, piece, poses):
        cells, plugs = self.bodies(piece)
        q = poses[[c.body for c in cells]]
        axis = rotate(q[:, 3:], np.tile([0.0, 0, 1.0], (len(q), 1)))
        half = np.asarray([c.length / 2 for c in cells])[:, None] * axis
        segments = np.stack((q[:, :3] - half, q[:, :3] + half), axis=1)
        radii = np.asarray([c.radius for c in cells])
        for end, body in plugs:
            segments = np.concatenate((segments, np.array([[poses[body, :3], poses[body, :3]]])))
            radii = np.r_[radii, self.plug_radii[piece.wire, end]]
        return segments, radii

    def separated(self, piece, others, poses):
        """Require every cell and plug to clear the other active material."""
        segments, radii = self.geometry(piece, poses)
        table = self.runtime.record.data["generator_config"]["table_height_m"]
        if float(np.min(segments[:, :, 2] - radii[:, None])) < table - 0.005:
            return False
        if not others:
            return float(np.min(segments[:, :, 2] - radii[:, None])) > table + 0.1
        lower = (segments.min(axis=1) - radii[:, None]).min(axis=0)
        upper = (segments.max(axis=1) + radii[:, None]).max(axis=0)
        for other in others:
            other_segments, other_radii = self.geometry(other, poses)
            other_lower = (other_segments.min(axis=1) - other_radii[:, None]).min(axis=0)
            other_upper = (other_segments.max(axis=1) + other_radii[:, None]).max(axis=0)
            # An empty slab is a conservative, cheap separation certificate.
            if not np.any(np.maximum(lower - other_upper, other_lower - upper) > self.settings.separation_m):
                return False
        return True

    def withdraw(self, piece):
        """Retire already separated material outside the workspace.

        This abstracts transport to storage. Never retire a piece that remains
        in the pile, and never leave a parked obstacle above the next pull.
        """
        asset = self.runtime.asset
        cells, plugs = self.bodies(piece)
        bodies = [c.body for c in cells] + [body for _, body in plugs]
        poses, velocities = asset.state.body_q.numpy().copy(), asset.state.body_qd.numpy().copy()
        fragment_index = next(
            i
            for i, fragment in enumerate(self.runtime.controllers[piece.wire].topology.fragments)
            if fragment[0].lo == piece.lo
        )
        offset = np.array([10.0 + 4 * (8 * piece.wire + fragment_index), 10.0, 5.0]) - poses[bodies, :3].mean(axis=0)
        poses[bodies, :3] += offset
        velocities[bodies] = 0
        flags = asset.model.body_flags.numpy().copy()
        flags[bodies] = int(newton.BodyFlags.KINEMATIC)
        for state in (asset.state, asset.output):
            state.body_q.assign(poses)
            state.body_qd.assign(velocities)
        asset.model.body_flags.assign(flags)
        asset.builder.body_flags[:] = flags.tolist()
        asset._graph_targets.assign(poses)

    def directions(self, piece, poses, end):
        cells, plugs = self.bodies(piece)
        body = dict(plugs).get(end, cells[0 if end == 0 else -1].body)
        active = [c.body for c in cells]
        radial = poses[body, :2] - np.mean(poses[active, :2], axis=0)
        if np.linalg.norm(radial) < 1e-6:
            radial = np.array([1.0, 0.0])
        radial /= np.linalg.norm(radial)
        return body, [np.array([0.0, 0, 1.0]), np.r_[radial, 0.65], np.r_[[-radial[1], radial[0]], 0.65]]

    def pull(self, piece, others, end, direction_index):
        """Retry an unresolved bending step at a smaller timestep from its start."""
        if end not in dict(self.bodies(piece)[1]):
            raise ValueError("Screening requires an original connector; bare-end force probes are not calibrated.")
        checkpoint = Checkpoint(self.runtime)
        substeps = self.runtime.settings["substeps"]
        row = None
        try:
            row = self._pull_once(piece, others, end, direction_index, substeps)
        except ValueError as exc:
            if "antiparallel material-axis" not in str(exc) or substeps >= 24:
                raise
        if row is None or (row["status"] == "invalid_physics" and substeps < 24):
            if row is not None:
                self.trials.pop()
            checkpoint.restore(self.runtime)
            row = self._pull_once(piece, others, end, direction_index, 24)
            row["refined_from_substeps"] = substeps
        return row

    def _pull_once(self, piece, others, end, direction_index, substeps):
        r, s = self.runtime, self.settings
        poses = r.asset.state.body_q.numpy()
        body, directions = self.directions(piece, poses, end)
        direction = directions[direction_index] / np.linalg.norm(directions[direction_index])
        start = poses[body, :3] + rotate(poses[body, 3:], self.centers[body])
        orientation = poses[body, 3:].copy()
        cells, plugs = self.bodies(piece)
        bodies = [c.body for c in cells] + [body for _, body in plugs]
        mass = float(self.masses[bodies].sum())
        # A force weaker than the cable's own weight is not a useful test.
        if s.maximum_force_n <= 1.5 * mass * 9.81:
            return self._result(piece, end, direction_index, "insufficient_force", 0.0, 0.0, 0.0)
        limit = s.maximum_force_n
        if limit * direction[2] <= 1.2 * mass * 9.81:
            return self._result(piece, end, direction_index, "insufficient_force", 0.0, 0.0, 0.0)
        # The spring acts on one body's velocity. Using the entire cable mass
        # makes this explicit damper unstable on lightweight cut-end cells.
        dt = 1 / (60 * substeps)
        grabbed_mass = float(self.masses[body])
        damping = min(2 * np.sqrt(s.stiffness_n_m * grabbed_mass), 0.5 * grabbed_mass / dt)
        angular_damping = 2 * np.sqrt(s.angular_stiffness_nm_rad * float(np.linalg.eigvalsh(self.inertias[body]).max()))
        hold_controls = np.zeros(self.holding.shape, dtype=np.float32)
        hold_controls[:, 0] = -1
        if s.holding_force_n:
            for index, other in enumerate(others):
                # Temporary bounded point grips, released after this trial.
                # One original connector per other fragment remains dynamic.
                _, other_plugs = self.bodies(other)
                if not other_plugs:
                    raise ValueError("Temporary holds require an original connector on each other fragment.")
                held = other_plugs[0][1]
                held_mass = float(self.masses[held])
                held_damping = min(2 * np.sqrt(s.stiffness_n_m * held_mass), 0.5 * held_mass / dt)
                position = poses[held, :3] + rotate(poses[held, 3:], self.centers[held])
                hold_controls[index] = np.r_[held, position, s.stiffness_n_m, held_damping, s.holding_force_n]
        self.holding.assign(hold_controls)
        steps = max(1, round(1 / (s.sample_hz * dt)))
        sample_dt = steps * dt
        window = deque()
        other_bodies = [[c.body for c in self.bodies(other)[0]] for other in others]
        other_start = np.asarray([poses[ids, :3].mean(axis=0) for ids in other_bodies]).reshape(-1, 3)
        peak_force, elapsed, status = 0.0, 0.0, "time_limit"
        stalled_partners = []
        goal = start.copy()
        last_update = time.monotonic()

        def force(asset):
            if s.holding_force_n:
                wp.launch(
                    _holding_forces,
                    self.holding.shape[0],
                    inputs=[asset.state.body_q, asset.state.body_qd, asset.model.body_com, self.holding],
                    outputs=[asset.state.body_f],
                    device=asset.model.device,
                )
            wp.launch(
                _controlled_pull,
                1,
                inputs=[
                    asset.state.body_q,
                    asset.state.body_qd,
                    asset.model.body_com,
                    self.control,
                    asset.model.body_inertia,
                ],
                outputs=[asset.state.body_f, self.measured],
                device=asset.model.device,
            )

        while elapsed + sample_dt <= s.maximum_pull_seconds + 1e-9:
            if time.monotonic() >= self.deadline:
                status = "budget_exhausted"
                break
            elapsed += sample_dt
            goal[:] = start + direction * s.speed_m_s * elapsed
            self.control.assign(
                np.r_[
                    body,
                    goal,
                    s.stiffness_n_m,
                    damping,
                    limit,
                    orientation,
                    s.angular_stiffness_nm_rad,
                    angular_damping,
                    s.maximum_torque_nm,
                    dt,
                ].astype(np.float32)
            )
            if isinstance(r, ScreenRuntime):
                remaining_steps = steps
                while remaining_steps:
                    count = min(remaining_steps, r.settings["substeps"])
                    r.batch(dt, count, forces=force, force_key=(self.control.ptr, self.holding.ptr))
                    remaining_steps -= count
            else:
                for _ in range(steps):
                    r.step(dt, detect=False, forces=force)
            r.asset.solver.check_cosserat_status()
            poses = r.asset.state.body_q.numpy()
            if not np.isfinite(poses).all() or np.max(np.abs(poses[bodies, :3])) > 8:
                status = "invalid_physics"
                break
            applied_force = self.measured.numpy()[0]
            force_n = float(np.linalg.norm(applied_force))
            positive_load = max(0.0, float(np.dot(applied_force, direction)))
            peak_force = max(peak_force, force_n)
            position = poses[body, :3] + rotate(poses[body, 3:], self.centers[body])
            progress = float(np.dot(position - start, direction))
            other_motion = (
                np.asarray([poses[ids, :3].mean(axis=0) for ids in other_bodies]).reshape(-1, 3) - other_start
            )
            relative_progress = progress - other_motion @ direction
            if self.observer and time.monotonic() - last_update >= 5:
                self.observer({"status": "pulling", "piece": asdict(piece), "seconds": elapsed})
                last_update = time.monotonic()
            window.append((elapsed, progress, positive_load, relative_progress))
            while len(window) > 1 and window[1][0] <= elapsed - s.stall_seconds:
                window.popleft()
            if progress > 0.1 and self.separated(piece, others, poses):
                status = "removed"
                break
            absolute_stall, relative_stall = _stall_modes(window, s.stall_progress_m)
            if (
                elapsed - window[0][0] >= s.stall_seconds - 1e-8
                and (absolute_stall or relative_stall.any())
                and min(x[2] for x in window) >= 0.75 * limit
            ):
                # Check that a load plateau coincides with actual material contact.
                a, ar = self.geometry(piece, poses)
                touching = False
                stalled_partners = []
                for index, other in enumerate(others):
                    if not absolute_stall and not relative_stall[index]:
                        continue
                    b, br = self.geometry(other, poses)
                    gap = _segment_distances(a, b) - ar[:, None] - br[None, :]
                    if gap.min() < 0.005:
                        touching = True
                        stalled_partners.append(other)
                if touching:
                    status = "stalled"
                    break
        position = poses[body, :3] + rotate(poses[body, 3:], self.centers[body])
        progress = float(np.dot(position - start, direction))
        if status in ("removed", "stalled"):
            diagnostics = r.diagnostics()
            if not diagnostics["finite"] or diagnostics["max_penetration_m"] > r.settings["max_penetration_m"]:
                status = "invalid_physics"
            elif status == "stalled":
                contacts = r._diagnostic_contacts
                count = int(contacts.rigid_contact_count.numpy()[0])
                shape_body = r.asset.model.shape_body.numpy()
                a = shape_body[contacts.rigid_contact_shape0.numpy()[:count]]
                b = shape_body[contacts.rigid_contact_shape1.numpy()[:count]]
                other_bodies = []
                for other in stalled_partners:
                    other_cells, other_plugs = self.bodies(other)
                    other_bodies.extend(c.body for c in other_cells)
                    other_bodies.extend(body for _, body in other_plugs)
                touching = (np.isin(a, bodies) & np.isin(b, other_bodies)) | (
                    np.isin(b, bodies) & np.isin(a, other_bodies)
                )
                if not touching.any():
                    status = "unexplained_stall"
        row = self._result(piece, end, direction_index, status, elapsed, peak_force, progress)
        row.update(
            force_limit_n=limit,
            mass_kg=mass,
            endpoint_body=body,
            start_m=start.tolist(),
            grasp_reference="connector_com",
            direction_world=direction.tolist(),
            damping_n_s_m=damping,
            holding_force_limit_n=s.holding_force_n,
            held_connector_bodies=[int(row[0]) for row in hold_controls if row[0] >= 0],
        )
        row["substeps_per_frame"] = substeps
        row["final_window_s"] = float(elapsed - window[0][0]) if window else 0.0
        row["final_progress_span_m"] = float(np.ptp([x[1] for x in window])) if window else 0.0
        row["final_minimum_forward_load_n"] = min((x[2] for x in window), default=0.0)
        row["final_relative_progress_spans_m"] = (
            np.ptp(np.asarray([x[3] for x in window]), axis=0).tolist() if window else []
        )
        if status == "stalled":
            row["stalled_partners"] = [asdict(p) for p in stalled_partners]
        return row

    def _result(self, piece, end, direction, status, elapsed, force, progress):
        row = {
            "piece": asdict(piece),
            "end": end,
            "direction": direction,
            "status": status,
            "seconds": elapsed,
            "peak_force_n": force,
            "endpoint_progress_m": progress,
        }
        self.trials.append(row)
        if self.observer:
            self.observer(row)
        return row


def test_orders(probe, *, seed=0, removed=(), policy_start=0):
    """Try different greedy removal orders, restoring failed endpoint trials.

    A successful extraction changes the pile and restarts attempts on every
    remaining piece. Orders are bounded policies, not exhaustive planning.
    Return a blocked checkpoint only if every tested trial actually stalled.
    ``policy_start`` selects the first policy without running preceding ones.
    """
    initial = Checkpoint(probe.runtime)
    prefix = set(removed)
    pieces = [p for p in probe.pieces() if p not in prefix]
    rng = np.random.default_rng(seed)
    policies, blocked = [], None
    for policy in range(policy_start, policy_start + probe.settings.orders):
        initial.restore(probe.runtime)
        remaining = pieces.copy()
        if policy == 0:
            poses = initial.poses
            remaining.sort(key=lambda p: -max(poses[c.body, 2] for c in probe.bodies(p)[0]))
        elif policy == 1:
            remaining.reverse()
        else:
            rng.shuffle(remaining)
        taken, failures = [], []
        while remaining:
            base = Checkpoint(probe.runtime)
            found = False
            failures = []
            for piece in remaining:
                others = [p for p in remaining if p != piece]
                ends = [end for end, _ in probe.bodies(piece)[1]]
                if not ends:
                    base.restore(probe.runtime)
                    return {"status": "unsupported_grasp", "policies": policies}, None
                for end in ends:
                    for direction in range(3):
                        if len(probe.trials) >= probe.settings.maximum_trials or time.monotonic() >= probe.deadline:
                            base.restore(probe.runtime)
                            return {"status": "budget_exhausted", "policies": policies}, None
                        base.restore(probe.runtime)
                        result = probe.pull(piece, others, end, direction)
                        if result["status"] == "removed":
                            probe.withdraw(piece)
                            remaining.remove(piece)
                            taken.append(piece)
                            found = True
                            break
                        if result["status"] in ("budget_exhausted", "invalid_physics", "insufficient_force"):
                            base.restore(probe.runtime)
                            return {"status": result["status"], "policies": policies}, None
                        failures.append(result["status"])
                    if found:
                        break
                if found:
                    break
            if not found:
                base.restore(probe.runtime)
                break
        policies.append(
            {"order": policy, "removed": [asdict(p) for p in taken], "remaining": [asdict(p) for p in remaining]}
        )
        if not remaining:
            return {"status": "all_removed", "policies": policies}, None
        if not failures or any(status != "stalled" for status in failures):
            initial.restore(probe.runtime)
            return {"status": "inconclusive", "policies": policies}, None
        if blocked is None:
            blocked = (Checkpoint(probe.runtime), prefix | set(taken))
    initial.restore(probe.runtime)
    return {"status": "screened_blocked", "policies": policies}, blocked
