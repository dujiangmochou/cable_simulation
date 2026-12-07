# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Untie one loose overhand knot using ideal, prescribed segment grasps.

The hold/pull primitive follows BRUCE (Grannen et al., CoRL 2020): traverse
from a free end, hold the overpassing strand and pull the underpassing strand.
Ground-truth capsule poses replace HULK's learned visual keypoints. This is a
forward physics baseline, not a learned policy or a frictional robot grasp.
The six-DOF Cosserat rest shape is straight; only grasped segments are driven.
Capsule barrier contact limits motion before intersection, without a tape.
Every accepted substep must also pass a conservative swept-clearance check;
invalid trajectories stop explicitly.

References:
https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf
https://github.com/priyasundaresan/blender-rope-sim
https://github.com/UMass-Embodied-AGI/DLO-Lab/blob/main/experiments/envs/env_unknotting.py

Run: python -m cable_sim.examples cosserat_untie
Record: add --report runs/untie.json --test --viewer null
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from cable_sim.examples.cable._config import (
    add_gradient_mode,
    add_material_modes,
    material_attributes,
    resolve_material_modes,
)
from cable_sim.solvers import SolverVBD


def knot_points(segments: int) -> np.ndarray:
    """Arc-length sample a cut trefoil diagram with three alternating crossings."""
    t = np.linspace(-2.6, 2.6, 4097)
    core = np.column_stack(
        (0.09 * (np.sin(t) + 2 * np.sin(2 * t)), 0.09 * (np.cos(t) - 2 * np.cos(2 * t)), 0.035 * -np.sin(3 * t) + 0.12)
    )
    tangents = np.stack((core[0] - core[1], core[-1] - core[-2]))
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    curve = np.vstack((core[0] + 0.12 * tangents[0], core, core[-1] + 0.12 * tangents[1]))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, arc[-1], segments + 1), arc, curve[:, k]) for k in range(3)])


def capsule_edges(poses: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-space capsule axis endpoints, including each body's actual rotation."""
    q = poses[:, 3:]
    axis = np.column_stack(
        (
            2 * (q[:, 0] * q[:, 2] + q[:, 3] * q[:, 1]),
            2 * (q[:, 1] * q[:, 2] - q[:, 3] * q[:, 0]),
            1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2),
        )
    )
    half = axis * lengths[:, None] / 2
    return poses[:, :3] - half, poses[:, :3] + half


def diagram_crossings(starts: np.ndarray, ends: np.ndarray) -> list[dict]:
    """Detect nonadjacent XY crossings and interpolate strand heights.

    Zero crossings certifies an injective projection of the sampled centerline;
    a decreasing count alone is not a topological or collision certificate.
    Parallel projected edges have no isolated crossing and are omitted.
    """
    i, j = np.triu_indices(len(starts), k=2)
    a, b, delta = ends[i] - starts[i], ends[j] - starts[j], starts[j] - starts[i]
    determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(determinant) > 1e-12
    s = np.divide(
        delta[:, 0] * b[:, 1] - delta[:, 1] * b[:, 0], determinant, out=np.zeros_like(determinant), where=valid
    )
    t = np.divide(
        delta[:, 0] * a[:, 1] - delta[:, 1] * a[:, 0], determinant, out=np.zeros_like(determinant), where=valid
    )
    valid &= (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
    result = []
    for k in np.flatnonzero(valid):
        p, q = starts[i[k]] + s[k] * a[k], starts[j[k]] + t[k] * b[k]
        under, over = (int(i[k]), int(j[k])) if p[2] < q[2] else (int(j[k]), int(i[k]))
        result.append(
            {"under": under, "over": over, "xy": ((p[:2] + q[:2]) / 2).tolist(), "height_gap": float(abs(p[2] - q[2]))}
        )
    return sorted(result, key=lambda c: c["under"], reverse=True)


def crossing_measure(starts: np.ndarray, ends: np.ndarray) -> float:
    """Regularized midpoint approximation of average crossing number (DLO-Lab).

    This geometric diagnostic is not an integer knot invariant. The 2 mm
    regularizer bounds the denominator near contacting strands.
    """
    i, j = np.triu_indices(len(starts), k=2)
    edges, mid = ends - starts, (starts + ends) / 2
    delta = mid[i] - mid[j]
    values = np.abs(np.einsum("ij,ij->i", delta, np.cross(edges[i], edges[j])))
    return float(np.sum(values / (np.sum(delta * delta, axis=1) + 0.002**2) ** 1.5) / (2 * np.pi))


@wp.kernel
def _targets(
    base: wp.array[wp.transform],
    indices: wp.array[int],
    displacement: wp.array[wp.vec3],
    clock: wp.array[float],
    duration: wp.array[float],
    dt: float,
    output: wp.array[wp.transform],
):
    i = wp.tid()
    u = wp.clamp((clock[0] + dt) / duration[0], 0.0, 1.0)
    blend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    x = base[i]
    for grip in range(2):
        if i == indices[grip]:
            x = wp.transform(wp.transform_get_translation(x) + blend * displacement[grip], wp.transform_get_rotation(x))
    output[i] = x


@wp.kernel
def _advance(clock: wp.array[float], dt: float):
    clock[0] += dt


@wp.kernel
def _motion_bounds(
    previous: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    bounds: wp.array[float],
    maximum_anchor_gap: wp.array[float],
):
    i = wp.tid()
    a, b = previous[i], poses[i]
    qa, qb = wp.normalize(wp.transform_get_rotation(a)), wp.normalize(wp.transform_get_rotation(b))
    angle = 2.0 * wp.acos(wp.clamp(wp.abs(wp.dot(qa, qb)), 0.0, 1.0))
    bounds[i] = wp.length(wp.transform_get_translation(a) - wp.transform_get_translation(b)) + 0.5 * lengths[i] * angle
    if i > 0:
        parent = wp.transform_point(poses[i - 1], wp.vec3(0, 0, 0.5 * lengths[i - 1]))
        child = wp.transform_point(b, wp.vec3(0, 0, -0.5 * lengths[i]))
        wp.atomic_max(maximum_anchor_gap, 0, wp.length(parent - child))


@wp.kernel
def _clearance(
    poses: wp.array[wp.transform],
    lengths: wp.array[float],
    pairs: wp.array[wp.vec2i],
    radius: float,
    motion: wp.array[float],
    gaps: wp.array[float],
    minimum: wp.array[float],
    swept_minimum: wp.array[float],
):
    k = wp.tid()
    i, j = pairs[k][0], pairs[k][1]
    a0 = wp.transform_point(poses[i], wp.vec3(0, 0, -0.5 * lengths[i]))
    a1 = wp.transform_point(poses[i], wp.vec3(0, 0, 0.5 * lengths[i]))
    b0 = wp.transform_point(poses[j], wp.vec3(0, 0, -0.5 * lengths[j]))
    b1 = wp.transform_point(poses[j], wp.vec3(0, 0, 0.5 * lengths[j]))
    closest = wp.closest_point_edge_edge(a0, a1, b0, b1, 1e-12)
    gap = wp.length(wp.lerp(a0, a1, closest[0]) - wp.lerp(b0, b1, closest[1])) - 2.0 * radius
    gaps[k] = gap
    wp.atomic_min(minimum, 0, gap)
    # Capsule distance is 1-Lipschitz in each axis's displacement. Translation
    # plus half-length times quaternion angle bounds that displacement throughout
    # linear translation / shortest-arc rotation between consecutive poses.
    wp.atomic_min(swept_minimum, 0, gap - motion[i] - motion[j])


class Example:
    def __init__(self, viewer, args):
        resolve_material_modes(args)
        self.viewer, self.args = viewer, args
        if args.segments < 40 or min(args.substeps, args.iterations) < 1:
            raise ValueError("Require at least 40 segments and positive solver counts.")
        if not math.isfinite(args.friction) or args.friction < 0:
            raise ValueError("Friction must be finite and nonnegative.")
        self.fps, self.sim_time = 60, 0.0
        self.frame_dt = 1.0 / self.fps
        self.dt = self.frame_dt / args.substeps
        self.radius = 0.006
        self.graph = None
        self.history, self.pose_samples, self.sample_times, self.actions = [], [], [], []
        points = knot_points(args.segments)
        self.lengths_host = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if self.lengths_host.min() < 2.5 * self.radius:
            raise ValueError("Capsules are too short for this radius; reduce segment count.")
        frames = newton.Rod(points, radius=self.radius)
        frames.compute_frames()
        initial_poses = np.column_stack(((points[:-1] + points[1:]) / 2, frames.quaternions)).astype(np.float32)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverVBD.register_custom_attributes(builder)
        cfg = builder.ShapeConfig(density=800.0, ke=20000.0, kd=0.1, mu=args.friction, gap=0.004)
        joints = []
        z = 0.0
        # Author a straight structural rest state, then set a knotted initial state.
        for i, length in enumerate(self.lengths_host):
            body = builder.add_link(xform=wp.transform(wp.vec3(0, 0, z + length / 2)))
            builder.add_shape_capsule(
                body,
                radius=self.radius,
                half_height=float(length / 2),
                cfg=cfg,
                color=(0.15 + 0.65 * i / args.segments, 0.45, 0.85 - 0.6 * i / args.segments),
            )
            if i:
                joints.append(
                    builder.add_joint_rod(
                        i - 1,
                        i,
                        parent_xform=wp.transform(wp.vec3(0, 0, self.lengths_host[i - 1] / 2)),
                        child_xform=wp.transform(wp.vec3(0, 0, -length / 2)),
                        stretch_stiffness=20000.0,
                        shear_stiffness=5000.0,
                        bend_stiffness=0.0003,
                        twist_stiffness=0.00015,
                        stretch_damping=2.0,
                        shear_damping=1.0,
                        bend_damping=0.003,
                        twist_damping=0.0015,
                        custom_attributes=material_attributes(args),
                    )
                )
            z += length
        builder.add_articulation(joints)
        builder.color()
        self.model = builder.finalize()
        self.solver = SolverVBD(
            self.model,
            iterations=args.iterations,
            cosserat_self_contact=True,
            cosserat_static_friction=True,
            rigid_compliant_alm=True,
            cosserat_gradient_mode=args.gradient_mode,
            cosserat_plasticity=args.plasticity,
            cosserat_stiffness=args.cosserat_stiffness,
        )
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.solver.reset(self.state_0, flags=0)
        self.solver.reset(self.state_1, flags=0)
        self.state_0.body_q.assign(initial_poses)
        self.state_1.assign(self.state_0)
        self.lengths = wp.array(self.lengths_host, dtype=float, device=self.model.device)
        self.pairs = wp.array(
            np.column_stack(np.triu_indices(args.segments, k=2)), dtype=wp.vec2i, device=self.model.device
        )
        self.gaps = wp.empty(self.pairs.size, dtype=float, device=self.model.device)
        self.minimum = wp.array([np.inf], dtype=float, device=self.model.device)
        self.swept_minimum = wp.array([np.inf], dtype=float, device=self.model.device)
        self.maximum_anchor_gap = wp.zeros(1, dtype=float, device=self.model.device)
        self.previous = wp.clone(self.state_0.body_q)
        self.motion = wp.zeros(self.model.body_count, dtype=float, device=self.model.device)
        self.grip_points = wp.zeros(2, dtype=wp.vec3, device=self.model.device)
        self.grip_colors = wp.array([(0.9, 0.65, 0.05), (0.8, 0.1, 0.3)], dtype=wp.vec3, device=self.model.device)
        self.indices = wp.array([0, args.segments - 1], dtype=int, device=self.model.device)
        self.displacement = wp.zeros(2, dtype=wp.vec3, device=self.model.device)
        self.base = wp.clone(self.state_0.body_q)
        self.targets = wp.clone(self.state_0.body_q)
        self.clock = wp.zeros(1, dtype=float, device=self.model.device)
        self.duration = 3.0
        self.phase_duration = wp.array([self.duration], dtype=float, device=self.model.device)
        self.phase_end = 0.0
        self.phase = "initial"
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0, -0.001, 3.2), pitch=-89.9, yaw=90)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.fov = 40
        self._measure_gap()
        self._record()
        if self.history[-1]["xy_crossings"] != 3 or self.history[-1]["min_clearance_m"] <= 0:
            raise ValueError("Initial diagram must have three crossings and separated capsules.")
        self._plan_pull()
        self._capture()
        self.started = time.perf_counter()

    def _set_grasps(self, indices, displacement, phase, duration):
        poses = self.state_0.body_q.numpy()
        flags = np.full(self.model.body_count, int(newton.BodyFlags.DYNAMIC), dtype=np.int32)
        flags[indices] = int(newton.BodyFlags.KINEMATIC)
        self.model.body_flags.assign(flags)
        self.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        self.base.assign(poses)
        self.indices.assign(np.array(indices, dtype=np.int32))
        self.displacement.assign(np.asarray(displacement, dtype=np.float32))
        self.clock.zero_()
        self.duration, self.phase_end = duration, self.sim_time + duration
        self.phase_duration.assign(np.array([duration], dtype=np.float32))
        self.phase = phase
        self.actions.append(
            {
                "time_s": self.sim_time,
                "phase": phase,
                "segments": list(map(int, indices)),
                "displacement_m": np.asarray(displacement).tolist(),
            }
        )

    def _plan_pull(self):
        poses = self.state_0.body_q.numpy()
        starts, ends = capsule_edges(poses, self.lengths_host)
        crossings = diagram_crossings(starts, ends)
        # Two crossings can be a removable loop/overlap; spread the endpoints
        # before selecting another undercrossing, as in BRUCE's Reidemeister move.
        if len(crossings) < 3 or len(self.actions) >= 6:
            self._plan_straighten()
            return
        c = crossings[0]
        # We traverse from the last endpoint towards smaller material indices.
        # Grasp *past* the crossing, on the knot side, to feed the free tail out.
        # Grasping towards the endpoint instead tends to tighten the knot.
        pull = max(c["under"] - 3, 0)
        hold = c["over"]
        if abs(pull - hold) < 3:
            self._plan_straighten()
            return
        direction = starts[c["under"]] - ends[c["under"]]
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        lo, hi = sorted((hold, pull))
        reach = self.lengths_host[lo : hi + 1].sum() - 0.5 * (self.lengths_host[lo] + self.lengths_host[hi])
        relative = poses[pull, :3] - poses[hold, :3]
        # Keep grasp separation below the intervening material arc length.
        # Otherwise prescribed handles could stretch the joints to fake progress.
        projection = float(np.dot(relative, direction))
        budget = max(
            0.0, -projection + np.sqrt(max(0.0, projection**2 + (0.9 * reach) ** 2 - np.dot(relative, relative)))
        )
        self._set_grasps([hold, pull], [np.zeros(3), min(0.45, budget) * direction], "hold_pull", 3.0)

    def _plan_straighten(self):
        poses = self.state_0.body_q.numpy()
        length = self.lengths_host.sum() * 0.90
        midpoint = (poses[0, :3] + poses[-1, :3]) / 2
        midpoint[2] = 0.12
        direction = poses[-1, :3] - poses[0, :3]
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        targets = midpoint + np.array([-length * direction / 2, length * direction / 2])
        self._set_grasps([0, self.model.body_count - 1], targets - poses[[0, -1], :3], "straighten", 3.0)

    def _measure_gap(self):
        wp.launch(
            _clearance,
            self.pairs.size,
            inputs=[self.state_0.body_q, self.lengths, self.pairs, self.radius, self.motion],
            outputs=[self.gaps, self.minimum, self.swept_minimum],
            device=self.model.device,
        )

    def _substep(self):
        wp.copy(self.previous, self.state_0.body_q)
        self.state_0.clear_forces()
        wp.launch(
            _targets,
            self.model.body_count,
            inputs=[self.base, self.indices, self.displacement, self.clock, self.phase_duration, self.dt],
            outputs=[self.targets],
            device=self.model.device,
        )
        self.solver.step(self.state_0, self.state_1, None, None, self.dt, kinematic_targets=self.targets)
        self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(
            _motion_bounds,
            self.model.body_count,
            inputs=[self.previous, self.state_0.body_q, self.lengths],
            outputs=[self.motion, self.maximum_anchor_gap],
            device=self.model.device,
        )
        self._measure_gap()
        wp.launch(_advance, 1, inputs=[self.clock, self.dt], device=self.model.device)

    def _capture(self):
        if self.args.no_graph or not self.model.device.is_cuda:
            return
        initial = self.model.state()
        self.solver.reset(initial, flags=0)
        initial.assign(self.state_0)
        self._substep()
        self.state_0.assign(initial)
        self.state_1.assign(initial)
        self.clock.zero_()
        self.minimum.fill_(np.inf)
        self.swept_minimum.fill_(np.inf)
        self.maximum_anchor_gap.zero_()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            self.state_1.assign(self.state_0)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.graph = capture.graph

    def _record(self):
        poses = self.state_0.body_q.numpy()
        velocities = self.state_0.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
            raise ValueError("Nonfinite rope state.")
        starts, ends = capsule_edges(poses, self.lengths_host)
        gaps = self.gaps.numpy()
        self.history.append(
            {
                "time_s": self.sim_time,
                "phase": self.phase,
                "xy_crossings": len(diagram_crossings(starts, ends)),
                "crossing_measure": crossing_measure(starts, ends),
                "min_clearance_m": float(gaps.min()),
                "minimum_substep_clearance_m": float(self.minimum.numpy()[0]),
                "minimum_swept_bound_m": float(self.swept_minimum.numpy()[0]),
                "maximum_substep_anchor_gap_m": float(self.maximum_anchor_gap.numpy()[0]),
                "active_barrier_pairs": int(np.count_nonzero(gaps < 0.008)),
                "max_joint_gap_m": float(np.linalg.norm(ends[:-1] - starts[1:], axis=1).max()),
                "end_distance_m": float(np.linalg.norm(ends[-1] - starts[0])),
                "rms_speed_m_s": float(np.sqrt(np.mean(np.sum(velocities[:, :3] ** 2, axis=1)))),
            }
        )
        if self.args.report and len(self.history) % 3 == 1:
            self.pose_samples.append(poses)
            self.sample_times.append(self.sim_time)

    def step(self):
        if self.sim_time >= self.phase_end - 1e-8 and self.phase == "hold_pull":
            self._plan_pull()
        for _ in range(self.args.substeps):
            if self.graph is None:
                self._substep()
            else:
                wp.capture_launch(self.graph)
        if self.graph is not None:
            self.solver.check_cosserat_status()
        if float(self.swept_minimum.numpy()[0]) <= 0:
            raise AssertionError("Substep motion could not be certified intersection-free. Increase --substeps.")
        self.sim_time += self.frame_dt
        self._record()
        if len(self.history) % 60 == 1:
            row = self.history[-1]
            print(
                f"t={self.sim_time:.1f}s {self.phase}: crossings={row['xy_crossings']} "
                f"gap={row['min_clearance_m']:.6g}m joint={row['max_joint_gap_m']:.6g}m",
                flush=True,
            )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.grip_points.assign(self.state_0.body_q.numpy()[self.indices.numpy(), :3])
        self.viewer.log_points("ideal_grasps", points=self.grip_points, radii=0.012, colors=self.grip_colors)
        self.viewer.end_frame()

    def test_final(self):
        if float(self.minimum.numpy()[0]) <= 0:
            raise AssertionError("A nonadjacent capsule pair intersected.")
        if float(self.swept_minimum.numpy()[0]) <= 0:
            raise AssertionError("Swept clearance was not certified.")
        if float(self.maximum_anchor_gap.numpy()[0]) > self.radius:
            raise AssertionError("Rod anchor separation exceeded the cable radius.")
        if self.sim_time >= 8 - 1e-8:
            tail = [row for row in self.history if row["time_s"] >= self.sim_time - 0.5]
            if self.phase != "straighten" or self.sim_time < self.phase_end - 1e-8:
                raise AssertionError("The manipulation program has not finished; run more frames.")
            if any(row["xy_crossings"] != 0 for row in tail):
                raise AssertionError("The cable still has projected crossings.")

    def save_report(self):
        if not self.args.report:
            return
        path = Path(self.args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "settings": vars(self.args),
            "simulation_time_s": self.sim_time,
            "wall_time_s": time.perf_counter() - self.started,
            "device": str(self.model.device),
            "actions": self.actions,
            "history": self.history,
            "scope": "One loose overhand; zero gravity; ideal segment grasps; forward rollout without backward.",
            "contact_mode": "Capsule barrier contact with smooth static friction; no tape",
            "references": [
                "https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf",
                "https://github.com/UMass-Embodied-AGI/DLO-Lab",
            ],
        }
        path.write_text(json.dumps(report, indent=2) + "\n")
        if not self.sample_times or self.sample_times[-1] != self.sim_time:
            self.pose_samples.append(self.state_0.body_q.numpy())
            self.sample_times.append(self.sim_time)
        np.savez_compressed(
            path.with_suffix(".npz"),
            poses=self.pose_samples,
            times=self.sample_times,
            lengths=self.lengths_host,
            radius=self.radius,
        )
        print(f"Saved {path}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        add_gradient_mode(parser)
        add_material_modes(parser)
        parser.set_defaults(num_frames=480)
        parser.add_argument("--segments", type=int, default=80)
        parser.add_argument("--substeps", type=int, default=10)
        parser.add_argument("--iterations", type=int, default=16)
        parser.add_argument("--friction", type=float, default=0.3)
        parser.add_argument("--no-graph", action="store_true")
        parser.add_argument("--report", default=None)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
