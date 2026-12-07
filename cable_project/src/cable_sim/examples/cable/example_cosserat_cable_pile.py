# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drop 100 elastic Cosserat cables with material, contact and ambient damping.

Uses the six-DOF Cosserat material with Newton's forward collision/VBD contact
and persistent friction history, without recording contact adjoints.
All four material damping coefficients
are explicit: specifying shear/twist stiffness does not inherit their damping.
Ambient drag is an optional external force, with independently adjustable
translation and rotation decay rates. No velocity clamping or sleeping is used.

Run: python -m cable_sim.examples cosserat_cable_pile
Compare: add --damping-scale 0 to disable viscous terms while retaining friction.
Save measurements and sampled poses with --report runs/pile.json.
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
    add_contact_mode,
    add_gradient_mode,
    add_material_modes,
    material_attributes,
    resolve_material_modes,
)
from cable_sim.solvers import SolverVBD


@wp.kernel
def _ambient_drag(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    rates: wp.array[float],
    forces: wp.array[wp.spatial_vector],
):
    """Apply F=-gamma*m*v and tau=-gamma_rot*I_world*omega at the COM."""
    i = wp.tid()
    rotation = wp.transform_get_rotation(poses[i])
    velocity = wp.spatial_top(velocities[i])
    omega = wp.spatial_bottom(velocities[i])
    angular_momentum = wp.quat_rotate(rotation, inertia[i] * wp.quat_rotate_inv(rotation, omega))
    forces[i] = wp.spatial_vector(-rates[0] * mass[i] * velocity, -rates[1] * angular_momentum)


@wp.kernel
def _measure(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    lengths: wp.array[float],
    segments: int,
    radius: float,
    rates: wp.array[float],
    result: wp.array2d[float],
):
    i = wp.tid()
    position = wp.transform_get_translation(poses[i])
    rotation = wp.transform_get_rotation(poses[i])
    velocity = wp.spatial_top(velocities[i])
    omega = wp.spatial_bottom(velocities[i])
    omega_local = wp.quat_rotate_inv(rotation, omega)
    linear_energy = 0.5 * mass[i] * wp.dot(velocity, velocity)
    angular_energy = 0.5 * wp.dot(omega_local, inertia[i] * omega_local)
    axis = wp.quat_rotate(rotation, wp.vec3(0, 0, 1))
    joint_gap = float(0.0)
    if i % segments > 0:
        a = wp.transform_point(poses[i - 1], wp.vec3(0, 0, 0.5 * lengths[i - 1]))
        b = wp.transform_point(poses[i], wp.vec3(0, 0, -0.5 * lengths[i]))
        joint_gap = wp.length(a - b)
    result[i, 0] = linear_energy + angular_energy
    result[i, 1] = wp.dot(velocity, velocity)
    result[i, 2] = wp.dot(omega, omega)
    result[i, 3] = position[2] - wp.abs(axis[2]) * 0.5 * lengths[i] - radius
    result[i, 4] = joint_gap
    result[i, 5] = 2.0 * (rates[0] * linear_energy + rates[1] * angular_energy)


class Example:
    def __init__(self, viewer, args):
        setup_started = time.perf_counter()
        self.viewer = viewer
        self.args = args
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.history = []
        self.pose_samples = []
        self.sample_times = []
        self.graph = None
        self._validate_args()
        self.sim_dt = self.frame_dt / args.substeps
        self._build()
        self.viewer.set_model(self.model)
        self._set_camera()
        self._record()
        self._capture()
        self.started = time.perf_counter()
        self.setup_time = self.started - setup_started

    def _set_camera(self):
        self.camera_config = {"position": [3.2, -3.2, 2.2], "pitch": -23.0, "yaw": 135.0, "fov": 40.0}
        self._apply_camera()

    def _apply_camera(self):
        camera = self.camera_config
        self.viewer.set_camera(pos=wp.vec3(camera["position"]), pitch=camera["pitch"], yaw=camera["yaw"])
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.fov = camera["fov"]

    def _validate_args(self):
        args = self.args
        resolve_material_modes(args)
        if (
            min(args.layers, args.lanes, args.substeps, args.iterations, args.sample_every, args.contact_capacity) < 1
            or args.segments < 2
        ):
            raise ValueError("Require positive counts and at least two segments per cable.")
        if any(not math.isfinite(v) or v <= 0 for v in (args.length, args.radius)):
            raise ValueError("Cable length and radius must be finite and positive.")
        values = (
            args.damping_scale,
            args.stretch_damping,
            args.shear_damping,
            args.bend_damping,
            args.twist_damping,
            args.contact_damping,
            args.contact_stiffness,
            args.linear_drag,
            args.angular_drag,
            args.friction,
            args.stretch_stiffness,
            args.shear_stiffness,
            args.bend_stiffness,
            args.twist_stiffness,
        )
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Material, drag and friction coefficients must be finite and nonnegative.")
        if max(args.linear_drag, args.angular_drag) * args.damping_scale * self.frame_dt / args.substeps >= 1:
            raise ValueError("Explicit ambient drag requires decay_rate * substep_dt < 1.")

    def _cable_points(self, layer, lane):
        args = self.args
        t = np.linspace(0, 1, args.segments + 1)
        points = np.zeros((args.segments + 1, 3))
        major, minor = (0, 1) if layer % 2 == 0 else (1, 0)
        points[:, major] = self.cable_length * (t - 0.5)
        points[:, minor] = (lane - (args.lanes - 1) * 0.5) * 0.15 + 0.05 * np.sin(4 * np.pi * t)
        points[:, 2] = 0.3 + layer * 0.045
        return points

    def _build(self):
        args = self.args
        self.radius = args.radius
        self.cable_length = args.length
        if self.cable_length / args.segments <= 2 * self.radius:
            raise ValueError("Segments must exceed the cable diameter to avoid nonadjacent initial overlap.")
        builder = newton.ModelBuilder()
        SolverVBD.register_custom_attributes(builder)
        scale = args.damping_scale
        builder.rigid_gap = 0.006
        cfg = builder.ShapeConfig(
            density=1000, ke=args.contact_stiffness, kd=args.contact_damping * scale, mu=args.friction
        )
        builder.add_ground_plane(cfg=cfg)
        lengths = []
        for layer in range(args.layers):
            for lane in range(args.lanes):
                points = self._cable_points(layer, lane)
                rod = newton.Rod(points, radius=self.radius)
                rod.compute_frames()
                segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
                joints = []
                for i, length in enumerate(segment_lengths):
                    body = builder.add_link(
                        xform=wp.transform(wp.vec3(0.5 * (points[i] + points[i + 1])), wp.quat(rod.quaternions[i])),
                        label=f"cable_{layer}_{lane}_{i}",
                    )
                    builder.add_shape_capsule(
                        body,
                        radius=self.radius,
                        half_height=float(length / 2),
                        cfg=cfg,
                        color=(
                            0.15 + 0.6 * layer / max(args.layers - 1, 1),
                            0.4,
                            0.85 - 0.5 * layer / max(args.layers - 1, 1),
                        ),
                    )
                    if i:
                        joints.append(
                            builder.add_joint_rod(
                                body - 1,
                                body,
                                parent_xform=wp.transform(wp.vec3(0, 0, segment_lengths[i - 1] / 2)),
                                child_xform=wp.transform(wp.vec3(0, 0, -length / 2)),
                                stretch_stiffness=args.stretch_stiffness * self._group_enabled("stretch"),
                                shear_stiffness=args.shear_stiffness * self._group_enabled("shear"),
                                bend_stiffness=args.bend_stiffness * self._group_enabled("bend"),
                                twist_stiffness=args.twist_stiffness * self._group_enabled("twist"),
                                stretch_damping=args.stretch_damping * scale * self._group_enabled("stretch"),
                                shear_damping=args.shear_damping * scale * self._group_enabled("shear"),
                                bend_damping=args.bend_damping * scale * self._group_enabled("bend"),
                                twist_damping=args.twist_damping * scale * self._group_enabled("twist"),
                                custom_attributes=material_attributes(args, enabled=args.rod_model == "cosserat"),
                            )
                        )
                    lengths.append(length)
                builder.add_articulation(joints)
        builder.color()
        self.model = builder.finalize()
        self.collision_pipeline = newton.CollisionPipeline(self.model, contact_matching="sticky")
        self.contacts = self.collision_pipeline.contacts()
        self.solver = SolverVBD(
            self.model,
            iterations=args.iterations,
            rigid_compliant_alm=True,
            rigid_body_contact_buffer_size=args.contact_capacity,
            rigid_contact_history=True,
            cosserat_gradient_mode=args.gradient_mode,
            cosserat_plasticity=args.plasticity,
            cosserat_stiffness=args.cosserat_stiffness,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.solver.reset(self.state_0, flags=0)
        self.solver.reset(self.state_1, flags=0)
        self.lengths = wp.array(lengths, dtype=float, device=self.model.device)
        self.drag_rates = wp.array(
            [args.linear_drag * scale, args.angular_drag * scale], dtype=float, device=self.model.device
        )
        self.measurements = wp.empty((self.model.body_count, 6), dtype=float, device=self.model.device)

    def _substep(self):
        # The drag kernel initializes the wrench each substep; viewer forces add to it.
        wp.launch(
            _ambient_drag,
            self.model.body_count,
            inputs=[
                self.state_0.body_q,
                self.state_0.body_qd,
                self.model.body_mass,
                self.model.body_inertia,
                self.drag_rates,
            ],
            outputs=[self.state_0.body_f],
            device=self.model.device,
        )
        self.viewer.apply_forces(self.state_0)
        self.collision_pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, None, self.contacts, self.sim_dt)
        self.state_0, self.state_1 = self.state_1, self.state_0

    def _capture(self):
        if not self.model.device.is_cuda or self.args.no_graph:
            return
        # Warm up contact allocations; restore the entire state before capture.
        initial = self.model.state()
        initial.assign(self.state_0)
        self.solver.reset(initial, flags=0)
        self._substep()
        self.state_0.assign(initial)
        self.state_1.assign(initial)
        self.solver.reset(self.state_0, flags=0)
        self.collision_pipeline.reset_contact_matching()
        with wp.ScopedCapture(device=self.model.device) as capture:
            self._substep()
            # Copy output back to fixed input storage; the forward solver owns
            # its persistent contact/material history. One-step capture halves intermediate
            # storage compared with capturing a pair and supports odd substeps.
            self.state_1.assign(self.state_0)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.graph = capture.graph

    def _record(self):
        wp.launch(
            _measure,
            self.model.body_count,
            inputs=[
                self.state_0.body_q,
                self.state_0.body_qd,
                self.model.body_mass,
                self.model.body_inertia,
                self.lengths,
                self.args.segments,
                self.radius,
                self.drag_rates,
            ],
            outputs=[self.measurements],
            device=self.model.device,
        )
        values = self.measurements.numpy().astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite cable poses or velocities.")
        self.history.append(
            {
                "time_s": self.sim_time,
                "kinetic_energy_J": float(values[:, 0].sum()),
                "rms_speed_m_s": float(np.sqrt(values[:, 1].mean())),
                "max_speed_m_s": float(np.sqrt(values[:, 1].max())),
                "rms_angular_speed_rad_s": float(np.sqrt(values[:, 2].mean())),
                "min_ground_clearance_m": float(values[:, 3].min()),
                "max_joint_gap_m": float(values[:, 4].max()),
                "ambient_dissipation_W": float(values[:, 5].sum()),
            }
        )
        if self.args.report and (len(self.history) - 1) % self.args.sample_every == 0:
            self.pose_samples.append(self.state_0.body_q.numpy())
            self.sample_times.append(self.sim_time)

    def step(self):
        if self.graph is None:
            for _ in range(self.args.substeps):
                self._substep()
        else:
            for _ in range(self.args.substeps):
                wp.capture_launch(self.graph)
            if self.args.rod_model == "cosserat":
                self.solver.check_cosserat_status()
        self.sim_time += self.frame_dt
        self._record()
        if (len(self.history) - 1) % self.fps == 0:
            last = self.history[-1]
            print(
                f"t={self.sim_time:.1f}s K={last['kinetic_energy_J']:.6g} J rms_v={last['rms_speed_m_s']:.5g} m/s",
                flush=True,
            )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_scalar("kinetic_energy_J", self.history[-1]["kinetic_energy_J"])
        self.viewer.log_scalar("rms_speed_m_s", self.history[-1]["rms_speed_m_s"])
        self.viewer.log_scalar("min_ground_clearance_m", self.history[-1]["min_ground_clearance_m"])
        self.viewer.end_frame()

    def test_final(self):
        if min(row["min_ground_clearance_m"] for row in self.history) < -0.003:
            raise AssertionError("Cable-plane penetration exceeded 3 mm.")
        if max(row["max_joint_gap_m"] for row in self.history) > 0.01:
            raise AssertionError("Cable joint separation exceeded 1 cm.")
        self._test_settled()

    def _test_settled(self):
        if self.args.require_settled:
            if self.sim_time < 3 - 1e-8:
                raise AssertionError("Settling check requires at least three simulated seconds.")
            tail = [row for row in self.history if row["time_s"] >= self.sim_time - 1.0]
            if max(row["rms_speed_m_s"] for row in tail) > 0.01:
                raise AssertionError("Last-second RMS speed exceeded 1 cm/s.")
            if max(row["rms_angular_speed_rad_s"] for row in tail) > 0.1:
                raise AssertionError("Last-second RMS angular speed exceeded 0.1 rad/s.")

    def save_report(self):
        if not self.args.report:
            return
        if not self.sample_times or self.sample_times[-1] != self.sim_time:
            self.pose_samples.append(self.state_0.body_q.numpy())
            self.sample_times.append(self.sim_time)
        path = Path(self.args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = vars(self.args).copy()
        report = {
            "settings": settings,
            "camera": self.camera_config,
            "device": str(self.model.device),
            "cables": self.args.layers * self.args.lanes,
            "bodies": self.model.body_count,
            "simulation_time_s": self.sim_time,
            "wall_time_s": time.perf_counter() - self.started,
            "setup_time_s": self.setup_time,
            "cuda_graph": self.graph is not None,
            "contact_mode": "Newton forward VBD contact; no contact adjoint",
            "history": self.history,
            "note": "Kinetic energy only; friction and numerical damping remain when damping_scale=0.",
        }
        path.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            path.with_suffix(".npz"),
            times=self.sample_times,
            poses=self.pose_samples,
            lengths=self.lengths.numpy(),
            radius=self.radius,
            segments=self.args.segments,
        )
        print(f"Saved {path} and {path.with_suffix('.npz')}")

    def _group_enabled(self, name):
        return bool(self.args.cosserat_stiffness & SolverVBD.CosseratStiffness[name.upper()])

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        add_gradient_mode(parser)
        add_contact_mode(parser, native_only=True)
        add_material_modes(parser)
        parser.add_argument(
            "--rod-model",
            choices=("cosserat", "der"),
            default="cosserat",
            help="Select the rod material law; both retain six rigid-body DOFs per segment.",
        )
        parser.set_defaults(num_frames=600)
        parser.add_argument("--layers", type=int, default=10)
        parser.add_argument("--lanes", type=int, default=10)
        parser.add_argument("--segments", type=int, default=40)
        parser.add_argument("--length", type=float, default=2.0, help="Cable axial length [m].")
        parser.add_argument("--radius", type=float, default=0.012, help="Capsule radius [m].")
        parser.add_argument("--substeps", type=int, default=40)
        parser.add_argument("--iterations", type=int, default=16)
        parser.add_argument("--stretch-stiffness", type=float, default=10000, help="N/m per joint.")
        parser.add_argument("--shear-stiffness", type=float, default=2500, help="N/m per joint, both transverse axes.")
        parser.add_argument("--bend-stiffness", type=float, default=0.02, help="N m/rad per joint, both bending axes.")
        parser.add_argument("--twist-stiffness", type=float, default=0.01, help="N m/rad per joint.")
        parser.add_argument("--contact-capacity", type=int, default=64, help="Forward VBD contact slots per body.")
        parser.add_argument(
            "--damping-scale", type=float, default=1.0, help="Scale all viscous terms; friction remains."
        )
        parser.add_argument("--stretch-damping", type=float, default=10.0, help="N s/m per joint.")
        parser.add_argument("--shear-damping", type=float, default=5.0, help="N s/m per joint, both transverse axes.")
        parser.add_argument("--bend-damping", type=float, default=0.02, help="N m s/rad per joint, both bending axes.")
        parser.add_argument("--twist-damping", type=float, default=0.01, help="N m s/rad per joint.")
        parser.add_argument("--contact-damping", type=float, default=150.0, help="Normal contact damping [N s/m].")
        parser.add_argument(
            "--contact-stiffness", type=float, default=1e5, help="Native normal contact stiffness [N/m]."
        )
        parser.add_argument("--friction", type=float, default=0.6)
        parser.add_argument(
            "--linear-drag", type=float, default=0.0, help="Optional ambient translation decay rate [1/s]."
        )
        parser.add_argument(
            "--angular-drag", type=float, default=0.0, help="Optional ambient rotation decay rate [1/s]."
        )
        parser.add_argument("--no-graph", action="store_true", help="Use eager steps instead of CUDA capture.")
        parser.add_argument(
            "--require-settled",
            action="store_true",
            help="In test mode, require RMS <1 cm/s and <0.1 rad/s in the last second.",
        )
        parser.add_argument("--report", type=str, default=None, help="JSON measurements and adjacent NPZ pose archive.")
        parser.add_argument(
            "--sample-every", type=int, default=3, help="Sample poses every N frames when saving a report."
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
