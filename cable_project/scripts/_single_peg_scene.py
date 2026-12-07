# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared fixed-end scene used by peg-to-Y routing."""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
from _harness_scene import Experiment, resample

from cable_sim._data_cable_geometry import inverse, multiply, rotate
from cable_sim.data_cable import CableAsset, CableAssetConfig, _cpu_graphs_available
from cable_sim.examples.cable._routing_dynamic import DynamicArms
from cable_sim.routing import RoutingBench, RoutingLayout
from cable_sim.skills import GraspHandle, RouteCable, SkillStatus, ZHarnessSkillContext

ROOT = Path(__file__).resolve().parents[1]


class SinglePegExperiment:
    """Reuse the Z arm, contact and servo interfaces without its task controller."""

    contact_snapshot = Experiment.contact_snapshot
    pad_loads = Experiment.pad_loads

    def __init__(self, args):
        source = json.loads((ROOT / "src/cable_sim/configs/routing/z_harness.json").read_text())
        layout = source["layout"]
        peg = next(f for f in layout["fixtures"] if f["id"] == "PEG")
        peg["local_xy_m"][0] += 0.22
        peg["local_xy_m"][1] += 0.115
        layout["fixtures"] = [peg]
        layout["route"]["fixture_ids"] = ["PEG", "PEG"]
        self.bench = RoutingBench(RoutingLayout(layout))
        center = self.bench.fixture_poses["PEG"][:3]
        # A loose, initially unwrapped cable; both physical connector geometries
        # and the product's material parameters are kept from the bundled C-to-C.
        points = resample(
            center
            + np.array(
                [
                    [0.13, 0.08, 0.025],
                    [0.13, 0.03, 0.025],
                    [0.00, 0.03, 0.025],
                    [0.00, 0.10, 0.025],
                    [0.28, 0.10, 0.025],
                ]
            ),
            args.segments,
        )
        extra_length = getattr(args, "extra_length_m", None)
        if extra_length is not None:
            from scipy.optimize import brentq

            anchor = center + np.array([0.13, 0.08, 0.025])
            knee = center + np.array([0.05, 0.17, 0.025])
            target_length = float(np.linalg.norm(anchor[:2] - center[:2]) + extra_length)

            def short_shape(end_x):
                end = center + np.array([end_x, 0.17, 0.025])
                return resample(np.stack((anchor, knee, end)), args.segments)

            def length_error(end_x):
                return float(np.linalg.norm(np.diff(short_shape(end_x), axis=0), axis=1).sum() - target_length)

            if target_length <= np.linalg.norm(knee - anchor) or length_error(0.7) < 0:
                raise ValueError("EXTRA_LENGTH_INITIAL_SHAPE_INFEASIBLE")
            points = short_shape(brentq(length_error, 0.050001, 0.7))
        self.initial_points = points.copy()
        cable = CableAssetConfig.load()
        cable.data["cable"].update(
            length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), segments=args.segments
        )
        cable.data["simulation"].update(
            iterations=args.iterations,
            substeps=args.substeps,
            contact_matching="sticky",
            contact_history=True,
            contact_history_retention=1.0,
            rigid_body_contact_buffer_size=512,
            rigid_contact_max=4096,
            rigid_joint_linear_ke=1e6,
            rigid_joint_angular_ke=1e5,
            contact_stiffness_N_m=18000,
            contact_damping_Ns_m=15,
            friction=0.35,
            collision_gap_m=0.0002,
            contact_color_domains=["dynamic_arm0/", "dynamic_arm1/"],
        )
        tangents = np.diff(points, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        frames = []
        for z in tangents:
            y = np.array([0.0, 0.0, 1.0]) - z * z[2]
            y /= np.linalg.norm(y)
            frames.append(np.array(wp.quat_from_matrix(wp.mat33(np.stack([np.cross(y, z), y, z], axis=1)))))
        plug_rotation = np.array([0.5, -0.5, -0.5, 0.5])
        roll = multiply(inverse(frames[-1]), multiply(plug_rotation, [0, 1, 0, 0]))
        frames = np.array([multiply(q, roll) for q in frames])
        plug_p = points[-1] - rotate(plug_rotation, cable.connector(1)["mount"]["position_m"])
        self.grasp_local = np.array([0, 0, -0.009])
        grasp = plug_p + rotate(plug_rotation, self.grasp_local)
        self.helper_anchor_reference = points[0].copy()
        helper_home = (
            [-0.3, 0.35, self.bench.top + 0.5]
            if getattr(args, "contact_guided", False)
            else [-0.25, 0.15, self.bench.top + 0.28]
        )
        self.arms = DynamicArms(
            source["robot_bases_m"],
            [np.r_[helper_home, [1, 0, 0, 0]], np.r_[grasp, [1, 0, 0, 0]]],
            openings=(0.035, 0.0056),
            main_finger_stiffness=3500,
            main_finger_closing_bias=15,
            main_finger_bias_limit=15,
        )
        self.asset = CableAsset(
            cable,
            points,
            modes=["kinematic", "dynamic"],
            ground=False,
            fixtures=[self.bench, self.arms],
            material_frames=frames,
            device=args.device,
        )
        self.arms.bind(self.asset.model)
        self.arms.targets[1][-2:] = 0.0027
        self.arms.target_array.assign(np.concatenate(self.arms.targets))
        self.arms.main_finger_bias_command.assign([15.0])
        self.shape_body_cpu = self.asset.model.shape_body.numpy()
        self.physical_task = SimpleNamespace(sequence=(), main_grasped=True)
        self.time, self.frame, self.history, self.recording = 0.0, 0, [], []
        self.substeps = args.substeps
        self.control_dt = 1 / args.control_hz
        self.dt = self.control_dt / self.substeps
        self.config = source
        self.graph = None
        self.advance_wall_s = 0.0
        self.max_contacts = 0
        self.max_body_contacts = 0
        self.capture_supported = self.substeps % 2 == 0 and (self.asset.model.device.is_cuda or _cpu_graphs_available())

    def _frame_steps(self):
        for _ in range(self.substeps):
            self.asset.state.clear_forces()
            self.arms.actuate(self.asset.state)
            self.asset.solver.step(self.asset.state, self.asset.output, self.arms.control, None, self.dt)
            self.asset.state, self.asset.output = self.asset.output, self.asset.state

    def advance(self):
        begin = time.perf_counter()
        if self.graph is None:
            self._frame_steps()
            if self.capture_supported:
                with wp.ScopedCapture(device=self.asset.model.device) as capture:
                    self._frame_steps()
                self.graph = capture.graph
        else:
            wp.capture_launch(self.graph)
        self.asset.solver.check_cosserat_status()
        count = int(self.asset.contacts.rigid_contact_count.numpy()[0])
        body_count = int(self.asset.solver.body_body_contact_counts.numpy().max(initial=0))
        self.max_contacts = max(self.max_contacts, count)
        self.max_body_contacts = max(self.max_body_contacts, body_count)
        if count >= self.asset.contacts.rigid_contact_max:
            raise RuntimeError("CONTACT_CAPACITY_EXHAUSTED")
        if body_count >= self.asset.config.data["simulation"]["rigid_body_contact_buffer_size"]:
            raise RuntimeError("BODY_CONTACT_CAPACITY_EXHAUSTED")
        self.time += self.control_dt
        self.frame += 1
        self.advance_wall_s += time.perf_counter() - begin

    def observe(self, phase, errors):
        self.arms.measure(self.asset.state)
        poses = self.asset.state.body_q.numpy()
        velocities = self.asset.state.body_qd.numpy()
        if not np.isfinite(poses).all() or not np.isfinite(velocities).all():
            raise RuntimeError("NONFINITE_PHYSICAL_STATE")
        tcp = [self.arms.tcp(i, self.asset.state, poses) for i in range(2)]
        plug = poses[self.asset.plug_bodies[1]]
        anchor_pose = poses[self.asset.rod_bodies[0]]
        anchor_point = anchor_pose[:3] - rotate(anchor_pose[3:], [0, 0, 1]) * self.asset.lengths[0] / 2
        data = self.contact_snapshot()
        s0, s1, loads = data
        fixture = self.bench.shapes["PEG"]
        body = self.shape_body_cpu
        mask = ((s0 == fixture) & np.isin(body[s1], self.asset.rod_bodies)) | (
            (s1 == fixture) & np.isin(body[s0], self.asset.rod_bodies)
        )
        multipliers = self.asset.solver.body_body_contact_lambda.numpy()[: len(s0)]
        normal = self.asset.contacts.rigid_contact_normal.numpy()[: len(s0)]
        tangent = multipliers - np.sum(multipliers * normal, axis=1)[:, None] * normal
        material0 = np.isin(body[s0], self.asset.rod_bodies + self.asset.plug_bodies)
        material1 = np.isin(body[s1], self.asset.rod_bodies + self.asset.plug_bodies)
        gripper_force = []
        for arm in self.arms.arms:
            fingers = np.array(arm.bodies)[arm.fingers]
            first = np.isin(body[s0], fingers)
            second = np.isin(body[s1], fingers)
            gripper_force.append(
                (-multipliers[material0 & second].sum(axis=0) + multipliers[material1 & first].sum(axis=0)).tolist()
            )
        row = {
            "time_s": self.time,
            "tcp": [p.tolist() for p in tcp],
            "main_grasp_error_m": float(np.linalg.norm(plug[:3] + rotate(plug[3:], self.grasp_local) - tcp[1][:3])),
            "main_connector_pad_loads_N": self.pad_loads([self.asset.plug_bodies[1]], contact_data=data)[1],
            "anchor_point_m": anchor_point.tolist(),
            "anchor_drift_m": float(np.linalg.norm(anchor_point - self.helper_anchor_reference)),
            "max_cable_speed_m_s": float(np.linalg.norm(velocities[self.asset.rod_bodies, :3], axis=1).max()),
            "peg_cable_contact_count": int(mask.sum()),
            "peg_normal_load_N": float(loads[mask].sum()),
            "peg_tangential_load_N": float(np.linalg.norm(tangent[mask], axis=1).sum()),
            "gripper_material_force_N": gripper_force,
        }
        self.history.append(row)
        if self.frame % 2 == 0:
            self.recording.append(poses.copy())
        return row


