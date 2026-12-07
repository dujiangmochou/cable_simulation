# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared VBD/contact runtime and material-based task monitors for episodes."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from cable_sim._data_cable_geometry import inverse, rotate
from cable_sim._episode_geometry import _segment_distances, crossing_order
from cable_sim.cable_library import CableLibrary
from cable_sim.examples.cable._tangled_workcell import BundleFixture
from cable_sim.routing import RoutingBench, RoutingLayout
from cable_sim.scissors import CableScissors, ScissorTool
from cable_sim.solvers.vbd.rod_cosserat import _HISTORY_FIELDS

_RUNTIME = (
    "builder",
    "model",
    "initial_poses",
    "pipeline",
    "contacts",
    "solver",
    "state",
    "output",
    "_step_graphs",
    "_graph_warmed",
    "_graph_targets",
)

# Cached routing states from the old sleep/contact laws are not valid starts.
_ROUTING_DYNAMICS_VERSION = 1

_RIGID_JOINT_WARM_FIELDS = (
    "joint_penalty_k",
    "joint_rho",
    "joint_lambda_lin",
    "joint_lambda_ang",
    "joint_drive_lambda",
    "joint_limit_lambda",
    "joint_sigma_prev",
    "joint_kappa_prev",
    "joint_dkappa_prev",
    "joint_C0_lin",
    "joint_C0_ang",
)


@wp.kernel
def _cable_drag(
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    masses: wp.array[float],
    inertias: wp.array[wp.mat33],
    rates: wp.array[wp.vec2],
    forces: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    q = wp.transform_get_rotation(poses[i])
    force = -rates[i][0] * masses[i] * wp.spatial_top(velocities[i])
    torque = -rates[i][1] * wp.quat_rotate(q, inertias[i] * wp.quat_rotate_inv(q, wp.spatial_bottom(velocities[i])))
    forces[i] += wp.spatial_vector(force, torque)


class _Table:
    def __init__(self, z):
        self.z = z

    def build(self, builder, cfg):
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0, 0, self.z - 0.02)),
            hx=0.75,
            hy=0.55,
            hz=0.02,
            cfg=cfg,
            label="episode_table",
        )


class _CollectionBin:
    """Use the task's collection bounds as the inner collision faces [m]."""

    def __init__(self, spec):
        self.spec = spec

    def build(self, builder, cfg):
        lower, upper = np.asarray(self.spec["bounds_m"])
        thickness = self.spec["wall_m"]
        height = self.spec["wall_height_m"]
        center = (lower + upper) / 2
        half = (upper - lower) / 2
        parts = [
            (
                "floor",
                [*center[:2], lower[2] - thickness / 2],
                [half[0] + thickness, half[1] + thickness, thickness / 2],
            )
        ]
        for axis in (0, 1):
            for sign in (-1, 1):
                p = np.r_[center[:2], lower[2] + height / 2]
                p[axis] += sign * (half[axis] + thickness / 2)
                size = [half[0] + thickness, half[1] + thickness, height / 2]
                size[axis] = thickness / 2
                parts.append((f"wall_{axis}_{sign}", p, size))
        collision = cfg.copy()
        collision.is_visible = True
        for label, p, size in parts:
            builder.add_shape_box(
                -1,
                xform=wp.transform(p),
                hx=float(size[0]),
                hy=float(size[1]),
                hz=float(size[2]),
                cfg=collision,
                color=(0.12, 0.32, 0.42),
                label="collection_bin/" + label,
            )


class _UncutCable:
    """Read material intervals for an intact routing cable."""

    def __init__(self, asset):
        self.asset, self.topology = asset, self
        self.length = float(asset.rest_s[-1])
        self.cuts, self.plug_fragment = [], [0, 0]
        self.cells = [
            SimpleNamespace(
                body=body, shape=shape, lo=float(lo), hi=float(hi), length=float(hi - lo), radius=float(radius)
            )
            for body, shape, lo, hi, radius in zip(
                asset.rod_bodies, asset.rod_shapes, asset.rest_s[:-1], asset.rest_s[1:], asset.radii, strict=True
            )
        ]
        self.fragments = [self.cells]


class EpisodeRuntime:
    """Compose intact routing cables and dynamically cuttable removal cables.

    A view owns a cable's material intervals but shares the entire model/state.
    Rebuilds retain global body indices, append split cells, and synchronize all
    views before the next detector/solver step. No separate cable simulations.
    """

    def __init__(
        self,
        record,
        *,
        device="cpu",
        initialize=True,
        initial_state=None,
        initialization_observer=None,
        robots_factory=None,
    ):
        self.record = record
        self.initialization_observer = initialization_observer
        self.settings = record.data["generator_config"]["simulation"]
        self.time, self.events, self.actions = 0.0, [], []
        self.monitor = TaskMonitor(record)
        self.tool = (
            ScissorTool(mount_pose=(0, 0, -20, 0, 0, 0, 1), angle=0.8) if record.data["scene"] == "removal" else None
        )
        library = CableLibrary()
        wires = record.data["wires"]
        configs = [record.config(wire) for wire in wires]
        if len({c.data["cable"]["plasticity"]["mode"] for c in configs}) != 1:
            raise ValueError("Shared solver currently requires a single plasticity mode.")
        self.bench = RoutingBench(RoutingLayout(record.data["layout"])) if record.data["layout"] else None
        self.robots = None
        if record.data.get("robots"):
            from cable_sim.examples.cable._episode_robots import EpisodeRobots  # noqa: PLC0415

            self.robots = (robots_factory or EpisodeRobots)(record, self.bench, self.tool)
        backgrounds = [
            library.create(
                c,
                initial_points=w["initial_points_m"],
                initial_twist_rad=w["initial_twist_rad"],
                initial_roll_rad=w.get("initial_roll_rad", 0.0),
                ground=False,
                device=device,
            )
            for w, c in zip(wires[1:], configs[1:], strict=True)
        ]
        bundle = BundleFixture(backgrounds)
        workcell = self.robots.workcell if self.robots else None
        fixtures = [self.bench or workcell or _Table(record.data["generator_config"]["table_height_m"])]
        if self.robots:
            fixtures.append(self.robots)
        if record.data["task"].get("collection_bin"):
            fixtures.append(_CollectionBin(record.data["task"]["collection_bin"]))
        fixtures.append(bundle)
        self.asset = library.create(
            configs[0],
            initial_points=wires[0]["initial_points_m"],
            initial_twist_rad=wires[0]["initial_twist_rad"],
            initial_roll_rad=wires[0].get("initial_roll_rad", 0.0),
            ground=False,
            device=device,
            tools=[self.tool] if self.tool else [],
            fixtures=fixtures,
            use_graph=True,
        )
        bundle.initialize(self.asset)
        self.views = [copy.copy(self.asset)]
        for asset, bodies, shapes, joints in zip(backgrounds, bundle.bodies, bundle.shapes, bundle.joints, strict=True):
            view = copy.copy(asset)
            view.rod_bodies = bodies[asset.rod_bodies].tolist()
            view.plug_bodies = bodies[asset.plug_bodies].tolist()
            view.rod_shapes = shapes[asset.rod_shapes].tolist()
            view.plug_shapes = [shapes[s].tolist() for s in asset.plug_shapes]
            view.material_joints = joints[asset.material_joints].tolist()
            view.endpoint_joints = joints[asset.endpoint_joints].tolist()
            view.tools = (self.tool,) if self.tool else ()
            self.views.append(view)
        # The original background builder used capsules. Cut surfaces need flat
        # cell faces, exactly as CableAsset uses whenever a tool is authored.
        for view in self.views[1:] if self.tool else ():
            for shape in view.rod_shapes:
                self.asset.builder.shape_type[shape] = newton.GeoType.CYLINDER
        if backgrounds:
            state = self.asset.state
            poses, velocities = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
            histories = {k: getattr(state.vbd, f"cosserat_{k}").numpy().copy() for k in _HISTORY_FIELDS}
            self.asset._build_runtime(device)
            for state in (self.asset.state, self.asset.output):
                state.body_q.assign(poses)
                state.body_qd.assign(velocities)
                for key, values in histories.items():
                    getattr(state.vbd, f"cosserat_{key}").assign(values)
        self._sync(self.asset)
        self._targets = wp.empty(self.asset.model.body_count, dtype=wp.transform, device=self.asset.model.device)
        self.controllers = [CableScissors(v, [self.tool]) if self.tool else _UncutCable(v) for v in self.views]
        self.holding = None
        self._placement_target = None
        self._placement_force = None
        self.initial_diagnostics = None
        plastic = self.asset.state.vbd.cosserat_plastic.numpy()
        self._residual_initial = {
            i: {
                "joints": list(view.material_joints),
                "plastic": plastic[view.material_joints].copy(),
                "dual": np.r_[view.lengths[0] / 2, (view.lengths[:-1] + view.lengths[1:]) / 2, view.lengths[-1] / 2],
            }
            for i, view in enumerate(self.views)
            if getattr(view, "_initial_residual_shape", None) is not None
        }
        if initial_state is not None:
            self.restore_initial(initial_state)
        elif initialize:
            self.initialize()
        self.control_start_time = self.time

    def _sync(self, source):
        values = {key: getattr(source, key) for key in _RUNTIME}
        for view in (self.asset, *self.views):
            for key, value in values.items():
                setattr(view, key, value)
        if getattr(self, "_drag_model", None) is not source.model:
            rates = np.zeros((source.model.body_count, 2), dtype=np.float32)
            for view in self.views:
                sim = view.config.data["simulation"]
                rates[view.rod_bodies + view.plug_bodies] = [sim["linear_drag_per_s"], sim["angular_drag_per_s"]]
            self._drag_rates = wp.array(rates, dtype=wp.vec2, device=source.model.device)
            self._drag_model = source.model

    def _apply_drag(self):
        if self.record.data["scene"] != "routing":
            return
        wp.launch(
            _cable_drag,
            self.asset.model.body_count,
            inputs=[
                self.asset.state.body_q,
                self.asset.state.body_qd,
                self.asset.model.body_mass,
                self.asset.model.body_inertia,
                self._drag_rates,
            ],
            outputs=[self.asset.state.body_f],
            device=self.asset.model.device,
        )

    def restore_initial(self, path):
        """Restore a compatible uncut state exactly, retaining reference geometry.

        Native contact caches are restored. The initial scene is exact; subsequent
        GPU contact trajectories are not claimed to be bitwise deterministic.
        """
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if self.record.data["scene"] == "routing":
            if meta.get("routing_dynamics_version") != _ROUTING_DYNAMICS_VERSION:
                raise ValueError("Routing snapshot uses an obsolete dynamics version; regenerate its initialization.")
            if meta.get("initialization_status") == "physics_initialized" and not meta.get("routing_rest", {}).get(
                "passed"
            ):
                raise ValueError("Routing snapshot lacks a passed continuous rest check.")
        fingerprint = meta.get("episode_fingerprint")
        physics_fingerprint = meta.get("physics_fingerprint")
        if fingerprint is None and (path.parent / "episode.json").exists():
            from cable_sim.episodes import EpisodeRecord  # noqa: PLC0415

            original = EpisodeRecord.load(path.parent / "episode.json")
            fingerprint, physics_fingerprint = original.fingerprint, original.physics_fingerprint
        if fingerprint != self.record.fingerprint and physics_fingerprint != self.record.physics_fingerprint:
            raise ValueError("Initial snapshot belongs to a different resolved episode.")
        if any(len(f) != 1 for f in meta["fragments"]) or meta.get("events"):
            raise ValueError("Initial replay requires an uncut snapshot; use action replay for cuts.")
        if self.robots:
            if not meta.get("robots"):
                raise ValueError("Initial snapshot is missing the dual-Franka joint state.")
            self.robots.restore(meta["robots"])
        with np.load(path, allow_pickle=False) as arrays:
            poses, velocity = arrays["body_q"], arrays["body_qd"]
            if poses.shape != (self.asset.model.body_count, 7) or velocity.shape != (self.asset.model.body_count, 6):
                raise ValueError("Initial snapshot does not match the reconstructed body topology.")
            if (
                not np.isfinite(poses).all()
                or not np.isfinite(velocity).all()
                or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-4)
            ):
                raise ValueError("Invalid initial poses/velocities.")
            for state in (self.asset.state, self.asset.output):
                state.body_q.assign(poses)
                state.body_qd.assign(velocity)
                for field in _HISTORY_FIELDS:
                    target = getattr(state.vbd, f"cosserat_{field}")
                    values = arrays[f"cosserat_{field}"]
                    if values.shape != target.numpy().shape or not np.isfinite(values).all():
                        raise ValueError("Invalid initial material history.")
                    target.assign(values)
                    getattr(self.asset.solver._cosserat, field).assign(values)
            native = self.asset.solver._cosserat_native
            if native is not None:
                native.restore_contact_history(arrays)
        self.time = float(meta["time_s"])
        for controller in self.controllers if self.tool else ():
            controller._previous_cable = poses.copy()
            controller._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
        self.initial_diagnostics = meta["diagnostics"]
        self.record.data["validation"].update(
            status=meta.get("initialization_status", "geometry_candidate"),
            initialization=self.initial_diagnostics,
            initial_state_replay={
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "body_poses_bitwise_equal": bool(np.array_equal(poses, self.asset.state.body_q.numpy())),
            },
        )
        if self.record.data["scene"] == "routing" and "routing_rest" in meta:
            self.record.data["validation"]["routing_rest"] = meta["routing_rest"]
        self._pin_endpoints()
        self.asset._graph_targets.assign(self.asset.state.body_q)

    def section(self, wire_index, s):
        cells = self.controllers[wire_index].topology.cells
        cell = next(c for c in cells if c.lo - 1e-10 <= s <= c.hi + 1e-10)
        pose = self.asset.state.body_q.numpy()[cell.body]
        tangent = rotate(pose[3:], [0, 0, 1])
        return pose[:3] + (s - (cell.lo + cell.hi) / 2) * tangent, tangent

    def aim_scissors(self, wire_index, s):
        if self.tool is None:
            raise ValueError("The routing scene has no scissors.")
        point, z = self.section(wire_index, s)
        axis = np.array([0.0, 0, 1]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
        x = np.cross(axis, z)
        x /= np.linalg.norm(x)
        q = np.asarray(wp.quat_from_matrix(wp.mat33(np.column_stack((x, np.cross(z, x), z)))))
        pose = np.r_[point - 0.065 * x, q]
        if self.robots and self.robots.wrist_cutter:
            self.robots.command_pose(1, pose)
            self.tool.command(angle=0.8)
        else:
            self.tool.command(mount_pose=pose, angle=0.8)
        self.actions.append(
            {
                "time_s": self.time - self.control_start_time,
                "action": "aim_scissors",
                "wire_index": wire_index,
                "wire_id": self.record.data["wires"][wire_index]["id"],
                "s_m": s,
            }
        )

    def grasp(self, wire_index, s, target):
        """Use the existing mouse-style force grasp; never bind or teleport material."""
        self.holding = (int(wire_index), float(s), np.asarray(target, dtype=float))
        self.actions.append(
            {
                "time_s": self.time - self.control_start_time,
                "action": "grasp",
                "wire_index": int(wire_index),
                "s_m": float(s),
                "target_m": np.asarray(target).tolist(),
            }
        )

    def cut_connection(self, wire_index, material_s):
        """Immediately sever one cable's existing segment connection [m].

        This explicit command is independent of blade intersection. Material
        poses, velocities, reference state and masses are preserved. Return
        the recorded event, or None for a connection that was already cut.
        """
        if self.tool is None:
            raise ValueError("This runtime has no cutting controller.")
        if not isinstance(wire_index, (int, np.integer)) or not 0 <= wire_index < len(self.controllers):
            raise ValueError("Unknown cable index.")
        controller = self.controllers[wire_index]
        controller.time = self.time
        if not controller.cut_connection(material_s):
            return None
        self._sync(controller.asset)
        event = {
            "trigger": "command",
            "cable_id": self.record.data["wires"][wire_index]["id"],
            "material_s_m": controller.events[-1]["material_s_m"],
            "world_point_m": controller.events[-1]["world_point_m"],
            "time_s": self.time,
            "tool": self.tool.label,
            "opening_rad": self.tool.angle,
            "fragments": self.fragments(wire_index),
        }
        controller.events[-1] = event
        self.events.append(event)
        self.actions.append({"action": "cut_connection", "wire_index": int(wire_index), **event})
        self.monitor.cut(event, controller.topology.length)
        return event

    def restore_state(self, path):
        """Restore a full control-boundary snapshot with commanded cuts.

        Rebuild each recorded connection cut before restoring positions,
        velocities, material history and matched contact history. Start with
        a freshly constructed runtime of the same physical scene. Interior
        segment splits and snapshots taken inside a robot interval are not
        supported.
        """
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if self.record.data["scene"] == "routing" and meta.get("routing_dynamics_version") != _ROUTING_DYNAMICS_VERSION:
            raise ValueError("Routing snapshot uses an obsolete dynamics version; regenerate its initialization.")
        if self.events or any(c.topology.cuts for c in self.controllers):
            raise ValueError("Restore requires a fresh uncut runtime.")
        if (
            meta["physics_fingerprint"] != self.record.physics_fingerprint
            and meta["episode_fingerprint"] != self.record.fingerprint
        ):
            raise ValueError("Snapshot belongs to a different physical episode.")
        ids = [wire["id"] for wire in self.record.data["wires"]]
        commands = []
        seen = set()
        for event in meta.get("events", []):
            if event.get("trigger") != "command" or event["cable_id"] not in ids:
                raise ValueError("Restore supports only explicit connection-cut events.")
            wire = ids.index(event["cable_id"])
            s = float(event["material_s_m"])
            cells = self.controllers[wire].topology.cells
            if not np.isfinite(s) or not any(abs(a.hi - s) < 1e-8 for a in cells[:-1]):
                raise ValueError("Snapshot cut is not an existing segment connection.")
            key = (wire, round(s, 8))
            if key in seen:
                raise ValueError("Snapshot contains a duplicate connection cut.")
            seen.add(key)
            commands.append((wire, s, event))
        with np.load(path, allow_pickle=False) as saved:
            arrays = {name: saved[name].copy() for name in saved.files}
        for name, shape in (
            ("body_q", (self.asset.model.body_count, 7)),
            ("body_qd", (self.asset.model.body_count, 6)),
        ):
            if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
                raise ValueError("Invalid snapshot body state or body topology.")
        if not np.allclose(np.linalg.norm(arrays["body_q"][:, 3:], axis=1), 1, atol=1e-4):
            raise ValueError("Invalid snapshot body rotations.")
        for name in _HISTORY_FIELDS:
            values = arrays[f"cosserat_{name}"]
            expected = getattr(self.asset.state.vbd, f"cosserat_{name}").numpy().shape
            if values.shape != expected or not np.isfinite(values).all():
                raise ValueError("Invalid snapshot material history: " + name)
        if self.robots and not meta.get("robots"):
            raise ValueError("Snapshot is missing the dual-Franka joint state.")
        for wire, s, event in commands:
            self.time = event["time_s"]
            self.cut_connection(wire, s)
            self.actions[-1] = {"action": "cut_connection", "wire_index": wire, **event}
        if [self.fragments(i) for i in range(len(self.views))] != meta["fragments"]:
            raise ValueError("Restored material connectivity differs from the snapshot.")
        if self.robots:
            self.robots.restore(meta["robots"])
        for state in (self.asset.state, self.asset.output):
            state.body_q.assign(arrays["body_q"])
            state.body_qd.assign(arrays["body_qd"])
            state.clear_forces()
            for name in _HISTORY_FIELDS:
                getattr(state.vbd, f"cosserat_{name}").assign(arrays[f"cosserat_{name}"])
                getattr(self.asset.solver._cosserat, name).assign(arrays[f"cosserat_{name}"])
        native = self.asset.solver._cosserat_native
        if native is not None:
            native.restore_contact_history(arrays)
        angle_history = getattr(self.asset.solver, "joint_angle_prev", None)
        if angle_history is not None and "rigid_joint_angle_prev" in arrays:
            values = arrays["rigid_joint_angle_prev"]
            if values.shape != angle_history.shape or not np.isfinite(values).all():
                raise ValueError("Invalid rigid joint angle history")
            if "rigid_body_q_prev" not in arrays or "rigid_pose_rebaseline_mask" not in arrays:
                raise ValueError("Incomplete rigid solver history")
            for name, field in (
                ("rigid_body_q_prev", "body_q_prev"),
                ("rigid_pose_rebaseline_mask", "_rigid_pose_rebaseline_mask"),
            ):
                if (
                    arrays[name].shape != getattr(self.asset.solver, field).numpy().shape
                    or not np.isfinite(arrays[name]).all()
                ):
                    raise ValueError("Invalid rigid solver history: " + name)
                getattr(self.asset.solver, field).assign(arrays[name])
            angle_history.assign(values)
            self.rigid_joint_history_restore = {"mode": "saved_angle_body_and_rebaseline_history"}
        elif angle_history is not None and hasattr(self.robots, "joints"):
            # Legacy checkpoints omitted the revolute-angle branch history.
            # Above pi, zero history chooses the other turn and a false drive error.
            values = angle_history.numpy()
            coordinates = np.concatenate(meta["robots"]["joints"])
            if len(coordinates) != len(self.robots.joints):
                raise ValueError("Invalid saved robot joint coordinate count")
            values[self.robots.dofs] = coordinates
            angle_history.assign(values)
            self.asset.solver.body_q_prev.assign(arrays["body_q"])
            self.asset.solver._rigid_pose_rebaseline_mask.zero_()
            self.rigid_joint_history_restore = {"mode": "seeded_from_saved_robot_coordinates_for_legacy_checkpoint"}
        if self.robots is not None and angle_history is not None:
            if not hasattr(self, "rigid_joint_history_restore"):
                self.rigid_joint_history_restore = {"mode": "legacy_without_dynamic_robot_joint_history"}
            restored_warm, missing_warm = [], []
            for field in _RIGID_JOINT_WARM_FIELDS:
                key = "rigid_" + field
                if key not in arrays:
                    missing_warm.append(field)
                    continue
                destination = getattr(self.asset.solver, field)
                if arrays[key].shape != destination.numpy().shape or not np.isfinite(arrays[key]).all():
                    raise ValueError("Invalid rigid joint warm history: " + key)
                destination.assign(arrays[key])
                restored_warm.append(field)
            if meta.get("rigid_solver_history_version") == 1 and missing_warm:
                raise ValueError("Incomplete versioned rigid joint warm history")
            self.rigid_joint_history_restore.update(restored_warm_fields=restored_warm, cold_warm_fields=missing_warm)
        self.events[:] = meta.get("events", [])
        for i, controller in enumerate(self.controllers if self.tool else ()):
            if self.tool is not None:
                controller.events = [event for event in self.events if event["cable_id"] == ids[i]]
                controller._previous_cable = arrays["body_q"].copy()
                controller._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
        self.time = float(meta["time_s"])
        self.monitor.result = meta["result"]

    def step(self, dt, *, forces=None, detect=True, monitor=False):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Step duration must be positive and finite.")
        if not detect:
            self.asset.state.clear_forces()
            self._apply_drag()
            if forces is not None:
                forces(self.asset)
            if self._placement_target is not None:
                body, target = self._placement_target
                poses = self.asset.state.body_q.numpy().copy()
                poses[body] = target
                self.asset._graph_targets.assign(poses)
            if self._placement_force is not None:
                body, target, stiffness, damping, limit = self._placement_force
                position = self.asset.state.body_q.numpy()[body, :3]
                velocity = self.asset.state.body_qd.numpy()[body, :3]
                force = stiffness * (target - position) - damping * velocity
                force *= min(1.0, limit / max(np.linalg.norm(force), 1e-12))
                applied = self.asset.state.body_f.numpy()
                applied[body, :3] += force
                self.asset.state.body_f.assign(applied)
            self._advance_asset(dt, self.asset._graph_targets if self.asset._graph_warmed else None)
            self._sync(self.asset)
            self.time += dt
            return
        if self.robots:
            self.robots.advance(dt)
        current_poses = self.asset.state.body_q.numpy()
        for index, controller in enumerate(self.controllers if self.tool else ()):
            if not controller.automatic_cutting:
                continue
            for event in controller._detect(current_poses):
                if controller.topology.apply(event):
                    self._sync(controller.asset)
                    current_poses = self.asset.state.body_q.numpy()
                    wire_id = self.record.data["wires"][index]["id"]
                    row = {
                        "cable_id": wire_id,
                        "material_s_m": event.material_s,
                        "world_point_m": list(event.point),
                        "time_s": self.time,
                        "tool": event.tool.label,
                        "stroke": event.stroke,
                        "support_m": list(event.support),
                        "clearance_m": list(event.clearance),
                        "opening_rad": event.opening,
                        "fragments": self.fragments(index),
                    }
                    controller.events.append(row)
                    self.events.append(row)
                    self.monitor.cut(row, controller.topology.length)
        poses = current_poses.copy()
        if self.robots:
            self.robots.write_targets(poses)
        if self.tool:
            poses[self.tool.bodies] = self.tool.poses()
        # Shift the material coordinate per cable for contact filtering. Equal
        # local arclength on two cables must never arm the wrong cable's edges.
        if self.tool:
            cells, armed, closing, offset = [], {self.tool: []}, {self.tool: False}, 0.0
            filter_active = any(c._closing[self.tool] and c._armed[self.tool] for c in self.controllers)
            for controller in self.controllers:
                if filter_active:
                    for cell in controller.topology.cells:
                        c = copy.copy(cell)
                        c.lo, c.hi = c.lo + offset, c.hi + offset
                        cells.append(c)
                armed[self.tool].extend(s + offset for s in controller._armed[self.tool])
                closing[self.tool] |= controller._closing[self.tool]
                offset += controller.topology.length + 1.0
                controller._previous[self.tool] = (self.tool.mount_pose.copy(), self.tool.angle)
                controller._previous_cable = current_poses
            self.asset.pipeline.configure([self.tool], cells, armed, closing)
        self.asset.state.clear_forces()
        self._apply_drag()
        if forces is not None:
            forces(self.asset)
        if self.holding:
            i, s, goal = self.holding
            point, _ = self.section(i, s)
            cell = next(c for c in self.controllers[i].topology.cells if c.lo <= s <= c.hi)
            velocity = self.asset.state.body_qd.numpy()[cell.body, :3]
            mass = sum(self.asset.model.body_mass.numpy()[self.views[i].rod_bodies + self.views[i].plug_bodies])
            force = 12.0 * (goal - point) - 2 * np.sqrt(12 * mass) * velocity
            force *= min(1.0, 3 * mass * 9.81 / max(np.linalg.norm(force), 1e-12))
            f = self.asset.state.body_f.numpy()
            f[cell.body, :3] += force
            self.asset.state.body_f.assign(f)
        if self._targets.shape[0] != self.asset.model.body_count:
            self._targets = wp.empty(self.asset.model.body_count, dtype=wp.transform, device=self.asset.model.device)
        self._targets.assign(poses)
        self._advance_asset(dt, self._targets)
        self._sync(self.asset)
        self.time += dt
        if monitor:
            self.monitor.update(self, dt)

    def _advance_asset(self, dt, targets):
        self.asset.step(dt, targets=targets)

    def advance(self, seconds, **kwargs):
        update = kwargs.pop("monitor", True)
        observer = kwargs.pop("observer", None)
        dt = 1 / (60 * self.settings["substeps"])
        for index in range(int(np.ceil(seconds / dt))):
            self.step(dt, **kwargs)
            if observer is not None and (index + 1) % self.settings["substeps"] == 0:
                observer(self)
        self.asset.solver.check_cosserat_status()
        if update:
            self.monitor.update(self, seconds)

    def initialize(self):
        # Existing bodies are held at separated height layers until their turn.
        # Releasing flags keeps inverse mass/inertia and contacts in the same solver.
        original = self.asset.model.body_flags.numpy().copy()
        self.asset._graph_targets.assign(self.asset.state.body_q)
        flags = original.copy()
        released = []
        for view in self.views:
            flags[view.rod_bodies + view.plug_bodies] = int(newton.BodyFlags.KINEMATIC)
        for index in self.record.data.get("placement_order", range(len(self.views))):
            view = self.views[index]
            bodies = view.rod_bodies + view.plug_bodies
            gap = self.settings.get("release_clearance_m")
            if self.record.data["scene"] == "removal" and gap is not None:
                if not np.isfinite(gap) or gap <= 0:
                    raise ValueError("release_clearance_m must be positive and finite.")
                # Place the held, nonintersecting loading volume above the
                # deposited pile before release. This avoids a tower whose
                # drop height grows with cable count. Keep a conservative
                # body-extent margin on both volumes, including connectors.
                poses = self.asset.state.body_q.numpy().copy()
                margin = 0.06
                top = self.record.data["generator_config"]["table_height_m"]
                if released:
                    top = max(top, float(poses[released, 2].max()) + margin)
                offset = min(0.0, top + gap + margin - float(poses[bodies, 2].min()))
                poses[bodies, 2] += offset
                for state in (self.asset.state, self.asset.output):
                    state.body_q.assign(poses)
                self.asset._graph_targets.assign(poses)
                self.record.data["validation"].setdefault("placement_actions", []).append(
                    {"wire_index": index, "translation_z_m": offset, "release_time_s": self.time, "clearance_m": gap}
                )
            flags[view.rod_bodies + view.plug_bodies] = original[view.rod_bodies + view.plug_bodies]
            self.asset.model.body_flags.assign(flags)
            released.extend(bodies)
            self.advance(
                self.settings["drop_seconds_per_wire"],
                detect=False,
                monitor=False,
                observer=self.initialization_observer,
            )
            poses = self.asset.state.body_q.numpy()
            if not np.isfinite(poses).all() or np.max(np.abs(poses[released, :3])) > 10:
                raise ValueError("Initialization rejected: nonfinite/exploding drop.")
        self.asset.model.body_flags.assign(original)
        if self.record.data.get("initialization_process"):
            self._mix_bights()
        self.advance(
            self.settings["settle_seconds"], detect=False, monitor=False, observer=self.initialization_observer
        )
        self.initial_diagnostics = self.diagnostics()
        extra = 0.0
        settling_limits = ("max_speed_m_s", "max_angular_speed_rad_s", "max_penetration_m")
        while (
            any(self.initial_diagnostics[k] > self.settings[k] for k in settling_limits)
            and extra < self.settings["max_settle_seconds"]
        ):
            self.advance(0.25, detect=False, monitor=False, observer=self.initialization_observer)
            extra += 0.25
            self.initial_diagnostics = self.diagnostics()
        rest = self._settle_routing_rest()
        if rest is not None:
            self.initial_diagnostics = self.diagnostics()
        reasons = []
        if rest is not None and not rest["passed"]:
            reasons.append("routing_cable_has_not_come_to_rest")
        for key, limit in (
            ("max_penetration_m", self.settings["max_penetration_m"]),
            ("max_speed_m_s", self.settings["max_speed_m_s"]),
            ("max_angular_speed_rad_s", self.settings["max_angular_speed_rad_s"]),
        ):
            if self.initial_diagnostics[key] > limit:
                reasons.append(f"{key}={self.initial_diagnostics[key]:.6g} exceeds {limit}")
        if not self.initial_diagnostics["finite"]:
            reasons.append("nonfinite_state")
        if self.initial_diagnostics["minimum_body_height_above_table_m"] < -0.01:
            reasons.append("material_fell_off_table")
        height_limit = self.settings.get("maximum_initial_material_height_m", 0.18)
        if self.initial_diagnostics["maximum_body_height_above_table_m"] > height_limit:
            reasons.append("material_caught_above_table_workspace")
        if self.record.data["scene"] == "removal" and self.initial_diagnostics["cross_wire_near_contacts"] < 1:
            reasons.append("pile_has_no_cross_wire_contacts")
        process = self.record.data.get("initialization_process")
        if process and self.initial_diagnostics["mixed_order_pairs"] < process["settings"]["minimum_mixed_pairs"]:
            reasons.append("whole_cable_layering_without_mixed_over_under_pairs")
        self.record.data["validation"].update(
            status="initialization_rejected" if reasons else "physics_initialized",
            initialization=self.initial_diagnostics,
            rejection_reasons=reasons,
            extra_settle_seconds=extra,
            maximum_initial_material_height_m=height_limit,
        )
        if reasons:
            raise ValueError("Initialization rejected: " + "; ".join(reasons))
        for controller in self.controllers if self.tool else ():
            controller._previous_cable = self.asset.state.body_q.numpy().copy()
        self._pin_endpoints()

    def _settle_routing_rest(self):
        """Measure every display frame during consecutive live settling windows.

        Checking only the two endpoints can accept a moving cable that returns
        to its starting pose. Frame displacement is also more useful for visible
        rest than velocities reconstructed from sub-micron float32 corrections
        at the much shorter solver timestep. Raw solver speeds remain recorded.
        """
        spec = self.settings.get("routing_rest")
        if self.record.data["scene"] != "routing" or spec is None:
            return None
        values = [spec[key] for key in ("window_s", "max_seconds", "max_displacement_m", "max_rotation_rad")]
        frame_speed_limit = spec.get("max_frame_speed_m_s", spec.get("max_speed_m_s", 0.0005))
        values.append(frame_speed_limit)
        if not np.isfinite(values).all() or min(values) <= 0 or spec["max_seconds"] < spec["window_s"]:
            raise ValueError("Routing rest limits must be finite and positive, with max_seconds >= window_s.")
        active = np.concatenate([v.rod_bodies + v.plug_bodies for v in self.views])
        elapsed = 0.0
        consecutive = 0
        required = spec.get("consecutive_windows", 2)
        if not isinstance(required, int) or required < 1:
            raise ValueError("consecutive_windows must be a positive integer.")
        windows = []
        self.record.data["validation"]["routing_rest_windows"] = windows
        result = {"passed": False}
        while elapsed + spec["window_s"] <= spec["max_seconds"] + 1e-9:
            before = self.asset.state.body_q.numpy()[active].copy()
            previous = before.copy()
            displacement, angle, speed, frame_speed = 0.0, 0.0, 0.0, 0.0

            def observe(runtime, before=before):
                nonlocal previous, displacement, angle, speed, frame_speed
                after = runtime.asset.state.body_q.numpy()[active]
                displacement = max(displacement, float(np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max()))
                frame_speed = max(frame_speed, float(60 * np.linalg.norm(after[:, :3] - previous[:, :3], axis=1).max()))
                qa, qb = after[:, 3:].astype(float), before[:, 3:].astype(float)
                cosine = np.abs(np.sum(qa * qb, axis=1)) / (np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1))
                angle = max(angle, float((2 * np.arccos(np.clip(cosine, 0, 1))).max()))
                velocity = runtime.asset.state.body_qd.numpy()[active]
                speed = max(speed, float(np.linalg.norm(velocity[:, :3], axis=1).max()))
                previous = after.copy()
                if self.initialization_observer is not None:
                    self.initialization_observer(runtime)

            self.advance(spec["window_s"], detect=False, monitor=False, observer=observe)
            elapsed += spec["window_s"]
            quiet = (
                displacement <= spec["max_displacement_m"]
                and angle <= spec["max_rotation_rad"]
                and frame_speed <= frame_speed_limit
            )
            consecutive = consecutive + 1 if quiet else 0
            result = {
                "passed": consecutive >= required,
                "consecutive_quiet_windows": consecutive,
                "elapsed_s": elapsed,
                "window_s": spec["window_s"],
                "max_displacement_m": displacement,
                "max_rotation_rad": angle,
                "max_speed_m_s": speed,
                "max_frame_speed_m_s": frame_speed,
            }
            self.record.data["validation"]["routing_rest"] = result
            windows.append(result)
            if result["passed"]:
                break
        self.record.data["validation"]["routing_rest"] = result
        return result

    def _mix_bights(self):
        """Physical local lift/carry/release, inspired by HULK's perturbations.

        A force-limited moving spring pulls one cell without prescribing its
        rotation. Legacy records may use a temporary kinematic material grasp.
        All other cells, connectors and cables respond through the same solver.
        """
        process = self.record.data["initialization_process"]
        spec = process["settings"]
        self.record.data["validation"]["mixing_before_pairs"] = self._crossing_orders()
        log = self.record.data["validation"].setdefault("mixing_actions", [])
        for action in process["actions"]:
            index = action["wire_index"]
            cells = self.controllers[index].topology.cells
            body = cells[min(int(action["fraction"] * len(cells)), len(cells) - 1)].body
            original = self.asset.model.body_flags.numpy().copy()
            flags = original.copy()
            force_control = spec.get("control", "kinematic") == "force_limited"
            if not force_control:
                flags[body] = int(newton.BodyFlags.KINEMATIC)
            masses = self.asset.model.body_mass.numpy()
            stiffness = spec.get("stiffness_n_m", 15.0)
            damping = 2 * spec.get("damping_ratio", 1.0) * np.sqrt(stiffness * masses[body])
            limit = min(spec.get("maximum_force_n", 2.0), 3 * 9.81 * float(masses[self.views[index].rod_bodies].sum()))
            pose = self.asset.state.body_q.numpy()[body].copy()
            other = self.asset.state.body_q.numpy()[self.views[action["other_wire"]].rod_bodies, :3]
            destination = np.median(other, axis=0)
            destination[:2] += action["offset_xy_m"]
            delta = destination[:2] - pose[:2]
            delta *= min(1.0, spec["maximum_carry_m"] / max(np.linalg.norm(delta), 1e-12))
            elevated = pose[:3].copy()
            elevated[2] = max(elevated[2], float(np.quantile(other[:, 2], 0.9))) + action["lift_m"]
            carried = elevated.copy()
            carried[:2] += delta
            lowered = carried.copy()
            lowered[2] = max(
                self.record.data["generator_config"]["table_height_m"] + 0.035, float(np.median(other[:, 2])) + 0.025
            )
            row = {
                **action,
                "body_id": body,
                "start_time_s": self.time,
                "start_pose_m_xyzw": pose.tolist(),
                "path_m": [],
                "reached_path_m": [],
                "control": "force_limited" if force_control else "kinematic",
                "maximum_force_n": limit if force_control else None,
            }
            self.asset.model.body_flags.assign(flags)
            try:
                for goal in (elevated, carried, lowered):
                    start = pose[:3].copy()
                    frames = max(1, int(np.ceil(np.linalg.norm(goal - start) / spec["speed_m_s"] * 60)))
                    steps = frames * self.settings["substeps"]
                    dt = 1 / (60 * self.settings["substeps"])
                    for step in range(steps):
                        alpha = (step + 1) / steps
                        pose[:3] = start + alpha * (goal - start)
                        if force_control:
                            self._placement_force = (body, pose[:3].copy(), stiffness, damping, limit)
                        else:
                            self._placement_target = (body, pose.copy())
                        self.step(dt, detect=False)
                        if self.initialization_observer is not None and (step + 1) % self.settings["substeps"] == 0:
                            self.initialization_observer(self)
                    self.asset.solver.check_cosserat_status()
                    row["path_m"].append(goal.tolist())
                    row["reached_path_m"].append(self.asset.state.body_q.numpy()[body, :3].tolist())
            finally:
                self._placement_target = None
                self._placement_force = None
                self.asset.model.body_flags.assign(original)
                self.asset._graph_targets.assign(self.asset.state.body_q)
            row["release_time_s"] = self.time
            self.advance(
                spec["release_settle_seconds"], detect=False, monitor=False, observer=self.initialization_observer
            )
            row["after"] = self._crossing_orders()
            log.append(row)

    def _crossing_orders(self):
        segments = [self.cell_segments(i) for i in range(len(self.views))]
        result = []
        for i, a in enumerate(segments):
            for j in range(i):
                height = 0.5 * (
                    self.views[i].config.data["cable"]["radius_m"] + self.views[j].config.data["cable"]["radius_m"]
                )
                order = crossing_order(a, segments[j], height)
                order["near_contacts"] = int(np.count_nonzero(_segment_distances(a, segments[j]) < 2 * height + 0.001))
                order["mixed"] = order["mixed"] and order["near_contacts"] > 0
                result.append({"wire_a": i, "wire_b": j, **order})
        return result

    def _pin_endpoints(self):
        # Optional pins are fixed only after the physical placement has settled.
        constraints = self.record.data["task"].get("constraints", [])
        self.record.data["validation"].pop("fixed_endpoint_poses", None)
        for constraint in constraints:
            if constraint.get("type") != "fixed_endpoint":
                continue
            i = next(i for i, w in enumerate(self.record.data["wires"]) if w["id"] == constraint["cable_id"])
            body = self.views[i].plug_bodies[constraint["end"]]
            flags = self.asset.model.body_flags.numpy()
            flags[body] = int(newton.BodyFlags.KINEMATIC)
            self.asset.model.body_flags.assign(flags)
            self.asset.builder.body_flags[body] = int(newton.BodyFlags.KINEMATIC)
            self.record.data["validation"].setdefault("fixed_endpoint_poses", []).append(
                {**constraint, "fixed_pose_m_xyzw": self.asset.state.body_q.numpy()[body].tolist()}
            )

    def fragments(self, index):
        top = self.controllers[index].topology
        wire_id = self.record.data["wires"][index]["id"]
        result = []
        for fi, cells in enumerate(top.fragments):
            lo, hi = cells[0].lo, cells[-1].hi
            identity = hashlib.sha256(f"{wire_id}:{lo:.12f}:{hi:.12f}".encode()).hexdigest()[:12]
            result.append(
                {
                    "cable_id": wire_id,
                    "fragment_id": f"{wire_id}/{identity}",
                    "interval_m": [lo, hi],
                    "body_ids": [c.body for c in cells],
                    "plug_ends": [end for end, f in enumerate(top.plug_fragment) if f == fi],
                }
            )
        return result

    def cell_segments(self, index):
        top = self.controllers[index].topology
        cells = top.cells
        poses = self.asset.state.body_q.numpy()[[c.body for c in cells]]
        tangent = rotate(poses[:, 3:], np.array([0, 0, 1]))
        half = np.asarray([c.length / 2 for c in cells])[:, None] * tangent
        return np.stack((poses[:, :3] - half, poses[:, :3] + half), axis=1)

    def diagnostics(self):
        poses, velocities = self.asset.state.body_q.numpy(), self.asset.state.body_qd.numpy()
        segments = [self.cell_segments(i) for i in range(len(self.views))]
        radii = [np.asarray([c.radius for c in c.topology.cells]) for c in self.controllers]
        penetration, cross_contacts, projected, wraps = 0.0, 0, 0, 0.0
        for i, seg in enumerate(segments):
            distance = _segment_distances(seg, seg)
            # Adjacent and next-adjacent rigid cells share a continuous bend.
            mask = np.abs(np.arange(len(seg))[:, None] - np.arange(len(seg))[None]) > 2
            depths = radii[i][:, None] + radii[i][None] - distance
            penetration = max(penetration, float(np.max(np.where(mask, depths, 0))))
            for j in range(i):
                distance = _segment_distances(seg, segments[j])
                threshold = radii[i][:, None] + radii[j][None]
                penetration = max(penetration, float((threshold - distance).max()))
                cross_contacts += int(np.sum(distance < threshold + 0.001))
                flat_a, flat_b = seg.copy(), segments[j].copy()
                flat_a[:, :, 2], flat_b[:, :, 2] = 0, 0
                projected += int(np.sum(_segment_distances(flat_a, flat_b) < 1e-6))
                # Geometric angular coverage around the other's centroid; not a link invariant.
                delta = seg[:, 0, :2] - segments[j][:, 0, :2].mean(0)
                wraps += float(np.sum(np.abs(np.diff(np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))))) / (2 * np.pi))
        table_z = self.record.data["generator_config"]["table_height_m"]
        endpoint_access = []
        for i, view in enumerate(self.views):
            for end, body in enumerate(view.plug_bodies):
                p = poses[body, :3]
                distances = []
                for j, seg in enumerate(segments):
                    if i != j:
                        point = np.array([[p, p]])
                        distances.append(float((_segment_distances(point, seg) - radii[j][None]).min()))
                endpoint_access.append(
                    {
                        "cable_id": self.record.data["wires"][i]["id"],
                        "end": end,
                        "clearance_m": min(distances) if distances else 1.0,
                        "accessible": not distances or min(distances) > 0.025,
                    }
                )
        # Contact geometry also catches plugs/fixtures/table intersections.
        # Measurements and checkpoint metadata must not advance matching or
        # reorder the solver's contact rows, including scenes with scissors.
        if getattr(self, "_diagnostic_model", None) is not self.asset.model:
            self._diagnostic_model = self.asset.model
            self._diagnostic_pipeline = newton.CollisionPipeline(self.asset.model, contact_matching="disabled")
            self._diagnostic_contacts = self._diagnostic_pipeline.contacts()
        self._diagnostic_pipeline.collide(self.asset.state, self._diagnostic_contacts)
        contacts = self._diagnostic_contacts
        n = int(contacts.rigid_contact_count.numpy()[0])
        if n > contacts.rigid_contact_shape0.shape[0]:
            raise RuntimeError("Diagnostic contact buffer overflow; penetration cannot be measured.")
        if n:
            shape_body = self.asset.model.shape_body.numpy()
            s0, s1 = contacts.rigid_contact_shape0.numpy()[:n], contacts.rigid_contact_shape1.numpy()[:n]
            p0, p1 = contacts.rigid_contact_point0.numpy()[:n], contacts.rigid_contact_point1.numpy()[:n]
            # Contact points are in body frames (world for static shapes).
            for shapes, points in ((s0, p0), (s1, p1)):
                bodies = shape_body[shapes]
                dynamic = bodies >= 0
                points[dynamic] = poses[bodies[dynamic], :3] + rotate(poses[bodies[dynamic], 3:], points[dynamic])
            normal = contacts.rigid_contact_normal.numpy()[:n]
            # Newton normals point from shape0 toward shape1.
            gaps = np.sum((p1 - p0) * normal, axis=1)
            contact_penetration = max(0.0, float((-gaps).max()))
            penetration = max(penetration, contact_penetration)
        else:
            contact_penetration = 0.0
        active = np.concatenate([v.rod_bodies + v.plug_bodies for v in self.views])
        order = self._crossing_orders()
        residual_shapes = []
        if self._residual_initial:
            plastic = self.asset.state.vbd.cosserat_plastic.numpy()
            for index, initial in self._residual_initial.items():
                view = self.views[index]
                change = plastic[initial["joints"]] - initial["plastic"]
                dual = initial["dual"]
                residual_shapes.append(
                    {
                        "cable_id": self.record.data["wires"][index]["id"],
                        **view._initial_residual_shape["diagnostics"],
                        "maximum_added_plastic_angle_rad": float(np.linalg.norm(change, axis=1).max()),
                        "rms_plastic_curvature_change_per_m": float(
                            np.sqrt(np.mean(np.sum((change / dual[:, None]) ** 2, axis=1)))
                        ),
                        "changed_joint_fraction": float(np.mean(np.linalg.norm(change, axis=1) > 1e-6)),
                    }
                )
        return {
            "finite": bool(
                np.isfinite(poses).all()
                and np.isfinite(velocities).all()
                and all(
                    np.isfinite(getattr(self.asset.state.vbd, f"cosserat_{field}").numpy()).all()
                    for field in _HISTORY_FIELDS
                )
            ),
            "wire_count": len(self.views),
            "contact_count": n,
            "cross_wire_near_contacts": cross_contacts,
            "projected_crossings": projected,
            "angular_coverage_turns": wraps,
            "crossing_order_pairs": order,
            "mixed_order_pairs": sum(pair["mixed"] for pair in order),
            "pile_extent_m": np.ptp(poses[active, :3], axis=0).tolist(),
            "endpoint_accessibility": endpoint_access,
            "max_penetration_m": penetration,
            "contact_penetration_m": contact_penetration,
            "max_speed_m_s": float(np.linalg.norm(velocities[active, :3], axis=1).max()),
            "max_angular_speed_rad_s": float(np.linalg.norm(velocities[active, 3:], axis=1).max()),
            "minimum_body_height_above_table_m": float(poses[active, 2].min() - table_z),
            "maximum_body_height_above_table_m": float(poses[active, 2].max() - table_z),
            **({"residual_shapes": residual_shapes} if residual_shapes else {}),
        }

    def save_state(self, directory, name):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {"body_q": self.asset.state.body_q.numpy(), "body_qd": self.asset.state.body_qd.numpy()}
        for field in _HISTORY_FIELDS:
            arrays[f"cosserat_{field}"] = getattr(self.asset.state.vbd, f"cosserat_{field}").numpy()
        if self.robots is not None and hasattr(self.asset.solver, "joint_angle_prev"):
            arrays["rigid_joint_angle_prev"] = self.asset.solver.joint_angle_prev.numpy()
            arrays["rigid_body_q_prev"] = self.asset.solver.body_q_prev.numpy()
            arrays["rigid_pose_rebaseline_mask"] = self.asset.solver._rigid_pose_rebaseline_mask.numpy()
            for field in _RIGID_JOINT_WARM_FIELDS:
                arrays["rigid_" + field] = getattr(self.asset.solver, field).numpy()
        native = self.asset.solver._cosserat_native
        if native is not None:
            arrays.update(native.snapshot_contact_history())
        np.savez_compressed(directory / f"{name}.npz", **arrays)
        (directory / f"{name}.json").write_text(
            json.dumps(
                {
                    "time_s": self.time,
                    "episode_fingerprint": self.record.fingerprint,
                    "physics_fingerprint": self.record.physics_fingerprint,
                    "initialization_status": self.record.data["validation"]["status"],
                    **({"rigid_solver_history_version": 1} if self.robots is not None else {}),
                    **(
                        {
                            "routing_dynamics_version": _ROUTING_DYNAMICS_VERSION,
                            "routing_rest": self.record.data["validation"].get("routing_rest", {}),
                        }
                        if self.record.data["scene"] == "routing"
                        else {}
                    ),
                    "robots": self.robots.snapshot() if self.robots else None,
                    "fragments": [self.fragments(i) for i in range(len(self.views))],
                    "events": self.events,
                    "result": self.monitor.result,
                    "diagnostics": self.diagnostics(),
                },
                indent=2,
            )
            + "\n"
        )


class TaskMonitor:
    """Check material connectivity, ordered passages, retention and collection."""

    def __init__(self, record):
        self.record, self.hold, self.failures = record, 0.0, []
        self.cut_count = 0
        self.result = {"success": False, "failure": False, "failures": [], "removed_fraction": 0.0}

    def cut_violations(self, cable_id, material_s, length):
        """Return task-rule violations for one prospective cut, without mutation."""
        task = self.record.data["task"]
        violations = []
        if cable_id not in task["target_ids"]:
            violations.append("non_target_cut")
        if self.record.data["scene"] == "removal":
            if self.cut_count + 1 > task["cut_budget"]:
                violations.append("cut_budget_exceeded")
            fraction = material_s / length
            if not any(lo <= fraction <= hi for lo, hi in task["allowed_cut_intervals_fraction"]):
                violations.append("cut_outside_allowed_region")
        else:
            violations.append("routing_material_cut")
        return violations

    def cut(self, event, length):
        self.failures.extend(self.cut_violations(event["cable_id"], event["material_s_m"], length))
        self.cut_count += 1

    def update(self, runtime, dt):
        task = self.record.data["task"]
        if self.record.data["scene"] == "removal":
            lower, upper = np.asarray(task["collection_bounds_m"])
            tolerance = task.get("collection_tolerance_m", 0)
            lower, upper = lower - tolerance, upper + tolerance
            total, collected = 0.0, 0.0
            details = []
            for i, wire in enumerate(self.record.data["wires"]):
                if wire["id"] not in task["target_ids"]:
                    continue
                segments = runtime.cell_segments(i)
                cells = runtime.controllers[i].topology.cells
                fragments = runtime.fragments(i)
                exempt = set()
                for fragment in fragments:
                    fixed_ends = {
                        c["end"]
                        for c in task.get("constraints", [])
                        if c.get("type") == "fixed_endpoint" and c["cable_id"] == wire["id"]
                    }
                    if set(fragment["plug_ends"]) & fixed_ends and fragment["interval_m"][1] - fragment["interval_m"][
                        0
                    ] <= task.get("allowed_fixed_remnant_m", 0):
                        exempt.update(fragment["body_ids"])
                in_region = []
                for seg, cell in zip(segments, cells, strict=True):
                    # Whole cross-section/length must fit; center alone is insufficient.
                    good = bool(np.all(seg.min(0) - cell.radius >= lower) and np.all(seg.max(0) + cell.radius <= upper))
                    if cell.body not in exempt:
                        total += cell.length
                        collected += cell.length if good else 0
                    in_region.append(good or cell.body in exempt)
                for fragment in fragments:
                    indices = [k for k, c in enumerate(cells) if c.body in fragment["body_ids"]]
                    if all(body in exempt for body in fragment["body_ids"]):
                        details.append(
                            {"fragment_id": fragment["fragment_id"], "collected": True, "allowed_fixed_remnant": True}
                        )
                        continue
                    plugs_good = True
                    for end in fragment["plug_ends"]:
                        view = runtime.views[i]
                        spec = view.specs[end]
                        p = runtime.asset.state.body_q.numpy()[view.plug_bodies[end]]
                        for shape in spec["collision"]:
                            from cable_sim._connector_shapes import proxy_samples  # noqa: PLC0415

                            samples, radii = proxy_samples(shape)
                            world = p[:3] + rotate(p[3:], samples)
                            plugs_good &= bool(
                                np.all(world - radii[:, None] >= lower) and np.all(world + radii[:, None] <= upper)
                            )
                    details.append(
                        {
                            "fragment_id": fragment["fragment_id"],
                            "collected": all(in_region[k] for k in indices) and plugs_good,
                        }
                    )
            removed = collected / max(total, 1e-20)
            satisfied = removed >= task["required_removed_fraction"] - 1e-9 and all(d["collected"] for d in details)
            details = {"fragments": details, "removed_fraction": removed}
        else:
            i = next(i for i, w in enumerate(self.record.data["wires"]) if w["id"] == task["target_ids"][0])
            top = runtime.controllers[i].topology
            segments = runtime.cell_segments(i)
            points = segments.reshape(-1, 3)
            coordinates = np.asarray([[c.lo, c.hi] for c in top.cells]).reshape(-1)
            visits, previous = [], -1.0
            for constraint in task["constraints"]:
                pose = np.asarray(constraint["pose_m_xyzw"])
                local = rotate(inverse(pose[3:]), points - pose[:3])
                if constraint["kind"] == "passage":
                    center, axis = np.asarray(constraint["center_local_m"]), constraint["axis"]
                    candidates = []
                    jacket = runtime.views[i].config.data["cable"]["radius_m"]
                    local_segments = local.reshape(-1, 2, 3)
                    crossings = []
                    for sign in (-1, 1):
                        plane = center[axis] + sign * constraint["half_span_m"]
                        side = []
                        for cell, seg in zip(top.cells, local_segments, strict=True):
                            delta = seg[1, axis] - seg[0, axis]
                            if abs(delta) < 1e-10:
                                continue
                            alpha = (plane - seg[0, axis]) / delta
                            if not 0 <= alpha <= 1:
                                continue
                            p = seg[0] + alpha * (seg[1] - seg[0])
                            radial = np.linalg.norm(np.delete(p - center, axis))
                            if radial + jacket < constraint["channel_radius_m"]:
                                side.append(cell.lo + alpha * cell.length)
                        crossings.append(side)
                    for sa in crossings[0]:
                        for sb in crossings[1]:
                            lo, hi = sorted((sa, sb))
                            if lo <= previous or hi - lo > 0.12:
                                continue
                            if any(lo < cut < hi for cut in top.cuts):
                                continue
                            between = (coordinates > lo) & (coordinates < hi)
                            radial = np.linalg.norm(np.delete(local[between] - center, axis, axis=1), axis=1)
                            if np.all(radial + jacket < constraint["channel_radius_m"]):
                                candidates.append((lo + hi) / 2)
                    s = min(candidates) if candidates else None
                elif constraint["kind"] == "hover":
                    center = np.asarray(constraint["center_local_m"])
                    local_segments = local.reshape(-1, 2, 3)
                    start = local_segments[:, 0]
                    delta = local_segments[:, 1] - start
                    alpha = np.clip(
                        np.sum((center - start) * delta, axis=1) / np.maximum(np.sum(delta * delta, axis=1), 1e-20),
                        0,
                        1,
                    )
                    distance = np.linalg.norm(start + alpha[:, None] * delta - center, axis=1)
                    material = np.array([cell.lo + a * cell.length for cell, a in zip(top.cells, alpha, strict=True)])
                    candidates = material[(distance <= constraint["tolerance_m"]) & (material > previous)]
                    s = float(candidates.min()) if len(candidates) else None
                else:
                    radial = np.linalg.norm(local[:, :2], axis=1)
                    radial_bounds = constraint.get("radial_bounds_m")
                    radial_valid = (
                        (np.abs(radial - constraint["radius_m"]) < 0.008)
                        if radial_bounds is None
                        else ((radial >= radial_bounds[0]) & (radial <= radial_bounds[1]))
                    )
                    mask = (
                        radial_valid & (np.abs(local[:, 2] - constraint["height_m"]) < 0.012) & (coordinates > previous)
                    )
                    s = None
                    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                    for lo, hi in boundaries.reshape(-1, 2):
                        if hi - lo < 3:
                            continue
                        angles = np.unwrap(np.arctan2(local[lo:hi, 1], local[lo:hi, 0]))
                        sweep = angles[-1] - angles[0]
                        midpoint_error = abs(
                            np.arctan2(
                                np.sin((angles[0] + angles[-1]) / 2 - constraint.get("arc_midpoint_rad", 0)),
                                np.cos((angles[0] + angles[-1]) / 2 - constraint.get("arc_midpoint_rad", 0)),
                            )
                        )
                        side_valid = (
                            "arc_midpoint_rad" not in constraint
                            or midpoint_error <= constraint["arc_midpoint_tolerance_rad"]
                        )
                        if side_valid and sweep * constraint["direction"] >= constraint["minimum_sweep_rad"]:
                            s = float(coordinates[lo:hi].mean())
                            break
                visits.append({"fixture_id": constraint["fixture_id"], "passed": s is not None, "material_s_m": s})
                if s is None:
                    break
                previous = s
            center, radius = task["goal_region_m"]
            start_center, start_radius = task["start_region_m"]
            reached = np.linalg.norm(segments[-1, 1] - center) <= radius
            started = np.linalg.norm(segments[0, 0] - start_center) <= start_radius
            speed = np.linalg.norm(runtime.asset.state.body_qd.numpy()[runtime.views[i].rod_bodies, :3], axis=1).max()
            satisfied = (
                len(visits) == len(task["constraints"])
                and all(v["passed"] for v in visits)
                and reached
                and started
                and len(top.fragments) == 1
                and speed <= task["hold_max_speed_m_s"]
            )
            details = {"fixture_visits": visits, "goal_reached": bool(reached), "start_retained": bool(started)}
        self.hold = self.hold + dt if satisfied and not self.failures else 0.0
        self.result = {
            "success": self.hold >= task["hold_seconds"],
            "failure": bool(self.failures),
            "failures": sorted(set(self.failures)),
            "cut_count": self.cut_count,
            "hold_seconds": self.hold,
            **details,
        }
