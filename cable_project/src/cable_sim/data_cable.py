# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental data-cable assets using the existing Cosserat/VBD model.

All dimensions are in SI units. Connector geometry and effective material
parameters in the bundled configurations are illustrative, not calibrated.
The public types in this module are experimental and may change.
"""

import copy
import json
from functools import cache
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim._connector_precision import refine_spec
from cable_sim._connector_resistance import SocketResistance
from cable_sim._connector_shapes import CONNECTOR_TYPES
from cable_sim._connector_shapes import add_proxy as add_collision_proxy
from cable_sim._data_cable_geometry import inverse, multiply, normals, rotate, slerp
from cable_sim._residual_shape import validate_template
from cable_sim._rigid_coloring import separate_contact_color_domains
from cable_sim._scissor_contact import ScissorCollisionPipeline
from cable_sim.solvers import SolverVBD

__all__ = ["CableAsset", "CableAssetConfig", "CableSurface"]


@cache
def _cpu_graphs_available():
    """Older Warp builds support capture only on CUDA; retain their eager path."""
    device = wp.get_device("cpu")
    try:
        with wp.ScopedCapture(device=device):
            pass
    except (RuntimeError, ValueError, NotImplementedError):
        return False
    return True


def _positive(value, name, *, zero=False):
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")


def _vector(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} requires {size} finite values.")
    return a


def _damping_times(cable):
    value = cable["damping_time_s"]
    axes = ("stretch", "shear", "bend", "twist")
    if isinstance(value, dict):
        if set(value) != set(axes):
            raise ValueError("damping_time_s requires stretch, shear, bend and twist [s].")
        values = np.array([value[axis] for axis in axes], dtype=float)
    else:
        if np.ndim(value) != 0:
            raise ValueError("damping_time_s must be a scalar or a section-keyed object [s].")
        values = np.full(4, value, dtype=float)
    for time in values:
        _positive(time, "damping_time_s", zero=True)
    return values


class CableAssetConfig:
    """Experimental JSON asset configuration, with paths relative to its file."""

    def __init__(self, data: dict, *, directory: str | Path = "."):
        self.data = copy.deepcopy(data)
        self.directory = Path(directory).resolve()
        if isinstance(self.data["connector_library"], str):
            library_path = self.directory / self.data["connector_library"]
            self.data["connector_library"] = json.loads(library_path.read_text())["connectors"]
        self.data["connector_library"] = {
            name: refine_spec(spec) for name, spec in self.data["connector_library"].items()
        }
        self.validate()

    @classmethod
    def load(cls, path: str | Path | None = None):
        """Read a JSON configuration; default to the bundled USB-C asset."""
        if path is None:
            path = Path(__file__).parent / "configs/cable_templates/usb_cc_60w_pvc_1m_white.json"
        path = Path(path)
        return cls(json.loads(path.read_text()), directory=path.parent)

    def connector(self, index: int) -> dict:
        """Resolve a library plug with per-end overrides, preserving the input."""
        end = self.data["ends"][index]
        spec = copy.deepcopy(self.data["connector_library"][end["type"]])
        spec.update(copy.deepcopy(end))
        return refine_spec(spec)

    def validate(self):
        """Reject nonphysical masses, dimensions and inconsistent discretization."""
        data = self.data
        if data["schema_version"] != 1 or len(data["ends"]) != 2:
            raise ValueError("Require schema_version=1 and exactly two cable ends.")
        c = data["cable"]
        for key in ("length_m", "radius_m", "linear_density_kg_m"):
            _positive(c[key], key)
        if not isinstance(c["segments"], int) or c["segments"] < 4:
            raise ValueError("Require at least four integer rod segments.")
        if c["length_m"] / c["segments"] <= 2 * max(c["radius_m"], c["strain_relief"]["radius_m"]):
            raise ValueError("Rod segment length must exceed the largest cable diameter.")
        for key in ("stretch_N", "shear_N", "bend_Nm2", "twist_Nm2"):
            _positive(c["section_rigidities"][key], key, zero=True)
        for key in ("shear_axes_N", "bend_axes_Nm2"):
            if key in c["section_rigidities"]:
                for value in _vector(c["section_rigidities"][key], 2, key):
                    _positive(value, key, zero=True)
        plasticity = c.get("plasticity", {})
        validate_template(c)
        if plasticity.get("mode", "off") not in ("off", "bend", "bend-twist"):
            raise ValueError("plasticity.mode must be off, bend or bend-twist.")
        for key in ("yield_curvature_per_m", "hardening", "initial_plastic_curvature_per_m"):
            if key in plasticity:
                values = _vector(plasticity[key], 3, key)
                if key != "initial_plastic_curvature_per_m" and np.any(values < 0):
                    raise ValueError(f"plasticity.{key} must be nonnegative.")
        profile = plasticity.get("initial_plastic_curvature_profile")
        if profile is not None:
            if not isinstance(profile, dict):
                raise ValueError("Plastic curvature profile must be an object with s_fraction and curvature_per_m.")
            s = np.asarray(profile.get("s_fraction", []), dtype=float)
            curvature = np.asarray(profile.get("curvature_per_m", []), dtype=float)
            if (
                s.ndim != 1
                or len(s) < 2
                or curvature.shape != (len(s), 3)
                or not np.isfinite(s).all()
                or not np.isfinite(curvature).all()
                or s[0] != 0
                or s[-1] != 1
                or np.any(np.diff(s) <= 0)
            ):
                raise ValueError(
                    "Plastic curvature profile requires increasing s_fraction from 0 to 1 and finite Kx3 curvature_per_m."
                )
            if plasticity.get("mode", "off") == "off" and np.any(curvature):
                raise ValueError("Initial plastic history requires an enabled plasticity model.")
            if plasticity.get("mode") == "bend" and np.any(curvature[:, 2]):
                raise ValueError("Initial plastic twist requires bend-twist mode.")
        _damping_times(c)
        friction = c.get("internal_friction", {})
        if not isinstance(friction, dict):
            raise ValueError("internal_friction must be an object of curvature parameters [1/m].")
        for key in ("curvature_envelope_per_m", "transition_curvature_per_m"):
            _positive(friction.get(key, 0), f"internal_friction.{key}", zero=True)
        if (friction.get("curvature_envelope_per_m", 0) > 0) != (friction.get("transition_curvature_per_m", 0) > 0):
            raise ValueError("Internal friction requires both positive curvature parameters, or both zero.")
        relief = c["strain_relief"]
        for key in ("length_m", "radius_m", "stiffness_scale"):
            _positive(relief[key], f"strain_relief.{key}")
        if relief["length_m"] >= c["length_m"] / 2:
            raise ValueError("Strain reliefs must leave a flexible middle section.")
        surface = c["surface"]
        if surface["finish"] not in ("rubber", "braided"):
            raise ValueError("Surface finish must be rubber or braided.")
        _positive(surface["repeat_length_m"], "repeat_length_m")
        _positive(surface["normal_strength"], "normal_strength", zero=True)
        for key in ("rings_per_segment", "sides"):
            if not isinstance(surface[key], int) or surface[key] < (3 if key == "sides" else 1):
                raise ValueError(f"Invalid surface {key}.")
        for mat in [surface, *(m for i in range(2) for m in self.connector(i)["materials"].values())]:
            color = _vector(mat["color"], 3, "material.color")
            if (
                np.any(color < 0)
                or np.any(color > 1)
                or not 0 <= mat["roughness"] <= 1
                or not 0 <= mat.get("metallic", 0) <= 1
                or not 0 <= mat.get("opacity", 1) <= 1
            ):
                raise ValueError("Material color, roughness and metallic must be in [0,1].")
        for i in range(2):
            plug = self.connector(i)
            if plug["type"] not in CONNECTOR_TYPES or plug["mode"] not in ("dynamic", "kinematic"):
                raise ValueError("Unsupported connector type or mode.")
            _positive(plug["mass_kg"], "connector.mass_kg")
            _vector(plug["com_m"], 3, "com_m")
            _vector(plug["mount"]["position_m"], 3, "mount.position_m")
            q = _vector(plug["mount"]["quaternion_xyzw"], 4, "mount.quaternion_xyzw")
            if abs(np.linalg.norm(q) - 1) > 1e-5:
                raise ValueError("Mount quaternion must be normalized (xyzw).")
            for key in ("housing", "metal"):
                if np.any(_vector(plug["dimensions_m"][key], 3, key) <= 0):
                    raise ValueError("Connector dimensions must be positive.")
            _positive(plug["dimensions_m"]["boot_radius"], "boot_radius")
            if plug["model"]["source"] not in ("parametric", "npz"):
                raise ValueError("Connector model source must be parametric or npz.")
            inertia = plug["inertia_kg_m2"]
            if inertia is not None:
                inertia = np.asarray(inertia)
                if inertia.shape != (3, 3) or not np.isfinite(inertia).all() or not np.allclose(inertia, inertia.T):
                    raise ValueError("Inertia must be a finite symmetric 3x3 tensor about COM.")
                eigenvalues = np.linalg.eigvalsh(inertia)
                if eigenvalues[0] <= 0 or eigenvalues[-1] > sum(eigenvalues[:2]) + 1e-12:
                    raise ValueError("Inertia must be positive definite and obey the triangle inequality.")
            if not plug["collision"]:
                raise ValueError("A connector requires collision proxies.")
            for shape in plug["collision"]:
                _vector(shape["center_m"], 3, "collision.center_m")
                if shape["shape"] == "box":
                    if np.any(_vector(shape["half_extents_m"], 3, "half_extents_m") <= 0):
                        raise ValueError("Collision half extents must be positive.")
                elif shape["shape"] in ("capsule", "cylinder"):
                    _positive(shape["radius_m"], "proxy radius")
                    _positive(shape["half_length_m"], "proxy half length", zero=True)
                elif shape["shape"] == "convex":
                    vertices = np.asarray(shape["vertices_m"], dtype=float)
                    faces = np.asarray(shape["triangles"])
                    if (
                        vertices.ndim != 2
                        or vertices.shape[1] != 3
                        or len(vertices) < 4
                        or not np.isfinite(vertices).all()
                    ):
                        raise ValueError("Convex proxies require finite 3D vertices.")
                    if (
                        faces.ndim != 2
                        or faces.shape[1] != 3
                        or not np.issubdtype(faces.dtype, np.integer)
                        or faces.min() < 0
                        or faces.max() >= len(vertices)
                    ):
                        raise ValueError("Convex proxy triangles must reference existing vertices.")
                else:
                    raise ValueError("Connector proxies support box, capsule, cylinder and convex.")
        sim = data["simulation"]
        for key in ("fps", "substeps", "iterations"):
            if not isinstance(sim[key], int) or sim[key] < 1:
                raise ValueError(f"simulation.{key} must be a positive integer.")
        for key in ("rigid_body_contact_buffer_size", "rigid_contact_max"):
            if key in sim and (not isinstance(sim[key], int) or isinstance(sim[key], bool) or sim[key] < 1):
                raise ValueError(f"simulation.{key} must be a positive integer.")
        for key in ("rigid_joint_linear_ke", "rigid_joint_angular_ke"):
            if key in sim:
                _positive(sim[key], key)
        for key in (
            "contact_stiffness_N_m",
            "contact_damping_Ns_m",
            "friction",
            "collision_gap_m",
            "linear_drag_per_s",
            "angular_drag_per_s",
        ):
            _positive(sim[key], key, zero=key != "contact_stiffness_N_m")
        if max(sim["linear_drag_per_s"], sim["angular_drag_per_s"]) / sim["fps"] / sim["substeps"] >= 1:
            raise ValueError("Explicit drag requires rate*dt < 1.")
        if sim.get("contact_matching", "disabled") not in ("disabled", "latest", "sticky"):
            raise ValueError("simulation.contact_matching must be disabled, latest or sticky.")
        if not isinstance(sim.get("contact_history", False), bool):
            raise ValueError("simulation.contact_history must be boolean.")
        retention = sim.get("contact_history_retention", 0.999)
        if not np.isfinite(retention) or not 0 <= retention <= 1:
            raise ValueError("simulation.contact_history_retention must lie in [0, 1].")


class CableAsset:
    """Experimental rod/plug model with two-way 6-DOF material attachments.

    Positions supplied to the constructor are rest centerline nodes [m]. Plug
    local +Z points into the cable. Mounts are specified in the plug origin
    frame; COM and inertia are independent of render and collision geometry.
    Optional ``material_frames`` specify unit xyzw material orientations per
    cell, with +Z along its reference tangent. ``fixtures`` append ordinary
    rigid scene objects through their ``build(builder, shape_config)`` method;
    they do not register cutting tools.
    """

    def __init__(
        self,
        config: CableAssetConfig,
        points: np.ndarray,
        *,
        modes=None,
        ground=True,
        cube=None,
        gravity=-9.81,
        device=None,
        tools=(),
        sockets=(),
        fixtures=(),
        material_frames=None,
        use_graph=False,
    ):
        config.validate()
        self.config = config
        self.use_graph = use_graph and (wp.get_device(device).is_cuda or _cpu_graphs_available())
        self.tools = tuple(tools)
        self.sockets = tuple(sockets)
        self.fixtures = tuple(fixtures)
        c, sim = config.data["cable"], config.data["simulation"]
        points = np.asarray(points, dtype=float)
        n = c["segments"]
        if points.shape != (n + 1, 3) or not np.isfinite(points).all():
            raise ValueError("points must contain segments+1 finite rest nodes [m].")
        self.lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.min(self.lengths) <= 1e-8 or abs(self.lengths.sum() - c["length_m"]) > c["length_m"] * 1e-5:
            raise ValueError("Rest nodes must have configured arclength and nonzero segment lengths.")
        self.rest_s = np.r_[0, np.cumsum(self.lengths)]
        self.specs = [config.connector(i) for i in range(2)]
        self.modes = modes if modes is not None else [p["mode"] for p in self.specs]
        if len(self.modes) != 2 or any(m not in ("dynamic", "kinematic") for m in self.modes):
            raise ValueError("Require two modes: dynamic or kinematic.")
        rod = newton.Rod(points, radius=c["radius_m"])
        rod.compute_frames()
        frames = np.asarray(rod.quaternions)
        if material_frames is not None:
            frames = np.asarray(material_frames, dtype=float)
            if frames.shape != (n, 4) or not np.isfinite(frames).all():
                raise ValueError("material_frames requires one finite xyzw quaternion per rod cell.")
            if not np.allclose(np.linalg.norm(frames, axis=1), 1, atol=1e-6):
                raise ValueError("material_frames must contain unit quaternions.")
            tangent = np.diff(points, axis=0) / self.lengths[:, None]
            if not np.allclose(rotate(frames, [0, 0, 1]), tangent, atol=1e-6):
                raise ValueError("Material +Z must follow each reference cell's tangent.")
        b = newton.ModelBuilder(gravity=wp.vec3(0, 0, gravity))
        SolverVBD.register_custom_attributes(b)
        b.rigid_gap = sim["collision_gap_m"]
        proxy = b.ShapeConfig(
            density=0,
            ke=sim["contact_stiffness_N_m"],
            kd=sim["contact_damping_Ns_m"],
            mu=sim["friction"],
            is_visible=False,
        )
        if ground:
            b.add_ground_plane(cfg=proxy)
        if cube is not None:
            lower, upper = np.asarray(cube[0]), np.asarray(cube[1])
            b.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3((lower + upper) / 2)),
                hx=float((upper[0] - lower[0]) / 2),
                hy=float((upper[1] - lower[1]) / 2),
                hz=float((upper[2] - lower[2]) / 2),
                cfg=proxy,
            )
        self.plug_bodies, self.plug_shapes = [], []
        for i, spec in enumerate(self.specs):
            qmount = np.asarray(spec["mount"]["quaternion_xyzw"])
            desired = frames[0] if i == 0 else multiply(frames[-1], np.array([0, 1.0, 0, 0]))
            q = multiply(desired, inverse(qmount))
            p = points[0 if i == 0 else -1] - rotate(q, spec["mount"]["position_m"])
            mass = spec["mass_kg"]
            inertia = spec["inertia_kg_m2"]
            if inertia is None:
                size = np.asarray(spec["dimensions_m"]["housing"])
                # Explicit approximation, independent of how many shapes are added.
                inertia = np.diag(mass / 12 * (np.sum(size * size) - size * size))
            body = b.add_link(
                xform=wp.transform(wp.vec3(p), wp.quat(q)),
                mass=mass,
                com=wp.vec3(spec["com_m"]),
                inertia=wp.mat33(np.asarray(inertia)),
                lock_inertia=True,
                is_kinematic=self.modes[i] == "kinematic",
                label=f"plug_{i}_{spec['type']}",
            )
            self.plug_bodies.append(body)
            shapes = []
            for item in spec["collision"]:
                shape = add_collision_proxy(b, body, item, proxy)
                shapes.append(shape)
            self.plug_shapes.append(shapes)
        self.rod_bodies, self.rod_shapes = [], []
        centers = (self.rest_s[:-1] + self.rest_s[1:]) / 2
        self.radii = np.maximum.reduce(
            (self.radius_at(centers), self.radius_at(self.rest_s[:-1]), self.radius_at(self.rest_s[1:]))
        )
        for i, h in enumerate(self.lengths):
            mass = c["linear_density_kg_m"] * h
            radius = self.radii[i]
            inertia = np.diag([mass * (3 * radius**2 + h**2) / 12] * 2 + [mass * radius**2 / 2])
            body = b.add_link(
                xform=wp.transform(wp.vec3((points[i] + points[i + 1]) / 2), wp.quat(frames[i])),
                mass=mass,
                inertia=wp.mat33(inertia),
                lock_inertia=True,
                label=f"cable_segment_{i}",
            )
            self.rod_bodies.append(body)
            # Flat ends avoid overlapping hemispheres when scissors create free faces.
            add_proxy = b.add_shape_cylinder if self.tools else b.add_shape_capsule
            self.rod_shapes.append(add_proxy(body, radius=float(radius), half_height=float(h / 2), cfg=proxy))
        self.endpoint_joints = []
        joints = []
        for i in range(n):
            parent = self.plug_bodies[0] if i == 0 else self.rod_bodies[i - 1]
            if i == 0:
                xp = self.mount_transform(0)
                dual_length = self.lengths[0] / 2
            else:
                xp = wp.transform(wp.vec3(0, 0, self.lengths[i - 1] / 2))
                dual_length = (self.lengths[i - 1] + self.lengths[i]) / 2
            joint = self._joint(
                b,
                parent,
                self.rod_bodies[i],
                xp,
                wp.transform(wp.vec3(0, 0, -self.lengths[i] / 2)),
                dual_length,
                self.rest_s[i],
            )
            joints.append(joint)
        self.endpoint_joints.append(joints[0])
        b.add_articulation(joints)
        # The second plug is a separate root. Its mount is an additional
        # material constraint, not a second parent in the articulation tree.
        joint = self._joint(
            b,
            self.plug_bodies[1],
            self.rod_bodies[-1],
            self.mount_transform(1, cable_frame=True),
            wp.transform(wp.vec3(0, 0, self.lengths[-1] / 2)),
            self.lengths[-1] / 2,
            c["length_m"],
        )
        self.endpoint_joints.append(joint)
        self.material_joints = [*joints, joint]
        self.excluded_mount_pairs = []
        # Exclude only capsules intersecting their own mounted rigid boot.
        # All other plug/cable and nonadjacent cable pairs retain collision.
        for end in range(2):
            reach = max(self.radii[0 if end == 0 else -1], self.specs[end]["dimensions_m"]["boot_radius"])
            for i in range(n):
                distance = self.rest_s[i] if end == 0 else c["length_m"] - self.rest_s[i + 1]
                if distance < reach:
                    for shape in self.plug_shapes[end]:
                        pair = (shape, self.rod_shapes[i])
                        b.add_shape_collision_filter_pair(*pair)
                        self.excluded_mount_pairs.append(pair)
        for tool in self.tools:
            tool.build(b, proxy)
        for socket in self.sockets:
            socket.build(b, proxy)
        for fixture in self.fixtures:
            fixture.build(b, proxy)
        self.builder = b
        self._build_runtime(device)

    def _build_runtime(self, device):
        """Recreate topology-dependent solver/contact buffers from reference data."""
        sim = self.config.data["simulation"]
        self.builder.color()
        if sim.get("contact_color_domains"):
            separate_contact_color_domains(self.builder, sim["contact_color_domains"])
        self.model = self.builder.finalize(device=device)
        self.initial_poses = self.model.body_q.numpy().copy()
        self.pipeline = (
            ScissorCollisionPipeline(self.model)
            if self.tools
            else newton.CollisionPipeline(
                self.model,
                contact_matching=sim.get("contact_matching", "disabled"),
                rigid_contact_max=sim.get("rigid_contact_max"),
            )
        )
        self.contacts = self.pipeline.contacts()
        self.solver = SolverVBD(
            self.model,
            iterations=sim["iterations"],
            rigid_compliant_alm=True,
            rigid_joint_linear_ke=sim.get("rigid_joint_linear_ke", 1.0e5),
            rigid_joint_angular_ke=sim.get("rigid_joint_angular_ke", 1.0e5),
            rigid_contact_history=sim.get("contact_history", False),
            rigid_avbd_gamma=sim.get("contact_history_retention", 0.999),
            rigid_body_contact_buffer_size=sim.get(
                "rigid_body_contact_buffer_size",
                2048 if self.sockets else max(256, 32 * max(len(spec["collision"]) for spec in self.specs)),
            ),
            cosserat_contact_mode="newton",
            cosserat_gradient_mode="off",
            cosserat_plasticity=self.config.data["cable"].get("plasticity", {}).get("mode", "off"),
            collision_pipeline=self.pipeline,
        )
        self.contacts = self.solver.contacts
        self.state = self.model.state()
        self.output = self.model.state()
        self._socket_external_forces = (
            wp.empty(self.model.body_count, dtype=wp.spatial_vector, device=self.model.device) if self.sockets else None
        )
        self._socket_resistance = [SocketResistance(s, self.model, self.plug_bodies, self.specs) for s in self.sockets]
        self.solver.reset(self.state, flags=0)
        self.solver.reset(self.output, flags=0)
        # The render skin hides all rigid shapes. Ray picking must still use
        # their collision geometry, including after a topology rebuild.
        self.model.bvh_build_shapes(self.state, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)
        self._step_graphs = {}
        self._graph_warmed = False
        self._graph_targets = wp.empty(self.model.body_count, dtype=wp.transform, device=self.model.device)

    def _joint(self, builder, parent, child, xp, xc, h, s):
        c = self.config.data["cable"]
        r = c["section_rigidities"]
        relief = c["strain_relief"]
        d = min(s, c["length_m"] - s)
        transition = np.clip(1 - d / relief["length_m"], 0, 1)
        scale = 1 + (relief["stiffness_scale"] - 1) * transition * transition * (3 - 2 * transition)
        k = [r["stretch_N"] / h, r["shear_N"] / h, r["bend_Nm2"] / h * scale, r["twist_Nm2"] / h * scale]
        damp = np.asarray(k) * _damping_times(c)
        friction = c.get("internal_friction", {})
        shear = np.asarray(r.get("shear_axes_N", [r["shear_N"]] * 2)) / h
        angular = np.r_[np.asarray(r.get("bend_axes_Nm2", [r["bend_Nm2"]] * 2)), r["twist_Nm2"]] / h * scale
        linear = np.r_[k[0], shear]
        times = _damping_times(c)
        plasticity = c.get("plasticity", {})
        return builder.add_joint_rod(
            parent,
            child,
            parent_xform=xp,
            child_xform=xc,
            stretch_stiffness=k[0],
            shear_stiffness=k[1],
            bend_stiffness=k[2],
            twist_stiffness=k[3],
            stretch_damping=damp[0],
            shear_damping=damp[1],
            bend_damping=damp[2],
            twist_damping=damp[3],
            custom_attributes={
                "vbd:cosserat_enabled": True,
                "vbd:cosserat_linear_stiffness": wp.vec3(linear),
                "vbd:cosserat_angular_stiffness": wp.vec3(angular),
                "vbd:cosserat_linear_damping": wp.vec3(linear * [times[0], times[1], times[1]]),
                "vbd:cosserat_angular_damping": wp.vec3(angular * [times[2], times[2], times[3]]),
                "vbd:cosserat_yield_angles": wp.vec3(
                    np.asarray(plasticity.get("yield_curvature_per_m", [0, 0, 0])) * h
                ),
                "vbd:cosserat_hardening": wp.vec3(plasticity.get("hardening", [0, 0, 0])),
                # The solver's angular Dahl parameters scale with the dual
                # length so friction moments do not depend on segmentation.
                "vbd:dahl_eps_max": friction.get("curvature_envelope_per_m", 0) * h,
                "vbd:dahl_tau": friction.get("transition_curvature_per_m", 0) * h,
            },
        )

    def mount_transform(self, end: int, *, cable_frame=False):
        """Return the mount-to-body transform, optionally oriented along cable +Z."""
        mount = self.specs[end]["mount"]
        q = np.asarray(mount["quaternion_xyzw"])
        if end == 1 and cable_frame:
            q = multiply(q, np.array([0, 1.0, 0, 0]))
        return wp.transform(wp.vec3(mount["position_m"]), wp.quat(q))

    def radius_at(self, arclength):
        """Return the tapered material radius at rest arclength positions [m]."""
        c = self.config.data["cable"]
        s = np.asarray(arclength)
        radius = np.full_like(s, c["radius_m"], dtype=float)
        for end in range(2):
            distance = s if end == 0 else c["length_m"] - s
            a = np.clip(1 - distance / c["strain_relief"]["length_m"], 0, 1)
            maximum = max(c["strain_relief"]["radius_m"], self.specs[end]["dimensions_m"]["boot_radius"])
            radius += (maximum - c["radius_m"]) * a * a * (3 - 2 * a)
        return radius

    def step(self, dt: float, *, targets=None):
        """Advance using body_f wrenches [N, N m] and optional kinematic poses.

        With experimental ``use_graph=True``, CPU/CUDA solves reuse captured
        launches. Call ``solver.check_cosserat_status()`` after each frame to
        consume deferred device checks. Topology rebuilds discard the graphs.
        Socket state machines add bounded axial forces during this solve;
        caller-owned ``body_f`` values are restored afterward.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")
        graph_step = self.use_graph and not self.model.device.is_capturing
        if graph_step and self._graph_warmed:
            if targets is not None:
                if (
                    targets.dtype != wp.transform
                    or targets.shape != (self.model.body_count,)
                    or targets.device != self.model.device
                    or not targets.is_contiguous
                    or targets.ptr == self.output.body_q.ptr
                ):
                    raise ValueError(
                        "targets must contain contiguous transforms on model.device, separate from output."
                    )
                wp.copy(self._graph_targets, targets)
            key = (self.state.body_q.ptr, dt, targets is not None, getattr(self.pipeline, "_configured", False))
            if key not in self._step_graphs:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self.solver.step(
                        self.state,
                        self.output,
                        None,
                        None,
                        dt,
                        kinematic_targets=self._graph_targets if targets is not None else None,
                    )
                self._step_graphs[key] = capture.graph
            self._apply_socket_resistance(dt)
            wp.capture_launch(self._step_graphs[key])
        else:
            self._apply_socket_resistance(dt)
            self.solver.step(self.state, self.output, None, None, dt, kinematic_targets=targets)
            self._graph_warmed = True
        if self.sockets:
            wp.copy(self.state.body_f, self._socket_external_forces)
        self.state, self.output = self.output, self.state

    def _apply_socket_resistance(self, dt):
        if self.sockets:
            wp.copy(self._socket_external_forces, self.state.body_f)
            for socket, runtime in zip(self.sockets, self._socket_resistance, strict=True):
                runtime.apply(socket, self.model, self.state, dt, self._socket_external_forces)


class CableSurface:
    """Experimental continuous Hermite sweep with fixed material UV coordinates.

    Centerline derivatives use material +Z. Cross-sections follow interpolated
    material quaternions, preserving twist and Cosserat shear. UVs depend only
    on rest arclength and cross-section angle, never deformed world length.
    """

    def __init__(self, asset: CableAsset):
        self.asset = asset
        c = asset.config.data["cable"]
        self.settings = c["surface"]
        self.s = np.linspace(0, c["length_m"], c["segments"] * self.settings["rings_per_segment"] + 1)
        self.angle = np.linspace(0, 2 * np.pi, self.settings["sides"] + 1)
        width = len(self.angle)
        self.uv = (
            np.stack(
                np.broadcast_arrays(
                    self.angle[None, :] / (2 * np.pi), self.s[:, None] / self.settings["repeat_length_m"]
                ),
                axis=-1,
            )
            .reshape(-1, 2)
            .astype(np.float32)
        )
        i = np.arange(len(self.s) - 1)[:, None] * width + np.arange(width - 1)
        self.triangles = (
            np.stack(
                (np.stack((i, i + 1, i + width), axis=-1), np.stack((i + 1, i + width + 1, i + width), axis=-1)),
                axis=-2,
            )
            .reshape(-1, 3)
            .astype(np.int32)
        )
        self.seam = (np.arange(len(self.s)) * width, np.arange(len(self.s)) * width + width - 1)
        self.radius = asset.radius_at(self.s)
        self.knots = np.r_[0, (asset.rest_s[:-1] + asset.rest_s[1:]) / 2, c["length_m"]]
        self.interval = np.clip(np.searchsorted(self.knots, self.s, side="right") - 1, 0, len(self.knots) - 2)
        self.fraction = ((self.s - self.knots[self.interval]) / np.diff(self.knots)[self.interval])[:, None]

    def update(self, poses: np.ndarray):
        """Return world vertices and smooth seam-correct normals [m, unitless]."""
        asset = self.asset
        knots_p, knots_q = [], []
        for end in range(2):
            body = poses[asset.plug_bodies[end]]
            mount = asset.specs[end]["mount"]
            p = body[:3] + rotate(body[3:], mount["position_m"])
            q = multiply(body[3:], mount["quaternion_xyzw"])
            if end:
                q = multiply(q, np.array([0, 1.0, 0, 0]))
            knots_p.append(p)
            knots_q.append(q)
        rod = poses[asset.rod_bodies]
        positions = np.vstack((knots_p[0], rod[:, :3], knots_p[1]))
        quaternions = np.vstack((knots_q[0], rod[:, 3:], knots_q[1]))
        i, t = self.interval, self.fraction
        a, b = positions[i], positions[i + 1]
        scale = np.linalg.norm(b - a, axis=1, keepdims=True)
        ma = rotate(quaternions[i], np.array([0.0, 0, 1])) * scale
        mb = rotate(quaternions[i + 1], np.array([0.0, 0, 1])) * scale
        center = (
            (2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * ma + (-2 * t**3 + 3 * t**2) * b + (t**3 - t**2) * mb
        )
        q = slerp(quaternions[i], quaternions[i + 1], t)
        cross = (
            self.radius[:, None, None]
            * np.stack((np.cos(self.angle), np.sin(self.angle), np.zeros_like(self.angle)), axis=-1)[None]
        )
        points = (center[:, None] + rotate(q[:, None], cross)).reshape(-1, 3)
        smooth = normals(points, self.triangles, seam=self.seam)
        self.centers, self.frames = center, q
        self.points, self.normals = points.astype(np.float32), smooth.astype(np.float32)
        return self.points, self.normals
