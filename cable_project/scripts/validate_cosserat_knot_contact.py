# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pull and release an open trefoil with differentiable capsule self-contact.

Uses public Newton/Warp APIs. This checks a short contact-rich rollout, not an
automatic knot-tying or untying planner. The cable's material rest shape is straight.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


def build(args):
    t = np.linspace(0.25, 2 * np.pi - 0.25, 4097)
    curve = np.column_stack(
        [0.06 * (2 + np.cos(3 * t)) * np.cos(2 * t), 0.06 * (2 + np.cos(3 * t)) * np.sin(2 * t), 0.02 * np.sin(3 * t)]
    )
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    nodes = np.column_stack(
        [np.interp(np.linspace(0, arc[-1], args.segments + 1), arc, curve[:, axis]) for axis in range(3)]
    )
    edges = np.diff(nodes, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    centers = 0.5 * (nodes[:-1] + nodes[1:])
    rotations = [wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.normalize(wp.vec3(edge))) for edge in edges]
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0.0, ke=300.0, kd=0.05, mu=args.friction, gap=0.006)
    joints = []
    z = 0.0
    for i, length in enumerate(lengths):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0, 0, z + length / 2)), mass=0.01, inertia=wp.diag(wp.vec3(1e-5, 1e-5, 2e-6))
        )
        builder.add_shape_capsule(body, radius=0.014, half_height=float(length / 2), cfg=cfg)
        if i:
            joints.append(
                builder.add_joint_rod(
                    i - 1,
                    i,
                    parent_xform=wp.transform(wp.vec3(0, 0, lengths[i - 1] / 2)),
                    child_xform=wp.transform(wp.vec3(0, 0, -length / 2)),
                    stretch_stiffness=2000,
                    shear_stiffness=500,
                    bend_stiffness=0.002,
                    twist_stiffness=0.001,
                    custom_attributes={
                        "vbd:cosserat_enabled": True,
                        "vbd:cosserat_angular_stiffness": wp.vec3(0.002, 0.003, 0.001),
                        "vbd:cosserat_yield_angles": wp.vec3(0.3, 0.4, 0) if args.plastic else wp.vec3(0),
                        "vbd:cosserat_hardening": wp.vec3(0.1, 0.15, 0),
                    },
                )
            )
        z += length
    builder.add_articulation(joints)
    if args.environment == "plane":
        builder.add_shape_plane(plane=(0.0, 0.0, 1.0, 0.045), width=0, length=0, cfg=cfg)
    elif args.environment == "mesh":
        mesh = newton.Mesh.create_box(0.25, 0.25, 0.04, duplicate_vertices=False)
        mesh.build_sdf(device=args.device, max_resolution=32, texture_format="float32")
        builder.add_shape_mesh(
            -1,
            xform=wp.transform(wp.vec3(0, 0, -0.085)),
            mesh=mesh,
            cfg=cfg,
        )
    if args.worlds > 1:
        template = builder
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for _ in range(args.worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=args.device, requires_grad=True)
    solver = SolverVBD(
        model, iterations=args.iterations, cosserat_self_contact=True, rigid_compliant_alm=True, friction_epsilon=0.005
    )
    initial = model.state()
    initial.body_q.assign(
        np.tile(
            np.array([wp.transform(wp.vec3(c), q) for c, q in zip(centers, rotations, strict=True)], dtype=np.float32),
            (args.worlds, 1),
        )
    )
    forces = np.zeros((args.steps, args.segments, 6), dtype=np.float32)
    direction = centers[-1] - centers[0]
    direction /= np.linalg.norm(direction)
    forces[: args.steps // 2, 0, :3] = -args.force * direction
    forces[: args.steps // 2, -1, :3] = args.force * direction
    return (
        model,
        solver,
        initial,
        wp.array(np.tile(forces, (1, args.worlds, 1)), dtype=wp.spatial_vector, device=args.device, requires_grad=True),
    )


@wp.kernel
def loss_kernel(poses: wp.array[wp.transform], segments: int, loss: wp.array[float]):
    world = wp.tid()
    begin = world * segments
    d = wp.transform_get_translation(poses[begin]) - wp.transform_get_translation(poses[begin + segments - 1])
    wp.atomic_add(loss, 0, wp.dot(d, d) / float(poses.shape[0] // segments))


@wp.kernel
def forces_at(forces: wp.array2d[wp.spatial_vector], step: int, output: wp.array[wp.spatial_vector]):
    i = wp.tid()
    output[i] = forces[step, i]


@wp.kernel
def gap_kernel(
    poses: wp.array[wp.transform], scale: wp.array[wp.vec3], pairs: wp.array[wp.vec2i], gaps: wp.array[float]
):
    k = wp.tid()
    i, j = pairs[k][0], pairs[k][1]
    a0 = wp.transform_point(poses[i], wp.vec3(0, 0, -scale[i][1]))
    a1 = wp.transform_point(poses[i], wp.vec3(0, 0, scale[i][1]))
    b0 = wp.transform_point(poses[j], wp.vec3(0, 0, -scale[j][1]))
    b1 = wp.transform_point(poses[j], wp.vec3(0, 0, scale[j][1]))
    gaps[k] = wp.closest_point_edge_edge(a0, a1, b0, b1, 1e-12)[2] - scale[i][0] - scale[j][0]


def minimum_gap(model, poses):
    excluded = model.shape_collision_filter_pairs
    shapes = np.flatnonzero(model.shape_body.numpy() >= 0)
    worlds = model.body_world.numpy()
    pairs_host = []
    for world in np.unique(worlds):
        bodies = np.flatnonzero(worlds == world)
        pairs_host.extend(
            (i, j)
            for offset, i in enumerate(bodies)
            for j in bodies[offset + 1 :]
            if (shapes[i], shapes[j]) not in excluded
        )
    pairs = wp.array(
        pairs_host,
        dtype=wp.vec2i,
        device=model.device,
    )
    gaps = wp.empty(pairs.size, dtype=float, device=model.device)
    q = wp.array(poses, dtype=wp.transform, device=model.device)
    scales = wp.array(model.shape_scale.numpy()[shapes], dtype=wp.vec3, device=model.device)
    wp.launch(gap_kernel, pairs.size, inputs=[q, scales, pairs], outputs=[gaps], device=model.device)
    return float(gaps.numpy().min())


def evaluate(args, model, solver, initial, forces, *, checkpoint):
    tape = wp.Tape()
    loss = wp.zeros(1, device=model.device, requires_grad=True)
    if checkpoint:
        final = model.state()
        solver.rollout(
            initial,
            final,
            steps=args.steps,
            dt=args.dt,
            checkpoint_interval=args.checkpoint_interval,
            body_forces=forces,
            tape=tape,
        )
    else:
        states = [initial] + [model.state() for _ in range(args.steps)]
        with tape:
            for step in range(args.steps):
                current, following = states[step], states[step + 1]
                wp.launch(
                    forces_at, model.body_count, inputs=[forces, step], outputs=[current.body_f], device=model.device
                )
                solver.step(current, following, None, None, args.dt)
        final = states[-1]
    with tape:
        wp.launch(loss_kernel, args.worlds, inputs=[final.body_q, args.segments], outputs=[loss], device=model.device)
    tape.backward(loss)
    result = (
        float(loss.numpy()[0]),
        forces.grad.numpy().copy(),
        model.shape_material_mu.grad.numpy().copy(),
        final.body_q.numpy().copy(),
    )
    tape.zero()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--environment", choices=("none", "plane", "mesh"), default="none")
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=4)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--force", type=float, default=0.1)
    parser.add_argument("--friction", type=float, default=0.4)
    parser.add_argument("--plastic", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("cosserat_knot_contact.json"))
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("--worlds must be positive")
    model, solver, initial, forces = build(args)
    first_gap = minimum_gap(model, initial.body_q.numpy())
    if first_gap <= 0:
        raise ValueError("This discretization starts with intersecting capsules; change the knot resolution or radius.")
    evaluate(args, model, solver, initial, forces, checkpoint=False)
    evaluate(args, model, solver, initial, forces, checkpoint=True)
    timings = {}
    results = []
    for checkpoint in (False, True):
        start = time.perf_counter()
        result = evaluate(args, model, solver, initial, forces, checkpoint=checkpoint)
        timings["checkpoint_forward_backward_ms" if checkpoint else "unrolled_forward_backward_ms"] = 1000 * (
            time.perf_counter() - start
        )
        results.append(result)
    full, segmented = results
    np.testing.assert_allclose(full[1], segmented[1], rtol=5e-4, atol=1e-6)
    np.testing.assert_allclose(full[2], segmented[2], rtol=5e-4, atol=1e-6)
    trajectory = [initial.body_q.numpy().copy()]
    gaps = [first_gap]
    current = initial
    for step in range(args.steps):
        wp.launch(forces_at, model.body_count, inputs=[forces, step], outputs=[current.body_f], device=model.device)
        following = model.state()
        solver.step(current, following, None, None, args.dt)
        trajectory.append(following.body_q.numpy())
        gaps.append(minimum_gap(model, trajectory[-1]))
        current = following
    if min(gaps) <= 0 or not np.all(np.isfinite(full[1])):
        raise AssertionError("Invalid contact trajectory or control gradient.")
    if np.linalg.norm(full[2]) <= 0:
        raise AssertionError("The scene did not exercise differentiable friction.")
    environment_gradient = float(np.linalg.norm(full[2][model.shape_body.numpy() < 0]))
    if args.environment != "none" and environment_gradient <= 0:
        raise AssertionError("The scene did not exercise differentiable environment friction.")
    trajectory_array = np.array(trajectory)
    q = trajectory_array[:, :, 3:]
    axes = np.stack(
        [
            2 * (q[:, :, 0] * q[:, :, 2] + q[:, :, 3] * q[:, :, 1]),
            2 * (q[:, :, 1] * q[:, :, 2] - q[:, :, 3] * q[:, :, 0]),
            1 - 2 * (q[:, :, 0] ** 2 + q[:, :, 1] ** 2),
        ],
        axis=2,
    )
    capsule_scales = model.shape_scale.numpy()[model.shape_body.numpy() >= 0]
    half_edges = axes * capsule_scales[None, :, 1:2]
    starts = trajectory_array[:, :, :3] - half_edges
    ends = trajectory_array[:, :, :3] + half_edges
    starts_by_world = starts.reshape(-1, args.worlds, args.segments, 3)
    ends_by_world = ends.reshape(-1, args.worlds, args.segments, 3)
    maximum_joint_gap = float(np.linalg.norm(ends_by_world[:, :, :-1] - starts_by_world[:, :, 1:], axis=3).max())
    if maximum_joint_gap >= 0.028:
        raise AssertionError("Joint extension opened a hole in the capsule chain.")
    report = {
        "device": args.device,
        "worlds": args.worlds,
        "environment": args.environment,
        "segments": args.segments,
        "steps": args.steps,
        "dt": args.dt,
        "plastic": args.plastic,
        "initial_gap_m": first_gap,
        "minimum_step_gap_m": min(gaps),
        "loss": full[0],
        "maximum_plastic_measure_rad": float(current.vbd.cosserat_measure.numpy().max()),
        "maximum_joint_anchor_gap_m": maximum_joint_gap,
        "force_gradient_norm": float(np.linalg.norm(full[1])),
        "friction_gradient_norm": float(np.linalg.norm(full[2])),
        "environment_friction_gradient_norm": environment_gradient,
        "checkpoint_gradient_max_difference": float(np.max(np.abs(full[1] - segmented[1]))),
        **timings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        args.output.with_suffix(".npz"),
        poses=np.array(trajectory),
        gaps=np.array(gaps),
        shape_scale=capsule_scales,
        force_gradients=full[1],
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
