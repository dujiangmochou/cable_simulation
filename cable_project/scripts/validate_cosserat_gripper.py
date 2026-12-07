# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Close two moving fingers around a cable, lift it through friction, then release.

Public Newton/Warp APIs only. Save the actual trajectory and commanded targets;
the contact guard can truncate commands. No attachment constraint holds the cable.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


@wp.kernel
def targets_at(trajectory: wp.array2d[wp.transform], step: int, result: wp.array[wp.transform]):
    i = wp.tid()
    result[i] = trajectory[step, i]


@wp.kernel
def objective(poses: wp.array[wp.transform], stride: int, worlds: int, result: wp.array[float]):
    i = wp.tid()
    wp.atomic_add(result, 0, wp.transform_get_translation(poses[i * stride])[2] / float(worlds))


@wp.kernel
def pair_gaps(
    poses: wp.array[wp.transform], scales: wp.array[wp.vec3], pairs: wp.array[wp.vec2i], gaps: wp.array[float]
):
    i = wp.tid()
    a, b = pairs[i][0], pairs[i][1]
    a0 = wp.transform_point(poses[a], wp.vec3(0.0, 0.0, -scales[a][1]))
    a1 = wp.transform_point(poses[a], wp.vec3(0.0, 0.0, scales[a][1]))
    b0 = wp.transform_point(poses[b], wp.vec3(0.0, 0.0, -scales[b][1]))
    b1 = wp.transform_point(poses[b], wp.vec3(0.0, 0.0, scales[b][1]))
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, 1.0e-12)
    gaps[i] = wp.length(wp.lerp(a0, a1, st[0]) - wp.lerp(b0, b1, st[1])) - scales[a][0] - scales[b][0]


def build(args):
    builder = newton.ModelBuilder(gravity=(0, 0, -args.gravity))
    SolverVBD.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0, ke=100, kd=0.03, mu=0.6, gap=0.004)
    rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)
    joints = []
    for i in range(args.segments):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.03 * i, 0, 0.08), rotation),
            mass=0.01,
            inertia=wp.diag(wp.vec3(1e-6, 1e-6, 2e-7)),
        )
        builder.add_shape_capsule(body, radius=0.008, half_height=0.015, cfg=cfg)
        if i:
            joints.append(
                builder.add_joint_rod(
                    i - 1,
                    body,
                    parent_xform=wp.transform(wp.vec3(0, 0, 0.015)),
                    child_xform=wp.transform(wp.vec3(0, 0, -0.015)),
                    stretch_stiffness=2000,
                    shear_stiffness=500,
                    bend_stiffness=0.003,
                    twist_stiffness=0.002,
                    custom_attributes={"vbd:cosserat_enabled": True},
                )
            )
    builder.add_articulation(joints)
    for sign in (-1, 1):
        finger = builder.add_link(xform=wp.transform(wp.vec3(0, sign * 0.026, 0.08)), is_kinematic=True)
        builder.add_shape_capsule(finger, radius=0.008, half_height=0.025, cfg=cfg)
    if args.worlds > 1:
        template = builder
        builder = newton.ModelBuilder(gravity=(0, 0, -args.gravity))
        for _ in range(args.worlds):
            builder.add_world(template)
    builder.color()
    model = builder.finalize(device=args.device, requires_grad=True)
    solver = SolverVBD(
        model,
        iterations=args.iterations,
        cosserat_self_contact=True,
        cosserat_static_friction=args.static_friction,
        cosserat_friction_smoothing=getattr(args, "friction_smoothing", 0.05),
        rigid_compliant_alm=True,
        friction_epsilon=0.005,
    )
    initial = model.state()
    targets = np.tile(initial.body_q.numpy(), (40 + args.hold_steps, 1, 1))
    for step in range(targets.shape[0]):
        close = min((step + 1) / 8, 1)
        lift = np.clip((step + 1 - 8) / 16, 0, 1)
        release = np.clip((step + 1 - 24 - args.hold_steps) / 6, 0, 1)
        half_opening = 0.026 - 0.008 * close + 0.018 * release
        for world in range(args.worlds):
            for side, sign in enumerate((-1, 1)):
                finger = world * (args.segments + 2) + args.segments + side
                targets[step, finger, 1] = sign * half_opening
                targets[step, finger, 2] = 0.08 + 0.018 * lift
    return model, solver, initial, wp.array(targets, dtype=wp.transform, device=args.device, requires_grad=True)


def evaluate(args, model, solver, initial, targets, *, checkpoint=False, backward=True):
    tape = wp.Tape()
    states = [initial]
    if checkpoint:
        final = model.state()
        solver.rollout(
            initial,
            final,
            steps=targets.shape[0],
            dt=args.dt,
            checkpoint_interval=8,
            kinematic_targets=targets,
            tape=tape if backward else None,
        )
    else:
        states += [model.state() for _ in range(targets.shape[0])]
        inputs = [wp.empty_like(initial.body_q, requires_grad=True) for _ in range(targets.shape[0])]
        with tape:
            for step, target in enumerate(inputs):
                wp.launch(targets_at, model.body_count, inputs=[targets, step], outputs=[target], device=model.device)
                solver.step(states[step], states[step + 1], None, None, args.dt, kinematic_targets=target)
        final = states[-1]
    gradient = None
    if backward:
        loss = wp.zeros(1, device=model.device, requires_grad=True)
        with tape:
            wp.launch(
                objective,
                args.worlds,
                inputs=[final.body_q, args.segments + 2, args.worlds],
                outputs=[loss],
                device=model.device,
            )
        tape.backward(loss)
        gradient = targets.grad.numpy().copy()
        tape.zero()
    return final.body_q.numpy(), gradient, np.array([state.body_q.numpy() for state in states])


def check_gradients(args, model, solver, initial, targets, gradient):
    """Check physical lift and opening controls with two finite-difference scales."""
    base = targets.numpy().copy()
    frame = np.arange(base.shape[0]) + 1
    lift = np.clip((frame - 8) / 16, 0, 1)
    opening = np.minimum(frame / 8, 1) * (1 - np.clip((frame - 24 - args.hold_steps) / 6, 0, 1))
    stride = args.segments + 2
    results = []
    try:
        for name, profile in (("lift", lift), ("opening", opening)):
            direction = np.zeros_like(base)
            for world in range(args.worlds):
                for side, sign in enumerate((-1, 1)):
                    finger = world * stride + args.segments + side
                    direction[:, finger, 2 if name == "lift" else 1] = profile * (1 if name == "lift" else sign)
            ad = float(np.sum(gradient.astype(np.float64) * direction))
            for epsilon in (1e-5, 3e-6):
                values = []
                for sign in (1, -1):
                    targets.assign(base + sign * epsilon * direction)
                    final, _, _ = evaluate(args, model, solver, initial, targets, checkpoint=True, backward=False)
                    values.append(float(np.mean(final[::stride, 2], dtype=np.float64)))
                fd = (values[0] - values[1]) / (2 * epsilon)
                error = abs(ad - fd)
                passed = error <= max(0.003, 0.04 * max(abs(ad), abs(fd)))
                results.append(
                    {
                        "control": name,
                        "epsilon_m": epsilon,
                        "ad": ad,
                        "fd": fd,
                        "absolute_error": error,
                        "passed": passed,
                    }
                )
    finally:
        targets.assign(base)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--segments", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--dt", type=float, default=0.006)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--static-friction", action="store_true")
    parser.add_argument("--friction-smoothing", type=float, default=0.05)
    parser.add_argument("--check-gradients", action="store_true")
    parser.add_argument("--hold-steps", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("cosserat_gripper.json"))
    args = parser.parse_args()
    if args.segments < 2 or args.worlds < 1 or args.iterations < 1 or args.dt <= 0 or args.hold_steps < 0:
        parser.error("Require at least two segments, positive worlds/iterations/dt and nonnegative hold steps.")
    model, solver, initial, targets = build(args)
    full, gradient, trajectory = evaluate(args, model, solver, initial, targets)
    replay, replay_gradient, _ = evaluate(args, model, solver, initial, targets, checkpoint=True)
    np.testing.assert_allclose(full, replay, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(gradient, replay_gradient, atol=2e-6, rtol=5e-4)
    if not np.all(np.isfinite(gradient)) or np.linalg.norm(gradient) <= 1e-6:
        raise AssertionError("Missing or invalid tool trajectory gradients.")
    gradient_checks = check_gradients(args, model, solver, initial, targets, gradient) if args.check_gradients else []
    model.shape_material_mu.zero_()
    _, _, frictionless = evaluate(args, model, solver, initial, targets, backward=False)
    stride = args.segments + 2
    lift = float(np.mean(trajectory[24, ::stride, 2] - trajectory[8, ::stride, 2]))
    frictionless_lift = float(np.mean(frictionless[24, ::stride, 2] - frictionless[8, ::stride, 2]))
    drop = float(np.mean(trajectory[30 + args.hold_steps, ::stride, 2] - trajectory[-1, ::stride, 2]))
    hold_drift = float(np.mean(trajectory[24 + args.hold_steps, ::stride, 2] - trajectory[24, ::stride, 2]))
    late_hold_drift = float(
        np.mean(trajectory[24 + args.hold_steps, ::stride, 2] - trajectory[24 + args.hold_steps // 2, ::stride, 2])
    )
    grip_displacement = trajectory[8:25, ::stride, :3] - trajectory[8:9, ::stride, :3]
    tool_displacement = trajectory[8:25, args.segments :: stride, :3] - trajectory[8:9, args.segments :: stride, :3]
    grip_error = float(np.linalg.norm(grip_displacement - tool_displacement, axis=-1).max())
    if lift <= 0.005 or lift <= frictionless_lift + 0.003 or drop <= 0:
        raise AssertionError(f"Grasp/lift/release failed: lift={lift}, frictionless={frictionless_lift}, drop={drop}")
    if grip_error > 0.002:
        raise AssertionError(f"The grasp slipped or overshot during the lift: {grip_error} m.")
    excluded = set(model.shape_collision_filter_pairs)
    pairs = [
        (w * stride + i, w * stride + j)
        for w in range(args.worlds)
        for i in range(stride)
        for j in range(i + 1, stride)
        if (w * stride + i, w * stride + j) not in excluded
    ]
    pair_array = wp.array(pairs, dtype=wp.vec2i, device=model.device)
    gaps = wp.empty(len(pairs), device=model.device)
    q = wp.empty_like(initial.body_q)
    minimum_gap = float("inf")
    for poses in trajectory:
        q.assign(poses)
        wp.launch(pair_gaps, gaps.size, inputs=[q, model.shape_scale, pair_array], outputs=[gaps], device=model.device)
        minimum_gap = min(minimum_gap, float(gaps.numpy().min()))
    if minimum_gap <= 0:
        raise AssertionError("Intersecting cable/finger surfaces.")
    fingers = np.array([w * stride + args.segments + side for w in range(args.worlds) for side in range(2)])
    target_error = float(np.linalg.norm(trajectory[1:, fingers, :3] - targets.numpy()[:, fingers, :3], axis=-1).max())
    report = {
        "device": args.device,
        "worlds": args.worlds,
        "segments": args.segments,
        "steps": targets.shape[0],
        "dt": args.dt,
        "gravity_m_s2": args.gravity,
        "static_friction": args.static_friction,
        "friction_smoothing": args.friction_smoothing,
        "directional_gradient_checks": gradient_checks,
        "hold_steps": args.hold_steps,
        "hold_vertical_drift_m": hold_drift,
        "last_half_hold_vertical_drift_m": late_hold_drift,
        "grasp_lift_m": lift,
        "frictionless_lift_m": frictionless_lift,
        "release_drop_m": drop,
        "maximum_grasp_tracking_error_m": grip_error,
        "minimum_gap_m": minimum_gap,
        "maximum_target_position_error_m": target_error,
        "trajectory_gradient_norm": float(np.linalg.norm(gradient)),
        "checkpoint_gradient_max_difference": float(np.max(np.abs(gradient - replay_gradient))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        args.output.with_suffix(".npz"),
        poses=trajectory,
        targets=targets.numpy(),
        frictionless_poses=frictionless,
        trajectory_gradients=gradient,
        shape_scale=model.shape_scale.numpy(),
    )
    print(json.dumps(report, indent=2))
    if any(not check["passed"] for check in gradient_checks):
        raise AssertionError("Trajectory gradients disagree with finite differences; see the saved report.")


if __name__ == "__main__":
    main()
