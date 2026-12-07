# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit a cable bending coefficient and compare unrolled/checkpointed adjoints.

Uses only Newton's public API. Timings include eager Python dispatch and buffer
allocation, exclude JIT warmup, and are not CUDA-graph performance claims.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


@wp.kernel
def pose_loss(poses: wp.array[wp.transform], target: wp.array[wp.transform], result: wp.array[float]):
    i = wp.tid()
    p = wp.transform_get_translation(poses[i]) - wp.transform_get_translation(target[i])
    q = wp.transform_get_rotation(poses[i])
    r = wp.transform_get_rotation(target[i])
    # Rotation matrices avoid quaternion-sign dependence.
    rotation = wp.quat_to_matrix(q) - wp.quat_to_matrix(r)
    wp.atomic_add(result, 0, wp.dot(p, p) + 0.1 * wp.ddot(rotation, rotation))


def build(args):
    builder = newton.ModelBuilder(gravity=(0, -0.2, 0))
    SolverVBD.register_custom_attributes(builder)
    joints = []
    for i in range(args.segments):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0, 0, 0.2 * (i + 0.5)), wp.quat_identity()),
            mass=0.2,
            inertia=wp.diag(wp.vec3(0.003, 0.004, 0.005)),
        )
        joint = builder.add_joint_rod(
            i - 1,
            body,
            parent_xform=wp.transform(wp.vec3(0, 0, 0.1 if i else 0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0, 0, -0.1), wp.quat_identity()),
            stretch_stiffness=80,
            shear_stiffness=30,
            bend_stiffness=4,
            twist_stiffness=1,
            custom_attributes={
                "vbd:cosserat_enabled": True,
                "vbd:cosserat_angular_stiffness": wp.vec3(4, 3, 1),
                "vbd:cosserat_yield_angles": wp.vec3(0.12, 0.2, 0) if args.plastic else wp.vec3(0),
                "vbd:cosserat_hardening": wp.vec3(0.2, 0.3, 0),
            },
        )
        joints.append(joint)
    builder.add_articulation(joints)
    if args.worlds > 1:
        scene = builder
        builder = newton.ModelBuilder(gravity=(0, -0.2, 0))
        for _ in range(args.worlds):
            builder.add_world(scene)
    builder.color()
    model = builder.finalize(device=args.device, requires_grad=True)
    solver = SolverVBD(model, iterations=args.iterations, rigid_compliant_alm=True)
    initial = model.state()
    poses = initial.body_q.numpy()
    for i in range(model.body_count):
        local_index = i % args.segments
        poses[i, 3:] = np.array(wp.normalize(wp.quat(0.12 + 0.025 * local_index, -0.06, 0.03, 1)))
    initial.body_q.assign(poses)
    return model, solver, initial


def evaluate(model, solver, initial, target, args, *, checkpointed, record=True):
    loss = wp.zeros(1, device=model.device, requires_grad=True)
    tape = wp.Tape()
    if checkpointed:
        final = model.state()
        solver.rollout(
            initial,
            final,
            steps=args.steps,
            dt=0.01,
            checkpoint_interval=args.checkpoint_interval,
            tape=tape if record else None,
        )
    else:
        states = [initial] + [model.state() for _ in range(args.steps)]
        # Match rollout's constant-force semantics.
        for state in states[1:]:
            state.body_f = initial.body_f
        if record:
            with tape:
                for i in range(args.steps):
                    solver.step(states[i], states[i + 1], None, None, 0.01)
        else:
            for i in range(args.steps):
                solver.step(states[i], states[i + 1], None, None, 0.01)
        final = states[-1]
    if record:
        with tape:
            wp.launch(pose_loss, model.body_count, inputs=[final.body_q, target], outputs=[loss], device=model.device)
        tape.backward(loss)
        gradient = model.vbd.cosserat_angular_stiffness.grad.numpy().copy()
        tape.zero()
    else:
        wp.launch(pose_loss, model.body_count, inputs=[final.body_q, target], outputs=[loss], device=model.device)
        gradient = None
    return float(loss.numpy()[0]), gradient


def run(args):
    if min(args.segments, args.steps, args.iterations, args.checkpoint_interval, args.epochs, args.worlds) < 1:
        raise ValueError("All counts must be positive.")
    model, solver, initial = build(args)
    reference = model.state()
    solver.rollout(initial, reference, steps=args.steps, dt=0.01)
    target = wp.clone(reference.body_q, requires_grad=False)
    model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(1.5, 3, 1))

    # Warm up both forward and reverse kernels before collecting timings.
    unrolled = evaluate(model, solver, initial, target, args, checkpointed=False)
    checkpointed = evaluate(model, solver, initial, target, args, checkpointed=True)
    np.testing.assert_allclose(checkpointed[0], unrolled[0], rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(checkpointed[1], unrolled[1], rtol=5e-4, atol=2e-5)
    measurements = []
    for mode in ("forward", "unrolled", "checkpointed"):
        gc.collect()
        reports = []
        wp.synchronize_device(model.device)
        with wp.ScopedMemoryTracker(mode, report_func=reports.append) as tracker:
            tracker.clear()
            started = time.perf_counter()
            value, _gradient = evaluate(
                model, solver, initial, target, args, checkpointed=mode != "unrolled", record=mode != "forward"
            )
            wp.synchronize_device(model.device)
            elapsed = time.perf_counter() - started
        measurements.append({"mode": mode, "seconds": elapsed, "loss": value, "allocation_report": "".join(reports)})

    stiffness = 1.5
    first_moment = second_moment = 0.0
    losses = []
    for epoch in range(args.epochs):
        model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(stiffness, 3, 1))
        value, gradient = evaluate(model, solver, initial, target, args, checkpointed=True)
        losses.append(value)
        derivative = float(np.sum(gradient[:, 0]))
        first_moment = 0.9 * first_moment + 0.1 * derivative
        second_moment = 0.999 * second_moment + 0.001 * derivative * derivative
        m = first_moment / (1 - 0.9 ** (epoch + 1))
        v = second_moment / (1 - 0.999 ** (epoch + 1))
        stiffness = max(0.05, stiffness - 0.1 * m / (np.sqrt(v) + 1e-8))
    model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(stiffness, 3, 1))
    final_loss, _ = evaluate(model, solver, initial, target, args, checkpointed=True)
    if not final_loss < losses[0]:
        raise AssertionError("Gradient optimization did not reduce the pose loss.")
    return {
        "device": str(model.device),
        "segments": args.segments,
        "worlds": args.worlds,
        "steps": args.steps,
        "iterations": args.iterations,
        "checkpoint_interval": args.checkpoint_interval,
        "plastic": args.plastic,
        "initial_loss": losses[0],
        "final_loss": final_loss,
        "target_stiffness": 4.0,
        "fitted_stiffness": stiffness,
        "gradient_max_difference": float(np.max(np.abs(unrolled[1] - checkpointed[1]))),
        "measurements": measurements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--plastic", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
