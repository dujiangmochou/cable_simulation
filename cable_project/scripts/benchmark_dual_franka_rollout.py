# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare eager and captured coupled rollouts with unchanged solver settings.

Warm the kernels before measuring. Report capture setup separately from cached
evaluations, compare final state and command adjoints, and repeat in a grasped
bending window. Window timings are not a complete-trajectory measurement.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim.examples.cable.example_dual_franka_rope_bending import Example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--bending-start", type=float, default=2.3)
    parser.add_argument("--output", type=Path, default=Path("dual_franka_performance.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.checkpoint_interval < 1 or not 1.8 < args.bending_start < 3.6:
        parser.error("Require positive steps/checkpoint interval and bending start in (1.8, 3.6) seconds.")
    with wp.ScopedDevice("cuda:0"):
        scene = Example(newton.viewer.ViewerNull(), Example.create_parser().parse_args(["--viewer", "null"]))
        report = {
            "gpu": wp.get_device().name,
            "dt_s": scene.sim_dt,
            "steps": args.steps,
            "checkpoint_interval": args.checkpoint_interval,
            "vbd_iterations": scene.solver.iterations,
            "coupling_iterations": scene.coupling.iterations,
            "measurements": [],
            "comparisons": [],
            "passed": False,
        }

        def save():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

        def measure(initial, start_time, graph, label, steps=args.steps):
            gc.collect()
            parameters = wp.array([1.0, 1.0], dtype=float, requires_grad=True)
            tape = wp.Tape()
            wp.synchronize_device()
            start = time.perf_counter()
            final, loss = scene.rollout(
                parameters,
                steps=steps,
                initial=initial,
                start_time=start_time,
                checkpoint_interval=args.checkpoint_interval,
                tape=tape,
                use_cuda_graph=graph,
            )
            wp.synchronize_device()
            middle = time.perf_counter()
            tape.backward(loss)
            wp.synchronize_device()
            end = time.perf_counter()
            values = [a.numpy().copy() for a in scene.coupling.arrays(*final)]
            gradient = parameters.grad.numpy().copy()
            row = {
                "label": label,
                "steps": steps,
                "start_time_s": start_time,
                "cuda_graph": graph,
                "forward_s": middle - start,
                "backward_replay_s": end - middle,
                "total_s": end - start,
                "loss": float(loss.numpy()[0]),
                "gradient": gradient.tolist(),
            }
            tape.zero()
            if not all(np.isfinite(a).all() for a in [*values, gradient]):
                raise AssertionError("Nonfinite benchmark state or command gradient.")
            report["measurements"].append(row)
            save()
            print(json.dumps(row), flush=True)
            return row, values, gradient

        def compare(reference, captured, label):
            row = {
                "label": label,
                "state_max_error": max(
                    float(np.max(np.abs(a - b))) for a, b in zip(reference[1], captured[1], strict=True)
                ),
                "gradient_max_error": float(np.max(np.abs(reference[2] - captured[2]))),
                "loss_error": abs(reference[0]["loss"] - captured[0]["loss"]),
                "speedup": reference[0]["total_s"] / captured[0]["total_s"],
            }
            report["comparisons"].append(row)
            save()
            for a, b in zip(reference[1], captured[1], strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(reference[2], captured[2], rtol=0.002, atol=1e-6)
            np.testing.assert_allclose(reference[0]["loss"], captured[0]["loss"], rtol=1e-10, atol=1e-12)
            save()
            print(json.dumps(row), flush=True)

        initial = scene.initial_state
        measure(initial, 0.0, False, "kernel_warmup", steps=min(8, args.steps))
        reference = measure(initial, 0.0, False, "initial_eager")
        measure(initial, 0.0, True, "initial_capture_setup")
        compare(reference, measure(initial, 0.0, True, "initial_cached"), "initial")
        wp.synchronize_device()
        start = time.perf_counter()
        grasped, _ = scene.rollout(
            wp.array([1.0, 1.0], dtype=float),
            steps=round(args.bending_start / scene.sim_dt),
            checkpoint_interval=args.checkpoint_interval,
        )
        wp.synchronize_device()
        report["prefix_forward_s"] = time.perf_counter() - start
        reference = measure(grasped, args.bending_start, False, "bending_eager")
        compare(reference, measure(grasped, args.bending_start, True, "bending_cached"), "bending")
        compare(reference, measure(grasped, args.bending_start, True, "bending_cached_repeat"), "bending_repeat")
        report["passed"] = True
        save()


if __name__ == "__main__":
    main()
