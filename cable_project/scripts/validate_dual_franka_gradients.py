# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit complete dual-Franka trajectories, including grasp and release.

Run from the checkout root. The default 2160 substeps cover all six seconds.
The scalar objective is time-averaged mean cable height above its initial pose.
Finite differences rerun the entire trajectory, including contact discovery.
"""

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from cable_sim.examples.cable.example_dual_franka_rope_bending import Example


def _forward_worker(settings, values):
    """Use separate Warp runtimes for independent CPU finite differences."""
    with wp.ScopedDevice(settings.device):
        args = Example.create_parser().parse_args(
            [
                "--viewer",
                "null",
                "--coupling-iterations",
                str(settings.coupling_iterations),
                "--sdf-smoothing",
                str(settings.sdf_smoothing),
            ]
        )
        example = Example(newton.viewer.ViewerNull(), args)
        while example.sim_time < settings.warm_time - 1e-8:
            example.step()
        initial = example.coupling.snapshot(example.robot_state, example.state_0)
        start = time.perf_counter()
        _, loss = example.rollout(
            wp.array(values, dtype=float),
            steps=settings.steps,
            initial=initial,
            start_time=example.sim_time,
            checkpoint_interval=settings.checkpoint_interval,
            use_cuda_graph=not settings.eager,
        )
        return float(loss.numpy()[0]), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=2160)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--coupling-iterations", type=int, default=4)
    parser.add_argument("--sdf-smoothing", type=float, default=0.0002)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.003, 0.001])
    parser.add_argument("--warm-time", type=float, default=0.0, help="Fixed warm start for a local audit only [s].")
    parser.add_argument("--compare-unrolled", action="store_true", help="Use only for short memory-sized windows.")
    parser.add_argument("--eager", action="store_true", help="Disable cached CUDA checkpoint graphs.")
    parser.add_argument("--verify-replay", action="store_true", help="Check every replayed checkpoint byte for byte.")
    parser.add_argument("--fd-workers", type=int, default=1, help="Independent CPU processes for finite differences.")
    parser.add_argument("--output", type=Path, default=Path("dual_franka_gradients.json"))
    args = parser.parse_args()
    if args.fd_workers < 1 or (args.fd_workers > 1 and args.device != "cpu"):
        parser.error("Multiple finite-difference workers require --device cpu.")
    if args.steps < 1 or args.checkpoint_interval < 1 or not 0 <= args.warm_time <= 6:
        parser.error("Require positive steps/checkpoint interval and warm time in [0, 6] seconds.")
    if not all(np.isfinite(e) and e > 0 for e in args.epsilons):
        parser.error("Finite-difference perturbations must be finite and positive.")
    with wp.ScopedDevice(args.device), ExitStack() as stack:
        scene_args = Example.create_parser().parse_args(
            [
                "--viewer",
                "null",
                "--coupling-iterations",
                str(args.coupling_iterations),
                "--sdf-smoothing",
                str(args.sdf_smoothing),
            ]
        )
        example = Example(newton.viewer.ViewerNull(), scene_args)
        while example.sim_time < args.warm_time - 1e-8:
            example.step()
        initial = example.coupling.snapshot(example.robot_state, example.state_0)
        complete_motion = args.warm_time == 0 and args.steps * example.sim_dt >= example.ends[-1]
        report = {
            "device": args.device,
            "steps": args.steps,
            "dt_s": example.sim_dt,
            "start_time_s": example.sim_time,
            "checkpoint_interval": args.checkpoint_interval,
            "coupling_iterations": args.coupling_iterations,
            "vbd_iterations": example.solver.iterations,
            "objective": "time_averaged_cable_lift_m",
            "sdf_smoothing_m": args.sdf_smoothing,
            "friction_anchor_memory": False,
            "execution": "cuda_graph" if wp.get_device().is_cuda and not args.eager else "eager",
            "backward_progress": [],
            "evaluations": [],
            "checks": [],
            "verify_replay": args.verify_replay,
            "replay_checked_segments": 0,
        }

        def save():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

        def progress(phase, step, carry):
            if carry is not None:
                if args.verify_replay:
                    report["replay_checked_segments"] += 1
                maxima = [float(np.max(np.abs(a.numpy()))) for a in carry]
                if not np.isfinite(maxima).all():
                    report["nonfinite_adjoint_step"] = step
                    save()
                    raise AssertionError(f"Non-finite state adjoint at step {step}; see report.")
                report["backward_progress"].append({"step": step, "max_state_adjoint": max(maxima)})
            if step % (32 * args.checkpoint_interval) == 0 or step == args.steps:
                print(f"{phase}: step {step}/{args.steps}", flush=True)
                save()

        def evaluate(values, *, backward=False, interval=args.checkpoint_interval):
            amplitudes = wp.array(values, dtype=float, requires_grad=backward)
            tape = wp.Tape() if backward else None
            start = time.perf_counter()
            final, loss = example.rollout(
                amplitudes,
                steps=args.steps,
                checkpoint_interval=interval,
                tape=tape,
                progress=progress if backward else None,
                initial=initial,
                start_time=example.sim_time,
                use_cuda_graph=not args.eager,
                verify_replay=args.verify_replay,
            )
            value = float(loss.numpy()[0])
            forward_s = time.perf_counter() - start
            gradient = None
            if complete_motion and value < 0.05:
                report["physical_motion_failed"] = {"mean_lift_m": value, "minimum_mean_lift_m": 0.05}
                save()
                raise AssertionError(
                    "The complete trajectory did not lift the cable; zero gradients after losing contact are not validation."
                )
            if backward:
                print(f"Forward done: {forward_s:.1f}s, loss={value:.9g}; backward begins", flush=True)
                tape.backward(loss)
                gradient = amplitudes.grad.numpy().copy()
                tape.zero()
            elapsed = time.perf_counter() - start
            finite = bool(np.isfinite(value) and (gradient is None or np.isfinite(gradient).all()))
            row = {
                "amplitudes": list(map(float, values)),
                "forward_s": forward_s,
                "total_s": elapsed,
                "loss": value if np.isfinite(value) else None,
                "backward": backward,
                "finite": finite,
                "checkpoint_interval": interval,
                "gradient": None if gradient is None else [float(g) if np.isfinite(g) else None for g in gradient],
            }
            report["evaluations"].append(row)
            print(json.dumps(row), flush=True)
            save()
            if not finite:
                raise AssertionError("Non-finite trajectory or adjoint; see saved report.")
            return value, gradient, final

        jobs = {}
        executor = None
        if args.fd_workers > 1:
            executor = stack.enter_context(
                concurrent.futures.ProcessPoolExecutor(
                    max_workers=args.fd_workers, mp_context=multiprocessing.get_context("spawn")
                )
            )
            for i in range(2):
                for epsilon in args.epsilons:
                    for sign in (1, -1):
                        values = np.ones(2)
                        values[i] += sign * epsilon
                        jobs[i, epsilon, sign] = executor.submit(_forward_worker, args, values)

        value, gradient, final = evaluate([1.0, 1.0], backward=True)
        if args.compare_unrolled:
            full_value, full_gradient, full_final = evaluate([1.0, 1.0], backward=True, interval=None)
            report["replay_loss_error"] = abs(value - full_value)
            report["replay_gradient_max_error"] = float(np.max(np.abs(gradient - full_gradient)))
            report["replay_state_max_error"] = max(
                float(np.max(np.abs(a.numpy() - b.numpy())))
                for a, b in zip(example.coupling.arrays(*final), example.coupling.arrays(*full_final), strict=True)
            )
            np.testing.assert_allclose(gradient, full_gradient, rtol=0.002, atol=1e-6)
        for i, name in enumerate(("lift", "bend")):
            for epsilon in args.epsilons:
                plus, minus = np.ones(2), np.ones(2)
                plus[i] += epsilon
                minus[i] -= epsilon
                if executor is None:
                    fd = (evaluate(plus)[0] - evaluate(minus)[0]) / (2 * epsilon)
                else:
                    values = []
                    for sign, parameters in ((1, plus), (-1, minus)):
                        result, elapsed = jobs[i, epsilon, sign].result()
                        values.append(result)
                        report["evaluations"].append(
                            {"amplitudes": parameters.tolist(), "loss": result, "forward_s": elapsed, "backward": False}
                        )
                    fd = (values[0] - values[1]) / (2 * epsilon)
                ad = float(gradient[i])
                check = {
                    "parameter": name,
                    "epsilon": epsilon,
                    "ad": ad,
                    "fd": fd,
                    "absolute_error": abs(ad - fd),
                    "relative_error": abs(ad - fd) / max(abs(fd), 1e-8),
                    "passed": (not complete_motion or abs(ad) > 1e-7) and abs(ad - fd) <= max(2e-4, 0.05 * abs(fd)),
                }
                report["checks"].append(check)
                print(json.dumps(check), flush=True)
                save()
        report["passed"] = all(c["passed"] for c in report["checks"])
        save()
        if not report["passed"]:
            raise AssertionError("Trajectory gradient differences exceed tolerance; see saved report.")


if __name__ == "__main__":
    main()
