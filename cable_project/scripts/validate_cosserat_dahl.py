# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Export cyclic Cosserat responses with elasticity, plasticity and Dahl friction."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


def run_curve(args, angles, axis, *, dahl, plastic, dt):
    """Prescribe one joint's angle and record its complete material moment."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=True)
    joint = builder.add_joint_rod(
        -1,
        body,
        stretch_stiffness=100.0,
        shear_stiffness=100.0,
        bend_stiffness=2.0,
        twist_stiffness=4.0,
        custom_attributes={
            "vbd:cosserat_enabled": True,
            "vbd:cosserat_angular_stiffness": wp.vec3(2.0, 3.0, 4.0),
            "vbd:cosserat_yield_angles": wp.vec3(args.yield_angle) if plastic else wp.vec3(0.0),
            "vbd:dahl_eps_max": args.eps_max if dahl else 0.0,
            "vbd:dahl_tau": args.tau,
        },
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=args.device)
    solver = SolverVBD(model, iterations=2, rigid_compliant_alm=True, cosserat_gradient_mode="full")
    state, output = model.state(), model.state()
    target = wp.empty_like(state.body_q)
    records = []
    stiffness = (2.0, 3.0, 4.0)[axis]
    for angle in angles:
        q = wp.quat_from_axis_angle(wp.vec3(np.eye(3)[axis]), float(angle))
        target.assign(np.asarray([wp.transform(wp.vec3(0.0), q)], dtype=np.float32))
        solver.step(state, output, None, None, dt, kinematic_targets=target)
        stress = float(output.vbd.cosserat_dahl_stress.numpy()[0, axis])
        reference = float(output.vbd.cosserat_plastic.numpy()[0, axis])
        records.append((float(angle), stiffness * (float(angle) - reference) + stress, stress, reference))
        state, output = output, state
    return np.asarray(records)


def main():
    """Save curve arrays, numerical checks and an optional standalone figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/cosserat_dahl"))
    parser.add_argument("--amplitude", type=float, default=0.4)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--eps-max", type=float, default=0.08)
    parser.add_argument("--tau", type=float, default=0.06)
    parser.add_argument("--yield-angle", type=float, default=0.15)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--plot", action="store_true", help="Export PNG/PDF curves using installed matplotlib.")
    args = parser.parse_args()
    if args.samples < 3 or not all(
        np.isfinite(v) and v > 0 for v in (args.amplitude, args.eps_max, args.tau, args.yield_angle, args.dt)
    ):
        parser.error("Use samples >= 3 and finite positive material/loading parameters.")
    if args.amplitude >= np.pi:
        parser.error("Use an amplitude smaller than pi to stay within a local bending chart.")
    wp.init()
    args.output.mkdir(parents=True, exist_ok=True)
    angles = np.r_[
        np.linspace(0, args.amplitude, args.samples),
        np.linspace(args.amplitude, -args.amplitude, 2 * args.samples - 1)[1:],
        np.linspace(-args.amplitude, args.amplitude, 2 * args.samples - 1)[1:],
    ]
    begin = time.perf_counter()
    curves, metrics = {}, {}
    variants = {
        "elastic": (False, False),
        "plastic": (False, True),
        "dahl": (True, False),
        "plastic_dahl": (True, True),
    }
    for axis, axis_name in enumerate(("bend1", "bend2", "twist")):
        for name, (dahl, plastic) in variants.items():
            curve = run_curve(args, angles, axis, dahl=dahl, plastic=plastic, dt=args.dt)
            key = f"{axis_name}_{name}"
            curves[key] = curve
            with (args.output / f"{key}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("angle_rad", "moment_Nm", "dahl_moment_Nm", "plastic_reference_rad"))
                writer.writerows(curve)
            start = args.samples - 1
            work = float(np.sum(0.5 * (curve[start:-1, 2] + curve[start + 1 :, 2]) * np.diff(angles[start:])))
            metrics[key] = {"max_dahl_moment_Nm": float(np.max(np.abs(curve[:, 2]))), "dahl_cycle_work_J": work}
    slow = run_curve(args, angles, 0, dahl=True, plastic=False, dt=5 * args.dt)
    rate_difference = float(np.max(np.abs(slow - curves["bend1_dahl"])))
    passed = rate_difference < 1e-6
    for axis, axis_name in enumerate(("bend1", "bend2", "twist")):
        result = metrics[f"{axis_name}_dahl"]
        passed &= result["dahl_cycle_work_J"] > 0
        passed &= result["max_dahl_moment_Nm"] <= (2, 3, 4)[axis] * args.eps_max + 1e-6
    report = {
        "device": args.device,
        "parameters": {key: value for key, value in vars(args).items() if key not in ("output", "plot")},
        "scope": "Prescribed single-joint cycles; moments evaluated after committing the plastic reference, without external contact or viscous damping.",
        "columns": ["angle_rad", "moment_Nm", "dahl_moment_Nm", "plastic_reference_rad"],
        "metrics": metrics,
        "rate_invariance_max_difference": rate_difference,
        "wall_time_s": time.perf_counter() - begin,
        "passed": bool(passed),
    }
    np.savez(args.output / "curves.npz", **curves)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for plot, axis_name in zip(axes, ("bend1", "bend2", "twist"), strict=True):
            for name in variants:
                curve = curves[f"{axis_name}_{name}"]
                plot.plot(curve[:, 0], curve[:, 1], label=name.replace("_", " + "))
            plot.set(title=axis_name, xlabel="Joint angle [rad]", ylabel="Material moment [N m]")
            plot.grid(alpha=0.2)
        axes[-1].legend(fontsize=8)
        figure.savefig(args.output / "hysteresis.png", dpi=180)
        figure.savefig(args.output / "hysteresis.pdf")
        plt.close(figure)
    print(
        json.dumps(
            {"passed": bool(passed), "output": str(args.output), "rate_invariance_max_difference": rate_difference}
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
