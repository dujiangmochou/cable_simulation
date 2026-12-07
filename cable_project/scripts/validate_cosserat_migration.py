# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run directional loading/unloading using only Newton's public forward API."""

import argparse
import json

import numpy as np
import warp as wp

import newton
from cable_sim.solvers import SolverVBD


def run(device: str, *, twist_plasticity: bool) -> dict:
    """Record three independent bending/twisting load histories in radians."""
    histories = {}
    for axis, label in enumerate(("bend1", "bend2", "twist")):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverVBD.register_custom_attributes(builder)
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=True)
        joint = builder.add_joint_rod(
            -1,
            body,
            custom_attributes={
                "vbd:cosserat_enabled": True,
                "vbd:cosserat_linear_stiffness": wp.vec3(1000.0, 400.0, 600.0),
                "vbd:cosserat_angular_stiffness": wp.vec3(3.0, 7.0, 2.0),
                "vbd:cosserat_yield_angles": wp.vec3(0.1, 0.25, 0.15 if twist_plasticity else 0.0),
                "vbd:cosserat_hardening": wp.vec3(0.3, 0.1, 0.4),
            },
        )
        builder.add_articulation([joint])
        builder.color()
        model = builder.finalize(device=device)
        solver = SolverVBD(model, iterations=8, rigid_compliant_alm=True)
        state, out = model.state(), model.state()
        rows = []
        for angle in (0.0, 0.15, 0.35, 0.5, 0.45, 0.2, 0.0, -0.35):
            q = wp.quat_from_axis_angle(wp.vec3(np.eye(3)[axis]), angle)
            state.body_q.assign([wp.transform(wp.vec3(0), q)])
            state.body_qd.zero_()
            solver.step(state, out, None, None, 1.0 / 240.0)
            state, out = out, state
            plastic = float(solver.rod_plastic_strain.numpy()[joint, axis])
            rows.append({"angle": angle, "plastic_angle": plastic, "elastic_angle": angle - plastic})
        histories[label] = rows
    if not twist_plasticity:
        assert all(row["plastic_angle"] == 0.0 for row in histories["twist"])
    assert histories["bend1"][3]["plastic_angle"] > histories["bend2"][3]["plastic_angle"] > 0
    return {"device": device, "twist_plasticity": twist_plasticity, "histories": histories}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--twist-plasticity", action="store_true", help="Enable optional torsional yield.")
    args = parser.parse_args()
    print(json.dumps(run(args.device, twist_plasticity=args.twist_plasticity), indent=2))
