# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validate dynamic Featherstone/VBD bending and save its measured trajectory.

uv run --no-sync python scripts/validate_dual_franka_bending.py \
    --device cuda:0 --output ../runs/bend_dynamic.json
"""

import json
from pathlib import Path

import numpy as np
import warp as wp

from cable_sim.examples.cable.example_dual_franka_rope_bending import Example
from newton.viewer import ViewerNull


def main():
    parser = Example.create_parser()
    parser.set_defaults(viewer="null", output=Path("runs/bend_dynamic.json"))
    args = parser.parse_args()
    with wp.ScopedDevice(args.device or wp.get_device()):
        example = Example(ViewerNull(), args)
        poses = [example.state_0.body_q.numpy()]
        times = [0.0]
        joints = [example.robot_state.joint_q.numpy()]
        forces = [example.wrenches.numpy()[example.fingers, :3]]
        failure = None
        passed = False
        try:
            for frame in range(args.num_frames):
                previous = set(example.snapshots)
                example.step()
                poses.append(example.state_0.body_q.numpy())
                times.append(example.sim_time)
                joints.append(example.robot_state.joint_q.numpy())
                forces.append(example.wrenches.numpy()[example.fingers, :3])
                if set(example.snapshots) != previous:
                    print(json.dumps({"frame": frame + 1, **example.metrics()}), flush=True)
            example.test_final()
            passed = True
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        finally:
            report = {
                **example.metrics(),
                "device": str(wp.get_device()),
                "passed": passed,
                "failure": failure if passed or failure is not None else "Validation did not finish.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(
                args.output.with_suffix(".npz"),
                poses=np.asarray(poses),
                times=np.asarray(times),
                joint_q=np.asarray(joints),
                finger_forces=np.asarray(forces),
                cable_begin=example.cable_begin,
                segment_length=example.segment_length,
                radius=example.cable_radius,
                **{name: data["body_q"] for name, data in example.snapshots.items()},
            )
        print(json.dumps({"passed": report["passed"], "output": str(args.output)}), flush=True)
        if failure is not None:
            raise SystemExit(failure)


if __name__ == "__main__":
    main()
