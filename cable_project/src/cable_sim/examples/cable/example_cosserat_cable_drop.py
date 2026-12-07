# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drop a vertical Cosserat cable onto a plane with forward contact and damping.

The lower capsule tip starts --drop-height meters above the plane. Both ends
are free. A small initial horizontal speed breaks perfect axial symmetry at
impact; --lateral-speed 0 removes it. No attachment, sleeping or velocity
clamping is used. Material/contact damping and ambient drag dissipate motion.

Run: python -m cable_sim.examples cosserat_cable_drop
Save poses: add --report runs/cable_drop.json
Export a visual trajectory: add --viewer usd --output-path runs/cable_drop.usd
"""

from __future__ import annotations

import math

import numpy as np

import newton.examples
from cable_sim.examples.cable.example_cosserat_cable_pile import Example as CablePile


class Example(CablePile):
    def _validate_args(self):
        super()._validate_args()
        args = self.args
        if args.layers != 1 or args.lanes != 1:
            raise ValueError(
                "The vertical drop example contains one cable; use cosserat_cable_pile for multiple cables."
            )
        if not math.isfinite(args.drop_height) or args.drop_height <= 0:
            raise ValueError("--drop-height must be finite and positive.")
        if not math.isfinite(args.lateral_speed):
            raise ValueError("--lateral-speed must be finite.")

    def _cable_points(self, layer, lane):
        points = np.zeros((self.args.segments + 1, 3))
        points[:, 2] = self.args.drop_height + self.radius + np.linspace(0, self.cable_length, len(points))
        return points

    def _build(self):
        super()._build()
        velocity = np.zeros((self.model.body_count, 6), dtype=np.float32)
        velocity[:, 0] = self.args.lateral_speed
        self.state_0.body_qd.assign(velocity)
        self.state_1.assign(self.state_0)

    def _set_camera(self):
        height = self.args.drop_height + self.cable_length + 2 * self.radius
        distance = max(1.4, 1.05 * height)
        self.camera_config = {
            "position": [0.9 * distance, -distance, 0.6 * height + 0.2],
            "pitch": -10.0,
            "yaw": 132.0,
            "fov": 50.0,
        }
        self._apply_camera()

    def test_final(self):
        """Check impact clearance and material connectivity when the linear groups are enabled."""
        if not np.isfinite(self.state_0.body_q.numpy()).all():
            raise AssertionError("Cable poses are nonfinite.")
        if min(row["min_ground_clearance_m"] for row in self.history) < -0.003:
            raise AssertionError("Cable-plane penetration exceeded 3 mm.")
        if self._group_enabled("stretch") and self._group_enabled("shear"):
            if max(row["max_joint_gap_m"] for row in self.history) > 0.01:
                raise AssertionError("Cable joint separation exceeded 1 cm.")
        self._test_settled()

    @staticmethod
    def create_parser():
        parser = CablePile.create_parser()
        parser.description = __doc__
        parser.set_defaults(
            layers=1,
            lanes=1,
            segments=32,
            length=1.2,
            radius=0.006,
            num_frames=600,
            bend_stiffness=0.002,
            twist_stiffness=0.001,
            bend_damping=0.001,
            twist_damping=0.0005,
            linear_drag=4.0,
            angular_drag=128.0,
            contact_stiffness=1e4,
            contact_damping=20.0,
            sample_every=3,
        )
        parser.add_argument("--drop-height", type=float, default=0.8, help="Initial lower capsule tip clearance [m].")
        parser.add_argument(
            "--lateral-speed", type=float, default=0.015, help="Initial horizontal speed [m/s]; 0 keeps axial symmetry."
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
