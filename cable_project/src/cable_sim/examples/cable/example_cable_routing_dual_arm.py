# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Seeded dual-Franka routing, retaining the compact fixed reference API."""

from pathlib import Path

from cable_sim.examples.cable.example_cable_routing import Example as RoutingExample


class Example(RoutingExample):
    """Fixed reference selected by --preset and existing recording scripts."""

    @staticmethod
    def create_parser():
        """Use the compact layout while retaining all existing routing controls."""
        parser = RoutingExample.create_parser()
        parser.set_defaults(
            layout=str(Path(__file__).parents[2] / "configs/routing/compact_dual_arm.json"),
            output="../runs/cable_routing_dual_arm",
        )
        return parser


if __name__ == "__main__":
    from cable_sim.examples.cable._episode_demo import run_dual_arm_demo

    run_dual_arm_demo(Example, "routing")
