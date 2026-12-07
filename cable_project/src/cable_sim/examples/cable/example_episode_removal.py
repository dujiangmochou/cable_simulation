# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sequentially dropped cable pile with scissors-only removal tasks."""

import newton.examples
from cable_sim.examples.cable._episode_demo import EpisodeDemo


class Example(EpisodeDemo):
    scene_name = "removal"


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    try:
        newton.examples.run(example, args)
    finally:
        example.save_report()
