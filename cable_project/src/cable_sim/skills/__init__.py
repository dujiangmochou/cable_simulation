# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental, nonblocking cable actions for goal-driven simulation control.

The API in cable_sim.skills may change without a deprecation period. Importing
it creates no scene, robot model, graphics context, or optional backend.
"""

from ._actions import (
    CutCable,
    GraspCable,
    GripperOperation,
    MoveTo,
    PlaceCable,
    PullCable,
    RegraspCable,
    ReleaseCable,
    TransportCable,
)
from ._core import CableSkill, GraspHandle, SkillOutcome, SkillResult, SkillStatus
from ._routing import RouteCable
from ._task import RemovalTaskConfig, RemovalTaskFSM, RemovalTaskState, SkillExecutor

__all__ = [
    "CableSkill",
    "CutCable",
    "EpisodeSkillContext",
    "GraspCable",
    "GraspHandle",
    "GripperOperation",
    "MoveTo",
    "PlaceCable",
    "PressInYClip",
    "PullCable",
    "RegraspCable",
    "ReleaseCable",
    "RemovalTaskConfig",
    "RemovalTaskFSM",
    "RemovalTaskState",
    "RouteCable",
    "SkillExecutor",
    "SkillOutcome",
    "SkillResult",
    "SkillStatus",
    "TransportCable",
    "YBoardPressContext",
    "ZHarnessSkillContext",
]


def __getattr__(name):
    if name in ("PressInYClip", "YBoardPressContext"):
        from . import _y_board_press  # noqa: PLC0415

        return getattr(_y_board_press, name)
    if name == "EpisodeSkillContext":
        from ._context import EpisodeSkillContext  # noqa: PLC0415

        return EpisodeSkillContext
    if name == "ZHarnessSkillContext":
        from . import _harness  # noqa: PLC0415

        return getattr(_harness, name)
    raise AttributeError(name)
