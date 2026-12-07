# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental observed DualArmPull/Seat API, separate from the GT teacher.

All symbols in this module may change without a deprecation period. Hardware
motion is not provided. A calibrated provider and an existing command runner
are required; mock execution does not establish physical feasibility.
"""

from ._pull_seat_audit import summarize_trials
from ._pull_seat_control import DualArmPull, PullSeatConfig, PullSeatContext, Seat
from ._pull_seat_observation import (
    ComparisonMode,
    FeedbackMode,
    PixelObservationFrontend,
    SimWrenchProxy,
    WrenchCalibration,
    WrenchObservation,
    WrenchSource,
    contact_force_on_hand,
    franka_wrench,
)

__all__ = [
    "ComparisonMode", "DualArmPull", "FeedbackMode", "PixelObservationFrontend", "PullSeatConfig", "PullSeatContext",
    "Seat", "SimWrenchProxy", "WrenchCalibration", "WrenchObservation", "WrenchSource", "contact_force_on_hand",
    "franka_wrench", "summarize_trials",
]
