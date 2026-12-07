# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""State snapshots used by cable simulation diagnostics."""

import numpy as np


def _state(e):
    values = {"body_q": e.asset.state.body_q.numpy(), "body_qd": e.asset.state.body_qd.numpy()}
    state_owned = (
        getattr(e.asset.solver, "_cosserat_native", None) is not None
        or getattr(e.asset.solver, "_cosserat_differentiable", None) is not None
    )
    fields = {
        "rod_plastic_strain": "cosserat_plastic",
        "rod_plastic_measure": "cosserat_measure",
        "rod_plastic_measure_axes": "cosserat_measure_axes",
    }
    for name, state_name in fields.items():
        array = getattr(e.asset.state.vbd, state_name, None) if state_owned else getattr(e.asset.solver, name, None)
        if array is not None:
            values[name] = array.numpy()
    return values


def _snapshot(e, path):
    state = e.asset.state
    values = {"poses": state.body_q.numpy(), "velocities": state.body_qd.numpy(), "time_s": e.time, "frame": e.frame}
    for name in ("cosserat_plastic", "cosserat_measure", "cosserat_measure_axes"):
        array = getattr(getattr(state, "vbd", None), name, None)
        if array is not None:
            values[name] = array.numpy()
    np.savez_compressed(path, **values)
