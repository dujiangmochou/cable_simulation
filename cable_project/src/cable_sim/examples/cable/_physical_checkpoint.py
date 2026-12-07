# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Serialize control progress alongside a complete physical runtime snapshot."""

import json
from pathlib import Path

import numpy as np


def topology_changes(topologies):
    """Retain each exact topology only at its first recorded frame."""
    changes = {}
    previous = None
    for frame in sorted(topologies, key=int):
        topology = topologies[frame]
        if topology != previous:
            changes[frame] = topology
            previous = topology
    return changes


def _encode(value):
    from scipy.interpolate import PPoly  # noqa: PLC0415

    if isinstance(value, np.ndarray):
        return {"kind": "array", "dtype": str(value.dtype), "data": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, PPoly):
        return {
            "kind": "spline",
            "c": _encode(value.c),
            "x": _encode(value.x),
            "axis": value.axis,
            "extrapolate": value.extrapolate,
        }
    if isinstance(value, set):
        return {"kind": "set", "data": [_encode(x) for x in sorted(value, key=repr)]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "data": [_encode(x) for x in value]}
    if isinstance(value, list):
        return [_encode(x) for x in value]
    if isinstance(value, dict):
        return {key: _encode(x) for key, x in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported controller checkpoint type: {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(x) for x in value]
    if not isinstance(value, dict):
        return value
    if value.get("kind") == "array":
        return np.asarray(value["data"], dtype=value["dtype"])
    if value.get("kind") == "spline":
        from scipy.interpolate import CubicSpline  # noqa: PLC0415

        return CubicSpline.construct_fast(
            _decode(value["c"]), _decode(value["x"]), extrapolate=value["extrapolate"], axis=value["axis"]
        )
    if value.get("kind") in ("set", "tuple"):
        constructor = set if value["kind"] == "set" else tuple
        return constructor(_decode(x) for x in value["data"])
    return {key: _decode(x) for key, x in value.items()}


def save_controller(controller, path):
    """Save phase, timers, joint paths and insertion spline at a frame boundary."""
    excluded = {"r", "basket", "guard", "left", "right", "servo", "material_probe", "logs", "selections", "collected"}
    servo_refs = {"arms", "guard", "tool", "material_guard"}
    values = {
        "version": 1,
        "time_s": controller.r.time,
        "controller": {key: value for key, value in vars(controller).items() if key not in excluded},
        "servo": {key: value for key, value in vars(controller.servo).items() if key not in servo_refs},
        "material_guard": controller.servo.material_guard is not None,
    }
    Path(path).write_text(json.dumps(_encode(values), allow_nan=False) + "\n")


def restore_controller(controller, path):
    """Restore progress against an already restored physical runtime."""
    values = _decode(json.loads(Path(path).read_text()))
    if values["version"] != 1 or abs(values["time_s"] - controller.r.time) > 1e-8:
        raise ValueError("Controller checkpoint does not match the physical snapshot time.")
    vars(controller).update(values["controller"])
    vars(controller.servo).update(values["servo"])
    controller.servo.material_guard = controller.material_probe if values["material_guard"] else None
