# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Save removal controllers at completed physical control boundaries."""

import hashlib
import json
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

from cable_sim.examples.cable._physical_checkpoint import _decode, _encode

from . import _actions
from ._core import CableSkill, GraspHandle, SkillOutcome, SkillResult, SkillStatus
from ._task import RemovalTaskConfig, RemovalTaskState

_TYPES = {
    t.__name__: t for t in (GraspHandle, SkillResult, RemovalTaskConfig, SkillOutcome, SkillStatus, RemovalTaskState)
}
_TYPES["_ReverseCurve"] = _actions._ReverseCurve
_ACTION_REFS = {"_context", "_root", "_parent"}
_CONTEXT_REFS = {
    "runtime",
    "guard",
    "basket",
    "servo",
    "material_probe",
    "_observation",
    "_poses",
    "_velocities",
    "_skill_owner",
    "sources",
}
_SERVO_REFS = {"arms", "guard", "tool", "material_guard", "_geometric_candidates"}


def _pack(value):
    if isinstance(value, CableSkill):
        return {
            "kind": "skill",
            "type": type(value).__name__,
            "data": _pack({k: v for k, v in vars(value).items() if k not in _ACTION_REFS}),
        }
    if isinstance(value, Enum):
        return {"kind": "enum", "type": type(value).__name__, "value": value.value}
    if is_dataclass(value):
        return {
            "kind": "dataclass",
            "type": type(value).__name__,
            "data": _pack({f.name: getattr(value, f.name) for f in fields(value)}),
        }
    if isinstance(value, dict):
        return {"kind": "mapping", "items": [[_pack(k), _pack(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple, set)):
        return {"kind": type(value).__name__, "items": [_pack(v) for v in value]}
    return _encode(value)


def _unpack(value):
    if not isinstance(value, dict):
        return value
    kind = value.get("kind")
    if kind == "skill":
        cls = getattr(_actions, value["type"], None)
        if cls is None or not issubclass(cls, CableSkill):
            raise ValueError("UNSUPPORTED_CHECKPOINT_ACTION")
        action = cls()
        vars(action).update(_unpack(value["data"]))
        return action
    if kind in ("enum", "dataclass"):
        cls = _TYPES[value["type"]]
        return cls(value["value"]) if kind == "enum" else cls(**_unpack(value["data"]))
    if kind == "mapping":
        return {_unpack(k): _unpack(v) for k, v in value["items"]}
    if kind in ("list", "tuple", "set") and "items" in value:
        return {"list": list, "tuple": tuple, "set": set}[kind](_unpack(v) for v in value["items"])
    return _decode(value)


def save_task_controller(fsm, path, snapshot):
    """Save active child actions, servo paths, timers and material handles."""
    c = fsm.context
    data = {
        "version": 1,
        "time_s": c.time,
        "snapshot_sha256": hashlib.sha256(Path(snapshot).read_bytes()).hexdigest(),
        "fsm": {k: v for k, v in vars(fsm).items() if k not in {"context", "config", "executor", "monitor"}},
        "config": fsm.config,
        "executor": {k: v for k, v in vars(fsm.executor).items() if k != "context"},
        "monitor": {k: v for k, v in vars(fsm.monitor).items() if k != "context"},
        "context": {k: v for k, v in vars(c).items() if k not in _CONTEXT_REFS},
        "servo": {k: v for k, v in vars(c.servo).items() if k not in _SERVO_REFS},
        "material_guard": c.servo.material_guard is not None,
        "contact_restore": "disabled_matching_no_persistent_contact_cache",
    }
    Path(path).write_text(json.dumps(_pack(data), allow_nan=False) + "\n")


def restore_task_controller(fsm, path, snapshot):
    """Restore a disclosed continuation without restarting an active action."""
    data = _unpack(json.loads(Path(path).read_text()))
    c = fsm.context
    if data["version"] != 1 or abs(data["time_s"] - c.time) > 1e-8:
        raise ValueError("CONTROLLER_PHYSICS_TIME_MISMATCH")
    if data["snapshot_sha256"] != hashlib.sha256(Path(snapshot).read_bytes()).hexdigest():
        raise ValueError("CONTROLLER_PHYSICS_HASH_MISMATCH")
    if fsm.rules != data["fsm"]["rules"]:
        raise ValueError("CONTROLLER_TASK_RULES_MISMATCH")
    vars(fsm).update(data["fsm"])
    fsm.config = data["config"]
    vars(fsm.executor).update(data["executor"])
    vars(fsm.monitor).update(data["monitor"])
    vars(c).update(data["context"])
    vars(c.servo).update(data["servo"])
    c.servo._geometric_candidates = {}
    c.servo.material_guard = c.material_probe if data["material_guard"] else None
    c._observation = None
    # A resumed run cannot claim an uninterrupted final retention window.
    fsm.monitor.hold, fsm.monitor.last_time = 0.0, c.time

    def bind(action, parent=None, root=None):
        if action is None:
            return
        action._context, action._root = c, action if root is None else root
        if parent is not None:
            action._parent = parent
        for value in vars(action).values():
            if isinstance(value, CableSkill) and value is not action._root and value is not parent:
                bind(value, action, action._root)

    bind(fsm.executor.action)
    if fsm.executor.action is not None:
        c._skill_owner = fsm.executor.action
    c.observe()
    return {
        "time_s": c.time,
        "retention_window_reset": True,
        "active_skill": type(fsm.executor.action).__name__ if fsm.executor.action else None,
        "terminal_time_s": fsm.executor.terminal_time,
        "terminal_result_status": fsm.executor.result.status if fsm.executor.result else None,
        "terminal_result_outcome": fsm.executor.result.outcome if fsm.executor.result else None,
    }
