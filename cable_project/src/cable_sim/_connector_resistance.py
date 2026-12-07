# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Depth-gated connector state machine with bounded axial resistance.

This is a task approximation, not a spring-contact or mechanical latch model.
The stopping-force limit follows the dry-friction idea used by MuJoCo, without
importing MuJoCo code or adding an engine dependency. See connector_sockets.rst.
"""

from enum import IntEnum

import numpy as np
import warp as wp

import newton


class SocketState(IntEnum):
    """Experimental connector states, stored per cable end on each socket."""

    FREE = 0
    INSERTING = 1
    SEATED = 2
    WITHDRAWING = 3


def resistance_parameters(kind, mating, overrides, scale):
    """Resolve adjustable task forces [N] and depth thresholds [m]."""
    # Only USB-C has a checked manufacturer force range. All preset values are
    # task choices; the remaining interfaces have no product-force calibration.
    forces = {
        "usb_c": (8, 6, 10),
        "usb_a": (8, 5, 9),
        "usb_b": (7, 5, 8),
        "hdmi": (7, 5, 8),
        "rj45": (6, 4, 10),
        "displayport": (8, 5, 10),
        "audio_trs": (4, 3, 5),
        "dc_barrel": (4, 3, 5),
        "xlr": (8, 5, 10),
        "schuko": (12, 10, 16),
        "europlug": (8, 6, 10),
    }[kind]
    depth = -mating["tip_z_m"] - mating["seat_origin_z_m"]
    start = depth * (0.5 if kind in ("schuko", "europlug") else 0.2)
    result = {
        "insert_force_N": float(forces[0]),
        "withdraw_force_N": float(forces[1]),
        "breakaway_force_N": float(forces[2]),
        "engage_depth_m": start,
        "release_depth_m": max(0, start - 0.0005),
        "seat_tolerance_m": min(0.0006, depth * 0.1),
        "scale": float(scale),
    }
    if overrides is not None:
        if set(overrides) - result.keys():
            raise ValueError("Unknown socket resistance parameter.")
        result.update(overrides)
    if any(not np.isfinite(v) or v < 0 for v in result.values()):
        raise ValueError("Socket resistance values must be finite and nonnegative.")
    if not result["release_depth_m"] < result["engage_depth_m"] < depth - result["seat_tolerance_m"]:
        raise ValueError("Require release < engage < seated depth thresholds [m].")
    if result["breakaway_force_N"] < result["withdraw_force_N"]:
        raise ValueError("Breakaway force must be at least the sliding withdrawal force [N].")
    return result


@wp.kernel
def _apply(
    socket: int,
    plugs: wp.array[int],
    mating: wp.array[wp.vec2],
    enabled: wp.array[int],
    clearance: float,
    roll_mode: int,
    parameters: wp.array[float],
    dt: float,
    poses: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
    mass: wp.array[float],
    com: wp.array[wp.vec3],
    worlds: wp.array[int],
    gravity: wp.array[wp.vec3],
    external: wp.array[wp.spatial_vector],
    states: wp.array[int],
    axial_force: wp.array[float],
    forces: wp.array[wp.spatial_vector],
):
    end = wp.tid()
    body = plugs[end]
    state = states[end]
    axial_force[end] = 0.0
    if enabled[end] == 0 or parameters[6] == 0.0:
        states[end] = 0
        return
    local = wp.transform_multiply(wp.transform_inverse(poses[socket]), poses[body])
    p = wp.transform_get_translation(local)
    q = wp.transform_get_rotation(local)
    tip = wp.transform_point(local, wp.vec3(0.0, 0.0, mating[end][0]))
    depth = -tip[2]
    axis_local = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    roll = wp.abs(wp.atan2(wp.sin(2.0 * wp.atan2(q[2], q[3])), wp.cos(2.0 * wp.atan2(q[2], q[3]))))
    if roll_mode == 1:
        roll = wp.min(roll, wp.abs(wp.pi - roll))
    if roll_mode == 2:
        roll = 0.0
    aligned = wp.length(wp.vec2(p[0], p[1])) <= 2.0 * clearance and axis_local[2] > 0.988 and roll < 0.2
    if not aligned or depth <= parameters[4]:
        states[end] = 0
        return
    if state == 0:
        if depth < parameters[3]:
            return
        state = 1

    socket_q = wp.transform_get_rotation(poses[socket])
    axis = wp.quat_rotate(socket_q, wp.vec3(0.0, 0.0, 1.0))
    center = wp.transform_point(poses[body], com[body])
    socket_center = wp.transform_point(poses[socket], com[socket])
    socket_v = wp.spatial_top(velocity[socket]) + wp.cross(wp.spatial_bottom(velocity[socket]), center - socket_center)
    speed = wp.dot(wp.spatial_top(velocity[body]) - socket_v, axis)
    acceleration = wp.dot(wp.spatial_top(external[body]) / mass[body] + gravity[worlds[body]], axis)
    free_speed = speed + dt * acceleration
    demand = -mass[body] * free_speed / dt
    scale = parameters[6]
    seated_depth = -mating[end][0] - mating[end][1]
    if state == 1 and depth >= seated_depth - parameters[5]:
        state = 2
    if state == 2:
        # Unloading rear-stop overtravel is not yet withdrawal. Require the
        # plug to return to its seat before the outward load releases it.
        if mass[body] * acceleration > parameters[2] * scale and depth <= seated_depth + 1.0e-5:
            state = 3
        elif depth < seated_depth - 2.0 * parameters[5]:
            state = 3
    elif state == 1 and free_speed > 1.0e-5:
        state = 3
    elif state == 3 and free_speed < -1.0e-5:
        state = 1

    limit = parameters[0] * scale
    if free_speed > 0.0:
        limit = parameters[1] * scale
        if state == 2:
            limit = parameters[2] * scale
    # Limit the stopping impulse so resistance alone cannot reverse velocity.
    value = wp.clamp(demand, -limit, limit)
    force = value * axis
    wp.atomic_add(forces, body, wp.spatial_vector(force, wp.vec3(0.0)))
    wp.atomic_add(forces, socket, wp.spatial_vector(-force, wp.cross(center - socket_center, -force)))
    axial_force[end] = value
    states[end] = state


class SocketResistance:
    """Bind a socket's state machine to the two cable-end body indices."""

    def __init__(self, socket, model, plugs, specs):
        device = model.device
        socket.resistance = resistance_parameters(
            socket.connector_type, socket.mating, socket.resistance, socket.resistance["scale"]
        )
        flags = model.body_flags.numpy()
        self.plugs = wp.array(plugs, dtype=int, device=device)
        mating = [
            s.get("mating") or socket._library.connector(s["type"])["mating"]
            if s["type"] in socket.mating["accepted_types"]
            else socket.mating
            for s in specs
        ]
        self.mating = wp.array(
            [[m["tip_z_m"], m["seat_origin_z_m"]] for m in mating],
            dtype=wp.vec2,
            device=device,
        )
        self.enabled = wp.array(
            [
                int(s["type"] in socket.mating["accepted_types"] and bool(flags[b] & int(newton.BodyFlags.DYNAMIC)))
                for b, s in zip(plugs, specs, strict=True)
            ],
            dtype=int,
            device=device,
        )
        self.parameters = wp.array(
            [
                socket.resistance[k]
                for k in (
                    "insert_force_N",
                    "withdraw_force_N",
                    "breakaway_force_N",
                    "engage_depth_m",
                    "release_depth_m",
                    "seat_tolerance_m",
                    "scale",
                )
            ],
            dtype=float,
            device=device,
        )
        self.roll_mode = (
            2 if socket.mating["roll_free"] else int(socket.connector_type in ("usb_c", "schuko", "europlug"))
        )
        socket.resistance_states = wp.zeros(len(plugs), dtype=int, device=device)
        socket.resistance_forces = wp.zeros(len(plugs), dtype=float, device=device)

    def apply(self, socket, model, state, dt, external):
        wp.launch(
            _apply,
            dim=len(self.plugs),
            inputs=[
                socket.body,
                self.plugs,
                self.mating,
                self.enabled,
                socket.mating["clearance_m"],
                self.roll_mode,
                self.parameters,
                dt,
                state.body_q,
                state.body_qd,
                model.body_mass,
                model.body_com,
                model.body_world,
                model.gravity,
                external,
            ],
            outputs=[socket.resistance_states, socket.resistance_forces, state.body_f],
            device=model.device,
        )
