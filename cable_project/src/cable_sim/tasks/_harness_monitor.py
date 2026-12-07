# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent live geometry, contact and unassisted retention measurements."""

import copy

import numpy as np


class HarnessTaskMonitor:
    """Experimental monitor for the stock Y1/PEG/Y2/USB-C task only.

    Measurements reuse the demo's straight-channel, branch and socket gates.
    Final drift limits are the demo's 5 mm cable and 1.2 mm connector limits.
    The explicit velocity limit is additional to those displacement bounds.
    Repeated observations at one simulation time cannot increase hold time.
    """

    order = ("Y1", "PEG", "Y2", "SOCKET")

    def __init__(self, context, *, final_hold_s=3.0, max_speed_m_s=0.05, loss_grace_s=5 / 60):
        self.context = context
        self.final_hold_s = final_hold_s
        self.max_speed_m_s = max_speed_m_s
        self.loss_grace_s = loss_grace_s
        self.events = []
        self.established = []
        self.invalidated = set()
        self.missing_since = {}
        self.last_time = None
        self.hold_started = None
        self.hold = 0.0
        self.samples = []
        self.result = {}

    def mark(self, name):
        """Record a validated handoff event, separately from current validity."""
        if name not in self.order or not self.result.get("current", {}).get(name):
            raise ValueError("MILESTONE_POSTCONDITION_NOT_MET:" + name)
        if name not in self.established:
            self.established.append(name)
            self.events.append({"event": "completed", "milestone": name, "time_s": self.context.time})

    def update(self, observation, *, verify=False):
        """Measure after integration; require established constraints to persist."""
        c, e = self.context, self.context.experiment
        now = observation["time_s"]
        if abs(now - c.time) > 1e-7 or (self.last_time is not None and now < self.last_time):
            raise ValueError("STALE_OBSERVATION")
        if now == self.last_time:
            return self.result
        previous_time, self.last_time = self.last_time, now
        routing, socket = observation["routing"], observation["socket"]
        branch = c.peg_branch()
        between_channels = c.route_between_channels(observation)
        current = {name: bool(routing[name]["retained"] and routing[name]["in_straight_slot"]) for name in ("Y1", "Y2")}
        current.update(
            PEG=bool(branch["correct_branch"] and routing["peg_left_and_below"]),
            # Nominal pose alignment is the insertion controller's gate. After
            # release, use the demo's actual shell/aperture retention geometry.
            SOCKET=bool(socket["mechanical"]["geometry_valid"]),
        )
        if "Y2" in self.established:
            current["PEG"] &= between_channels["correct_branch"]
        maintained = current.copy()
        transients = {}
        phase = c.local_state.state
        for name in ("Y1", "Y2"):
            # The original helper-open/withdraw segment lets the shoulders
            # settle below the throat before demanding a straight span again.
            # Keep raw strict validity, and require it again at every handoff.
            if phase in (name + "_helper_open", name + "_helper_withdraw") and routing[name].get("center_below_throat"):
                maintained[name] = True
                transients[name] = {"phase": phase, "gate": "center_below_throat"}
        losses = []
        for name in self.established:
            if maintained[name]:
                self.missing_since.pop(name, None)
            else:
                self.missing_since.setdefault(name, now)
                if now - self.missing_since[name] >= self.loss_grace_s - 1e-9:
                    losses.append(name)
                    downstream = self.order[self.order.index(name) :]
                    for identity in downstream:
                        if identity in self.established and identity not in self.invalidated:
                            self.invalidated.add(identity)
                            self.events.append({"event": "invalidated", "milestone": identity, "time_s": now})
        feedback = c.material_feedback(observation)
        unloaded = (
            routing["arm_material_loaded_contacts"] == 0
            and min(observation["openings_m"]) > 0.025
            and max(load for arm in observation["pad_loads_N"] for load in arm) < 0.03
        )
        joints = np.asarray(observation["joint_q"]).reshape(2, 9)
        home = np.asarray(c.local_state.home_joints)
        home_error = float(np.max(np.abs(joints[:, :7] - home[:, :7])))
        at_home = home_error < 0.02
        constraints = observation["robot_joint_constraints"]
        robot_valid = constraints["maximum_translation_m"] < 0.001 and constraints["maximum_rotation_rad"] < 0.01
        final_valid = bool(
            all(current.values())
            and between_channels["correct_branch"]
            and unloaded
            and at_home
            and robot_valid
            and socket["mechanical"]["loaded_mechanical_engagement"]
            and observation["max_cable_speed_m_s"] < self.max_speed_m_s
        )
        drift = {"cable_drift_m": 0.0, "connector_drift_m": 0.0}
        # Missing intermediate observations cannot prove a continuous hold.
        if previous_time is not None and now - previous_time > 1 / 60 + 1e-7:
            self.hold_started = None
            self.samples = []
        if verify and final_valid:
            poses = e.asset.state.body_q.numpy()
            positions = poses[[*e.asset.rod_bodies, e.asset.plug_bodies[1]], :3].copy()
            if self.hold_started is None:
                self.hold_started = now
            self.samples.append(positions)
            displacement = np.linalg.norm(np.asarray(self.samples) - positions, axis=-1)
            drift = {
                "cable_drift_m": float(displacement[:, :-1].max()),
                "connector_drift_m": float(displacement[:, -1].max()),
            }
            if drift["cable_drift_m"] >= 0.005 or drift["connector_drift_m"] >= 0.0012:
                self.hold_started = now
                self.samples = [positions]
            self.hold = now - self.hold_started
        else:
            self.hold_started = None
            self.hold = 0.0
            self.samples = []
        self.result = {
            "time_s": now,
            "previous_time_s": previous_time,
            "current": current,
            "maintained": maintained,
            "permitted_transients": transients,
            "required": list(self.established),
            "losses": losses,
            "invalidated": sorted(self.invalidated),
            "material": feedback,
            "routing": copy.deepcopy(routing),
            "peg_branch": branch,
            "route_between_channels": between_channels,
            "socket": copy.deepcopy(socket),
            "released": bool(unloaded),
            "at_home": at_home,
            "home_joint_error_rad": home_error,
            "robot_valid": bool(robot_valid),
            "max_cable_speed_m_s": observation["max_cable_speed_m_s"],
            "final_conditions_valid": final_valid,
            "stable_s": self.hold,
            **drift,
            "success": bool(verify and final_valid and self.hold >= self.final_hold_s - 1e-9),
        }
        return self.result
