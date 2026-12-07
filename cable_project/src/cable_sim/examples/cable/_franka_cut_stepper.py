# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Batch physics launches while the registered scissors cannot close."""

import numpy as np
import warp as wp

from cable_sim.examples.cable.example_cable_scissors import _drag


class FrankaCutStepper:
    """Reuse frame graphs; topology edits and cutting detection stay on the host."""

    def __init__(self, asset, viewer, dt, substeps):
        self.asset, self.viewer, self.dt, self.substeps = asset, viewer, dt, substeps
        self.model = None
        self.graphs = {}
        self.captures = 0
        self.frames = 0

    def prepare(self):
        """Record the normal frame before starting visible motion, without advancing it."""
        if self.asset.use_graph and self.asset._graph_warmed:
            poses = self.asset.state.body_q.numpy()
            self.advance(np.repeat(poses[None], self.substeps, axis=0), capture_only=True)

    def advance(self, trajectory, *, rate=None, apply_forces=True, capture_only=False):
        a = self.asset
        if self.model is not a.model:
            self.model = a.model
            self.graphs.clear()
            self.trajectory = wp.empty((self.substeps, a.model.body_count), dtype=wp.transform, device=a.model.device)
            self.targets = wp.empty(a.model.body_count, dtype=wp.transform, device=a.model.device)
            self.previous = wp.empty_like(a.state.body_q)
        count = len(trajectory)
        if not 1 <= count <= self.substeps:
            raise ValueError("A physics batch must contain between one and substeps target frames.")
        if count < self.substeps:
            trajectory = np.concatenate((trajectory, np.repeat(trajectory[-1:], self.substeps - count, axis=0)))
        self.trajectory.assign(trajectory)
        sim = a.config.data["simulation"]

        def simulate():
            initial_state = a.state
            for i in range(count):
                wp.copy(self.targets, self.trajectory[i])
                wp.launch(
                    _drag,
                    a.model.body_count,
                    inputs=[
                        a.state.body_qd,
                        a.state.body_q,
                        a.model.body_mass,
                        a.model.body_inertia,
                        sim["linear_drag_per_s"] if rate is None else rate,
                        sim["angular_drag_per_s"] if rate is None else rate,
                    ],
                    outputs=[a.state.body_f],
                    device=a.model.device,
                )
                if apply_forces:
                    self.viewer.apply_forces(a.state)
                if i == count - 1:
                    wp.copy(self.previous, a.state.body_q)
                a.step(self.dt, targets=self.targets)
            # Replay must start and finish with the same Python state aliases.
            if a.state is not initial_state:
                initial_state.assign(a.state)
                a.state, a.output = a.output, a.state

        key = (count, rate, apply_forces, a.state.body_q.ptr)
        if a.use_graph and a._graph_warmed:
            if key not in self.graphs:
                with wp.ScopedCapture(device=a.model.device) as capture:
                    simulate()
                self.graphs[key] = capture.graph
                self.captures += 1
            if capture_only:
                return None
            wp.capture_launch(self.graphs[key])
            self.frames += 1
        else:
            if capture_only:
                return None
            simulate()
        a.solver.check_cosserat_status()
        return self.previous.numpy().copy()
