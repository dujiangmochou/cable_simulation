# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Same-substep coupling used by the dual-Franka example.

The cable model starts with kinematic copies of the robot bodies, with identical
body frames and COMs. This deliberately remains an example-specific composition
of public solvers, rather than another general coupled-solver API.
"""

from typing import Any

import warp as wp

import newton
from cable_sim.solvers import SolverVBD


@wp.kernel
def _targets(robot: wp.array[wp.transform], initial: wp.array[wp.transform], result: wp.array[wp.transform]):
    i = wp.tid()
    result[i] = robot[i] if i < robot.shape[0] else initial[i]


@wp.kernel
def _forces(reactions: wp.array[wp.spatial_vector], forces: wp.array[wp.spatial_vector]):
    i = wp.tid()
    forces[i] = reactions[i]


@wp.kernel
def _relax(
    previous: wp.array[wp.spatial_vector],
    candidate: wp.array[wp.spatial_vector],
    weight: wp.array[float],
    result: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    result[i] = previous[i] + weight[0] * (candidate[i] - previous[i])


@wp.func
def _residual_products(previous: wp.array[wp.spatial_vector], current: wp.array[wp.spatial_vector], count: int):
    numerator = float(0.0)
    denominator = float(0.0)
    for i in range(count):
        for axis in range(6):
            # Compare force and moment residuals with a 0.1 m moment arm.
            scale = 1.0 if axis < 3 else 10.0
            r = previous[i][axis] * scale
            delta = (current[i][axis] - previous[i][axis]) * scale
            numerator += r * delta
            denominator += delta * delta
    return numerator, denominator


@wp.kernel
def _aitken(
    previous: wp.array[wp.spatial_vector],
    current: wp.array[wp.spatial_vector],
    old_weight: wp.array[float],
    count: int,
    lower: float,
    upper: float,
    weight: wp.array[float],
):
    # Replay the reduction before using it in the adaptive coefficient.
    numerator, denominator = _residual_products(previous, current, count)
    value = old_weight[0]
    if denominator > 1.0e-12:
        value = wp.clamp(-value * numerator / denominator, lower, upper)
    weight[0] = value


@wp.kernel
def _transfer(
    reactions: wp.array[wp.spatial_vector],
    source: wp.array[wp.transform],
    reference: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    result: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    if i < com.shape[0]:
        wrench = reactions[i]
        force = wp.spatial_top(wrench)
        offset = wp.transform_point(source[i], com[i]) - wp.transform_point(reference[i], com[i])
        result[i] = wp.spatial_vector(force, wp.spatial_bottom(wrench) + wp.cross(offset, force))
    else:
        result[i] = wp.spatial_vector()


@wp.kernel
def _residual(
    candidate: wp.array[wp.spatial_vector], applied: wp.array[wp.spatial_vector], result: wp.array[wp.spatial_vector]
):
    i = wp.tid()
    result[i] = candidate[i] - applied[i]


@wp.kernel
def _add(source: wp.array[Any], destination: wp.array[Any]):
    i = wp.tid()
    destination[i] += source[i]


class FrankaCableCoupling:
    """Iterate poses and reactions from a fixed beginning-of-substep state."""

    def __init__(
        self,
        robot_model,
        cable_model,
        robot_solver,
        cable_solver,
        *,
        iterations=4,
        relaxation=0.5,
        relaxation_bounds=(0.1, 1.0),
    ):
        if not isinstance(iterations, int) or iterations < 2:
            raise ValueError("Coupling needs at least two iterations to return contact forces in the same substep.")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("Coupling relaxation must be in (0, 1].")
        lower, upper = relaxation_bounds
        if not 0.0 < lower <= relaxation <= upper <= 1.0:
            raise ValueError("Coupling relaxation must lie within bounds in (0, 1].")
        if robot_solver.update_mass_matrix_interval != 1:
            raise ValueError("Coupled checkpoint replay requires Featherstone update_mass_matrix_interval=1.")
        self.robot_model = robot_model
        self.cable_model = cable_model
        self.robot_solver = robot_solver
        self.cable_solver = cable_solver
        self.iterations = iterations
        self.relaxation = relaxation
        self.relaxation_bounds = (lower, upper)

    def step(self, robot, cable, control, dt, *, requires_grad=False):
        """Return trial states, reactions, targets and the last wrench residual.

        Every trial starts at the same time and with the same plastic/friction
        history. Only the last trial is committed. Prior reactions provide an
        initial guess, corrected against current contact within this substep.
        A fixed iteration count keeps the differentiated computation
        identical to the forward computation; callers must check the residual.
        """
        # Gradient-capable CUDA rollouts need identical Featherstone arithmetic
        # during forward/replay. Explicit forward-only policies can instead
        # use gradient-free robot workspace.
        robot_grad = requires_grad or (
            self.robot_model.device.is_cuda
            and self.cable_solver.cosserat_gradient_mode != SolverVBD.CosseratGradientMode.OFF
        )
        reactions = wp.zeros(
            self.cable_model.body_count,
            dtype=wp.spatial_vector,
            device=self.cable_model.device,
            requires_grad=requires_grad,
        )
        reference = self.robot_model.state(requires_grad=robot_grad)
        newton.eval_fk(self.robot_model, robot.joint_q, robot.joint_qd, reference)
        wp.launch(
            _transfer,
            reactions.size,
            inputs=[robot.body_f, cable.body_q, reference.body_q, self.robot_model.body_com],
            outputs=[reactions],
            device=self.cable_model.device,
        )
        weight = wp.full(1, self.relaxation, dtype=float, device=self.cable_model.device, requires_grad=requires_grad)
        previous_residual = None
        for _ in range(self.iterations):
            workspace = self.robot_model.state(requires_grad=robot_grad)
            wp.copy(workspace.joint_q, robot.joint_q)
            wp.copy(workspace.joint_qd, robot.joint_qd)
            # Featherstone reconstructs input FK; never let it overwrite poses
            # that an earlier contact evaluation on the tape still needs.
            applied = reactions
            wp.launch(
                _forces,
                self.robot_model.body_count,
                inputs=[applied],
                outputs=[workspace.body_f],
                device=self.robot_model.device,
            )
            robot_out = self.robot_model.state(requires_grad=robot_grad)
            self.robot_solver.step(workspace, robot_out, control, None, dt)
            targets = wp.empty_like(cable.body_q, requires_grad=requires_grad)
            wp.launch(
                _targets,
                self.cable_model.body_count,
                inputs=[robot_out.body_q, self.cable_model.body_q],
                outputs=[targets],
                device=self.cable_model.device,
            )
            cable_out = self.cable_model.state(requires_grad=requires_grad)
            reactions = wp.zeros_like(applied, requires_grad=requires_grad)
            self.cable_solver.step(
                cable, cable_out, None, None, dt, kinematic_targets=targets, cosserat_contact_wrenches=reactions
            )
            # Featherstone applies world wrenches about the *initial* COM. The
            # cable exports moments about the final COM, so translate them.
            transferred = wp.empty_like(reactions, requires_grad=requires_grad)
            wp.launch(
                _transfer,
                reactions.size,
                inputs=[reactions, cable_out.body_q, reference.body_q, self.robot_model.body_com],
                outputs=[transferred],
                device=self.cable_model.device,
            )
            residual = wp.empty_like(reactions, requires_grad=requires_grad)
            wp.launch(
                _residual,
                reactions.size,
                inputs=[transferred, applied],
                outputs=[residual],
                device=self.cable_model.device,
            )
            if _ + 1 < self.iterations:
                if previous_residual is not None:
                    new_weight = wp.empty_like(weight, requires_grad=requires_grad)
                    wp.launch(
                        _aitken,
                        1,
                        inputs=[
                            previous_residual,
                            residual,
                            weight,
                            self.robot_model.body_count,
                            *self.relaxation_bounds,
                        ],
                        outputs=[new_weight],
                        device=self.cable_model.device,
                    )
                    weight = new_weight
                relaxed = wp.empty_like(reactions, requires_grad=requires_grad)
                wp.launch(
                    _relax,
                    reactions.size,
                    inputs=[applied, transferred, weight],
                    outputs=[relaxed],
                    device=self.cable_model.device,
                )
                reactions = relaxed
                previous_residual = residual
        wp.launch(
            _forces,
            self.robot_model.body_count,
            inputs=[reactions],
            outputs=[robot_out.body_f],
            device=self.robot_model.device,
        )
        return robot_out, cable_out, reactions, targets, residual

    @staticmethod
    def arrays(robot, cable):
        """List evolving floating states; integer contact partners are copied separately."""
        return (
            robot.joint_q,
            robot.joint_qd,
            robot.body_f,
            cable.body_q,
            cable.body_qd,
            *(
                getattr(cable.vbd, "cosserat_" + name)
                for name in (
                    "plastic",
                    "measure",
                    "measure_axes",
                    "friction_multiplier",
                    "friction_anchor_a",
                    "friction_anchor_b",
                    "friction_normal",
                    "rotation",
                    "dahl_stress",
                    "dahl_increment",
                    "dahl_initialized",
                )
                if hasattr(cable.vbd, "cosserat_" + name)
            ),
        )

    def snapshot(self, robot, cable, *, requires_grad=False):
        """Copy both subsystems, including plasticity and all friction memory."""
        robot_out = self.robot_model.state(requires_grad=requires_grad)
        cable_out = self.cable_model.state(requires_grad=requires_grad)
        self.cable_solver.reset(cable_out, flags=0)
        for destination, source in zip(self.arrays(robot_out, cable_out), self.arrays(robot, cable), strict=True):
            wp.copy(destination, source)
        if hasattr(cable.vbd, "cosserat_friction_partners"):
            wp.copy(cable_out.vbd.cosserat_friction_partners, cable.vbd.cosserat_friction_partners)
        wp.copy(cable_out.body_f, cable.body_f)
        wp.copy(robot_out.body_q, robot.body_q)
        wp.copy(robot_out.body_qd, robot.body_qd)
        return robot_out, cable_out


class CapturedCouplingSegment:
    """Reuse the immutable intermediates of one CUDA checkpoint segment.

    ``advance(state, tape, parameters)`` uses device-resident command samples.
    The private parameter copies keep segment zeroing from erasing adjoints
    accumulated into the caller's parameters. Material parameters are fixed.
    Instances are serial workspaces, shared only between completed evaluations.
    """

    def __init__(self, coupling, initial, parameters, advance):
        device = coupling.cable_model.device
        if not device.is_cuda:
            raise ValueError("Captured coupling segments require CUDA.")
        self.coupling = coupling
        self.initial = coupling.snapshot(*initial, requires_grad=True)
        self.parameters = [wp.clone(a, requires_grad=True) for a in parameters]
        self.forward_initial = coupling.snapshot(*initial)
        self.forward_parameters = [wp.clone(a, requires_grad=False) for a in parameters]
        self.tape = wp.Tape()
        # Warm lazy contact acceleration structures without modifying initial.
        advance(self.forward_initial, None, self.forward_parameters)
        with wp.ScopedCapture(device=device) as capture:
            self.forward_final, self.forward_loss = advance(self.forward_initial, None, self.forward_parameters)
        self.forward_only_graph = capture.graph
        with wp.ScopedCapture(device=device) as capture:
            self.final, self.loss = advance(self.initial, self.tape, self.parameters)
        self.forward_graph = capture.graph
        with wp.ScopedCapture(device=device) as capture:
            self.tape.backward()
        self.backward_graph = capture.graph
        with wp.ScopedCapture(device=device) as capture:
            self.tape.zero()
        self.zero_graph = capture.graph

    def forward(self, initial, parameters, *, replay=False):
        workspace = self.initial if replay else self.forward_initial
        local_parameters = self.parameters if replay else self.forward_parameters
        for destination, source in zip(self.coupling.arrays(*workspace), self.coupling.arrays(*initial), strict=True):
            wp.copy(destination, source)
        wp.copy(workspace[1].vbd.cosserat_friction_partners, initial[1].vbd.cosserat_friction_partners)
        wp.copy(workspace[1].body_f, initial[1].body_f)
        for destination, source in zip(local_parameters, parameters, strict=True):
            wp.copy(destination, source)
        wp.capture_launch(self.forward_graph if replay else self.forward_only_graph)
        self.coupling.cable_solver.check_cosserat_status()
        return (self.final, self.loss) if replay else (self.forward_final, self.forward_loss)

    def backward(self, carry, loss_gradient, parameters):
        wp.capture_launch(self.zero_graph)
        for array, seed in zip(self.coupling.arrays(*self.final), carry, strict=True):
            wp.copy(array.grad, seed)
        wp.copy(self.loss.grad, loss_gradient)
        wp.capture_launch(self.backward_graph)
        for source, destination in zip(self.parameters, parameters, strict=True):
            if destination.requires_grad:
                wp.launch(_add, source.size, inputs=[source.grad], outputs=[destination.grad], device=source.device)
        return [wp.clone(a.grad, requires_grad=False) for a in self.coupling.arrays(*self.initial)]


def checkpointed_rollout(
    coupling,
    initial,
    advance,
    parameters,
    *,
    steps,
    checkpoint_interval,
    tape=None,
    progress=None,
    captured=None,
    verify_replay=False,
):
    """Replay both subsystems without cutting state gradients at chunk boundaries.

    ``advance(state, begin, end, tape)`` returns (state, scalar float64 loss).
    This example helper differentiates the supplied control parameters and
    initial state. It is not a general material-parameter rollout interface.
    Call it outside a Tape context, with an explicit inactive outer tape.
    Optional ``captured=(get_segment, prepare)`` supplies reusable CUDA segments
    and updates their command samples before each forward or replay.
    ``verify_replay`` compares every replayed endpoint with its saved forward
    state, including integer partners. It transfers arrays to the host and is
    intended only for validation.
    """
    if steps < 1 or checkpoint_interval < 1:
        raise ValueError("Require positive steps and checkpoint_interval.")
    checkpoints = []
    current = coupling.snapshot(*initial)
    loss = wp.zeros(1, dtype=wp.float64, device=coupling.cable_model.device, requires_grad=tape is not None)
    for begin in range(0, steps, checkpoint_interval):
        if tape is not None:
            checkpoints.append(current)
        end = min(begin + checkpoint_interval, steps)
        if captured is None:
            current, local_loss = advance(current, begin, end, None)
        else:
            get_segment, prepare = captured
            segment = get_segment(end - begin)
            prepare(segment, begin, end)
            current, local_loss = segment.forward(current, parameters)
            # Segment outputs will be overwritten by the next graph launch.
            current = coupling.snapshot(*current)
        wp.launch(_add, 1, inputs=[local_loss], outputs=[loss], device=loss.device)
        if progress is not None:
            progress("forward", min(begin + checkpoint_interval, steps), None)
    final = coupling.snapshot(*current, requires_grad=tape is not None)
    if tape is None:
        return final, loss

    def check_replay(result, index):
        expected = checkpoints[index + 1] if index + 1 < len(checkpoints) else final
        actual_arrays = (*coupling.arrays(*result), result[1].vbd.cosserat_friction_partners)
        expected_arrays = (*coupling.arrays(*expected), expected[1].vbd.cosserat_friction_partners)
        for field, (actual, saved) in enumerate(zip(actual_arrays, expected_arrays, strict=True)):
            if actual.numpy().tobytes() != saved.numpy().tobytes():
                raise AssertionError(
                    f"Replay changed field {field} in segment starting at {index * checkpoint_interval}."
                )

    def backward():
        carry = [wp.clone(a.grad, requires_grad=False) for a in coupling.arrays(*final)]
        for index in reversed(range(len(checkpoints))):
            begin = index * checkpoint_interval
            end = min(begin + checkpoint_interval, steps)
            if captured is None:
                start = coupling.snapshot(*checkpoints[index], requires_grad=True)
                local_tape = wp.Tape()
                result, local_loss = advance(start, begin, end, local_tape)
                if verify_replay:
                    check_replay(result, index)
                seeds = dict(zip(coupling.arrays(*result), carry, strict=True))
                seeds[local_loss] = loss.grad
                local_tape.backward(grads=seeds)
                carry = [wp.clone(a.grad, requires_grad=False) for a in coupling.arrays(*start)]
                # Shared parameter adjoints must accumulate across chunks.
                del local_tape, result, local_loss
            else:
                get_segment, prepare = captured
                segment = get_segment(end - begin)
                prepare(segment, begin, end)
                result, _ = segment.forward(checkpoints[index], parameters, replay=True)
                if verify_replay:
                    check_replay(result, index)
                carry = segment.backward(carry, loss.grad, parameters)
            if progress is not None:
                progress("backward", begin, carry)
        for array, gradient in zip(coupling.arrays(*initial), carry, strict=True):
            if array.requires_grad:
                wp.launch(_add, array.size, inputs=[gradient], outputs=[array.grad], device=array.device)

    arrays = [*coupling.arrays(*initial), *coupling.arrays(*final), *parameters, loss]
    tape.record_func(backward, [a for a in arrays if a.requires_grad])
    # Derived robot poses are not checkpoint state. Reconstruct them on the
    # outer tape so a terminal end-effector loss reaches the joint-state adjoint.
    with tape:
        newton.eval_fk(coupling.robot_model, final[0].joint_q, final[0].joint_qd, final[0])
    return final, loss
