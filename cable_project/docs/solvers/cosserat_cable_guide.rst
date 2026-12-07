.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Cable usage guide: 6DOF, plasticity, and differentiation
========================================================

This guide explains the cable features implemented in this branch and how to
use them through Newton's public Python API. It starts with the material model
and supported derivatives, then gives examples for construction, forward
simulation, gradient evaluation, and contact. See :doc:`cosserat_rods` for
algorithm details, validation scope, and limitations. A
:doc:`Chinese version <cosserat_cable_guide_zh>` is also available.

.. experimental::

   The ``vbd:cosserat_*`` attributes, Cosserat feature controls, history arrays,
   ``SolverVBD.rollout``, and ``kinematic_targets`` used here are experimental
   APIs in this branch. Use a source checkout containing these implementations;
   installing upstream Newton alone does not guarantee their availability.

1. Six-direction stiffness and plasticity
-----------------------------------------

A cable consists of capsule rigid bodies connected by ROD joints. Each segment
retains three translational and three rotational degrees of freedom (6DOF).
The Cosserat material assigns independent stiffnesses to six local deformation
components: stretch, two shear directions, two bending directions, and twist.
There are four feature groups but six independently authored coefficients.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Material quantity
     - Parameter and component order
     - Units
   * - Stretch and shear stiffness
     - ``cosserat_linear_stiffness = (stretch, shear1, shear2)``
     - N/m
   * - Bend and twist stiffness
     - ``cosserat_angular_stiffness = (bend1, bend2, twist)``
     - N·m/rad
   * - Linear material damping
     - ``cosserat_linear_damping = (stretch, shear1, shear2)``
     - N·s/m
   * - Angular material damping
     - ``cosserat_angular_damping = (bend1, bend2, twist)``
     - N·m·s/rad

The joint anchor's local material +Z axis follows the segment direction; +X
and +Y define the two shear and bend components. Both bending and shear can
therefore be anisotropic. These are discrete joint coefficients, not Young's
modulus. When converting continuum rod properties, divide the corresponding
axial, shear, bending, or torsional section rigidity by the reference joint
length. The solver applies no additional length factor. Material damping acts
on relative deformation between neighboring segments; it cannot by itself
dissipate the cable's overall rigid translation or rotation.

Plasticity applies to angular deformation. Stretch and shear remain elastic.
The two bending axes can have different yield angles and directional hardening
slopes, optionally supplemented by a common hardening term. Plastic reference
angles persist after unloading, allowing residual deformation. This describes
direction-dependent yield properties; it is not a kinematic hardening model
with a translated yield surface.

.. list-table::
   :header-rows: 1
   :widths: 28 45 27

   * - Parameter
     - Meaning
     - Example
   * - ``cosserat_yield_angles``
     - Initial yield angles ``(bend1, bend2, twist)`` [rad]; zero prevents new plastic flow on that axis
     - ``(0.06, 0.10, 0.0)``
   * - ``cosserat_hardening``
     - Three directional hardening slopes, dimensionless
     - ``(0.02, 0.04, 0.0)``
   * - ``cosserat_hardening_iso``
     - Optional common hardening slope, dimensionless
     - ``0.0``
   * - ``cosserat_flow``
     - Fraction of the step's plastic correction [0, 1]; not a rate per second
     - ``1.0``

Set ``cosserat_plasticity`` to ``"off"``, ``"bend"``, or ``"bend-twist"``.
Torsional plasticity requires ``"bend-twist"``, a positive third yield angle,
and enabled twist stiffness. The examples below permit bending plasticity
while keeping twist elastic. Disabling plasticity stops new plastic flow; it
does not clear an existing plastic reference.

Optional Dahl internal friction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau`` positive to enable
Newton's exponential Dahl angular hysteresis on Cosserat joints. Both are
per-joint scalars measured in radians and default to zero. The first scales
each enabled angular stiffness into a moment envelope; the second controls
the transition angle. Plasticity, viscous material damping and external
contact friction remain independent features. Full and frozen-contact
gradient policies retain Dahl material and history derivatives.

Use ``--dahl-eps-max 0.03 --dahl-tau 0.05`` in the cable examples. These are
illustrative settings. State-owned Dahl history is included in checkpoints
and selected-world resets; see :doc:`cosserat_rods` for the constitutive
update, history fields and native forward path. Run
``scripts/validate_cosserat_dahl.py`` to export cyclic bending/twisting curves.

2. Differentiable cable modeling and contact
--------------------------------------------

Here, differentiable cable modeling means differentiating simulated motion and
losses with respect to runtime material parameters, initial state, and external
inputs. Discrete authoring operations, such as creating bodies, changing the
segment count or joint topology, and switching material groups, are not
differentiated.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Feature
     - Differentiable inputs
     - Boundary
   * - Cable dynamics and material
     - Initial poses and velocities, external forces and torques, six stiffness coefficients, and material damping
     - Derivatives follow the finite number of solver iterations actually executed
   * - Plastic update
     - Positive yield angles, hardening slopes, correction fraction, and plastic history
     - Piecewise differentiable at branches such as yield activation
   * - Barrier contact and friction
     - Pose-dependent contact geometry, supported shape dimensions, gaps, contact stiffness and damping, and friction coefficients
     - Contact candidates, closest-point selection, and history matching contain discrete branches
   * - Moving tools
     - Target pose trajectories supplied through ``kinematic_targets``
     - Kinematic tools only; this interface does not itself solve Franka joint dynamics
   * - Mesh SDF environments
     - Sampling positions, obstacle poses, and supported positive scale parameters of a prebuilt signed distance field (SDF)
     - SDF construction, source mesh vertices, and topology are not differentiated

Contact derivatives use this branch's capsule/SDF barrier implementation.
Newton's native VBD contact and friction are also available for forward
simulation, but ``cosserat_contact_mode="newton"`` does not support these
contact derivatives and requires a gradient-free model. Choose a configuration
before constructing the model and solver.

.. list-table::
   :header-rows: 1
   :widths: 25 15 25 35

   * - Use case
     - ``requires_grad``
     - ``cosserat_gradient_mode``
     - Contact configuration
   * - Forward simulation with native contact
     - ``False``
     - ``"off"``
     - ``cosserat_contact_mode="newton"``
   * - Material/control derivatives without contact
     - ``True``
     - ``"full"``
     - ``cosserat_self_contact=False``; retain the default ``"auto"`` contact mode
   * - Barrier physics with frozen contact derivatives
     - ``True``
     - ``"frozen-contact"``
     - ``cosserat_contact_mode="barrier"``
   * - Differentiable contact and friction
     - ``True``
     - ``"full"``
     - ``cosserat_contact_mode="barrier"``
   * - Forward simulation with barrier contact
     - ``False``
     - ``"off"``
     - ``cosserat_contact_mode="barrier"``

``"frozen-contact"`` preserves forward contact and friction while holding
contact forces, local matrices, friction history, and motion truncation
constant during backward. With active contact, its state/control gradients are
approximate. Use ``"full"`` for friction identification or grasp optimization
that requires contact sensitivities. Without contact, the two policies give
the same derivatives. The ``"auto"`` gradient policy records supported full
derivatives inside a Warp Tape, but does not define a loss or run backward.
The following differentiable examples explicitly select ``"full"``.

3. Constructing a cable and assigning material
----------------------------------------------

Install the example dependencies from the repository root, then run your script:

.. code-block:: bash

   uv sync --extra examples
   uv run python my_cable.py

Save the following shared setup in ``my_cable.py``. Subsequent examples reuse
it. Set ``device`` to ``"cpu"`` or ``"cuda:0"`` as needed. All numerical
values illustrate the API; adjust them for your material and scene.

.. code-block:: python

   import numpy as np
   import warp as wp

   import newton
   from cable_sim.solvers import SolverVBD

   wp.init()

   def build_cable(*, requires_grad=False, with_ground=False, device="cpu"):
       builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
       # Register material and state attributes before creating joints.
       SolverVBD.register_custom_attributes(builder)

       points = np.zeros((13, 3), dtype=np.float32)
       points[:, 0] = np.linspace(0.0, 0.48, len(points))
       points[:, 2] = 0.02 if with_ground else 0.30
       cfg = builder.ShapeConfig(
           density=1000.0, ke=300.0, kd=0.05, mu=0.4, gap=0.008,
       )
       bodies, joints = builder.add_rod(
           rod=newton.Rod(points, radius=0.006),
           cfg=cfg,
           body_frame_origin="com",
           wrap_in_articulation=False,
           stretch_stiffness=1000.0,
           shear_stiffness=400.0,
           bend_stiffness=0.02,
           twist_stiffness=0.01,
       )
       builder.add_articulation(joints)
       if with_ground:
           builder.add_shape_plane(width=0.0, length=0.0, cfg=cfg)

       builder.color()
       model = builder.finalize(device=device, requires_grad=requires_grad)
       # This scene contains only ROD joints, so fill_ covers the whole cable.
       model.vbd.cosserat_enabled.fill_(True)
       model.vbd.cosserat_linear_stiffness.fill_(wp.vec3(1000.0, 400.0, 600.0))
       model.vbd.cosserat_angular_stiffness.fill_(wp.vec3(0.02, 0.03, 0.01))
       model.vbd.cosserat_linear_damping.fill_(wp.vec3(0.5, 0.2, 0.3))
       model.vbd.cosserat_angular_damping.fill_(wp.vec3(0.001, 0.002, 0.001))
       model.vbd.cosserat_yield_angles.fill_(wp.vec3(0.06, 0.10, 0.0))
       model.vbd.cosserat_hardening.fill_(wp.vec3(0.02, 0.04, 0.0))
       model.vbd.cosserat_hardening_iso.fill_(0.0)
       model.vbd.cosserat_flow.fill_(1.0)
       return model, bodies, joints

``newton.Rod`` supplies the centerline, material frames, and radius;
``builder.add_rod`` assembles the capsule bodies and ROD joints. The returned
``bodies`` and ``joints`` are index lists for this cable. Use
``wrap_in_articulation=False`` and explicitly register the ROD articulation
as shown: default assembly would create an additional FREE root joint that
the differentiable path does not accept.

For a model containing other joint types, assign material arrays using the
returned ``joints`` indices rather than enabling Cosserat on every joint.
You can also author ``"vbd:cosserat_enabled"`` and the other attributes
through ``custom_attributes`` when calling ``builder.add_joint_rod``.
Builder attributes use the ``vbd:`` prefix; finalized model arrays are
accessed through ``model.vbd.cosserat_*``.

4. Forward simulation and feature controls
------------------------------------------

This example enables all six stiffness coefficients, bending plasticity, and
Newton's native contact, with differentiation disabled. Native contact mode
owns its collision pipeline; no separately generated ``Contacts`` are needed.

.. code-block:: python

   model, bodies, joints = build_cable(with_ground=True)
   solver = SolverVBD(
       model,
       iterations=8,
       rigid_compliant_alm=True,
       cosserat_stiffness=SolverVBD.CosseratStiffness.ALL,
       cosserat_plasticity="bend",
       cosserat_gradient_mode="off",
       cosserat_contact_mode="newton",
   )
   state, out = model.state(), model.state()
   for _ in range(20):
       state.clear_forces()
       solver.step(state, out, None, None, 1.0 / 240.0)
       state, out = out, state
   print(state.body_q.numpy())

To retain only stretch, shear, and bending, use this selection when constructing
the solver:

.. code-block:: python

   groups = SolverVBD.CosseratStiffness
   selected = groups.STRETCH | groups.SHEAR | groups.BEND
   # Pass cosserat_stiffness=selected to SolverVBD.

Combine any of the four groups with ``|``. The shear group controls both shear
coefficients and the bend group controls both bend coefficients; each pair can
still have different authored values. Disabling a group removes its stiffness
and material damping without reducing segment rigid-body DOFs. Removing
stretch or shear also removes the corresponding resistance to joint separation.
``NONE`` removes all rod material forces, leaving external forces and contact.

For a purely elastic simulation, select ``cosserat_plasticity="off"``. To
permit torsional plasticity, set a positive third yield angle and select
``"bend-twist"``. Feature policies are fixed at solver construction. Rebuild
the solver and recapture its CUDA graphs to change them. After editing material
coefficients for an existing solver, call the following before recording the
next trajectory:

.. code-block:: python

   solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

This refreshes material caches while preserving history. Changing the joint
selection in ``cosserat_enabled`` requires a new solver. Keep parameters
unchanged between forward recording and backward.

5. Computing cable material and motion gradients
------------------------------------------------

This complete short-trajectory example uses the squared distance between the
last segment's position and a target as its loss. A small initial rotation of
the last segment introduces material deformation. Append it to the shared setup
above.

.. code-block:: python

   @wp.kernel
   def tip_loss(
       poses: wp.array[wp.transform],
       body: int,
       target: wp.vec3,
       loss: wp.array[float],
   ):
       delta = wp.transform_get_translation(poses[body]) - target
       loss[0] = wp.dot(delta, delta)

   model, bodies, joints = build_cable(requires_grad=True)
   solver = SolverVBD(
       model,
       iterations=8,
       rigid_compliant_alm=True,
       cosserat_plasticity="off",
       cosserat_gradient_mode="full",
       cosserat_self_contact=False,
   )
   steps = 20
   states = [model.state() for _ in range(steps + 1)]
   initial_poses = states[0].body_q.numpy()
   q = wp.quat(initial_poses[bodies[-1], 3:])
   q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.08) * q
   initial_poses[bodies[-1], 3:] = np.array(q)
   states[0].body_q.assign(initial_poses)

   loss = wp.zeros(1, dtype=float, device=model.device, requires_grad=True)
   tape = wp.Tape()
   with tape:
       for step in range(steps):
           solver.step(states[step], states[step + 1], None, None, 1.0 / 240.0)
       wp.launch(
           tip_loss, dim=1,
           inputs=[states[-1].body_q, bodies[-1], wp.vec3(0.46, 0.0, 0.27)],
           outputs=[loss], device=model.device,
       )
   tape.backward(loss)
   print("loss:", loss.numpy()[0])
   print("angular stiffness gradient:")
   print(model.vbd.cosserat_angular_stiffness.grad.numpy()[joints])
   print("initial pose gradient:", states[0].body_q.grad.numpy())

For optimization, update the material arrays using these gradients and keep
parameters within their admissible ranges. Start each evaluation from the same
initial poses, velocities, and histories, then record forward and backward
again. Use ``tape.zero()`` to clear recorded gradients between evaluations
unless accumulation is intended. With ``cosserat_plasticity="bend"``, you
can also read ``model.vbd.cosserat_yield_angles.grad`` and hardening parameter
gradients. An axis that never yields, or a parameter that does not affect the
loss, may have zero gradient.

The differentiable path requires all joints to use Cosserat ROD material and
also accepts joint-free kinematic tools. It does not accept particles, mixed
joint types, ``Control``, external ``Contacts``, or collision pipelines. Pass
``None`` for the control and contacts arguments to ``step``; external wrenches
enter through the input state's ``body_f``. Each taped step needs a distinct
output state. Do not overwrite two alternating states as in the forward-only
loop. Forces are not copied to the output state and must be supplied separately
for each step.

6. Long trajectories with checkpoints
-------------------------------------

``rollout`` stores segment checkpoints and recomputes each segment during
backward. This reduces retained intermediate state but adds forward replay;
it does not guarantee a shorter total runtime. The example reuses ``model``,
``solver``, ``states[0]``, and ``tip_loss`` from the preceding section.

.. code-block:: python

   tape.zero()
   initial = states[0]
   final = model.state()
   loss = wp.zeros(1, dtype=float, device=model.device, requires_grad=True)
   tape = wp.Tape()
   # Call rollout outside a Tape context and pass the inactive tape explicitly.
   solver.rollout(
       initial, final,
       steps=100, dt=1.0 / 240.0,
       checkpoint_interval=16,
       tape=tape,
   )
   with tape:
       wp.launch(
           tip_loss, dim=1,
           inputs=[final.body_q, bodies[-1], wp.vec3(0.46, 0.0, 0.27)],
           outputs=[loss], device=model.device,
       )
   tape.backward(loss)
   print(model.vbd.cosserat_angular_stiffness.grad.numpy()[joints])

The optional ``body_forces`` input is a two-dimensional Warp array of
``wp.spatial_vector`` values with shape ``(steps, model.body_count)``. Enable
``requires_grad=True`` on this array to obtain force/torque gradients. When
omitted, every step uses ``initial.body_f``. Material parameters, forces, and
target trajectories must remain unchanged until backward completes.
Checkpoints preserve plastic, continuous twist, and enabled static-friction
history. The current ``rollout`` runs eagerly and cannot be called inside a
CUDA graph.

7. Differentiable contact and friction
--------------------------------------

Reuse the shared builder with a ground plane and select barrier contact. Replace
the model and solver construction in section 5 with the following. The distinct
states, loss recording, and backward calls remain the same.

.. code-block:: python

   model, bodies, joints = build_cable(requires_grad=True, with_ground=True)
   solver = SolverVBD(
       model,
       iterations=8,
       rigid_compliant_alm=True,
       cosserat_plasticity="bend",
       cosserat_gradient_mode="full",
       cosserat_contact_mode="barrier",
       cosserat_static_friction=True,
       cosserat_friction_smoothing=0.05,
       cosserat_friction_anchor_memory=True,
       cosserat_sdf_samples=16,
       cosserat_sdf_smoothing=0.001,
   )

The solver creates candidates for self-contact and supported environment
contact, without external collision results. Contact parameters come from
``ShapeConfig(ke=..., kd=..., mu=..., gap=...)`` and are stored in
``model.shape_material_ke``, ``model.shape_material_kd``,
``model.shape_material_mu``, and ``model.shape_gap``. After backward, for
example, read ``model.shape_material_mu.grad``. Nonzero derivatives depend on
the active contacts and chosen loss.

With ``cosserat_static_friction=False``, friction is regularized using relative
tangential velocity and can creep at low speed. Enabling it retains tangential
multipliers and material anchors for sticking and sliding.
``cosserat_friction_smoothing=0.05`` makes the Coulomb projection continuously
differentiable (C1) near the friction limit, allowing small slip within that
transition. Zero selects the nonsmooth projection. Sticking and sliding
currently share one ``mu``; finite solver iterations can leave holding error.

``cosserat_friction_anchor_memory=True`` retains material anchors across steps
for position-level sticking stabilization. ``False`` reconstructs anchors each
step and constrains within-step slip while retaining multiplier warm starts.
Both formulations differentiate their history dependencies.
``cosserat_sdf_smoothing`` is measured in metres; it smooths the minimum over
SDF centerline samples and can trigger contact earlier.

Dynamic collision shapes must be capsules. Fixed or kinematic environments
support infinite planes, spheres, boxes, ordinary cylinders, and meshes with
prebuilt SDFs. Use a box instead of a finite plane. Analytic environments work
on CPU and CUDA; mesh SDFs currently require CUDA. For example, before
finalizing a CUDA model:

.. code-block:: python

   mesh = newton.Mesh.create_box(0.25, 0.25, 0.04, duplicate_vertices=False)
   mesh.build_sdf(device="cuda:0", max_resolution=32, texture_format="float32")
   builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)

Barrier contact requires positive shape ``gap`` and ``ke`` and strictly
separated initial surfaces. Start a knot scene without intersections.
Conservative mesh SDF sampling requires additional clearance; grid resolution
and centerline sample count affect geometric accuracy. This mode does not make
discrete contact selection smooth everywhere and is not a complete incremental
potential contact (IPC) global solver.

8. Moving tools and batched worlds
----------------------------------

Before finalizing, create a tool with
``builder.add_link(is_kinematic=True, ...)`` and attach a capsule or supported
SDF shape. No joint is needed. Avoid ``add_body``, which creates a FREE joint.
Single-step targets have shape ``(model.body_count,)`` and contain world-frame
positions and XYZW quaternions. Entries for dynamic segments are ignored.

.. code-block:: python

   # state_in/out belong to a differentiable model with a kinematic tool.
   target_poses = state_in.body_q.numpy().copy()
   target_poses[tool_body, :3] += np.array([0.0, 0.0, 0.001])
   targets = wp.array(
       target_poses, dtype=wp.transform,
       device=model.device, requires_grad=True,
   )
   with tape:
       solver.step(
           state_in, state_out, None, None, 1.0 / 240.0,
           kinematic_targets=targets,
       )
       # Record a scalar loss depending on state_out here.
   # After tape.backward(loss), read targets.grad.

This is an interface fragment; supply ``tool_body`` and the loss from your
gripper scene. Do not overwrite the input tool pose with its target before
stepping, because that removes the motion needed by contact and friction.
Barrier motion limiting may prevent the output tool pose from reaching the
commanded target. For checkpointed trajectories, provide targets with shape
``(steps, model.body_count)`` through
``rollout(..., kinematic_targets=trajectory, tape=tape)``.

Replicate a world template to batch independent scenes:

.. code-block:: python

   batch = newton.ModelBuilder()
   for _ in range(8):
       batch.add_world(template)
   batch.color()
   model = batch.finalize(device="cuda:0", requires_grad=True)

``template`` is a ModelBuilder with registered Cosserat attributes and the
cable/tool bodies. Author its joint materials through ``custom_attributes``
or assign the finalized batch's material arrays before constructing the solver.
Put each world's tools inside its template. Batching parallelizes independent
worlds; timesteps remain sequential, so it does not imply a proportional
reduction in latency for one long trajectory.

9. Examples, visualization, and usage boundaries
------------------------------------------------

Run these commands from the repository root:

.. code-block:: bash

   # Vertical cable drop: forward simulation, native contact, elastic material.
   uv run --extra examples -m cable_sim.examples cosserat_cable_drop --viewer gl

   # Dual-Franka bending with native contact; no differentiation or plasticity.
   uv run --extra examples -m cable_sim.examples dual_franka_rope_bending \
       --viewer gl --contact-mode newton --gradient-mode off --plasticity off

   # Keep stretch, shear, and bending; allow bending plasticity.
   uv run --extra examples -m cable_sim.examples dual_franka_rope_bending \
       --viewer gl --disable-stiffness twist --plasticity bend

   # Contact grasp/lift gradient check; write results under runs/.
   uv run python scripts/validate_cosserat_gripper.py \
       --device cuda:0 --static-friction --check-gradients --output runs/gripper.json

   # Material fitting and checkpoint gradient example.
   uv run python scripts/validate_cosserat_differentiability.py \
       --device cuda:0 --plastic --output runs/material_fit.json

Interactive examples support visualization; ``--viewer null`` disables
rendering. Gradient validation scripts do not provide an interactive viewer.
Selecting ``--gradient-mode full`` chooses a derivative policy, while an
ordinary viewer loop still runs forward simulation. Evaluate gradients through
explicit Tape/rollout calls. Existing untying controllers contain discrete
grasp and action selection, so solver differentiation alone does not make the
entire untying process differentiable end to end.

To control cost, select forward-only, frozen-contact, or full derivatives
according to your task. Disable plasticity when it is unnecessary, and use
``requires_grad=False`` with ``"off"`` when no backward pass is needed.
Removing stiffness groups changes the physical model and is not an acceleration
option that preserves the same response. Checkpointing primarily controls
memory. World count, segment count, timesteps, iterations, and contact density
all affect cost; this guide makes no fixed runtime claim.

For trajectory restoration, the differentiable and barrier paths require
``body_q``, ``body_qd``, and the four histories
``state.vbd.cosserat_plastic``, ``state.vbd.cosserat_measure``,
``state.vbd.cosserat_measure_axes``, and ``state.vbd.cosserat_rotation``.
Preserve all ``cosserat_friction_*`` history when static friction is enabled.
Restoring poses alone loses material and friction state. The default native
forward path without gradients or barrier contact instead owns material history
in the solver's ``rod_plastic_*`` and ``rod_rotation`` arrays. Explicit
``"newton"`` contact mode passes material history through the State.

Bending uses bounded local coordinates; scalar twist retains continuous
winding through multiple turns. A single joint bending near complete reversal
of its material axis relative to the rest configuration makes the bend/twist
decomposition singular and is rejected. This does not prohibit a U-shaped cable
or large overall rigid rotations. Increase spatial resolution near a sharp
fold so several joints share the turn; refinement is not automatic. Smaller
timesteps improve motion sampling but do not replace shorter segments.
Rejected steps do not automatically roll back every write: discard their
outputs and restore the pre-step state and material history. After a batch of
captured CUDA graph launches, call ``solver.check_cosserat_status()`` before
using the outputs. Eager steps perform their own checks. Nonzero plastic or
rotation histories from the former rotation-log checkpoint format cannot be
resumed directly as the new format.
