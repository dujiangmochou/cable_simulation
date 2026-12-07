.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Cosserat rod migration
=====================

For a usage guide with material, simulation and gradient examples, see
:doc:`cosserat_cable_guide`. A :doc:`Chinese version <cosserat_cable_guide_zh>`
is also available.

.. experimental::

   The ``vbd:cosserat_*`` material attributes and SolverVBD's
   ``rod_plastic_*`` and ``rod_rotation`` history arrays, differentiable mode, State history and
   ``SolverVBD.rollout``, ``CosseratGradientMode``, ``CosseratContactMode``,
   ``CosseratStiffness``, ``CosseratPlasticityMode``, ``cosserat_stiffness``
   and ``cosserat_plasticity`` are experimental APIs.
   They may change without the normal deprecation period.

This mode migrates the single-layer, six-coefficient Cosserat elastic law and
directional angular plasticity from the local ``pynewton`` implementation into
Newton revision ``009158e62b862b3b9d829397d6db583515ae1271``. The upstream
ROD model uses four material slots and DER bend/twist measures. Setting
``vbd:cosserat_enabled=True`` on a ROD joint selects the migrated six-direction
model with separate stiffnesses for stretch, two shear directions, two bending
directions, and twist. Other joints retain their existing behavior.

Feature controls
----------------

These features do not require a single all-features configuration. Author
``vbd:cosserat_enabled`` per ROD joint before constructing the solver; false
selects Newton's existing ROD material. This changes the material law, not
the six rigid-body degrees of freedom of each segment. Set all
``vbd:cosserat_yield_angles`` to zero for a fresh elastic model. Disabling
plastic flow on an existing state retains its accumulated plastic reference;
it does not undo previous deformation. The dual-Franka bending example also
provides ``--elastic``. Its default iteration count differs between elastic
and plastic scenes, so timing comparisons should specify ``--iterations``.

Four material groups can be selected independently with
``cosserat_stiffness``. Use members of ``SolverVBD.CosseratStiffness``:
``STRETCH``, ``SHEAR``, ``BEND`` and ``TWIST``. Combine them with ``|``;
``ALL`` (the default) retains every group, while ``NONE`` removes every rod
material force. Shear controls both transverse coefficients, and bend
controls both bending coefficients; their authored anisotropy is preserved.
For example::

    groups = SolverVBD.CosseratStiffness
    solver = SolverVBD(
        model,
        rigid_compliant_alm=True,
        cosserat_stiffness=groups.STRETCH | groups.SHEAR | groups.BEND,
        cosserat_plasticity="bend",
    )

This removes twist stiffness and twist material damping. A disabled group
contributes neither elastic force nor its material damping. Ambient drag and
contact friction are independent. These are material switches; each segment
retains six rigid-body DOFs. Removing stretch or shear also removes the
corresponding resistance to joint separation. ``NONE`` leaves independent
bodies interacting through contact and external forces. When both angular
groups are disabled, the solver skips angular residual/Jacobian evaluation;
when both linear groups are disabled, it skips the linear material blocks.
Individual coefficients are masked before evaluating the remaining blocks.
Disabled coefficients have zero material derivatives in the differentiable
path. Removing groups changes the physics, and does not imply a proportional
runtime reduction or remove collision work.

``cosserat_plasticity`` accepts ``off``, ``bend`` or ``bend-twist`` (also
available as ``SolverVBD.CosseratPlasticityMode``). ``bend`` allows plastic
flow only on the two bending axes; ``bend-twist`` also permits torsional
flow. A permitted axis still needs a positive authored yield angle and a
positive enabled angular stiffness. Thus disabling the twist material group
also prevents new torsional plastic strain, even in ``bend-twist`` mode.
Selecting ``off`` skips the return mapping. All modes preserve existing
plastic references and hardening history on disabled axes. In ``bend`` mode,
twist remains elastic relative to any previously accumulated twist reference.
Legacy Boolean False/True remain accepted as off/bend-twist, preserving the
behavior of authored yield angles; the default torsional yield angle is zero.
These policies are fixed when constructing the solver and survive material
notifications. To change them, construct a new solver and recapture graphs.

Select ``cosserat_gradient_mode`` when creating SolverVBD. Strings or members
of ``SolverVBD.CosseratGradientMode`` are accepted:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Mode
     - Forward physics
     - Derivatives and cost
   * - ``off``
     - Rods, enabled plasticity, contact and friction
     - No backward. Taped steps/rollouts are rejected. Forward scratch is reused.
   * - ``frozen-contact``
     - Same contact forces, friction history and motion limiting
     - Rod dynamics/material derivatives; contact forces, local matrices,
       friction history, reaction wrenches and motion-limiting fractions are
       held constant. Approximate gradients; contact adjoints are skipped.
   * - ``full``
     - Same forward physics
     - All supported derivatives, including contact and friction. Immutable
       intermediates are saved on Tape or recomputed during checkpoint replay.
   * - ``auto`` (default)
     - Same forward physics
     - Backward is recorded only inside a Tape. Retains the existing full
       differentiation behavior and reuses scratch outside a Tape.

``full`` and ``frozen-contact`` select a derivative policy; they do not start
backward automatically. Create gradient-enabled states and use a Warp Tape
or pass one to ``solver.rollout``. ``frozen-contact`` is unsuitable for
identifying friction/contact parameters or optimizing grasps that depend on
contact sensitivities. Even state/control gradients are approximate when
contact is active. Without contact it gives the same derivatives as ``full``.
The physical contact graph is still selected discretely in full mode.

For forward simulation, use ``builder.finalize(requires_grad=False)`` and
``cosserat_gradient_mode="off"``. The out-of-place solver then reuses pose,
material-resolution and local-matrix scratch instead of allocating it each
color iteration. Previously created gradient buffers are not deallocated by
this switch. No timesteps, nonlinear iterations or collision checks are
removed. Contact work still dominates large forward contact scenes.

Disable plasticity on a fresh state for a purely elastic rod. Do not transfer
a warm state between the native and out-of-place backends without converting
their history storage.

``cosserat_self_contact=True`` enables the capsule/SDF contact implementation
with or without gradients, and ``cosserat_static_friction`` separately enables
friction history. Forward-only contact still performs contact discovery,
friction, and intersection-limiting calculations. The cable pile example
uses Newton's forward VBD contact instead. Turning off
``cosserat_self_contact`` changes the contact formulation; it is not a
contact-gradient switch. To use Newton's native contact, supply contacts from
``CollisionPipeline`` and keep ``cosserat_self_contact=False``. This path
supports forward Cosserat elasticity/plasticity, not the experimental contact
adjoints.

``cosserat_contact_mode="newton"`` provides a convenient forward alternative.
It owns a native ``CollisionPipeline``, disables the barrier and its friction
history, and uses Newton's rigid VBD contact/friction formulation. This mode
requires a gradient-free model and ``off``/``auto`` gradient policy (``auto``
resolves to ``off``). It accepts ``kinematic_targets`` and exports
``cosserat_contact_wrenches`` from the native contact forces. Coupled trials
preserve input states and carry plastic history through the output State;
native contact multipliers cold-start each solve. Only Cosserat ROD joints and
kinematic tools are supported, with no particles or external rigid integration.
Kinematic tools move to their prescribed poses rather than following a
barrier-limited path. Native contact permits penetration and supplies no
barrier intersection guarantee. It is not numerically equivalent to the
barrier model. Choose timestep, contact stiffness and damping for this
formulation. The same shape ``ke`` gives different force-distance curves in
the two contact models, so do not assume that barrier tuning gives equivalent
native contact behavior.
``cosserat_contact_mode="barrier"`` selects the capsule/SDF solver, while the
default ``auto`` retains existing ``cosserat_self_contact`` semantics.

The bending demo accepts ``--gradient-mode off|auto|frozen-contact|full``,
``--plasticity off|bend|bend-twist`` (``--elastic`` aliases ``off``), and
``--contact-mode newton|barrier``. Its ordinary viewer loop remains forward; gradient evaluation
uses its explicit ``rollout(..., tape=tape)`` API. ``--check-gradients`` requires
``auto`` or ``full`` because it compares exact derivatives with finite
differences. The untying and pile demos expose only ``--gradient-mode off``:
their discrete controllers and native contacts have no end-to-end derivative
contract. Plasticity defaults to ``bend`` in the bending demo and ``off`` in
the untying and pile demos. The four demos share ``--stiffness`` and
``--disable-stiffness``; these options are mutually exclusive. For example,
``--stiffness stretch bend`` keeps only axial and bending material forces,
while ``--disable-stiffness twist`` retains all groups except twist.
``--stiffness all`` and ``--stiffness none`` must be used alone.

The demo plastic law uses ``--bend-yield-angles BEND1 BEND2`` [rad] (defaults
0.06 and 0.1), and ``--twist-yield-angle`` [rad] (default 0.1, used only in
``bend-twist`` mode). These are illustrative starting values, not calibrated
material data. The directional hardening coefficients remain 0.02 and 0.04
for bending, with zero torsional hardening. ``--plasticity on`` remains a
legacy alias for ``bend``. The pile demo
also accepts ``--rod-model cosserat|der``. DER selects Newton's original rod
law; both retain six rigid-body DOFs per segment. This is a physical-model
choice, not a gradient or dimensionality switch. Its stiffness selections also
apply to DER, but the migrated plastic modes require ``--rod-model cosserat``.
The untying demos retain barrier contact: their extraction checks depend on
its contact history and certified positive clearance. They have not been
adapted to native penetrating contact. Selecting the native backend for a
new physical scene does not establish successful grasping or untying.

For example, a forward elastic bending run uses::

    python -m cable_sim.examples dual_franka_rope_bending --gradient-mode off --elastic

Keep stretch, shear and bending, and enable only bending plasticity::

    python -m cable_sim.examples dual_franka_rope_bending --disable-stiffness twist --plasticity bend

Retain all stiffnesses and permit bending and torsional plasticity::

    python -m cable_sim.examples dual_franka_rope_bending --plasticity bend-twist --twist-yield-angle 0.1

To disable the custom barrier contact and use native contact/friction::

    python -m cable_sim.examples dual_franka_rope_bending --contact-mode newton --gradient-mode off --plasticity off

The native bending demo uses separate ``--native-contact-stiffness`` [N/m]
and ``--native-contact-damping`` [N s/m] parameters. These defaults are starting
values, not calibrated contact data. The pile demo already uses native contact::

    python -m cable_sim.examples cosserat_cable_pile --contact-mode newton --rod-model cosserat

An application that needs full contact gradients constructs::

    model = builder.finalize(requires_grad=True)
    solver = SolverVBD(
        model,
        cosserat_self_contact=True,
        cosserat_static_friction=True,
        cosserat_gradient_mode="full",
        cosserat_plasticity="off",
    )
    state, out = model.state(), model.state()
    tape = wp.Tape()
    with tape:
        solver.step(state, out, None, None, dt)
        # Record the application's scalar loss here, then tape.backward(loss).

The builder must already contain a supported Cosserat/contact scene. Use
``solver.rollout(..., checkpoint_interval=32, tape=tape)`` for long trajectories
to trade recomputation for a smaller Tape. Actual savings depend on scene
size, active contact and hardware; the policies do not imply fixed speedups.

Visualization
-------------

The cable examples provide ``render()`` implementations and use Newton's
shared viewer options. Running an example normally opens the interactive
OpenGL viewer; ``--viewer gl`` selects it explicitly. This includes the
Cosserat pile, vertical drop, simplified untying and both dual-Franka scenes.
Camera movement and playback controls are available in the viewer. For example::

    python -m cable_sim.examples cosserat_cable_drop --viewer gl
    python -m cable_sim.examples dual_franka_rope_bending --viewer gl
    python -m cable_sim.examples cosserat_untie --viewer gl

``--viewer null`` deliberately omits rendering for automated runs. ``--viewer
gl --headless`` renders offscreen instead of opening a window. To export a
visual trajectory, install Newton's importer dependencies and select USD::

    python -m cable_sim.examples cosserat_cable_drop --viewer usd --output-path runs/cable_drop.usd

The repository's ``docs/replays/README.md`` links recorded cable demo videos.
The pile/drop JSON report and adjacent NPZ also support pose replay through
``scripts/visualize_cosserat_pile.py``, without rerunning the simulation. Reports
store the initial camera configuration for this renderer.

Authoring and stepping
---------------------

Register the attributes before adding joints. For example::

    import numpy as np
    import warp as wp
    import newton
    from cable_sim.solvers import SolverVBD

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = builder.add_joint_rod(
        -1, body,
        custom_attributes={
            "vbd:cosserat_enabled": True,
            "vbd:cosserat_linear_stiffness": wp.vec3(1000.0, 400.0, 600.0),
            "vbd:cosserat_angular_stiffness": wp.vec3(3.0, 7.0, 2.0),
            "vbd:cosserat_yield_angles": wp.vec3(0.10, 0.25, 0.0),
            "vbd:cosserat_hardening": wp.vec3(0.30, 0.10, 0.0),
        },
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize()
    solver = SolverVBD(model, iterations=10, rigid_compliant_alm=True)
    state, out = model.state(), model.state()
    solver.step(state, out, None, None, 1.0 / 240.0)

These values illustrate the API and are not calibrated material data. Local
anchor +Z is the rod tangent. Bend1/shear1 use local +X and bend2/shear2 use
local +Y. JOINT-frequency custom attributes follow ``add_builder`` and
``add_world`` replication. Existing ``add_rod`` chains can be configured after
finalization by assigning the corresponding ``model.vbd.cosserat_*`` arrays
before constructing SolverVBD.

This experimental material is authored through Python builders and models.
There is no dedicated USD schema or validated USD importer contract for the
Cosserat attributes in this migration.

Material parameters
-------------------

All names below are prefixed with ``vbd:cosserat_`` in builder authoring,
or ``model.vbd.cosserat_`` on the finalized model.

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Parameter
     - Components and units
     - Default
   * - ``enabled``
     - Per-joint boolean, ROD only
     - False
   * - ``linear_stiffness``
     - [stretch, shear1, shear2], N/m
     - (-1, -1, -1), inherit [stretch, shear, shear]
   * - ``angular_stiffness``
     - [bend1, bend2, twist], N m/rad
     - (-1, -1, -1), inherit [bend, bend, twist]
   * - ``linear_damping``
     - [stretch, shear1, shear2], N s/m
     - (-1, -1, -1), inherit ROD damping
   * - ``angular_damping``
     - [bend1, bend2, twist], N m s/rad
     - (-1, -1, -1), inherit ROD damping
   * - ``yield_angles``
     - [bend1, bend2, twist], rad
     - (0, 0, 0), plasticity disabled
   * - ``hardening``
     - Directional slopes [bend1, bend2, twist], dimensionless
     - (0, 0, 0)
   * - ``hardening_iso``
     - Optional common slope, dimensionless
     - 0
   * - ``flow``
     - Fraction of the full plastic correction, dimensionless
     - 1, allowed range [0, 1]

The old six slots map directly into the two stiffness vectors. Newton's
``joint_qd_start`` still addresses four upstream ROD material slots; it must
not be indexed as a six-element legacy array. Each body still has three
translational and three rotational degrees of freedom.

The old elastic kernel multiplied its damping parameter by the corresponding
stiffness. To reproduce that response, supply the product as the new absolute
damping coefficient. Stiffnesses are discrete joint coefficients: use EA/L,
GA/L, EI/L, and GJ/L when converting continuum rod properties with reference
joint length L. No additional length factor is applied internally.

Two positive bending thresholds, for example (0.10, 0.25, 0), enable
anisotropic bending plasticity while keeping twist elastic. Setting the third
threshold positive explicitly enables torsional plasticity. Setting a
threshold back to zero stops further plastic flow along that axis and retains
its accumulated plastic reference. Zero angular stiffness also disables flow
on the corresponding axis. Stretch and shear remain elastic.

After changing material arrays, call::

    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

This refresh preserves history and captured array identities. The selection
of Cosserat joints is fixed for the lifetime of the solver; changing
``cosserat_enabled`` requires a new SolverVBD.

Cable pile dissipation example
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``python -m cable_sim.examples cosserat_cable_pile`` drops 100 elastic cables,
each with 40 rigid segments, onto a plane with cable self-contact using
Newton's forward CollisionPipeline and VBD contact with persistent friction
history. This demonstration does not record contact adjoints. The example
explicitly sets stretch, shear, bend and twist damping and uses 40 substeps per
60 Hz frame to reduce the contact jitter observed with coarser steps. When
shear or twist stiffness is supplied explicitly,
the upstream builder does not inherit the corresponding damping from stretch
or bend; supply that damping explicitly as well.

Material damping acts on relative deformation and does not remove a cable's
rigid translation. Normal contact damping acts during approach, and friction
acts on tangential motion. Optional external ambient drag supplies the COM
force ``F = -gamma * mass * velocity`` and world torque
``tau = -gamma_rot * I_world * angular_velocity``. Both decay rates have units
of inverse seconds and default to zero. Enable them, for example, with
``--linear-drag 1 --angular-drag 1``. The default settling demonstration uses
material and contact damping with friction. Its coefficients are not measured
material or air-drag properties. The force kernel supports Warp autodiff;
the large interactive example itself runs forward without recording a Tape.

No velocity clamping or sleeping is used. ``--damping-scale 0`` removes all
viscous terms but retains friction and finite-iteration numerical dissipation,
so that comparison is
not a conservative-energy test. CUDA execution captures one physical substep
and copies the output body state into fixed input storage for the next launch.
The forward VBD solver owns its persistent contact and material history.

Save frame-wise measurements and sampled poses with::

    python -m cable_sim.examples cosserat_cable_pile --viewer null --test \
        --require-settled --report runs/pile.json
    python -m cable_sim.examples cosserat_cable_pile --viewer null --test \
        --damping-scale 0 --report runs/pile_viscous_off.json

The report measures translational plus rotational kinetic energy, RMS and
maximum linear speed, RMS angular speed, plane clearance, joint-anchor gap,
and instantaneous ambient dissipative power. Kinetic energy is not total
mechanical energy and may increase during falling as gravity does work.
``--require-settled`` additionally checks that RMS linear speed remains below
1 cm/s and RMS angular speed below 0.1 rad/s throughout the last simulated
second. The geometry check also limits cable-plane penetration to 3 mm and
joint-anchor separation to 1 cm. ``--contact-capacity`` sets the per-body
contact-buffer capacity.
``scripts/visualize_cosserat_pile.py`` renders the saved poses and plots the
measurements without rerunning physics (Pillow, pyglet and matplotlib needed).

Vertical cable drop example
---------------------------

``cosserat_cable_drop`` releases one straight vertical cable with both ends
free above a ground plane. The default length is 1.2 m, capsule radius is
6 mm, and the lowest capsule tip starts 0.8 m above the plane. The rest frames
are vertical; ``--drop-height`` measures capsule clearance, not the center
height of the lowest segment. The default initial horizontal velocity is
0.015 m/s, which breaks exact axial symmetry during impact while preserving
the vertical starting geometry. Set ``--lateral-speed 0`` for a purely axial
release. No endpoint is attached to a kinematic object.

The example shares native forward contact, material controls, plastic modes,
measurements and graph stepping with the cable pile. It defaults to all four
material groups and no plasticity. It uses relative material damping, normal
contact damping, Coulomb friction and optional ambient drag. Its drag defaults
are 4 /s for translation and 128 /s for rotation; these are demonstration
parameters rather than measured air resistance. Sleeping and velocity
clamping are not used. CUDA graph warmup preserves the authored initial
poses and velocities.
The drop uses a native contact stiffness of 10000 N/m and damping of
20 N s/m, configurable through ``--contact-stiffness`` and
``--contact-damping``; the pile retains its previous defaults.

Run interactively or save the actual trajectory for replay::

    python -m cable_sim.examples cosserat_cable_drop
    python -m cable_sim.examples cosserat_cable_drop --drop-height 1.0 --length 1.5
    python -m cable_sim.examples cosserat_cable_drop --disable-stiffness twist --plasticity bend
    python -m cable_sim.examples cosserat_cable_drop --viewer null --report runs/cable_drop.json
    uv run --no-sync --with matplotlib python scripts/visualize_cosserat_pile.py \
        runs/cable_drop.json --output runs/cable_drop_preview

``--require-settled --test`` checks the last simulated second against the same
speed thresholds as the pile. If stretch or shear is disabled, the rod can
separate in that direction; a falling or disconnected collection of segments
is then a different physical model from a connected cable.

Overhand untying example
^^^^^^^^^^^^^^^^^^^^^^^^

``python -m cable_sim.examples cosserat_untie`` manipulates an 80-segment
elastic cable initialized in a loose overhand configuration. Its three
alternating over/under crossings come from cutting a trefoil curve; its
structural rest shape is straight. Gravity is disabled to isolate strand
manipulation. The example uses explicit damping in all six material directions,
capsule barrier contact and smooth static friction. It runs forward without
recording a Tape or validating a manipulation gradient.

The hold/pull primitive is adapted from `BRUCE/HULK
<https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf>`_
and its `public Blender implementation
<https://github.com/priyasundaresan/blender-rope-sim/blob/master/render.py>`_.
Using the capsule poses, the controller traverses from a free end to the first
undercrossing, holds the overpassing segment, and pulls a segment on the knot
side of that crossing. The free tail then follows the pulled strand. Grasp
separation is limited by the intervening cable's material length. Endpoint
spreading removes the remaining loose crossings. These are prescribed,
ideal segment grasps with discrete regrasp decisions; no learned perception,
Franka dynamics, or frictional finger grasp is included in this example.

The success check requires zero projected crossings throughout the final
half-second of a completed manipulation. A decreasing crossing count alone
does not establish success. Every substep measures nonadjacent capsule
clearance and bounds swept motion by translation plus half segment length
times rotation angle. Subtracting both capsules' motion bounds from their
clearance must remain positive. This certifies separation for linear
translation and shortest-arc quaternion interpolation between substep poses,
in addition to the contact solver's collision limiting. Anchor separation
must remain below one cable radius throughout the substeps, keeping adjacent
capsules overlapping. The checks reject uncertified motion rather than
resetting the cable or allowing a visual crossing to conceal an intersection.
They concern this discretized cable, rather than a general knot invariant.

The report also records a regularized geometric crossing measure, following
the midpoint approximation in `DLO-Lab's untying environment
<https://github.com/UMass-Embodied-AGI/DLO-Lab/blob/c5026a9416b03c6bc5186eba13cd4ffd4c0e7796/experiments/envs/env_unknotting.py>`_.
This is a diagnostic, not an integer topological classification. This scene
is a single loose-knot baseline; dense knots, multiple knots, grasp planning
from images, and robot workspace constraints require separate validation.

Record and render the physical trajectory with::

    python -m cable_sim.examples cosserat_untie --viewer null --test \
        --report runs/untie.json
    uv run --no-sync --with matplotlib python scripts/visualize_cosserat_untie.py \
        runs/untie.json --output runs/untie_preview

The adjacent NPZ stores sampled capsule poses. The visualization script
renders those poses without rerunning the solver. ``--no-graph`` selects
eager execution. CUDA capture reuses one substep while reading updated grasp
indices, body flags, base poses and displacements; copying the output state
also carries the Cosserat and friction histories into the next launch.

Dual-Franka pretension and untying
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``python -m cable_sim.examples dual_franka_untie`` is an experimental forward
manipulation scene with two articulated Frankas. Cartesian inverse kinematics
sets joint targets. In the default ``--arm-mode dynamic`` mode, Featherstone
integrates the arm and finger dynamics. ``--arm-mode kinematic`` prescribes the
fourteen arm joints and retains four dynamic prismatic fingers by default. Both modes
receive cable reactions through the same-substep coupling described below. All
cable segments remain dynamic, with no prescribed rope poses or attachments.

Prescribed arms use cubic Hermite joint interpolation within each control
frame, starting from the previous joint position and velocity. Joint limits
are enforced on the sampled trajectory. Finger motion still depends on its
mass, joint damping, limited closing spring force, and cable contact reactions.
The prescribed arm accelerations supply the moving-mount inertia term to the
finger generalized forces; Featherstone supplies the velocity bias terms.
Cable reaction forces do not deflect a prescribed arm. This models an ideal
trajectory-tracking arm, rather than estimating actuator effort or arm compliance.
The coupling defaults to four trials in both modes.
``--coupling-iterations`` overrides this count; the reaction residual is
still checked, and fewer trials do not imply convergence in every contact scene.
The free-frame shortcut restores the trajectory cursor when replaying a rejected
trial. This controller remains a forward example; its discrete planning and
mutable frame state are not an end-to-end differentiated rollout.

The four rubber-tip boxes from the Franka URDF provide the frictional grasps.
``--fingertips slender`` adds a 6 x 3 x 12 mm terminal pad to each prismatic
finger, with its center 30 mm ahead of the stock pad. A thin shaft connects
the terminal pad to the original finger. Terminal pads, shafts, and original
backing pads all participate in cable contact and robot geometry checks.
The attachments add mass and inertia to the articulated finger bodies, and
the inverse-kinematics TCP and saved-pose renderer use the new pad centers.
These dimensions are an initial simulation design, not a reproduction of
published hardware. The use of slim parallel-jaw attachments follows
`SGTM <https://www.roboticsproceedings.org/rss18/p034.pdf>`_; this attachment
does not implement its mechanical cage mode.
Robot gravity is ideally compensated; full arm/table and robot/robot collision
response is not included. Independent checks reject inter-gripper pad overlap
and pad/table penetration. A separate Newton collision pipeline checks the
two robots' URDF collision geometry against each other and the finite tabletop
every control frame and samples planned free-hand joint paths. This rejects
hand, wrist, and cross-arm interpenetration; it is not continuous collision
certification for the full robots. The robots stand on 15 cm risers so a
central grasp does not drive an arm link through the tabletop. The planner
reads the simulated geometry directly rather than
estimating it from images, and its discrete grasp choices are not differentiated.

The 64-segment, 6 mm diameter cable has a straight structural rest shape and an
initial overhand configuration. Its free tails extend to a 36 cm endpoint
separation so two Franka hands fit without overlapping. The unloaded core
retains three diagram crossings. The controller grasps standing sections near
both ends, pulls them apart, then slowly cinches the knot. Cinching stops when
the crossing core is smaller than 40 mm and both end tensions exceed 0.2 N;
``--tighten-span`` is the maximum commanded span. Before proceeding,
the last half-second must maintain a crossing core smaller than 45 mm, at least
two self-contact pairs carrying more than 0.01 N, force on all four pads,
positive end tension, and less than 12 mm distance from each selected material
segment to its gripper TCP. This distance includes the intended vertical grasp
offset and is not a measurement of accumulated slip. Isolated Reidemeister-I
tail curls are removed only for core measurement and grasp planning. The
final check still requires every projected crossing to disappear.
The stiffness parameters describe a compliant
demonstration cable; they are not a calibration to a specific physical cable.

``--no-pretension`` skips the end tightening, cinching and unloading stages.
After passive settling, the authored loose overhand must still have its three
nonlocal diagram crossings and positive capsule clearance. The controller
then starts hold/lift planning directly. Reports record this initial check
separately from loaded-knot validation. The initial lift searches for an
isolated, seated grasp within eight segments of the overpass, with only the
standing hand holding the cable so the other free end can supply slack.
``tight_verified`` remains false.
This diagram check is specific to the authored initial geometry, not a
classifier for arbitrary knots. Final crossing, anchor-continuity, contact and
free-end-separation checks remain unchanged. Success from this loose start
would not establish success from a pretensioned knot. Checkpoints retain the
initial-condition mode and reject a change on resume. For an all-kinematic run::

    uv run --no-sync python -m cable_sim.examples dual_franka_untie \
        --viewer null --device cuda:0 --arm-mode kinematic --finger-mode kinematic \
        --no-pretension --pull-end first --friction-anchor-memory --refine-support \
        --num-frames 1800 --test --report runs/franka_loose_untie.json

If the lifted core has fewer than three nonlocal diagram crossings, the
controller continues with a supported tail handover and endpoint straightening,
following the existing post-pull planning rule. That
planning transition does not replace the final success checks.

The subsequent controller adapts the ground-truth hold/pull actions of
`BRUCE <https://goldberg.berkeley.edu/pubs/CoRL-2020-Untangling-submitted.pdf>`_. It unloads
the end tension, holds and lifts the standing section of an overpassing strand, releases the other hand,
grasps the underpassing strand, and pulls toward the knot side of the crossing.
``--pull-lift`` optionally adds an upward component before direction
normalization, following BRUCE's three-dimensional extraction action.
It defaults to zero: a tested 8 cm component compacted this prepared knot
and increased its crossing count with the distant standing grip.
``--pull-distance`` limits the subsequent stroke.
In the pretensioned-start path, the standing grasp lies at least 18 cm from the
planned extraction point when selected, leaving space for the hands. The
standing grip moves inward and lifts
above its intervening material arc to raise the core off the table. Extraction
grasps sample fingertip orientations and points along the selected segment,
requiring an open approach and a closed pose that excludes unrelated material.
Extraction also requires the cable cross-section to fit within the pad's axial
extent; a distal-corner contact can carry force at rest and peel out during
motion. ``--pull-end first`` reverses the material traversal relative to the
default ``last`` choice. This can assign the extraction to the other robot
when that hand can reach the seated side-grasp orientations.
These geometric candidates still undergo robot reach and path checks. Free
hands also search diagonal finger axes when the cardinal approaches fail
isolation or robot reach, without relaxing the required pad clearances. Free
hands change wrist posture outside the rope, then approach along the selected
finger axis; endpoint grasps use vertical descent.
Refined core and tail grasps use a 32 mm opening for stock pads or a 12 mm
opening for slender pads; initial pretension grasps
and releases use the full 80 mm opening. A distant
grasp is checked with the current and neutral inverse-kinematics seeds,
alternative redundant arm postures, and both equivalent horizontal orientations
of the parallel-jaw hand. The planner checks both the joint move to the hover
and the subsequent Cartesian approach against robot collision geometry before
selecting a posture; a clear hover alone can leave the wrists colliding below it.
Descent checks retain 10 mm between robot collision geometries while permitting
the fingers to approach the table. They also require 2 mm clearance between
the free fingers and every rope segment; intentional contact at the loaded
other hand is excluded. Tail grasps sample oblique orientations when
alignment would press an incoming strand during descent. An accepted isolated
grasp keeps that orientation during spreading. These checks use
the current simulated geometry rather than assuming that a wide opening is
clear. A floor grasp commands 3 mm pad clearance
to allow for dynamic tracking error; substep checks still reject any actual
pad/table overlap. The current strand position is checked again
before descent so settling during the hover does not silently invalidate a grasp.
The selected joint path is rate limited. A loaded hand remains under Cartesian
control during the other hand's approach.
Extraction checks hypothetical closed-pad isolation again using the actual
joint configuration immediately before closure. A rejected pose triggers a
bounded replan on the same material segment; a resumed approach preserves
that material choice. A custom grasp holds its reached Cartesian target
during closure rather than shifting toward a strand that settled during descent.
Lift and extraction actions keep their selected grasp orientations. Chasing the
local segment tangent during these actions can rotate the gripper in response
to small rope fluctuations and alter the manipulation being compared.
The intervening material length limits separation of the two grips. Extraction
paths are sampled for inverse-kinematics reach and robot separation; the
commanded distance is reduced when the proposed path is infeasible.
Before extraction, active friction histories must show both inward pad faces contacting
the selected material segment or its immediate neighbors, with no other
material segments on those faces. The stored contact normal must be within
60 degrees of the inward-face direction after accounting for pair ordering.
Edge and outward-face contacts remain in the raw diagnostics and physical
contact solve; they do not by themselves establish a second pinched strand.
Broadphase candidates alone do not establish
contact. This rejects a gripper that pinches multiple branches and translates
the knot instead of extracting one strand. The same check runs every control
frame during extraction and spreading, so contact loss cannot pass merely
because the original material segment remains near the TCP. Reports include these material
indices for every finger, separately for all contacts and the inward pinch faces.
After extraction, the standing hand retains its support while the other hand
releases and regrips its free tail. Only after both pads establish a single-strand
grasp does the standing hand release and regrip the other tail. This avoids
dropping both grips and creating new folds during the handover. A blocked tip
permits searching inward by at most ten capsules; final success still checks
the actual free ends, not the selected grasp points.
Endpoint spreading follows every extraction and is repeated after the last successful
pull before final validation. The program stops with an explicit failure when
a grasp is lost, the planned action budget is exhausted, or the final checks
cannot establish an uncrossed diagram. This is not a general knot planner or a
validated dense-knot benchmark.
Physical pretensioning has been checked with the stock URDF finger pads;
complete automatic untying of that prepared knot has not yet been validated.
After closure, the controller makes a 10 mm trial pull and pauses before
continuing the full extraction stroke. Both hands must retain opposing
single-strand contacts, and the selected material must follow the measured
TCP displacement with at most 3 mm relative displacement for the default
trial. ``--trial-pull-distance`` adjusts that stroke.
``--stop-after trial`` stops after this bounded check and reports its validation
scope separately from complete untying. A failed extraction
grasp triggers release, retreat, and another isolated grasp while standing
support remains secure, up to ``--max-grasp-retries`` attempts. Loss of
standing support stops the run. This bounded recovery uses the principle of
release and re-position from
`LOKI <https://www.roboticsproceedings.org/rss17/p013.pdf>`_, with simulated
geometry in place of its image-based grasp estimator.

Every substep independently checks swept separation of nonadjacent capsules,
overlap at adjacent joint anchors, conservative actual pad and floor clearances,
inter-gripper pad separation,
and the discrepancy between the articulated finger poses and their cable
collision proxies. The final half-second additionally requires zero crossings
of both the capsule axes and a continuous centerline through averaged shared
anchors, no parallel projected overlaps, a nondegenerate XY projection, and
spread free ends. A change in raw
capsule-axis crossing count alone does not establish untying: elastic joint
gaps can hide a crossing if the shared anchors are omitted.

The default time step is 1/2400 s, with 12 cable iterations and four reaction
coupling iterations. Larger steps can destabilize the partitioned robot/cable
solve under a loaded frictional grasp. This conservative configuration is
intended for investigating manipulation, not real-time control. The closing
spring force is limited by ``--grip-force``; damping also contributes to finger
forces. ``--support-grip-force`` and ``--pull-grip-force`` give the hands
separate spring-force limits during extraction, so reducing extraction force
does not weaken the standing grip. Both default to ``--grip-force``.
The limits are updated through persistent graph inputs when hand roles change.
By default, friction constrains within-step slip with a warm-started
tangential multiplier. ``--friction-anchor-memory`` enables persistent material
anchors for position-level sticking stabilization; finite-iteration drift
can differ between these formulations.
Smoothed plane SDF evaluation uses a geometric series equivalent to its
equally spaced samples, including the witness derivatives at a level capsule.
Free-hand frames may try one reaction-coupling iteration. The result is accepted
only if all six reaction residual components are exactly zero at every substep.
Otherwise both physical states, friction history, and diagnostic accumulators
are restored and the full frame is replayed. Tests compare the accepted and
replayed states bit for bit, including active floor contact. This shortcut does
not change loaded grasp dynamics; ``--no-free-graph`` disables it.

Record just the physically prepared knot, or run the complete controller::

    python -m cable_sim.examples dual_franka_untie --viewer null --test \
        --stop-after pretension --report runs/franka_prepared.json
    python -m cable_sim.examples dual_franka_untie --viewer null --test \
        --report runs/franka_untie.json
    python -m cable_sim.examples dual_franka_untie --viewer null --test \
        --fingertips slender --support-grip-force 3 --pull-grip-force 1 \
        --pull-end first --friction-anchor-memory --report runs/franka_slender.json
    uv run --no-sync --with matplotlib python scripts/visualize_dual_franka_untie.py \
        runs/franka_untie.json --output runs/franka_untie_preview

An independent fingertip check initializes a straight dynamic cable between
nearly closed jaws and performs physical closure followed by the same trial
pull. This checks single-strand force transmission without requiring the knot
planner to acquire the strand from the tabletop. Its report explicitly uses
``straight_strand_grasp_trial`` as the validation scope::

    uv run --no-sync python scripts/validate_franka_fingertips.py \
        --fingertips slender --report runs/franka_slender_grasp.json
    uv run --no-sync python scripts/validate_franka_fingertips.py \
        --arm-mode kinematic --fingertips slender \
        --report runs/franka_kinematic_grasp.json

To use prescribed arms in the knot controller, pass ``--arm-mode kinematic``
to ``python -m cable_sim.examples dual_franka_untie``. Fingers and cable remain
dynamic, including during closure, short-trial validation and grasp recovery.

Adding ``--finger-mode kinematic`` prescribes all eighteen robot joints. Arm
motion uses the same interpolation, and finger opening uses a bounded cubic
trajectory with zero endpoint velocities. Closure is limited by measured
capsule/box clearance and pauses when the previous contact force reaches the
requested grip force. The individual jaw coordinates remain asymmetric when
needed to retain the strand. These are closing-controller targets, not force
limits on a kinematic actuator: contact loads can exceed them during pulling.
The cable remains dynamic and receives moving-pad contact and friction forces.
Since the robot trajectory is prescribed, this mode takes one cable solve per
substep and skips Featherstone stepping and reaction fixed-point iterations.
Reports distinguish these closing targets from dynamic-finger spring limits.
The finger mode is restored from checkpoints without changing cable poses.
Free-hand joint paths are checked against the rope as well as robot geometry;
checking only the final hover and descent can miss a pad sweep during travel.
The robot separation margin for descent and extraction is 5 mm for fully
prescribed robots and 10 mm when finger dynamics can deviate from planned FK.

Use fully prescribed robots for a forward untying trial::

    python -m cable_sim.examples dual_franka_untie --viewer null --test \
        --arm-mode kinematic --finger-mode kinematic --pull-end first \
        --refine-support --friction-anchor-memory --report runs/franka_kinematic.json

``--refine-support`` enables an additional support handover after extraction
when crossings remain and the standing grip is far from the pulled material.
The extraction hand keeps its pinch while the standing hand releases, retreats,
and searches for a closer isolated grasp on the overpassing branch. Opposed
approach axes allow the wrists to remain separated at nearby tool centers.
The new grasp must pass the same robot-path, finger-clearance, contact-isolation,
and trial-pull checks before another extraction. This is a controller option;
it does not prescribe cable motion or guarantee that a knot can be untied.
Its selection and in-progress handover are retained in checkpoints.

Crossing selection checks material separation after applying the knot-side
grasp offset, so offsetting the underpass does not place both grasps on adjacent
material. Pull and spread budgets use the selected fractional material
locations, rather than capsule centers. Endpoint spreading stays below that
intervening rest length even when an inaccessible terminal segment requires
an inward tail grasp; final validation still measures both physical free ends.
The endpoint search covers at most one third of the cable, capped at twenty
capsules, and tries several isolated material locations when the nearest
candidate has an obstructed robot descent. A descent invalidated by settling
triggers a fresh tail search while retaining the loaded other hand. An
uncrossed diagram with insufficient free-end separation requires another
endpoint spread rather than proceeding to the final hold.
During a full extraction, an instantaneous anchor gap above 70 percent of the
cable radius or projected net gripper tension above 0.8 N stops the stroke and
starts the usual support/tail handover. This leaves headroom below the hard
anchor-continuity check when a prescribed robot encounters a jammed knot;
it does not increase the allowable anchor gap or force the knot open.
The lift planner also tries outward standing-hand offsets within the same
material-arc constraint when the central, high support target is unreachable.
If those near-taut targets exceed robot reach, it tries shorter lifts within
the same arc-length bound. Slack material therefore does not force a tall
commanded lift; every candidate still undergoes the full robot path check.

Reports contain the measurements, an explicit final validation result and
failure reason, and adjacent sampled-pose NPZ files. Completing the motion
program alone does not mark a report successful. Phase
checkpoints allow continuing with ``--resume <checkpoint.npz>`` using matching
physical parameters. The renderer reconstructs the actual URDF body poses
and the selected fingertip attachments. A checkpoint restores its hardware
selection automatically and rejects a requested hardware change; a stock
grasp cannot be resumed as if it had already been made with slender fingers.
The arm mode and coupling count are also saved. An explicit ``--arm-mode``
override changes the subsequent arm dynamics without repositioning bodies or
clearing plastic/friction history. An older checkpoint defaults to dynamic arms.
The renderer works
without rerunning physics. ``--no-graph`` selects eager substep execution.
Checkpoints record segment lengths and robot mounting height, and reject a
different cable geometry or mounting height.
They also retain the chosen material traversal unless ``--pull-end`` overrides it.
Older short-tail checkpoints additionally require ``--legacy-geometry``.

Dahl internal friction
----------------------

Cosserat joints accept Newton's existing ``vbd:dahl_eps_max`` and
``vbd:dahl_tau`` scalar material attributes. Both default to zero; positive
values enable angular internal friction independently of plasticity and
external contact friction. These reuse the existing Dahl authoring names;
their Cosserat interpretation and history are experimental.

``dahl_eps_max`` is an angular amplitude [rad]. On each enabled bending or
twisting axis, the friction moment envelope is its resolved angular stiffness
times this amplitude [N m]. ``dahl_tau`` is the transition angle [rad].
The two bending stiffnesses and twist stiffness give separate envelopes even
though the two Dahl parameters are shared per joint. Disabled angular
material groups contribute no Dahl moment. Stretch and shear are unaffected.

For one axis, let ``delta`` be the change in total joint angle since the
previous accepted step, ``s_old`` its committed friction moment and ``s_max``
its envelope. The implementation reuses Newton's scalar exponential Dahl
update, selecting direction ``d`` from ``delta`` with the previous increment
as the fallback inside Newton's 1e-6 rad direction deadband::

    s = d * s_max + (s_old - d * s_max) * exp(-d * delta / tau)

The Cosserat solve evaluates this trial moment at each candidate configuration
and includes its branch tangent in the local angular matrix. Every trial
starts from the same committed history; only the final accepted configuration
advances the history. Unlike the upstream DER solve's frozen moment and
approximate tangent, this uses the exponential trial response and its local
derivative during the solve. DER and Cosserat also have different bending
coordinates, so their calibrated parameters need not be interchangeable.
Plastic return still runs once per physical step and uses its own angular
reference; Dahl follows total bending/twist motion, independently of that return.

Out-of-place and explicit native-contact modes store moments in
``state.vbd.cosserat_dahl_stress`` [N m], previous increments in
``cosserat_dahl_increment`` [rad], and the baseline marker in
``cosserat_dahl_initialized``. The latter is internal floating storage for
checkpoint replay, with values zero or one. Save these arrays together with
rotation/plastic history. A fresh history starts stress-free at the input
pose. Selected-world reset clears the memory. Disabling a joint, an angular
axis, or its Dahl parameters clears its corresponding moment on the next
step. The implicit native forward path uses ``solver.rod_dahl_stress`` and
``solver.rod_dahl_increment`` instead.

The full and frozen-contact policies differentiate Dahl material/state
dependencies, including ``model.vbd.dahl_eps_max`` and ``model.vbd.dahl_tau``;
frozen-contact only freezes external contact derivatives. Checkpoint rollouts
and CUDA-captured steps retain the same material history. After changing Dahl
authoring, notify ``JOINT_DOF_PROPERTIES`` before recording/capturing a rollout;
recapture graphs when enabling/disabling Dahl changes the selected computation.

For example, enable bending plasticity with angular internal friction::

    python -m cable_sim.examples dual_franka_rope_bending --plasticity bend --dahl-eps-max 0.03 --dahl-tau 0.05

The same two flags are available in the pile, drop and untying demos. Set
``--dahl-eps-max 0`` to disable it. These values demonstrate the interface;
cyclic material measurements are needed to calibrate a particular cable.
``scripts/validate_cosserat_dahl.py`` exports bending and torsional loading
curves and checks hysteresis, stress bounds, and rate independence.

Strain and plastic update
------------------------

The angular strain separates bending from continuous torsion. Let q be the
relative anchor quaternion aligned with its rest orientation, q_b its swing
rotation, and q_t a rotation about the parent material z axis. The factorization
q = q_b q_t gives two bending angles from the x and y components of log(q_b)
and one twist angle from q_t. These three components are in radians, in
[bend1, bend2, twist] order; they are discrete joint angles, not curvature in
inverse metres. A yield curvature must be multiplied by the reference joint
length before use as ``yield_angles``.

Only the scalar twist angle is unwrapped: its equivalent angle nearest the
previously accepted twist is selected. Turning through pi, 2*pi and subsequent
full revolutions does not reverse the torsional strain or create a false plastic
increment. Bending uses a bounded local logarithm. Material forces and damping
use the exact Jacobian of these separated coordinates. Pure-axis responses
retain their angular stiffnesses; mixed finite bending/twist uses this new
strain measure rather than the former three-component rotation logarithm.
There is no additive integration of three-dimensional elastic rotation
increments. Within a fixed winding branch, elastic strain depends on the
current configuration, so changing the loading path does not change that strain.

A swing that reverses the material z axis has no unique twist decomposition.
Configurations with q_z**2 + q_w**2 below 1e-6, and sampled jumps of more than
pi in the bending coordinates, are rejected. This is a local spatial-resolution
boundary, not a restriction on overall cable rotation or the number of twist
turns. Use shorter segments to resolve sharp folds and adequate substeps to
resolve motion. Eager steps raise ``ValueError``; captured steps latch the error
until ``solver.check_cosserat_status()`` is called after the graph launch.
Discard outputs from a rejected step or graph and restore the pre-step
state and material history. Native solver-owned histories require an explicit
snapshot; rejection does not roll back writes automatically.

With angular material enabled, history advances once per accepted step even
when plasticity is disabled. Nonlinear iterations and robot coupling trials
read the fixed input history. Plastic reference angles are subtracted from the
separated strain vector before the constitutive return.

Let e be the trial elastic angle vector, p the stored plastic angle
vector, alpha the accumulated norm of plastic increments, and alpha_i their
accumulated absolute component on axis i. Enabled axes have ellipsoid radii
Y_i = y_i + H alpha + H_i alpha_i, where y_i is the initial threshold, H the
optional common hardening slope, and H_i the directional slope. The local
return retains the old non-associated radial flow. It solves for a correction
fraction against the ellipsoid expanded by that same plastic increment, then
updates p, alpha, and alpha_i together. Full flow returns to that updated
surface. ``flow`` between zero and one under-relaxes the correction and may
leave the state outside the surface; it is not a rate in inverse seconds.

Material history stays fixed throughout the VBD body/color iterations. One
update runs after the final poses are available. ``solver.rod_plastic_strain``
stores p, ``solver.rod_plastic_measure`` stores alpha, and
``solver.rod_plastic_measure_axes`` stores alpha_i.
``solver.rod_rotation`` stores the accepted [bend1, bend2, continuous twist]
angles used for torsional branch continuation. These arrays are indexed by joint and are empty when no
Cosserat joints are enabled. Episode snapshots
must copy all four arrays; references to these mutable arrays are not
snapshots. ``solver.reset`` clears their selected-world entries, including
globals through the final world-mask slot. Disabled joints retain history.
These solver-owned arrays apply to models without gradients and without
``cosserat_self_contact``. The out-of-place mode uses the State-owned history
described below; solver-owned arrays are
not a snapshot of a differentiable trajectory.

Differentiable simulation
------------------------

Finalize with ``requires_grad=True`` to select the differentiable Cosserat
path in :class:`~cable_sim.solvers.SolverVBD`. All joints must be enabled for
Cosserat material selection, although ``joint_enabled`` may disable individual
joints. This path supports rigid cable models, including multiple worlds and
kinematic tool bodies. It rejects particles, mixed joint models, externally
generated Contacts, collision pipelines, Control objects, and mimic constraints.
Opt into the capsule self-contact mode described below to include contacts.
Prescribed world-frame forces and torques enter through ``state_in.body_f``.
Moving tools use the experimental ``kinematic_targets`` input described below.
CUDA graph capture is not supported.

Without self-contact, the discrete step uses the same material forces, local
six-dimensional solve, color order and iteration count as forward Cosserat VBD. It differentiates
the executed finite number of iterations, not a converged global equilibrium.
Every color writes a new pose array. The local matrix solve uses a custom
adjoint that differentiates both its matrix and right-hand side, including
the angular regularizer. Torsion follows its stored scalar branch through
half and full turns; branch-selection boundaries have piecewise derivatives.
Bending must stay within the admissible swing chart described above.
Plastic return differentiates the scalar consistency
equation at its root. It does not differentiate bisection branch decisions.
The shared rotation logarithm uses its limiting derivative at identity.

Without static friction, the evolving state comprises ``body_q``, ``body_qd``, and four
JOINT-frequency custom State arrays:

.. list-table::
   :header-rows: 1

   * - State array
     - Meaning
   * - ``state.vbd.cosserat_plastic``
     - Plastic angle vector [rad], in [bend1, bend2, twist] order
   * - ``state.vbd.cosserat_measure``
     - Accumulated norm of plastic increments [rad]
   * - ``state.vbd.cosserat_measure_axes``
     - Accumulated absolute increments on each axis [rad]
   * - ``state.vbd.cosserat_rotation``
     - Accepted [bend1, bend2, continuous twist] angles [rad]

These arrays are registered by ``SolverVBD.register_custom_attributes`` and
created by ``model.state()``. ``solver.step`` leaves its input state unchanged.
``solver.reset(state, flags=0)`` clears that state's plastic, rotation and
enabled contact history while preserving its poses and velocities; world
masks retain their usual meaning.
Forces are per-step inputs and are not copied to the output state.

Create a separate output state for every step recorded on one Tape. Allocate
these states before recording, and do not reuse an earlier state as an output
until backward has completed::

    model = builder.finalize(requires_grad=True)
    solver = SolverVBD(model, iterations=10, rigid_compliant_alm=True)
    states = [model.state() for _ in range(21)]
    tape = wp.Tape()
    with tape:
        for step in range(20):
            # Optionally launch a differentiable kernel to set states[step].body_f.
            solver.step(states[step], states[step + 1], None, None, 1.0 / 240.0)
        # Launch a scalar loss kernel on states[-1] here.
    # tape.backward(loss)

Material arrays on ``model.vbd`` remain the gradient-bearing parameters.
Coefficients using the -1 inheritance sentinel are resolved on the device
inside each step, preserving gradients to ``model.joint_target_ke`` and
``model.joint_target_kd``. Explicit coefficients receive their own gradients.
Initial poses/velocities, plastic history, external wrenches, directional
stiffness/damping, positive yield thresholds, hardening and flow are covered
by gradient tests. Parameters must stay in their documented admissible domain
and remain unchanged between recording and backward. Model construction and
changes to discrete topology, axis activation, or body flags are not
differentiated.

Yield activation, absolute-value history increments and rotation-branch
selection are piecewise differentiable. Tests compare derivatives away from
their switching surfaces; no unique derivative is claimed exactly at yield,
zero absolute-value arguments, coefficient bounds, or equal-distance choices
between twist branches. With valid continuation history, torsion passing
pi or a full turn is not a switching surface. Antiparallel bending is rejected. The default zero torsional threshold keeps twist
elastic. A positive third
threshold enables optional torsional plasticity in this mode as well.

Checkpointed rollouts
~~~~~~~~~~~~~~~~~~~~

For longer trajectories use ``solver.rollout``. Call it outside a Tape scope
and pass the inactive tape explicitly; record the terminal loss afterward on
that same tape::

    initial, final = model.state(), model.state()
    tape = wp.Tape()
    solver.rollout(
        initial, final, steps=1000, dt=1.0 / 240.0,
        checkpoint_interval=16, tape=tape,
    )
    with tape:
        # Launch a scalar loss kernel on final here.
        pass
    # tape.backward(loss)

``body_forces`` optionally supplies a ``wp.spatial_vector`` array with shape
``(steps, model.body_count)``. Its gradients propagate through every substep.
When omitted, ``initial.body_f`` is applied at every substep. The final state
contains poses, velocities, all three plastic history arrays and the rotation
continuous twist history; joint
coordinates and output forces are not updated. An omitted tape runs only the
forward trajectory.

The callback restores a complete segment-start state, replays its steps under
a temporary Tape, and propagates the segment-start adjoints into the preceding
segment. Shared material and control gradients accumulate across all segments.
No history is detached. ``tape.zero()`` clears the recorded input, output,
material and control gradients for repeated optimization passes. Intermediate
losses can be expressed by chaining multiple rollout calls and recording
losses on their destination states.

Only checkpoint states and one replay segment's iteration buffers need remain
live. This trades an additional forward replay for less retained memory. It
does not eliminate the sequential time integration or guarantee faster
execution. This first version uses eager dispatch and allocates temporary
arrays; the validation script reports that overhead rather than CUDA-graph
timings. Warp's `checkpointing example
<https://github.com/NVIDIA/warp/blob/v1.17.0/warp/examples/optim/example_fluid_checkpoint.py>`_
uses the same restore/replay/adjoint-transfer pattern. See also Warp's
`differentiability guidance
<https://github.com/NVIDIA/warp/blob/v1.17.0/docs/user_guide/differentiability.rst>`_
for the requirement to preserve values needed by backward.

Differentiable capsule self-contact
-----------------------------------

.. experimental::

   ``SolverVBD(cosserat_self_contact=True)`` enables capsule self-contact
   and SDF environments for Cosserat rods. It uses the same out-of-place implementation with
   or without ``requires_grad=True``. Plastic history resides in the State
   in either case. This is a runtime solver option; shape authoring reuses
   the existing Newton geometry, filtering and material attributes.

Author positive capsule radii, positive ``gap`` and ``ke``, and nonnegative
``kd`` and ``mu``. For example::

    cfg = builder.ShapeConfig(
        ke=300.0, kd=0.05, mu=0.4, gap=0.006,
    )
    builder.add_shape_capsule(
        body, radius=0.014, half_height=segment_length / 2, cfg=cfg,
    )
    # Add Cosserat joints, color and finalize the model as above.
    solver = SolverVBD(
        model, iterations=8, rigid_compliant_alm=True,
        cosserat_self_contact=True, friction_epsilon=0.005,
    )

Call ``step`` with ``contacts=None`` or use ``rollout`` as above. The mode
builds its own contact candidates, honors world/group/pair filtering,
and excludes pairs on the same body and pairs with no dynamic body.
Connected-body exclusions come from the builder's joint collision filters.
Dynamic collision shapes must be capsules. World-fixed and kinematic
capsules and the SDF environments below are supported. Mixing global dynamic bodies with
world-specific dynamic bodies is rejected. Geometry topology, filters and
body mobility must remain unchanged after solver construction.

For centerline distance :math:`d`, radii :math:`r_a,r_b` and shape margins
:math:`m_a,m_b`, the surface gap is :math:`g=d-r_a-r_b-m_a-m_b`. The activation
distance :math:`h` is the sum of the two shape gaps. Normal elastic contact
uses :math:`E(g)=-k(g-h)^2\log(g/h)` for :math:`0<g<h`, and zero otherwise.
Here :math:`k` is the arithmetic mean of the shape stiffnesses, in N/m.
The damping and friction coefficients also use arithmetic means. Damping
acts only on approaching contact points, with a squared activation weight.
By default, regularized Coulomb friction opposes tangential relative velocity, including
rotation, with ``friction_epsilon`` in m/s. Both bodies use a shared force
application point so pair friction preserves angular momentum.

The local VBD matrix uses a positive-semidefinite approximation. Its friction
block lags the regularized speed, retaining curvature along the slip direction
to reduce overshoot when a tool starts moving. The friction force is unchanged.
Autodiff
differentiates the actual finite iteration algorithm, including this matrix,
closest points, normal directions, friction and geometry parameters. Same-color
self-contact couplings use the previous color snapshot (a Jacobi update).
The implementation does not claim a converged global IPC equilibrium.

Pose updates start at the feasible input state, using the inertial prediction
as their target. Each color update is limited by conservative advancement
over a linear translation and shortest-path spherical quaternion interpolation.
The distance bound includes rotational motion of the capsule endpoints.
Sixteen advancement iterations preserve ten percent of the pair's
starting clearance in exact arithmetic. Exhausting that budget shortens
progress instead of accepting an unchecked remainder. A final sweep also
limits the direct interpolation from the physical substep's input to output.
The limiting pair is selected per world. Its advancement arithmetic remains
on Tape, including when the motion limiter is active. Separate fraction arrays
preserve each iteration for backward without expanding all SDF evaluations
into one large generated kernel.

Input states must have positive conservative clearance for every unfiltered pair;
initial intersections or insufficient SDF clearance raise an error. Swept candidates are never silently
discarded: increase ``rigid_body_contact_buffer_size`` if candidate capacity
is exceeded. This capacity counts candidates per movable capsule, including swept
bounds, rather than only contacts with nonzero force.

The motion bound protects the modeled capsules, within floating-point accuracy.
It is not a certificate for an independently reconstructed continuous cable
surface: rod discretization and joint geometry must cover that surface.
There is no adaptive subdivision or full IPC line search. The default
low-speed friction regularization permits creep; the optional static friction
mode below instead solves a projected tangential constraint. Closest
feature changes, parallel segments and limiting-pair switches can introduce
nonsmooth derivatives. Large rotations use the shortest quaternion path;
substeps must resolve the intended motion. These limits matter for tight knots.

Candidates are regenerated and sorted during checkpoint replay. The default
smooth friction mode has no cross-step friction history; static friction stores
its history explicitly in State. ``rollout`` also accumulates and clears
gradients of shape transforms, scales, margins, gaps and contact materials.
For multiple worlds, Newton's segmented sweep-and-prune (SAP) searches each
world separately, including its interactions with global static obstacles.
A single world uses a refitted BVH. Bounds and search scratch buffers are
reused; the integer neighbor lists retained by Tape remain immutable. Static
obstacles do not accumulate a neighbor list across worlds, so a shared ground
does not consume one capsule's capacity for the entire batch. Overflow checks
still synchronize in eager execution. ``SolverVBD.step`` also supports CUDA
capture after an eager warmup initializes the contact BVH. After each graph
launch, call ``solver.check_cosserat_status()`` outside capture. This checks
and clears latched invalid targets, candidate overflow and initial penetration;
later successful queries in the same graph do not erase earlier errors.
The cable-only ``SolverVBD.rollout`` remains an eager checkpoint interface.
Conservative advancement evaluates its sixteen forward updates in one kernel,
retaining all intermediate fractions. Reverse AD processes those saved updates
in their original reverse order, including geometry and motion-bound derivatives.
During adjoint replay, pairs with exactly zero output adjoints skip their
geometry evaluation. This uses the sparsity of the per-world limiting pair;
it does not remove any nonzero contribution or change candidate discovery.
With fixed contact-model arrays, a single reverse-sweep kernel processes the
saved sixteen fractions and accumulates pose and motion-bound adjoints. When
contact-model arrays require gradients, the general per-update adjoint path
retains those parameter derivatives.
Dense within-world contacts can still require quadratic work. Benchmark
contact-rich scenes separately from contact-free rollouts; the earlier timings
do not apply to this mode.

The barrier and conservative-advancement design follows ideas from
`C-IPC <https://ipc-sim.github.io/C-IPC/>`_ and
`Rigid IPC <https://ipc-sim.github.io/rigid-ipc/>`_. This Warp implementation
retains the existing Cosserat VBD iteration and is not a port of either solver.

SDF environments
^^^^^^^^^^^^^^^^

The contact mode accepts infinite planes, spheres, boxes, ordinary cylinders,
and meshes with authored SDFs. These environment shapes may be fixed in the
world or attached to a fixed or kinematic body. Finite planes and barrel cylinders are
rejected. Use a box for a finite platform. Analytic environments work on CPU
and CUDA; mesh SDF construction and use currently require CUDA.

Use ordinary shape material parameters, with positive ``gap`` and ``ke``::

    cfg = builder.ShapeConfig(ke=300.0, kd=0.05, mu=0.4, gap=0.006)
    builder.add_shape_plane(width=0, length=0, cfg=cfg)

For a mesh, author its SDF through the existing mesh API before adding it::

    mesh = newton.Mesh.create_box(0.25, 0.25, 0.04, duplicate_vertices=False)
    mesh.build_sdf(device="cuda:0", max_resolution=32, texture_format="float32")
    builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)

The solver snapshots the authored texture field into a continuous trilinear
grid. Grid values remain fixed, while interpolation weights and the interpolated
gradient are explicit Warp arithmetic. This differentiates both the contact
distance and normal with respect to pose and positive runtime scale; it does
not differentiate SDF construction or source mesh vertices. Shared SDFs reuse
one snapshot. Each grid is limited to 2.2 million samples, and its outer boundary
must be strictly positive. Lower the authored resolution or increase construction
padding if these checks fail. Rebuild the solver after replacing SDF geometry.

Plane and sphere contacts minimize distance along the capsule centerline
analytically. Other fields sample ``cosserat_sdf_samples + 1`` centerline points
(16 intervals by default). For segment length :math:`\ell`, interval count
:math:`n`, and a field Lipschitz bound :math:`L`, subtracting
:math:`L\ell/(2n)` from the smallest sampled value bounds the unsampled centerline.
The bound is one for analytic fields. For mesh grids, it is computed from grid
edge differences, including exterior extrapolation. It also scales the motion
bound in conservative advancement. The contact force includes the field gradient
magnitude; the field value itself is not divided by :math:`L`.

This defines a conservative centerline test against the radius-offset field.
Its clearance includes both shape margins. Coarse centerline sampling can cause
early contact or reject an otherwise separated initial configuration; increase
``cosserat_sdf_samples`` or shorten rod segments to reduce that allowance.
Voxel discretization, baked distance/sign errors and nonuniform mesh scaling
also affect geometric accuracy. The checks protect the represented offset field,
not the original triangle surface. Check mesh resolution and inside/outside
signs for the intended obstacles. Sample-selection and voxel-boundary changes
are piecewise differentiable. Moving rigid obstacle poses are supported through
``kinematic_targets``; deforming SDFs are not supported.

Environment fields are tested against movable capsules in their world, without
spatial culling of environment pairs. Cost therefore also grows with the number
of environment objects per world. This is intended for a small set of obstacles,
such as a floor and fixtures around a knot. It does not replace a general
scene-wide SDF collision pipeline.

The need to search along elements rather than testing only their endpoints is
discussed in `Macklin et al., Local Optimization for Robust Signed Distance Field
Collision <https://mmacklin.com/sdfcontact.pdf>`_. This implementation uses an
explicit sampling allowance instead of their local optimization method.

Moving grippers
^^^^^^^^^^^^^^^

.. experimental::

   The ``kinematic_targets`` keyword on ``SolverVBD.step`` and
   ``SolverVBD.rollout`` supplies differentiable target world poses for the
   out-of-place Cosserat mode. Translations are in metres and rotations are
   XYZW quaternions, normalized internally. These are runtime trajectory inputs;
   tool geometry, materials and kinematic flags reuse existing model authoring.

Create each finger with ``builder.add_link(is_kinematic=True, ...)`` and attach
capsule shapes or any supported SDF shape. The tool links need no joints.
``add_body`` creates a FREE joint, which this restricted Cosserat mode does not
accept. For multi-world models, put each world's fingers in its world template.
Global kinematic target bodies mixed with world-local rods are rejected because
one shared tool cannot follow different worlds' contact-limited motions.

For one step, provide a contiguous transform array of shape ``(model.body_count,)``::

    # Allocate targets on model.device. Fill the kinematic entries with desired
    # end-of-step poses; entries for dynamic bodies are ignored.
    targets = wp.array(target_poses, dtype=wp.transform,
                       device=model.device, requires_grad=True)
    with tape:
        solver.step(state_in, state_out, None, None, dt,
                    kinematic_targets=targets)

For a checkpointed trajectory, provide ``(steps, model.body_count)`` transforms::

    solver.rollout(
        initial, final, steps=steps, dt=dt, checkpoint_interval=8,
        kinematic_targets=trajectory, tape=tape,
    )

The input state's tool poses are the start of the step. Do not overwrite them
with targets before stepping: doing so erases the motion needed by contact
and friction. Omitting targets holds each tool at its input pose. The output
velocities are computed from the realized pose changes, including rotation.
Targets, geometry and material arrays must remain unchanged until backward.
Checkpoint replay accumulates target gradients and ``tape.zero()`` clears them.

Each color update proposes tool targets together with the rod update. The
existing per-world conservative advancement limits both along the same path,
including a final check of the complete physical substep. For a moving SDF,
the motion bound uses capsule speed in the obstacle's rotating frame. This
also handles rotation of infinite planes. The realized tool poses in
``state_out.body_q`` can stop short of the commands; inspect that discrepancy
and use smaller substeps or more iterations as needed. Infeasible commands
are not imposed through the cable. This is a finite-iteration target-following
scheme, not an exact Dirichlet boundary solve. Rigid IPC's
`boundary-condition treatment <https://ipc-sim.github.io/rigid-ipc/assets/rigid_ipc_paper_350ppi.pdf>`_
instead uses augmented Lagrangian terms and a convergence test for prescribed
motion. The implementation here retains the existing VBD update.

Two fingers grasp by closing around the cable and transmitting motion through
normal contact and friction. Opening separates the fingers and releases the
cable. There is no automatic grasp-point selection. The default smooth friction
law can creep under load; enable static friction below to retain sticking
contact anchors. Contact is evaluated for pairs with a dynamic capsule,
so tool-tool and tool-fixed-environment collisions are outside this mode.
Robot joint dynamics, force-controlled grippers and deformable fingers are
also outside this interface. Gradients are piecewise derivatives of the
executed solve; contact-free approach motions can have zero cable-loss gradients.

Run the public close/lift/release validation, including a zero-friction
comparison and checkpoint-gradient check::

    uv run --no-sync python scripts/validate_cosserat_gripper.py --device cuda:0

It writes a JSON report and an NPZ containing commands, realized poses and
trajectory gradients. ``--worlds`` repeats the scene in coincident independent
worlds. This demonstration uses capsule fingers and six cable segments.

Static friction
---------------

.. note::

   ``cosserat_static_friction`` is experimental and defaults to ``False``.
   It requires ``cosserat_self_contact=True`` and supports capsule self-contact,
   fixed environments and moving tools, including the supported SDF shapes.

Enable it when a grasp or knot must support a tangential load at rest::

    solver = cable_sim.solvers.SolverVBD(
        model, iterations=8, rigid_compliant_alm=True,
        cosserat_self_contact=True, cosserat_static_friction=True,
    )

This mode uses an augmented Lagrangian tangential constraint with projection
onto the Coulomb disk. It follows the contact construction described in
Section 3.2 of `Augmented Vertex Block Descent
<https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf>`_,
including retention of sticking material points. The default projection rounds
the Coulomb corner as described below. The normal response remains the existing cable barrier.
This is not an implementation of the paper's complete solver.

Each active pair stores two body-local material anchors and a tangential
multiplier. Let :math:`u` be the anchors' relative displacement projected into
the current contact tangent plane, :math:`\lambda` the stored multiplier in
that plane, and :math:`\rho` a positive tangential penalty. Write
:math:`R=\mu F_n` for the friction limit, where :math:`F_n` is the normal force
magnitude including approaching damping and :math:`\mu` is the mean of the
shape coefficients. With the projection :math:`P_{\epsilon,R}` defined below,
the force on the first shape and the relaxed multiplier update after each
color sweep are

.. math::

   z=\lambda+\rho u,\qquad f_t=-P_{\epsilon,R}(z),\qquad
   \lambda\leftarrow\tfrac12\lambda+\tfrac12 P_{\epsilon,R}(z).

Both sticking and sliding use this same friction coefficient. The
penalty is the larger of the mean contact stiffness and the effective
translational mass divided by the squared time step, multiplied by the contact
activation weight described below. Kinematic bodies do not contribute inverse
mass. Both sides apply each tangential force at the same world point.

The experimental ``cosserat_friction_smoothing`` parameter is the dimensionless
half-width :math:`\epsilon`, defaulting to 0.05. The rounded projection preserves
the vector exactly for :math:`\|z\|\leq(1-\epsilon)R`, saturates at magnitude
:math:`R` for :math:`\|z\|\geq(1+\epsilon)R`, and uses a quadratic radial join
with continuous first derivatives between them. Its maximum force reduction
relative to the hard projection is :math:`\epsilon R/4`. Thus the default
changes the force by at most 1.25 percent of the Coulomb limit, and never
exceeds that limit. The transition band permits small slip; exact sticking
is retained below the band, subject to solver residual. Setting the parameter
to zero selects the nonsmooth projection and hard history matching.

The local matrix retains a positive-semidefinite tangent metric. It also adds
an isotropic contact block with coefficient
:math:`\beta\mu F_n/h+\beta^2\mu^2 k_n w`, where :math:`h` is the pair activation
distance, :math:`k_n` is the existing normal stiffness, :math:`w` is the activation
weight, and :math:`\beta` is the derivative of the projected tangent-force
magnitude with respect to its Coulomb bound. This sensitivity is zero in the
sticking interior and one in sliding. The block stabilizes the normal-to-tangent
coupling without penalizing sticking motion that does not depend on the bound.
The force law is unchanged by this matrix term; it vanishes with contact or
zero friction. The force, matrix and relaxed multiplier
updates are all differentiated. There is no detached normal force or gradient
clipping. This does not establish global convergence for arbitrary contacts.

Sticking contacts retain their anchors across time steps. At the end of a
step, a tangential return :math:`(z-P_{\epsilon,R}(z))/\rho` moves the two
anchors by equal and opposite half-increments. The multiplier is projected
into the final friction disk. This replaces the former all-or-nothing jump
to the geometric witness, which could change the friction lever arm abruptly
at incipient sliding.

The experimental ``cosserat_friction_anchor_memory=False`` option instead
constructs the anchors at the beginning of each physical step. It constrains
the tangential displacement within that step, equivalent to a velocity-level
sticking constraint, and retains the projected multiplier as a warm start.
This avoids accumulating position error in the contact constraint across
steps. It uses the same rounded Coulomb disk and can support a static load
without a prescribed creep velocity. With finite iterations it can accumulate
holding drift, so the option must be checked against the desired holding
accuracy. The initial geometry and multiplier remain on the differentiation
graph. The default is ``True``, preserving the persistent-anchor formulation.

For fully activated contacts with positive smoothing, history is retained exactly for normal alignment
above 0.75 and witness displacement below half the pair activation distance.
Cubic ramps fade it to zero at alignment 0.5 or displacement equal to that
distance. Another cubic ramp establishes contact confidence and tangential
penalty over the outer ``cosserat_friction_smoothing`` fraction of the normal
activation region. This prevents an almost force-free contact from locking
in a different anchor merely because it appeared a frame earlier. Fully
separated or zero-friction contacts have no active history. There is one
anchor pair per shape pair, not a distributed contact patch or independent
torsional friction constraint.

The additional state is stored in flat ``state.vbd.cosserat_friction_*``
arrays: integer ``partners`` and four vector arrays named ``multiplier``,
``anchor_a``, ``anchor_b`` and ``normal``. The normal's magnitude carries
contact confidence; its direction is in the first body's local frame.
The first step or
``solver.reset(state, flags=0)`` allocates these arrays lazily. Reset clears
the selected worlds' history while preserving poses and velocities. To copy
a warm state using ``destination.assign(source)``, first initialize the
destination's buffers with ``solver.reset(destination, flags=0)``. Checkpoint
rollouts preserve the partner identities and carry all four floating-point
history arrays and their adjoints. Each iteration writes separate arrays for
backward replay, so input history values are not overwritten.

Storage per state is proportional to the number of supported collision shapes
times ``rigid_body_contact_buffer_size``. Each color remaps history through
the sorted candidate lists; each sweep also updates the multiplier. Static
friction therefore adds history storage and kernel launches. Checkpointing
limits retained iteration history, at the cost of recomputing it in backward.

The finite iteration count controls the remaining sticking residual. Check
iteration and time-step convergence when holding errors matter; increasing
iterations alone cannot repair an unstable iteration. The rounded Coulomb
map and history transitions have continuous first derivatives within a fixed
geometric contact configuration. Closest-feature changes, broad-phase pairing,
normal damping and motion-limiter selection can still be nonsmooth. This is
not an everywhere-smooth simulation or a guarantee of an exactly converged
static equilibrium. ``friction_epsilon`` controls only
the default velocity-regularized mode, not this static constraint.
Long trajectories can be sensitive to contact switches and poorly conditioned
adjoints. Checkpoint agreement verifies replay consistency; it does not establish
agreement with finite perturbations that cross those switches.

Run a close/lift/hold/release trajectory with checkpoint-gradient comparison::

    uv run --no-sync python scripts/validate_cosserat_gripper.py \
        --device cuda:0 --worlds 8 --static-friction --hold-steps 120 --check-gradients

The report separates total hold displacement from displacement during the last
half of the hold, so initial settling is distinguishable from sustained creep.
``--check-gradients`` also compares lift and opening controls with central
differences at two perturbation sizes and fails if they disagree. This checks
trajectory derivatives independently of checkpoint replay. Very small finite
differences remain limited by single-precision arithmetic.

The transition changes were motivated by a 160-step close/lift/hold/release
regression. The original implementation could move a material anchor by
1 mm when the input slip changed by only 0.2 micrometers. It also discarded
history at a hard witness cutoff and established anchors at nearly zero
contact force. Independently, the local friction iteration amplified tiny
sideways perturbations as the iteration count increased. The validation
therefore checks history continuity, force derivatives at both rounded joins,
long-horizon control differences, static holding and checkpoint replay.
Contact mollification is also studied in `ADD
<https://arxiv.org/abs/2007.00987>`_; the distinction between smoothing and
lagged friction errors is analyzed in `Implicit frictional dynamics with soft
constraints <https://arxiv.org/abs/2211.10618>`_. Neither reference establishes
correctness of this finite-iteration implementation; the local tests and
trajectory checks are required separately.

Dynamic cube-edge penetration benchmark
--------------------------------------

``scripts/validate_cable_cube_edge.py`` places a sharp fixed cube in
``[0,a] x [-a/2,a/2] x [-a,0]`` and routes a cable around the middle of the
``x=z=0`` edge. The endpoint chord crosses the cube interior. The initial
polygon is verified against the exact box distance with the cable radius
subtracted; checking only its vertices is insufficient.

The default fixtures are two massive Featherstone Frankas with PD position and
velocity commands. Their four stock rubber-tip boxes pinch the dynamic VBD
cable through friction. Cable ends are free, without attachment joints.
IK supplies joint targets along each initial cable tangent; the actual robot
poses are integrated by Featherstone, including the contact wrenches returned
in the same substep. Finger contact loss, material drift at each grasp and TCP
tracking error are archived with the penetration trace. Arm/environment
collisions are omitted, as in the dual-Franka bending demo.
``--clamps slider`` retains the earlier ideal attached prismatic fixtures;
that variant returns endpoint ROD material forces and moments instead.
Gravity defaults to zero to isolate tension, and can be enabled explicitly.
No simulation velocity is reset during loading or holding.

The default timestep is 1/2400 s, with 16 VBD sweeps and four coupling trials.
Native contact defaults to 100000 N/m stiffness and 150 N s/m damping, as in
the cable-drop example. The cable section rigidities are explicit CLI inputs,
converted to joint coefficients by their dual lengths. These are illustrative
parameters, not calibrated material data. A quintic displacement ramp limits
each fixture's peak speed to ``--speed``; ``--preload-speed`` controls the
slower seating ramp. ``--levels`` specifies additional displacement per
fixture after the seating displacement. The Franka variant first closes the
fingers over ``--grasp-time``. ``--finger-position``, ``--finger-stiffness``,
``--finger-damping`` and ``--finger-friction`` configure its grasp; the latter
sets the effective native finger/cable friction pair while leaving cube/cable
friction at ``--friction``. ``--arm-stiffness`` and ``--arm-damping`` configure
the arm PD drives. Robot gravity is ideally compensated; cable gravity is
controlled independently.

The independent detector minimizes the analytic sharp-box SDF over every
capsule axis and straight connector across each joint gap, at every physical
substep. It also records capsule-only penetration so that a connector cutting
the corner is not misreported as a capsule axis entering the box. The surface
gap is ``g=SDF-radius``. The default allowed indentation is 0.3 mm; clear
penetration is defined as depth >=1.1 radii, so that the reconstructed
centerline has entered the solid. These thresholds are configurable.
Joint gaps >=two radii, loss of the blocked endpoint chord, out-of-plane escape
from the middle of the edge, and unresolved force coupling are reported
separately. The detector is spatially continuous on each segment; it is not
swept collision detection between time samples.

Run a baseline followed by progressively larger loads::

    uv run --no-sync --with matplotlib python scripts/validate_cable_cube_edge.py \
        --device cuda:0 --output runs/cube_edge/default.json
    uv run --no-sync --with matplotlib python scripts/validate_cable_cube_edge.py \
        --device cuda:0 --levels 0.002 0.005 0.01 0.02 0.04 \
        --output runs/cube_edge/progressive.json

For an interactive Newton window, run
``./newton/scripts/run_cube_edge_franka.sh`` from the workspace root. It starts
the full progressive loading sequence and writes ``runs/cube_edge/live.*``.
The English footer contains the two clamp reaction forces and maximum
penetration. ``Overview`` and ``Edge close-up`` switch between the robot view
and a translucent-cube contact view. ``--view edge`` selects the contact view
at startup. Camera switches do not alter collision geometry or physical state.
The window remains open after the sequence; use Newton's Pause, Step and Reset
controls to inspect or rerun it.

JSON, CSV and NPZ files preserve per-substep measurements and actual poses.
PNG/PDF plots show maximum penetration, endpoint reactions, actual fixture
displacement and coupling/joint diagnostics. The GIF combines the 3D geometry
with the edge cross-section. Red portions have negative surface clearance;
dashed portions are joint-gap connectors. Use ``--skip-visuals`` for a physics
run without plotting dependencies, then ``--analyze-only`` to render its saved
trajectory. ``--dt``, ``--iterations``, ``--contact-stiffness`` and ``--speed``
allow numerical and loading comparisons without editing solver code.

Dual-Franka contact manipulation
--------------------------------

The migrated tabletop example closes two Franka grippers around a dynamic
Cosserat cable, lifts it, bends it, holds it and releases it::

    uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending

For a headless run with saved phase poses and numerical checks::

    uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending \
        --viewer null --device cuda:0 --num-frames 180 --test \
        --output dual_franka.json

For a saved frame-by-frame trajectory as well as the checks above::

    uv run --no-sync python scripts/validate_dual_franka_bending.py \
        --device cuda:0 --output runs/bend_dynamic.json

Both entry points monitor the four finger reaction norms at every physical
substep between completed closure and commanded release. The report includes
the minimum per-finger force and the first sample below 0.01 N. This catches
contact loss between phase snapshots. It tests contact retention, rather than
measuring tangential slip of a material point inside a gripper.

The default mode uses :class:`~cable_sim.solvers.SolverFeatherstone` for the two
robot articulations and :class:`~cable_sim.solvers.SolverVBD` for the cable.
PD-controlled joint trajectories retain the legacy lowered, lifted and bent
joint poses. The model uses the current Franka asset's rubber-tip collision
boxes. Every cable segment stays dynamic; there are no endpoint attachments.
After opening, the hands return toward the lifted pose during settling to
clear the falling cable from the fingertips.
Bending plasticity is anisotropic and torsional plasticity is disabled.
``--elastic`` disables bending plasticity. The default VBD sweep count is 16
with plasticity and 32 in the elastic variant; ``--iterations`` overrides it.
The elastic variant needs the additional sweeps to retain both grasps during
the prescribed bend. Material and actuator parameters
are illustrative and have not been calibrated to a physical cable or robot.

Each physical substep now iterates robot dynamics and cable contact together.
The previous reaction is only a warm start. Each trial recomputes both models
from the same beginning-of-substep state, then corrects the force used by
Featherstone with the reaction computed at the new cable/tool poses. Only the
last trial's plastic and friction histories are committed. Repeating the trial
therefore does not advance material history several times in one physical step.

The example uses bounded Aitken relaxation, initialized at 0.5, to reduce
oscillation in the force exchange. The coefficient is differentiated along
with the solver iterations. The use of residual-dependent relaxation follows
the partitioned-coupling approach described in the `preCICE acceleration
documentation <https://precice.org/configuration-acceleration.html>`_. This is
a composition of the two existing solvers in the example, not an extension of
Newton's general coupled-solver framework. ``--coupling-iterations`` sets a
fixed iteration count. The JSON report includes the maximum force and torque
residuals over all substeps; a finite iteration count is not an exact joint
contact solve.

With ``--contact-mode newton``, the default closed finger coordinate is
0.003 m, below the 0.004 m cable radius, so that contact supplies a pinch
force. Native contact defaults to 4000 N/m stiffness and 0.1 N s/m damping.
It uses 40 physical substeps per frame and four coupling trials, starting
relaxation at 0.02 with bounds [0.000001, 1]. These settings avoid using the
barrier mode's larger aperture, timestep and relaxation floor for the stiffer
native contact response. The barrier defaults remain 12 substeps per frame,
four trials, a 0.005 m finger coordinate, and relaxation
0.5 in [0.1, 1]. CLI overrides for closure, contact coefficients and trial
count remain available.

The example sets ``--sdf-smoothing`` to 0.0002 m. A positive value uses a
log-sum-exp lower bound on the sampled SDF minimum and a weighted contact
witness. This removes the hard jump between equally distant centerline samples
on a flat gripper face. In a regression, changing a parallel capsule angle from
-2 to +2 microradians moved the hard witness by 4 cm; a 0.2 mm smoothing
temperature reduces that change below 10 micrometers. The existing sampling
clearance allowance is retained. Soft selection adds at most
``temperature * log(cosserat_sdf_samples + 1)`` extra clearance, about 0.57 mm
for 0.2 mm and 16 intervals. This bias must be considered when choosing a
gripper aperture. The corresponding experimental solver argument is
``cosserat_sdf_smoothing``, with zero preserving the original hard selection.
Sphere contact keeps its analytic closest point. This runtime numerical setting
does not add a USD material attribute.

The local angular matrix also includes a bound on the rotational curvature
caused by the soft witness moving along the capsule. A parallel capsule can
have a zero mean torque arm and still have nonzero rotational contact
stiffness. Ignoring this term can produce alternating endpoint torques during
the finite nonlinear iterations. This matrix correction changes the iteration
path, without changing the contact force law.

The example uses velocity-level static friction
(``cosserat_friction_anchor_memory=False``). This avoids feeding accumulated
position error through incompletely converged dual updates across physical
steps. Both holding drift and gradient conditioning still need verification.
The physical test checks grasp, lift, bend and release separately from the
gradient comparison.

Both models use the same body frames and local COMs. The contact reaction is
reported about the final tool COM, whereas Featherstone applies its external
wrench about the initial robot COM. The example translates the moment between
these points before applying it. The cable motion limiter can still truncate
tool targets; the example separately checks the realized tool/robot pose gap.
Robot gravity is zero for ideal gravity compensation; cable gravity remains
active. Robot self-collision and robot/environment collision are not simulated.

Featherstone's differentiable steps now retain their own mass matrices and
factorizations. Previously, a later step overwrote these solver-owned buffers
before an earlier step's backward pass read them. Fresh input workspaces also
protect tool poses from Featherstone's input FK reconstruction. In gradient
mode the mass matrix is recomputed every step, regardless of the forward-only
``update_mass_matrix_interval`` cache setting.
The coupled replay helper requires this interval to be one, keeping its
forward and differentiable replay computations identical.

``--check-gradients`` runs an inexpensive eight-substep warm-state check during
bending. The complete trajectory audit is a separate, more expensive command::

    uv run --no-sync python scripts/validate_dual_franka_gradients.py \
        --device cuda:0 --verify-replay --output dual_franka_gradients.json

Its default 2160 substeps cover the six-second close/lift/bend/hold/release/settle
sequence. The objective is time-averaged mean cable height above its initial
pose. Both lift and bend command amplitudes are perturbed by 0.003 and 0.001;
each difference reruns contact discovery and the complete trajectory. A failed
comparison is saved and makes the command exit unsuccessfully. A failed lift
or identically zero command gradient also fails the audit. The script does
not select the most favorable perturbation after seeing the results.
``--warm-time`` and ``--steps`` support explicitly local diagnostics, and
``--compare-unrolled`` compares checkpointing to a full tape for short windows.
``--verify-replay`` compares every replayed checkpoint endpoint byte for byte,
including plastic state, friction history and integer contact partners. It
adds host transfers during backward and is intended for validation. CPU audits
can use ``--device cpu --fd-workers 4`` to run independent finite differences.

In an earlier six-second CPU audit with the default plastic scene, the lift and
bend amplitude derivatives were 0.24550 and 0.033428 m per unit amplitude. Across
the two prescribed perturbations, the maximum relative differences were
4.30 percent and 1.67 percent, respectively, within the 5 percent check.
All state adjoints remained finite. An additional smaller-step study at
0.0006 and 0.0003 did not give convergent finite differences, including a
sign change for the smaller bend difference. The passing audit therefore
does not establish arbitrary-precision gradient agreement or smoothness
through every contact switch.

The default plastic motion passed the grasp/lift/bend/hold/release checks on
CPU and CUDA. The maximum force-exchange residual was below 0.0023 N and the
maximum moment residual below 0.000055 N m in these runs. A CUDA bending-window
test matched checkpoint and unrolled states exactly, with command-gradient
differences below 1e-9. An earlier complete CPU audit measured about 293 s
forward, and forward plus backward about 1661 s while CPU finite-difference
workers ran concurrently. These are
validation measurements, not a performance target; eager execution remains
expensive for trajectory optimization.

``Example.rollout`` checkpoints the two robot joint states, the reaction warm
start, cable poses and velocities, plastic variables, and all friction history,
including integer contact partners. Backward replays one chunk at a time and
passes state adjoints into the preceding chunk. It does not detach the robot
or contact history at checkpoint boundaries. The default audit chunk has eight
substeps. This bounds recorded working storage to a chunk, while retaining one
coupled state per checkpoint; the extra replay still costs computation. The
example interface differentiates command amplitudes and initial evolving state,
with fixed model/material parameters. It is separate from the cable-only
``SolverVBD.rollout`` API. On CUDA it caches forward, backward and gradient-zeroing
graphs for each segment length, with separate forward-only and gradient-replay
workspaces. CUDA robot trials, including eager checkpoint evaluation, use
state-owned Featherstone scratch arrays in both forward evaluation and gradient
replay. Cable forward intermediates do not allocate gradient buffers. Command
samples and objective horizon are updated on the device before every segment,
using the same host schedule as eager execution. Captured intermediates retain
immutable values within each segment; private command-parameter gradients are
accumulated into the caller's parameters before zeroing the next segment. Complete backward before reusing
a workspace, and recreate the example after changing model/material configuration.
CPU uses eager replay. CPU graph capture is rejected because a local coupled
replay test failed command-adjoint parity despite matching forward states.
``use_cuda_graph=False`` selects the eager reference on CUDA. The audit script's
``--eager`` option selects this reference. Initial capture and kernel compilation
are setup costs; benchmark these separately from repeated evaluations.
On CPU, Featherstone's dense products use matrix-product adjoints, reducing
each input gradient entry before accumulation. CUDA computes one output entry
per thread and differentiates its dot product. Both paths preserve the serial
dot-product order and leave the primal output matrix unchanged in backward.

CUDA cable sweeps save local forces and matrices in immutable arrays before
the pose solve. Both forward evaluation and gradient replay use this same
assembly and solve path. Switching between a fused forward solve and a split
replay solve can change floating-point rounding and the subsequent contact
trajectory. Their adjoints retain all force, matrix, material and history
dependencies while avoiding replay of the complete assembly reduction before
the solve's derivative. Small scenes use smaller CUDA blocks to distribute
body sweeps across more multiprocessors; block size grows with body count.
Contact candidates are reused only when poses have not changed. Friction
descriptors retain the history handles used by each recorded operation, and
friction geometry replay is skipped only when all twelve output-adjoint
components of a slot are exactly zero.

Contact clearances, friction slip and rod strains subtract body translations
before adding rotated local offsets. Contact-point velocities use translation
and rotation differences rather than a world-to-local-to-world round trip.
This preserves small relative motions and gives exactly zero point velocity
for unchanged poses. The derivatives follow these same relative-coordinate
expressions; the state arrays remain float32.

After the replay and relative-coordinate corrections, a complete 2160-step
CUDA audit passed all four prescribed control-gradient checks. At perturbation
0.001, lift and bend errors were 4.53 and 4.12 percent. At perturbation 0.003,
they were 2.05 and 2.94 percent. All state adjoints remained finite, and all
270 checkpoint endpoints matched their forward states, including integer
contact partners. The timestep, solver iteration counts and 5 percent check
were unchanged. These results validate the tested default plastic trajectory
at the two prescribed scales; they do not establish convergence at arbitrarily
small perturbations or smoothness through every contact switch.

On an RTX 3070, this audit measured 66.5 s forward and 259.7 s backward
including checkpoint replay, or 326.2 s combined. Kernels were already cached;
the measurement includes the first CUDA graph capture and the validation-only
host transfers for endpoint checks. Repeated finite-difference forward runs
use the cached graphs. Timing comparisons must use the same solver settings
and account for these setup and validation costs.
The eight forward-only finite-difference evaluations of this same six-second
trajectory took 61.4--61.9 s each using cached graphs, without running backward.
These are forward-only executions of the differentiable rollout implementation,
not measurements of a separate optimized contact-only solver. The recorded
backward cost includes checkpoint recomputation and validation; simply enabling
gradient support does not incur that cost until backward is requested.

Reproduce the captured/eager timing and state-gradient comparison::

    uv run --no-sync python scripts/benchmark_dual_franka_rollout.py --output dual_franka_performance.json

The benchmark reports initial capture separately from cached evaluations and
checks both an initial window and a grasped bending window. Its eager reference
includes the fused CCD and matrix-product adjoints; comparison with an older
implementation must use the same device, timestep and iteration counts.

Gradient comparisons concern the executed finite-iteration computation.
They do not establish smoothness across closest-feature, contact-partner,
plastic-yield or limiter switches. The simulation remains single precision;
only the trajectory loss accumulation uses double precision to avoid losing
small objective differences in a long sum. Compliance and finite VBD iterations
also permit rod attachment gaps. The geometry test requires adjacent capsule
end caps to overlap, rather than certifying an inextensible cable or calibrated
material response.

The experimental ``SolverVBD.step(..., cosserat_contact_wrenches=output)``
argument exports per-body world-frame contact forces [N] and torques [N m]
about each body's COM into an array of ``wp.spatial_vector`` with shape
``(model.body_count,)``. World-owned shapes with ``body=-1`` have no output
entry. This is an optional runtime output and introduces no
authorable material attribute or USD schema. It requires Cosserat contact mode
and overwrites the output on each call. Rod forces, gravity and other external
forces are excluded. Forces use the final contact geometry and tangential
history before the sliding-anchor return. Equal and opposite pair forces are
applied at the same world points. With finite solver residuals these forces
need not equal the realized momentum change divided by the time step.

Use a fresh output array with ``requires_grad=True`` for each taped step and
retain it until backward. Do not alias state forces or velocities. This output
does not automatically transfer forces to another solver or make its state
part of a cable-only checkpoint rollout. A coupled rollout must also retain or
recompute robot states and any reaction warm starts. The example uses
distinct robot workspaces during backward recording because Featherstone
reconstructs its input body poses from joint coordinates.

Scope and limitations
---------------------

Cosserat joints contribute direct material forces and Gauss--Newton blocks.
Their forces do not use the upstream DER dual variables, penalty ramps, or
hard/soft slot controls. The ALM setting still governs other joints and
upstream contacts; it does not govern ``cosserat_self_contact``. Mixed scenes
and contact stiffness conditioning use the selected material on each joint.

This migration retains the legacy frozen-projector approximation for linear
forces. Cosserat angular forces use the exact Jacobian of the separated
swing/twist strain. This does not introduce an exact large-rotation Hessian
or a multiplicative finite-plasticity model. Additive plastic angles remain a
constitutive approximation for finite rotations. General finite mixed loading
has a different strain measure from the former logarithmic material, so old
calibrations and plastic histories are not automatically interchangeable.

Full twist turns do not enter the bending logarithm or its inverse Jacobian.
Antiparallel local bending is rejected rather than regularized into a finite
force with an arbitrary denominator. Substeps must resolve the twist path:
a pose alone cannot determine how many turns occurred between observations.
A fresh history selects the nearest-to-zero twist; restoring a wound cable
requires copying its rotation history. Older checkpoints cannot recover winding
history that was never saved. The dual-Franka untying demo records the strain
format and rejects legacy nonzero plastic or rotation-log winding histories
rather than interpreting them as the new coordinates; legacy zero-history
checkpoints remain loadable. Upstream integration/contact changes mean
complete old and new trajectories need not be bitwise identical.

The separate Kelvin--Voigt history extension and nested core/jacket material
are outside this mode. Dahl friction is an equivalent angular constitutive
law, without explicit internal strands or their contact geometry. External rigid
integration is rejected when Cosserat mode is active. The scalar radial return
is not a Hill associated-flow or closest-point stress projection.

Validation
----------

Run the CPU and available CUDA tests from the checkout root::

    uv run --no-sync python -m unittest cable_sim.tests.test_rod_cosserat -v
    uv run --no-sync python -m unittest cable_sim.tests.test_rod_rotation_history -v
    uv run --no-sync python -m unittest cable_sim.tests.test_rod_bend_twist -v

The public-API loading script prints bending and twisting load/unload histories::

    uv run --no-sync python scripts/validate_cosserat_migration.py --device cpu
    uv run --no-sync python scripts/validate_cosserat_migration.py --device cuda:0 --twist-plasticity

These are numerical material and integration checks, not experimental material
validation.

Run gradient checks and a public-API parameter-fitting/measurement example::

    uv run --no-sync python -m unittest cable_sim.tests.test_rod_cosserat_gradients -v
    uv run --no-sync python scripts/validate_cosserat_differentiability.py --device cpu
    uv run --no-sync python scripts/validate_cosserat_differentiability.py --device cuda:0 --plastic

Run capsule contact gradient, friction and swept-motion checks, and a short
open-knot pull/release rollout::

    uv run --no-sync python -m unittest cable_sim.tests.test_rod_contact_gradients -v
    uv run --no-sync python scripts/validate_cosserat_knot_contact.py --device cuda:0 --plastic
    uv run --no-sync python -m unittest cable_sim.tests.test_rod_sdf_gradients -v
    uv run --no-sync python scripts/validate_cosserat_knot_contact.py --device cuda:0 --environment mesh --worlds 8 --plastic

The knot script uses a straight material rest shape, compares unrolled and
checkpointed control/friction gradients, and saves trajectory arrays beside
its JSON report. It checks per-step surface gaps and reports eager timings
after warming both modes. It is not an automatic knot-tying or untying planner.

The parameter-fitting script compares checkpointed and fully unrolled gradients, measures eager
forward and forward/backward time after warmup, and reports Warp-tracked peak
allocations within each evaluation. Those allocation figures exclude the
pre-existing model, CUDA context and memory-pool reservation; they are not
total process GPU memory. ``--segments``, ``--worlds``, ``--steps`` and
``--checkpoint-interval`` permit workload scaling. Its inverse problem fits
one shared bend coefficient against a synthetic trajectory generated with the
same discretization; this is an optimization smoke test, not material
identification from real observations.

The separated bend/twist representation draws on the distinction between
curvature and scalar material-frame twist in
`Discrete Elastic Rods <https://www.cs.columbia.edu/cg/pdfs/143-rods.pdf>`_.
`ElasticRods <https://github.com/jpanetta/ElasticRods/blob/master/ElasticRod.cc>`_
provides a concrete example of selecting temporally continuous twist branches.
This implementation uses independent six-degree-of-freedom material frames,
not DER's reduced Kirchhoff kinematics. The distinction between bounded
rotation updates and configuration-based elastic strain also matters:
`Magisano et al. (2020) <https://doi.org/10.1016/j.cma.2019.112811>`_ discuss
path dependence and accumulated errors in ordinary incremental rotation
interpolation. The present angular coordinates are a joint constitutive model,
not that paper's geometrically exact finite element formulation.
