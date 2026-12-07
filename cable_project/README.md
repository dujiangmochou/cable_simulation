# Cable simulation

English | [简体中文](README.zh-CN.md)

This project includes examples of Cosserat rods, dual Franka arms, fixtures, wire harnesses, and task boards. It uses the Newton runtime in [src/newton](src/newton/). To run the official Newton examples, use the separate [upstream project](../newton_upstream/README.md). Keep each project in its own Python environment.

## First run

Run all commands from this directory. We recommend Linux, Python 3.12, and uv. The first installation requires internet access. The cable drop example runs on the CPU. The robot commands below use an NVIDIA GPU.

```bash
uv sync --locked --extra examples
uv run --no-sync python scripts/check_newton_upstream.py
uv run --no-sync python -m cable_sim.examples cosserat_cable_drop --device cpu --viewer null --num-frames 2
```

## Grasp and bend a cable with two Franka arms

To watch the [dual-arm example](src/cable_sim/examples/cable/example_dual_franka_rope_bending.py), run the graphical viewer.

```bash
uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending --device cuda:0 --viewer gl
```

Two FR3 arms follow prescribed joint trajectories to grasp, lift, bend, and release the cable. The cable ends remain free. Fingertip contact and friction sustain the grasp, and the reaction forces affect the robot joint dynamics. The example assumes perfect gravity compensation for the arms and omits collisions between the arms and their surroundings.

For a headless run, use the [validation script](scripts/validate_dual_franka_bending.py).

```bash
uv run --no-sync python scripts/validate_dual_franka_bending.py --device cuda:0 --output outputs/franka/bend.json
```

Check `passed` in the JSON report. The mean cable height must increase by at least 100 mm, and the bend depth must reach at least 25 mm. Bend depth is the largest distance from any rod segment center to the line through the first and last segment centers. The script also checks contact at all four fingertips during the grasp, the drop after release, solver errors, and the plastic response of the default material.

## Manipulate a harness using simulation ground truth

The [grasp script](scripts/run_harness_typec_grasp.py) generates a Z-shaped harness from a seed. Once the harness settles, the controller reads the simulated pose and lifts the USB-C connector. This task requires no trained weights.

```bash
uv run --no-sync python scripts/run_harness_typec_grasp.py --device cuda:0 --seed 20261028 --output outputs/grasp_01
```

Check `success`, `reason`, and `metrics` in `grasp_report.json`. In `--scene-mode grasp_only`, a completed grasp triggers additional checks for a stable hold and collisions. The script records those checks under `verification`. Choose a new output directory for each run.

The [fixed-end routing script](scripts/run_fixed_cable_route_y.py) starts from the [bundled initial state](inputs/routing/fixed_y_peg/). The newline in the command starts the controller after the cable settles. Check `report.json` for task progress.

```bash
printf '\n' | uv run --no-sync python scripts/run_fixed_cable_route_y.py --device cuda:0 --output outputs/route_01
```

## Generate new scenes

The first command samples a routing task. Replace `routing` with `removal` to generate a cable removal task.

The second command generates a Xiaolong workcell with a Y-clip, a peg, and a target. It writes `scene.json` and `task.json`. Omit `--clip-tile` to randomize the clip location. See the [sampling configuration](scripts/workspace_y_peg/sampling.json) and [scene template](scripts/workspace_y_peg/scene_template.json) to adjust the ranges and layout.

```bash
uv run --no-sync python scripts/generate_cable_episodes.py --scene routing --seed 101 --count 1 --sample-only --output outputs/tasks_01
uv run --no-sync python scripts/workspace_y_peg/generate.py --seed 20261126 --clip-tile 6 --output outputs/y_peg_01
```

Both commands generate inputs only. The Xiaolong task uses different initial conditions and a different control sequence from the fixed-end routing example. The public repository excludes the Xiaolong behavior cloning (BC) policy and its weights.

## Where to change the simulation

| Goal | Code and configuration |
| --- | --- |
| Adjust stretch, shear, twist, bending, and plasticity | [Material guide](docs/solvers/cosserat_cable_guide.rst) · [Rod model](src/cable_sim/solvers/vbd/rod_cosserat.py) |
| Set the initial shape and plastic curvature | [Residual shape](src/cable_sim/_residual_shape.py) · [Cable construction](src/cable_sim/cable_library.py) · [Prestrain examples](prestrain_gallery/) |
| Inspect contact forces, friction, and gradients | [Contact](src/cable_sim/solvers/vbd/rod_contact.py) · [Friction](src/cable_sim/solvers/vbd/rod_friction.py) · [Backpropagation](src/cable_sim/solvers/vbd/rod_differentiable.py) |
| Change cables, connectors, or sockets | [Cable templates](src/cable_sim/configs/cable_templates/) · [Connectors](src/cable_sim/configs/cable_templates/connectors.json) · [Sockets](src/cable_sim/configs/connectors/library.json) |
| Modify fixtures and task boards | [Geometry](src/cable_sim/assets/) · [Board assembly](src/cable_sim/routing.py) · [Layouts](src/cable_sim/configs/routing/) |
| Customize task randomization | [Task generation](src/cable_sim/episodes.py) · [Harness randomization](src/cable_sim/_harness_randomization.py) · [Task parameters](src/cable_sim/configs/episodes/) |
| Inspect control and validation | [Ground-truth skills](src/cable_sim/skills/) · [Task monitors](src/cable_sim/tasks/) · [Bidirectional coupling](src/cable_sim/examples/cable/_franka_coupling.py) |

See the [repository overview](../README.md) for the directory layout and the [patch manifest](NEWTON_LOCAL_PATCHES.json) for local changes to Newton.
