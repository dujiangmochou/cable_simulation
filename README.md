# Newton and cable simulation

English | [简体中文](README.zh-CN.md)

A standard Git clone includes two independently installable projects.

| Directory | What it contains |
| --- | --- |
| [newton_upstream](newton_upstream/) | The complete file tree of Newton at [009158e](https://github.com/newton-physics/newton/tree/009158e62b862b3b9d829397d6db583515ae1271), including physics solvers, robotics, cloth, soft bodies, multiphysics examples, tests, documentation, and official assets. |
| [cable_project](cable_project/) | Cable models, contact mechanics, robot manipulation, wire harnesses, skills, and task generators. This project includes its own Newton runtime. The [patch manifest](cable_project/NEWTON_LOCAL_PATCHES.json) lists changes to the upstream code. |

Both projects provide a Python package named `newton`. Use a separate uv environment in each directory.

The public repository includes the official Newton assets and the geometry, material parameters, initial states, and scene configurations needed for cable simulation. It excludes our camera footage, photographs, annotations, parameter identification experiments, behavior cloning (BC) training code and weights, simulation recordings, and run logs.

## Install and check the cable project

The examples below use Linux, Python 3.12, and uv. GPU examples require a CUDA-compatible NVIDIA driver. The first installation downloads dependencies. Some upstream Newton examples also download assets on demand.

```bash
git clone https://github.com/dujiangmochou/cable_simulation.git
cd cable_simulation/cable_project
uv sync --locked --extra examples
uv run --no-sync python scripts/check_newton_upstream.py
uv run --no-sync python -m cable_sim.examples cosserat_cable_drop --device cpu --viewer null --num-frames 2
```

To run the original Newton examples, follow the [upstream README](newton_upstream/README.md). For example, run `uv run --extra examples -m newton.examples basic_pendulum` from `newton_upstream`.

Run the remaining commands from `cable_project`. See the [cable project guide](cable_project/README.md) for the validation criteria and output files.

## Grasp and bend a cable with two Franka arms

```bash
uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending --device cuda:0 --viewer gl
```

The [dual-arm example](cable_project/src/cable_sim/examples/cable/example_dual_franka_rope_bending.py) loads the bundled FR3 model when available. The arms follow prescribed joint trajectories. Fingertip friction holds the cable, which can slip and exert reaction forces on the arms. The example assumes perfect gravity compensation for the arms and omits collisions between the arms and their surroundings.

For headless validation, run the 180-frame sequence below. The arms close their grippers, lift and bend the cable, hold it, then release it and let it settle. The JSON report contains the overall `passed` flag and the cable height, bend depth, and fingertip forces at each stage.

```bash
uv run --no-sync python scripts/validate_dual_franka_bending.py --device cuda:0 --output outputs/franka/bend.json
```

## Manipulate a wire harness using simulation ground truth

The [ground-truth skills](cable_project/src/cable_sim/skills/) read the simulator state directly. The first command generates a Z-shaped harness and grasps its USB-C connector. Check `grasp_report.json` in the output directory. The second command routes a cable with one end fixed. The newline starts the controller after the cable settles. Use a fresh output directory for each run.

```bash
uv run --no-sync python scripts/run_harness_typec_grasp.py --device cuda:0 --seed 20261028 --output outputs/grasp_01
printf '\n' | uv run --no-sync python scripts/run_fixed_cable_route_y.py --device cuda:0 --output outputs/route_01
```

## Generate scenes

The first command samples a general routing task. The second uses the [Xiaolong Y-clip template](cable_project/scripts/workspace_y_peg/) to generate a route from the clip around a peg to a target. It writes `scene.json` and `task.json`. Omit `--clip-tile` to randomize the clip location. These commands generate initial conditions and goals. Physical success still requires running and evaluating a controller.

```bash
uv run --no-sync python scripts/generate_cable_episodes.py --scene routing --seed 101 --count 1 --sample-only --output outputs/tasks_01
uv run --no-sync python scripts/workspace_y_peg/generate.py --seed 20261126 --clip-tile 6 --output outputs/y_peg_01
```

## Simulation modules

| Topic | Code and documentation |
| --- | --- |
| Six-degree-of-freedom rods, elasticity, and plasticity | [Material guide](cable_project/docs/solvers/cosserat_cable_guide.rst) · [Cosserat model](cable_project/src/cable_sim/solvers/vbd/rod_cosserat.py) · [Solver](cable_project/src/cable_sim/solvers/vbd/solver_vbd.py) |
| Initial plastic deformation | [Residual shape](cable_project/src/cable_sim/_residual_shape.py) · [Prestrain examples](cable_project/prestrain_gallery/) · [Plastic history tests](cable_project/src/cable_sim/tests/test_plastic_history.py) |
| Differentiable contact and friction | [Contact](cable_project/src/cable_sim/solvers/vbd/rod_contact.py) · [Friction](cable_project/src/cable_sim/solvers/vbd/rod_friction.py) · [Gradients](cable_project/src/cable_sim/solvers/vbd/rod_differentiable.py) |
| Cables, connectors, and sockets | [Cable library](cable_project/src/cable_sim/cable_library.py) · [Material and connector templates](cable_project/src/cable_sim/configs/cable_templates/) · [Connector API](cable_project/src/cable_sim/connectors.py) |
| Fixtures, task boards, and harnesses | [CAD and meshes](cable_project/src/cable_sim/assets/) · [Board layout](cable_project/src/cable_sim/routing.py) · [Task generation](cable_project/src/cable_sim/episodes.py) · [Harness randomization](cable_project/src/cable_sim/_harness_randomization.py) |
| Robot control and task execution | [Bidirectional Franka coupling](cable_project/src/cable_sim/examples/cable/_franka_coupling.py) · [Skills](cable_project/src/cable_sim/skills/) · [Task monitors](cable_project/src/cable_sim/tasks/) |

The source directories and third-party assets retain their respective licenses. Some product configurations reference source documents or preview images that are omitted from this simulation release.
