# Newton 与线缆仿真

[English](README.md) | 简体中文

本仓库包含两个可独立安装的源码目录。普通 Git 克隆即可取得全部文件。

| 目录 | 用途 |
| --- | --- |
| [newton_upstream](newton_upstream/) | Newton 官方提交 [009158e](https://github.com/newton-physics/newton/tree/009158e62b862b3b9d829397d6db583515ae1271) 的完整文件树，包括物理求解器、机器人、布料、软体、多物理场示例、测试、文档和官方资产。 |
| [cable_project](cable_project/README.zh-CN.md) | 线缆仿真工程，含配套的 Newton 运行时、杆模型、接触、机械臂、线束、技能和任务生成器。运行时与原版的差异列在[补丁清单](cable_project/NEWTON_LOCAL_PATCHES.json)。 |

两个目录都提供同名 Python 包 `newton`，请在各自目录中使用独立的 uv 环境。公开版保留官方随附资源和线缆仿真所需的几何、材料、初态与场景配置。实拍素材、人工标注、识别实验、BC 训练与权重、仿真录像和运行记录均未收录。

## 安装与检查

以下线缆示例使用 Linux、Python 3.12 和 uv。GPU 示例需要支持 CUDA 的 NVIDIA 驱动。首次安装需要下载依赖。部分 Newton 原生示例会按需下载外部资产。

```bash
git clone https://github.com/dujiangmochou/cable_simulation.git
cd cable_simulation/cable_project
uv sync --locked --extra examples
uv run --no-sync python scripts/check_newton_upstream.py
uv run --no-sync python -m cable_sim.examples cosserat_cable_drop --device cpu --viewer null --num-frames 2
```

要运行原生 Newton，请切换到同级的 [newton_upstream](newton_upstream/README.md)，按其说明安装并运行。例如，在该目录执行 `uv run --extra examples -m newton.examples basic_pendulum`。

## 双 Franka 抓取与弯折

从这里开始，所有命令都在 `cable_project` 下执行。

```bash
uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending --device cuda:0 --viewer gl
```

[双臂示例](cable_project/src/cable_sim/examples/cable/example_dual_franka_rope_bending.py)优先读取随附的 FR3 模型。机械臂跟踪预设关节轨迹，通过指尖接触和摩擦夹持线缆。线缆可滑动，接触反力反馈到机械臂。示例采用理想机械臂重力补偿，省略机械臂与环境的碰撞。

无窗口验收会运行 180 帧，依次检查闭爪、抬升、弯折、保持、释放和回落。结果写入 JSON，查看 `passed` 和各阶段的高度、弯折深度及指尖力。

```bash
uv run --no-sync python scripts/validate_dual_franka_bending.py --device cuda:0 --output outputs/franka/bend.json
```

## Harness 真值控制与场景生成

[真值技能](cable_project/src/cable_sim/skills/)直接读取仿真状态。第一条命令生成 Z 形线束并抓取 Type-C 接头，结果见输出目录中的 `grasp_report.json`。第二条使用固定端初态执行布线，标准输入的换行用于在沉降后启动控制器。重复运行时请选择新输出目录。

```bash
uv run --no-sync python scripts/run_harness_typec_grasp.py --device cuda:0 --seed 20261028 --output outputs/grasp_01
printf '\n' | uv run --no-sync python scripts/run_fixed_cable_route_y.py --device cuda:0 --output outputs/route_01
```

下面的命令分别采样一般布线任务和小龙夹 Y → peg → 目标工作区。[小龙夹模板](cable_project/scripts/workspace_y_peg/)输出 `scene.json` 和 `task.json`。省略 `--clip-tile` 可随机选择夹具所在格。生成场景只确定初态和目标，不执行策略，也不保证物理任务成功。

```bash
uv run --no-sync python scripts/generate_cable_episodes.py --scene routing --seed 101 --count 1 --sample-only --output outputs/tasks_01
uv run --no-sync python scripts/workspace_y_peg/generate.py --seed 20261126 --clip-tile 6 --output outputs/y_peg_01
```

## 仿真模块

| 模块 | 入口 |
| --- | --- |
| 六自由度杆、弹性与塑性 | [中文说明](cable_project/docs/solvers/cosserat_cable_guide_zh.rst) · [Cosserat 材料](cable_project/src/cable_sim/solvers/vbd/rod_cosserat.py) · [求解器](cable_project/src/cable_sim/solvers/vbd/solver_vbd.py) |
| 初始塑性 | [残余形状](cable_project/src/cable_sim/_residual_shape.py) · [预应变示例](cable_project/prestrain_gallery/) · [塑性历史测试](cable_project/src/cable_sim/tests/test_plastic_history.py) |
| 可微接触和摩擦 | [接触](cable_project/src/cable_sim/solvers/vbd/rod_contact.py) · [摩擦](cable_project/src/cable_sim/solvers/vbd/rod_friction.py) · [梯度](cable_project/src/cable_sim/solvers/vbd/rod_differentiable.py) |
| 线缆、接头和插座 | [线缆库](cable_project/src/cable_sim/cable_library.py) · [材料与端头模板](cable_project/src/cable_sim/configs/cable_templates/) · [插接接口](cable_project/src/cable_sim/connectors.py) |
| 夹具、任务板和线束 | [CAD 与网格](cable_project/src/cable_sim/assets/) · [板面布局](cable_project/src/cable_sim/routing.py) · [任务生成](cable_project/src/cable_sim/episodes.py) · [线束随机化](cable_project/src/cable_sim/_harness_randomization.py) |
| 机械臂与任务执行 | [Franka 双向耦合](cable_project/src/cable_sim/examples/cable/_franka_coupling.py) · [技能](cable_project/src/cable_sim/skills/) · [任务监视](cable_project/src/cable_sim/tasks/) |

各目录和第三方资产的许可证随源文件保留。部分产品配置含原始资料或预览图的来源路径，公开版仅提供仿真所需参数。
