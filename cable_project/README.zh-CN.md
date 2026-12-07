# 线缆仿真

[English](README.md) | 简体中文

这里可以运行 Cosserat 杆、Franka 双臂、夹具、线束和任务板示例。线缆工程使用 [src/newton](src/newton/) 中的配套运行时。要单独运行 Newton 官方示例，请进入同级的 [newton_upstream](../newton_upstream/README.md)。两个工程使用各自的 Python 环境。

## 第一次运行

从本目录执行。建议使用 Linux、Python 3.12 和 uv。首次安装需要联网。下面的落线示例可以在 CPU 上运行，后续机械臂命令使用 NVIDIA GPU。

```bash
uv sync --locked --extra examples
uv run --no-sync python scripts/check_newton_upstream.py
uv run --no-sync python -m cable_sim.examples cosserat_cable_drop --device cpu --viewer null --num-frames 2
```

## 看 Franka 如何夹住和弯折线缆

有图形界面时，运行下面的[双臂示例](src/cable_sim/examples/cable/example_dual_franka_rope_bending.py)。

```bash
uv run --no-sync python -m cable_sim.examples dual_franka_rope_bending --device cuda:0 --viewer gl
```

两台 FR3 按预设关节轨迹闭爪、抬升、弯折并松开。指尖通过接触和摩擦夹持线缆，线缆的反作用力参与关节动力学。线端没有绑定到夹爪。示例假设机械臂重力完全补偿，省略机械臂与环境的碰撞。

无窗口运行时，可以直接执行[验收脚本](scripts/validate_dual_franka_bending.py)。

```bash
uv run --no-sync python scripts/validate_dual_franka_bending.py --device cuda:0 --output outputs/franka/bend.json
```

运行结束后查看 `passed`。脚本要求线缆平均抬升至少 100 mm，弯折深度至少 25 mm，并检查夹持期间四指接触、松开后的回落、求解误差和默认材料的塑性响应。弯折深度取各杆段中心到首尾杆段中心连线的最大距离。

## 用仿真真值操作 harness

[抓取脚本](scripts/run_harness_typec_grasp.py)用种子生成 Z 形线束，沉降后读取仿真位姿，抓取并抬起 Type-C 接头。无需训练权重。查看输出目录中 `grasp_report.json` 的 `success`、`reason` 和 `metrics`。仅在使用 `--scene-mode grasp_only` 且抓取完成后，脚本才会额外检查持稳和碰撞，并写入 `verification`。重复运行请换一个输出目录。

```bash
uv run --no-sync python scripts/run_harness_typec_grasp.py --device cuda:0 --seed 20261028 --output outputs/grasp_01
```

[固定端布线](scripts/run_fixed_cable_route_y.py)使用[随附初态](inputs/routing/fixed_y_peg/)。下面的换行会在沉降后启动控制器。查看 `report.json` 判断任务进展。

```bash
printf '\n' | uv run --no-sync python scripts/run_fixed_cable_route_y.py --device cuda:0 --output outputs/route_01
```

## 生成新场景

第一条命令采样一般布线任务。将 `routing` 改为 `removal` 可生成拆线任务。第二条命令生成小龙夹 Y → peg → 目标工作区，输出 `scene.json` 和 `task.json`。省略 `--clip-tile` 可随机选择夹具格号。调整采样范围见[采样配置](scripts/workspace_y_peg/sampling.json)和[场景模板](scripts/workspace_y_peg/scene_template.json)。

```bash
uv run --no-sync python scripts/generate_cable_episodes.py --scene routing --seed 101 --count 1 --sample-only --output outputs/tasks_01
uv run --no-sync python scripts/workspace_y_peg/generate.py --seed 20261126 --clip-tile 6 --output outputs/y_peg_01
```

这两条命令只生成输入。小龙夹任务与上面的固定端布线使用不同的初态和控制流程。公开仓库未提供小龙夹 BC 策略和权重。

## 修改仿真时从哪里开始

| 目标 | 代码与配置 |
| --- | --- |
| 调整拉伸、剪切、弯曲、扭转和塑性 | [中文材料说明](docs/solvers/cosserat_cable_guide_zh.rst) · [杆模型](src/cable_sim/solvers/vbd/rod_cosserat.py) |
| 设置初始形状和塑性曲率 | [残余形状](src/cable_sim/_residual_shape.py) · [线缆构建](src/cable_sim/cable_library.py) · [预应变示例](prestrain_gallery/) |
| 查看接触力、摩擦和梯度 | [接触](src/cable_sim/solvers/vbd/rod_contact.py) · [摩擦](src/cable_sim/solvers/vbd/rod_friction.py) · [反向传播](src/cable_sim/solvers/vbd/rod_differentiable.py) |
| 更换线缆、接头和插座 | [线缆模板](src/cable_sim/configs/cable_templates/) · [端头](src/cable_sim/configs/cable_templates/connectors.json) · [插座](src/cable_sim/configs/connectors/library.json) |
| 修改夹具和任务板 | [几何资产](src/cable_sim/assets/) · [板面组装](src/cable_sim/routing.py) · [布局配置](src/cable_sim/configs/routing/) |
| 修改任务随机化 | [任务生成](src/cable_sim/episodes.py) · [线束随机化](src/cable_sim/_harness_randomization.py) · [任务参数](src/cable_sim/configs/episodes/) |
| 查看控制和验收逻辑 | [真值技能](src/cable_sim/skills/) · [任务监视器](src/cable_sim/tasks/) · [双臂耦合](src/cable_sim/examples/cable/_franka_coupling.py) |

更多目录说明见[仓库首页](../README.zh-CN.md)。运行时的本地修改见[补丁清单](NEWTON_LOCAL_PATCHES.json)。
