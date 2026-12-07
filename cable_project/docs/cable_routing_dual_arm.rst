.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

1 m 方桌、九块小拼板与双臂
==========================

下文介绍用 ``--preset`` 打开的原固定工作台，按参考照片的相对摆放，将两台 Franka FR3 安装在桌面后侧，夹爪朝向前侧
taskboard 工作区。照片只作为摆放参考，没有从照片标定机器人或桌面尺寸。
复用既有线缆、插头、FrankaFixture、求解器、碰撞和渲染器。布线场景不包含剪刀。

旧固定 Z 布线及插接实验已移出工作区。

默认随机流程
------------

不加 ``--preset`` 时，原启动脚本现在加载九个原始板分片、随机 fixture、任务和电线，
并接入同样的两只 Franka、TCP/夹爪控制与接触物理：

.. code-block:: bash

   bash scripts/run_cable_routing_dual_arm.sh --seed 101 --difficulty simple

随机板为 3×3 共九个 CAD 分片，外轮廓为 600.2×480.2 mm，桌面为 1×1 m。
F1–F5 类型、安装位置和朝向按 seed 随机；C、绕线圆柱和支座分别使用用户提供的
``clip_Xiaolong_v1``、``round_clip_v1`` 和 ``clip_support_v1``。新件通过局部坐标
放置，保留完整安装脚和孔洞，不假定所有孔都匹配板孔。新支座不附加旧适配头。
原尺寸 U 使用独立 2 mm 转接板。夹具保留锐边渲染，不添加螺丝模型。
洞洞板仅在外观中保留孔洞，默认物理接触为连续平板；fixture 使用所选型号的凹形 CAD。
窗口显示前继续沉降并检查静止窗口，配置和结果分别保存于
``generator_config.simulation.routing_rest`` 与 ``validation.routing_rest``。
检查前后均持续积分，不使用休眠、冻结或速度截断。
绿色目标路线默认隐藏，可按 ``Show goal`` 显示，不参与碰撞或动力学。
配置、数量、初态回放和采集步骤见 :doc:`cable_episodes_tutorial_zh`。
下面的尺寸、固定布局编辑和历史验证均针对 ``--preset`` 模式。

运行与操作
----------

在仓库根目录运行::

    bash scripts/run_cable_routing_dual_arm.sh --preset
    bash scripts/run_cable_routing_dual_arm.sh --preset --state target --demo
    bash scripts/run_cable_routing_dual_arm.sh --preset --state target --camera top --fixture-ids
    bash scripts/run_cable_routing_dual_arm.sh --preset --table-height 0.85

固定模式的等价模块入口为 ``uv run --no-sync python -m cable_sim.examples cable_routing_dual_arm --preset``。
默认桌面严格为 1×1 m，高度 0.76 m。两臂底座中心位于台面后侧
``[-0.30,0.35]`` 和 ``[0.30,0.35]`` m，底座下各有 190×190×10 mm 安装板。
左右夹爪初始 TCP 位于 ``[-0.18,-0.15,0.30]`` 和 ``[0.18,-0.15,0.30]`` m，
其中 Z 相对台面顶面，其余为场景 XY 坐标。

沿用 Newton 原生鼠标操作：左键拖动调整视线，相机位置不变；右键拖线身；
中键围绕当前观察中心旋转，Shift+中键平移，滚轮缩放，R 重置，H 隐藏/显示侧栏。
鼠标在侧栏上时操作界面，不会拾取其下方的线缆。
``initial`` 和 ``target`` 状态默认都可右键拖动任一插头或线身。插头保留原有质量、
惯性、接触和线缆连接，释放鼠标后继续物理积分。
若需固定端点，可加 ``--hold-plugs`` 或勾选 ``Hold plugs (reload scene)``；
切换该复选框会重新加载当前场景并恢复未剪断线缆。设置保存为
``cable.hold_plugs``，默认 ``false``；``--no-hold-plugs`` 可覆盖配置中的固定设置。
工作台和 fixture 为固定物体，双臂通过下述面板控制。
线缆切换、夹具布局编辑/保存/重载、相机控制沿用 :doc:`cable_routing`。
初始线缆从板面上方放置后沉降；短线采用斜向浅弯路径，以适应 1 m 桌面。
初始盘放仍是加载姿态，没有把它作为厂家公布的无应力形状。
新布局的目标状态默认每帧 32 个物理子步、每子步 32 次 VBD 迭代，用于较细的
256 单元线缆接触与鼠标拖动；初始盘线沿用所选产品的求解设置。命令行仍可覆盖。

``Dual arms`` 面板选择左右臂，修改 TCP 的 X、Y 和台面以上 Z 后，点击
``Apply arm target``。IK 先检查目标位置残差，再通过有限速度的关节目标执行；
夹爪开度滑条控制两根手指，``Home arms`` 返回初始姿态。运动目前按给定 FK 目标
执行，关节速度上限为 0.8 rad/s，手指目标速度上限为 0.03 m/s。
TCP 下限不是避障规划，用户仍需检查手动目标与周围物体的位置关系。

夹取与拖线视频
--------------

复用本场景、原装指垫和既有 ``FrankaCutStepper``，可执行夹取黄色 CAT6 网线线身、
抬起、横向拖动、开爪释放的演示::

    uv run --no-sync python scripts/record_cable_routing_grasp.py --output runs/routing_grasp --video runs/routing_grasp/grasp_pull.mp4
    uv run --no-sync python scripts/record_cable_routing_grasp.py --no-grasp --output runs/routing_grasp_open_control

FFmpeg 不在 PATH 中时加 ``--ffmpeg /path/to/ffmpeg``。录制为 1920×1080、30 fps，
物理以 60 帧/秒和产品配置中的子步运行。主画面显示整台，近景跟随真实指垫接触。
机械臂按 IK/FK 目标运动，关节速度限制和逐物理子步插值沿用既有实现。线缆和插头
保持动态，没有创建机械臂到线缆的附着约束，也没有对线缆施加跟随末端的外部弹簧。

脚本保存 ``report.json`` 和 ``recording.npz``，检查线身抬升至少 7 cm、横向移动
至少 8 cm、拖动期间至少 80% 的帧有双侧指垫接触，且开爪后下落至少 4 cm。
开爪对照保持相同的末端运动，检查线身没有被抬起。也可从已计算的物理状态重新渲染::

    uv run --no-sync python scripts/record_cable_routing_grasp.py --replay runs/routing_grasp --output runs/routing_grasp_render --video runs/routing_grasp_render/grasp_pull.mp4

演示尚不包含通用抓取规划、完整臂杆碰撞避让或机器人关节动力学反馈。
运行结果全部保留在输出目录，不随源码上传。

九块小拼板与旧场景的区别
------------------------

官方说明中的单个 ``board segment`` 工作面为 200×150 mm。下方两个 CAD 文件
另含 30 mm 编号边条，外轮廓为 200×180 mm。四个分片组成一套官方 taskboard，
其标称孔区为 400×300 mm。

``run_cable_routing.sh`` 与双臂入口均使用九分片 3×3。旧的四片模块拼接方式仍可
通过显式布局 ``board.tile_mode=four_part_module`` 使用，不作为默认拼接方式。

新的双臂场景将九个原始小分片直接排列为 3×3。前排保留三个带编号边条的下方
分片，另外两排采用上方分片。0.1 mm 安装缝使总外轮廓为 600.2×480.2 mm。
四个原始对齐夹位于内部拼接交点，孔位和 CAD 几何保持不变，没有缩放或裁板。
随机模式使用五类 fixture，其中 C、圆柱和支座已替换为用户提供的原尺寸 STL；
固定目标的加宽 U 是显式选择的独立适配件。新件的导向、安装基准和适配线径见
:doc:`cable_routing`。

配置位于 ``src/cable_sim/configs/routing/compact_dual_arm.json``：
``board.tile_mode=segment`` 表示一个格子对应一个小分片，``board.segments``
逐格指定官方 CAD，安装孔索引为每片的 ``[column 0..19,row 0..14]``。
带编号边条的分片从 35 mm 高度处开始规则孔阵列，其余分片从 5 mm 开始，孔距均为 10 mm。
``table.size_m`` 指定真实桌面尺寸，``board.offset_xy_m`` 给后侧双臂留出安装空间。
``arms`` 保存底座位置、朝向、初始 TCP 与夹爪开度；保存布局时一并保留。

接触和当前范围
--------------

板面、桌面、支架、固定夹具、机器人安装板、原装手指接触垫、线缆和插头进入已有
接触系统。C/U/Y 的完整三角网格保留开口与通道。fixture 是固定刚体，尚未模拟
弹性卡扣压入或夹持保持力。

机器人复用已有规定运动的 FrankaFixture。机器人关节动力学、接触反力对关节的
反馈和完整臂杆/环境碰撞均未接入此场景；参与接触的是原装手指垫与安装板。
两臂目前提供手动 TCP/开度控制和摆放展示，没有自动抓取、双臂避障或完整绕线策略。
``target`` 为单独编制的绕线加载姿态；默认自由端会随重力、接触和拖动改变，
其轮廓没有持续锁定，后续状态由物理求解器积分。

验证
----

在可见窗口中验证原生左键视线、中键旋转/平移、滚轮缩放、右键线身及初始态
插头拖动、释放和失焦，以及隐藏侧栏后的输入和可选的端点固定/释放；同一次运行还检查
双臂目标、切换、完整线缆拓扑与重置::

    uv run --no-sync python scripts/validate_cable_routing_dual_arm.py --window --output ../runs/routing_mouse

省略 ``--window`` 时使用离屏 GL，仍通过屏幕坐标派发鼠标拾取和拖动事件，
但不验证依赖窗口 GUI 的相机操作。
自动化时可组合 ``--window --hide-window``，保留原生 GUI 事件处理并隐藏测试窗口。

几何与安装检查::

    uv run --no-sync python -m unittest cable_sim.tests.test_routing cable_sim.tests.test_routing_dual_arm

实际 GL/物理交互检查::

    uv run --no-sync python scripts/validate_cable_routing_dual_arm.py --output runs/routing_dual_arm_validation

该脚本检查真实台面尺寸、九个分片、固定夹具、双臂 TCP 与开度命令、射线拾取拖动、
布局保存/重载、预设切换和场景重置。截图和 JSON 仅保存在本地输出目录。
