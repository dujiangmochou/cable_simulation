.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

随机 routing 与 removal episode
===============================

第一次使用可以先按 :doc:`cable_episodes_tutorial_zh` 操作，
其中包括调整线数、完整 removal 操作、保存回放和批量生成。

新生成的 removal 默认为每根线从不规则弯曲（``irregular``）、盘圈（``coil``）、
间隔局部折弯（``kinked``）三种基础应变模式中等概率选择一种，
再采样该模式的参数。``plastic_history`` 控制各类历史曲率，
``cable.plasticity.initial_plastic_curvature_profile`` 保存解析后的材料曲率分布。
这会改变卸载响应，不改写随机生成的 ``initial_points_m`` 和初始材料朝向。
设置 ``plastic_history.enabled=false`` 可恢复基础塑性配置；旧回合不会自动改变。

这是现有 cable 仿真的实验性任务层。它复用产品素材库、Cosserat VBD、
刚柔连接、接触摩擦和 ManipulationNet CAD。removal 另外使用注册剪刀、瞬时切断和断面皮肤。
没有替换求解器。交互使用现有 Newton 鼠标拾取力，可拖动线身和插头。
两个原双 Franka 启动脚本默认经过本随机流程。routing 复用两只带夹爪的 Franka，
removal 复用前装抓取臂、腕部剪刀臂和支架，指垫、剪刀、电线在同一个接触模型中。
线团端点随初始化采样，不添加直线引出段，不为抓取而固定摆到团外。
removal 至少三根线。默认采用曲率受限的随机空间折返：路径连续转向随机内部路标，
不使用由内到外的螺旋外圈。每根线在装载时通过高度差避免自穿透，并检查实际离散线段
和插头包络。分离的装载体积先依次释放，再执行局部线段的抬起、跨线移动和释放，
局部准备动作采用限力弹簧牵引，线段转动保持自由，所有材料在原求解器中通过接触和摩擦响应。
最小装载弯曲半径为 45 mm 与四倍线半径的较大者，这是仿真设计值，不是产品额定值。
启动方式见 :doc:`cable_episodes_tutorial_zh` 第二节；旧固定布局使用 ``--preset``。

配置版本与解析
--------------

原有 ``default.json`` 继续采用配置版本 1，保留数量覆盖和塑性历史的旧行为，
默认 removal 仍为 3–40 根。新配置版本 2 使用显式 catalog、单一数量来源和
一致的塑性模式；两种配置版本都可保存为原来的 schema-1 episode，旧快照无需转换。

基础版本 2 配置位于 ``src/cable_sim/configs/episodes/``：

.. list-table:: Removal 配置
   :header-rows: 1

   * - 配置
     - 数量与资产
     - 控制与剪切
   * - ``removal_core.json``
     - 均匀采样 3–5 根，限定三个 USB 产品
     - cut budget 为 0，默认禁用旧自动抽拉剪切控制器
   * - ``removal_core_templates.json``
     - 均匀采样 3–5 根，限定 44 模板库中的两个 USB 模板
     - 同 Core
   * - ``removal_extended.json``
     - 保留原 3–40 根高斯分布与数量配额，允许八个产品
     - 保留各难度剪切预算及旧控制器的自动尝试

Core 目前提供任务分布和判定配置，不代表已经实现通用无剪切抽取 oracle。
所有配置显式启用 bend 塑性和初始残余曲率。需要纯弹性时，在自定义配置中
同时设 ``plasticity.mode=off``、``plastic_history.enabled=false``，并保持初始塑性曲率为零。

先查看最终生效配置，无需采样或启动物理仿真：

.. code-block:: bash

   uv run --no-sync python scripts/generate_cable_episodes.py \
       --config src/cable_sim/configs/episodes/removal_core.json \
       --resolve-only --output ../runs/removal_core_config

输出 ``resolved_config.json`` 列出最终数量分布、允许资产、catalog 路径与清单哈希、
塑性模式、历史开关、solver 子步/迭代数，以及完整展开的生成配置。
版本 1 中发生的覆盖另列于 ``compatibility_overrides``。此时没有采样实际线数。
省略 ``--scene`` 时采用 profile 的场景，旧配置未限定场景时仍默认生成两类场景。

生成 Core 几何候选，或启动交互：

.. code-block:: bash

   uv run --no-sync python scripts/generate_cable_episodes.py \
       --config src/cable_sim/configs/episodes/removal_core.json \
       --sample-only --seed 101 --output ../runs/removal_core_candidates

   uv run --no-sync python -m cable_sim.examples episode_removal \
       --config src/cable_sim/configs/episodes/removal_core.json \
       --device cuda:0 --seed 101 --output ../runs/removal_core_101

去掉 ``--sample-only`` 才进行物理初始化。新生成的版本 2 episode 保存
``resolved_config`` 和实际 ``sampled_wire_count``，逐根 cable 的实际参数仍在 ``wires`` 中。
批量脚本和交互入口也保存独立的 ``resolved_config.json``。

版本 2 的 ``catalog`` 可取 ``products``、``cable_templates`` 或自定义目录。
允许型号只由 ``cable.product`` 的 ``choice.values`` 或 ``constant.value`` 指定，
构造生成器时检查型号存在，不自动改成整个 catalog。也可用 CLI ``--catalog`` 或
``EpisodeGenerator(config, catalog=...)`` 显式覆盖库，型号列表仍必须与该库匹配。
回放 ``--episode`` 时使用记录中的完整 cable 配置，不接受 CLI catalog 覆盖。

``extends`` 只在版本 2 中启用，相对当前 JSON 所在目录解析。
普通对象递归合并，列表和带 ``distribution`` 的对象整体替换，``null`` 删除继承字段。
分布整体替换避免均匀分布残留旧高斯的均值或配额。自定义 catalog 相对其声明文件解析，
CLI catalog 路径相对命令工作目录解析。展开结果不再依赖 ``extends`` 文件。

版本 2 removal 只允许 ``removal.wire_count`` 决定数量；同时出现 difficulty 中的
``wire_count`` 或 ``wire_count_range`` 会报错。初始历史启用时，``plasticity.mode``
必须显式为 bend 或 bend-twist，且与 ``plastic_history.mode`` 一致；后者省略时沿用前者。
不会把 off 静默改为 bend。关闭塑性但提供非零初始历史也会报错。

启动与复现
----------

在仓库目录执行：

.. code-block:: bash

   uv run --no-sync python -m cable_sim.examples episode_routing --seed 101 --difficulty simple --device cuda:0
   uv run --no-sync python -m cable_sim.examples episode_removal --seed 101 --difficulty medium --device cuda:0
   uv run --no-sync python scripts/generate_cable_episodes.py \
       --scene both --difficulty all --seed 101 --count 1 --device cuda:0 \
       --output ../runs/cable_episodes

``--difficulty`` 支持 ``simple``、``medium``、``complex``。
固定 seed 101 的三个等级构成参考配置。批处理的 ``--difficulty all`` 会生成六个场景。
``--sample-only`` 只进行采样与几何候选检查，状态明确为 ``geometry_candidate``。
没有这个选项时，执行逐根下落、接触沉降和初始化验收。
初始化不合格时保存 ``rejected_NNN.json``，只改变初始化子种子重试，最终失败返回退出码 2。

.. code-block:: bash

   uv run --no-sync python -m cable_sim.examples episode_removal \
       --episode ../runs/cable_episodes/removal_simple_101/episode.json --device cuda:0
   uv run --no-sync python scripts/generate_cable_episodes.py \
       --scene removal --seed 101 --sub-seed camera=123 --sample-only

``episode.json`` 保存实际子种子、完整生成配置、解析后的产品变体、加载节点、
初始扭转、目标约束、CAD 来源和拒绝原因。``initial.npz`` 另存沉降后的位姿、
速度和所有材料历史。相同种子的解析输入完全一致，但 GPU 接触求解不保证沉降状态
逐位相同。``--episode`` 自动读取相邻的 ``initial.npz``，也可用 ``--initial-state``
显式指定，精确恢复保存的初始位姿、速度和材料历史。重复运行同一输出目录时，
兼容的已存初态会自动复用。后续 GPU 接触轨迹仍可能有数值差异。
场景指纹验证解析输入，快照 SHA256 另外标识实际初态。

主配置是 ``src/cable_sim/configs/episodes/default.json``。
七个子流分别为 fixture、task、cable、initialization、appearance、camera、plastic_history。
历史弯折使用独立子流，不改变原有产品、尺寸或初始摆放的采样。
相机和外观子流不会修改物理量或加载节点。几何可行性拒绝采样会联合选择兼容的
任务和 cable；改变物理或 fixture 子种子不保证仍保留一个已经不可行的任务。
任务的 ``sampling_candidate`` 和完整约束记录最终选择。

交互和动作回放
--------------

右键拖动线身或插头，沿用现有鼠标弹簧力；左键和中键沿用相机控制。
面板显示目标 cable ID，可以选择任意 cable 和材料坐标，用 Grab / lift 抓起线身、
Move grasp to collection 移向收集区、Release 释放。只有 removal 提供定位张开的剪刀、
修改开度、使用 Close shear 闭合剪切、暂停、显示目标线及保存状态。
R 从原始初态快照恢复场景。
绿色目标路线和收集边界是没有碰撞和动力学的辅助线，默认隐藏；
``Show goal`` 或 ``--show-goal`` 可显示，RGB 导出仍隐藏它们。
剪刀并未限制为只剪目标线。非目标线也有检测器和可变拓扑，误剪会永久记为失败。

removal 中定位剪刀会求解剪刀臂 IK，并由有限关节速度执行，刀具始终跟随腕部。
IK 不可达时拒绝命令；这不代替完整的环境避障规划。
桌面附近的线应先拖起，使刀具壳体和刀片有足够空间。
``EpisodeRuntime.grasp`` 提供材料坐标上的限力鼠标式抓取，保持动态接触，
不焊接、不锁定位姿。这些材料力调试按钮与 ``Dual arms`` 中的真实接触夹取分开。
removal 的 ``EpisodeRuntime.cut_connection(wire_index, material_s)`` 立即断开指定线缆的已有
segment 连接，不要求刀刃扫描命中。``material_s`` 为参考材料弧长 [m]，
可取 ``runtime.controllers[wire_index].topology.cells[k].hi``，其中 ``k`` 不是末段。
该命令不移动材料或修改其质量、速度与参考构型。重复调用返回 ``None``；
单元内部、线缆端点和非有限坐标被拒绝。若只由外部控制器发出切断命令，
应把各线缆控制器的 ``automatic_cutting`` 设为 ``False``。
默认 removal 的机器人参考尝试复用原抽拉/剪切控制器；
``--start-paused`` 暂停其动作，``--no-auto-extract`` 禁用自动尝试。
它仍主要抓原装插头，未提供通用裸端重抓或任意随机线团的全材料移除策略。
未确认双指抓取、路径不可达或双臂碰撞时暂停；记录在 ``runtime.reference_controller``。

指定 ``--actions actions.json`` 时不同时启动自动抽拉，避免两套控制相互覆盖。
该文件接受按相对控制时间排序的动作数组，例如：

.. code-block:: json

   [
     {"time_s": 0.0, "action": "grasp", "wire_index": 0, "s_m": 0.3, "target_m": [0.0, 0.0, 0.95]},
     {"time_s": 1.0, "action": "release"}
   ]

其他动作是 ``aim_scissors``（wire_index、s_m）、``scissors``（angle_rad）、
``shear``（瞬时闭合）和
``tool_pose``（pose_m_xyzw）、``robot_pose``（arm_index、pose_m_xyzw）和
``robot_gripper``（arm_index、opening_m）。removal 的 tool_pose 同样通过腕部 IK，
不会传送独立剪刀。回放不会直接修改拓扑或判定成功。
只有最终任务监视器通过后，``reference_execution`` 才标记为 ``passed``。
没有回放或机器人参考尝试时保留 ``not_run``。机器人执行只完成两次剪切仍不足以通过全材料判定，
不能把一张目标姿态图或一次参考动作的结束当作任务成功。
尚未结束的执行记为 ``incomplete``；控制器失败或执行结束后任务未通过记为 ``failed``。

随机属性与物理来源
------------------

先选择已有真实产品预设，保留 USB-A/C、HDMI、RJ45 和电源端头组合。
颜色、粗糙度和金属度作用于现有皮肤；PVC/TPE 的 rubber 外观及编织纹理随产品选择。
线径改变时，线密度和 EA/GA 按直径平方缩放，EI/GJ 按四次方缩放，
并叠加有界的材料和密度变化。线身质量始终等于线密度乘以长度。
插头几何相似缩放同时作用于显示尺寸、碰撞代理、挂接位置、COM、质量和惯量。
新变体保留原产品 provenance，并将偏离值标记为 simulation_estimate。

连续杆刚度的单位分别为 N 和 N m²。现有 ``CableAsset._joint`` 使用对偶长度 ell，
转换为 EA/ell、GA/ell 和 EI/ell、GJ/ell，阻尼系数等于对应离散刚度乘以阻尼时间。
端部尾套的刚度放大仍使用原实现。没有把连续 EI 直接当作离散角弹簧参数。

自然弯曲和自然扭转分别采样后写入参考材料框架；基础剪切/拉伸应变固定为 [0,0,1]。
初始轴向预应变作用于加载节点间距，初始扭转作用于加载框架。
已有塑性历史独立写入状态，支持原有 bend 和 bend-twist 模式。
版本 1 的基础塑性设置为 off，但默认 removal 会由启用的 plastic_history 切换为 bend；
版本 2 要求这两个设置显式一致。
共享模型要求全体 cable 采用同一塑性模式，各线阈值和历史可不同。
当前皮肤/碰撞仅支持圆截面，非圆截面和非单位参考应变明确拒绝，避免只保存无效元数据。

参数范围与材料预设
------------------

随机参数围绕产品预设采样。下表给出默认分布，长度、线径和刚度的倍率没有单位。
这些范围是未标定的仿真设计值，不能作为实物材料参数的测量范围。

.. list-table:: 默认参数分布
   :header-rows: 1

   * - 参数
     - 分布与范围
     - 实际作用
   * - 长度倍率
     - 均匀，0.8–2.8
     - 乘以产品基准线长
   * - 线径倍率
     - 均匀，0.92–1.08
     - 同时缩放线身和尾套半径
   * - 密度倍率
     - 均匀，0.9–1.1
     - 线密度为基准值乘以线径倍率平方、密度倍率
   * - 刚度倍率
     - 对数均匀，0.8–1.25
     - EA/GA 另乘线径倍率平方，EI/GJ 另乘四次方
   * - 接触摩擦系数
     - 均匀，0.4–0.7
     - 写入仿真接触材料
   * - hardening
     - 固定，各轴 0.05
     - 按配置保留，不参与随机化

产品配置保存逐项 provenance。以下为缩放前的连续杆参数，EA/GA 的单位为 N，
EI/GJ 为 N m²，线密度为 kg/m。质量、刚度与阻尼的实物标定仍需要作者补充。

.. list-table:: 产品力学预设
   :header-rows: 1

   * - 产品组
     - 基准线长 (m)
     - 线密度 (kg/m)
     - EA / GA (N)
     - EI / GJ (N m²)
   * - 三个 USB 产品
     - 1
     - 0.026–0.030
     - 900 / 300
     - 4e-5 / 1.5e-5
   * - HDMI
     - 1
     - 0.055
     - 1500 / 500
     - 1.2e-4 / 5e-5
   * - 两个 Cat6 产品
     - 1
     - 0.041
     - 1100 / 350
     - 7e-5 / 2.5e-5
   * - IEC C13 电源线
     - 2
     - 0.078
     - 2000 / 650
     - 2e-4 / 8e-5
   * - Schuko 延长线
     - 3
     - 0.145
     - 2000 / 650
     - 2e-4 / 8e-5

上述材质先验不改变初始塑性曲率的含义。自然曲率、初始塑性曲率和初始摆放形状
分别保存，不能将装载时的随机空间折返当作材料的无载形状。

三维卷绕残余形状
----------------

实验性 ``plastic_history.generator=helical`` 描述绕大半径圆柱逐圈卷绕后的一种
等效残余形状。它直接指定新的加载过程开始时的塑性弯曲状态，不重建绕卷、保持和
卸载的完整历史。已有 ``irregular``、``coil`` 和 ``kinked`` 生成器及旧回合保持原行为。
选择 ``removal_helical_train.json`` 或 ``removal_helical_heldout.json`` 使用新模式。

几何模板以半径 ``radius_m``、每圈轴向进给 ``pitch_m``、旋向和相位定义三维螺旋。
圈数由可用线长决定，不再独立采样与线长矛盾的圈数。线长较短时可以不足一圈。
局部扰动采用三次 B-spline：一组有界控制系数通过分段三次多项式形成平滑函数，
分别改变局部半径、轴向进给和卷绕轴的横向位置。控制系数不是曲线上必须经过的点。
这里的 B-spline 用于残余形状，装载路径仍由原有初始化流程生成。

``removal_helical.json`` 发布以下任务设计范围。它们尚未经过实物测量校准，
不能作为某一型号电线的材料参数或额定弯曲限制。

.. list-table:: 卷绕残余形状先验
   :header-rows: 1
   :widths: 35 25 40

   * - 参数
     - 范围
     - 含义
   * - 半径
     - 0.12–0.35 m
     - 基础圆柱半径
   * - 轴向进给
     - 0.01–0.06 m/圈
     - 相邻圈的名义高度差
   * - 旋向、相位
     - ±1；[-π, π] rad
     - 两种旋向等概率，相位均匀
   * - 控制点名义间距
     - 0.3–0.6 m
     - 按线长设置控制系数数量，上限 128
   * - 半径、轴向进给扰动比例
     - 各 0–0.10
     - 控制系数均位于 [-1, 1]
   * - 卷绕轴横向扰动比例
     - 0–0.05
     - 相对于基础半径
   * - 局部关节弯曲角上限
     - 0.7 rad
     - 拒绝离散过粗或过急的局部弯曲
   * - 非邻接表面间隙
     - 至少 0.001 m
     - 同时检查线径、应变消除段和插头碰撞包络

模板在实际杆单元数量上解析。先求满足线长的连续曲线，再按弧长采样，并将每段弦长
修正为杆的参考长度。该修正在粗离散下会造成半径和进给误差，因此验证脚本同时报告
几何拟合值及分辨率变化。材料标架沿中心线平行输运，再使用求解器自身的
swing-log/twist 坐标得到每个关节的塑性偏移。几何螺旋的挠率不等于材料扭转，
这里的塑性扭转严格为零。现有插头沿端部单元安装，两端连接关节的塑性偏移为零。

该模式要求 ``plasticity.mode=bend``，自然参考为无弯曲、无扭转的直线，
同时禁止叠加其他初始塑性曲率，避免重复计入同一个残余弯曲。
hardening 保留现有固定值，不参与随机化。累积塑性量从零开始，表示以指定残余状态
作为新加载过程的起点，而非推断已有硬化历史。新的加载仍会根据现有屈服阈值产生塑性。

``cable.plasticity.initial_residual_shape`` 保存版本、几何参数、结点向量和全部控制系数，
是重新离散时的权威输入。episode 的 ``plastic_history.resolved`` 另存采样后的点、
标架、曲率和诊断结果。独立的 ``plastic_history`` 随机子流不会改变装载节点、
初始扭转、放置顺序或 hardening。快照继续保存完整求解器状态，支持切断后回放。

初始化诊断中的 ``residual_shapes`` 对每根线报告模板有效性、间隙、最大局部弯曲角、
材料扭转误差和段长误差，并记录相对于指定初始状态的新增塑性角、曲率变化 RMS
及变化关节比例。批次报告汇总 ``settling_curvature_change_per_m``。
候选模板的数量、有效数量和间隙分布另列，不计入物理初始化通过率。
卷绕模板有效不代表线团准备过程保留了该模板：接触、落下和混合可能进一步屈服。
这些变化必须和最终穿透、速度及任务可行性一起检查，不能只展示生成模板。

生成候选和验证自由空间响应的示例：

.. code-block:: bash

   uv run python scripts/generate_cable_episodes.py \
     --config src/cable_sim/configs/episodes/removal_helical_train.json \
     --difficulty all --count 3 --sample-only --output runs/helical_train
   uv run --with matplotlib python scripts/validate_residual_shapes.py \
     --device cpu --output runs/residual_shapes

验证脚本输出 JSON、三维几何预览、实际求解器的无载应变/力矩误差、无载漂移和
端部限力加载后的卸载曲线。可用 ``--skip-plots`` 省略可选绘图依赖，
``--skip-dynamics`` 则只做几何和初始应变检查，报告中明确标记未执行动力学。
自由空间试验关闭重力、地面和 Dahl 内摩擦，以隔离残余状态与弹性响应；
不修改生产配置，也不构成实物标定或机器人任务成功验证。
默认动力学使用 1/600 s 步长、32 次迭代、1 s 端部限力加载和 30 s 卸载，
在所选分辨率的中位档上测试最小局部扰动。报告分别列出无载检查、弹性能量下降、
塑性状态保留和形状恢复检查。有限时间形状恢复要求最终对齐形状误差低于峰值的 80%；
任一必要项未通过时，脚本保存报告并以非零状态退出。弹性能量下降不能单独替代
形状恢复验收。另用相同时间和阻力进行不施加端部拉力的对照，要求其最大漂移低于
加载试验峰值的 10%，且没有新增塑性。原始加载和无载轨迹分别保存在
``release_trace.npz`` 与 ``unloaded_trace.npz``。
可调整 ``--dt``、``--iterations`` 和加载/卸载时长检查数值敏感性。
整线松弛尚未收敛时，不应宣称残余几何已完成动力学验证，相关已有边界见
:doc:`common_cable_physics`。

native cable 后端保留积分得到的线速度，再叠加约束求解造成的位移修正。
旧实现每步用两次 float32 世界坐标之差重新计算全部速度，可能在小时间步下积累
舍入误差，使自由运动依赖场景坐标，并污染低刚度线缆的松弛响应。
运动学物体仍根据实际到达的姿态更新速度，切断或快照恢复后重新建立预测，不增加
需要保存的材料历史。此修复不修改材料刚度、阻尼、屈服阈值或 hardening。
默认观察时间延长用于覆盖较慢的整线松弛，恢复比例判据保持不变。

离散杆的中心线与材料标架建模可参见
`Bergou 等，Discrete Elastic Rods (2008) <https://www.cs.columbia.edu/cg/pdfs/143-rods.pdf>`__。
最小旋转标架的构造背景见
`Wang 等，Computation of Rotation Minimizing Frames (2008) <https://www.ag.jku.at/pubs/2007wjzl.pdf>`__。
两者提供几何与离散化背景，不为上述随机范围或材料塑性参数提供标定依据。

批次诊断、工作空间与 held-out 配置
----------------------------------

``generate_cable_episodes.py`` 保存 ``initialization_attempts.json`` 和
``diagnostics.json``。统计按场景、难度和 evaluation split 分组，保留每次初始化重试的
子种子、阈值、最终测量和拒绝原因。首次通过率的分母是实际执行首次物理初始化的候选数；
最终初始化通过率的分母是执行过新初始化的候选数；逐次通过率的分母是全部新初始化尝试。
快照回放另计，不增加这些分母。

穿透率同时报告最终测量中存在正穿透的比例和超过该尝试配置阈值的比例。
分母是得到有限穿透测量的新初始化尝试数，提前失败且没有测量的次数另列。
这些统计描述初始化结束时的状态，不描述下落或局部混合过程中的瞬时最大穿透。
报告另存筛选前测量与最终接受样本的穿透深度分布。没有测量时，比率为 ``null``，
不会把 ``--sample-only`` 生成的候选当成已通过物理验收的样本。

物理初始化成功后，批量生成默认执行有界的机器人工作空间筛查。
它采样目标电线和 routing 路线上方 60 mm 的接近点，以及 removal 收集区域内的候选点。
routing 路径采样间距不大于 40 mm。每个必要点组至少需要一个可达候选，使用现有 IK，
检查位置残差、朝向残差、关节限位，以及从当前关节位置到候选解的插值路径。
关节路径按最大 0.15 rad 增量采样，使用独立接触缓冲检查跨臂和环境穿透，
保留现有模型的碰撞过滤。查询后恢复机械臂姿态、命令和 IK 目标，不推进电线物理状态。

``workspace_check`` 为 ``passed_screen``、``failed_screen``、``not_run`` 或 ``error``。
筛查不验证稳定抓取、线缆接触过程、实际穿线、剪刀进入、自碰撞规划或连接所有接近点的完整计划。
失败也只适用于所测试的候选、朝向和关节插值。
``--require-workspace-check`` 要求筛查通过才接受该物理回合；
``--skip-workspace-check`` 可跳过并保留未运行标记。
``task_feasibility`` 只有在参考执行成功时记为 ``verified_feasible``，其他情况为 ``unknown``。
控制器失败不作为任务无解的证明，报告分别提供执行覆盖率和执行成功率。

新增 ``removal_benchmark.json``，保留 Core 的无剪切约束。
``simple``、``medium``、``complex`` 分别均匀采样 3–4、5–7、8–10 根线，
要求至少 1、2、3 对线具有交替上下关系，局部混合动作上限分别为 6、10、12。
数量使用 ``removal.wire_count.distribution=by_difficulty``，各等级分布放在 ``values`` 内。
旧默认配置仍使用原 3–40 根分布。新等级是明确的场景控制参数，
``difficulty_validation.status`` 保持 ``uncalibrated``，直到有真实执行结果支持难度排序。

``removal_train.json``、``removal_heldout.json`` 基于 benchmark 配置，
``routing_train.json``、``routing_heldout.json`` 基于原 routing 配置。
共同的 ``splits/product_holdout.json`` 将三个 USB 产品用于 train、两个 Cat6 产品用于 held_out。
解析时检查型号存在、两个集合互斥、当前配置没有跨集合选型；保存清单全文和 SHA256。
这是按产品型号留出的配置，参数范围和夹具布局可以重叠，不代表所有泛化因素均被留出。

.. code-block:: bash

   uv run --no-sync python scripts/generate_cable_episodes.py \
       --config src/cable_sim/configs/episodes/removal_train.json \
       --difficulty all --count 10 --device cuda:0 --require-workspace-check \
       --output ../runs/randomization_train

   uv run --no-sync python scripts/generate_cable_episodes.py \
       --config src/cable_sim/configs/episodes/removal_heldout.json \
       --difficulty all --count 10 --device cuda:0 --require-workspace-check \
       --output ../runs/randomization_heldout

   uv run --no-sync python scripts/audit_cable_randomization.py \
       --input ../runs/randomization_train ../runs/randomization_heldout \
       --output ../runs/randomization_diagnostics.json

汇总脚本读取新批次的报告和各回合当前保存的执行状态，不重新采样或运行仿真。
它保留 train/held_out 各自的统计，检查实际产品交叉、跨 split 物理指纹重复和清单协议一致性。
重复传入批次会报错；发现划分违规时保存诊断并返回退出码 2。

Routing 检查和判定
------------------

默认把九个官方 CAD 分片直接排成 3×3，每格只放一个分片。前排包含 30 mm 标签边，
总外轮廓为 600.2×480.2 mm，安装缝为 0.1 mm。板顶共面，夹具底面位于板面上；
U 通过独立 2 mm 安装转接板连接。保留原 CAD、孔位和厘米到米的单位转换。
来源见 ``assets/manipulationnet/manifest.json``。

随机化安装位置、四分之一转朝向、格子位置、数量和全部五种类型：
F1 round peg、F2 C-Clip、F3 U-Clip、F4 Y-Clip、F5 wire-to-base connector。
新生成场景的 F2/C、F1 圆柱和 F5 支座分别选择用户提供的 ``clip_Xiaolong_v1``、
``round_clip_v1`` 和 ``clip_support_v1``，完整保留原件尺寸，使用 ``local_xy_m``
放置安装脚，不假定新件孔位与板孔兼容。旧记录保留其原有型号。轴向净空按每个实例实际
选择的网格测量，目标路线筛选同时检查线身与插头尺寸，不沿用原 C 的较大通道参数。
随机模式使用原尺寸 U；固定粗线目标显式选择 ``asset=U-Clip-wide``。
新 F5 不附加旧 wire-to-base adapter，在路线中仅用于支座上方的悬停目标，
不将其视为已完成插接。渲染保留底座的锐边，不添加螺丝模型。孔板默认只保留多孔外观，物理接触改用连续
无孔平板，避免孔沿切换接触点。``board.collision=mesh`` 可恢复原始网格接触。
随机 routing 的物理步进施加产品配置中的线性和角向阻力。启动后持续积分，
每个显示帧检查静止窗口，不能只比较窗口两端。默认要求连续两个 4 s 窗口内
最大位置偏移均不超过 20 µm、转角不超过 0.002 rad，帧间位移对应速度不超过
0.5 mm/s；最多实际积分 120 s。阈值与结果分别保存于 ``simulation.routing_rest``
和 ``validation.routing_rest``。原始求解器速度也单独记录，不截断速度。
这是有限精度下的静止容差，不宣称数学上零速度。检查期间和检查后均使用相同的
重力、质量、接触、摩擦、刚度和阻尼，不休眠、不冻结姿态、不改写材料参考形状。
布线场景不创建剪刀或剪切控制器，使用持久接触锚点和完整线缆表面。
初始化未达到容差时记录失败，不能把失败状态当成已经静止的实验初态。

原生接触的静摩擦力使用匹配接触之间的投影力历史，避免在每步重复加载累计切向位移。
诊断查询使用独立接触缓冲，不能打乱求解器的历史行序。快照同时保存匹配几何、摩擦力和
材料历史；旧版休眠快照不能复用，未通过验收的检查点也不会被恢复操作标为合格初态。
小幅 Dahl 反向增量沿实际运动方向更新，并避免 ``1-exp(-x)`` 在零附近的消减误差。
接触点速度先在局部坐标计算，再加入刚体平移差，保留微小转动引起的表面位移。

这些局部修正已通过回归，但当前完整 seed 101 场景仍未通过静止验收。
连续积分的失败诊断测得约 0.446 mm / 10 s 漂移，限力抬起约 36.2 mm，释放后下落约
36.0 mm，物理输入哈希保持一致。该结果不能作为静止初态或完整动力学问题已经解决的证据。
原始记录位于 ``../runs/routing_drift_cause/live_response/validation.json``。

可用以下脚本测量实际空闲漂移，并以有限外力抬起线缆、释放后继续积分验证响应：

.. code-block:: bash

   uv run --no-sync python scripts/validate_routing_idle.py --device cuda:0

脚本记录整个线缆的动态属性和物理输入哈希，检查验证前后均未改变。
它不移动初始姿态、不修改静止速度，也不改写材料参数。
``--measure-unsettled`` 只用于继续测量失败状态；报告保留失败标记，不能使验收通过。

安装包络保留 25 mm 操作间距；安装冲突会重新采样。目标路线从与线径、插头包络相容的
已安装夹具中选择；无法刚性穿过的原尺寸 U 保留为背景夹具。目标保存有序 fixture、穿越或包绕约束、
转向、起终区域和保持时间。转接段使用保留入口/出口切线的曲线，检查完整路线
对原 CAD 的有符号距离、线长、通道线径、保守插头横截面和离散弯曲半径。
最小弯曲半径采用四倍线半径的仿真包络，缺少实物标定，不是厂家弯曲额定值。
几何候选不能证明有完整机械臂可执行路径或夹具的弹性保持力。

初始状态始终是独立采样的散放线圈，再经过物理下落；不会把目标曲线写成默认初值。
背景线与工作线共享接触模型，ID 分开。
成功需要未切断的工作线按材料顺序穿越导向两侧截面、保持在通道内部，或以指定方向
包绕 peg，并且两个端点分别在起终区域、速度低于阈值、持续满足保持时间。
仅靠近 C/U/Y 不算穿越。F5 单独判定悬停区域，不计为插接。刚性 clip 仍不模拟弹性 snap-in。

Removal 检查和判定
------------------

.. image:: images/examples/example_episode_removal_detail.jpg
   :width: 480px
   :alt: 局部抬起、移动和释放后，多根电线在不同交叉处交换上下次序

初始形状是开放的空间折返，连续转向随机路标，且至少两次改变弯曲方向。
检查离散线段与保守插头包络间距，避免预置自穿透；各线装载体积也在高度上分离。
在同一求解器中逐根释放、下落和松弛；尚未释放的线暂时为运动学刚体。
沉降后检查自接触与线间线段距离、实际接触间隙、非有限值、掉桌、
速度和角速度，要求有线间近接触，并至少有两对线在不同交叉处交换上下次序。
这会拒绝只有整根线按高度堆叠的初态。
最终材料中心高于桌面 180 mm 的初态也会拒绝，防止长线挂在停放的机械臂上。
该上限由 ``simulation.maximum_initial_material_height_m`` 控制。
记录线数、接触数、线间近接触、投影交叉、角覆盖圈数和端点空间净空。
后两者是几何代理量，投影交叉不是三维拓扑纠缠度或不可抽出的证明。

形态参考为 `兜中耳机线照片 <https://www.e-earphone.jp/blogs/feature/earphone_karamase>`__
和 `手持乱线团照片 <https://www.awesomeinventions.com/images-totally-relatable/>`__。
这些照片用于调整折返与交叠形态，不用于推断刚度、摩擦或结的拓扑类别。
物理扰动参考 `blender-rope-sim 的局部操作接口 <https://github.com/priyasundaresan/blender-rope-sim/blob/master/knots.py>`__
和 `Grannen 等的生成过程 <https://proceedings.mlr.press/v155/grannen21a.html>`__，
将抬起、移动、释放用于多线混合；未复制其打结轨迹，也不宣称生成了指定结型。
另检查过 DLO-Lab 的 separation 源码，其默认载入预设双线形状，本项目没有把该预设
描述成通用随机线团生成器。

随机路标设有最大行进距离，防止曲率受限的路径一直绕着无法抵达的路标盘圈。
每段转弯的曲率尺度也会变化，避免所有折返采用同一大小。
上下次序统计同时要求对应线对具有三维近接触，仍不等于结型或不可分离性证明。

每根线都注册相同剪刀。只有刀口扫过被捕获的横截面且正在闭合时才能切断。
张开接触、刚体整体平移、拉伸和普通夹爪没有切断入口。每次切断调用原拓扑实现，
重建接触和表面，保存速度、材料历史、原 cable ID、材料区间及插头归属。
fragment ID 由 cable ID 和材料区间生成，继续切同一片段时可通过区间追溯父材料。

目标可以有多根，允许切割区用相对材料长度区间表示，预算计入所有切断事件。
任意非目标误剪或超预算均失败。成功要求所有规定目标材料和其插头完整进入
收集框，按配置容差检查整段横截面及插头代理，再保持指定时长。
默认容差为 2 mm，处理接触求解的微小下陷，不能以中心点进入框代替整段检查。
切断本身不代表移除。

可选 ``removal.constraints`` 支持 ``fixed_endpoint``，通过 cable_id 和 end=0/1
在沉降后固定指定插头。只有提前设置 ``allowed_fixed_remnant_m`` 且固定端片段短于该值，
才可豁免那段材料。默认值 0，必须移除全部目标材料。
随机插接和绕柱约束尚未集成，配置会拒绝，不能只写元数据假称生效。

记录与验证
----------

按本次需求不生成分割掩码或逐像素标注。``--capture`` 可保存干净 RGB 和相机内外参，
隐藏目标辅助线，用于已有 SAM3 脚本的后续输入。
初始化、每次剪切和成功状态分别保存 NPZ/JSON；剪切日志记录材料坐标、位置、
刀口覆盖证据、次数、误剪、片段和移除比例。

.. code-block:: bash

   uv run --no-sync python -m unittest \
       cable_sim.tests.test_episodes cable_sim.tests.test_scissors cable_sim.tests.test_routing -q
   uv run --no-sync python -m cable_sim.examples episode_removal \
       --seed 101 --device cuda:0 --viewer gl --headless --num-frames 4 --capture --test

测试覆盖种子和配置往返、相机/外观隔离、属性写入共享物理模型、
多根线交替剪切、质量长度守恒、其他电线速度和塑性历史保留、
张开/平移负例、误剪永久失败、完整收集和保持条件。
所有数值结果以实际生成目录中的 JSON 为准。没有完成真实场景采集、物理参数实测、
Sim–Real 分割定量评估或通用随机任务参考机器人策略。

简单 removal 的物理参考执行：

.. code-block:: bash

   uv run --no-sync python scripts/validate_cable_episode_removal.py \
       --device cuda:0 --seed 101 --rgb --output ../runs/episode_removal_reference

该控制器使用已知材料坐标和鼠标式力抓取，先抬线、闭合注册剪刀，再逐段搬运，
并根据插头实际碰撞包络修正尚未完全进入收集框的端头。它不直接设置 cable 位姿，
不改变收集框，不绕过任务监视器。只针对这个简单种子验证，不是通用解缠策略。

双臂集成验证（收紧线团前，2026-10-25）
--------------------------------------

56 项相关单元测试通过，包含原有 routing、剪刀和双 Franka 回归测试。
新增检查覆盖：不追加直线引出段、改换目标不改变初态、参考控制器不移动随机端点、
有限速度关节命令、腕部剪刀连接、剪后机器人索引与接触几何保留、机器人快照恢复。

seed 101 的六个参考初态均通过物理验收。当前记录位于
``../runs/random_dual_franka/reference_initializations_final``，总报告为
``../runs/random_dual_franka/verification.json``。以下数值来自实际诊断：

.. list-table:: 含双 Franka、无直线引出段的初态
   :header-rows: 1

   * - 场景 / 难度
     - 线数
     - 最大穿透 (mm)
     - 最大线速度 (m/s)
     - 线间近接触
   * - routing / simple
     - 1
     - 0.0016
     - 0.00557
     - 0
   * - routing / medium
     - 2
     - 0.0295
     - 0.01061
     - 13
   * - routing / complex
     - 3
     - 0.2673
     - 0.10499
     - 91
   * - removal / simple
     - 2
     - 0.0029
     - 0.00222
     - 4
   * - removal / medium
     - 4
     - 0.0102
     - 0.00151
     - 64
   * - removal / complex
     - 6
     - 0.2036
     - 0.01241
     - 199

实际物理步进中，routing 与 removal 的测试末端分别移动 22.36 mm 和 14.14 mm，
模型机器人位姿与 FK 的最大分量差为 2.38e-7；腕部刀具位姿差小于 1e-7。
两种场景都验证了位姿、速度、七个材料历史数组的逐位恢复。
可用已初始化的两个 episode 重复检查：

.. code-block:: bash

   uv run --no-sync python scripts/validate_cable_episode_robots.py \
       --routing ../runs/random_dual_franka/reference_initializations_final/routing_simple_101/episode.json \
       --removal ../runs/random_dual_franka/reference_initializations_final/removal_simple_101/episode.json \
       --device cuda:0

报告保存在 ``../runs/random_dual_franka/robot_validation/validation.json``。
这些检查验证集成、初始化与机器人执行接口，不表示任意随机任务已经自动完成。
一次无直线引出段的简单参考尝试因未形成稳定双指接触而暂停，任务仍为未成功，
记录在 ``../runs/random_dual_franka/removal_random_101/episode.json``。

接入双臂前的验证记录（2026-10-25）
----------------------------------

以下历史记录来自尚未接入双臂、还保留直线引出段的版本；不可作为当前双臂执行的验证。
在 RTX 3070 上运行 seed 101 的六个参考配置，均通过物理初始化验收。
下表是实际保存结果，不是阈值或预期值。routing 中等场景第一次掉桌，
已保存拒绝记录，仅重采样初始化后通过。所有六个场景的机器人参考执行仍为 not_run。

.. list-table:: 初始化结果
   :header-rows: 1

   * - 场景
     - 难度
     - 线数
     - 最大穿透 (mm)
     - 最大线速度 (m/s)
     - 线间近接触
   * - routing
     - simple
     - 1
     - 0.060
     - 0.00113
     - 0
   * - routing
     - medium
     - 2
     - 0.140
     - 0.06616
     - 45
   * - routing
     - complex
     - 3
     - 0.181
     - 0.01335
     - 100
   * - removal
     - simple
     - 2
     - 0.010
     - 0.00862
     - 13
   * - removal
     - medium
     - 4
     - 0.816
     - 0.01427
     - 98
   * - removal
     - complex
     - 6
     - 0.150
     - 0.00158
     - 275

另一次完整的简单 removal 参考执行已通过：有效切断一次，无误剪，
两片段及原插头全部进入预先设置的收集区，移除比例 1.0，保持 0.6 s。
使用已知材料坐标的鼠标式力抓取，没有直接设置线身位姿。
记录位于 ``../runs/episode_removal_reference_verified``，包括
``before_cut_rgb.png``、``after_cut_rgb.png``、``removed_rgb.png`` 和各阶段 NPZ/JSON。
这是该简单回合的执行验证，不把它转移为其他五个任务已执行的证据。

重复原生 GPU 初始化时，采样配置指纹一致，最大位置差异实测 4.26 mm。
因此精确场景复现采用保存的初态快照。routing/removal 两个 GL 启动回放均验证了
位姿、速度和七个材料历史数组逐位一致；后续动态轨迹仍可能有 GPU 非确定性。
相机与外观变体的实际 GL 比较也已通过：初态所有数组逐位一致，RGB 图像发生变化。
相机或外观单因素比较可以复用同一物理初态：物理指纹忽略渲染属性，
但包含几何、质量、力学、加载节点、放置顺序和固定端约束。

汇总见 ``../runs/cable_episodes_final/validation.json``，
原生重复测量见同目录 ``reproducibility.json``，测试日志为 ``unit_tests.log``。
38 项新旧测试通过。两个新增 GL demo 已使用 ``--headless --test --capture`` 实际启动。
细小切片仍受原有求解器步长和杆单元分辨率限制，任意交互动作没有完成大规模稳定性验证。

电线数量的高斯采样
------------------

removal 默认使用 ``removal.wire_count`` 中的截断整数高斯：范围 3–40 根，
均值参数 11.395191967144617，标准差参数 9.400365676248038。
取整前的截断区间为 [2.5, 40.5]，使 3–9、10–20、21–40 根的概率约为 30%、50%、20%。
这两个参数描述截断前的高斯，不是截断后的样本均值、标准差。
它们是为用户指定比例计算的回合设计值，没有厂家测量含义。
此配置优先于旧的难度 ``wire_count_range``；routing 背景线数量不受影响。
设置 ``{"distribution": "constant", "value": 5}`` 可固定五根。

批量生成和预览导出在批量大小不小于 10 时，根据 ``batch_bands`` 选择种子，
10 个成功样本分别为 3、5、2 个。配额筛选不覆盖任何已采样的线数，
因此单独重放 seed/config 仍得到同一个数量；初始化重采样只改 initialization 子种子。
``--independent-counts`` 关闭批次配额。样本仍要通过相同的物理接触、速度和穿透检查。
大量电线的装载采用有间隙的顺序放置后释放，日志记录实际放置平移；
默认从完整的两轮局部准备计划中抽取至多 12 个动作。
准备动作使用限力的移动弹簧，转动保持自由，记录请求与实际到达路径。
速度、角速度或穿透未达标时继续沉降，最多延长配置的八秒，然后拒绝未达标状态。

数量分布与大线团的实际检查
--------------------------

固定统计种子 20261025 抽样 100000 次，3–9、10–20、21–40 根
分别为 30422、49526、20052 次。独立的十回合候选批次满足 3/5/2 配额。
单元回归共 61 项通过，包含计数概率与边界、子种子隔离、剪刀触发、
片段材料归属和限力准备动作保持材料动态等检查。

物理初始化已验证 seed 101 的 10 根样本及 seed 113 的 22 根样本
（medium，实际初始化子种子保存在各自回合记录中）。最大几何穿透
分别约为 0.84 mm 和 1.59 mm，均小于配置的 2 mm 上限。
22 根样本的最大线速度约为 0.022 m/s，线团最高材料中心约在桌面上 0.124 m。
这是实际样本的结果，不代表 3–40 根范围内的每个种子都能通过初始化。
失败候选会保留拒绝原因，批次继续选择种子并补足配额。

动画使用真实初始化位姿和原双臂控制器。当前十根线的控制预览中，
机器人因未确认稳定双指抓取而暂停，任务完成状态为 false。
这些动画不构成随机 routing 或全部目标片段移除的自动成功验证。

当前快照回放交付
----------------

按最后确认的范围，只使用已有状态，不继续生成新的物理初始化。
``../runs/snapshot_demo_previews_20261025`` 含 routing 和 removal 各五张初态图，
各一段从快照开始的动画，以及每个回合的完整 JSON/NPZ 状态。
routing 的五个状态均为单根工作线，没有背景电线；三个难度的默认背景数量也均改为零。
五个 routing 物理输入指纹互不相同：四个来自已有单线状态，第五个从已有状态中
剔除了背景线的物理和渲染对象，保留工作线、双臂、速度和材料历史，没有推进物理时间。
这一派生操作在对应回合的 ``snapshot_derivation`` 中明确记录。

新增 ``--snapshot-only`` 严格模式。它要求 ``--episode`` 与已有合格的
``initial.npz``，缺少文件或指纹不符时直接报错，不回退到生成器或下落沉降。
原有双 Franka 启动脚本支持该模式；具体命令见中文教程的“已有快照的快速回放”。
``scripts/replay_cable_episode_snapshots.py`` 可从已保存的清单重新整理图像和动画，
不会调用初始化 worker。

回归测试 62 项通过，之后补充验证三个难度默认 routing 均为一根线。
十份快照的位姿、速度与全部材料历史数组均与各自源文件逐项相等，图像为 1024×1024，
两个原启动入口也已实际验证可恢复保存状态。核查结果见输出目录的
``snapshot_checks.json``、``tests.log`` 和视频检查报告。
本次图库保留现有样本的数量，不为凑齐新高斯分布的批次配额重新采样。

复用原 cable 产品库、Cosserat/刚柔耦合、接触摩擦、剪刀、瞬时材料断开、
断面渲染和原双臂控制器。新增任务与随机配置层、物理准备/验收、材料任务判定、
快照回放与无覆盖标注的视觉导出。局部准备中的限力牵引只用于新初始化，
本次快照回放不执行该准备。

动画为控制预览。线团参考控制器未确认稳定双指抓取时会暂停，未标记为移除成功。
通用双臂自动 routing、全部片段抓取回收，以及 SAM3 的 Sim–Real 定量评估仍未完成。
非圆截面、自动插接和绕柱初始化仍受本文前述模型能力限制。
