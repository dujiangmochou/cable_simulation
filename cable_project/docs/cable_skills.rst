.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

可独立调用的线缆动作
====================

``cable_sim.skills`` 是实验 API。调用者提供 goal，调用 ``start``、``tick``、
``cancel``，根据结果决定下一动作。Removal 可使用下述有界任务 FSM；当前没有 Gymnasium 环境。
旧 Z 固定任务及行为克隆代码已移出工作区；以下较早的运行记录仅为历史证据。
动作接口和支持布局可能调整。

随机 Z-harness 的 Type-C 抓取
---------------------------

``scripts/run_harness_typec_grasp.py`` 使用 Z-harness 的随机空间线缆初态，
先让未夹持的线缆在重力下沉降一段时间，再调用 ``GraspCable`` 抓取 1 号 Type-C 接头的
外壳。接头位置和姿态来自仿真真值；这个入口不是视觉识别策略。它检查双指垫的
实际接触载荷，并在抬升时检查端头上升和相对滑移；不会通过固定约束夹住端头。
运动检查覆盖机器人与场景，线缆接触由动作反馈监控。遮挡、不可达、碰撞或滑移
可能导致失败，不能保证所有随机种子都可抓取。

.. code-block:: bash

   uv run --no-sync python scripts/run_harness_typec_grasp.py \
     --seed 20261028 --output outputs/harness_typec_grasp

``--device cpu`` 可用于无 CUDA 设备的环境，但物理仿真可能很慢。``--scene``
接受使用 ``random_spatial_bights`` 的 Z-harness 场景，线缆两端都必须是
USB-C。结果写入 ``grasp_report.json``，逐步状态和反馈写入 ``actions.jsonl``；
初始化几何检查失败也会记录失败原因。``--grasp-local-z-m`` 调整沿接头局部轴的
抓取点，默认值为 -0.014 m。一次 RTX 3070 测试中，种子 20261028 抬升了
15.3 mm；种子 20261029 因 PEG 碰撞检查失败，20261030 因指垫接触线身失败。
这三个结果不代表随机场景的成功率。

连续 Removal 任务
-----------------

``RemovalTaskFSM``、``RemovalTaskConfig``、``RemovalTaskState`` 和 ``SkillExecutor``
是 ``cable_sim.skills`` 的实验 API，仅支持 ``EpisodeSkillContext`` 的 removal 安装。
``scripts/run_cable_task_fsm.py`` 在 60 Hz 物理时钟上串接原动作。
任务规则只读取 resolved episode 的 ``task``，调度 JSON 只调整尝试次数、时间与现有动作 goal。
Core/Extended 标签必须与该 episode 的零/非零剪切预算一致。该入口不安装旧 reference controller。

实际状态转移如下。动作 RUNNING（包括 CLEANUP）期间只 tick 当前根实例。
终态命令完成一个物理周期后消费一次，再交接下一实例。

.. list-table::
   :header-rows: 1

   * - 当前状态
     - 实测结果/条件
     - 下一状态
   * - SELECT
     - 全部原目标片段和接头已包容、无机器人接触/支撑
     - VERIFY
   * - SELECT
     - GT 端点/切面内侧候选通过遮挡、宽度和现有抓取预检
     - GRASP
   * - SELECT
     - 有界刷新后仍无可用候选
     - STOPPED(NO_GRASPABLE_TARGET)
   * - GRASP
     - DONE/GRASPED
     - PULL
   * - PULL
     - DONE/FREE；DONE/EXPOSED
     - PLACE；新的有界 PULL
   * - PULL
     - DONE/BLOCKED
     - Extended 有合法切点/预算时 CUT，否则 RECOVER
   * - PULL
     - WORKSPACE_LIMIT 或失败
     - RECOVER
   * - CUT
     - 权威事件确认提交且撤剪完整，或 DONE/ALREADY_FREE
     - PULL，重新判定可搬运性
   * - PLACE
     - DONE/PLACED
     - SELECT，重新检查所有原目标
   * - RECOVER
     - 有界重规划、真实支撑换抓、支撑释放/撤离
     - PULL 或 SELECT；无解/预算耗尽为 STOPPED
   * - VERIFY
     - 连续满足原任务 hold_seconds；材料离篮/机器人接触
     - SUCCESS；SELECT 并重置保持计时
   * - 任意执行状态
     - 取消/任务超时
     - 原动作收尾后 STOPPED；收尾失败/硬上限为 ERROR

任务监视层复用未修改的 ``TaskMonitor`` 全材料/接头几何与权限检查，并独立增加释放条件。
TaskMonitor 自身的几何保持结果不直接用于任务成功。新的保持计时只在无根动作的 VERIFY
状态推进，时间来自原 ``task.hold_seconds``，不会采用 Place 的局部 0.5 s。
原材料区间、接头身份和全部后代始终保留；仅遵守原任务明确声明的固定残端豁免。

默认每原目标上限为：抽拉 12、重规划 2、同臂换抓 2、剪切尝试 2、抓取 6、放置 3、恢复 5。
任务默认给 PlaceCable 指定已有的 ``release_mode="inside"``：跨桌边后缓慢降入篮内再释放，
避免从全线清桌高度直接自由落下。独立 PlaceCable 的默认行为保持原样。
剪切尝试上限不能增加 TaskMonitor 的剪切预算。任务无进展上限为 10 次终态，候选刷新 3 次，
间隔 0.25 s；一次恢复窗口为 25 s，取消独立宽限为 18 s。材料位移高水位增加至少 2 mm
或新增原材料落篮才重置无进展计数，普通 DONE 不重置。恢复支持建立使用检查后的短距离
降低；无实际支撑时不会开爪。首版不保证能为任意受阻材料找到支撑或新抓点。

``cut_sites_m`` 以原材料弧长指定剪点先验。默认允许先验失败后继续搜索任务许可区间；
启用 ``cut_sites_only=true`` 后，调度只尝试该字典中明确列出的剪点，不为未列出的线
或已拒绝的先验自动另选一刀。修改先验仍须满足原 TaskMonitor 的区间、材料身份与总预算。
``max_cuts`` 是每根原线的尝试次数上限，与任务全局剪切预算分别计数。

候选同时检查已有接头后壳和前端，RJ45 仍仅使用已限定的硬壳区域。候选必须通过
闭爪扫掠和可达性检查，实际抓取仍需真实指垫载荷及抬升验证。支撑恢复释放完成后，
失败抓点记录更新为落稳后的观测位置，避免端点下落本身立即触发同点重抓。

.. code-block:: bash

   uv run --no-sync python scripts/run_cable_task_fsm.py \
     --profile core --record-poses --output outputs/my_core_task
   uv run --no-sync python scripts/run_cable_task_fsm.py \
     --profile extended --task-config src/cable_sim/configs/skills/removal_task_extended.json \
     --record-poses --output outputs/my_extended_task
   uv run --no-sync python scripts/run_cable_task_fsm.py \
     --profile core --cancel-after 3 --record-poses --output outputs/my_cancel_task

``--episode`` 使用已有 ``skill_fixture`` 安装，``--checkpoint`` 必须同时提供匹配 episode。
若检查点已持有材料，另给 ``--held-handle`` JSON；入口先核对真实夹持，再从 PULL 续跑。
已处于张刀对齐阶段的剪切检查点可显式给 ``--checkpoint-state cut``。
入口复用原剪切规划解析 feed/roll，再核对权限、夹持、实际对齐、张刀和低速条件；
该入口仅用于披露范围的阶段续跑，不作为 SELECT/PULL 到 CUT 的完整任务验证。
所有检查点起步均标注为续跑/集成测试，不计作从原初态完成。
报告将 ``task_goal_satisfied`` 与 ``episode_success_claimed`` 分开；后者还要求从原初态起步。
内置输入仍是三线、单目标的明确动作夹具，不代表随机任务的成功率。
内置 Extended 的原远端固定且 ``allowed_fixed_remnant_m=0``：剪后残段及原接头仍须计入任务，
此输入不保证存在可完成的全材料回收解。不能通过改目标集合或放宽监视条件消除该限制。

``task_transitions.jsonl`` 保存转移原因、实例/goal/结果、材料解析、进展、尝试计数与事件引用。
``actions.jsonl`` 保持指令前决策和单周期 ``post_execution``，无动作阶段也记录完整保持命令。
``task_report.json`` 汇总终态、初始化失败、权限/预算、原目标去向、恢复和输入/代码来源。
可运行 ``uv run --no-sync python scripts/validate_cable_task_fsm.py --run outputs/my_core_task``
核对记录。``physical_checks.json`` 的 passed 表示控制与来源契约通过，任务成功仍须查看
``task_report.json`` 的 state 和任务监视结果；有界 STOPPED 可以通过记录审计。
``start/final``、``phases``、``events.json`` 及可选 30 Hz ``recording.npz`` 可直接交给原保存态渲染器，
渲染不推进物理。实际运行结果与限制以新运行目录报告为准。

执行与状态
----------

``start(context, goal)`` 固定目标，读取当前状态，不步进、不重建场景。
``tick(context, observation, control_dt)`` 返回 ``SkillResult``。
``cancel(context, reason)`` 只请求收尾，后续 tick 继续执行。
所有超时都使用仿真时间；runner 是唯一的物理时钟。
同一实例运行中再次 start 抛出 ``ACTION_ALREADY_RUNNING``；同一 context
启动另一个根动作抛出 ``CONTEXT_ACTION_RUNNING``。换抓和放置的内部子动作
共享父动作的控制权。已终止实例可以重新 start，新实例 ID 和阶段状态重新初始化。
重复 cancel 保留第一次请求和收尾期限。重复读取同一仿真时刻不会再次推进控制阶段，
稳定窗口和滑移观察只累计已推进的仿真时间，首个 tick 不预支一个观察周期。
终态的 status/outcome/reason、phase、metrics 和材料 handle 保持不变；后续 tick
只返回 context 当前持有的驱动目标，不重放事件，也不覆盖下一动作的控制目标。
goal 可给 ``timeout_s``，库默认 30 s；runner 使用 ``--seconds`` 提供默认值，
显式 goal 的 timeout_s 优先。示例为较长搬运单独给出 60–65 s 的预算。

``SkillResult`` 包含 ``status``、``outcome``、``reason``、``command``、
``phase_id``、``metrics`` 和可选 ``handle``。
状态为 RUNNING、DONE、FAILED、CANCELLED。
DONE 只表示动作结束，例如 PullCable 的 BLOCKED 和 WORKSPACE_LIMIT 都可以正常结束。
动作不设置 TaskMonitor 的成功标志。

每次 command 都带完整关节目标和刀具通道。未使用的机械臂继续保持原驱动目标。
动态夹爪同时保留有限闭合力通道（0–15 N），沿用 Z-harness 的驱动方式。
夹持依据两侧指垫对指定材料的求解法向载荷，不把接触穿透深度当成载荷。
抓取还要求材料实际抬升至少 8 mm，且相对滑移小于 5 mm。
抓持句柄包含原 cable ID、原材料弧长（m）、机械臂、抓取模式和接头身份，
不保存权威 body/component 索引，也不创建吸附或焊接。
切断后按原始材料身份重新查询连通段。

公开调用方式：

.. code-block:: python

   from cable_sim.episodes import EpisodeRecord
   from cable_sim.skills import EpisodeSkillContext, GraspCable, SkillStatus

   context = EpisodeSkillContext.from_episode(
       EpisodeRecord.load("runs/my_action/episode.json"),
       checkpoint="runs/my_action/start.npz",
   )

   action = GraspCable().start(context, {
       "cable_id": "wire_000", "material_s_m": 0.0,
       "arm": 0, "mode": "connector", "end": 0,
   })
   observation = context.observe()
   result = action.tick(context, observation, 1 / 60)
   context.apply(result.command, 1 / 60)
   context.advance(1 / 60)  # 仅 runner 调用，也推进终态指令周期

上述代码展示一个控制周期，外层调用者继续重复 observe/tick/apply/advance，
直至动作返回终态。动作间要先完成前一终态指令的控制周期，再启动下一个动作，
避免同一仿真时刻重复提交。``from_episode`` 只用于动作开始前的装配/兼容恢复，
不能在 tick 中调用；无检查点时，初态的物理沉降和资格检查由调用者负责。

``EpisodeSkillContext`` 使用动态机器人关节驱动，沿用 Franka URDF、
原 IK/CartesianServo 和共享 VBD cable/contact solver。
现有气动剪刀仍使用随腕部更新的规定运动，其反力没有完整传回动态腕部。
因此记录为 ``dynamic_joint_drives_prescribed_pneumatic_cutter``，不称作完整动态刀具。
旧 EpisodeRobots 入口仍默认使用规定 FK；新入口不创建旧 reference controller。

``ZHarnessSkillContext`` 使用原 DynamicArms 双臂动态驱动，
仅调用局部阶段控制，不调用 ``Experiment.command`` 启动完整任务。
局部动作只保留本目标所需的原控制阶段；原 75 状态入口保持可用。
所有新观测标记为 ``observation_source=ground_truth``，同时记录仿真时间和
``step_count``（本次 context 装配以来的控制周期编号）。GT 路径读取当前
``asset.state``，不读取初始或输出缓冲。旧运行保留其原有 ``simulation_truth`` 标签。
已有视觉入口保持原状。未提供的执行后指标写为 null，材料解析失败另记具体原因。

runner 对每次 tick 返回的完整命令执行一次 apply 和一次 advance，包括终态周期。
``actions.jsonl`` 的 observation/time/status 是指令前状态与决策，
``post_execution`` 是同一指令推进物理后的时间、步号、末端、夹爪及材料反馈。
终态决策之后若物理积分抛错，单独保留 physics_error，不把它算作物理通过。
``--max-sim-seconds`` 限制初始化后的总运行仿真时间（默认 180 s），
``--cancel-after`` 按各动作的仿真经过时间请求取消。

动作与现有实现
--------------

.. list-table::
   :header-rows: 1
   :widths: 15 36 49

   * - 动作
     - 复用依据
     - 独立目标与结束条件
   * - MoveTo
     - FrankaFixture IK、CartesianServo、WorkcellClearance
     - arm；世界/夹具参考系的 target_pose（m, xyzw）或 joint_target（rad, m）；实际误差达标后 REACHED。
   * - GraspCable
     - 端点/十线流程的接头局部抓点、裸线半径、双侧指垫接触和抬升检查
     - cable_id、material_s_m、arm、mode=connector/bare；接头另给 end；接近、对齐、闭爪、抬升，接触和相对滑移达标后 GRASPED。
   * - PullCable
     - 原材料区间、片段距离、十线弹性反力估计
     - handle、direction/target_m、distance_m、speed_m_s、load_limit_N；短段规划与反馈执行；FREE、EXPOSED、BLOCKED、WORKSPACE_LIMIT。
   * - RegraspCable
     - 相同接触抓取过程与原材料坐标解析
     - handle、新 material_s_m、receiving_arm；双臂先建立接收夹持再松开旧爪；单臂需要实际支撑；REGRASPED。
   * - CutCable
     - TaskMonitor 权限、刀口对齐/闭合条件、EpisodeRuntime.cut_connection
     - handle、切点 material_s_m 或 interval_m、可选 task_rules；PREPARE、PLAN_CUT、APPROACH、INSERT_CUT、ALIGN_CUT、CLOSE_VERIFY、RETRACT；CUT 或 ALREADY_FREE。
   * - TransportCable
     - 原抓持反馈、Franka 控制、实际材料距离与载荷检查
     - handle、target_pose/target_m 或 region_m，可选 waypoints；检查当前段可搬运，再通过机械臂搬运；TRANSPORTED。接头搬运可选择 orientation_mode=downward_exit，复用原线尾朝下引导并释放轴向转角。
   * - ReleaseCable
     - 原开爪、撤离、接触与区域几何检查
     - handle、region_m、retreat_pose；可用 release_region_m 单独限定开爪前的释放包络，最终验收仍使用 region_m；OPEN、WITHDRAW、VERIFY_RELEASE；实际脱爪并落在支撑区域后 RELEASED。
   * - PlaceCable
     - TransportCable、ReleaseCable、当前连通段几何检查
     - 同上；TRANSPORT、RELEASE、CHECK_COMPONENT；当前段稳定留篮后 PLACED。
   * - RouteCable
     - 可复用的几何路径、MoveTo 和材料中心线反馈
     - 已抓取接头的 handle、fixture_id、direction 和世界坐标 target_pose；路径及实际线身绕行均达标后 ROUTED。支持 Z-harness 的当前物理模型，见下文限制。

抓持失败、真实滑移、不可达目标、路径受阻和超时返回具体原因。
一般取消保持有效驱动目标，等待有界减速；未建立的抓取会开爪并小幅撤离。
切断取消会先张刀撤出；已提交的拓扑变化不回滚。
默认空爪撤离只约束位置；显式指定 retreat_pose 时同时保持目标姿态。
PlaceCable 进入时若当前段已完整位于验收区域，先复核真实夹持，再直接开爪和留篮检查，
不重复把材料搬出篮子再搬回。
收尾受阻或超时返回 FAILED，不能把未完成撤离记录成 CANCELLED。
组合动作取消会传到当前子动作，不释放已经成立的支撑夹持。
单臂换抓先连续确认真实支撑接触，再松开原抓持。当前 removal 安装只有左臂带夹爪，
右臂为剪刀，因此该安装只支持单臂支撑换抓；不能据此声称双夹爪交接已验证。

指定的搬运位姿需要落在实际工作空间内。线尾朝下模式先在独立 FK 模型中
逐段预演整个夹持路径，包含桌面、篮壁、挂钩及机器人自碰撞检查，然后实时执行。
不以单个远端 IK 失败代替整条路径判定。MoveTo 首版支持无碰撞运动，
接触抓取、入槽和插入由对应动作承担；未提供任意接触运动规划器。

CutCable 仅支持已有材料单元之间的连接，不在单元内部新增分裂。
它直接调用 ``cut_connection`` 断开约束，不引入断裂模型。
提交前与提交边界均检查 TaskMonitor 的原任务目标、允许区间和计数，
并检查当前夹持与刀口条件。Core 的零预算在移动剪刀前拒绝。
记录的触发方式为 ``aligned_existing_connection_command``，不是自动刀刃交叉事件。
刀口进入与退出使用既有 insertion_clearance/insertion_spline 检查的关节分支。
闭刀前先通过实际刀具位姿复核静止对齐；闭刀期间保持关节目标，
沿用原控制器在下一物理控制区间首次接触时提交约束断开的门限。
提交边界仍要求实际对齐误差小于 2 mm、方向误差小于 0.035 rad。
不会等待刀刃持续挤压未断开的连接后放宽对齐门限。

可选 ``alignment_capture_distance_m`` 允许完成进刀后在不超过 10 mm 的
范围内使用已有反馈伺服对齐，默认 1.5 mm。它用于补偿动态实际末端与
名义 FK 的差异，不改变最终剪切见证。检查点续跑可显式使用
``--apply-cut-feedback`` 更新这一参数，保留既有进刀进度与物理历史。

``basket_id="collection"`` 为当前桌侧篮生成先前退、抬高、再跨桌边的检查路径。
抬高量按当前连通段的材料长度计算；它和显式 target_pose/waypoints 互斥。
任意篮子、未实现的抓取端朝向或路径规划失败均返回明确原因。

支持范围与输入
--------------

内置 ``core``、``extended`` 是明确选择的三线、分离摆放动作夹具，
使用现有 ``usb_cc_60w_pvc_0p5m_black`` 模板和原材料模型。
Core 的预算为 0；Extended 的预算为 1，远端有任务声明的固定端约束。
这是动作验证输入，不是随机 Removal-Core 策略已解决的证据。
验收篮沿用原桌侧深篮，尺寸为 0.55 × 0.85 × 0.35 m，挂在左桌边，长边与桌子侧边等长。
版本 3 保存这个安装布局；先前桌面托盘的失败/中断输入保留，当前默认不再使用。

``--episode`` 和 ``--checkpoint`` 要求匹配的、包含 ``skill_fixture`` 安装信息的
完整动作初态或检查点；不把旧规定 FK 检查点静默解释为动态关节检查点。
兼容恢复保留位置、速度、材料历史及可保存的接触历史。
同一短序列内动作之间不重建或恢复状态。

独立运行
--------

代码位于 ``src/cable_sim/skills/``：``_core.py`` 定义契约和有界收尾，
``_actions.py`` 实现共用/removal 动作，``_context.py`` 与 ``_dynamics.py``
适配真值观测、驱动和唯一物理时钟，``_harness.py`` 提供新实验所需的场景适配，
``_profiles.py`` 装配明确选择的测试输入。配置和回归分别位于
``src/cable_sim/configs/skills/``、``src/cable_sim/tests/test_cable_skills.py``。
公开符号由 ``skills/__init__.py`` 的 __all__ 和 ``docs/api/cable_skills.rst`` 列出。

已有 ``_episode_runtime.py`` 只补了可选 robot factory、保持旧默认行为的 asset-step
覆盖点和 TaskMonitor 的非提交权限查询。
独立入口为 ``scripts/run_cable_skill.py``，保存态渲染入口为
``scripts/render_cable_skill.py``，用户可见变更另有 Towncrier fragment。

所有命令从 newton 主树执行，输出必须为新目录。

.. code-block:: bash

   uv run --no-sync python scripts/run_cable_skill.py \
     --skill MoveTo --profile core --seconds 8 \
     --output ../runs/cable_skills/my_move

   uv run --no-sync python scripts/run_cable_skill.py \
     --skill GraspCable --profile core --seconds 25 \
     --output ../runs/cable_skills/my_connector_grasp

   uv run --no-sync python scripts/run_cable_skill.py \
     --skill GraspCable --profile core \
     --goal src/cable_sim/configs/skills/bare_grasp.json --seconds 25 \
     --output ../runs/cable_skills/my_bare_grasp

   uv run --no-sync python scripts/run_cable_skill.py \
     --profile core --sequence src/cable_sim/configs/skills/core_sequence.json \
     --seconds 65 --output ../runs/cable_skills/my_core_sequence

   uv run --no-sync python scripts/run_cable_skill.py \
     --profile extended --sequence src/cable_sim/configs/skills/extended_sequence.json \
     --continue-on-done --seconds 50 \
     --output ../runs/cable_skills/my_extended_sequence

``--sequence`` 接收有限 JSON 列表，每项含 skill、goal 和可选 role。
``handle="$previous"`` 引用前一成功动作返回的材料句柄。
前置抓持使用 ``role="preparation"``，不与被测动作混记。
BLOCKED/WORKSPACE_LIMIT 默认停止列表；显式 ``--continue-on-done`` 才继续。

记录与检查
----------

``actions.jsonl`` 每行保存仿真时间、skill/instance/phase ID、goal、原材料和当前连通段、
观测、实际提交指令、status/outcome/reason、指标、执行模式、观测来源和检查点来源。
``invocation.json`` 保存实际命令；``implementation.json`` 和 ``source/`` 保存代码来源；
``start/final``、``boundaries/``、``phases/`` 保存完整动作状态；
``keyframes.npz`` 保存阶段边界刚体位置。新记录的 command_applied 字段区分指令提交与提交失败。
``report.json`` 明确声明没有据此认定 episode 成功。
失败和中断输入保留，不覆盖历史成功记录。

保存的 removal 动作状态可直接渲染，不进行物理步进：

.. code-block:: bash

   uv run --no-sync python scripts/render_cable_skill.py \
     --run ../runs/cable_skills/connector_load_feedback_01 \
     --checkpoint final.npz --output /tmp/cable_skill_grasp.png

.. code-block:: bash

   uv run --no-sync python -m unittest cable_sim.tests.test_cable_skills \
     cable_sim.tests.test_physical_checkpoint \
     cable_sim.tests.test_physical_cut_connections \
     cable_sim.tests.test_physical_servo_tracking

本轮物理记录
------------

录像时给独立 runner 添加 ``--record-poses``。它保存每个实际控制观测对应的
30 Hz 位姿、仿真时间和动作阶段，终态也保留一帧。回放独立执行，不推进物理：

.. code-block:: bash

   uv run --no-sync python scripts/run_cable_skill.py \
     --episode ../runs/cable_skills/connector_side_02/episode.json \
     --checkpoint ../runs/cable_skills/connector_side_02/start.npz \
     --sequence src/cable_sim/configs/skills/core_sequence.json \
     --continue-on-done --record-poses \
     --output ../runs/cable_skills/my_core_video_run
   uv run --no-sync python scripts/render_cable_skill_video.py \
     --run ../runs/cable_skills/my_core_video_run \
     --output ../runs/cable_skills/my_core_video_run/actions.mp4

视频不插值或修改物体位姿，只选取对应时间前的最近真实样本；最后保留 2 s
终态便于观察。近景按 goal 指向抓点、刀口、Y 通道、peg 或接口，和全景共用同一
记录位姿；各视频旁保存实际使用的 renderer 源码及哈希。剪切回放在事件发生后切换到保存的
切后拓扑，目前只支持单次新剪切；恢复的原检查点和冷接触来源保存在运行目录中。
视频旁的 ``.render.json`` 记录原始位姿文件哈希、帧数和回放方式。

其余动作的视频、独立 goal、调用参数和来源集中在
``../runs/cable_skills/action_videos_20261109_01/``。``index.html`` 可直接播放各段，
``index.json`` 保存每段的动作结果和来源，``audit.json`` 保存完成后的核对结果。
接头抓取片段从已验证的连续录像中按原动作实例切出，保留原位姿、时间和指令；
其他新片段使用各自记录的独立调用。Y1 展示张紧和下压，PEG 展示下绕和退出，
两者都从原成功场景的指定阶段续跑，不代表从任意初态完成整个 Harness。

较早的非积分阶段日志省略 ``integral_correction_m``；恢复时沿用原
``RoutingTask._next`` 的阶段归零规则，已有记录值则完整保留。
PEG 的辅助臂上游保持和实际供线偏移也从记录恢复，保持目标由记录的 nominal
目标扣除已有供线偏移得到，避免重复施加偏移。恢复只发生在动作开始前。

该目录的 12 段视频已完成逐帧检查，共 5265 帧；动作结果和原来源哈希核对通过。
Y1 从 83.30 s 的张紧阶段继续，11.92 s 后通过入槽验收；PEG 从 144.33 s
的下绕阶段继续，17.75 s 后通过正确材料分支检查。较早 Y1 检查点的首次加载错误
保留在 ``runs/seat_y1``，当时尚未物理步进；兼容修复后的通过记录为
``runs/seat_y1_02``。当前动作库的 28 项单元测试通过，日志见该目录。

当前侧篮的 ``PlaceCable(basket_id="collection")`` 默认使用
``release_mode="drop"``：沿已检查的搬运路径移到篮口上方，确认整段杆件表面和
接头包络的水平投影均在篮内，保留默认 25 mm 边缘余量，并确认末端高于篮沿
至少 80 mm、材料水平速度低于 0.08 m/s，稳定 0.2 s 后开爪。
它不要求开爪前整段材料已进入篮子的高度范围。空爪随后在同一高度向桌侧撤离，
自由落体、实际支撑、完整三维包容和留篮稳定性仍由释放后的物理状态验收。
``drop_margin_m`` 可调整水平余量，最小 5 mm；目前该模式只支持已有侧篮。
``release_mode="inside"`` 保留原低位放置方式；若材料已在篮内，默认直接低位释放。

记录根目录为 ``../runs/cable_skills/``，下面的用时均为仿真时间。
``verification_20261109/summary.json`` 汇总了断言检查、检查点来源、保留的失败记录
和原 Z 成功文件未改变的哈希核对。不能把历史运行的源码快照当作当前源码的逐字副本。

.. list-table::
   :header-rows: 1
   :widths: 25 33 42

   * - 动作/流程
     - 运行目录
     - 实际结果
   * - MoveTo
     - move_probe_06
     - REACHED，1.73 s；这是较早装配的单动作位置验证，不作为侧篮搬运证据。
   * - 接头 / 裸线抓取
     - connector_load_feedback_01 / bare_load_feedback_01
     - 两者均 GRASPED，分别 5.10 / 7.58 s；实际抬升、双侧载荷和材料滑移检查通过。
   * - Core 连续短序列
     - core_sequence_verified_01
     - 同一运行内 GRASPED → FREE → PLACED；Place 用时 37.05 s，零剪切，使用当前 0.85 m 桌侧篮。
   * - Core 高位投放连续短序列
     - core_drop_recorded_01
     - GRASPED → FREE → PLACED；Place 用时 28.07 s。末端在 z=1.319 m、篮沿上方 0.584 m 开爪，无下降段；自由落下后通过原 0.5 mm 包容检查，零剪切，保存连续录像。
   * - 独立搬运 / 释放
     - transport_local_01 / release_basket_01
     - TRANSPORTED / RELEASED；前者实际移动 2 cm，后者完成开爪、撤离和接触验收。
   * - 单臂支撑换抓
     - regrasp_supported_01
     - REGRASPED，9.22 s；同一 wire_000 从接头换至原材料坐标 0.07 m 的裸线。
   * - Extended 前置抓取与抽拉
     - extended_preparation_01 / extended_pull_clearance_01
     - GRASPED、EXPOSED；再实际抽拉 0.15 m 以获得刀具离桌间隙，没有改变线长或材料参数。
   * - 剪切
     - extended_cut_verified_01
     - CUT，26.17 s；只断开一次 s=0.083333344 m 的既有连接，张刀撤出，记录两侧新线头和后代材料身份。
   * - 剪后再判定与放置
     - extended_collection_01
     - FREE → PLACED；当前夹持侧 0–0.083333344 m 留篮，事件总数仍为 1；其余原材料继续存在。
   * - Y1 直槽
     - y1_local_verified_02
     - SEATED，1.88 s；辅助臂对指定附近材料的两侧实际夹持载荷也通过复核。
   * - 绕 peg
     - peg_local_02
     - ROUTED，0.28 s；原 Y1 至夹持端分支的连续性和绕行关系通过检查。
   * - USB-C 部分插入
     - insert_adaptive_01
     - INSERTED，0.15 s；同一起点的原阶段续跑 insert_partial_01 为 0.60 s。
   * - USB-C 全深插入
     - insert_full_recorded_01
     - 单次调用 INSERTED，25.15 s；实测插深 6.49 mm，原接口的全部几何检查和实际受载接合检查通过；保存连续真实位姿录像。
   * - USB-C 等价抓姿优化
     - insert_full_symmetric_01
     - INSERTED，20.35 s；实测插深 6.43 mm，全部原几何检查通过。换抓末端转动约 17°，腕部末关节行程约 6°，保留连续录像。

Extended 的上述目录通过完整物理检查点串接，来源保存在各自 sources.json 中，
不是一次无中断的整段运行。Core 则已通过一次连续调用的三动作短序列。
Y1、peg 和 USB-C 都是原成功布局后段的冷接触续跑；没有据此宣称任意起点完成绕行、
入槽或全深插入。全深独立动作从 ``new_initial_socket_67`` 的
``t=274.83333333341204 s`` 部分插入点开始，真实完成后移换抓、最终对齐、推进和保持，
中途没有再恢复检查点。自适应阶段保留原目标与验收容差，减少已完成运动的固定时长。
平行夹爪换抓另比较两指互换后的等价抓姿，经原 IK 预检选择较短的可达转动，
并在下降、闭爪时保持该选择。原先固定抓姿在该起点需要约 180° 末端旋转，
腕部末关节行程约 172°。等价抓姿的实际换姿用时为 2.58 s，原方式为 7.73 s。
``adaptive=false`` 保留原换抓方式，旧 75 状态入口没有修改。
同一起点的旧记录到释放阶段为 31.87 s；旧记录保留热接触历史，新动作是已披露的
冷接触恢复，这仅是该起点的局部用时对照，不是多初态性能结论。
Harness 最终 ReleaseCable 和 removal 双夹爪换抓也没有本轮独立物理通过记录。

``core_cut_rejected_03`` 在执行任何刀具移动或切断前返回 CUT_FORBIDDEN_CORE，
事件为空，start/final 的完整数组及材料连通性不变。
``cancel_move_01`` 返回 CANCELLED，完成有界减速。
早期浅托盘输入、未建立抓持、接触容量不足、刀具碰桌、撤离停滞和冷恢复失稳等记录均保留。
``extended_cut_clearance_01`` 曾实际切断一次但误报 ALREADY_FREE；
该结果分类问题已修复，由回归测试及 extended_cut_verified_01 的 CUT 终态复核。

默认篮子的留篮检查复用原 collection_containment，使用 0.5 mm 容差及接头实体包络。
Core 保存终态还单独通过了该原有检查；未修改 TaskMonitor 的 episode 成功条件。
此前动作交付时相关 70 项回归测试通过，包含等价抓姿和投影释放的新检查。
改动文件的 Ruff、格式、JSON、typos 和 Warp 数组检查通过；
pre-commit 的上游固定快照检查仍报告会话开始前已有的 mpr.py、rigid_vbd_kernels.py
和 test_viewer_mesh_texture.py 差异，本轮没有替用户回退这些文件。

接口核对与增量适配（2026-11-09）
--------------------------------

本次工作开始时，上述 11 个动作、动态 context 和单动作 runner 均已存在。
没有重新实现动作算法，没有改动 EpisodeRuntime、EpisodeRobots、DynamicArms、
材料模型、剪切权限或原 Z-harness 入口。

.. list-table::
   :header-rows: 1
   :widths: 22 32 46

   * - 动作
     - 原有实现
     - 本次适配
   * - MoveTo
     - _actions.MoveTo / CartesianServo
     - 保留计算；共用生命周期、仿真计时和终态保持修正。
   * - GraspCable
     - _actions.GraspCable / 实测指垫载荷及抬升
     - 保留阶段和判据；共用修正，不重建夹持约束。
   * - PullCable
     - _actions.PullCable / 材料位移及载荷
     - 保留 FREE/EXPOSED/BLOCKED/WORKSPACE_LIMIT；按仿真时间累计滑移窗口。
   * - RegraspCable
     - _actions.RegraspCable / GraspCable 子动作
     - 子动作显式继承控制权，取消幂等，子动作收尾失败向上传递；最终保持单独计时。
   * - CutCable
     - _actions.CutCable / runtime.cut_connection
     - 动作本体保持原样；继承共用生命周期修正，保留权限、预算和切后材料输出。
   * - TransportCable
     - _actions.TransportCable / 已有路径预检
     - 保留计算；共用生命周期和状态保持修正。
   * - ReleaseCable
     - _actions.ReleaseCable / 开爪、退避及支撑反馈
     - 重复取消不重置收尾阶段及期限，终态取消不修改结果。
   * - PlaceCable
     - _actions.PlaceCable / 搬运和释放子动作
     - 子动作显式继承控制权，取消幂等，子动作收尾失败向上传递；最终保持单独计时。

所有动作原有 start/tick/cancel 均不自行步进物理。上述公共入口保持原签名，
start 仍返回动作实例，原 goal 字段和 SkillResult 字段保持兼容。
运行中重复 start、竞争根动作和重复提交控制周期现在明确报错。
未建立滑移参考时 relative_slip_m 为 null；建立真实参考后才报告测量值。
Z 阶段预览即使抛错也恢复两臂的完整驱动及力目标，apply 在写入前校验完整命令。

本轮产物保存在 ``outputs/skill_contract_20261109/``。
``regression_before.log`` 保存旧实现上复现的四个失败，
``parent_timer_before.log`` 保存复合动作误报收尾失败的回归，
``final_checks.log`` 保存 63 项通过的相关检查，
``physical_checks.json`` 单独保存实际动力学运行的日志核对。
``stopped_runs.json`` 说明主动缩短的两个验证运行，目录和中断记录均保留。
``api_audit.json`` 只用于核对公开签名，不作为物理证据。
改动范围内的 pre-commit 检查通过，但 pinned Newton 检查仍报告此前已有的
mpr.py、rigid_vbd_kernels.py 和 test_viewer_mesh_texture.py 差异，见 precommit.log。

本轮新增动力学证据与上方历史记录分开保存：
``handoff_pose`` 从合格夹持边界连续执行 PullCable(FREE)、MoveTo(REACHED)、
ReleaseCable(RELEASED)，共 6.52 s；释放前的实际双侧夹持载荷、相对材料运动、
未使用臂和刀具目标、连续仿真时钟均通过日志核对。
``move_cancel`` 在 0.23 s 结束减速取消，
``release_cancel`` 在 5.83 s 完成开爪、退避和支撑检查后取消，
``place_cancel`` 确认子动作完成实际释放和退避后，父动作再完成最终保持并返回 CANCELLED，
``cut_cancel_aligned`` 在合法 Extended 对齐检查点用 4.95 s 张刀撤离后取消，
全过程保留实际支撑夹持且无切断事件。
``timeout`` 返回 TIMEOUT，``core_cut_rejected`` 返回 CUT_FORBIDDEN_CORE 且无事件；
``pull_free`` 确认已夹持材料的 FREE 业务结果；
``peg`` 在原合格 peg_exit 点续跑 0.32 s 后返回 ROUTED。
这些用时包含终态命令推进的一个控制周期，不与历史记录的指令前决策用时混用。

``handoff`` 保留了完整关节目标在受载夹爪上的 TIMEOUT：臂关节已接近目标，
但手指位置受实际接触影响，未满足原到位容差。对应正常交接使用现有末端位姿目标，
没有放宽夹持或到位容差。当前没有任意随机 Removal-Core、任意 peg/夹具/接口的
物理通过声明，也没有该接口验证批次的双夹爪换抓、切后取消或完整 Z 任务新物理记录；后续切后取消证据见下节。

复现短动作、连续交接及取消（输出目录需为新目录）：

.. code-block:: bash

   skill_runner=(uv run --no-sync python scripts/run_cable_skill.py
     --episode ../runs/cable_skills/connector_load_feedback_01/episode.json
     --checkpoint ../runs/cable_skills/connector_load_feedback_01/final.npz)
   "${skill_runner[@]}" --skill PullCable \
     --goal outputs/skill_contract_20261109/pull_goal.json \
     --output outputs/repro_skill_single
   "${skill_runner[@]}" \
     --sequence outputs/skill_contract_20261109/handoff_pose_sequence.json \
     --output outputs/repro_skill_handoff
   "${skill_runner[@]}" --skill ReleaseCable \
     --goal outputs/skill_contract_20261109/release_goal.json --cancel-after 0.05 \
     --output outputs/repro_skill_cancel

每个实际运行的 invocation.json 另保存完整命令及参数，sources.json 保存检查点来源。
取消不回滚已经提交的切断，原权限及预算逻辑仍是唯一权威。

受载关节目标与切后取消的后续验证
--------------------------------

新增 ``MoveTo(arm_joint_target=[q1,...,q7])``，七个臂关节角单位为 rad。
两指各自的驱动目标和已有闭合力保持不变；到位要求原关节速率轨迹完成、
臂误差小于 0.01 rad 并满足稳定窗口。手指实际误差继续报告，
不作为这个仅臂目标的到位门限。原 ``joint_target`` 仍要求手指误差小于 1 mm，
原受载超时记录保留，未放宽旧目标判据。

runner 增加 ``--cancel-on-cut``，在本动作首次新切断已提交后的下一控制周期
按 GT 的 cut_count 请求取消，与 --cancel-after 互斥。
``cancellation_request`` 保存真实请求时间、原因及当时事件计数。
只支持 Episode CutCable 或相应有限序列，不在 Z 场景启动剪切。

本次运行目录为 ``outputs/skill_followup_20261109/``：
``arm_handoff`` 连续执行 FREE → REACHED → RELEASED；
``cut_postcommit_cancel`` 在合法 Extended 连接切断后完成张刀撤离并返回 CANCELLED。
物理状态、单次事件、预算、材料输出和通道保持以该目录 physical_checks.json 为准。
本次上游源码来源复核保留所有实际物理文件内容，并更正登记及校验规则，
详见 :doc:`newton_local_patches`。
完整刀具动力学明确不做。

.. seealso:: :doc:`api/cable_skills`

The accepted five-wire snapshot migration and continuous removal entry are
documented in :doc:`five_wire_removal`. Local action outcomes and migration
audits remain distinct from the full five-wire physical acceptance result.

可复用的圆柱绕线动作
--------------------

``RouteCable`` 是实验 API。它接收已建立的接头端点 ``GraspHandle``，由调用者指定
``fixture_id``、``direction``（俯视 ``clockwise`` 或 ``counterclockwise``）及世界坐标
``target_pose``（TCP 的位置和 xyzw 四元数）。方向按材料从另一端到抓持端的顺序计算。
夹具选择和任务顺序由调用者负责。动作不会建立抓取或释放爪子。

路径使用实测抓取点、夹具圆柱半径和线缆碰撞半径生成径向进出和圆弧折线，考虑折线
弦段的净空，并额外留出 ``tracking_margin_m``（默认 0.005 m）以容纳跟踪误差。可选参数包括 ``clearance_m``（默认 0.005 m）、``max_angle_rad``（默认
π/12）、``speed_m_s``（默认 0.02 m/s）、``min_sweep_rad``（默认 π/2）、
``settle_s``（默认 0.25 s）、``timeout_s`` 和 ``max_material_speed_m_s``。
``slip_limit_m`` 可调整动作自身按抓点相对 TCP 位移判断滑移的阈值（默认 0.008 m）；
上下文自身的接触或滑移检查仍然有效。阈值变大允许更大的相对位移，并不增加实际摩擦。
``route_radius_m`` 可以指定较大的绕行半径，``routing_height_m`` 指定绕行的世界坐标高度；
``target_pose`` 指定外侧绕行的出口，可额外指定 ``pull_target_pose``，使抓持端到达出口后
继续拉线，直至该目标 TCP 位姿。拉线段同样经过净空和 IK/碰撞预检，并在反馈中标为 ``PULL``。
两阶段结束后才检查线身是否靠柱。Z 场景的中间航点到点容差由 ``waypoint_tolerance_m``
设置，默认 0.01 m；最终目标仍须满足验证条件。默认保持
起始 TCP 朝向。``orientation_mode="follow_peg"`` 使夹爪的世界朝向随绕柱角度旋转，
目标朝向必须与该旋转一致；``orientation_mode="interpolate"`` 在起点和终点朝向间插值。
路径根据 TCP 局部抓持偏移计算，IK 预检将位置和朝向变化
细分后逐段检查。达到末端目标后，
还需在线缆连续中心线上观察到指定方向、指定最小角度的近柱绕行，且末端目标保持达标。
设置 ``require_peg_contact=true`` 时，验收还要求上下文报告实际圆柱接触法向载荷大于
0.001 N；单圆柱实验启用此条件。

固定另一端的场景可设置 ``contact_guided=True``。上下文须提供固定端位置、
线长和真实圆柱接触反馈。动作先以二维切线和有向圆弧检查目标的大致包角和线长，
然后沿 ``route_radius_m`` 外绕至固定端对侧，分段向外拉至真实接触，最后沿目标方向
引导并验证包角。``max_pull_radius_m`` 限制拉动范围，``pull_step_m`` 控制分段长度；
若外绕结束时已经检测到圆柱接触，则跳过拉动直接进入引导。
找不到接触、持续丢失接触或预检失败时返回失败。二维预检容差
``length_tolerance_m`` 仅用于近似，不保证三维几何或动力学可行。目标姿态仍由调用者
指定；此模式当前只支持固定夹爪朝向。单圆柱脚本用 ``--contact-guided`` 启用此模式。
脚本的 ``--routing-height-offset-m`` 控制抓持点相对圆柱底部的轨迹高度，
不改变圆柱目标绕行高度或验收条件。
``straighten_first=True`` 先沿远离固定端的方向移动夹持端，在转动前检查实际中心线
端点距离与线身长度的比值；默认须达到 0.95。转动路径以固定端为圆心，保持开始
转动时的夹持距离，且同样执行 IK、机器人碰撞和抓持滑移检查。单圆柱脚本使用
``--contact-guided --straighten-first`` 启用；转动预检失败并不表示物理拉直失败。
``SkillResult`` 的状态、原因、handle 和 metrics 包含局部结果、末端偏差、中心线、
关节观测、验证结果、途经点数量和模拟耗时。失败或取消不会自动松爪。

``EpisodeSkillContext`` 提供圆柱尺寸、完整材料中心线和预检接口。预检要求其 guard 的
``routing_bench`` 指向当前 ``runtime.bench``，且 guard 实际覆盖该台架、两臂及其他障碍物；
由调用者构造并提供这样的 guard。现有 removal guard 不包含路由台架，不满足此要求。
``ZHarnessSkillContext`` 提供实验场景适配：预检和运动中碰撞检查使用该场景现有模型的
碰撞几何和过滤规则，在独立状态上检查机器人和台架；线缆接触交由实际动力学处理。
当前仅支持主臂持有的原始接头端，辅助臂保持已有驱动目标；不能自动
规划辅助臂供线。预检不预测可变形线缆的
未来动力学；执行中的接触和滑移仍由物理求解和反馈处理。中心线验收也不证明持续保持、
线缆载荷安全或其他夹具上的任务约束。

``outputs/route_cable_zharness_demo`` 包含一次 GPU 冷接触诊断。其原版圆柱记录从历史
``peg_left`` 阶段恢复，旧记录不含接触和塑性历史；修复中间点阈值后，接续运行通过
4/8 个航点，随后以 ``GRASP_POINT_CLEARANCE_LOST`` 失败，未到达出口目标。线身局部
绕行角度达到约 3.30 rad 不构成动作成功。将旧状态用于当前 ``round_clip_v1`` 的另一
冷启动诊断中，两组路径均被预检拒绝；其中一组发现机器人形状与夹具约 4 mm 的碰撞。
这些结果不证明从初始场景完成路由，亦不证明新圆柱可用。

先绕 peg 再压入 Y 槽的固定端实验使用 ``scripts/run_fixed_cable_route_y.py``。
入口需要预先生成的场景快照，抓持后先执行 ``RouteCable``，成功后调用 Y 压入适配器。
历史成功记录包含冷恢复，不能视为从初态无中断完成的证据。

例如，使用已有的 1 m 初态和一个新的输出目录：

.. code-block:: bash

   uv run --no-sync python scripts/run_fixed_cable_route_y.py \
     --preview outputs/fixed_cable_y_peg_initial_1m_01 \
     --output outputs/my_peg_then_y --device cuda:0

新场景稳定后程序会等待终端输入，按 Enter 开始控制。失败及阶段结果以输出的
``report.json`` 和 ``actions.jsonl`` 为准。

已夹持线缆的 Y 槽贴板压入
-------------------------

固定端主流程完成绕柱后，辅助臂建立抓持并调整受持线段，再交给压入动作。
独立的准备态和反向流程实验已移出工作区。

``PressInYClip`` 是 ground truth 仿真动作，配套 ``YBoardPressContext``。
它要求准备态已由外部构造并稳定：两臂在同一根线缆的不同材料位置有真实双指接触，
夹具位于两个抓点之间，目标段可见松弛且尚未入槽。动作不会抓取、搬运、修改线缆状态、
建立约束或推进物理。当前适配器要求提供示例场景的 live ``DirectDownRunner``，
不是适用于任意 ``EpisodeSkillContext`` 或 ``ZHarnessSkillContext`` 的通用技能。
该适配器的 ``command`` 是双臂笛卡尔目标及夹爪开度，由场景 runner 完成 IK 和
现有关节、夹持偏置等驱动通道的提交；不能将此命令直接交给其他 context。

调用方先稳定场景，随后按现有非阻塞契约运行：

.. code-block:: python

   from cable_sim.skills import PressInYClip, SkillStatus, YBoardPressContext

   context = YBoardPressContext(prepared_runner)
   action = PressInYClip().start(context, {"fixture_id": "Y1", "timeout_s": 39})
   dt = 1 / 60
   while True:
       result = action.tick(context, context.observe(), dt)
       if result.status != SkillStatus.RUNNING:
           break
       context.apply(result.command, dt)
       context.advance(dt)  # 唯一物理步进点

已存储的局部压入运行以预置双臂夹持态验证该组件，不等同于完整 peg → Y 任务。
其线缆和夹具接触使用单层惩罚接触；接触重叠不表示真实材料截面压缩。

双臂按 3 mm/s 同步下降，以实际手指与底板的接触和载荷确认触板；停留 0.5 s 后
按每臂 2 mm/s 向两侧横拉，目标行程每臂最多 30 mm。贴板反馈每 1/60 s 使用实测
支撑接触：载荷低于 0.1 N 时目标高度降低 0.1 mm，高于 5 N 时升高 0.05 mm，
偏置限制为 -10 至 +3 mm；5 N 是切换值，不是力上限。横拉过程中没有横向纠偏。
A 要求目标材料连续穿过槽的有效轴向范围，并位于预先设定的横向和深度范围内，
停止后保持 0.5 s，以 0.1 s 之后的全部观测验证两爪持线和触板。B 在 A 后打开辅助爪并抬升退离，要求目标段和
主臂保持，并且辅助臂全部连杆与线缆及端头均没有碰撞候选。短暂进入单独记录首次
时间及阶段；B 失败不会清除已完成的 A。返回的 ``metrics``、``actions.jsonl`` 和
``trial/states.jsonl`` 区分实际与目标 TCP、滑移、载荷、槽位置和 A/B 结果。

未压缩圆形包络判据 ``uncompressed_jacket_fit`` 仍单独报告。4.5 mm 圆形线径大于
3 mm 槽宽，不能按未压缩包络通过；单层惩罚接触允许有限重叠，却不求解截面压扁。
模型内压入不等同于真实材料压缩或实物可行性。当前证据来自确定性已夹持准备态，
不代表抓取、完整 routing、随机初态或真机表现。
