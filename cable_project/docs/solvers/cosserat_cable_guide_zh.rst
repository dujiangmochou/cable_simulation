.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Cable 使用指南：6DOF、塑性与可微仿真
====================================

本文介绍本分支实现的 cable 功能，以及如何通过 Newton 的公开 Python 接口
调用它们。阅读顺序是材料模型、可微范围、建模与仿真、求梯度和接触配置。
详细算法、验证范围和限制见 :doc:`cosserat_rods`。
英文版见 :doc:`cosserat_cable_guide`。

.. experimental::

   本文使用的 ``vbd:cosserat_*`` 材料属性、Cosserat 功能开关、状态历史、
   ``SolverVBD.rollout`` 和 ``kinematic_targets`` 均为本分支的实验接口。
   请使用包含这些实现的源码分支；单独安装上游 Newton 不保证具有这些功能。

1. 6DOF 刚度和塑性
------------------

Cable 由 capsule 刚体段和相邻段之间的 ROD 关节组成。每段保留三个平移和
三个转动自由度。Cosserat 材料对六种局部变形分别设置刚度：一个拉伸、两个
剪切、两个弯曲和一个扭转。它们分为四组开关，但有六个独立材料系数。

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - 材料量
     - 参数与分量顺序
     - 单位
   * - 拉伸、剪切刚度
     - ``cosserat_linear_stiffness = (stretch, shear1, shear2)``
     - N/m
   * - 弯曲、扭转刚度
     - ``cosserat_angular_stiffness = (bend1, bend2, twist)``
     - N·m/rad
   * - 线性材料阻尼
     - ``cosserat_linear_damping = (stretch, shear1, shear2)``
     - N·s/m
   * - 角向材料阻尼
     - ``cosserat_angular_damping = (bend1, bend2, twist)``
     - N·m·s/rad

关节局部材料坐标的 +Z 沿绳段方向，+X 和 +Y 对应两组剪切与弯曲分量。
两条弯曲轴、两条剪切轴都可设置不同刚度。这里的刚度是离散关节系数，
不是杨氏模量。换算连续杆参数时，应将相应的轴向、剪切、弯曲和扭转截面
刚度除以参考关节长度；求解器不会再自动乘除长度。材料阻尼作用于相邻段
的相对变形，不能单独消除整根绳子的刚体平移或转动。

塑性用于角向变形，拉伸和剪切目前保持弹性。两条弯曲轴可以有不同的屈服角
和方向硬化系数，也可叠加共同硬化项。卸载后塑性参考角保留，形成残余变形。
这些设置描述方向不同的屈服性质，不是平移屈服面的运动硬化模型。

.. list-table::
   :header-rows: 1
   :widths: 28 45 27

   * - 参数
     - 含义
     - 示例
   * - ``cosserat_yield_angles``
     - 初始屈服角 ``(bend1, bend2, twist)`` [rad]；0 禁止该轴新增塑性
     - ``(0.06, 0.10, 0.0)``
   * - ``cosserat_hardening``
     - 三个方向的硬化斜率，无量纲
     - ``(0.02, 0.04, 0.0)``
   * - ``cosserat_hardening_iso``
     - 可选的共同硬化斜率，无量纲
     - ``0.0``
   * - ``cosserat_flow``
     - 本步塑性修正比例 [0, 1]，不是每秒流动速率
     - ``1.0``

通过 ``cosserat_plasticity`` 选择 ``"off"``、``"bend"`` 或
``"bend-twist"``。扭转塑性需要同时选择 ``"bend-twist"``、正的第三个
屈服角和启用的扭转刚度。本文默认只允许弯曲塑性，扭转保持弹性。
关闭塑性只停止新的塑性积累，不会清除已有塑性参考角。

还可以独立启用 Dahl 内摩擦，复用 Newton 的 ``vbd:dahl_eps_max`` 和
``vbd:dahl_tau``，两者均为每关节标量，单位为 rad。前者乘以各方向角刚度
给出对应的摩擦力矩上限，后者控制力矩随角位移变化的过渡长度。两者为正时
生效，默认关闭。它作用于启用的弯曲和扭转方向，可与塑性、材料阻尼及外部
接触摩擦组合使用。这里用等效滞回本构表示内摩擦，不显式建立内部绞线。

例如在模型创建后、求解器构造前设置：

.. code-block:: python

   model.vbd.dahl_eps_max.fill_(0.03)
   model.vbd.dahl_tau.fill_(0.05)

这些参数是接口示例值。每次求解迭代从上一步已提交的历史计算试算力矩，
整步结束后才更新历史。塑性更新与 Dahl 分别记录参考角变化和内部摩擦力矩。
可微路径包含这两个材料参数和历史状态的导数，检查点重放也保留它们。
修改现有模型参数后，应通知 ``newton.ModelFlags.JOINT_DOF_PROPERTIES``。

State 中的 ``cosserat_dahl_stress``、``cosserat_dahl_increment`` 和
``cosserat_dahl_initialized`` 与旋转、塑性历史一起保存；按 world 重置时
一并清零。原生前向路径使用求解器上的 ``rod_dahl_stress`` 和
``rod_dahl_increment``。详细本构更新见 :doc:`cosserat_rods`。

现有 cable 示例支持：

.. code-block:: bash

   python -m cable_sim.examples dual_franka_rope_bending --plasticity bend --dahl-eps-max 0.03 --dahl-tau 0.05

``--dahl-eps-max 0`` 关闭内摩擦。可运行
``scripts/validate_cosserat_dahl.py`` 导出弯曲、扭转循环的滞回曲线数据。

2. Cable 建模可微和接触可微
---------------------------

这里的“cable 建模可微”指求解后的运动和损失对运行时材料参数、初始状态及
外部输入的导数。创建刚体、改变绳段数量或关节连接、切换材料开关等离散
建模操作不参与反向传播。

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - 功能
     - 可以求导的输入
     - 边界
   * - Cable 动力学与材料
     - 初始位姿、速度、外力与力矩、六个刚度系数及材料阻尼
     - 对实际执行的有限次求解迭代求导
   * - 塑性更新
     - 正的屈服角、硬化系数、修正比例和塑性历史
     - 屈服激活等分支处为分段可微
   * - Barrier 接触与摩擦
     - 接触几何对位姿的依赖，以及支持的形状尺寸、间隙、接触刚度、阻尼和摩擦系数
     - 接触候选、最近点选择和接触历史匹配仍含离散分支
   * - 移动夹具
     - 通过 ``kinematic_targets`` 提供的目标位姿轨迹
     - 仅运动学工具；此接口不自动求解 Franka 关节动力学
   * - 网格 SDF 环境
     - 已构建 SDF 的采样位置、障碍物位姿和支持的正尺度参数
     - 不对 SDF 构建、源网格顶点或拓扑求导

接触可微来自本分支的 capsule/SDF barrier 实现。Newton 原生 VBD 接触和
摩擦也能用于前向仿真，但 ``cosserat_contact_mode="newton"`` 不支持这套
接触梯度，并要求关闭模型梯度。先选求解配置，再创建模型和求解器。

.. list-table::
   :header-rows: 1
   :widths: 25 15 25 35

   * - 用途
     - ``requires_grad``
     - ``cosserat_gradient_mode``
     - 接触配置
   * - 前向仿真，原生接触
     - ``False``
     - ``"off"``
     - ``cosserat_contact_mode="newton"``
   * - 材料/控制可微，不含接触
     - ``True``
     - ``"full"``
     - ``cosserat_self_contact=False``，保留默认 ``"auto"`` 接触模式
   * - 保留 barrier 接触，冻结接触梯度
     - ``True``
     - ``"frozen-contact"``
     - ``cosserat_contact_mode="barrier"``
   * - 接触与摩擦可微
     - ``True``
     - ``"full"``
     - ``cosserat_contact_mode="barrier"``
   * - 前向仿真，barrier 接触
     - ``False``
     - ``"off"``
     - ``cosserat_contact_mode="barrier"``

``"frozen-contact"`` 保留前向接触与摩擦，在反向中冻结接触力、局部矩阵、
摩擦历史和运动截断等量。有接触时它给出近似的状态/控制梯度，不适合辨识
摩擦系数或优化依赖接触敏感性的抓取。无接触时它与 ``"full"`` 导数一致。
``"auto"`` 梯度模式在 Warp Tape 内记录支持的完整梯度，但不会自动定义
损失或运行反向传播。下面的可微示例显式使用 ``"full"``。

3. 创建 Cable 和设置材料
------------------------

在本仓库根目录安装示例依赖，然后运行自己的脚本：

.. code-block:: bash

   uv sync --extra examples
   uv run python my_cable.py

下面的公共代码可保存到 ``my_cable.py``，后面的调用示例都使用它。
``device`` 可设为 ``"cpu"`` 或 ``"cuda:0"``。数值都是接口演示值，需要
根据具体材料和场景调整。

.. code-block:: python

   import numpy as np
   import warp as wp

   import newton
   from cable_sim.solvers import SolverVBD

   wp.init()

   def build_cable(*, requires_grad=False, with_ground=False, device="cpu"):
       builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
       # 必须在创建关节之前注册材料和状态属性。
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
       # 本例只有一根 cable，所有关节都是 ROD，因此可直接 fill_。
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

``newton.Rod`` 提供中心线、材料帧和半径，``builder.add_rod`` 将其装配成
刚体和 ROD 关节。返回的 ``bodies``、``joints`` 是本根绳子的索引列表。
这里必须传 ``wrap_in_articulation=False``，再显式注册 ROD 关节的
articulation，避免默认装配额外创建可微路径不接受的 FREE 根关节。
模型中有其他关节时，应按 ``joints`` 修改材料数组，不能对所有关节启用
Cosserat。也可在 ``builder.add_joint_rod`` 时通过 ``custom_attributes``
写入 ``"vbd:cosserat_enabled"`` 等属性。Builder 属性带 ``vbd:`` 前缀，
finalize 后通过 ``model.vbd.cosserat_*`` 访问。

4. 前向调用与功能开关
---------------------

本例启用六个刚度系数、弯曲塑性和 Newton 原生接触，关闭可微。
原生接触模式自行创建碰撞流水线，不需要另外生成 ``Contacts``。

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

若只保留拉伸、剪切和弯曲，在构造求解器时替换刚度选择：

.. code-block:: python

   groups = SolverVBD.CosseratStiffness
   selected = groups.STRETCH | groups.SHEAR | groups.BEND
   # 将 cosserat_stiffness=selected 传给 SolverVBD。

四组可以任意组合。剪切组包含两个剪切系数，弯曲组包含两个弯曲系数，
仍可在材料数组中分别设置。关闭一组会同时去掉该组的材料刚度和阻尼，
但不会减少每段的刚体自由度。关闭拉伸或剪切也会失去对应连接阻力，可能
导致绳段分离；``NONE`` 去掉全部杆材料力，只保留其他力与接触。

纯弹性设 ``cosserat_plasticity="off"``。需要扭转塑性时，将第三个屈服角
设为正值并选择 ``"bend-twist"``。这些策略在构造求解器时固定，切换需要
重新创建求解器，并重新捕获使用它的 CUDA graph。修改已有求解器的材料
系数后，在录制下一段轨迹之前调用：

.. code-block:: python

   solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

这会更新材料缓存并保留历史。改变 ``cosserat_enabled`` 的关节选择需要
重新创建求解器。不要在前向录制与反向传播之间修改参数。

5. 对 Cable 材料和运动求梯度
----------------------------

下面是完整的短轨迹调用。损失是末段位置与目标点的平方距离。初始末段
加入一个小转角，让轨迹包含材料变形。将本段接在公共代码后即可运行。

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

优化时，用梯度更新材料数组并将参数限制在合法范围。下一次评估从相同的
初始位姿、速度和历史开始，再录制前向和反向。反复求梯度时使用
``tape.zero()`` 清除已录制梯度，避免无意累加。启用塑性时改为
``cosserat_plasticity="bend"``，可读取 ``cosserat_yield_angles.grad``
及硬化参数梯度。某轴未发生塑性或某参数未影响损失时，梯度可能为零。

可微路径要求全部关节采用 Cosserat ROD 材料，也允许不带关节的运动学工具。
此接口不接受粒子、混合关节类型、``Control``、外部 ``Contacts`` 或碰撞
流水线。调用 ``step`` 时这两个输入传 ``None``；外力通过输入状态的
``body_f`` 提供。每个 taped step 必须有独立输出状态，不能像普通前向那样
循环覆盖两个状态。外力不会自动复制到输出状态，需要每步单独提供。

6. 长轨迹：Checkpoint 调用
--------------------------

``rollout`` 保存分段 checkpoint，在反向时重算段内前向。它减少同时保留的
中间状态，但增加重算工作，不保证降低总时间。本段复用上一节的
``model``、``solver``、``states[0]`` 和 ``tip_loss``。

.. code-block:: python

   tape.zero()
   initial = states[0]
   final = model.state()
   loss = wp.zeros(1, dtype=float, device=model.device, requires_grad=True)
   tape = wp.Tape()
   # rollout 在 Tape 上下文之外调用，显式传入未激活的 tape。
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

可选 ``body_forces`` 是形状为 ``(steps, model.body_count)``、类型为
``wp.spatial_vector`` 的二维 Warp 数组；设为 ``requires_grad=True`` 后可
读取其梯度。不传时每一步沿用 ``initial.body_f``。所有材料、外力与目标
轨迹必须保持不变直到反向完成。Checkpoint 保存并传递塑性、连续扭转和
已启用的静摩擦历史。当前 ``rollout`` 使用 eager 执行，不能在 CUDA graph
内调用。

7. 接触和摩擦可微调用
---------------------

复用公共建模函数，加入地面，选择 barrier 接触。以下代码替换第 5 节创建
``model`` 和 ``solver`` 的部分；独立状态、损失录制及反向调用保持一致。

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

自接触和支持的环境接触由求解器建立候选，无需外部碰撞结果。接触参数来自
形状的 ``ShapeConfig(ke=..., kd=..., mu=..., gap=...)``，对应模型数组
``model.shape_material_ke``、``model.shape_material_kd``、
``model.shape_material_mu`` 和 ``model.shape_gap``。例如可读取
``model.shape_material_mu.grad``；非零导数仍取决于实际接触和损失。

``cosserat_static_friction=False`` 使用按相对切向速度正则化的摩擦，低速下
可能缓慢滑动。设为 ``True`` 后保留切向乘子和材料锚点，支持粘着与滑动。
``cosserat_friction_smoothing=0.05`` 将摩擦限附近的投影做 C1 平滑，过渡
区允许小量滑移；设为 0 则恢复非光滑投影。粘着与滑动目前共用同一个
``mu``，有限求解迭代可能留下保持误差。

``cosserat_friction_anchor_memory=True`` 跨步保留材料锚点，用于位置级
粘着稳定；``False`` 每步重建锚点并约束步内滑移，同时保留乘子热启动。
两种方式都支持历史的反向传播。``cosserat_sdf_smoothing`` 单位为 m，
平滑 SDF 中心线采样点的最小值选择，可能提前触发接触。

动态碰撞形状必须是 capsule。固定或运动学环境支持无限平面、球、盒子、
普通圆柱和预先构建 SDF 的网格；有限平面请用盒子替代。解析环境支持 CPU
和 CUDA，网格 SDF 当前需要 CUDA，例如在 finalize 前：

.. code-block:: python

   mesh = newton.Mesh.create_box(0.25, 0.25, 0.04, duplicate_vertices=False)
   mesh.build_sdf(device="cuda:0", max_resolution=32, texture_format="float32")
   builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)

Barrier 要求形状 ``gap > 0``、``ke > 0``，初始表面严格分离，不能用已穿透
的绳结作为起点。网格 SDF 的保守采样还需额外空间余量，分辨率和中心线
采样数影响接触精度。该模式不保证离散接触选择处处光滑，也不等同于完整
IPC 全局求解器。

8. 移动夹具和批处理
-------------------

在 finalize 前用 ``builder.add_link(is_kinematic=True, ...)`` 创建工具，
挂 capsule 或受支持的 SDF 形状。工具无需关节。不要使用会自动创建 FREE
关节的 ``add_body``。单步目标数组形状为 ``(model.body_count,)``，包含
世界坐标位置和 XYZW 四元数，动态段的目标项被忽略。

.. code-block:: python

   # state_in/out 来自已包含运动学工具的可微模型。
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
       # 在此录制依赖 state_out 的标量损失。
   # tape.backward(loss) 后通过 targets.grad 读取目标位姿梯度。

这段是接口片段，``tool_body`` 和损失由具体夹具场景提供。不要先把输入
状态的工具位姿覆盖成目标，否则会丢失接触所需运动。Barrier 会限制可能
相交的运动，输出工具位姿可能未完全到达目标。Checkpoint 轨迹使用形状为
``(steps, model.body_count)`` 的目标数组，通过
``rollout(..., kinematic_targets=trajectory, tape=tape)`` 传入。

多个独立场景可先构建 world 模板，再复制：

.. code-block:: python

   batch = newton.ModelBuilder()
   for _ in range(8):
       batch.add_world(template)
   batch.color()
   model = batch.finalize(device="cuda:0", requires_grad=True)

``template`` 是已注册 Cosserat 属性、创建绳子和工具的 ModelBuilder。
模板关节可用 ``custom_attributes`` 预先写入材料，或在批模型 finalize
后、构造求解器前按关节索引设置。各 world 的工具应放在各自模板内。
批处理并行化独立场景，时间步依旧顺序执行，不保证单条长轨迹延迟等比例降低。

9. 示例、可视化与使用边界
-------------------------

在仓库根目录运行：

.. code-block:: bash

   # 竖直绳子掉落：前向、原生接触、弹性。
   uv run --extra examples -m cable_sim.examples cosserat_cable_drop --viewer gl

   # 双 Franka 弯折：原生接触，关闭可微和塑性。
   uv run --extra examples -m cable_sim.examples dual_franka_rope_bending \
       --viewer gl --contact-mode newton --gradient-mode off --plasticity off

   # 保留拉伸、剪切、弯曲，启用弯曲塑性。
   uv run --extra examples -m cable_sim.examples dual_franka_rope_bending \
       --viewer gl --disable-stiffness twist --plasticity bend

   # 接触抓取/抬升的梯度检查，结果写入 runs/。
   uv run python scripts/validate_cosserat_gripper.py \
       --device cuda:0 --static-friction --check-gradients --output runs/gripper.json

   # 材料拟合与 checkpoint 梯度示例。
   uv run python scripts/validate_cosserat_differentiability.py \
       --device cuda:0 --plastic --output runs/material_fit.json

弯折 demo 的机械臂和手指均由 Featherstone 动态积分，线缆由 VBD 求解，
每个物理子步交换位姿和接触反力。原生接触模式默认每根手指闭合到 3 mm，
接触刚度为 4000 N/m、阻尼为 0.1 N s/m，每帧使用 40 个物理子步、每步
四次耦合试算和较小的初始松弛系数。张开后机械臂退回抬升姿态，避免线缆
挂在原地的指尖上。

完整复测并保存逐帧轨迹：

.. code-block:: bash

   uv run --no-sync python scripts/validate_dual_franka_bending.py \
       --device cuda:0 --contact-mode newton --output runs/bend_dynamic.json

报告逐子步检查抬升、弯折、保持阶段的四指反力，并记录首次低于 0.01 N 的
接触丢失时间。伴随的 NPZ 包含逐帧位姿、关节坐标和手指反力。

交互示例支持可视化，``--viewer null`` 关闭渲染。梯度验证脚本不提供交互
viewer。开启 ``--gradient-mode full`` 只选择梯度策略，普通 viewer 循环仍
是前向播放；求梯度需要显式调用 Tape/rollout。现有解结控制器包含离散抓取
和动作选择，不能因为 cable 求解器支持可微就称整个解结过程端到端可微。

控制成本时，按实际需求选择前向、冻结接触梯度或完整梯度。不需要塑性时
关闭 return mapping，不记录反向时使用 ``requires_grad=False`` 和
``"off"``。关闭刚度组会改变物理模型，不能视为保持同一结果的加速选项。
Checkpoint 主要控制内存；world 数、绳段数、时间步数、迭代数和接触数量
都会影响工作量，本文不承诺固定运行速度。

恢复轨迹时，可微和 barrier 路径至少保留 ``body_q``、``body_qd`` 以及
``state.vbd.cosserat_plastic``、``cosserat_measure``、
``cosserat_measure_axes``、``cosserat_rotation``，启用静摩擦还需全部
``cosserat_friction_*`` 历史。不能只恢复位姿而丢弃材料和摩擦历史。
默认无梯度、无 barrier 的原生前向路径将材料历史存于求解器的
``rod_plastic_*`` 和 ``rod_rotation`` 数组；显式 ``"newton"`` 接触模式
则通过 State 传递材料历史。

当前弯曲使用有界局部坐标，扭转使用连续标量角度，可记录多圈扭转。
相对于关节参考形状，单个关节弯到材料轴完全反向附近时，弯曲/扭转分解
退化，求解器会报错。整根绳子的 U 形或大幅刚体转动并不因此被禁止。
应增加急弯处的空间分段，让转弯分散到多个关节；当前不会自动细分。
减小时间步能改善运动采样，不能替代空间细分。拒绝的 step 不会自动回滚
全部写入，应丢弃输出并恢复步前状态和材料历史。捕获的 CUDA graph 在
一批 launch 后、使用输出前调用 ``solver.check_cosserat_status()`` 检查
错误；普通 eager 调用自行检查。旧旋转对数格式的非零塑性或旋转历史不能
直接作为新格式 checkpoint 继续运行。
