.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Cable routing 实验台
===================

1×1 m 桌面与双臂场景的入口是 ``bash scripts/run_cable_routing_dual_arm.sh``，
使用九块官方小分片直接拼成 3×3，板面为 600.2×480.2 mm。
详见 :doc:`cable_routing_dual_arm`。单臂视图入口也使用相同的九分片拼接方式；
固定目标保留原有绕柱、导向和交互逻辑。两个默认入口都运行随机型号演示，可指定 ``--seed``；固定目标和布局编辑使用 ``--preset``。

运行与交互
----------

在 ``newton/`` 目录运行::

    bash scripts/run_cable_routing.sh --preset
    bash scripts/run_cable_routing.sh --preset --state target --camera top --fixture-ids
    bash scripts/run_cable_routing.sh --preset --table-height 0.85

以下固定预设通过 ``--preset`` 打开，加载素材库中的 StarTech PXT101EUR，长度 2 m，外径 6.8 mm。
初始状态是在台面前方盘放、再由现有 VBD 积分沉降的线缆，默认沉降时间为
0.3 s。准备阶段和交互阶段均采用
产品原有阻尼，材料、质量和刚度不变。这个初始盘放形状不是厂家公布的无应力形状，
也未宣称达到静力平衡。
长度不超过 1.2 m 的产品复用原有浅弯路径，较长产品复用图库盘线路径，避免把
短而较硬的 HDMI/RJ45 强行盘成小圈后产生较大的放置瞬态。
沿用 Newton 原生操作：左键调整视线，右键拖线身或任一插头；初始态和目标态均默认
自由端点。释放鼠标后继续积分。中键围绕观察中心旋转，Shift+中键平移，
滚轮缩放，H 隐藏/显示侧栏。
R 恢复缓存的初始状态并恢复未剪断拓扑。

侧栏可选择 USB、编织 USB、HDMI、黄色/蓝色 RJ45 和电源线，切换俯视、斜视
和接触近景，并显示夹具编号、安装坐标系和真实碰撞代理。线缆、插头、纹理、
厂家参考和材料参数均通过现有 ``CableLibrary`` 读取。当前材料参数仍保留素材库
中的估计/待标定状态。这里只覆盖杆单元数和求解迭代数，并记录离散分辨率来源。
初始场景默认 96 个杆单元，完整目标至少使用 256 个以分辨导向通道和绕柱弧。
松散盘线使用产品原有的积分子步和迭代配置，默认电源线为 48 子步、32 次迭代；
受载目标默认 8 子步、16 次迭代。命令行可覆盖，报告记录最终解析值。

``Load routed target`` 加载单独编制的绕线目标姿态，两端默认保留动态刚体和接触。
``--hold-plugs`` 或 ``Hold plugs (reload scene)`` 可将端点设为运动学固定点；
复选框切换会重载当前场景。设置以 ``cable.hold_plugs`` 保存，默认 ``false``。
路径经过全部九个模块，包括绕柱、C/U 轴向通道和 Y 的开放叉口。该按钮不是
从初始盘放状态自动完成穿线的策略。约 2 m 的完整路径不能由 1 m 预设覆盖，
程序会报告长度不足，保持厂家产品长度。短线仍可在初始场景中交互、下垂和接触。
较长预设的多余线长保留在自由端，可越出台面边缘；默认目标会随物理积分松弛。

官方拼板与尺寸核对
------------------

原始素材及安装检查来自
`ManipulationNet 任务页 <https://manipulation-net.org/tasks/cable_routing.html>`_、
`官方 CAD <https://github.com/ManipulationNet/mnet_client/tree/ros_2/assets/cable_management/cad_files>`_
和 `任务布局代码 <https://github.com/ManipulationNet/mnet_client/blob/ros_2/mnet_client/tasks/cable_management.py>`_。
下载版本固定在 ``assets/manipulationnet/upstream_commit.txt``，每件 STL 的来源、
SHA-256、原始包围盒、SI 尺寸、安装原点、轴向、用途和孔位都记录在
``src/cable_sim/assets/manipulationnet/manifest.json``。原始文件和上游 Apache-2.0
许可证一并保留，运行不需要联网。官方六级布局代码只作为来源保留，演示布局不冒充
官方基准配置。

官方布局代码的坐标从 1 开始，第一坐标沿短边向下、第二坐标沿长边向右，
这与官网 ``overview.png`` 的左上原点一致。本演示孔编号从左下开始，因此官方
坐标 ``(a,b)`` 在单个完整模块内对应 ``hole=[b-1,30-a]``，再通过安装函数加入
编号边条和拼缝偏移。默认九模块路径单独配置，没有把官方单板坐标直接铺成九块板。

四个 ``board_segment`` 是一张完整板的制造分片，不能把四个文件名当作四种可随意
替换的模块。上左、上右 STL 的 SHA-256 完全相同。官方网页标称单片 200×150 mm，
完整孔区 400×300 mm；实际下方两件各有 30 mm 编号边条，包围盒为 200×180 mm。
导出坐标也不是装配坐标，必须逐件归零后装配。板厚为 6.35 mm。按上方分片的
20×15 原始数值与网页尺寸核对，STL 的数值单位为厘米，统一乘 0.01 转成米。
每片有 300 个直径 3.8 mm 的规则孔，间距 10 mm，另有四个直径 4.5 mm 的孔。
没有将 3.8 mm 规则孔误记为 M4 间隙孔。

默认每个格子只对应一个原始分片，3×3 共九片。分片间缝隙为 0.1 mm，
总板面为 600.2×480.2 mm，所有板顶共面。
桌面为 1×1 m，顶面高度默认 0.76 m，包含四腿和横撑。
没有切削中间板、边板或角板，也没有移动孔位或删除编号边条。

四个内部拼接交点使用原始 ``board_alignment_clip``。它是带倒扣的压入配合件，顶帽
比板面高 1 mm。当前将其固定在安装位置，省略压入过程和销脚弹性，路径避开这些
真实凸起。此处是彩色、多模块演示适配；不满足官方评测中禁止外观修改等约束，
也没有作为评测提交。

配置与碰撞
----------

``src/cable_sim/configs/routing/demo.json`` 保存台高、边距、两种板面颜色、各类
夹具颜色、接触刚度/阻尼/摩擦/间隙、唯一编号、所属模块、安装孔、朝向和高度。
模块编号 ``[row,column]`` 从靠前左侧的 ``[0,0]`` 开始。孔坐标为零基
``[column,row]``，每个分片中的范围分别是 0..19 和 0..14。
孔位保留前排编号边条与安装缝的偏移。显式四片模块布局仍使用 0..39 和 0..29。

安装坐标系保持右手系和 Z 向上。原始 CAD 的夹具原点位于螺丝孔组中心的底面，
原始 C 使用三个孔的中孔，Y 和基座的 30 mm 孔组使用第一孔定位后偏移到孔组中心。配置中的
``yaw_deg`` 绕板法向转动；按孔安装采用 90° 的整数倍。需要自定义转接安装时，
以 ``local_xy_m`` 替代 ``hole``，可以设置任意朝向。

侧栏 ``Layout editor`` 可改夹具类型、模块、孔位、朝向、安装高度和颜色，复制、
删除夹具，应用后重置，再保存/重载完整 JSON。删除路径上的夹具也会移除路径引用。
路径至少保留两个夹具。通过文件还可编辑接触参数及 ``route.fixture_ids`` 的顺序。
自定义布局的目标路径由相应导向轴和绕柱角度生成，调整后仍需检查长度和间隙；
任意改动后的目标路径不是经过自动碰撞规划的结果。安装高度非零表示外部提供的
刚性支承偏置，演示没有自动生成该高度的支柱。

孔板外观仍使用原始 CAD，但默认 ``board.collision=solid`` 以一个连续、无孔的
6.35 mm 厚封闭平板网格参与接触，孔沿与拼缝不参与碰撞。板面、桌面、夹具、
安装转接板和原有插头进入同一个接触系统。显式 ``board.collision=mesh`` 可恢复
原始多孔网格接触，用于对照。
C/U/Y 直接使用完整三角网格，保留真实开口、凹槽和通道，没有用单个凸包封闭
通道。原始 U 的孔距实测 8.75 mm，与板的 10 mm 网格不一致。演示使用单独的
``U-Clip-wide``，整体为原始 U 的 1.5 倍，并配套 65×28×2 mm 转接板。
转接板板侧孔距 30 mm，夹具侧孔距 13.125 mm；放大后的夹具孔径为 6.75 mm，
需对应紧固件或衬套。原始 U、wire-to-base adapter、wire harness 和全部官方
文件保留在素材库中。旧布局仍可装配原始 base connector 与 wire-to-base adapter；
夹具底面位于板顶，加宽 U 位于转接板顶面，不对板面开槽。不添加螺丝模型。
其余参考件默认不在台面旁摆放。需要查看时，在布局中设置
``display.reference_assets=true``，会同时添加参考件的外观和静态碰撞。
没有假设它们能与 USB/HDMI 等产品插头配对，也未将适配件标为官方原件。

默认单臂、双臂布局及随机夹具采样使用用户提供的新 STL：``clip_Xiaolong_v1``
替换 C 夹，``round_clip_v1`` 替换绕线圆柱，``clip_support_v1`` 替换连接支座。
原始 STL、完整米制网格、SHA-256 和安装变换保存在 ``assets/user_fixture_v1/``。
源坐标的 +Y 转为安装坐标的 +Z，以安装脚底面的包围盒中心为原点。仅进行刚体变换和
毫米到米的单位转换，不缩放适配、不裁剪、不简化三角面。显示和碰撞使用同一网格。
新件通过 ``local_xy_m`` 放置，保留旧安装基准的 XY 位置和朝向，不假定新件的所有
螺丝孔都匹配板孔。新支座不附加旧 wire-to-base adapter。U 和 Y 不在本次三个
替换文件中，继续使用布局指定的型号。

Xiaolong 夹的导向轴沿局部 Y，中心距底面 10 mm。新圆柱的杆半径为 15 mm，
绕线目标中心高度为 25 mm，路径按新尺寸生成。支座总高为 54 mm，若将其设为
路径端点，几何目标从支座上方通过。Z-harness 的圆柱也已替换，其原有机器人
动作时序仍需重新验证，几何替换不代表旧动作已完成物理验证。

默认轴向通道的几何净直径约为 Xiaolong 夹 7.97 mm、加宽 U 12.02 mm、Y 叉口 9.26 mm。
这些值来自对实际网格沿指定轴的距离采样，运行报告同时记录所选线缆的径向余量。
6.8 mm 线缆在 Xiaolong 夹的中心轴处有约 0.59 mm 径向余量；8.5 mm 线缆无法通过，
加载目标路线时会拒绝该组合。轴向净空不代表能从上方压入。
原始 ``C-Clip`` 和此前的 ``STEP-Clip`` 仍可由旧布局显式选择。
上述净空只说明指定高度的线身可以通过，不证明粗大的插头能从封闭通道穿过，也不证明
线身可穿过弹性卡扣入口。C/U/Y 都是固定刚体，不模拟压入、弹性回弹、主动开合
或夹持保持力。Y 使用开放叉口，尚未实现闭锁夹持。

布线场景不包含剪刀、剪切检测或切口表面。线缆使用完整表面和普通接触管线。

复用与验证
----------

台架使用 CAD 缓存与来源清单、``RoutingLayout``/``RoutingBench`` 和现有渲染、
鼠标拾取。线缆及插头继续使用 Cosserat/VBD；原生接触的摩擦历史与小幅位移计算
以及 Dahl 反向更新有数值修正，详见 :doc:`cable_episodes`。布线不接入剪刀或剪切规则。

可复现实测入口::

    uv run --no-sync python -m unittest cable_sim.tests.test_routing -v
    uv run --no-sync python scripts/validate_cable_routing.py
    bash scripts/run_cable_routing.sh --preset --headless --state target --demo --test \
        --num-frames 300 --video ../runs/cable_routing/final/routing_demo.mp4 \
        --ffmpeg /path/to/ffmpeg --output ../runs/cable_routing/final/demo

``--demo`` 在指定线段上施加有界弹簧力，再释放，所有动态姿态来自现有 VBD
积分，不通过插值改写线缆姿态。运行报告和逐帧 NPZ 与视频一起输出。
``scripts/validate_cable_routing.py`` 逐个运行七种产品初始状态，验证拾取、精确重置、
夹具增删旋转、布局保存/重载和完整线缆拓扑，还对录制中的若干帧检查实际渲染线皮
和插头代理相对于 CAD 的穿透。报告明确给出采样帧，不把抽样结果当作连续时间证明。
还可通过 ``scripts/render_routing_recording.py``，指定 ``--report``、``--video``
和 ``--ffmpeg``，重放同一份原始姿态并切换全景和 C11 接触近景。重放不重新积分
或插值姿态，输出记录原始 NPZ 的 SHA-256。

交付目录为 ``../runs/cable_routing/final/``，包含俯视、斜视、接触近景、初始台面
截图、动态视频和录制。验收结果位于 ``../runs/cable_routing/validation/``。
旧交付录制和报告包含已移除的剪切集成内容，不能作为当前动力学验收证据。
当前空闲漂移、抬起和释放验证使用 ``scripts/validate_routing_idle.py``，全程连续积分。
目前完整随机场景的静止验收仍失败；旧休眠结果不能用于验收。
仍未实现完整自动穿线策略、卡扣柔顺/开合、销脚压入过程、真实夹持力或材料标定。
