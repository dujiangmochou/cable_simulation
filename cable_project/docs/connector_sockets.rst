.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

接头与配对插座
==============

本扩展在原有数据线资产上加入可插入的刚体插座，继续使用 Cosserat 杆、VBD、
原生刚体接触和材料坐标驱动的线身表面。``cable_sim.connectors`` 中的
``ConnectorLibrary``、``SocketAsset`` 和 ``SocketState`` 是实验性接口。

接头种类
--------

统一库位于 ``src/cable_sim/configs/connectors/library.json``。以下 11 种接头
均有配对插座，欧标电源头与 DC 圆头分别定义。

.. list-table:: 已实现的配对资产
   :header-rows: 1
   :widths: 20 25 55

   * - ``--connector``
     - 类型
     - 外形与碰撞表示
   * - ``usb_c``
     - USB-C
     - 扁圆薄壁壳、双排 24 触点、两侧绝缘导轨与插座实体舌片。
   * - ``usb_a``
     - USB-A
     - 有四个真实卡孔的矩形薄壁壳、四触点与偏置插座舌片。
   * - ``hdmi``
     - HDMI Type A
     - 六边形折角空心壳、19 个触点与带实体舌片的配对插座。
   * - ``rj45``
     - RJ45 / 8P8C
     - Newton 原模型的插头和卡扣、八触点、带卡扣导向槽的配对插座。
   * - ``displayport``
     - 全尺寸 DisplayPort
     - 单角切边薄壁壳、20 触点、解锁按钮外观与插座实体舌片。
   * - ``audio_trs``
     - 3.5 mm TRS
     - 分开的 tip、ring、sleeve 金属段及两个绝缘间隔，插座内有三片触点外观。
   * - ``dc_barrel``
     - DC 5.5 × 2.1 mm
     - 空心圆筒端与带实体中心针的插座。
   * - ``usb_b``
     - USB-B
     - 双斜角薄壁壳、四触点、绝缘导轨与插座实体舌片。
   * - ``xlr``
     - 三针 XLR 公头 / 面板母座
     - 空心金属壳、三根实体针、母座的三个独立针孔。
   * - ``schuko``
     - 欧标 Schuko
     - 双圆针、侧面接地片、圆形凹槽与两个独立针孔。
   * - ``europlug``
     - 欧标 Europlug 两针
     - 窄壳、双圆针与绝缘针套，使用带凹槽的双针插座。

欧标线缆另一端提供 ``iec_c13`` 外观及碰撞资产，当前没有 C14 配对插座。
原 XLR 展示预设的两端使用同一个公头资产，不能视为常见的 XLR 公母成品线。
USB-B 示例另一端为 USB-A。其余组合可在 ``ends`` 中替换。

上述内容描述原展示预设。新增的 :doc:`common_cable_templates` 独立目录提供
XLR 公母线与 Europlug/C7 线端模型，不改变原插座演示。

精细几何与 CAD 依据
-------------------

所有内置参数化接头默认使用 ``precision_v1`` 几何。数字接口的插头薄壁与绝缘
导轨具有碰撞，插座舌片也参与接触；USB-A 卡孔同时存在于外观和碰撞模型中。
插座入口有 0.6 mm 深的实体导入倒角。护线套采用连续凹槽截面，电源针端部
带倒角，XLR 增加金属筒身和套环。质量、质心、惯量、线缆材料连接及 VBD
求解器沿用原实现。

RJ45 使用 ``newton/examples/assets/rj45_plug.usd`` 的插头和卡扣网格。
转换在插入端、肩部和线缆安装点处对齐现有定义，保留原网格的硬边。
缓存文件是 ``assets/connectors/newton_rj45.npz``，运行时不需要 USD 解析库。
原始文件的 SHA256 和转换说明保存在相邻 JSON 中，可重新生成::

    uv run --no-sync --with usd-core python scripts/prepare_rj45_asset.py

CAD 与图纸目录是 ``src/cable_sim/assets/connectors/references.json``。
参考包括 Neutrik NC3MXX / NC3FD-L-1、MENNEKES 10828 / 10833、KiCad 官方
STEP 库中的 USB、HDMI、音频、DC 和 RJ45 模型，以及 Winning DisplayPort
机械图。来源型号用于核对结构，不将其他产品的尺寸、材料或质量作为当前成品线
的测量数据。USB-B 厂商 CAD 链接当前未能返回 STEP，DisplayPort 与 Europlug
尚无已下载的直接 STEP，分别保留图纸及外形资料依据。

下载文件留在运行产物目录中，保留原厂或原库条款，不将它们重新声明为本项目
的 Apache-2.0 资产。除 Newton RJ45 外，运行时模型是依据参考重新构建的几何，
并非厂商 STEP 的逐件复制。下载和实体检查命令为::

    uv run --no-sync python scripts/fetch_connector_references.py
    uv run --no-sync --with cadquery python scripts/inspect_connector_cad.py --stl

``downloads.json`` 记录实际成功与失败、文件大小和 SHA256。
``cad_inspection.json`` 记录 OpenCascade 读入的实体数、有效性和完整包围盒。
包围盒包含安装脚和引线，不能作为插口的配合尺寸。

触点薄片、装饰螺钉和薄层镀层主要用于显示，不建立电气连接或接触弹簧。
RJ45 卡扣具有刚体碰撞包络和专用导向槽，但没有移植原示例中的转动弹簧与
锁止过程。插拔阻力使用下述状态机近似，不代表已复现真实弹片或机械卡锁。
弧面外观使用较密采样，碰撞使用较少凸片，并去除重叠衬层的重复接触约束。
自定义 ``npz`` 接头仍使用原有导入路径；显式旧碰撞定义可使用
``model.geometry = "legacy"``。

生成全部接口的正视图、斜视图、独立零件近景和短视频::

    uv run --no-sync python scripts/render_connector_gallery.py --ffmpeg /path/to/ffmpeg

总览位于 ``runs/connector_precision/previews/connector_gallery_oblique.png``，
每个类型的子目录保留 1920×1080 原图。``geometry_manifest.json`` 记录每类的
三角形数、碰撞分片数和来源说明。OBJ/MTL 导出包含分件材质及透明度::

    uv run --no-sync python scripts/export_data_cable_assets.py \
      --output ../runs/connector_precision/export

运行与控制
----------

从 ``newton/`` 目录运行，默认自动执行接近、插入、保持和拔出，周期为 4 秒::

    uv run --no-sync python -m cable_sim.examples connector_socket --connector usb_c
    uv run --no-sync python -m cable_sim.examples connector_socket --connector usb_a
    uv run --no-sync python -m cable_sim.examples connector_socket --connector hdmi
    uv run --no-sync python -m cable_sim.examples connector_socket --connector schuko

在窗口中使用 ``Manual insertion`` 开关启用手动控制。``Insertion`` 从 0 到 1
控制插入行程，``Offset X/Y [mm]`` 控制横向错位，``Roll [deg]`` 控制绕插入轴
旋转。``Release plug`` 释放驱动力，插头随后受重力、线身和接触作用。
重新勾选手动控制可恢复驱动。GL 原有右键抓取也适用于动态线身和自由插头。

插拔阻力状态机
--------------

原几何在正确对准时为插头保留间隙，缺少持续的轴向阻力。现在由四个状态控制
有限的反向作用力，壁面、舌片和后挡块仍由原接触求解器处理。

.. list-table:: 状态及切换条件
   :header-rows: 1

   * - 状态
     - 行为
   * - ``FREE``
     - 未进入接触深度或未对准，不施加额外阻力。
   * - ``INSERTING``
     - 进入接触深度后，施加不超过插入力上限的轴向阻力。
   * - ``SEATED``
     - 接近就位深度后提高向外运动的阻力上限，小于拔出门槛的拉力被抵消。
   * - ``WITHDRAWING``
     - 拉力超过就位门槛后，改用较低的滑动拔出阻力；退出接触区后回到自由状态。

进入与退出的深度阈值相差 0.5 mm，以减少入口附近的状态抖动。未就位时也可以
中途拔回，拔出中反向推进可重新插入。只有兼容、对准的动态插头参与状态机，
不对错位或不匹配的接口施加吸附力。USB-C 和欧标接口保留 180 度对称判定，
圆形 DC 和音频接口按各自的 ``roll_free`` 定义处理。
触底后的过压回退先回到正常就位深度，再判断拉力是否触发拔出，以免将底部
接触修正或控制器的回调误判为解锁。

阻力通过 ``CableAsset.step`` 自动加入每次求解，就位不会修改插头质量、运动
模式、位置或关节拓扑。每步根据轴向速度和已有外力计算停止所需的力，再按
当前状态限幅，避免直接施加常数反向力导致低速反复反向。力通过插头质心，
插座记录同一作用点的反作用力和力矩。它没有单独求解线缆和所有接触约束的
耦合静摩擦，因此就位保持允许小量漂移，不是刚性焊接。旋转、侧向脱离和
真实卡扣按钮未建模；RJ45、DisplayPort、XLR 统一使用拉力门槛释放。

.. list-table:: 默认任务参数 [N]
   :header-rows: 1

   * - 接口
     - 插入上限
     - 滑动拔出上限
     - 就位拔出门槛
   * - USB-C
     - 8
     - 6
     - 10
   * - USB-A
     - 8
     - 5
     - 9
   * - USB-B
     - 7
     - 5
     - 8
   * - HDMI
     - 7
     - 5
     - 8
   * - RJ45
     - 6
     - 4
     - 10
   * - DisplayPort
     - 8
     - 5
     - 10
   * - 3.5 mm TRS / DC 圆头
     - 4
     - 3
     - 5
   * - XLR
     - 8
     - 5
     - 10
   * - Schuko
     - 12
     - 10
     - 16
   * - Europlug
     - 8
     - 6
     - 10

这些数值是可调的任务参数。USB-C 的 8 N 插入上限和 10 N 就位拔出门槛参考
`Amphenol USB Type C 资料 <https://cdn.amphenol-cs.com/media/wysiwyg/files/documentation/datasheet/inputoutput/io_usb_type_c.pdf>`_
给出的插入 5–20 N、初始拔出 8–20 N 范围；6 N 是单独选取的滑动阻力，
不将厂商的峰值要求解释为整段行程的恒定力。其他接口没有逐型号实测依据，
不能把表格数值作为标准要求或产品性能。需要作者补充：若用于真实连接器的
定量实验，应测量目标型号的插拔力并替换预设。

实现参考了
`MuJoCo 的 friction loss <https://mujoco.readthedocs.io/en/3.5.0/computation.html#friction-loss>`_
中以有限力抵抗运动的做法，以及
`Gazebo DetachableJoint <https://gazebosim.org/api/sim/10/classgz_1_1sim_1_1systems_1_1DetachableJoint.html>`_
的连接与释放状态。Gazebo 插件本身依赖消息触发拆装，不提供这里的插拔力
门槛；本实现没有复制这些项目的代码，也没有新增 MuJoCo/Gazebo 依赖。

增大整体阻力或单独改变三个力参数::

    uv run --no-sync python -m cable_sim.examples connector_socket \
      --connector usb_c --resistance-scale 1.5
    uv run --no-sync python -m cable_sim.examples connector_socket \
      --connector usb_c --insert-force-n 8 --withdraw-force-n 6 --breakaway-force-n 10

``--resistance-scale 0`` 关闭状态机以便比较。示例驱动力上限为 20 N，门槛超过
可用驱动力时，无法完成插入或拔出是预期行为。示例使用带限幅的隐式 PD 力驱动，
避免新增阻力后原低刚度驱动停在就位位置之前。

程序中可在构建资产前传入 ``SocketAsset("usb_c", resistance={"breakaway_force_N": 12})``。
完整参数见 ``socket.resistance``，含深度阈值和整体 ``scale``。构建后每个插座的
``resistance_states`` 和 ``resistance_forces`` 是按线缆端点索引的设备数组，后者
单位为 N、朝插座外为正。窗口显示状态和阻力，JSON 的每帧记录包含
``resistance_state``、``resistance_force_N``，并保存当次参数。

``--manual`` 从手动模式开始，``--blocked`` 演示横向错位被壁面挡住。
``--offset-mm`` 指定初始横向偏移。``--camera socket`` 为默认近景，
``--camera cable`` 显示更大范围。``--collision-proxies`` 或查看器的碰撞显示
开关显示实际复合碰撞体，``--debug-frames`` 显示插座局部 +Z 轴。

插头是 dynamic 刚体，通过施加在质心处的有界力和力矩跟随目标位姿；没有
直接设置动态刚体位置，没有吸附或插入后焊接。插座是固定的 kinematic 刚体。
界面显示的 ``Seated`` 是几何对齐与插入深度判据，不会创建新的约束。

默认先用 1.5 秒物理时间在重力下稳定线缆，并将受控插头保持在初始位置，
再开始记录插拔。这样显示的是已经下垂的线缆，而非刚初始化时竖起的线身。
该阶段保留位姿、速度、参考构型和材料摩擦历史；开始记录时只重启命令时钟。
``--settle-seconds 0`` 可查看原始装配瞬态。预稳定阶段的最大接触穿透也写入报告。

HDMI 外形检查
------------

独立检查插头和插座的材质外形，并输出正视图、斜视图和旋转特写视频::

    uv run --no-sync python scripts/inspect_connector.py --connector hdmi \
      --output ../runs/cable_latest/hdmi --ffmpeg /path/to/ffmpeg

``hdmi_plug_front.png`` 和 ``hdmi_socket_front.png`` 分别直接以全分辨率渲染
插头与插座正面。特写中的两个零件分开放置并面向相机，插拔演示仍使用上述
``connector_socket`` 入口。外壳具有宽边、短直侧壁和下部斜边，插头内部留出
插座舌片的通道，两侧触点按 10 与 9 排列。外观和碰撞共用截面定义；插头壳壁
由六个凸体围成，内部绝缘条与插座舌片也具有碰撞。

视频中默认使用完整材质。多场景验证逐场景启动独立 GL 进程，避免重复创建
上下文后的空帧；写入器拒绝全黑帧。还可解码检查成品的每一帧::

    uv run --no-sync python scripts/validate_rendered_video.py \
      ../runs/cable_latest/hdmi/hdmi_inspection.mp4 \
      --output ../runs/cable_latest/audit --ffmpeg /path/to/ffmpeg

检查结果包含帧数、空帧编号及每秒抽帧图；标题和页脚不参与空画面判定。

配置与场景接入
--------------

线缆配置统一位于 ``configs/cable_templates/``。模板通过目录内的接头定义
选择两端接口，包含 USB、视频、网络、音频和电源线。通用线缆场景可加载模板，例如::

    uv run --no-sync python -m cable_sim.examples data_cable \
      --asset-config src/cable_sim/configs/cable_templates/schuko_c13_1m_black.json --scenario drop

``cable`` 控制线长、半径、线密度、截面刚度、阻尼、护套和表面材质；
``ends`` 独立选择接头并覆盖参数。库中每个接头分别定义 ``dimensions_m``、
``materials``、``mass_kg``、``com_m``、``inertia_kg_m2``、``mount``、
``collision`` 和 ``mating``。质量为 kg，长度为 m，惯量为 kg m²，四元数为 xyzw。
惯量留空时使用配置外壳的实心长方体近似，关于显式质心计算；碰撞几何密度为零，
不重复增加质量。安装材料连接及质心偏置力矩沿用数据线实现。

``mating`` 的截面、深度、间隙、针孔位置与就位点驱动插座生成。
``dimensions_m`` 驱动参数化外观，接头碰撞体则显式存储在 ``collision`` 中。
改变接头尺寸时必须同步调整碰撞体、安装点、质心/惯量及配对参数；本实现不会
在任意改动尺寸后自动重建这些物理参数。

在自己的场景中加入插座::

    from cable_sim.connectors import ConnectorLibrary, SocketAsset
    from cable_sim.data_cable import CableAsset, CableAssetConfig

    library = ConnectorLibrary.load()
    socket = SocketAsset("usb_c", library=library, pose=[0, 0, 0.085, 0, 0, 0, 1])
    config = CableAssetConfig.load()
    config.data["connector_library"] = library.data["connectors"]
    asset = CableAsset(config, centerline_points, sockets=[socket], device="cuda:0")
    metrics = socket.measure(asset.state.body_q.numpy()[0], connector_type="usb_c")

此处 ``centerline_points`` 是 n+1 个初始材料节点，形状为 (n+1, 3)，单位 m；
需由场景提供，n 对应 ``cable.segments``。插座位姿是前开口中心的世界坐标系。
局部 +Z 从插座向外，孔向 -Z 延伸；正确插入时，插头与插座的 +Z 同向。
``SocketAsset`` 只能构建到一个模型一次。当前插座固定在初始位姿，
``measure`` 使用该安装位姿，未实现移动插座的控制和测量同步接口。

验证与视频
----------

运行所有 11 个接口的正确插入/拔出与错位阻挡，共 22 个动力学用例::

    uv run --no-sync python scripts/validate_connector_sockets.py \
      --output ../runs/connector_sockets/final --videos --record-negative \
      --ffmpeg /path/to/ffmpeg

视频编码需要支持 libx264 的 ffmpeg；省略视频参数可只运行物理验证。
``--connectors usb_c usb_a hdmi schuko`` 可选择子集。每个用例保留命令、日志、
JSON 帧级测量和 NPZ 原始刚体位姿，``summary.json`` 汇总退出码、就位帧数、
接触数量、插入深度与穿透记录；接触缓冲区溢出会导致验证失败。
``--reuse`` 只复用命令一致且已通过的记录，不检查源代码版本；代码改变后应
重新运行相关用例。

正确插入用例要求保持阶段达到就位，并在 4 秒内拔出；错位用例要求保持阶段
产生实际插座接触，且没有穿过壁面达到就位。接触点穿透在每个子步求解后记录，
验收阈值为 1 mm。该指标来自接触管线返回的见证点，不能作为全表面、连续时间
或任意位姿下无穿透的保证。默认 60 Hz 输出，每帧 48 子步、每子步 32 次 VBD
迭代；CUDA 可用时捕获计算图，也支持 ``--device cpu --no-graph``。

重点回归::

    uv run --no-sync python -m unittest \
      cable_sim.tests.test_connectors cable_sim.tests.test_connector_resistance cable_sim.tests.test_data_cable \
      cable_sim.tests.test_scissors cable_sim.tests.test_package_boundary \
      newton.tests.test_viewer_mesh_texture -v

导出所有接头、插座的分材质 OBJ/MTL，以及橡胶/编织材质贴图::

    uv run --no-sync python scripts/export_data_cable_assets.py \
      --output ../runs/connector_sockets/assets

``manifest.json`` 包含尺寸、质量、碰撞与配对参数和来源说明。OBJ 单位为 m；
MTL 的粗糙度/金属扩展是否显示取决于导入器。

近似与来源
----------

所有新增网格均为本仓库原创参数化模型，采用 Apache-2.0 许可，未分发第三方 CAD。
尺寸、质量、质心、惯量、间隙和线身力学参数均为示意估计。库中链接的
`Mennekes 外形资料 <https://www.mennekes.org/fileadmin/products_media/downloads/produktinfo/20250604/17038_en.pdf>`_
与 `Neutrik XLR 资料 <https://www.neutrik.us/en-us/product/nc3fd-lx?c=audio>`_
仅供外形参考，不代表已实现对应产品的工程尺寸或装配公差。
HDMI Type A 的轮廓与触点排列参考
`Molex 厂商图纸 <https://www.molex.com/content/dam/molex/molex-dot-com/products/automated/en-us/salesdrawingpdf/208/208658/2086581001_sd.pdf>`_；
壳壁厚度、折角比例、插入间隙和内件仍是原创示意近似，未导入该厂商 CAD。

插座孔由多个凸体围成，保留刚体壁面、DC 中心针和 XLR/欧标的独立针孔。
金属装饰边不添加第二套碰撞体。显示表面删除凸体分区的内部面，保留开口边界。
HDMI 的壳壁、内部绝缘条和插座舌片有碰撞，小触点没有独立弹性接触。
USB、DP、RJ45 的金属端仍使用截面匹配的实心凸体近似，其触点、内部舌片与卡扣
没有精细碰撞；不能用于触点压合或卡扣保持力研究。
圆孔采用多边形近似。没有电气行为、弹性触点、锁扣机构、插拔力标定或 CCD。
插座在释放插头后仅通过现有摩擦与接触作用保持，不提供机械锁定。

新接头和插座不注册为剪刀，不产生剪切事件；原有剪刀拓扑切断路径保持独立。
线身使用各自配置的伸长/剪切刚度、分方向材料阻尼和 Dahl 内部摩擦，详见
:doc:`data_cable_assets`。环境阻力同样从资产配置读取，不另设插座演示专用数值。

实验性接口
----------

.. automodule:: cable_sim.connectors
   :members: ConnectorLibrary, SocketAsset
   :member-order: bysource
