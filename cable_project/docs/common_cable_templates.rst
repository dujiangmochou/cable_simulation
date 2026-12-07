.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

常用 cable 模板（44 个）
=======================

本目录扩展已有的 11 种配对接口，按常见桌面、外设、音频及欧标电源使用场景
选择 44 个模板、17 个规格系列。选型参考厂商目录，不代表销量排名。
每条线分别设置 A、B 两端，长度、外径、质量、颜色及材料参数均可独立修改。
这是当前默认线缆预设库。桌面展示从中选择 10 个代表模板。

入口是 ``src/cable_sim/configs/cable_templates/catalog.json``。
同目录 ``templates.csv`` 可用表格软件打开，列出全部 44 行参数；每个模板有
独立的 JSON。``definitions.json`` 保存选型、参考事实及力学初值，
``sources.json`` 保存 19 条厂商资料的链接、核对日期及事实摘要。
核对日期为 2026-10-28，运行时无需联网。

模板范围
--------

下表质量包含两个接头。范围及单值均为模板计算值，不表示全部规格已实测。
外径带 ``*`` 的项目缺少厂商线身外径，使用仿真估计值。
黑、白、灰、蓝、黄是选定的显示颜色；具体色号不是厂商测色结果。

.. list-table:: 规格系列
   :header-rows: 1
   :widths: 28 9 20 12 16 15

   * - 两端与规格
     - 数量
     - 长度 (m)
     - 外径 (mm)
     - 整线质量 (g)
     - 颜色
   * - USB-C / C，USB 2.0、60 W、PVC
     - 3
     - 0.5 / 1 / 2
     - 3.6*
     - 22–64
     - 黑 / 白
   * - USB-C / C，USB 2.0、60 W、编织
     - 2
     - 1 / 2
     - 4.5
     - 34–60
     - 黑 / 灰
   * - USB-C / C，10 Gbps、60 W
     - 1
     - 1
     - 4.8*
     - 48
     - 黑
   * - USB-A / C，USB 2.0
     - 3
     - 0.5 / 1 / 2
     - 3.8*
     - 26–71
     - 黑 / 白
   * - USB-A / B，打印机线
     - 3
     - 1 / 2 / 3
     - 4.5
     - 44.75–108.25
     - 黑 / 灰
   * - USB-C / B，打印机线
     - 2
     - 1 / 2
     - 3.8*
     - 27–44
     - 黑
   * - HDMI Type A / A，18 Gbps
     - 4
     - 0.5 / 1 / 2 / 3
     - 6.0
     - 38.75–132.5
     - 黑
   * - DisplayPort / DisplayPort，DP 1.2
     - 3
     - 1 / 2 / 3
     - 7.3
     - 85–207
     - 黑
   * - USB-C → DisplayPort
     - 2
     - 1 / 2
     - 4.5*
     - 34–52
     - 黑
   * - RJ45 / RJ45，Cat6 UTP
     - 5
     - 0.5 / 1 / 2 / 3 / 5
     - 6.0
     - 26.5–211
     - 蓝 / 黄 / 灰
   * - RJ45 / RJ45，Cat6A S/FTP
     - 1
     - 2
     - 5.7
     - 80
     - 黑
   * - 3.5 mm TRS / TRS
     - 3
     - 0.5 / 1 / 2
     - 3.0
     - 11.28–27.11
     - 黑 / 白
   * - USB-A → DC 5.5 × 2.1 mm
     - 2
     - 0.5 / 1
     - 3.2*
     - 21–29
     - 黑
   * - USB-C → DC 5.5 × 2.1 mm
     - 1
     - 1
     - 3.4*
     - 28
     - 黑
   * - XLR 三针公头 / 母头
     - 3
     - 1 / 2.5 / 5
     - 6.4
     - 123–335
     - 黑 / 蓝
   * - Schuko / IEC C13
     - 3
     - 1 / 2 / 3
     - 6.8*
     - 128–284
     - 黑
   * - Europlug / IEC C7
     - 3
     - 1 / 1.5 / 3
     - 6 × 4
     - 59.33–130
     - 黑 / 白

接口及规格边界
--------------

常见 XLR 麦克风线使用公母两端。本目录新增 ``xlr_female`` 线缆母头，保留
原来 ``xlr`` 公头。``iec_c7`` 为 Europlug 两芯线提供八字母端，避免将其
接到需要保护接地的 C13。新增线端具有独立刚体、质量、安装位置、可见孔洞及
相应碰撞几何，尺寸与质量仍为估计，没有配套插拔阻力或锁扣模型。
它们不加入原来的 11 种插座演示。

USB-C → DP 规格要求源设备支持 DP Alt Mode，模板记录 A → B 方向。
USB/DC 参考资料只支持 5 V 类供电，未添加 9/12/20 V PD 触发能力。
TRS 为三极立体声接口。协议、带宽、额定功率、接地与极性作为规格标签保存，
当前力学仿真不模拟电气行为。改变接口下拉框不会验证新的电气组合。

参数含义与资料依据
------------------

``cable.length_m`` 是两个材料安装截面之间的柔性杆参考弧长。选型中的
0.5、1、2 m 等标称长度直接映射到该弧长，刚性接头仍延伸到杆外。
厂家成品长度的测量基准并不总是明确，不能据此声称仿真成品端到端长度与
厂商值完全相同。精确长度约束需要作者补充实物柔性段测量。

线身质量按 ``linear_density_kg_m * length_m`` 计算，再加 A、B 端的
``mass_kg``。资料提供整线净重时，先扣除估计的两个接头质量，再除以参考
长度得到线密度，其他长度沿用这一线密度及接头质量。这是长度变体推算，
不是对应 SKU 的官方重量。DC 线缺少质量资料，使用估计线密度。
XLR 直接采用 CMK 222 散线的 53 g/m，再加两个估计的 35 g 接头。
CCM FM 资料只支持公母组合与长度选型，模板不冒用它的产品身份。

外径优先采用厂商明确的 ``Cable OD``，不用 ``Product Width``、包装尺寸
或导体 AWG 代替。Europlug 参考线身为 6 × 4 mm，本模型用 6 mm 圆形
外观与碰撞包络，两个弯曲方向采用不同的估计刚度；它不是精确扁线截面。
缺失的 AWG 保存为 ``null``。颜色和编织外观是可编辑的显示参数。

``cable.section_rigidities`` 中 ``stretch_N``、``shear_N`` 是截面拉伸刚度
EA 与剪切刚度 GA，单位 N；``bend_Nm2``、``twist_Nm2`` 是弯曲刚度 EI
与扭转刚度 GJ，单位 N·m²。它们不是弹簧常数，也不是导体或护套杨氏模量。
求解器按材料关节对偶长度换算关节系数。同一截面改变总长度时保持这些截面
刚度；整条线的变形响应仍随长度变化。所有这些数值沿用或调整已有展示调参，
未经过真实线缆辨识。

2026-11-11 根据 USB-C/C 交互 demo 中用户选定的 10 倍弯曲刚度，将全部
44 个模板的 EI 及两个弯曲轴刚度同步设为初始值的 10 倍。USB-C/C PVC 的
EI 现为 4 × 10⁻⁴ N·m²。此修改记录在 ``definitions.json`` 的
``mechanics_revision`` 及各模板的来源字段中，是交互试调取值，未完成逐种
实物标定。EA、GA、GJ、阻尼时间、屈服曲率及硬化系数沿用原值；求解器中
按 EI 与阻尼时间计算的弯曲阻尼系数也随 EI 增加。

合并后的 Excel 与 CSV 表格可从当前目录参数重新生成::

    uv run --no-sync python scripts/build_cable_summary.py

输出位于 ``exports/cable_summary/``，包含 14 类接口组合、17 个规格系列、
44 个原始模板、参数说明及原有来源记录。

塑性使用现有的 ``bend`` 返回映射，USB、视频、网络及电源线模板采用估计的
屈服曲率 45–95 m⁻¹，第三分量为零表示不启用扭转塑性。
``hardening`` 是现有返回映射的无量纲方向硬化系数。音频、DC 和柔软麦克风线
默认 ``off``；这只表示当前模拟关闭塑性，不是材料不会产生永久变形的结论。
初始塑性曲率全部为零。

Dahl 内摩擦保留独立的曲率包络及过渡参数，表示有历史的有限摩擦力矩，
与修改塑性参考曲率不同。阻尼时间分别为拉伸 0.0015 s、剪切 0.003 s、
弯曲 0.06 s、扭转 0.04 s。塑性、内摩擦、阻尼共同影响卸载，需要一起标定。
厂家最小弯曲半径没有被换算为 EI 或屈服曲率。

逐字段 ``provenance.parameters`` 明确记录单位、来源与状态。
``manufacturer_reference`` 是参考产品或散线的资料值；``derived_reference``
是基于资料与估计的推算；``nominal_mapping`` 是长度映射；
``simulation_estimate`` 是仿真初值。非参考长度、颜色及结构的变化均作为
通用变体，不声称是原厂 SKU 或保留其认证。

使用与验证
----------

在 ``newton/`` 下重建所有模板及 CSV::

    uv run --no-sync python scripts/build_common_cable_templates.py

使用现有查看器选择新目录并载入一条混合接口线::

    uv run --no-sync python -m cable_sim.examples cable_library \
      --catalog src/cable_sim/configs/cable_templates \
      --asset usb_cb_printer_1m_black

省略 ``--asset`` 可陈列整个目录。较长线缆需更多分段，交互时推荐先选择单条。
也可将任意单个 JSON 交给 ``data_cable --asset-config``。

直接从 Python 加载和创建独立实例::

    from cable_sim.cable_library import CableLibrary

    library = CableLibrary("src/cable_sim/configs/cable_templates")
    config = library.load("xlr_mf_2p5m_blue")
    cable = library.create(config, device="cpu", ground=False)

逐个检查配置、11 种原接口覆盖、接头孔洞、可见几何、质量守恒和短时前向仿真::

    uv run --no-sync python scripts/validate_common_cable_templates.py

默认检查 44 个模板，每条运行 3 步，步长 1/600 s，在 CPU 上无地面自由下落。
报告保存到工作区 ``runs/common_cable_templates/validation.json``，记录全部
实例的质量、分段与两端类型。该检查不等同于长时接触稳定性或实物标定。
需要作者补充：实物柔性长度与截面、接头质量/质心/惯量，以及拉伸、弯曲、
扭转加载卸载数据。尤其需要用这些数据区分塑性与内摩擦造成的残余形变。

主要参考资料
------------

USB 类主要依据 `USB2CC1M <https://media.startech.com/cms/pdfs/usb2cc1m_datasheet.pdf>`_、
`USB2CC1MNCBR <https://media.startech.com/cms/pdfs/usb2cc1mncbr_datasheet.pdf>`_、
`USB2HAB2M <https://media.startech.com/cms/pdfs/usb2hab2m_datasheet.pdf>`_ 及
`USB2CB1M <https://media.startech.com/cms/pdfs/usb2cb1m_datasheet.pdf>`_。
视频与网络类依据 `HDMI2-CABLE-4K60-2M <https://media.startech.com/cms/pdfs/hdmi2-cable-4k60-2m_datasheet.pdf>`_、
`DISPL2M <https://media.startech.com/cms/pdfs/displ2m_datasheet.pdf>`_、
`CDP2DPMM1MB <https://media.startech.com/cms/pdfs/cdp2dpmm1mb_datasheet.pdf>`_ 及
`Cat6A <https://media.startech.com/cms/pdfs/nlbk-2m-cat6a-patch_datasheet.pdf>`_。

音频类依据 `MU6MMS <https://media.startech.com/cms/pdfs/mu6mms_datasheet.pdf>`_、
`Cordial CMK 222 <https://www.cordial-cables.com/en/products/cmk-222>`_ 和
`Neutrik NC3FXX <https://www.neutrik.us/en-us/product/nc3fxx>`_。
电源类依据 `Delock 85397 <https://cdn-reichelt.de/documents/datenblatt/E910/DELOCK_85397_DB-EN.pdf>`_、
`PXT101EUR <https://media.startech.com/cms/pdfs/pxt101eur_datasheet.pdf>`_ 及
`InLine 16654W <https://www.inline-info.com/en/InLine-power-cable-Euro-male-Euro8-male-white-1.5m>`_。
后者存在矛盾的厘米字段，采用明确的 1.50 m 长度字段；PXT101EUR 的 H05VV-F / SVT
字段冲突已保留在来源摘要中。其余完整链接见 ``sources.json``。
