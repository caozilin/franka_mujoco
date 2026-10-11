# 躺下圆柱→白区：名义闭环四候选结果

2026-10-11完成。Panda，seed0–99，全部开启域随机化，PRE/POST全0容差。每个初始化状态评估两抓取方向×两对称放置方向，在完整求解且通过原有硬约束的候选中选择平均关节L2速度最小者。所有验证均调用统一正式纯运动学闭环后端，没有物理步进。

后续UI默认参数接入修正及名义验证固定速度项规则见[修正记录](ui_nominal_objective_fix_zh.md)。下列数字保留原实验条件，不覆盖为新版结果。

## 结果

| 指标 | 原mY优先选择 | 四候选完整闭环选择 |
| --- | ---: | ---: |
| 完整运动学可执行 | 99/100 | 100/100 |
| 可执行且桌面净空≥5mm | 99/100 | 100/100 |
| 共同成功99例的平均速度，rad/s | 0.256670 | 0.222765 |

共同成功99例中，51例速度降低、48例持平、0例变差。逐seed速度相对下降比例的平均值10.6242%，中位数0.4507%；仅51例改善实例的平均下降20.6234%，最大下降48.7278%。这些是相同初始化、相同控制参数下的配对比较，不是对后续容差最优值的比较。

400个候选中309个完整可执行，且均满足5mm标注净空；90个优化器求解失败、1个桌面接触失败。100个获选方案的最小桌面净空下界为10.1992mm。获选候选分布：grasp0_place0=31、grasp0_place1=12、grasp1_place0=41、grasp1_place1=16。

旧策略失败的seed25被恢复：新方案grasp1_place0，Home到抓取姿态约11.9835°，速度0.215956rad/s，最小桌面净空10.2684mm。旧方案完整求解失败，不报告其部分轨迹速度作为可比指标。没有新失败实例。

5mm仅用于独立标注资格记录，不参与本轮任务失败判据与候选排名。实际硬失败仍包括接触、自碰撞和完整求解失败。

## 耗时与缓存复核

10进程批次墙钟98.81秒，包括获选轨迹正式复核、旧策略对照与检查；seed25已在预检中完成并从缓存读取。运行期间相关测试同时执行。因此此时间是本轮实测，不作为独占机器的性能基准。

本批次每seed新入口平均6.960秒，包含首次四候选验证和获选轨迹执行；旧入口平均2.690秒。之后独立对全部100seed进行共享执行器初始化复核，禁止任何候选后端调用和物理步进，100/100均命中原表；含场景加载／随机化的缓存初始化均值0.08275秒。实时UI实际状态若与离线状态不同，应新增记录而不是强行复用同seed。

已核对每个候选为全0容差、无物理步进、结果资格一致、选择为可执行最小速度候选；获选轨迹正式重跑与表中轨迹指标完全相同。软件异常0例。

## 保存位置与复现

- 实验原始数据及汇总：[实验目录](../../analysis_results/nominal_plan_table_cylinder_lying_first100_dr_20261011/)，各seed包含selected.json、legacy.json、summary.json。
- 全部结果：[summary.json](../../analysis_results/nominal_plan_table_cylinder_lying_first100_dr_20261011/summary.json)。
- 条件指纹：[manifest.json](../../analysis_results/nominal_plan_table_cylinder_lying_first100_dr_20261011/manifest.json)。
- 缓存复核：[verification.json](../../analysis_results/nominal_plan_table_cylinder_lying_first100_dr_20261011/verification.json)。
- UI与离线共用的格式化JSON表：[共享表目录](../../analysis_results/nominal_plan_table/v1/Geometry_Region_-_Lying_Cylinder/panda/)。旧版本指纹条目保留，当前实验所用准确路径记录在逐seed汇总中。
- 脚本：benchmark_nominal_plan_table.py；复核：verify_nominal_plan_table.py。
- 使用与扩展说明：[后端打表说明](../../docs/nominal_plan_table_zh.md)。仅该任务启用新选择，后续任务提供稳定候选列表即可复用存储及正式验证机制。

运行／恢复遵循protocol_zh.md的命令。复核可运行`uv run python verify_nominal_plan_table.py`。结果格式为标准UTF-8、缩进JSON，每个候选完成立即原子保存；文件锁防止并发覆盖，条件／实际状态／代码／依赖版本指纹防止误用旧结果，内容校验拒绝篡改后的旧评估缓存。

## 验证范围

相关测试86通过、2排除，语法检查和差异空白检查通过。2项Whiteboard UI播放测试在改动前函数的内存对照中也失败，本轮未修复。另一次扩大测试发现3项容差上下文预期不一致和11项旧MJCF home keyframe大小不匹配；后者在进入任务代码前加载场景即失败。详细测试不作为本次100seed结果的替代；100seed实验和缓存复核均已完成。

UI接入通过实际共享PresetTaskExecutor测试及100seed初始化复核；本轮未操作可视窗口，也未验证物理抓取成功率。文档按明确的验收范围、配对结果和可复现路径组织，避免混用运动学可执行、5mm标注资格与物理任务成功。
