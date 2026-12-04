# joint13 空间 OOD：名义记录、容差标注与视频离线测评

状态：**已完成并通过数据审计（2026-11-16）**。5类单子任务各10个最终自定义布局；50条名义专家记录+50条真值容差专家记录；本地服务/客户端完成1764个16步预测块。所有最终专家记录任务成功；这不是模型闭环成功率。

任务：球体放托盘、直立方盒放托盘（不倾斜）、躺放圆柱放托盘、圆柱放窄盒、带柄锅盖归位。

模型：本地 TaskTol mix20 NoState joint13 LoRA checkpoint 40000，RTX 5070 Ti。全部模型预测只保存到文件，未驱动仿真。

最终50个布局的双方XY位置都在各自训练任务的位置凸包之外；进一步扫描全部2500条训练episode，以相同物理资产合并参考后，双方位置也全部在全任务同资产凸包之外。保留72次名义采集尝试：52次成功、20次失败；最初选入的2个成功布局因更严格的跨任务位置标准被替换，原数据保留。最终位置选择不使用模型表现。

标签复用训练协议：读取原样名义动作和夹爪观测，通过现有正式运动学反事实后端做DSP结构化初始化+16额外查询，单方向上限30°，净空5mm，选择速度最优的合格容差界。再用同一PresetSimulationBackend录制真值容差专家轨迹；仅在视频关闭后向模型提问。每10帧提问，保存全部16步；主指标使用不重叠前10步，完整16步另存。

真值容差视频、Pre+Post六方向的主结果（度）：

|粒度|绝对误差均值|绝对误差总体标准差|
|---|---:|---:|
|块内均值与真值之差的绝对值|5.264|8.225|
|同rollout同阶段跨块均值与真值之差的绝对值|5.004|7.152|

各粒度先求预测均值，再逐样本取误差绝对值，最后统计均值及标准差。2026-11-16按用户要求修正主表口径，基于已保存模型输出重算，未新增推理或仿真。JSON主字段为absolute_mean/absolute_std，CSV新增absolute_error_deg；原有有符号mean/std保留用于追溯。

块内预测标准差均值0.633°，跨块预测均值的标准差均值3.100°，两者描述预测波动。

本地源数据地址：

- [完整报告](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/REPORT.md)：名义/容差视频、逐阶段、逐任务、六方向、全部seed和OOD位置图。
- 原始请求与布局：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/plan.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/layouts/`。
- 训练位置参考：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/training_position_reference.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/global_same_asset_position_audit.json`。
- 最终选样与替换历史：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/selection.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/global_selection_amendment.json`。
- 每布局的名义/容差轨迹、双视频、DSP搜索和完整模型响应：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/cases/`。
- 指标：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/summary.json`；逐块`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/tolerance_prefix10_blocks.csv`；逐阶段`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/tolerance_prefix10_stages.csv`。
- 审计：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/audit.json`；验证：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/validation.json`；启动修订与精确源码快照：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/source_amendment.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/source_snapshots/`。
- 服务/客户端日志：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/services/`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_spatial_ood_recorded_20261116/inference.log`；采集、标注日志保留同目录。
- 模型：`/media/czl/sata/franka_my_code/openpi/checkpoints/pi05_tasktol_mix20_joint32_nostate_4xloss_3gpu_bs36_40k/TaskTol_mix20_joint13_4xActionLoss_NoState_LoRA_3gpu_bs36_40k_20261029/40000`。

审计核对了训练seed互斥、双角色全任务凸包排除、DSP预算及最佳候选、所有标签/轨迹SHA、物理执行容差界、200个视频流帧数、推理前后输入不变、模型身份、cadence10与16×6输出，并从CSV独立复算绝对误差均值/标准差。

验证：核心51项通过；扩大到标签与mask后80项通过、1项已有长任务mask断言失败（锅盖—梨长任务首段POST mask预期不一致，相关源码/测试均与HEAD一致，本次未改）。语法编译与diff检查通过。

范围：相对训练样本的位置支持OOD；固定预算搜索的训练式容差真值；极端布局包含画面边缘或部分出画。与之前模型闭环数据的输入及权重不同，不把差值直接解释为纯空间OOD泛化下降。

## 模型预测容差在固定名义动作上的闭环速度诊断

状态：50场景×4组=200次运动学闭环完成并通过独立审计。读取本次名义视频已有预测，仅用预测容差，不用模型动作；共享正式后端逐步反馈优化关节状态，无物理步进及新增推理。保持原标签的阶段端点坐标系、10Hz、IPOPT(1,0,10)、20迭代；预测裁剪0..30°，阶段内EMA alpha=.25，严格阶段不释放。

满足完整性与5mm净空的三组配对27条：模型速度指标降低**16.80 ± 10.10%**，真值降低**17.36 ± 9.71%**；模型平均少获得0.56个百分点降幅。零容差均速0.2760→模型0.2285 rad/s。每条轨迹先算降幅再等权平均，±为轨迹间总体标准差。

三组均完整的36条：模型降低19.75 ± 10.45%，真值20.20 ± 10.11%；该口径包含9条模型净空不合格轨迹。模型EMA50/50完整、33/50满足净空；17条净空不足（球体7、躺柱5、窄盒5），其中7条桌面几何穿透。真值50/50合格；零容差14条求解失败，不把失败前缀计为速度改善。不做EMA仅裁剪时，同36条降幅14.22%。

[诊断完整报告](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/REPORT.md)。原始运行目录：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116`；冻结协议与代码SHA：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/manifest.json`；逐场景四组结果及关节轨迹：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/cases/`；逐条对照：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/paired_cases.csv`；汇总：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/summary.json`；合格口径结论：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/interpretation.json`；独立审计：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/audit.json`；运行日志：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/run.log`；代码：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/run.py`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/audit.py`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/joint13_ood_predicted_tolerance_velocity_20261116/finish.py`。

验证：6项测试通过；无物理步进，100次零/真值重放精确复现旧评估；关节序列独立差分核对速度；逐行核对裁剪/EMA与严格阶段；冻结输入/源码SHA、失败排除和所有统计分母通过。测试最初因artifact导入路径收集失败，修正测试sys.path后通过；未更改或重测实验结果。速度结论适用于固定名义观测预测下的运动学闭环，不是物理任务成功率或变化观测重新推理的完整模型闭环。
