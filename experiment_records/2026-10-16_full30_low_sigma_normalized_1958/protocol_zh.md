# 同1958例重算：速度能力归一化σmin

日期：2026-10-16。用户要求在新的σmin归一化定义下，重新计算上一轮全开30°最低50条。

## 固定定义

版本：`velocity_capability_v1`。逐状态计算

\[
\bar J=D_x^{-1}J_gD_q,\qquad
s=\min_{t\in\mathrm{完整轨迹}}\sigma_{\min}(\bar J(q_t)).
\]

- `Dx=diag(0.15,0.15,0.15,π/4,π/4,π/4)`。
- Panda：`Dq=diag(2.175,2.175,2.175,2.175,2.61,2.61,2.61)`。
- 使用完整6×7几何雅可比；不删除释放轴。平移三轴和旋转三轴内部尺度各自相同，因此现有tool-frame角速度行的正交变换不改变该指标。
- 无量纲，不截断到[0,1]。参考速度是指标尺度，不新增硬限速。
- `standard_metrics.sigma_min`必须来自`minimum_sigma_min_velocity_normalized`；缺失时不能使用raw值补齐。
- raw继续写入`minimum_sigma_min_full`，本实验摘要另列`sigma_min_raw`；不能用一个常数把旧raw最小值换算成新值。

## 与上一轮严格配对

源实验：`analysis_results/full30_low_sigma_1958_20261016/`。新实验从其已完成且哈希核验通过的manifest读取固定1958例，不重新选择seed。

范围仍为前述10任务、1958个任务—seed实例，保持原各任务数量及seed范围。Panda，域随机化概率1、环境seed=实例seed；PRE和POST任务允许轴的正反方向均30°。仅速度损失`delta_q_squared_only`，无加速度、σmin、EMA释放项；完整10Hz纯FK，最大IPOPT迭代20次，最多10进程。

沿用用户选择：完整运动学求解即可进入排名，桌面净空失败也纳入。桌面接触/穿透只记录，不提前截断；其他求解失败、自碰撞终止及不完整前缀不进入主榜。该实验不做BO搜索、不增加新阈值、不改变任务验收条件。

## 实现及防混用

发现现有离线适配`benchmark_custom_layout_pre_grid._run_kinematic_condition`的标准σmin仍指向raw字段。将这一处映射修正为新的归一化字段，保持其余执行行为和旧诊断字段不变，补充有值/缺失两种映射测试。

`benchmark_full30_low_sigma.py`更新为读取并核对正式后端的归一化最小值和metadata。重新执行仍复用`run_trial → run_counterfactual_trial`，未另写rollout/physics loop。旧版本排名脚本已保存在旧实验记录目录的`historical_scripts/benchmark_full30_low_sigma.py`。

每次新结果与上一轮同实例逐项比对，要求以下内容完全一致：

- PRE/POST盒、完整性、原有成功标签、失败原因和有效速度。
- 帧数、求解完成状态、优化拒绝帧、净空分布、释放统计、SO(3)释放记录。
- 速度、加速度、mY、旧raw轨迹统计字段（含raw σmin）。
- 全部域随机化和名义分支metadata。

任何不一致被记为实验/来源错误，而不是悄悄解释为归一化改变了轨迹。新归一化字段只增加观测，不参与本实验纯速度优化。

## 输出

独立目录：`analysis_results/full30_low_sigma_normalized_1958_20261016/`。原实验数据及旧排名不覆盖。

- `manifest.json`：固定源实验哈希、新代码指纹、归一化版本/矩阵参数。
- `cases/<task>/seed_XXXXX/trials/baseline_30.json`：新正式后端记录。
- 每例`sigma_summary.json`：新归一化σmin、raw诊断、与旧结果精确一致的核验标志。
- `summary.json`、`top50.json`：按新σmin重新排序，保留完整净空标签。
- `completion.json`、最终`audit.json`：完成证据与哈希。

先以3例pilot检查归一化字段、metadata、与旧轨迹精确一致性，再执行全1958例。相关排名、旧轨迹一致性、离线适配、归一化、标准指标及正式σmin测试34项通过；`compileall -q tasktol tests`和改动文件的`git diff --check`通过。

运行：

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run python benchmark_full30_low_sigma.py --workers 10
```

不与旧raw数值混算排名或沿用旧raw阈值。本实验只回答该固定历史池在新指标下最低50条，不代表它们是速度搜索后的最优容差盒，也不估计均匀任务总体概率。
