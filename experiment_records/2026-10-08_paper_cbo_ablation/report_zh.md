# CBO 观测信息增量消融

本全量实验已按用户要求停止，此表仅有M0基线，不代表M1～M3完成。
已完成的小规模验证及结论见[small_conclusion_zh.md](small_conclusion_zh.md)。

## 固定主集合：44个非穷举可行实例

| 方法 | 8次≤1% | 16次≤1% | 32次≤1% | 32次找到可行解 | 模型累计耗时P95(s) |
|---|---:|---:|---:|---:|---:|
| M0 | 67.73% | 92.95% | 97.73% | 100.00% | 17.876 |

## 逐阶段采纳判据

| 比较 | 16次提升(pp) | 调整置信区间(pp) | 改善/持平/退化实例 | 成本P95倍率 | 判定 |
|---|---:|---|---|---:|---|

置信区间：按实例配对bootstrap，10重复先在实例内平均；三比较Bonferroni调整，双侧98.333%。
主门槛：16次≥3pp且区间下界>0；32次整体退化≤1pp、各任务退化≤5pp；模型P95≤2倍。

## 分层结果

| 集合 | 方法 | 实例数 | 16次≤1% | 32次≤1% | 首次1%解截断查询均值 |
|---|---|---:|---:|---:|---:|
| large_domain | M0 | 18 | 85.00% | 94.44% | 9.72 |
| custom_nonexhaustive | M0 | 3 | 100.00% | 100.00% | 7.10 |
| all_feasible | M0 | 179 | 98.27% | 99.44% | 3.84 |
| primary/adjust_cylindrical_bottle | M0 | 17 | 98.82% | 100.00% | 5.41 |
| primary/cylinder_to_narrow_box | M0 | 13 | 96.15% | 100.00% | 6.68 |
| primary/geometry_region_cylinder_lying | M0 | 14 | 82.86% | 92.86% | 10.86 |

未在32次内命中，查询数评分记33；不是声称第33次可以命中。
无可行域共33例，单列不进入近最优分母。

## 审计

`{"original_m0_trace_equal": true, "initial_designs_paired": true, "observations_match_oracle": true, "no_repeated_queries": true, "reproducibility_verified_variants": []}`

只有完成阶段进入本表；未完成M3不能作采纳结论。

## 完整轨迹补采

`{"cases": 212, "ready_cases": 22, "points": 4802, "validated_points": 401, "complete_trajectory_points": 301, "incomplete_trajectory_points": 100}`

旧5mm违规点物理插值被截断，其速度不复用。补采使用接触判失败，5mm作为最终标注约束。
原成功点速度保持一致；未完成求解或指标覆盖不完整的轨迹继续排除目标GP。

数据与断点：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/paper_cbo_ablation_fulltrace_20261008`。协议见同目录 `protocol_zh.md`。
