# 四任务 × 50 seed：PRE 5° 全量搜索与分布先验

## 执行状态

实验已启动，结果逐点写入磁盘；最终统计以数据根目录的 `summary.json` 中 `complete: true` 为准。只有全部 200 个 seed 的候选点与参考轨迹完成，才自动执行先验分析并生成最终 `report_zh.md`，不从部分结果宣称先验有效。

数据根目录：

`analysis_results/seed_pre_grid_prior_5deg_20261007/`

执行日志：

`analysis_results/seed_pre_grid_prior_5deg_20261007/execution.log`

实时状态：`progress.json`。选样清单、历史指标和理由：`manifest.json`。

入口：[实时进度](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/seed_pre_grid_prior_5deg_20261007/progress.json)、[完整选样与配置](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/seed_pre_grid_prior_5deg_20261007/manifest.json)、[执行日志](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/seed_pre_grid_prior_5deg_20261007/execution.log)。

首轮 200 个 30° 起点已完成，实际联合网格为 4,504 个组合，另有 200 次名义参考。全量任务已转为脱离终端时限的后台运行，完成后自动执行先验分析。相关 46 项测试通过，语法检查通过。

## 选样

筛选来源为历史 25 任务 × 100 seed 的成对名义/30°记录：

`analysis_results/strict_all_training_20260928_2500seeds/full30_velocity_comparison.json`

先保留历史速度退化 seed，再按固定随机顺序补入历史全开失败 seed，不足 50 个时补入其余 seed。随机种子为 `20261007 + task_index`。

| 任务 | 历史速度退化 | 历史全开失败 | 其余补齐 | 总数 |
|---|---:|---:|---:|---:|
| 躺下圆柱→白色区域 | 3 | 47 | 0 | 50 |
| 扶圆柱瓶 | 18 | 23 | 9 | 50 |
| 扶长方体瓶 | 22 | 14 | 14 | 50 |
| 圆柱→窄盒 | 0 | 26 | 24 | 50 |

按历史 PRE 峰值估算约 4,572 个联合网格点；实际候选域使用本次起点重跑的统计量。该队列描述历史困难实例，后续评估总体分布时需要独立均匀测试集。

## 搜索设置

- Panda；10 个并行进程；与 UI 相同的正式执行后端。
- 实时名义系；单步优化 H=1；仅平方关节增量速度损失；EMA 释放权重 0。
- Ipopt 最大迭代 20；固定求解预算，不使用实时超时截断。
- 标注要求机器人到桌面至少 5mm。历史筛选记录仅以接触失败，两者规则分开保存。
- 首先运行 PRE/POST 允许轴的正反方向全开 30°。即使任务失败，仍保存其 PRE 六方向最大累计释放量。
- 每方向峰值向下取整到 5°倍数，枚举从 0 到该上限的所有联合组合。未允许轴保持 0。
- POST 固定为任务允许轴的双向 30°。
- 单独运行 PRE/POST 都为 0 的名义参考；它不同于网格中的 PRE0/POST30。
- 任意求解拒绝即判任务失败；失败点速度为 `null`。程序运行异常单独记录，重试保留旧输出。

这里的全局最优是上述有限 PRE 候选域内成功轨迹的最小速度。若起点在 PRE 完成前失败，候选上限来自截至失败的已观测峰值，阶段完成状态保存在后端原始摘要中。

## 先验分析计划

每个完整 seed 保存全部可行/不可行标签、精确最优组合，以及速度在最优值 1%、5%、10%以内的近最优区域。各有效方向上限归一化到 `[0,1]`，描述最优点在零边界、内部和上边界的分布。

采用同任务按 seed 留出验证：测试 seed 不参与先验训练；优先选择有效释放方向集合相同的训练 seed。以每个训练 seed 的 5%近最优区域作为联合核模板，逐 seed 等权。固定归一化带宽 0.18，并加入 20%均匀探索分量。

对照方法为均匀采样、联合先验采样、独立逐维先验采样。预算取 4/8/16/32/64/128，每个 seed/方法重复 50 次，仅重放已完整搜索的数据，不新增仿真。记录找到成功点、命中 1%/5%近最优区域的概率，以及找到成功点后的速度遗憾。另报告网格大于预算的子集，避免小网格直接穷举导致虚高。

固定 POST30 域无成功组合的 seed 单独报告，不把失败轨迹速度用于先验拟合或命中率分母。

## 输出与复现

- `任务/seed_XXX/base_config.json`：配置及执行代码指纹。
- `任务/seed_XXX/grid_config.json`：实测峰值、5°网格及 PRE/POST 掩码。
- `任务/seed_XXX/trials/*.json`：每次任务结果、失败原因和完整后端摘要。
- `任务/seed_XXX/runtime/`：正式后端原始轨迹记录。
- `任务/seed_XXX/grid_points.json`：全部组合，失败指标为空。
- `任务/seed_XXX/summary.json`：最优、近最优集合及参考对比。
- `summary.json`：完成状态与全部 200 个 seed 摘要。
- `prior_descriptive.json`：分布统计。
- `prior_leave_one_seed_out.json`：先验留出对照。
- `report_zh.md`：全部完成后生成的最终结果与先验总结。

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  UV_CACHE_DIR=/tmp/franka_custom_grid_uv_cache uv run --no-sync python \
  benchmark_seed_pre_grid_prior.py --workers 10 --budget-seconds 86400 --analyze-on-complete
```

已完成的兼容结果直接复用；无需重新计算。代码或配置指纹不符时停止，避免混合不同执行条件。
