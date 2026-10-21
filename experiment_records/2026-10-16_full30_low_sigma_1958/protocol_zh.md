# 全开30°、纯运动学：完整轨迹最低σmin筛选

日期：2026-10-16。

## 用户要求与排名口径

筛出50条全开30°下σmin最差的任务—seed实例。用户明确选择：**完整求解即可，净空失败也纳入并标注**。

因此主榜仅接收完整运动学可行轨迹，不要求桌面间距≥5mm；桌面接触或穿透也保留，并明确标注。规划失败、优化失败、自碰撞终止及任何不完整轨迹均不进入主榜。失败前缀σmin单独存为prefix_diagnostic，不当作完整轨迹指标。

σmin定义：在正式后端每个10Hz优化采样状态，对完整原始6×7几何雅可比求最小奇异值，再取全PRE、抓取过渡及POST轨迹中的最小值。不使用均值、任务降维雅可比、归一化条件数或其他机器人度量。

## 有限候选池

沿用前面讨论的10个单子任务训练任务；不是25个任务的总体扫描，也不是只检查入选的60或300例。

候选池为以下历史任务—seed集合去重后的并集：

1. `analysis_results/difficult_seed_screen_current_plan_20261012/*/seed_*/pair.json`。
2. `analysis_results/difficult_seed_screen_domain_randomized_kinematic_20261010_table_bounded_v59/*/seed_*/pair.json`。
3. `analysis_results/tolerance_cohort_25hard_5improvable_20261012/cohort.json`中所有cases。

| 任务 | seed范围（含两端） | 数量 |
| --- | --- | ---: |
| 扶圆柱瓶 | 0–56 | 57 |
| 扶长方体瓶 | 0–69 | 70 |
| 圆柱→窄盒 | 0–200 | 201 |
| 球→tray | 0–117 | 118 |
| 躺下圆柱→tray | 0–48 | 49 |
| 躺下圆柱→tray（保持不倾倒） | 0–48 | 49 |
| 躺下长方体→白区 | 0–291 | 292 |
| 竖直长方体→白区 | 0–213 | 214 |
| 躺下圆柱→白区 | 0–46 | 47 |
| 竖直圆柱→白区 | 0–860 | 861 |
| 合计 | | 1958 |

候选池任务样本数不均衡，来自先前停止于收集足够困难实例的历史筛选。本实验回答“这个固定历史池里哪50条最低”，不估计均匀随机任务中的发生率，不声称是所有摆放的全局最差。

## 实际执行

旧全开记录没有σmin，所以在独立输出目录对1958个实例全部重新执行。不把当前测量填入旧记录、不混用不同时期后端结果。

- Panda，域随机化概率1，环境seed=任务seed，与当前共享后端的初始化及名义4选1逻辑一致。
- PRE与POST所有任务声明可释放轴的正反方向上限均为30°，其他方向为0°。不按实测释放峰值裁剪，不进行BO搜索。
- 仅速度损失：`delta_q_squared_only`，loss weights `[1,0,0]`，额外加速度权重0；不增加σmin或释放量惩罚。
- IPOPT最多20次迭代，纯FK模式，完整逐帧10Hz求解，sampling_stride=1。
- `kinematic_continue_after_table_contact=True`：继续记录桌面接触后的FK轨迹，桌面距离不提前终止。其余正式求解与自碰撞判定保持不变。
- 所有评估复用 `benchmark_custom_layout_pre_grid.run_trial → run_counterfactual_trial`，不新增rollout/physics loop，不调用动态任务交互。
- 最多10个进程并行，单进程数值库线程数1；不关机。

完整轨迹净空分三类：≥5mm、0–5mm且未接触、≤0mm接触或穿透。这里的“完整运动学求解”不是物理抓取/放置成功，也不是安全可执行标签。

按全程σmin升序排名；相同值按task_id和seed升序稳定排序。同一个整数seed在不同任务中表示不同实例，可以分别入榜。

## 输出与复现

- 脚本：`benchmark_full30_low_sigma.py`。
- 正式目录：`analysis_results/full30_low_sigma_1958_20261016/`。
- `manifest.json`：固定候选池、源文件哈希、代码指纹和执行口径。
- `cases/<task>/seed_XXXXX/trials/baseline_30.json`：原始正式后端结果。
- 每例`sigma_summary.json`：完整指标、实际释放统计、净空标签、名义分支信息及原始结果哈希。
- `summary.json`：全体结果、完成/失败分类、当前最低50条及运行时长。
- `top50.json`：最终50条及manifest哈希。运行中该文件complete=false；必须在全体完成后才能称为本池最差50条。
- `completion.json`：全体完成证据及结果哈希。

运行命令：

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run python benchmark_full30_low_sigma.py --workers 10
```

同一配置重跑会读取已有原始trial缓存。后端代码指纹变化会拒绝继续，需单独建立新实验目录，不覆盖已有结果。

先完成了3例独立pilot核查执行参数，再开始全池运行；pilot不是主榜数据来源。相关排名逻辑与正式σmin统计测试共11项通过，新脚本和新增测试语法检查通过。未修改现有后端、任务逻辑或优化目标。
