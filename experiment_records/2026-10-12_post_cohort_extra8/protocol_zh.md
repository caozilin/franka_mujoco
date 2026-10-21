# 当前300例POST统一标注：初始点之外最多8次

输入为 `analysis_results/tolerance_cohort_25hard_5improvable_20261012/cohort.json`。
十任务每任务25个全30°失败或速度退化实例，以及5个全30°成功、优于全0但有更优两阶段容差盒证据的实例。保留原组别，不重新筛选seed。

固定PRE六维全0，仅搜索POST。Panda、全域随机化、当前名义分支选型、实时名义坐标系、纯运动学统一后端、完整轨迹最小桌面净空至少5mm。优化目标为完整轨迹平均关节L2速度rad/s，越低越好。

先以POST30°探测六维累计峰值，上取整到5°倍数、硬封顶30°；初始设计为全0、最大盒、逐维最大其余0、逐维0其余最大，稳定去重。初始点之后最多8次普通Spearmint CEI。网格耗尽提前结束；不使用见证点、连续无改善或CEI阈值早停。探测不占初始或自适应查询预算。

沿用作者模型与先验，burnin100、MCMC10；成功初始点确定的归一化冻结，不合格点速度不进入普通目标GP。master_seed=20261012，每例稳定派生随机种子；每次查询持久化模型、RNG和原始trial，代码与输入SHA256冻结，支持相同命令恢复。

十路进程并行，数值库单线程。复用 `benchmark_difficult_post_cbo.py` 调度、`search_stage` 搜索以及现有 `run_trial` 正式后端，不新增仿真循环。旧筛选和见证实验保持原样，本轮新目录独立保存。

输出 `analysis_results/tolerance_cohort_post_extra8_20261012/`：manifest、summary、progress、completion以及逐例POST探测／初始域／搜索检查点／原始trial／post_selection。`post_labels.json` 保存统一300例的最终POST盒、速度、组别、查询计数及原始证据路径和摘要，供后续固定POST搜索PRE使用。标签为预算内最好合格观测值，不是全局真值声明。

运行：

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl /snap/astral-uv/current/bin/uv run python benchmark_difficult_post_cbo.py --cohort analysis_results/tolerance_cohort_25hard_5improvable_20261012/cohort.json --output analysis_results/tolerance_cohort_post_extra8_20261012 --additional-budget 8 --workers 10
```
