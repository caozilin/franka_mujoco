# 执行记录

2026-10-25 启动正式实验：3 个训练长任务，每任务 seed 0–9，10 个 worker，域随机化概率 1。初始化之外每子任务额外搜索 32 次。原始数据及搜索断点位于 `analysis_results/long_task_reannotation_30_dsp32_20261025/`；不自动关机。

```bash
UV_CACHE_DIR=/tmp/franka_joint_pre_post_uv_cache uv run --no-sync python benchmark_long_task_reannotation.py --seeds 10 --workers 10 --extra 32
```

原命令恢复已有查询，检查代码哈希、配置、场景状态与查询来源，拒绝变更配置后的混合恢复。汇总可使用：

```bash
uv run --no-sync python benchmark_long_task_reannotation.py --output analysis_results/long_task_reannotation_30_dsp32_20261025 --analyze-only
```

2026-10-25 根据用户要求将调度并行度从 10 降为 6：停止原实验进程组后，用同一输出目录和 `--workers 6` 从逐查询断点恢复，未改变预算、算法种子、源代码或已保存结果。原启动日志为 `run.log`，恢复日志为 `run_workers6.log`；manifest 中的 workers=10 保留为首轮启动记录，实际后续调度以本记录和恢复命令为准。

## 预检

另存 `analysis_results/long_task_reannotation_pilot_20261025/` 的三个 seed 0 流程预检仅运行结构化初始化，不用于正式 32 次预算结论。三任务均完成两轮，得到 4 个后续子任务配对。逐项核对两轮首段初始状态和名义帧完全相同。堆叠任务第二段实际进入姿态差约 22.82°，说明后继规划确实响应前段释放。

新增实验与动态规划、DSP、标签相关测试共 28 项通过，语法检查通过。另检查旧 `tests/test_ball_paper_long_task.py` 时有 7 项失败：其中提前规划完整两段的旧假设与现有边界动态规划策略冲突，另有旧场景布局数值断言已失配；这些测试与对应代码未在本实验中修改。

## 结果解释

主要观察从第二段开始的配对。分别报告：实际进入姿态变化、冻结名义路径变化、两轮所选上限变化、两轮速度最优点的四项运动学指标，以及旧上限直接用于新路径的成功与否和速度。各自零容差基线单列，避免把路径本身变化误解释为搜索改进。旧标签迁移探针在新搜索之外，若其速度优于新搜索结果，应记录为有限预算未找回，而不能解释成新路径的最优能力变差。

先验预期不写为结论；正式统计以所有 30 个原定 seed 的完成、未到达、无可行标签及配对结果为准。
