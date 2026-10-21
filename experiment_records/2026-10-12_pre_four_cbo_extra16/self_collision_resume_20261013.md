# 2026-10-13：自碰撞失败分类与断点续跑修复

原批次完成299例／1196组，在竖直圆柱→白区seed 272的最大PRE初始盒处停止。正式纯运动学后端正确报告`robot_self_collision`：147／183帧，自碰撞发生于link1与link5，轨迹不完整。旧`solver_outcome`只识别优化器失败和桌面截断，未覆盖该结果类型。它不是5mm桌面净空违规，不能作为完整失败速度样本。

修复只新增有明确后端证据的自碰撞分支：`trajectory_complete=False`、`optimizer_feasible=True`、`kinematic_feasible_without_table=False`，且`motion_failure_reasons`包含自碰撞。将K记为False，来源为`explicit_robot_self_collision`。这里K表示不考虑桌面验收时能否完成可行运动学轨迹，不仅是终止前若干帧IPOPT是否有逆解。其速度和全轨迹净空保持缺失；A／B仅接收失败标签，T0／T1接收负K标签，四组均不使用前缀速度或前缀净空。其他未知失败仍报错，不放宽任何后端碰撞判定。

核、先验、GP拟合、归一化、RNG、初始化、预算、固定POST与后端均不变。旧299例从未接收该失败类型，新增分支不会改变已保存的数据或采样顺序。

## 审计式续跑

显式`--resume-self-collision-fix`仅允许已知旧脚本版本升级这两个文件，其余代码／后端、输入、预算、协议摘要和环境必须完全匹配。原`manifest.json`、旧checkpoint配置与已完成299例的checkpoint／selection／case_audit保持不变；补充`resume_self_collision_fix.json`记录原清单摘要、旧／新代码摘要、修复说明摘要和完成文件摘要。后续任何变更或旧结果损坏都会拒绝恢复。

已完成例只重新审计，不改写；272从第一个已保存观测续跑，所有组用同样的修复后oracle。续跑新增checkpoint及结果记录补丁摘要。原`runtime_error.json`保留，成功后另写`runtime_error_resolution.json`。汇总、标签、最终审计和完成证书均引用补丁摘要，并检查旧完成文件仍逐字节一致。不覆盖已有实验历史，不宣称旧代码生成了新结果。

默认不开机后关机；关机仍必须显式加`--shutdown-on-success`且300例／1200组全部完成并通过审计。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run python benchmark_cohort_pre_cbo_ablation.py \
  --workers 10 --additional-budget 16 --resume-self-collision-fix
```

原始30°探测已在PRE完成之后的POST帧自碰撞，所以保持原记录的PRE峰值域：正Y与正Z各20°，25个网格点，4个唯一初始化＋16个自适应点。不重新规划、不更改搜索域，不使用后续未查询数据。
