# EMA 与阶段旋转释放一致性测试

这是修复前的历史审计记录。旧采样逻辑已删除；修复和回归结果见 [post_fix/report_zh.md](post_fix/report_zh.md)。

日期：2026-11-06。检查当前工作区实现，不改变 carry、EMA、控制器或物理执行行为。被审计生产源码和 uv.lock 的 SHA-256 见 manifest.json；物理回放后重新核对，全部一致。

## 结论

当前空间偏差 carry 与“当前容差轴可释放，其他轴严格跟踪”的约定相容。固定容差系下，继承已有释放不产生 EMA 释放损失，EMA 按轴幅值调节新增释放代价，严格轴由硬约束保证。本次没有证据要求把 carry 改成 `U @ previous_accepted`。

但实时容差系存在可复现的动作采样与释放损失坐标系不一致：`advance_reference_pose` 先在现有 `tolerance.frame` 中更新动作 EMA，然后推进名义姿态；`solve_stage_relative_target` 随后根据已推进名义姿态刷新实时容差系，损失使用新系，而动作 EMA 没有重新采样。

这不是 EMA 时间平滑产生的正常滞后：即使没有任何历史，仅第一次动作采样，也能出现差异。固定阶段容差系的同一个验收测试通过，实时模式失败。该发现不等同于空间 carry 公式错误。

## 单元测试与真实 IPOPT 检查

新增测试文件：`tests/test_ema_release_consistency.py`，共 48 项：47 通过、1 失败。

- 8 种容差 mask × EMA 权重 0、0.1、10：已有释放继承的损失为零。
- 8 种 mask：调用正式 `make_controller_objective`，新增释放代价等于 `lambda * sum(ema_i * release_i^2)`，严格轴不产生 EMA 释放项。
- X/Y/Z 三轴：持续动作权重单调上升，正反交替不会抵消幅值 EMA，停止后衰减，微小动作符合死区。
- 8 种 mask：容差系改变后，损失基准保留容差坐标、清零严格坐标，不重捕获阶段 handoff，不扩大请求边界。
- 固定阶段容差系与实时容差系的同轴采样验收：前者通过，后者失败。
- EMA=0、10：真实 IPOPT 先接受 Rx 15 度释放，再执行不交换的 Y 4.5 度名义增量；最终严格 Ry/Rz 误差满足求解精度。
- PRE→GRASP→POST：阶段 EMA 重置且边界参考姿态连续。

相关测试集合合计：116 通过、2 失败，完整输出见 pytest.log。

失败项：

1. 新增的 `test_runtime_samples_nominal_action_in_the_same_axes_as_release_loss[realtime_nominal]`：上述坐标系采样不一致。
2. 原有 `test_execution_paths_do_not_reanchor_to_absolute_planner_frames`：读取不存在的 `benchmark_optimized_trajectories.py` 时 FileNotFoundError。该测试文件未修改，不属于 EMA 数学或求解失败。

语法检查：`uv run python -m compileall -q tasktol tests` 通过。

## 定量复现

初始名义姿态绕 X 倾斜 80 度，原容差系为单位阵；下一步世界 Y 动作 4.5 度，dt=0.1 秒，初始 EMA 全零。

| 量 | 现有实现采样 | 使用本步释放损失的坐标系采样 |
|---|---|---|
| 动作 XYZ（度） | (0, 4.5, 0) | (-1.829405, 4.111359, 0) |
| 归一化 EMA 权重 | (0, 0.734151, 0) | (0.076967, 0.633828, 0) |

在初始倾斜 30、60、80、89 度下均复现，具体值见 synthetic_frame_samples.json。倾斜接近竖直时，重力对齐容差系的水平朝向变化会放大此差异；并不要求处于退化点。

这里的对照仅改变各帧动作采样所用的坐标系，保持现有 EMA 时间常数、幅值滤波、死区与归一化算法不变；不把 EMA 权重当作可直接旋转的三维向量。

## 正式物理后端小样本

两项注册任务、seed=0、环境随机化关闭、请求 PRE/POST 双边 30 度（沿用任务 mask）、实时容差系、单步 IPOPT、20 次迭代预算；仅改变 EMA 权重 0 与当前默认值 10。未启用视频渲染。

调用现有 `benchmark_geometry_metric_diagnostics._run_condition`，通过 `MuJoCoVLABenchmarkEnvironment` 和 UI 共用的 `PresetSimulationBackend` 执行真实物理、插值、夹爪和任务评价。审计脚本没有实现另一套 rollout/physics loop。轨迹 observer 只读。

| 任务 | PRE / POST mask | EMA | 帧数 | 任务结果 | 优化器拒绝帧 | 平均关节速度 rad/s |
|---|---|---:|---:|---|---:|---:|
| 长方体瓶 | 010 / 001 | 0 | 166 | robot_table_collision | 0 | 0.253883 |
| 长方体瓶 | 010 / 001 | 10 | 166 | robot_table_collision | 0 | 0.253593 |
| 圆柱瓶 | 110 / 001 | 0 | 190 | success | 0 | 0.202338 |
| 圆柱瓶 | 110 / 001 | 10 | 190 | success | 0 | 0.202318 |

四组已发布命令的最大严格旋转残差均低于 5e-10 rad，求解设置阈值为 1e-4 rad；最大发布约束违反量均为零。这里记录的是优化命令的约束残差，不是实际机械臂物理跟踪误差。

逐帧把动作按该帧损失坐标系采样，再执行相同 EMA 算法进行对照：

- 圆柱瓶：当前允许释放的轴上，EMA 权重最大绝对差为 0.0463612（权重范围 0～1），两种权重配置均观察到。
- 长方体瓶：本次轨迹允许释放轴上没有观察到权重差；其他轴有差异，但不能把严格轴上的 EMA 差异解释成该轴存在释放损失。

这是机制验证的小样本，不用于推断 EMA 提升成功率。长方体瓶在关闭和开启 EMA 时都触发桌面碰撞，不能据此把碰撞归因于 EMA。

## 复现

在仓库根目录：

```bash
UV_CACHE_DIR=/tmp/tasktol-rotation-audit-uv uv run --offline --no-sync pytest -q \
  tests/test_ema_release_consistency.py tests/test_rotation_carry_consistency.py \
  tests/test_rotation_release_state.py tests/test_rotational_tolerance.py \
  tests/test_realtime_block_runtime.py tests/test_single_sqp_delta_q.py \
  tests/test_preset_runtime_backend.py tests/test_reference_runtime.py

PYTHONPATH=. UV_CACHE_DIR=/tmp/tasktol-rotation-audit-uv uv run --offline --no-sync python \
  experiment_records/2026-11-06_ema_release_consistency/run_audit.py
```

第一条命令预期暴露上述两项失败，没有将失败标记成 xfail 或跳过。第二条会重新生成本目录的回放结果。

原始结果位于 raw/<task>/ema_<weight>/，包含 frames.json、frame_audit.json 和 result.json；summary.json 为四组摘要，rollout.log 为运行输出。
