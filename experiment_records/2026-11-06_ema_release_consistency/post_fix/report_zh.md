# 统一动作与释放损失坐标系后的回归结果

日期：2026-11-06。

## 修改

- 共享 `advance_reference_pose` 先推进名义姿态，再冻结本步容差系，最后采样动作并更新 EMA。旧的动作推进前采样逻辑已删除，没有旧采样行为的兼容开关。
- 基准环境将自己的容差系模式传入相同的动作推进函数；UI 手动、预设和回放入口均传入当前模式。固定阶段坐标系的比较配置也使用同一采样顺序。
- UI 固定阶段系的描述符更新移到动作采样之前。多步预测每个节点调用共享动作推进函数，不再在 EMA 更新后另换坐标系；预测不推进真实 EMA 历史。
- LIBERO 原生适配器先用共享函数推进名义姿态，完成其原有退化朝向保护，冻结坐标系后调用同一个 `update_intent`；求解保持该冻结坐标系。
- carry 公式、严格轴投影、EMA 时间常数、死区、归一化和硬约束语义保持原定义。
- Counterfactual 缓存版本由 84 升为 85，防止复用旧采样行为产生的轨迹；没有删除用户数据或缓存目录。
- 删除回归测试对两个已不存在旧脚本的引用，继续检查四个正式执行入口。更新 README 和架构文档中的采样顺序及阶段参考公式。

## 测试

核心测试集合 122 项全部通过，完整输出见 pytest.log。包含此前失败的实时容差系采样检查，并增加 UI 动作入口和每个多步预测节点的采样对齐、预测历史隔离检查。

扩展测试集合 152 项通过、3 项跳过、1 项失败：

- 覆盖策略容差、数据采集、OpenPI 容差接入、边界 governor、SO(3) 预处理、零容差参考、名义规划缓存以及 UI 播放。
- 3 项 LIBERO 原生物理测试因当前 MuJoCo 环境不是其固定的 3.2.3 版本而跳过。
- 唯一失败是旧的 CSV 一致性测试读取用户工作区中已删除的 `datasets/v1_tolerance_summary_v2.csv` 时 FileNotFoundError。该 CSV 的删除在修改前已存在，未恢复或改写它。

两组合计：274 通过、3 跳过、1 项资源缺失失败。语法检查 `uv run python -m compileall -q tasktol tests` 和修改文件的 `git diff --check` 通过。

## 正式物理回放

使用与修复前相同的审计脚本、任务、seed=0、环境、容差 mask、20 次迭代预算和 UI 共用的 `PresetSimulationBackend`，仅运行修复后的生产实现。没有复制旧执行逻辑或新增物理循环。

| 任务 | EMA 权重 | 帧数 | 任务结果 | 优化器拒绝帧 | 最大容差轴 EMA 对齐误差 |
|---|---:|---:|---|---:|---:|
| 长方体瓶 | 0 | 166 | robot_table_collision | 0 | 0 |
| 长方体瓶 | 10 | 166 | robot_table_collision | 0 | 0 |
| 圆柱瓶 | 0 | 190 | success | 0 | 0 |
| 圆柱瓶 | 10 | 190 | success | 0 | 0 |

四次回放共 712 帧，在所有三轴及允许释放轴上，实际 EMA 与“按该帧损失坐标系采样，再执行同一 EMA”的对照误差均为 0。修复前圆柱瓶允许释放轴最大误差为 0.0463612。合成测试的初始倾斜 30、60、80、89 度也全部对齐。

圆柱瓶 EMA=10 的平均关节速度从修复前 0.202317615 变为 0.202224902 rad/s，成功状态保持；这个小样本不用于推断总体性能。长方体瓶两种权重的桌面碰撞结果与修复前相同。

四组已发布命令的严格旋转残差均低于 5e-10 rad，发布约束违反量均为 0。这里统计优化命令，不把物理跟踪误差混入约束残差。

## 记录与复现

manifest.json 保存修复后生产源码与锁文件的哈希；summary.json、synthetic_frame_samples.json、rollout.log 和 raw/ 保存本次证据。上级目录保留修复前的历史证据。

在仓库根目录重跑物理审计：

```bash
PYTHONPATH=. UV_CACHE_DIR=/tmp/tasktol-rotation-audit-uv uv run --offline --no-sync python \
  experiment_records/2026-11-06_ema_release_consistency/run_audit.py \
  --output experiment_records/2026-11-06_ema_release_consistency/post_fix
```
