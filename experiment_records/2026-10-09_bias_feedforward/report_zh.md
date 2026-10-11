# 共享执行后端偏置前馈修复

正式 `PresetSimulationBackend.step_physics` 在每个物理步前，将机械臂 DOF 的 `qfrc_applied` 设为当前 `qfrc_bias`，补偿重力、科里奥利与离心偏置。关节目标、插值、外层跟踪器、夹爪与判定仍由原共享链执行。UI、数据采集、离线实验与反事实执行共用此处。场景初始化的无控制 settle 保持原语义。

使用 `benchmark_custom_layout_pre_grid.run_trial` 重新执行五例 PRE/POST 全零试验；没有诊断 monkeypatch 或额外 physics loop。环境随机化关闭，与原试验一致。新数据保存在 `analysis_results/bias_feedforward_20261009`，原结果保留。配置记录后端及试验入口哈希，`results.json` 汇总原始与新净空。

| seed | 修复前最小净空 mm | 修复后最小净空 mm |
|---|---:|---:|
| 2 | 3.611554 | 12.653223 |
| 8 | 3.239774 | 11.322511 |
| 34 | 4.533080 | 10.477443 |
| 38 | 3.304346 | 10.906079 |
| 43 | 4.775154 | 12.277169 |

五例全部完成、任务成功、无优化器拒绝，且通过 5mm 标注条件。修复后全程最小净空均发生在 PREGRASP。此结果覆盖这五例全零配置，不表示其他容差盒的旧指标可以沿用；后端改变后应重新评估对应轨迹。

复现：在仓库根目录运行 `PYTHONPATH=. uv run python experiment_records/2026-10-09_bias_feedforward/verify.py`。受限缓存环境可加 `UV_CACHE_DIR=/tmp/franka_uv_cache` 并使用 `uv run --no-sync` 复用现有锁定环境。

新增测试通过正式后端验证 Panda、xArm7、UR5e 静止保持的末端漂移小于 0.5mm、关节误差小于 0.1°，并验证前馈不会改写夹爪与物体 DOF 的外加力。

验证：103 项相关测试全部通过（共享后端、关节跟踪、多机器人、实时执行、纸区任务、benchmark 终止、任务判定、反事实运动学、圆形抓取接触、容差网格与角点）。语法检查与 `git diff --check` 通过。首次渲染相关测试因默认显示环境中止，改用 `MUJOCO_GL=egl` 后通过。
