# 第二轮单步 IPOPT：固定 EMA=10 的回调计算优化

**当前状态：已撤回这轮生产改动。** 整体 wall time 的回退尚未定位，不能以控制器局部提速作为采用依据。正式实现保留第一轮最小 MuJoCo Jacobian 流程和诊断复用，EMA=10；本轮候选只保留在快照和实验记录中。后续新增的候选验收与诊断逻辑已完整保留，撤回记录见 `withdrawal/restore_manifest.json`。下文数字是撤回前的历史实验结果，不代表当前生产代码已启用这些改动。

本轮基线是上一轮已经采用最小 MuJoCo Jacobian 流程、复用诊断 SVD 的实现。基线源码和 SHA-256 见 `baseline/`、`baseline_manifest.json`；本轮优化源码另保存于 `optimized/`。未回退用户原有工作区修改。

## 改动及依据

1. 同一次求解中，目标和约束复用 `TaskObjective` 已有的精确末次关节状态缓存。缓存键仍是完整 q 字节及是否请求 manipulability/link points，既不量化 q，也不复用邻近状态；每个新 NLP 都重新创建缓存。约束自身的逐 q 结果缓存保持原样。IPOPT 的 `new_x` 接口明确支持多个回调在同一 x 上共享中间计算；这里通过完整 q 比较实现同类复用。[IPOPT 官方接口说明](https://coin-or.github.io/Ipopt/INTERFACES.html)
2. 全部 Cartesian 目标为 FREE 且未开启其他运动学损失时，关节运动目标不查询 FK 或位姿 Jacobian；约束仍正常计算完整位姿和 Jacobian。开启 sigma/manipulability/自碰撞/conditioning 时仍提供所需状态。
3. 旧 incremental Groove 项有任一乘数为零时跳过求值及求导，保留零值诊断键。仍完整计算 EMA release 项及解析梯度。零权重的 velocity/jerk 径向项也不再构造中间向量。

EMA 系数固定为 **10**。目标函数公式、EMA 信号、硬约束、可行性阈值、IPOPT 设置、warm start、控制历史和物理执行链均保持原语义。没有 Block 或邻近点近似缓存。上述改动仍使用原来的单一正式后端。

`profile_v1.txt` / `.pstats` 用于定位重复计算，包含 planner 求解和首次导入；最终速度数据来自未启用 cProfile 的完整配对矩阵，预跑 `pilot/` 也不参与最终汇总。

## 数值与接口验证

`tests/test_ipopt_callback_optimization.py` 比较本轮源码与完整基线快照：Panda/xArm7/UR5e、纯关节目标、非零 EMA、启用旧 Groove、旧位姿/自碰撞/manipulability 和 sigma-min profile。覆盖随机及返回旧 q 的查询序列，成本、所有成本分项和梯度逐元素相等；EMA 解析梯度另与中心有限差分核对。

缓存测试覆盖约束先调用/目标先调用、原地改变 q、返回旧 q、下一周期新建 NLP。额外断言纯运动目标没有 FK 调用，以及旧 Groove 跳过时 EMA=10 的正成本仍保留。测试结果见 `validation.json` 和 JUnit XML。

## 闭环协议

`run_experiments.py` 只串行编排已有 `benchmark_ipopt_single_step_speed.py`，后者使用 `_run_condition` 和同一个 `PresetSimulationBackend`；没有复制 rollout/physics loop。baseline 用哈希校验后的类方法快照，包括被 solve 调用的私有 helper。适配后的 harness 也支持复跑第一轮基线：补充的旧 objective 快照与第一轮全部 manifest 已记录的 objective 哈希相同。

- 25 个注册训练任务，seed 0，strict / dataset-oracle 30° tolerance；保持既有的任务允许轴和 Grasp/Release 语义，环境随机化关闭。
- 两种预算：20 次迭代且 CPU 上限 1e6 秒；以及生产默认 20 次迭代、95 ms CPU 上限。
- UI 默认的 `realtime_nominal` frame：两个瓶子调整、擦白板、锅/梨多子任务，seeds 0/1/2，生产预算；主矩阵采用原 benchmark 的 `stage_endpoint` frame。
- 每组交替新旧运行顺序，线程数固定 1，不并发运行计时实验。计时覆盖整个 `IpoptIK.solve`，另保留完整任务 wall time。
- 比较命令、实际关节/末端、名义目标、动作、成本、迭代、可发布标记、约束残差、EMA、释放量、阶段、solver status、完整 task evaluation 和多频率轨迹指标。生产预算另比较每个实际 physics step 后完整状态序列的 SHA-256。
- 沿用既有 `terminate_on_evaluation=False` 诊断行为。失败与截断样本均保留；实际 physics step 由正式后端调用计数，不用控制帧数乘 100 估算。

结果由 `verify_results.py` 从原始 JSON/NPZ 重算，不只统计成功样本。硬件和依赖见 `environment.json`。执行使用现有 uv 锁定环境，未修改依赖。

## 完整结果

主矩阵、UI 补充和累计对照共 132 组，另有 4 组 wall-time 复测。**136/136 组正式配对逐帧数值相等**；每版本共 28,598 个控制周期。生产预算的 86 组完整物理状态摘要相同，每版本共 1,865,597 个实际 physics step。成功判定、阶段、状态和多频率指标均一致，新增成功率退化为 0。另一次带分段计时的诊断配对也保持数值和物理摘要相同，独立存于 `wall_phases/`，不混入正式速度汇总。

25 任务主矩阵另有 100 组跨预算轨迹对照（每个版本 50 组 production → matched-iterations），均逐元素相等，说明这些案例未因 CPU 截断而改变行为。严格模式成功数为 25/25，容差为 21/25；两版相同。原有四个容差失败任务仍是 `geometry_region_cylinder_lying`、`adjust_rectangular_bottle`、`apple_then_banana_to_tray`、`stack_yellow_red_purple`。UI 补充严格模式两版均为 10/12，容差均为 9/12。

扩展测试为 **283 passed / 0 failed，21 个相关文件，113.91 秒**；补充约束先调用、原地改变 q 等缓存覆盖后，专项测试 **20 passed / 0 failed，2.58 秒**。两次运行包含重复用例，详见 `validation.json`。语法、whitespace、基线/优化后快照哈希和原始数据校验均通过。

### 本轮：前轮优化版 → 当前版

| 矩阵 / 预算 | 条件 | 配对 | 控制器 p50 ms（前→后） | p95 ms（前→后） | p50 耗时降低 |
|---|---|---:|---:|---:|---:|
| 25 任务 / 固定 20 次上限 | 30° 容差 | 25 | 4.189 → 3.823 | 6.489 → 5.955 | 8.74% |
| 25 任务 / 固定 20 次上限 | 严格 | 25 | 3.374 → 3.114 | 4.558 → 4.179 | 7.72% |
| 25 任务 / 95 ms CPU | 30° 容差 | 25 | 4.061 → 3.670 | 6.425 → 5.835 | 9.62% |
| 25 任务 / 95 ms CPU | 严格 | 25 | 3.210 → 2.939 | 4.405 → 4.089 | 8.44% |
| UI 4 任务 × 3 seeds / 95 ms CPU | 30° 容差 | 12 | 4.053 → 3.708 | 6.501 → 5.944 | 8.51% |
| UI 4 任务 × 3 seeds / 95 ms CPU | 严格 | 12 | 3.191 → 2.975 | 4.207 → 3.949 | 6.78% |

主矩阵实际预算下，严格/容差的控制器 p50 本轮分别再降 **8.44% / 9.62%**。逐任务计时存在波动：严格模式 `adjust_rectangular_bottle:0` 的 p50 反而增加约 2.63%；其轨迹仍相等。没有筛掉这个样本，也没有宣称每个任务都更快。

### 两轮累计：最初实现 → 当前版

同一轮实验直接复跑最初源码基线，采用 UI 默认 realtime_nominal frame，四个代表任务、seed 0、95 ms CPU 预算、EMA=10。该结果属于四任务补充，不外推为全 25 任务的累计测量。

| 条件 | 配对 | 控制器 p50 ms（最初→当前） | p95 ms（最初→当前） | p50 耗时降低 |
|---|---:|---:|---:|---:|
| 30° 容差 | 4 | 4.729 → 3.788 | 7.366 → 6.034 | 19.89% |
| 严格 | 4 | 3.648 → 2.938 | 4.638 → 3.787 | 19.46% |

### 整个任务 wall time 与控制器速度

`episode_wall_s` 包含初始化、规划、全部正式物理执行、指标和轨迹记录。该口径的收益明显小于控制器自身，汇总保留全部失败样本和异常值：

| 矩阵 / 预算 | 严格：总 wall time 降低 | 容差：总 wall time 降低 |
|---|---:|---:|
| 25 任务 / 95 ms CPU | 2.05% | 1.58% |
| 25 任务 / 固定迭代上限 | 1.47% | 1.70% |
| UI 多 seed / 95 ms CPU | -8.12% | 0.46% |
| 累计四任务 / 95 ms CPU | 4.14% | 2.41% |

负值表示变慢。UI 严格组总 wall time **增加 8.12%**，即使控制器总计算量和 p50 下降。原始异常包括方瓶 seed 1 的 3.589 → 8.507 秒、锅/梨 seed 2 的 15.701 → 19.263 秒；对应的控制器累计耗时都下降，新增耗时发生在控制器之外。原始结果完整保留。

随后对这两个样本各复测两次，配置保持 EMA=10、strict、realtime_nominal、正式物理后端及相同 seed；不替换原始记录：

| 复测 | 任务 / seed | 整任务秒（前→后） | 控制器累计秒（前→后） |
|---|---|---:|---:|
| 1 | adjust_rectangular_bottle / 1 | 3.448 → 3.525 | 0.522 → 0.476 |
| 1 | round_handle_pot_pear_sequence / 2 | 15.149 → 15.381 | 1.501 → 1.420 |
| 2 | adjust_rectangular_bottle / 1 | 4.930 → 5.279 | 0.517 → 0.485 |
| 2 | round_handle_pot_pear_sequence / 2 | 15.124 → 18.772 | 1.493 → 1.396 |

锅/梨第二次复测仍增加约 **3.65 秒**。另做一次带粗粒度 wall/CPU 计时的同条件诊断：环境 step 总耗时 15.432 → 15.015 秒，reset 为 0.365 → 0.318 秒；该次反而变快。初始化、planner start、step、result、close 的计时与资源计数保存于 `wall_phase_diagnostics.json`。当前粒度无法定位数秒异常的具体原因；没有把异常统一归因于调度、I/O 或 GC。**本轮证据支持控制器组件提速与轨迹等价，尚不支持整个任务稳定提速。**

主矩阵整个离线任务实际仅改善约 **1.6%～2.1%**，端到端收益仍较小。后续若追求训练/批量执行吞吐，应先细分正式 backend step 内的物理、指标和数据处理成本。

### 结论范围与复现

本轮生产差异见 `production_changes.patch`，仅两个生产文件。上述等价性对应这组机器人、任务、种子、固定参数和关闭环境随机化的配置；其他触及 CPU 时间上限的轨迹可能因额外迭代而改变结果，应独立复核。

当前只审计保留的历史实验数据：

```bash
/snap/astral-uv/current/bin/uv --cache-dir /tmp/tasktol-uv-cache run --locked --no-sync python experiment_records/2026-10-24_ipopt_callback_optimization/verify_results.py
```

历史候选的执行脚本已加撤回标记校验，禁止用当前维护版重新标记为候选结果。完整候选源码和原始脚本保存在 `optimized/`，历史原始结果未删除或替换。

撤回后的维护版复测见 [撤回验证记录](withdrawal/results_zh.md)。
