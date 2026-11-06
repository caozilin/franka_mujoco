# 单步 IPOPT 无近似优化与闭环验证

日期：2026-10-24。工作对象是包含用户原有未提交修改的当前工作区；优化前的两个生产文件及 SHA-256 保存在 `baseline/` 和 `baseline_manifest.json`。本次没有回退已有修改。

## 实现

生产修改仅涉及共享运动学查询和求解后的重复诊断计算：

1. `tasktol/control/task_space/kinematics.py`：把 optimizer 私有 scratch 上的完整 `mj_forward` 替换为 `mj_kinematics` 后接 `mj_comPos`，再计算 `mj_jacSite`。这是 MuJoCo 官方说明的最小 Jacobian 流程。[MuJoCo 3.10 官方说明](https://mujoco.readthedocs.io/en/3.10.0/APIreference/APIfunctions.html#mj-jac)
2. 同文件：每个 `RobotKinematics` 实例持有独立的两个 Jacobian 工作数组，避免每次查询重新分配；返回的 position、rotation、Jacobian 和 link points 仍独立于下一次查询。工具旋转偏置保持原语义。
3. `tasktol/control/ipopt/controller.py`：发布命令后只计算一次 conditioning metrics，复用该结果计算 penalty、activation 和 region。原来这四项查询各做一次 metrics，包含重复 SVD。

EMA release 的公式、权重（默认 10）、信号、解析梯度、位姿约束、可行性阈值、IPOPT 配置、命令历史和容差控制没有改动。没有实现近似缓存、热启动策略或 Block 优化。MuJoCo physics、碰撞检测、跟踪控制器与 evaluator 仍由原有正式后端执行。

## 数值测试

新增 `tests/test_kinematics_minimal_pipeline.py`，共 13 项用例：

- Panda、xArm7、UR5e × 两场景；每种组合覆盖上下关节边界、中点及 32 个随机点。
- position、rotation、完整工具 Jacobian、可选 manipulability 和 link points 与独立完整 `mj_forward` 参考逐元素相等。
- 连续查询不改写已经返回的状态；不同实例和 `IpoptIK.fork()` 不共享 scratch 工作数组。
- 非单位工具旋转偏置保持一致。
- EMA 权重 0、1、10、100，使用非零 nominal-action EMA 和非零本周期额外旋转释放：完整 forward 与新流程的损失、分项和解析梯度逐元素相等；解析梯度另与中心有限差分核对。
- 发布 conditioning 诊断只调用一次 metrics，诊断值与原公式一致。

扩展运行控制器、容差状态、EMA/奇异值、名义计划、UI 入口、统一后端、物理执行等 20 个测试文件：**263 passed，11 failed，87.32 秒**。

11 个失败全部来自 `tests/test_preset_tasks.py` 直接使用 `MjModel.from_xml_path(SCENE_PATH)` 加载整场景，错误为 `home` keyframe qpos 长度 9、模型要求 647；发生在控制器执行前。使用本次修改前的生产源码快照复跑该文件，同样 **11 failed，2 passed**。该问题与本次优化无关；训练闭环采用项目正式单场景加载器，能够正常执行。未修改这些旧测试或场景资源。另新增 benchmark 输出路径和失败/截断保留的回归测试 **3 passed**，因此本次不同测试用例合计 **266 passed、11 个基线同样失败**。`compileall` 与修改文件的 whitespace 检查通过。

## 闭环协议

入口：`benchmark_ipopt_single_step_speed.py`。该脚本只编排已有 `_run_condition` 并增加观察器，所有控制间隔、插值、夹爪、1 kHz physics 和接触/成功判定调用同一个 `PresetSimulationBackend`；没有额外 rollout/physics loop。

对照实现：从 `baseline/` 动态加载优化前的 `RobotKinematics.__init__/evaluate` 和 `IpoptIK.solve`，校验源码 SHA-256 后，在隔离进程上下文中替换这三个方法。其余模块，包括任务规划、目标函数、容差和正式执行后端均共用。baseline 包含用户在本次工作前已有的修改。

主矩阵：25 个注册训练任务，seed 0，每项任务比较 strict 和 dataset-oracle 30° tolerance；每项条件都运行 baseline 与 optimized。容差只在任务声明允许的轴上启用，Grasp/Release 的严格语义遵循现有 runtime。保持默认 Δq²＋EMA release、EMA weight=10，horizon=1，不开 Block。环境随机化关闭，但 seed 仍用于项目现有的对象变体和任务规划路由。

两种预算：

- `matched_iterations`：20 次最大迭代，CPU 时间上限设为 1e6 秒，隔离计算流程等价性，避免墙钟/调度差影响提前截断。
- `production`：默认 20 次迭代、`max_cpu_time=0.095` 秒，检验实际预算下的闭环行为。额外对正式后端每个 physics step 后的 qpos、qvel、qacc、act、ctrl、qfrc_applied 和 simulation time 累积 SHA-256；比较完整物理状态序列，而非只看最终成功率。

两个版本按任务交替先后顺序顺序执行，不并发竞争 CPU。线程环境固定为 1。记录整个 `IpoptIK.solve` wall time，包含准备、IPOPT、校验和诊断；区别于旧 `diagnostics.elapsed_ms` 仅计 `problem.solve`。另记录 EMA 标量函数的耗时，此细粒度计时不包含姿态坐标或 Jacobian 的共享计算，且含 Python profiler 的部分开销。

沿用现有 `_run_condition` 的 `terminate_on_evaluation=False`，保留首次 evaluator 失败后的诊断帧；失败判定仍保留。正式 physics backend 遇到 evaluator abort 时会提前结束当前 interval，故失败轨迹的实际 physics step 数少于控制帧数乘 100。本文的 physics step 数来自实际调用计数，不把失败后的诊断帧当作正常完成的物理区间或任务成功。

硬件/软件见 `environment.json`：Ryzen 5 9600X、MuJoCo 3.10.0、cyipopt 1.7.0、原生 IPOPT 3.11.9。所有命令经现有 uv 环境运行，未改依赖。Snap 入口受限时使用 `/snap/astral-uv/current/bin/uv --cache-dir /tmp/tasktol-uv-cache run --locked --no-sync`。

## 固定迭代预算结果

| 条件 | 配对数 | baseline / optimized 成功数 | 数值完全一致配对 | 控制器 p50 ms（旧→新） | p95 ms（旧→新） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 25 | 25 / 25 | 25 | 4.148 → 3.603 | 7.153 → 5.877 |
| 30° tolerance | 25 | 21 / 21 | 25 | 4.940 → 4.249 | 8.813 → 8.124 |

每个版本共 **9727 个控制周期**。50/50 配对的关节命令、实际关节位置/速度、实际末端位置/旋转、名义目标、动作、cost、迭代数、发布标记、约束残差、EMA 信号和释放量均逐元素相等；阶段/子任务序列、solver statuses、五种采样频率的指标及完整 task evaluation 也一致。

p50 分别降低约 13.1% 和 14.0%。这次完整 EMA 闭环比先前局部求解微测量更能代表默认配置；不能把 FK 查询本体的倍数当作整个控制器或整个任务的提速倍数。个别最大 wall-time 样本受系统调度影响，新实现也存在大于旧实现的离群点；这里没有宣称硬实时最坏时延保证。

EMA 标量函数的累计耗时占控制器时间：旧实现约 **0.89%**，新实现约 **1.02%**（仅 tolerance 条件）；186 个发布帧有正的 EMA 分项成本，新旧完全相等。由此可以说标量损失计算成本小，不能据此说 EMA 对最优解/轨迹的作用小。Strict 下没有 EMA 调用。

## 容差本身的影响

在该主矩阵中，strict 为 25/25 成功，30° tolerance 为 21/25。新旧版本出现相同的四个失败：

| 任务 ID | 容差开启后的终止记录 |
| --- | --- |
| `geometry_region_cylinder_lying` | robot_table_collision |
| `adjust_rectangular_bottle` | robot_table_collision |
| `apple_then_banana_to_tray` | robot_table_collision |
| `stack_yellow_red_purple` | optimizer_failure |

这属于此处的容差配置实验结果，不能归因于本次加速；不应用“优化前后都成功”筛选掉这些样本。部分碰撞很浅，但仍保留原 evaluator 的失败判定，没有调阈值。每任务的 strict→tolerance 命令差、拒绝帧和指标保存在 `summary.json` 的 `tolerance_effect` 中。

## 实际预算与 UI frame 补充

实际 95 ms CPU 预算下，主矩阵的另 50 组配对全部完成，同样逐帧数值完全一致，严格/容差成功数仍分别为 25/25 与 21/25。每个版本运行 9727 个控制周期、958647 个实际 1 kHz physics step；50/50 组完整物理状态序列的 SHA-256 相同，五种采样频率的轨迹指标和 evaluator 结果也相同。

优化后 95 ms 与固定迭代预算的全部 50 条轨迹也相等，说明本矩阵没有因 CPU 截断而改变命令。在其他达到 CPU 上限的困难案例上，更快计算可能允许更多迭代；本次结果是上述任务和参数范围内的实测等价性。

| 条件 | 控制器 p50 ms（旧→新） | p95 ms（旧→新） | p50 耗时降低 |
| --- | ---: | ---: | ---: |
| Strict | 3.543 → 3.042 | 4.869 → 4.175 | 14.1% |
| 30° tolerance | 4.651 → 3.984 | 7.012 → 6.063 | 14.3% |

主矩阵使用已有 benchmark 默认的 `stage_endpoint` frame。另使用 UI 默认的 `realtime_nominal` frame 对两个瓶子调整、擦白板、锅/梨多子任务做 seeds 0、1、2 的补充配对，保证不同 frame 配置和初始变体也得到验证。

| 实时 nominal frame 条件 | 配对数 | baseline / optimized 成功数 | 精确轨迹 / 物理摘要一致配对 | p50 ms（旧→新） |
| --- | ---: | ---: | ---: | ---: |
| Strict | 12 | 10 / 10 | 12 / 12 | 3.634 → 3.137 |
| 30° tolerance | 12 | 9 / 9 | 12 / 12 | 4.582 → 3.996 |

补充矩阵每个版本 5938 个控制周期、588775 个实际 physics step。包括原本失败的 seed，24/24 配对的命令、测量、状态、迭代数、约束残差、所有采样频率指标及 task evaluation 均完全一致。UI frame 的 tolerance 条件有 507 个帧具有正 EMA 成本，新旧相等；EMA 标量函数累计耗时比例约为 0.98% 和 1.10%。

全部实现对照合计 **124 对、248 次 rollout、每版本 25392 个控制周期**；有 physics digest 的 74 对覆盖 **每版本 1547422 个实际 physics step**。所有 124 对保持精确数值轨迹一致，74 对保持完整物理状态序列摘要一致。这里的“一致/通过”是实现回归结论，不表示每个任务/seed 都达到了任务成功条件；原有失败样本完整保留。

UI 补充中，seed 1 的锅/梨任务 strict 失败而 tolerance 成功；另一些任务 tolerance 仍失败。因此容差既可能改善也可能损害任务表现，不能从单个 seed 的成功率直接推断通用效果。

## EMA 权重消融：计算便宜不等于轨迹作用小

在新实现、UI 默认实时 nominal frame、95 ms 预算、30° tolerance 下，另运行两个瓶子任务 seeds 0、1 的 EMA weight=0，与前述完全相同配置的 weight=10 比较。只改实验参数，生产默认仍为 10。

| 任务 / seed | 首次碰撞前最大关节命令差 rad | 首次碰撞前最大实际末端 SO(3) 姿态差 deg | weight 0 / 10 成功 |
| --- | ---: | ---: | --- |
| 圆柱瓶 / 0 | 0.00166 | 0.0818 | True / True |
| 圆柱瓶 / 1 | 0.00147 | 0.0673 | True / True |
| 矩形瓶 / 0 | 0.22031 | 17.8580 | False / False |
| 矩形瓶 / 1 | 0.03493 | 2.8168 | False / False |

矩形瓶的失败在两个权重下都为原 evaluator 记录的 robot_table_collision，未过滤失败轨迹，也未放松判定。表中只比较两个权重都尚未碰撞的共同前缀：矩形瓶 seed 0 为前 141 帧，seed 1 为前 134 帧。对齐相同控制帧比较实际姿态，通过旋转矩阵相对旋转的 SO(3) log 范数计算角度，而非直接比较 rotation-vector 分量。完整轨迹的最大末端位置差为约 3～59 µm。

四个样本中成功判定没有变化，但轨迹差异跨度很大。因此本次支持“EMA 标量损失的计算开销约 1%”，不支持“EMA 的控制作用普遍可以忽略”。完整消融指标见 `ema_weight_ablation.json`；四次额外 weight=0 rollout 不属于 124 对实现回归统计。

## 复现与产物

在仓库根目录，设置项目原生库路径及单线程环境后：

```bash
export LD_LIBRARY_PATH="$PWD/.runtime/ipopt/usr/lib:$PWD/.runtime/ipopt/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

uv run --locked python benchmark_ipopt_single_step_speed.py --seeds 0
uv run --locked python benchmark_ipopt_single_step_speed.py --seeds 0 --budget production --physics-digest
uv run --locked python benchmark_ipopt_single_step_speed.py --summarize-only

uv run --locked python benchmark_ipopt_single_step_speed.py \
  --budget production --physics-digest --frame-mode realtime_nominal \
  --task-id adjust_cylindrical_bottle --task-id adjust_rectangular_bottle \
  --task-id wipe_whiteboard --task-id round_handle_pot_pear_sequence \
  --seeds 0 1 2 --output experiment_records/2026-10-24_ipopt_single_step_optimization/ui_realtime

uv run --locked python benchmark_ipopt_single_step_speed.py \
  --budget production --frame-mode realtime_nominal --ema-weight 0 \
  --condition release_30deg --variant optimized \
  --task-id adjust_cylindrical_bottle --task-id adjust_rectangular_bottle \
  --seeds 0 1 --output experiment_records/2026-10-24_ipopt_single_step_optimization/ema_zero

uv run --locked python experiment_records/2026-10-24_ipopt_single_step_optimization/verify_results.py
```

每个 case 保存 `result.json` 和压缩逐帧 `trace.npz`；每个配对保存 `comparison.json`。汇总为 `rollouts/summary.json` 和 `ui_realtime/summary.json`。`verify_results.py` 从原始结果重新计算 124 对一致性断言、74 对 physics digest 检查、源码哈希和 EMA 消融指标，输出 `verification.json` 与 `ema_weight_ablation.json`。`baseline_manifest.json` 固定修改前源码，预算目录的 `manifest.json` 记录本次生产源码哈希与实验参数。已完成结果可恢复，未完成的 backend 输出会保留并使用新的 attempt 目录。切换 EMA 权重或 frame 时必须使用新的 `--output`，避免混用实验数据。
