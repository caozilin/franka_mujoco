# IPOPT 速度优化调研与项目实测

日期：2026-10-24。审查对象是当前工作区（含用户已有修改），Git 基线为 `5297b3f3ba97579b8256bd524c86af9e9242c2ec`。核心文件内容的 SHA-256 保存在 `measurements.json`。此次只新增调研文件，未修改生产控制器、执行后端或依赖。

## 结论

最先值得做的是精简共享 FK 流程；对 IPOPT 自身，Block 的结构稀疏性和 primal-dual warm start 更值得投入。当前实现已经有解析位姿约束 Jacobian、混合解析目标梯度、约束缓存和 L-BFGS，不能把这些算成尚未实施的优化。显式设置 `mu_strategy=adaptive` 也没有新增收益：当前原生 IPOPT 在 `limited-memory` 模式下已经自动选择 adaptive。

## 1. 实现审查

| 位置 | 当前行为 | 优化意义 |
| --- | --- | --- |
| `tasktol/control/task_space/kinematics.py:36` | 每次 `evaluate` 都调用完整 `mj_forward`，随后只读取位姿、几何 Jacobian、可选可操作度与 link points | 两类优化器共享的基础开销，收益不能归为 IPOPT 独有 |
| `tasktol/control/ipopt/controller.py:519`、`:689` | 解析构造约束值与 Jacobian；按精确 q 字节缓存 | 已避免同一约束的重复 FK；目标状态缓存仍独立 |
| `tasktol/control/task_space/objective.py:395`、`:764` | 目标维护单点状态缓存；位姿、运动历史等使用解析梯度 | 应共享状态或跳过无需求计算，而非重新实现一阶导数 |
| 同文件 `:938` | σmin 非零导数时，对每个关节取正负样本，7 DOF 每次多 14 次 FK/SVD | σmin 配置下有明显乘法放大；默认停用的 conditioning 不能算默认瓶颈 |
| `tasktol/control/ipopt/adapter.py:232` | 每次新建 `cyipopt.Problem`；调用 `solve(seed)`，不传乘子 | 已有 primal seed，尚无跨周期 dual warm start；对象复用与乘子复用需分别测量 |
| 同文件 `:84`、`:140` | 不提供 `jacobianstructure`，把整个约束 Jacobian 展平 | 单步 6/7 DOF 问题规模小；Block 会把大量结构零当成非零传给 IPOPT |
| 同文件 `:242` | 使用 `hessian_approximation=limited-memory` | 已经免去显式二阶导数；它不等于任意小问题上的最快配置 |
| 同文件 `:261` | `elapsed_ms` 只覆盖 `problem.solve` | 不含 NLP 准备、构建 Problem、设置选项、末次校验和控制器诊断 |
| `tasktol/control/ipopt/controller.py:938` | 先算 conditioning metrics，再由 penalty/activation/region 各自重新计算 metrics | 同一个最终 Jacobian 的 SVD 可复用；属于求解外诊断开销 |
| `tasktol/control/block_sqp/controller.py:110`、`block_sqp/objective.py:233` | 决策相关 stage anchor 仍使用关节有限差分 | 存在跨 knot 导数优化机会，不能宣称整个 Block 已全解析 |

仅需当前位姿和 Jacobian 时，MuJoCo 官方明确要求的最小顺序是：

```python
mujoco.mj_kinematics(model, scratch)
mujoco.mj_comPos(model, scratch)
mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, site_id)
```

`mj_kinematics` 更新位姿；`mj_comPos` 更新 Jacobian 所依赖的坐标量。只替换为 `mj_kinematics` 不完整。`mj_fwdPosition` 仍包含更多位置阶段工作；q 已改变时也不能通过跳过位置阶段的 `mj_forwardSkip` 复用旧结果。精简仅应作用于 FK scratch 查询；正式 physics、接触、碰撞判定和 evaluator 仍按各自依赖更新。[MuJoCo Jacobian 官方说明](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-jac)

## 2. 实测方法与范围

- CPU：AMD Ryzen 5 9600X；Python 3.12.3、MuJoCo 3.10.0、NumPy 2.5.1、cyipopt 1.7.0。
- 实际原生库为项目 `.runtime/ipopt` 中的 IPOPT **3.11.9 + MUMPS**，不是 cyipopt 的版本号。运行时 banner 已核对；给该库设置 `max_wall_time` 会报“不支持此选项”。
- `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。当前 `uv` 经 Snap 启动时报 `cap_dac_override` 权限错误，因此实际使用仓库已有 `.venv/bin/python`，未安装或更改包。
- FK：Panda、xArm7、UR5e，两场景，各 256 个固定随机关节样本。比较 position、rotation、Jacobian、link points、manipulability；这些量的最大绝对差均为 0。计时关闭可选 manipulability/link points，每种流程测 5 批，表中为每批均摊耗时的中位数。
- 求解：直接调用现有 `IpoptIK.solve` / `BlockSQPIK.solve_epoch`，没有新增 rollout 或 physics loop。Panda 的固定可达目标，单步 12 个目标、Block 6 条 H=8 目标序列，各重复 3 遍；每个配置先热身，随后交错轮换配置顺序。
- 单步均为严格 6D 位姿约束；Block 使用固定参考、无跨阶段 anchor。目标为 home 附近关节扰动生成的可达位姿。`max_iter=30`，CPU 上限 10 秒以避免因提速改变截断结果。σmin 消融权重 0.1。
- 本次没有测完整任务成功率、接触阶段、动态物理闭环、实际 release-state/EMA 激活轨迹或奇异位形困难集。下表是局部求解耗时，不代表整段任务提速比例。

## 3. 共享运动学流程的收益

| 场景 | 机器人 | 完整流程 µs | 最小流程 µs | 查询加速 |
| --- | --- | ---: | ---: | ---: |
| Blocks | Panda | 36.63 | 10.64 | 3.44× |
| Blocks | xArm7 | 26.57 | 13.25 | 2.01× |
| Blocks | UR5e | 34.02 | 14.73 | 2.31× |
| Geometry Plate - Upright Box | Panda | 81.71 | 9.97 | 8.19× |
| Geometry Plate - Upright Box | xArm7 | 93.06 | 13.17 | 7.07× |
| Geometry Plate - Upright Box | UR5e | 73.89 | 9.38 | 7.88× |

生产 `evaluate` 的单次调用还包含数组构建等 Python 开销，故这里不是 C 函数本体时间。复杂场景的完整 forward 开销更大；最小流程能减少场景相关的额外计算。机器负载与频率未锁定，微秒级绝对值应视为本次测量结果。

| 场景 / 控制问题 | 当前总调用 p50 ms | 最小 FK p50 ms | 总调用加速 |
| --- | ---: | ---: | ---: |
| Blocks / 单步 Δq² | 5.76 | 4.82 | 1.20× |
| Blocks / 单步 Δq² + σmin | 10.66 | 7.83 | 1.36× |
| Blocks / Block H=8 | 75.90 | 62.86 | 1.21× |
| Geometry / 单步 Δq² | 6.43 | 4.90 | 1.31× |
| Geometry / 单步 Δq² + σmin | 18.67 | 8.64 | 2.16× |
| Geometry / Block H=8 | 111.77 | 67.61 | 1.65× |

上述 full→minimal 的发布关节值差为 **0**，逐样本迭代数相同，所有求解均通过现有可行性检查。其中 Block 有达到迭代上限但通过可行性检查的结果；“可行”不等于“已收敛最优”。单步均为 4 次迭代。

当前 `reported_solve_ms` 明显低于整个控制器调用时间。最小 FK 后，简单单步的 p50 差约 1.3 ms，σmin 配置约 1.9～2.1 ms；差值包括准备、校验、最优性计算与诊断，不能全部归为 Problem 构建。

## 4. IPOPT 特有、或与其接口直接相关的优化

### 4.1 Block 稀疏 Jacobian：已有正向证据

cyipopt 1.7.0 在未提供 `jacobianstructure` 时，默认假设 m×n 全部非零；当前项目正是这种接口。固定参考的严格位姿 Block 有 n=7H、m=6H，Jacobian 仅有每 knot 的 6×7 局部块。稠密申报为 42H² 项，结构申报上限为 42H 项；H=8 时是 2688 对 336。[cyipopt 1.7.0 源码与接口契约](https://github.com/mechmotum/cyipopt/blob/v1.7.0/cyipopt/cython/ipopt_wrapper.pyx)

在相同最小 FK 基础上，仅对这类 probe 声明固定结构、抽取已有 dense Jacobian 的对应元素：

| 场景 / horizon | 最小 FK、dense p50 ms | 最小 FK、sparse p50 ms | 额外加速 |
| --- | ---: | ---: | ---: |
| Blocks | 62.86 | 50.47 | 1.25× |
| Geometry | 67.61 | 54.69 | 1.24× |
| Geometry / H=32 | 584.92 | 162.01 | 3.61× |

每场景 sparse 均 18/18 可行，最大关节结果差约 2.24e-6 rad，数值轨迹没有要求逐位相同。该 probe 内部仍构造 dense 数组，尚未优化装配和缓冲分配，说明仅申报结构就有价值。

另外增加 H=32 对照：n=224、m=192，结构申报从 43008 项降为 1344 项；完整 FK+dense 的 p50 为 765.37 ms，最小 FK+dense 为 584.92 ms，最小 FK+sparse 为 162.01 ms。后两者发布关节的最大差为 8.73e-13 rad，均 18/18 可行，也都运行到 30 次迭代上限。这里证明的是相同迭代预算下减少求解成本，没有证明收敛至同等最优性的最终求解时间。H=32 原始结果保存在 `block32.json`。

生产实现必须按任务语义建立结构：带 stage anchor 的旋转约束还依赖 anchor 关节，运动历史项让 Hessian 有邻近 knot 耦合。不能按一次 Jacobian 的数值零值推断结构，也不能只保留对角块；mask、任务数、horizon 和 anchor 拓扑改变时要重建。H=8 的结果不能直接外推成长轨迹倍率。

### 4.2 Primal-dual warm start：优先实验，尚未量化收益

当前单步使用上次接受命令作 primal seed，Block 可外推旧 plan；已有这种热启动。Adapter 读取最终乘子计算 optimality，但没有把乘子返回并用于下一次求解。cyipopt 已支持 `solve(x, lagrange=..., zl=..., zu=...)`。[同版本接口源码](https://github.com/mechmotum/cyipopt/blob/v1.7.0/cyipopt/cython/ipopt_wrapper.pyx)

建议复用最近一次可接受解的 `mult_g`、`mult_x_L`、`mult_x_U`，配合 `warm_start_init_point=yes`，试验 push 参数 1e-6/1e-5/1e-4。只有变量、约束顺序、单位缩放和任务语义一致时才映射乘子；reset、任务切换、约束结构变化、失败候选要清空或回退。Block 移位时需要同时映射 knot 对应乘子。

官方指出，活动约束集稳定时热启动更可能减少迭代，活动集变化时可能变差。[IPOPT warm-start 与 Hessian 官方说明](https://coin-or.github.io/Ipopt/SPECIALS)

Problem 对象复用和 dual warm start 是两件事。前者主要减少 Python/C 对象与选项设置；不能把复用对象等同于保留 L-BFGS 历史或数值 KKT 分解。当前接口没有暴露这些跨求解复用契约。`warm_start_same_structure` 也不应在每次重建的问题上直接打开。

### 4.3 目标/约束共享精确状态缓存：减少调用成立，总耗时未稳定获益

probe 增加单次求解内、按 `(q bytes, manipulability flag, link-points flag)` 的精确缓存，普通单步实际 FK 从 11 降到 6 次；σmin 从 109 降到 76 次；H=8 平均从约 595 降到 290 次。但 Geometry H=8 p50 从 67.61 增到 72.13 ms，Blocks 则从 62.86 降到 58.06 ms。

因此先做简单的共享当前 iterate 状态、按需求计算、复用工作数组；是否需要多点字典缓存应由实测决定。缓存应限定在求解上下文内，模型、非机械臂 qpos、工具变换或其它输入改变时必须失效。不要用近似 q key 或跨 iterate 冻结 Jacobian 替代精确计算。

### 4.4 σmin 与 stage anchor 的导数

当前 σmin 每次梯度最多多 14 个运动学样本。可研究解析 Jacobian 导数或可编译 AD；当最小奇异值为简单奇异值时，链式导数为：

`dσmin/dq_j = u_min.T @ (dJ_normalized/dq_j) @ v_min`。

这要求保持项目现有速度归一化 `Dx^-1 J Dq`，并处理奇异值重合时的不可微性。不能通过永久缓存旧的最弱方向来宣称等价提速。跨 stage anchor 的有限差分也可由旋转链式导数替代。两者都应先做梯度一致性检查，再在同一正式执行链上比较可行率与轨迹指标。

### 4.5 二阶信息、缩放、线性求解器

- 当前 L-BFGS 已开启。对小型单步 NLP，精确 Lagrangian Hessian 可能减少迭代；对 Block，稀疏二阶导数更有潜力。但必须提供目标与所有非线性约束的二阶项，不能把 Δq² 的 `2I` 当完整 Hessian。先确认减少的迭代能抵消导数成本。[IPOPT Hessian 官方说明](https://coin-or.github.io/Ipopt/SPECIALS)
- 可试显式变量/约束缩放、L-BFGS history 和初始化参数；项目混有 m、rad 和归一化 release 边界。缩放不能改变独立可行性检查的物理单位阈值。
- MUMPS→MA57/PARDISO/SPRAL 属于后续对照，先测 KKT 分解占比。单步变量很少，换大规模稀疏线性求解器的收益未必超过固定开销；可用性取决于当前原生库编译选项，HSL 还涉及许可。[IPOPT 安装与可用线性求解器](https://coin-or.github.io/Ipopt/INSTALL.html)
- `max_cpu_time` 是 CPU 预算，并非严格 wall-clock deadline；当前 3.11.9 不支持新文档中的 `max_wall_time`。版本升级应独立做行为回归，不能直接承诺提速。[当前版本选项文档](https://coin-or.github.io/Ipopt/OPTIONS.html)

## 5. 文献如何对应到本项目

| 文献 | 核心方法与本项目判断 |
| --- | --- |
| Wächter & Biegler, *On the Implementation of an Interior-Point Filter Line-Search Algorithm for Large-Scale Nonlinear Programming*, Mathematical Programming 2006 | 分解求导、KKT 求解、线搜索与 restoration 的成本；适合指导 profiling，不能只按迭代次数判断速度。[原始预印本](https://optimization-online.org/wp-content/uploads/2004/03/836.pdf) |
| Nocedal, Wächter & Waltz, *Adaptive Barrier Update Strategies for Nonlinear Interior Methods*, SIOPT 2009 | 自适应 barrier 是有效的通用研究方向；本项目已因 limited-memory 隐式启用，重复添加该选项不形成新优化。[作者稿](https://users.iems.northwestern.edu/~nocedal/PDFfiles/adaptive.pdf) |
| Pirnay, López-Negrete & Biegler, *Optimal Sensitivity Based on IPOPT*, MPC 2012 | sIPOPT 复用已分解 KKT 系统构建参数敏感度和近似新解。对相邻控制目标可研究 sensitivity predictor，但当前 cyipopt Adapter 没有现成开启开关；先实现 dual warm start 更直接。[原始预印本](https://optimization-online.org/wp-content/uploads/2011/04/3008.pdf) |
| Andersson et al., *CasADi: a software framework for nonlinear optimization and optimal control*, MPC 2019 | 稀疏 AD 和生成 C 代码可降低回调/导数成本。直接把 Python MuJoCo 调用包进符号框架不会自动获得解析导数；需要可微运动学或显式导数接口，并核对现有坐标和工具语义。[作者存档](https://cdn.syscop.de/publications/Andersson2019.pdf) |
| Vanroye et al., *FATROP: A Fast Constrained Optimal Control Problem Solver for Robot Trajectory Optimization and Control*, IROS 2023 | 用支持阶段等式约束的广义 Riccati 递推利用 OCP 结构。对长 Block 值得参考；优先修好现有 IPOPT 稀疏接口，再判断是否需要改求解器。当前跨阶段 anchor 还会增加非局部依赖。[论文](https://arxiv.org/abs/2303.16746) |
| Diehl, Bock & Schlöder, *A Real-Time Iteration Scheme for Nonlinear Optimization in Optimal Feedback Control*, SICON 2005 | 相邻时刻延续 Newton/SQP 更新是一条算法路线，有对应假设与误差分析；不能把每次重建 IPOPT、设 max_iter=1 当作这套方法。若研究，应在唯一正式后端内部实现与验证。[论文与摘要](https://epubs.siam.org/doi/10.1137/S0363012902400713) |
| Pacaud & Shin, *GPU-accelerated dynamic nonlinear optimization with ExaModels and MadNLP*, CDC 2024 | GPU AD、混合 KKT 算法面向大规模动态 NLP，并存在预处理成本。它不构成单个 7 DOF IK 上 GPU 会更快的证据；对本项目当前单步优先级低。[论文](https://arxiv.org/abs/2403.15913) |

一个核对源码后才确认的细节：IPOPT 文档表列 `mu_strategy` 的通用默认值是 monotone，但 **3.11.9 的 `IpAlgBuilder.cpp:714–722` 会在未显式设置 mu_strategy 且使用 LIMITED_MEMORY 时改用 adaptive**。probe 中显式 adaptive 与原设置的关节结果、迭代数完全相同，计时差应视为运行波动。[所用版本的官方源码](https://raw.githubusercontent.com/coin-or/Ipopt/releases/3.11.9/Ipopt/src/Algorithm/IpAlgBuilder.cpp)

## 6. 建议实施顺序

1. **共享 FK 最小流程 + 完整计时**：在 `RobotKinematics` 内统一优化，复用 Jacobian 工作缓冲；把 setup/solve/validation/diagnostics 与总 wall time 分开记录。首先合入语义不变、收益已有证据的部分。
2. **Block 稀疏 Jacobian**：按任务拓扑固定结构，包含 anchor 依赖；避免先构造大 dense 行。用长 horizon 验证内存、KKT 时间、可行性与最终目标值。
3. **Primal-dual warm start**：保留乘子及结构标识，处理重置和 knot 映射。在真实相邻周期上比较冷启动、仅 primal、primal+dual；当前研究只确认实现缺口，没有声称实测收益。
4. **条件启用昂贵导数优化**：σmin 或 stage anchor 实际激活时，再做解析/AD/编译。纯 Δq² 配置不应承担无用的 pose/metrics 计算。
5. **二阶信息、缩放、线性求解器与版本**：在分项 profile 指出瓶颈后分别消融，保留物理单位的可行性门槛。

后续正式验收应从现有 `PresetSimulationBackend` 进入同一 UI/离线执行链，涵盖严格/宽松旋转、release 边界、stage handoff、近奇异位形和碰撞场景；采集 wall p50/p95/p99、callback/FK 次数、KKT 时间、迭代和 restoration 次数、失败/拒绝率、位姿/边界残差及轨迹指标。相同可行率、约束阈值和任务条件下比较速度；不额外写 rollout loop。

## 7. 文件、复现与验证

- `probe.py`：精简 FK、单次求解精确缓存、显式 adaptive、严格固定参考 Block 稀疏接口的进程内对照。补丁只影响本进程，不修改生产文件。
- `measurements.json`：原始样本、p50/p95/max、迭代数、可行性、FK 次数、结果差和源码哈希。
- `block32.json`：另外运行 H=32 的同类 Block 对照，结果见该文件。

推荐在根目录复现：

```bash
LD_LIBRARY_PATH="$PWD/.runtime/ipopt/usr/lib:$PWD/.runtime/ipopt/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --locked python experiment_records/2026-10-24_ipopt_speed_research/probe.py
```

本次因 Snap 启动限制，将 `uv run --locked python` 替换为 `.venv/bin/python` 完成。`probe.py` 自带逐状态数值一致性、full/minimal 关节结果一致性和真实 `data.qpos` 无副作用检查。

同一命令末尾添加 `--block32` 可复现额外的 H=32 对照。

在仅对优化器 FK 模块启用最小流程的进程内运行现有测试：`test_ipopt_adapter.py`、`test_single_sqp_delta_q.py`、`test_block_sqp.py`、`test_velocity_normalized_sigma.py`、`test_sigma_min_soft_losses.py`、`test_realtime_block_runtime.py`，**76 passed（6.51 秒）**；未打实验补丁的原实现同组测试为 **76 passed（5.78 秒）**。另完成 `tasktol`、`tests` 和研究脚本的 compileall，并核对生产源码哈希未变。该验证没有运行 GUI 或完整任务 physics rollout。
