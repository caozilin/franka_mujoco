# VLA 训练与 OpenPI 联调审查（2026-10-27）

当前 schema 8.0 数据、OpenPI joint13 训练变换和本项目的客户端协议一致。已补齐正式 benchmark 的阶段内 EMA 与 TSR 修正配置，修复 mix20 服务启动时无法指定归一化 asset ID 的问题。正式比较条件按用户要求限定为三组：`policy` 模型输出容差、`off` 无容差、`full30` 全旋转轴 mask 开启且各方向 30°。Grasp/Release 保持严格。

本次没有启动模型训练，也没有加载新的训练 checkpoint。短程 episode 使用确定性的协议测试策略，每个运行两个控制帧并按设计超时；它们验证通信、场景初始化、控制与记录接线。模型成功率需要训练后用真实策略完整 rollout 测量。

## 协议核对

| 项目 | 训练端与运行端约定 | 结果 |
|---|---|---|
| 状态 | EE XYZ（m）+ 连续基座旋转向量（rad）+ 两指位置均值（m），共 7 维 | 一致 |
| 图像 | front/wrist RGB；训练使用 224×224 letterbox，正式运行从原始 4:3 相机渲染后由模型预处理 | 一致 |
| 动作 | 7 维：基座平移增量 + 左乘旋转向量增量 + 夹爪符号 | 一致 |
| 容差 | 独立的 6 维非负弧度幅值，顺序 Rx−/Rx+/Ry−/Ry+/Rz−/Rz+ | 一致 |
| 容差坐标 | 当前名义姿态构造的重力对齐参考系；固定轴 XYZ，Rz @ Ry @ Rx | 一致 |
| 阶段 | Pre/Post 使用容差，Grasp/Release 严格；按 subtask_index/phase 赋标签 | 一致 |
| chunk | 模型 horizon=16；动作和容差逐行对齐；默认每 10 行重规划 | 一致 |
| 执行 | 10 Hz 外环、1 kHz 物理反馈；共享 IPOPT、插值、跟踪、夹爪和 evaluator | 已验证 |

训练端核对了 `FrankaMujocoInputs/Outputs`、`LeRobotFrankaMujocoDataConfig`、schema 8.0 读取器、LeRobot 转换和统计脚本。运行端核对了 bundled client、`BenchmarkRunner`、`MuJoCoVLABenchmarkEnvironment`、`solve_stage_relative_target`、`PresetSimulationBackend` 以及训练/边界 suite 的配置传递。没有新增物理执行循环。

## 已修复的接入问题

1. 正式 `benchmark_openpi.py` 原先不能启用已有 TSR 修正。现在默认 `--tolerance-correction ema`，可选择 `ema-tsr`。`--tolerance-ema-alpha` 默认 0.25；TSR 复用现有 `tsr_scalar`，输入为 EMA 后的容差。
2. 原先单帧零预测会立即关闭 ranged mask，绕过正在衰减的 EMA。现在 policy 模式按照过滤后的容差确定约束类型，Pre/Post 内平滑收缩；严格阶段仍立即使用严格约束。
3. 原先子任务切换先安装预测再清空过滤器，使新阶段第一个样本丢失。现在先完成接受姿态的 handoff/rebase，再安装新阶段预测。
4. 7+6 协议没有额外的阶段语义 mask。正式 TSR 路径采用阶段内已观察到的 tolerant axes 的并集，允许首次为零的轴随后获得正容差，并保留已释放轴在收缩到零时的恢复能力。阶段切换重置该历史。原 raw-box 实验保留 `limits_source="raw"`、`eligibility_mode="stage"`。
5. mix20 配置的 repo_id 在训练命令中指定，服务启动原先无法覆盖 checkpoint 归一化 asset ID。`openpi/scripts/serve_policy.py` 新增 `--policy.asset-id`，缺失时在加载权重前报出明确错误。
6. episode、task、suite JSON 记录 EMA 系数和 SO(3) 修正设置。原先只支持直接运行的 OpenPI 端到端测试也已加入 pytest 收集。
7. 正式入口移除旧 dataset oracle 条件，增加独立的 `full30`，不读取模型容差或数据集容差真值；与 policy 组共享实时名义参考。旧 oracle 仅保留给已有内部诊断环境。

TSR 默认采用 reject 模式，预算为 `sqrt(3) × 4.5° ≈ 7.794°`，在 Pre/Post 检查候选关节命令的 FK 旋转步长。无法证明/找到可用恢复结果时不发布该候选。几何 witness 与优化器最终命令分别检查；该预算不表示物理跟踪误差或整个轨迹的碰撞保证。已有算法仍保留 scalar path unresolved 的状态，不将其误报为语义集合一定不可行。

## 本地数据训练预检

数据集：`datasets/lerobot/caozilin/franka_nominal80_tolerance20`。

- schema：`tasktol_mujoco/8.0`；release 5.0；10 Hz。
- 全量数值扫描：2500 条轨迹、421,048 帧，其中 nominal 2000 条、tolerance 500 条，轨迹比例恰为 80%/20%。
- 每条轨迹的混合类型标签一致且为二值；全部容差为有限、非负的 6 维向量，最大值约 30°。
- 已全量计算 horizon=16 对应的归一化统计，并验证实际 mix20 配置可以加载 state=7、actions=13 的统计。
- 容差轨迹的七维动作 loss 权重为 4.0；六维容差 loss 权重仍为 0.5。

原本缺失的统计已写入 OpenPI：

```text
assets/pi05_franka_mujoco_joint13/caozilin/franka_nominal80_tolerance20/norm_stats.json
assets/pi05_franka_mujoco/caozilin/franka_nominal80_tolerance20/norm_stats.json
```

计算结果副本与全量数据预检摘要位于 `analysis_results/openpi_integration_20261027/norm_stats/` 和 `dataset_preflight.json`。

## 验证结果

| 验证 | 结果 |
|---|---|
| 本项目客户端、正式入口与三种 tolerance 模式的通信回归 | 51 passed |
| 控制、阶段重置、SO(3)/TSR、共享后端、workspace boundary 回归 | 255 passed，1 deselected |
| OpenPI 转换、策略变换、joint13、统计和服务启动回归 | 首轮 90 passed；新增 CLI 用例后服务启动 5 passed |
| OpenPI 新改动 lint | passed |
| tasktol/tests 等语法编译与两个仓库 diff whitespace 检查 | passed |
| 实际 OpenPI WebSocket handler → 正式训练 suite | 三组各 25/25 tasks，共 150 frames |
| 实际 OpenPI WebSocket handler → 正式边界 suite | 三组各 22/22 tasks，共 132 frames |

三组短程联调均使用 seed=19，horizon=16、replan_steps=2，使用 64×48 的测试相机渲染，总计 141 个 episode、282 帧、141 次推理请求。policy/full30 两组的 188 个帧启用 TSR scalar，off 组 94 帧保持严格。policy 的容差样本从 0.2 收缩到 0，EMA 后按预期为 0.2、0.15；full30 始终保持三轴全开、六方向各 30°，不受相同模型输出影响。282 个优化命令全部可发布，超预算发布为 0。零运动测试策略的最大受审计 FK 命令变化约为 3.07e−9 rad；该结果只说明接线正常，不代表实际 VLA 运动的预算通过率。

边界 suite 验证了注册的 22 个短任务；三个长任务按照现有定义排除在边界 suite 外。回归还覆盖 Panda、xArm7、UR5e 的边界布局与共享后端。

未运行的 CSV 对照用例依赖工作区已经删除的 `datasets/v1_tolerance_summary_v2.csv`，本次保留该删除。另修正了已有测试中的旧 prompt 标点断言，以及边界高度恰好相等时约 2e−16 的浮点比较误差。

三组完整短程输出：`analysis_results/openpi_three_modes_20261027/transport_smoke.json`、其 `smoke/**/suite.json`、`benchmark.json` 和 `rollout.json`。较早的单组结果保留在 `analysis_results/openpi_integration_20261027/`。复现脚本为本目录 `smoke_openpi_transport.py`；需要旁边的 OpenPI checkout、离屏 MuJoCo 显示后端及本地 socket 权限。

## 训练和正式评测

在 OpenPI 仓库启动已有训练配置：

```bash
bash examples/franka_mujoco/train_tasktol_mix20_4xloss_7gpu_9k.sh \
  --data.repo-id caozilin/franka_nominal80_tolerance20 \
  --data.lerobot-dataset-root /media/czl/sata/franka_my_code/franka_mujoco/datasets/lerobot/caozilin/franka_nominal80_tolerance20
```

训练后在 OpenPI 仓库启动对应 checkpoint：

```bash
uv run --no-sync scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config pi05_tasktol_mix20_4xloss_7gpu_9k \
  --policy.dir "$CKPT_DIR" \
  --policy.asset-id caozilin/franka_nominal80_tolerance20
```

然后在本仓库运行完整模型评测：

```bash
uv run python benchmark_openpi.py --all-training-tasks \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 --tolerance policy \
  --tolerance-correction ema-tsr

uv run python benchmark_openpi.py --all-workspace-boundary-tasks \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 --tolerance policy \
  --tolerance-correction ema-tsr
```

用相同 seed、episode 数、场景与策略 checkpoint，比较下面三组：

| 实验组 | 参数 |
|---|---|
| 模型输出容差 | `--tolerance policy --tolerance-correction ema-tsr` |
| 无容差 | `--tolerance off` |
| mask 全开 30° | `--tolerance full30 --tolerance-correction ema-tsr` |

EMA 为默认处理；若比较不启用 TSR 的版本，同时省略 policy/full30 两组的 correction 参数。

历史硬编码 v2 oracle 仅保留在内部诊断环境中；正式 CLI 不再提供 `--tolerance dataset`，第三组已由 `full30` 替代。
