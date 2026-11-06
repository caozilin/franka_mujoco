# 实时容差突变：carry 后单维 4.5° 限幅闭环验证

日期：2026-10-24。协议：coordinate governor v3。

138 条 MuJoCo 闭环轨迹均完成预定控制序列。修正方案在 **7,642 个接受的 Pre-grasp / Post-grasp 控制帧**中，单维额外变化最大为 **4.500000242°**，按 0.0001° 的数值余量统计，**超限0帧、求解拒绝0帧、阶段资格 mask 改变0次**。两类扶瓶任务各9条轨迹全部成功，连续阶段内名义姿态跨度达到 **92°–125°**。

真实任务三种方法均为35/36成功；锅盖／梨任务的 noise、seed=1 在三组均未通过最终任务判定。限幅效果和接触任务成功率分别统计。

## 1. 本次限制的量与执行流程

本次统计量为：**先推进当前帧名义动作，再 carry 上一帧已接受的空间释放；在同一个新的实时容差系里，比较候选目标与 carry 的完整三轴 XYZ 坐标，每维分别限制到4.5°。**

令 Rref 为已有阶段锚点机制产生的参考姿态，Racc 为上一帧已接受的优化目标：

```text
Dprev  = Racc_prev · Rref_prevᵀ
Rcarry = Dprev · Rref_current
F      = box_tolerance_frame(Rnominal_current)
c      = XYZ(Fᵀ · Rcarry · Rref_currentᵀ · F)
e      = XYZ(Fᵀ · Rcandidate · Rref_currentᵀ · F)
硬限幅：每个 i 都满足 |e[i] - c[i]| ≤ 4.5°
```

XYZ 使用项目既有固定轴约定，组合为 Rz·Ry·Rx。这里保留完整三轴，严格轴的串扰也纳入比较。

对可释放轴，最新模型要求为有符号区间 `[l,u]`，其中 `l≤0≤u`：

```text
l_corrected[i] = min(l[i], c[i] + 4.5°)
u_corrected[i] = max(u[i], c[i] - 4.5°)
```

优化器同时使用修正区间和硬限幅。只修正边界只能保证角度坐标区间存在交集；区间内仍可能选择变化过大的解，因此硬限幅直接进入共享 IPOPT 约束。

执行顺序如下：

1. 判定本帧语义阶段；进入新阶段时建立阶段参考并固定可释放轴资格。
2. 积分当前名义动作，构造本帧实时系 F。
3. 将上一帧已接受的空间释放 carry 到当前参考，在 F 中重算全部三轴 c。
4. 读取最新原始预测。可释放轴按上式修正；严格轴始终保持 `[0,0]`。
5. 共享优化器同时满足位置、关节、修正区间和三轴坐标步长约束。
6. 仅在求解可接受时发布并提交新的 release 状态；拒绝帧单列，不算限幅成功。
7. Grasp/Release 沿用原有严格阶段语义；实验 governor 在这两个阶段关闭。

宽边界只要仍覆盖 carry 附近可到达区间，就直接采用。正向30°突然要求0°时，只延后正向边界，反向边界保持0°。负向情况对称处理。

当前名义动作已进入 Rref_current 和实时系构造。预算作用于 carry 后新增的坐标变化；指令的完整 SO(3) 转角、关节转角和优化器内部迭代步长分别由其他机制决定。三轴同时各变化4.5°时，完整姿态转角可以超过4.5°。

## 2. 实验设置

- 空场景：10个示例×3种方法，共30条。使用现有 `Empty workspace` 模型，无桌面和任务物体，保留真实机器人、地面和物理步进。
- 真实任务：4任务×3扰动×3方法×3 seeds（0、1、2），共108条。
- 扰动：`collapse` 在各稳定阶段第12帧起要求0；`square` 以5帧为半周期在0与原宽边界间切换；`noise` 六个方向独立均匀缩放，且每9帧要求0。
- 每个稳定阶段前三帧保留任务原有正值边界，以建立固定的可释放轴资格；后续预测归零仍保留该资格。任务边界由声明 mask 生成，非零方向替换为30°。
- 三组：直接采用最新预测（α=1）；现有数值 EMA（α=0.25）；最新预测＋边界修正＋4.5°坐标硬限幅。修正组绕过容差幅值 EMA，直接追随最新要求。
- 前两组保留原执行流程已有的 contraction recovery envelope：部分非零边界收缩会暂时容纳旧释放。因此表中“直接预测”指输入不做幅值平滑，最终有效区间仍由原流程处理。
- 控制频率10Hz；IPOPT上限20次迭代、CPU预算95ms；目标配置 Δq² 权重1、EMA release 权重10、conditioning权重0；所有组一致。
- 真实任务使用注册的 preset 规划及动态子任务重规划，容差值通过 PolicyStep 注入。这些是合成预测误差实验，未调用真实 VLA 模型。
- 全部复用正式 `BenchmarkEnvironment.step → solve_stage_relative_target → PresetSimulationBackend` 执行链；没有新增 rollout 或 physics loop。

空场景初始状态通过改变名义参考、登记当前真实姿态为上一帧已接受的释放状态来构造，机器人保持真实 Home 初态，无物理瞬移。空场景评价执行帧数、约束和求解状态；任务成功率由既有任务 evaluator 给出。

## 3. 汇总结果

以下“变化”均指 `max_i |e[i]-c[i]|`，超限阈值为 `4.5°+0.0001°`。接受帧仅统计 governor 适用的稳定阶段；拒绝帧一列统计整个轨迹。空场景“完整”表示执行完预定帧数。

指标采自优化后关节命令的FK目标姿态。MuJoCo末端的实际跟踪和接触通过正式物理后端推进并参与任务判定；本表的4.5°预算约束优化器发布的目标。

| 场景 | 方法 | 执行完整 | 接受的稳定阶段帧 | 最大单维变化 | 超限帧 | 求解拒绝帧 | 任务成功 |
|---|---|---:|---:|---:|---:|---:|---:|
| 空场景 | 直接采用预测 | 10/10 | 337 | 30.0000000° | 7 | 0 | — |
| 空场景 | 数值 EMA（α=0.25） | 10/10 | 337 | 30.0000000° | 7 | 0 | — |
| 空场景 | 边界修正＋坐标硬限幅 | 10/10 | 337 | 4.5000000° | 0 | 0 | — |
| 任务 | 直接采用预测 | 36/36 | 7303 | 10.1252103° | 96 | 0 | 35/36 |
| 任务 | 数值 EMA（α=0.25） | 36/36 | 7302 | 10.1252103° | 104 | 1 | 35/36 |
| 任务 | 边界修正＋坐标硬限幅 | 36/36 | 7305 | 4.5000002° | 0 | 0 | 35/36 |

修正组共有9,226个可发布控制帧，其中7,642帧处于 governor 适用阶段。空场景47帧、真实任务95帧实际放宽了最新请求边界，其余帧沿用最新边界并保留步长硬约束。

EMA组有1帧求解拒绝，单独保留在原始轨迹中。数值 EMA 在预测变成0、约束类型切换时也可能立即归零，且自身没有4.5°硬约束，因此不能提供相同的单步保证。

## 4. 空场景示例

| 示例 | 初始释放 / 运动与预测扰动 | 直接预测最大变化 | 修正后最大变化 | 修正后严格轴 carry 峰值 |
|---|---|---:|---:|---:|
| `zero_z` | Rz=30°；立即要求0° | 30.0000° | 4.5000000° | 0.0000° |
| `tiny_z` | Rz=30°；要求0.001° | 0.0196° | 4.5000000° | 0.0000° |
| `wide_harmless` | Rz=5°；±30°与±10°切换 | 0.0000° | 0.0000025° | 0.0000° |
| `alternating_z` | Rz=30°；零容差与宽容差方波 | 29.9612° | 4.5000000° | 0.0000° |
| `noise_xyz` | 三轴旋转向量各15°；独立噪声并周期归零 | 17.0233° | 4.5000000° | 0.0000° |
| `zero_xyz` | 三轴旋转向量各15°；立即要求0° | 17.0828° | 4.5000000° | 0.0000° |
| `asymmetric_z` | Rz=30°；仅正向边界收缩到0° | 0.0196° | 4.5000000° | 0.0000° |
| `carry_nominal_45` | Rz=30°；每步名义yaw±4.5°且要求0° | 30.0000° | 4.5000000° | 0.0000° |
| `fixed_mask_frame_crosstalk` | Ry=-30°；yaw±4.5°，仅Ry可释放，容差方波 | 29.6696° | 4.5000000° | 2.6048° |
| `tilt_heading_noise` | Ry=-20°；名义Rx±0.75°与Rz±2.25°，容差噪声 | 19.5655° | 4.5000000° | 0.8245° |

`zero_z` 的逐帧记录如下，名义动作保持不变，最新请求始终为0°：

| 控制帧 | carry的Rz | 修正后正向边界 | 优化后Rz | 本帧变化 |
|---:|---:|---:|---:|---:|
| 0 | 30.0° | 25.5° | 25.5° | -4.5° |
| 1 | 25.5° | 21.0° | 21.0° | -4.5° |
| 2 | 21.0° | 16.5° | 16.5° | -4.5° |
| 3 | 16.5° | 12.0° | 12.0° | -4.5° |
| 4 | 12.0° | 7.5° | 7.5° | -4.5° |
| 5 | 7.5° | 3.0° | 3.0° | -4.5° |
| 6 | 3.0° | 0° | 0° | -3.0° |

`wide_harmless` 中容差在30°和10°间切换，但当前释放仅5°，没有一次额外放宽边界，优化目标最大单维变化约0.0000025°，符合“范围仍宽敞就直接采用”的要求。

`tiny_z` 和 `asymmetric_z` 中原流程的单步变化很小，但恢复到最新要求很慢：24帧结束后，直接预测组仍分别释放29.5566°和29.5499°；修正组分别约0°和-0.1227°，已经进入各自最新要求区间。因而需要同时检查单步变化和追随最新边界的进度，不能仅凭小步长认定策略有效。

`fixed_mask_frame_crosstalk` 仅允许Ry释放，实时系每步旋转4.5°。carry在严格轴上的污染最高2.6048°；优化结果将严格轴恢复为0，残差约10⁻⁷°，同时所有单维变化保持4.5°内。此处完整 SO(3) 命令步长最高6.4349°，体现了它与本实验单维预算的区别。

## 5. 真实任务与大幅姿态变化

“姿态跨度”取每条轨迹中，单个连续语义阶段内任意两帧名义姿态的最大 SO(3) 距离，再报告9条修正组轨迹的范围，避免把阶段切换的参考重设算作大幅旋转。

| 任务 | 阶段内名义姿态跨度 | 直接预测最大变化 | EMA 最大变化 | 修正后最大变化 | 修正后超限帧 | 修正后任务成功 |
|---|---:|---:|---:|---:|---:|---:|
| 扶圆柱瓶 | 92.49°–96.57° | 5.1991° | 5.2210° | 4.5000000° | 0 | 9/9 |
| 扶长方体瓶 | 92.77°–125.05° | 9.1136° | 9.1136° | 4.5000000° | 0 | 9/9 |
| 躺盒放置 | 67.42°–85.16° | 5.5403° | 6.9687° | 4.5000000° | 0 | 9/9 |
| 锅盖／梨组合任务 | 18.53°–67.10° | 10.1252° | 10.1252° | 4.5000002° | 0 | 8/9 |

扶圆柱瓶和扶长方体瓶各覆盖3种扰动×3 seeds，修正组均9/9成功。扶瓶过程中夹爪闭合方向与竖直轴的最小夹角分别为84.88°和68.66°；本批真实任务覆盖到的最小值为68.66°。

真实任务修正组严格轴 carry 污染峰值0.2404°以内，求解后严格轴残差最大约0.00000121°。所有阶段可释放轴资格与任务声明逐帧一致，数值归零未引起资格跳变。

锅盖／梨任务 noise、seed=1 在三组均失败：最终梨的径向误差分别为75.46、75.63、75.60mm，允许范围71mm；EMA和修正组另有子任务顺序判定失败。修正组该轨迹没有优化器拒绝或单维超限。完整评价保存于 `failures.json`。

## 6. 严格轴冲突与适用范围

新增共享求解器回归用例：上一帧仅Ry允许释放30°，下一帧名义yaw突变20°，在新实时系中产生大于4.5°的严格轴 carry 污染。要求该轴既严格为0、又只变化4.5°会发生几何冲突。实测求解拒绝，严格轴保持锁定，已接受参考不推进。

因此，这个 governor 保证的是**本次实验中可接受解的单维步长**。任意名义跳变、近竖直实时系退化、位置／关节不可达仍可能使约束交集为空。当前处理为拒绝不可行命令并保留已接受状态；若要求这些情况也持续推进，需要进一步治理名义动作或实时系变化。

本轮固定 mask 假设在每个稳定阶段内成立，跨阶段允许按任务语义重建。当前实现以阶段第一次确定的正值轴建立资格，实验用前三帧初始化；若阶段一开始所有预测都是0，需要上游提供独立 mask 才能保留后续可释放资格。实现通过 `maximum_release_coordinate_step_rad` 显式开启，默认关闭，当前支持单步求解。

## 7. 独立审核与代码验证

审核程序从保存的 FK 命令重算 e，从相邻已接受姿态重算 carry，并重建实时系和修正边界：

- 当前实时系与由本帧名义姿态重建的系差异：最大约10⁻¹³°。
- carry 运输公式复算误差：最大约1.46×10⁻¹³°。
- 修正边界公式复算误差：0。
- 接受解的区间残差：最大约1.21×10⁻⁶°。
- governor在严格Grasp/Release阶段意外启用：0帧。
- 每个真实任务输入的基准边界、子任务索引及阶段 mask 与该帧任务真值逐项核对通过。

相关验证结果：**165 passed，2 deselected**。覆盖解析雅可比有限差分、30°→0°、正负单边收缩、无害边界切换、严格轴冲突拒绝、资格归零后恢复、当前名义动作后carry、真实空场景闭环，以及既有阶段状态和后端回归。语法检查和 `git diff --check` 通过。

两项排除为已有资源问题：`hard_coded_ground_truth_matches_v2_csv_exactly` 的硬编码表与本地CSV不一致；`execution_paths_do_not_reanchor_to_absolute_planner_frames` 引用了缺失脚本 `benchmark_optimized_trajectories.py`。图形相关测试使用 `MUJOCO_GL=egl`。

## 8. 复现与数据

```bash
UV_CACHE_DIR=/tmp/franka_uv_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-sync python benchmark_tolerance_boundary_governor.py --workers 4 --seeds 3 \
  --output-dir analysis_results/coordinate_governor_closed_loop_20261024
UV_CACHE_DIR=/tmp/franka_uv_cache OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync python benchmark_tolerance_boundary_governor.py --audit-only \
  --output-dir analysis_results/coordinate_governor_closed_loop_20261024
```

已有完整episode会复用；从头复跑使用新的输出目录。完整逐帧数据在 `analysis_results/coordinate_governor_closed_loop_20261024`；目录按空场景／任务、扰动、方法、seed拆分。`audit.json` 为独立复算结果，`episodes.csv` 为逐轨迹统计。大体积逐帧数据保留本地，汇总CSV、失败详情及源码哈希随本报告保存。

- [逐轨迹统计](/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-10-24_coordinate_governor_closed_loop/episodes.csv)
- [汇总指标](/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-10-24_coordinate_governor_closed_loop/aggregate.json)
- [失败任务详情](/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-10-24_coordinate_governor_closed_loop/failures.json)
- [源码清单](/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-10-24_coordinate_governor_closed_loop/source_manifest.json)
- [独立审核结果](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/coordinate_governor_closed_loop_20261024/audit.json)
- [实验入口](/media/czl/sata/franka_my_code/franka_mujoco/benchmark_tolerance_boundary_governor.py)
- [边界修正实现](/media/czl/sata/franka_my_code/franka_mujoco/tasktol/tolerance/boundary_governor.py)
- [共享优化器约束](/media/czl/sata/franka_my_code/franka_mujoco/tasktol/control/ipopt/controller.py)
- [验证日志](/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-10-24_coordinate_governor_closed_loop/validation.txt)

2026-10-23的历史报告对应总SO(3)步长原型；本报告以carry后的当前实时系单维4.5°协议为准。
