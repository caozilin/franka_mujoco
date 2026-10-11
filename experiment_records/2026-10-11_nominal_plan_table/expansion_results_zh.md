# 名义Rz候选打表批量扩展

记录日期：2026-10-12。扩展前所有现有代码、实验文档和已跟踪数据已提交为 `1bcca44`。

## 实现与范围

18个训练任务默认启用离散候选筛选，旋钮排除。候选仅改变任务已有的等价抓取／放置方向。任务定义、抓取几何和成功判定继续使用现有模块；冷筛选、完整运动学回放和物理验证均调用正式入口 `run_counterfactual_trial`。

| task_id | seed 0的候选数 | 选中的编号 |
| --- | ---: | --- |
| `adjust_cylindrical_bottle` | 4 | `grasp0_place1` |
| `adjust_rectangular_bottle` | 4 | `grasp0_place0` |
| `apple_then_banana_to_tray` | 香蕉阶段4 | `subtask1_grasp0_place1` |
| `box_to_narrow_box` | 4 | `grasp1_place0` |
| `close_handle_pot_lid` | 2 | `grasp0_place0` |
| `cylinder_to_narrow_box` | 4 | `grasp1_place0` |
| `geometry_plate_box_lying` | 2 | `grasp1_place0` |
| `geometry_plate_box_lying_stable` | 2 | `grasp1_place0` |
| `geometry_plate_box_upright` | 4 | `grasp1_place0` |
| `geometry_plate_box_upright_stable` | 4 | `grasp1_place0` |
| `geometry_plate_cylinder_lying` | 2 | `grasp1_place0` |
| `geometry_plate_cylinder_lying_stable` | 2 | `grasp1_place0` |
| `geometry_region_box_lying` | 4 | `grasp1_place0` |
| `geometry_region_box_upright` | 16 | `grasp1_place3` |
| `geometry_region_cylinder_lying` | 4 | `grasp1_place0` |
| `round_handle_pot_pear_sequence` | 梨子阶段2 | `subtask1_grasp1_place0` |
| `stack_yellow_red_purple` | 每次抓放16 | `subtask0_grasp2_place0`、`subtask1_grasp3_place2` |
| `wipe_whiteboard` | 4 | `grasp0_place0` |

长任务在实时子任务边界单独选择并缓存，分别使用带 `subtask_index` 的稳定编号。苹果、开关圆形锅盖等没有新增选择的阶段保持原逻辑。正式离线执行补齐了与UI相同的后续子任务接续；已存储的完整轨迹replay不再追加新规划阶段。

## 排名与缓存

沿用原v5评分：通过名义运动学筛选后，最小化 `log(max(J, 1e-12)) + 0.10674311180193222 × (θ/180°)^1.5`。J为绝对累计关节L2运动量，θ为本子任务起始到抓取、抓取到放置的两段相对旋转之和。系数沿用此前躺下圆柱→白区100 seed的标定值，本轮未重新拟合。

默认每隔2帧筛选，阶段／夹爪切换邻帧和首尾保留；选中后正式回放仍逐帧。实际接触和自碰撞失败，5mm仅用于容差标注资格记录，不作为名义方案失败条件。CPU规划不可行或未完整求解的候选排除，累计量和评分记null。

磁盘仅保存获选编号与候选观测摘要，不保存轨迹。编号按任务、机械臂、seed和域随机化开关复用；目标轨迹根据当前状态重新生成。UI冷筛选及长任务后续阶段准备均在后台进行，暂停控制／物理计时并继续界面轮询和渲染。扶瓶原任务内的逐帧验证改为正式后端调用。

## 实际验证

统一配置：Panda，seed 0，域随机化开启，PRE／POST零容差，仅速度损失，完整回放逐帧求解。

| 验证 | 样本数 | 结果 |
| --- | ---: | --- |
| 18任务完整纯运动学回放 | 18 | 18/18完成且运动学判定成功 |
| 三个长任务完整物理仿真 | 3 | 3/3任务成功 |
| 相同实验目录恢复，workers由10改为1 | 18 | 已完成结果全部复用，无重复回放 |

三个长任务物理执行帧数：苹果→香蕉311，黄红紫堆叠339，开盖→梨入锅→关盖463。本轮是集成小批量验证，尚未运行每任务100 seed，也未对18任务全部开展物理成功率统计。

数据均保存于仓库下：

- `analysis_results/nominal_candidate_expansion_smoke_final_20261011/manifest.json`：配置、后端摘要与实验脚本摘要。
- `analysis_results/nominal_candidate_expansion_smoke_final_20261011/summary.json`：18任务结果汇总及选择表地址。
- `analysis_results/nominal_candidate_expansion_smoke_final_20261011/<task_id>/seed_00000.json`：完整逐帧FK结果。
- `analysis_results/nominal_candidate_expansion_physics_smoke_20261011/results.json`：三个长任务完整物理结果。

上述正式后端源码摘要为 `c0bb35a8c0acf57a030dc5e6979b207c30d36294ad465d8892477dbeec2a3c93`。首次集成烟测保留于 `analysis_results/nominal_candidate_expansion_smoke_20261011/`，当前最终验证以 `smoke_final` 为准。实验输出目录受仓库忽略规则管理，记录文件保留在本地。

## 回归与已知问题

相关测试合计225项通过：候选缓存／后台准备／统一后端／动态子任务／指标及UI默认项118项，扶瓶／纸面放置／窄盒／水果／堆叠70项，擦白板／锅盖37项。语法检查 `compileall tasktol tests benchmark_nominal_candidate_expansion.py` 与 `git diff --check` 通过。涉及图像资源的测试使用 `MUJOCO_GL=egl`。

白板 seed 25的UI速度倍率测试两项参数化用例仍未通过：无容差与开容差均在1倍运行后得到 `failed: task_failed`，因此尚未进入5倍对比。测试预热真实候选表以隔离零等待假面板与后台进程启动的时序影响，保留原任务成功断言。新旧策略生成的该实例名义参考逐帧一致；这项核对不能确定物理任务失败原因。

诊断记录：

- `analysis_results/nominal_candidate_expansion_ui_diag_20261011/test_displayed_ui_1x_and_5x_ex0/ui_1.json`：无容差UI执行。
- `analysis_results/nominal_candidate_expansion_ui_diag_20261011/test_displayed_ui_1x_and_5x_ex1/ui_1.json`：开容差UI执行。
- `analysis_results/nominal_candidate_expansion_physics_smoke_20261011/whiteboard25_reference_comparison.json`：经物理沉降初始化后，新旧参考摘要均为 `237cbbc6479f831338ee5c8a5a974b831241b8424b8e6f84c20c7f4ff3bedf74`。

## 批量运行与恢复

`benchmark_nominal_candidate_expansion.py` 默认18任务各seed 0、Panda、全开域随机化、10进程。每个task／seed独立原子保存JSON并校验内容摘要，未完成候选表逐候选恢复。相同配置可调整并行数后继续；后端源码或实验配置变化需要新的输出目录。

```bash
uv run python benchmark_nominal_candidate_expansion.py \
  --seed-count 100 --workers 10 \
  --output analysis_results/nominal_expansion_first100_dr
```

可通过 `--tasks`、`--seeds`、`--robot` 和 `--no-domain-randomization` 缩小范围或更改初始化条件；旋钮不在可选任务列表中。
