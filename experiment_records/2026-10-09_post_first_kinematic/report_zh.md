# 33 个历史无解实例的纯运动学 POST 先行复验

日期：2026-10-09。机器人：Panda。速度项为唯一优化目标，EMA release 权重为 0。

## 结论

- 33/33 个实例均存在通过当前纯运动学验收和 5 mm 标注净空门槛的初始点；全零容差同样 33/33 通过。
- PRE=0、声明允许的 POST 轴正负均开 30°：14/33 通过，14/33 因机械臂—桌面接触中止，5/33 完整求解但最小净空不足 5 mm。
- 126 个去重初始角点中 93 个合格；加 33 次 30°探测共 159 次正式调用。另做的重复运行校验不参与此统计。
- 26/33 个实例的最好已测角点速度低于同一纯运动学分支的全零轨迹。此处不是全网格最优性结论。
- 全零容差轨迹的全任务最小 FK 净空最低为 10.630474 mm。

## 范围和方法

目标为用户列出的躺下圆柱→白区自定义布局 01、29 个随机 seed，以及圆柱→窄盒 seed 34/36/63。布局 01 加载历史实验原始 layout.json 快照。未修改历史物理实验数据。

沿用最近明确的 POST 先行规则：本轮只验证 POST，PRE 始终固定为 0，不重做历史 PRE 网格枚举。

1. 先跑 PRE0/POST30（仅任务声明允许释放的轴）。即使失败，仍保存执行至失败时的正反累计释放峰值。
2. 各有释放的 signed direction 峰值向上取整到 5°倍数；最终上限硬截断到 30°，数值零阈值为 1e-5°。
3. 依次测全零、全实测上限、逐维最大/其他零、逐维零/其他最大。固定顺序去重，不追加 BO 或全网格搜索。
4. 求解拒绝、机械臂自碰撞或桌面接触均立即失败；5 mm 只在完整轨迹结束后作为标注门槛，不提前截断近桌面的可求解轨迹。

执行通过已有 run_counterfactual_trial(execution_mode='kinematic')，没有复制求解或 rollout 循环。每个 trial 的 physics_steps 均为 0；mj_forward 只计算关节位置的 FK/几何接触。净空复用 RobotTableClearanceRecorder，在每个求解后的 10 Hz 关节样本上计算，不包含物理追踪误差、1 kHz 物理步进或帧间插值。

此处“成功”是完整关节轨迹可求解、机械臂几何检查通过且净空≥5 mm；不代表真实物体抓取、扶正或放置成功。物体参与初始规划目标定义，但不做交互动力学验收。

速度直接使用正式纯运动学记录器的 mean_joint_velocity_rad_s：相邻 10 Hz 关节位置差的 L2 范数除以 0.1 s，再对 N-1 个有效差分取均值。失败候选没有合格 velocity_rad_s；原始完整/部分轨迹统计和完成状态仍单独保存，不能把部分轨迹当作全任务速度。

k 按六个正反方向计：10 例 k=1、20 例 k=2、2 例 k=3、1 例 k=4。理论初始次数 2+2k，重复角点复用；30°试跑另外计一次。提前接触中止的探测峰值只是部分轨迹峰值，不宣称覆盖完整释放范围。

## 分组结果

| 分组 | 实例数 | 全零合格 | POST30 合格 | 合格/初始角点 |
|---|---:|---:|---:|---:|
| 躺下圆柱→白区，自定义 01 | 1 | 1 | 1 | 2/2 |
| 躺下圆柱→白区，随机 seed | 29 | 29 | 10 | 65/98 |
| 圆柱→窄盒，随机 seed | 3 | 3 | 3 | 26/26 |

## POST30 未通过的实例

- 桌面接触：躺下圆柱→白区 seed 2、8、34、38、41、43、50、53、57、62、64、83、88、91。
- 仅净空不足 5 mm：躺下圆柱→白区 seed 11、16、17、49、63。均已完整求解，保留原始速度，但不作为合格点。

## 上轮物理执行中全零不足 5 mm 的 5 例

| 躺下圆柱 seed | 上轮物理 1 kHz 净空 mm | 本轮求解关节 FK 10 Hz 净空 mm |
|---|---:|---:|
| 2 | 3.611554 | 12.808544 |
| 8 | 3.239774 | 11.485229 |
| 34 | 4.533080 | 10.630474 |
| 38 | 3.304346 | 11.065303 |
| 43 | 4.775154 | 12.394512 |

这两列的执行、初始化沉降和采样域不同，不能仅凭该对照把差异全部归因于控制追踪误差。

## 每例最好已测初始点

方向顺序：Rx−, Rx+, Ry−, Ry+, Rz−, Rz+。速度降低率相对同实例、本轮纯运动学全零轨迹；非穷举最优。

| 实例 | k | POST30 | 合格/角点 | 最好 POST 六维上限 ° | 全零速度 rad/s | 最好速度 rad/s | 降低 % |
|---|---:|---|---:|---|---:|---:|---:|
| cylinder_to_narrow_box/seed_034 | 3 | 合格 | 8/8 | [30,20,30,0,0,0] | 0.270608952 | 0.221566053 | 18.1232 |
| cylinder_to_narrow_box/seed_036 | 4 | 合格 | 10/10 | [30,10,10,10,0,0] | 0.314184854 | 0.259572079 | 17.3824 |
| cylinder_to_narrow_box/seed_063 | 3 | 合格 | 8/8 | [30,0,5,20,0,0] | 0.317327492 | 0.300699156 | 5.2401 |
| geometry_region_cylinder_lying/layout_01 | 1 | 合格 | 2/2 | [0,0,0,0,0,0] | 0.305925381 | 0.305925381 | 0.0000 |
| geometry_region_cylinder_lying/seed_000 | 1 | 合格 | 2/2 | [0,15,0,0,0,0] | 0.234891147 | 0.226908670 | 3.3984 |
| geometry_region_cylinder_lying/seed_002 | 2 | 桌面接触 | 2/4 | [5,0,0,0,0,0] | 0.280827365 | 0.280067674 | 0.2705 |
| geometry_region_cylinder_lying/seed_004 | 2 | 合格 | 4/4 | [0,10,0,0,0,0] | 0.257499102 | 0.245725389 | 4.5723 |
| geometry_region_cylinder_lying/seed_008 | 2 | 桌面接触 | 2/4 | [0,10,0,0,0,0] | 0.278674217 | 0.271578559 | 2.5462 |
| geometry_region_cylinder_lying/seed_011 | 1 | <5mm | 1/2 | [0,0,0,0,0,0] | 0.305460276 | 0.305460276 | 0.0000 |
| geometry_region_cylinder_lying/seed_016 | 1 | <5mm | 1/2 | [0,0,0,0,0,0] | 0.331119570 | 0.331119570 | 0.0000 |
| geometry_region_cylinder_lying/seed_017 | 1 | <5mm | 1/2 | [0,0,0,0,0,0] | 0.378208024 | 0.378208024 | 0.0000 |
| geometry_region_cylinder_lying/seed_020 | 1 | 合格 | 2/2 | [30,0,0,0,0,0] | 0.227836265 | 0.205927215 | 9.6161 |
| geometry_region_cylinder_lying/seed_024 | 2 | 合格 | 4/4 | [5,10,0,0,0,0] | 0.250971943 | 0.242806446 | 3.2535 |
| geometry_region_cylinder_lying/seed_033 | 2 | 合格 | 4/4 | [10,0,0,0,0,0] | 0.277887136 | 0.272824114 | 1.8220 |
| geometry_region_cylinder_lying/seed_034 | 2 | 桌面接触 | 2/4 | [0,10,0,0,0,0] | 0.271851317 | 0.266500213 | 1.9684 |
| geometry_region_cylinder_lying/seed_038 | 2 | 桌面接触 | 2/4 | [0,5,0,0,0,0] | 0.229703896 | 0.222532211 | 3.1221 |
| geometry_region_cylinder_lying/seed_039 | 2 | 合格 | 4/4 | [10,10,0,0,0,0] | 0.210714149 | 0.197974815 | 6.0458 |
| geometry_region_cylinder_lying/seed_041 | 1 | 桌面接触 | 1/2 | [0,0,0,0,0,0] | 0.401655984 | 0.401655984 | 0.0000 |
| geometry_region_cylinder_lying/seed_043 | 2 | 桌面接触 | 2/4 | [0,10,0,0,0,0] | 0.273709732 | 0.264879469 | 3.2261 |
| geometry_region_cylinder_lying/seed_048 | 2 | 合格 | 4/4 | [0,15,0,0,0,0] | 0.196320233 | 0.184581111 | 5.9796 |
| geometry_region_cylinder_lying/seed_049 | 2 | <5mm | 2/4 | [0,10,0,0,0,0] | 0.258767212 | 0.252930273 | 2.2557 |
| geometry_region_cylinder_lying/seed_050 | 2 | 桌面接触 | 2/4 | [5,0,0,0,0,0] | 0.290054471 | 0.285148146 | 1.6915 |
| geometry_region_cylinder_lying/seed_053 | 2 | 桌面接触 | 2/4 | [0,25,0,0,0,0] | 0.348108177 | 0.346236622 | 0.5376 |
| geometry_region_cylinder_lying/seed_057 | 2 | 桌面接触 | 2/4 | [0,10,0,0,0,0] | 0.274247566 | 0.269238547 | 1.8265 |
| geometry_region_cylinder_lying/seed_062 | 2 | 桌面接触 | 2/4 | [5,0,0,0,0,0] | 0.485444383 | 0.483985501 | 0.3005 |
| geometry_region_cylinder_lying/seed_063 | 2 | <5mm | 2/4 | [5,0,0,0,0,0] | 0.283339707 | 0.279619044 | 1.3131 |
| geometry_region_cylinder_lying/seed_064 | 1 | 桌面接触 | 1/2 | [0,0,0,0,0,0] | 0.258295754 | 0.258295754 | 0.0000 |
| geometry_region_cylinder_lying/seed_065 | 2 | 合格 | 3/4 | [15,10,0,0,0,0] | 0.223772113 | 0.201226648 | 10.0752 |
| geometry_region_cylinder_lying/seed_076 | 1 | 合格 | 2/2 | [0,20,0,0,0,0] | 0.226505690 | 0.206925210 | 8.6446 |
| geometry_region_cylinder_lying/seed_083 | 1 | 桌面接触 | 1/2 | [0,0,0,0,0,0] | 0.410188047 | 0.410188047 | 0.0000 |
| geometry_region_cylinder_lying/seed_088 | 2 | 桌面接触 | 2/4 | [0,5,0,0,0,0] | 0.277563188 | 0.277275718 | 0.1036 |
| geometry_region_cylinder_lying/seed_091 | 2 | 桌面接触 | 2/4 | [5,0,0,0,0,0] | 0.399363099 | 0.399282724 | 0.0201 |
| geometry_region_cylinder_lying/seed_094 | 2 | 合格 | 4/4 | [5,15,0,0,0,0] | 0.380782779 | 0.376443029 | 1.1397 |

## 数据和复现

- 原始数据：analysis_results/post_first_corners_kinematic_5deg_20261009/
- 总表：同目录 summary.json、report_zh.md、manifest.json、completion.json。
- 每例：base_config.json、initial_design.json、trials/*.json、summary.json；包含实际 PRE/POST 六维上限、原始后端完整结果、释放峰值、碰撞详情、净空、求解状态、速度和完成状态。
- 配置中记录执行模式、快照 SHA256、代码 SHA256、运行脚本 SHA256，变化后拒绝复用，防止纯运动学/物理结果混用。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run --no-sync python benchmark_stage_tolerance_corners.py \
  --execution-mode kinematic \
  --output analysis_results/post_first_corners_kinematic_5deg_20261009 \
  --workers 10
```

工作进程间并行，单实例内查询次序固定；同目录重跑复用已完成的 trial。配置/代码不变才允许恢复。

## 验证

- 审计 159 个正式 trial：全部 execution_mode=kinematic，physics_steps=0，PRE 全零，所有 POST 上限在 0..30°且为 5°倍数，声明禁止的轴为零；完整轨迹帧数、指标样本数和净空样本数一致。
- 三例直接重跑（非缓存）：自定义 01/POST30、躺下圆柱 seed2/全零、窄盒 seed36/POST30；JSON 序列化后的完整原始 payload 与并行首次记录精确一致。
- 相关测试合计 67 passed；包含 mj_step 被禁止、3 mm 观测不截断 FK 求解、完整轨迹判定、自定义快照恢复、阶段上下限路由和失败速度屏蔽。
- compileall 与 git diff --check 通过。

