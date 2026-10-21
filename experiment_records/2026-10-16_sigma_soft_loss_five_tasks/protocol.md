# 五类任务：A/B 奇异性软目标系数 0.01、0.1、1 对比零基线

用户指定此前采样的五类任务，每类 seed 0–49，域随机化开启。

| 任务 ID | 任务 | seed 数 |
|---|---|---:|
| geometry_plate_ball | 球到浅盘 | 50 |
| geometry_plate_cylinder_upright_stable | 圆柱竖直到浅盘平稳 | 50 |
| geometry_plate_cylinder_lying_stable | 圆柱水平到浅盘平稳 | 50 |
| cylinder_to_narrow_box | 圆柱水平到窄盒子 | 50 |
| box_to_narrow_box | 长方体水平到窄盒子 | 50 |

参考场景、初态、名义轨迹与零基线取自已完成的
`experiment_records/2026-10-16_acceleration_sweep_self_collision/`，
并校验该批次 manifest、完成记录及逐案例的原始文件哈希。
仅使用其中加速度系数 0 的配置，绝不沿用非零加速度项。

目标：`||Δq||² + J_EMA + λσ φ(s)`。运动项权重 1、EMA 权重 1，
保持此前这五类任务的零基线设置；加速度目标权重 0。
上一批低 σ 白区样本使用 EMA=0，本批按用户指定的原五类任务协议使用 EMA=1。

- A：`max(0,1-s)²`。
- B：`[max(0,(1-s)/(s+0.001))]²`，延续已实现的正则化倒数平方。
- `s=σmin(Dx^-1 Jg Dq)`，完整 6×7 Jacobian，平移尺度 0.15 m/s、
  转动尺度 π/4 rad/s，右侧使用 Panda 各关节厂商速度上限。
- 警戒阈值 1；σ 权重仅为 0.01、0.1、1。
- 两函数共用同一个零基线，共 `5×50×(1+2×3)=1750` 条轨迹。
- 30° 容差沿用此前任务声明的 PRE/POST 可释放轴，抓取和释放阶段保持
  正式后端约束。随机化 seed 与任务 seed 一致，随机化概率 1。
- 每个任务/seed 的初态和完整名义轨迹只准备一次；必须与之前保存的
  qpos、qvel、模型 body_pos、逐帧计划及域随机化元数据完全一致。
  各条件通过同一正式 `run_counterfactual_trial` 接口克隆执行。
- 10 并行进程；10 Hz 离线运动学闭环，仅使用模型 FK/IK 及几何查询。
  不调用物理步进，不进行物体交互，不报告物理任务成功率。
  包括规划在内的全程对 `mujoco.mj_step` 设置报错保护。
- 保留机械臂自碰撞检查，碰撞终止并记录；不以桌面或环境碰撞判定截断。
- IPOPT 每帧最多 20 次迭代，关闭实时截止时间，各条件求解预算相同。

指标为全轨迹关节速度 L2 范数时间均值、关节加速度 L2 范数时间均值、
Yoshikawa mY 时间均值，以及速度能力归一化 σ 的全轨迹最小值。
每条完整轨迹等权，五任务均有 50 个 seed。失败不补采，失败前缀不进入
完整轨迹均值；失败原因、帧、残差、前缀指标单独保留。

相对变化分别提供候选/零基线共同完整配对及全部七条件共同完整交集。
要求所有 250 条零基线精确复现此前的原始运动学指标和逐帧求解状态；
新归一化 σ 单独采集，不把旧原始 σ 当作新指标。

执行命令：

```bash
uv run python benchmark_sigma_soft_loss_sweep.py \
  --cohort standard_five_tasks --weights 0.01 0.1 1 \
  --workers 10 --output experiment_records/2026-10-16_sigma_soft_loss_five_tasks
```

预运行五类任务各 seed 0，共 35 条，以核对原始名义轨迹和零基线复现。
已运行相关测试：42 项通过，compileall 与 git diff --check 通过。
