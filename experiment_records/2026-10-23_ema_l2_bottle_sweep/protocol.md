# 扶瓶任务：平方 L2 EMA 权重 1、10、100

用户要求在新普通平方 L2 释放损失下再次扫描 EMA 系数 1、10、100。
沿用上下文中的两类扶瓶任务，各 seed 0–49，并加入系数 0 配对基线：
`adjust_cylindrical_bottle`（扶圆柱瓶）、`adjust_rectangular_bottle`（扶长方体瓶）。
共 100 个任务/seed，4 条件，400 条轨迹。

目标 `J=||Δq||²+λEMA Σ e_i r_i²`，r 以 rad 计，e 为现有名义动作 EMA。
没有 Groove、60 倍补偿、1/2 系数或控制周期缩放；关节运动项权重 1。
σ 目标、加速度目标、旧动态释放惩罚项均关闭。现有动作 EMA 映射和
物理姿态参考的搬运规则不变。Counterfactual 缓存版本 74。

每案例初始化一次域随机化场景（概率 1，environment_seed=seed），冻结
完整名义轨迹和初态，四条件通过正式 `run_counterfactual_trial` 克隆执行。
共享 UI 使用的控制与释放实现，无新增 rollout loop。10 Hz，10 进程，
数值库单线程，IPOPT 每步 20 次迭代，无实时超时。

PRE/POST 仅任务声明的可释放轴采用双边 30°，Grasp/Release 严格。
MuJoCo 仅用作机器人 FK/几何查询，不物理步进，不进行物体交互，
不报告物理任务成功率。规划和执行全程对 `mujoco.mj_step` 设置报错保护。
每帧检查机器人本体几何碰撞，碰撞即终止；忽略环境接触。

四指标为关节速度向量 L2 范数时间均值、加速度向量 L2 范数时间均值、
Yoshikawa mY 时间均值、完整速度能力归一化 Jacobian 最小奇异值的时序最小值。
速度/加速度排除初始化缺失的差分样本。每条完整轨迹等权。
不补采失败 seed，失败前缀不混入完整均值。汇总同时提供逐条件和零基线的
配对，以及全部四条件均完整的共同样本。规划失败、求解失败、本体碰撞分开记录；
程序异常必须排查，不解释为优化器性能失败。

旧 EMA 扫描使用 Groove、物理仿真，且环境随机化和指标定义也不同；
本轮结果独立统计，不能将旧新结果的差异单独归因于损失形状。

预跑：两任务 seed 0，8 条均完整。新增协议/失败配对测试与单步/Block
L2 梯度测试通过；正式运行后核验全部配置、冻结计划哈希、本体检查、
0 物理步、30° 容差和源码指纹，写入 completion.json。

```bash
uv run python benchmark_ema_l2_weight_sweep.py --seeds 50 --workers 10 \
  --output experiment_records/2026-10-23_ema_l2_bottle_sweep
```
