# 逐帧回放策略容差

在同一条已记录的动作序列上比较关节行程时，先用
`prepare_dataset_nominal_trial` 准备场景。所有条件都调用
`run_counterfactual_trial`，保持初态、动作、夹爪观测和控制频率一致。

- 关容差时使用全零的阶段上限。阶段中位数和搜索解使用原有的抓前、抓后上限。
- 回放策略实际用过的上下限时，传入 `kinematic_executed_bounds_rad`。
  从每一帧的 `tolerance.rotation_tolerance_rad` 读取六个非负单侧幅度，
  顺序为 Rx−、Rx+、Ry−、Ry+、Rz−、Rz+，单位为弧度，最大为 π/6。
  只允许完整频率的运动学回放，每条记录对应一行。该输入覆盖固定上限，
  包含开合爪阶段，保留策略模式的阶段交接语义。已执行的边界不会再次进行 EMA。
  多次抓取仍需提供与已记录闭爪段数匹配的子任务配置。
- `evaluation.rotation_bounds_source` 和 `evaluation.kinematic_executed_bounds_rad`
  记录覆盖方式与输入。缓存和比较时应纳入轨迹和逐帧边界的身份。

运动学回放采用关节反馈和正式运动生成器，不重新向策略请求动作，不进行物体交互。
只比较完整、可行轨迹的累计关节行程，另行报告桌面净空及未通过的回合。
