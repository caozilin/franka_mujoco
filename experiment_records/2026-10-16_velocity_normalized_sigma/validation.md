# σmin 速度能力归一化

统一定义：`s(q) = sigma_min(Dx^-1 Jg(q) Dq)`，使用完整 6×7 Panda 几何
Jacobian，不删除释放轴。

- `Dx = diag(0.15,0.15,0.15,π/4,π/4,π/4)`。
- `Dq = diag(2.175,2.175,2.175,2.175,2.61,2.61,2.61)`。
- 无量纲，不截断到 `[0,1]`。参考尺度独立于轨迹速度、任务和倍率。
- 目标项仍为 `−wσ·s(q)`，没有新增阈值或硬约束；目标是否启用及权重保持原配置。
- 共享优化器、UI 当前位姿显示、正式 FK 离线采集与 benchmark 优化结点采集使用同一计算。
- UI 固定六位小数。Panda Home 位姿：原始值 `0.221060`，归一化值 `1.919383`。

归一化时序最小值写入 `minimum_sigma_min_velocity_normalized`，标准四维指标
中的 `sigma_min` 指向此字段。原始 `minimum_sigma_min_full` 保留，历史记录
缺失新字段时为 `None`，不拿 raw 值填充。归一化版本标识为
`velocity_capability_v1`；正式 counterfactual 缓存版本从 64 升至 65。
旧实验数据、报告和源码快照未修改。

验证包括：显式双侧矩阵缩放、异质关节速度上限、完整雅可比与局部旋转
坐标一致性、米/毫米一致性、奇异位姿、无截断、解析/数值梯度一致性、
实际 IPOPT 目标值与诊断一致性、原始/归一化轨迹最小值分开采集、缺失值
与非法值处理、共享 FK 后端无物理步进、优化结点多频率采集和 UI Home 显示。

首轮相关测试 76 项通过。扩展回归 132 项通过、2 项既有白板物理回放测试
失败（`test_displayed_ui_1x_and_5x_execute_identical_physics[False/True]`），
原因仍为 `preset_status = failed: task_failed`，与此前记录一致。
扩展回归后补充的实际优化器一致性测试及归一化专项测试共 9 项通过。
`compileall`、`git diff --check` 通过。
