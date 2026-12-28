# 真机 Panda 长任务的离线姿态恢复

`tasktol.data.panda_replay.prepare_panda_subtask` 将 10 Hz 的真机
`data.json` 和对应的 v2 `tolerance_labels.json` 转为统一运动学后端的输入。
安装项目的 research 和 ipopt 可选依赖。标注者应在输入前核对标签的
`source_data_sha256` 和原文件，按标签的子任务顺序回放。

```python
from tasktol.counterfactual.runner import run_counterfactual_trial
from tasktol.data.panda_replay import prepare_panda_subtask

previous_q = None
for index in range(len(label["subtasks"])):
    prepared, spec, frames = prepare_panda_subtask(source, label, index, previous_q)
    trial = run_counterfactual_trial(
        spec, prepared_nominal=prepared, dataset_nominal_frames=frames,
    )
    evaluation = trial.as_dict()["evaluation"]
    if not evaluation["trajectory_complete"] or not evaluation["kinematic_feasible_without_table"]:
        raise RuntimeError(evaluation["hard_failure_details"])
    previous_q = evaluation["robot_table_clearance"]["joint_position_rad"][-1]
```

首段沿用记录的入口。下一段以已接受终点的 FK 姿态为起点，将它与上一段
名义末帧之间的左乘偏移带入接近阶段。前 3 个控制步保持偏移，位置、夹爪和
名义旋转照常推进。第 4 步起直接线性减小偏移幅度，轴保持不变。
3 秒从接近开始计时，目标窗口包含前 0.3 秒，且不超过接近阶段长度。

每步按合成后参考姿态的主转角预算分配恢复量。取统一减量和该步可用转角
的较小值，用二分法求能按时归零的最小统一减量。窗口内总量不足时用尽
每步容量并延长到最早能归零的一步。接近结束时仍不足则报错。原始记录不变。
修正目标和相邻增量一起更新。优化后的 FK 不额外强制同一转角上限。
该过程依赖完整的接近轨迹，仅适用于离线真机数据，不改变在线策略或预设规划。

净空在标签指定的桌面高度上计算，几何范围包括 link2 至 link7、手和两指。
净空验收独立于上述运动学回放。对于有净空要求的任务，给同一入口再传
`strict=True` 做零容差对照，用两次的
`robot_table_clearance.distribution.minimum_m` 计算并检查
`c >= min(0.005, c0) - 0.0001`（米）。下一段只继承入选轨迹的终点。
白板不按净空验收。阶段末偏移和 FPS 需按新回放重新提取。
