# 相对初始姿态的平滑构图

此前只追求桌面入画面积，会用约8–9°的额外构图偏转换取末尾少量面积收益，角度网格和25%补偿档位也会造成离散变化。本轮改为相对初始／校准参考朝向的小幅连续补偿。

连续目标为：

`平滑入画面积比例 - 0.005 × (补偿角范数² + 相对初始朝向的额外角距离²)`

角度单位为度。额外角距离是构图后／前相对初始朝向的 SO(3) 距离增加量的正部；平方具有连续的一阶导数。随机 tilt／roll 保留为独立叠加项。优化所用的面积通过40×40高斯积分与平滑视锥边缘计算，消除角点裁切折点；边缘软化尺度为半视场尺度的4%。报告面积及不退化检查仍使用精确裁切。通过数值梯度及回溯步长连续求解，从零补偿开始，每次优化步长不超过0.5°；不再枚举角度档位或0／25／50／75／100%补偿比例。

保持42°视场、原位移范围与随机角度范围，原焦点保留在画面中央区域。同一随机化配置的桌面入画面积不会低于只修复校准焦点后的基线，允许少一些面积收益来保持初始取景。

## 3072组验证

Panda、xArm7、UR5e各有未校准／默认UI校准两种条件，每种512组，三者的相对相机／桌面几何一致，统计一致。

| 配置 | 最初实现平均面积 | 平滑构图平均面积 | 平均额外补偿 | 最大额外补偿 | 相对初始朝向平均偏差（含随机角度） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未校准 | 83.58% | 87.46% | 1.40° | 2.70° | 1.79° |
| 默认UI校准 | 82.51% | 90.46% | 0.84° | 2.30° | 1.46° |

对3072组配置，构图面积小于修复校准后的基线的数量为0。面积指视锥内的物理桌面面积，不计物体遮挡。旧面积优先版的统计与截图保留为 `results_before_smoothing.json` 和 `after_before_smoothing.png`；当前平均面积有所下降，这是平滑与保持初始朝向的预期取舍。

## 对比图

同一正式 benchmark 初始化下，Click Bell、Panda、seed=2，保持桌面、物体、灯光和机械臂状态，只有相机朝向变化。当前面积 86.33%→90.07%。

初始随机化算法：

![初始随机化](before.png)

当前平滑构图：

![平滑构图](after_before_zero_bias_anchor.png)

## 验证范围

相机和桌面分别沿三轴变化，固定焦点和seed，每0.5mm取一个相邻位置，检查朝向变化小于0.05°；同时检查补偿角较小、面积不退化、随机采样不变、seed可复现及关闭随机化时保持原位姿。

本轮的平滑是相对初始朝向的空间连续性，域随机化仍在初始化时一次应用，未加入逐帧切换动画，也没有跨seed状态滤波。

78项相关测试通过，另对桌面完整随机化范围的12种连续性条件复测。语法和diff检查通过。相关测试覆盖相机、UI更新顺序、benchmark、反事实、采集及数据注释；此前已经存在失败的两项 Whiteboard 1x／5x 完整成功判定测试未重复运行。本轮不修改执行后端、控制或成功判定。

```bash
MUJOCO_GL=egl uv run pytest -q tests/test_camera_randomization.py tests/test_table_randomization.py tests/test_light_randomization.py tests/test_counterfactual_kinematic.py tests/test_benchmark_rollout_termination.py tests/test_openpi_benchmark.py tests/test_seeded_dataset_instructions.py tests/test_main_ui_defaults.py tests/test_dataset_annotations.py tests/test_ui_simulation_playback.py -k 'not displayed_ui_1x_and_5x_execute_identical_physics'
PYTHONPATH=. MUJOCO_GL=egl uv run python experiment_records/2026-10-10_camera_framing/verify_framing.py
```

统计明细见 [results.json](results_before_zero_bias_anchor.json)，复现脚本见 [verify_framing.py](verify_framing.py)。该脚本只做相机几何计算和正式初始化后的静态渲染，没有新增任务执行循环。
