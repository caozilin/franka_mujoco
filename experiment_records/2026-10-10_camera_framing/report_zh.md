# 以初始构图为基准的平滑补偿

此前的连续优化仍然最大化绝对入画面积，因此即使随机扰动为零，也可能向下调整相机。角度惩罚只能减小这种偏移，不能消除它。本轮将未随机化桌面和原始／校准相机的构图设为基准，只补偿随机化造成的覆盖损失。

当前目标为：

`-10 × max(基准平滑入画比例 - 当前平滑入画比例, 0)² - 0.005 × (补偿角范数² + 相对初始朝向的额外角距离²)`

角度单位为度。面积通过40×40高斯积分与平滑视锥边缘计算；边缘软化尺度为半视场尺度的4%。报告面积及不退化检查仍使用精确裁切。从零补偿出发，使用数值梯度、正则化二阶曲率和回溯步长求解，单步角度范数不超过0.5°。保持42°视场、平移2.5cm、tilt 2°、roll 1°的随机采样配置，采样的随机角度独立叠加。

零扰动时额外补偿严格为0，位置和四元数与初始／校准位姿完全一致，即使初始桌面已有裁切。随机状态达到或超过基准平滑覆盖率时，也不添加构图补偿。补偿随扰动趋近于零；各随机状态仍可能产生非零平均补偿角，但没有每次固定叠加的角度偏置。

UI、benchmark、数据采集与反事实入口均在桌面随机化前保存基准桌面几何，并通过同一相机随机化实现计算补偿。

## 3072组验证

Panda、xArm7、UR5e各有未校准／默认UI校准两种条件，每种512组。三者的相对相机／桌面几何一致，统计一致。

| 配置 | 仅修复校准焦点的平均面积 | 当前平均面积 | 平均额外补偿 | 最大额外补偿 | 相对初始朝向平均偏差（含随机角度） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未校准 | 83.58% | 84.85% | 0.42° | 2.52° | 1.47° |
| 默认UI校准 | 89.09% | 89.89% | 0.32° | 1.99° | 1.46° |

3072组配置中，补偿后入画面积低于同一随机配置补偿前面积的数量为0。三种机械臂、两种校准条件的零扰动位置／四元数均通过精确相等检查。面积指视锥内的物理桌面面积，不计物体遮挡。

此前绝对面积优化的结果保留在 `results_before_zero_bias_anchor.json`、`after_before_zero_bias_anchor.png` 和 `report_zh_before_zero_bias_anchor.md` 中；更早的面积优先实现保留在 `results_before_smoothing.json` 等文件中。

## 静态对比

同一正式 benchmark 初始化下，Click Bell、Panda、seed=2，桌面、物体、灯光和机械臂状态一致。该随机状态无需构图补偿，入画面积维持86.33%，两幅图相同。

![补偿前](before.png)

![当前结果](after.png)

## 验证范围

87项相关测试通过，2项此前已存在失败的 Whiteboard 1x／5x 完整成功判定测试排除。检查包括：零扰动精确恢复、较好覆盖不触发补偿、仅桌面扰动产生损失时触发补偿、补偿随扰动趋近于零、相机和桌面三轴每0.5mm的相邻姿态变化小于0.05°、覆盖不退化、seed可复现、UI更新顺序与数据注释。语法与diff检查通过。

这里的平滑指初始化构图随空间扰动连续变化，域随机化仍在初始化时一次应用。

```bash
MUJOCO_GL=egl uv run pytest -q tests/test_camera_randomization.py tests/test_table_randomization.py tests/test_light_randomization.py tests/test_counterfactual_kinematic.py tests/test_benchmark_rollout_termination.py tests/test_openpi_benchmark.py tests/test_seeded_dataset_instructions.py tests/test_main_ui_defaults.py tests/test_dataset_annotations.py tests/test_ui_simulation_playback.py -k 'not displayed_ui_1x_and_5x_execute_identical_physics'
PYTHONPATH=. MUJOCO_GL=egl uv run python experiment_records/2026-10-10_camera_framing/verify_framing.py
```

统计明细见 [results.json](results.json)，复现脚本见 [verify_framing.py](verify_framing.py)。脚本只做相机几何计算和正式初始化后的静态渲染，没有新增任务执行循环。
