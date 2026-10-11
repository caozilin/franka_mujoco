# 桌面构图修复与验证

原焦点由原光轴与桌面中心 X 平面交点定义，高度0.929448m，桌面顶面0.675m，相差25.445cm。它偏向桌面以上；只对准该点会保留较多上方背景。UI 默认向下4°的校准还会被未校准焦点的 look-at 部分抵消。

当前使用校准参考光轴定义焦点，再根据当前桌面顶面面积优化朝向。位置、残余 tilt／roll 的随机采样保留，原焦点留在画面中央50%区域；自动构图补偿与随机角度分开记录。

保持42°垂直视场、4:3画幅、总平移≤2.5cm、残余 tilt 两轴各±2°及 roll±1°。构图补偿不受随机 tilt 限制。关闭域随机化时不调整基础／校准位姿。

## 3072组采样结果

Panda、xArm7、UR5e各取未校准／默认UI校准两种情况，每种512组，同时随机化桌面。三种机器人的相机和桌面相对几何一致，统计也一致。

| 相机配置 | 原实现平均入画面积 | 只修复校准焦点 | 加入构图后 | 原实现最差 | 构图后最差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未校准 | 83.58% | 83.58% | 92.26% | 69.03% | 89.19% |
| 默认UI校准 | 82.51% | 89.09% | 92.08% | 68.16% | 88.94% |

对同一采样，构图后比修复校准后的基线面积更小的情况为0。这里统计的是视锥内的物理桌面面积比例，排除机械臂或物体的遮挡，不能视为实际无遮挡像素比例。

## 同一初始化状态的图像

通过正式 `MuJoCoVLABenchmarkEnvironment.reset` 初始化 Click Bell、Panda、seed=2，保持物体、桌面、光照与机械臂状态，仅替换相机朝向：桌面入画面积86.33%→92.82%。

修改前：

![修改前](before.png)

修改后：

![修改后](after_before_smoothing.png)

原42°镜头下仍有桌面侧缘裁切，自动朝向调整未要求整桌或整条机械臂全部入画。

## 回归检查

68项相关测试通过：65项相机、域随机化、UI实际更新顺序、benchmark、反事实、采集及数据注释测试，加3项数据查看器测试。查看器HTTP测试因沙箱禁止socket，已在允许绑定本地回环端口的环境中复测通过。语法与diff检查通过。

综合命令选择了新增UI构图与播放时钟测试；此前已存在失败的两项 Whiteboard 1x／5x 完整成功判定测试未重复运行。本轮没有修改控制或成功判定。

```bash
MUJOCO_GL=egl uv run pytest -q tests/test_camera_randomization.py tests/test_table_randomization.py tests/test_light_randomization.py tests/test_counterfactual_kinematic.py tests/test_benchmark_rollout_termination.py tests/test_openpi_benchmark.py tests/test_seeded_dataset_instructions.py tests/test_main_ui_defaults.py tests/test_dataset_annotations.py tests/test_ui_simulation_playback.py -k 'not displayed_ui_1x_and_5x_execute_identical_physics'
MUJOCO_GL=egl uv run pytest -q tests/test_dataset_viewer.py
PYTHONPATH=. MUJOCO_GL=egl uv run python experiment_records/2026-10-10_camera_framing/verify_framing.py
```

统计明细见 [results.json](results_before_smoothing.json)，采样与截图生成代码见 [verify_framing.py](verify_framing.py)。该脚本只有相机几何计算和正式初始化后的静态渲染，没有新增任务执行循环。
