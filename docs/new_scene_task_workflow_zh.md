# 新建场景与自动任务的完整工作流

本文说明如何在 TaskTol-VLA 中从零新增一个 MuJoCo 场景和任务，覆盖物体建模、场景注册、seed 随机化、自动抓取与操作轨迹、离线 6+1 动作生成、实时控制、容差配置、物理成功判定、数据采集和回归测试。

本文描述的是当前项目真实采用的实现，不是独立于代码的理想化设计。已有的方块堆叠、物体插入、按钮按压、水瓶扶正、纸片放置和旋钮旋转任务都遵循这条主链路。

## 一、先定义任务合同

写 XML 或轨迹代码前，先确定以下内容：

1. 场景稳定名称，例如 `Color Block Stack`。
2. 任务稳定名称，例如 `Stack the red, green, and purple blocks`。
3. 可随机选择的模型组合，以及同一组合内必须同时激活的 body。
4. 所有关键 body、geom、site、joint 的稳定命名。
5. 初始状态、目标状态、操作顺序和结束时机。
6. 哪些接触允许，哪些接触立即判失败。
7. 成功是否还要求释放、稳定、姿态、顺序或关节行程。
8. Pre-grasp 与 Post-grasp 分别开放哪些旋转容差；Grasp 和 Release 默认保持 Specific。

推荐把名称集中定义，避免规划器、评估器和随机化代码各自猜测对象：

```python
SCENE = "Example Scene"
TASK = "Place the example object"
OBJECT_BODY = "example_object"
OBJECT_GEOM = "example_object_geom"
TARGET_SITE = "example_target_site"
```

场景名称与任务名称一旦进入数据集，不应随意修改，否则旧数据、容差标注和评测结果会失去稳定索引。

## 二、建立 MuJoCo 物体模型

### 2.1 文件位置

每类新物体通常放在：

```text
assets/objects/<scene_slug>/model.xml
assets/objects/<scene_slug>/meshes/...
assets/objects/<scene_slug>/textures/...
```

再由根场景 [scene.xml](../scene.xml) 引入：

```xml
<include file="assets/objects/example_scene/model.xml"/>
```

### 2.2 视觉模型与碰撞模型必须分开考虑

视觉逼真不代表碰撞合理。一个对象至少应逐项检查：

- 视觉 geom 是否使用正确 mesh、材质、纹理、缩放和法向；
- 碰撞 geom 是否覆盖所有真实可接触表面；
- 凹槽是否有内壁和底部，而不是视觉上有洞、物理上穿透；
- 按钮顶面、门铃顶面等实际操作面是否具有碰撞体；
- 纯视觉贴纸是否设置 `contype="0" conaffinity="0"`；
- movable object 是否有 free joint、质量和合理惯量；
- 固定底座是否不应带 free joint；
- geom 名称是否唯一且能被规划器和评估器稳定查找。

移动方块的简化示例：

```xml
<body name="example_object" pos="0.40 0.00 0.29">
  <joint name="example_object_free" type="free" damping="0.02"/>
  <geom name="example_object_geom"
        type="box" size="0.015 0.015 0.015" mass="0.075"
        condim="6" friction="1.2 0.008 0.0005"/>
</body>
```

可按压按钮应使用真实滑动关节，而不是只改变颜色：

```xml
<body name="example_button" pos="0 0 0.03">
  <joint name="example_button_joint" type="slide"
         axis="0 0 -1" range="0 0.006" limited="true"/>
  <geom name="example_button_geom" type="cylinder" size="0.02 0.006"/>
  <site name="example_button_site" pos="0 0 0.006"/>
</body>
```

site 用于表达几何语义，如按钮表面、插孔中心、抓取参考点；成功判定仍应读取真实 joint、geom、body 和 contact 状态。

### 2.3 接触参数的原则

不要用关闭重力掩盖堆叠或放置问题。物体横向滑移通常来自：

- 释放位置离支撑面太高，落下时把倾斜变成横向冲击；
- 接触面或碰撞体不平；
- 滑动摩擦不足；
- 夹爪松手时仍给物体侧向速度；
- 接触过软导致持续穿透修正；
- 参数过硬或扭转摩擦过大，导致 MuJoCo 数值不稳定。

应先让轨迹在接触面上方约 0～1 mm 释放，再逐步调整滑动摩擦。不要一次把 `solref`、`solimp` 和三种摩擦都调到极端值。

## 三、注册场景和对象变体

新增场景至少涉及三个位置。

### 3.1 场景 XML 映射

在 [tasktol/simulation/loader.py](../tasktol/simulation/loader.py) 的 `_SCENE_INCLUDES` 中增加：

```python
_SCENE_INCLUDES["Example Scene"] = "assets/objects/example_scene/model.xml"
```

`load_scene_model(scene_name, robot_uid)` 会只保留当前场景需要的 include、对象变体和机器人模型，避免把所有资产同时编译进一个运行实例。

### 3.2 SceneManager 注册

在 [tasktol/simulation/scenes.py](../tasktol/simulation/scenes.py) 中完成：

1. 将场景加入 `SceneManager.NAMES`；
2. 在 `_SEEDED_VARIANTS` 声明每个 seed 可选择的 body 组合；
3. 在 `_OBJECTS` 为每个 body 声明所属场景和可选名义 qpos。

一个 variant 是“一次任务中必须同时出现的一组对象”，不是单个对象列表。例如充电头插入任务的 variant 同时包含一类插排和一个充电头；方块堆叠任务的 variant 同时包含三个方块和纸片。

```python
_SEEDED_VARIANTS["Example Scene"] = (
    ("example_object_small", "example_target_small"),
    ("example_object_large", "example_target_large"),
)
```

没有 free joint 的固定 body 也需要注册，SceneManager 才能正确控制其可见性和碰撞开关。

## 四、实现可复现随机化

对象随机化位于 [tasktol/simulation/randomization/objects.py](../tasktol/simulation/randomization/objects.py)。

### 4.1 两种实现方式

- 普通独立物体：复用通用 footprint、桌边、可达域和最小间距采样；
- 有特殊约束的任务：实现 `_apply_<scene>_layout(...)`，并在 `apply()` 中分派。

特殊随机化适合以下情形：

- 插孔与待插物体必须匹配；
- 多个对象必须一起平移；
- 容器只能出现在桌面两侧；
- 纸片随机但抓取源位置固定；
- 三个方块位置固定，但初始 yaw 各自独立随机。

### 4.2 seed 规则

- `seed == -1`：使用名义场景，不做域随机化；
- `seed >= 0`：同一个 seed 必须生成完全相同的 variant、位置、姿态和环境参数；
- 不同随机域使用独立 stream ID，避免新增灯光随机项后改变对象布局；
- 位置、yaw、颜色和 variant 应分别记录到返回的 `RandomizedObjectLayout`。

随机布局完成后必须调用 `mujoco.mj_forward`。数据采集还会先让场景自由稳定一段时间，再从稳定后的 `data.xpos`、`data.xmat` 生成轨迹。

### 4.3 随机化不等于无限制采样

随机样本至少要经过：

- 桌边裕量检查；
- Panda 平面可达域检查；
- 对象 footprint 间距检查；
- 任务特定的朝向、组合和区域检查；
- 必要时的 IK 或碰撞可行性筛选。

规则应尽量简单，但必须排除明显无解、末端姿态不合理或必然碰撞的样本。

## 五、注册任务名称与自然语言

在 [tasktol/tasks/catalog.py](../tasktol/tasks/catalog.py) 定义稳定任务常量：

```python
EXAMPLE_TASK = "Place the example object"
```

随后：

- 在 `PresetTaskExecutor.TASKS_BY_SCENE` 中建立场景到任务菜单的映射；
- 在 [tasktol/data/instructions.py](../tasktol/data/instructions.py) 添加任务说明和等价自然语言指令；
- 如果任务有特殊容差，在 `tasktol/tolerance/annotations.py` 和反事实搜索入口中加入任务规则。

## 六、生成自动抓取与操作轨迹

规划器放在：

```text
tasktol/tasks/planning/<task_name>.py
```

并提供类似接口：

```python
class ExampleTaskPlanner:
    def plan(
        self,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
        limits: MotionLimits,
    ) -> tuple[TaskFrame, ...]:
        ...
```

### 6.1 TaskFrame 是绝对参考轨迹

[tasktol/tasks/planning/types.py](../tasktol/tasks/planning/types.py) 中的 `TaskFrame` 包含：

```python
TaskFrame(
    position=<世界/基座坐标系绝对位置>,
    rotation=<3x3 绝对旋转矩阵>,
    gripper_closed=<夹爪目标状态>,
    phase=<便于显示和调试的动作段名称>,
)
```

自动轨迹生成时读取稳定后的真实对象位姿，不应把 XML 名义位置重新写死到规划器中：

```python
center = data.xpos[body_id].copy()
rotation = data.xmat[body_id].reshape(3, 3).copy()
target = data.site_xpos[target_site_id].copy()
```

### 6.2 优先复用几何动作原语

[tasktol/tasks/planning/pick_place.py](../tasktol/tasks/planning/pick_place.py) 已提供：

- `PickBox`、`PickCylinder`、`PickSphere`；
- `PlaceOnPlate`；
- `append_blended_motion`；
- `append_dwell`；
- 机器人对应的夹爪垂直包络计算。

典型抓取流程为：

1. 打开夹爪；
2. 在物体上方同时完成位置和必要姿态对齐；
3. 竖直下降到抓取位置；
4. 短暂保持，等待控制器收敛；
5. 闭合夹爪并等待接触建立；
6. 抬升到安全高度；
7. 高空转移或操作；
8. 接近目标面；
9. 释放；
10. 必要时撤离和等待物体稳定。

轨迹速度由 `MotionLimits` 约束，`append_blended_motion` 使用平滑时间曲线，避免每个中间点都停顿。UI 中的速度倍率由 `rate_scaled_trajectory_action()` 实时作用于预计算动作流，夹爪控制速度也应使用同一倍率语义。

### 6.3 抓取位置必须考虑夹爪碰撞包络

抓取点不能简单等于物体中心。需要同时满足：

- 手指有效接触区覆盖物体；
- 指尖不会碰桌面；
- 抓取位置尽量位于物体中远端，为插入或放置留出空间；
- 抬升和转移时物体不会碰手腕、桌面或目标容器；
- 放置时指尖不会先撞到底层物体。

`grasp_height_bias_m` 可用于微调，但应根据夹爪几何包络设置，不能通过大偏置让手指失去有效接触。

### 6.4 姿态规划必须维护刚性抓取关系

若物体最终必须与目标方向对齐，不能直接把夹爪设为目标姿态。应记录抓取瞬间物体相对夹爪的旋转：

```python
R_go = R_grasp.T @ R_object
R_gripper_place = R_object_goal @ R_go.T
```

这样执行到 `R_gripper_place` 时，物体姿态才会到达 `R_object_goal`。

正方体、圆柱等具有旋转对称性的对象应枚举等价目标姿态，再选择腕部运动合理且无碰撞的解。例如正方体与正方形纸片对齐时，`0°/90°/180°/270°` 都能让边严格平行，不应为了区分不可观察的边身份强迫手腕多转 180°。

### 6.5 简单规则优先，但要保留最低限度可行性

本项目的预设脚本主要用来提供基本合理轨迹和容差实验基线，不追求把所有任务都规划到全局最优。推荐顺序是：

1. 少量任务特定抓取姿态；
2. 几何生成直接轨迹；
3. 末端姿态、桌边、IK 和碰撞过滤；
4. 对确实需要绕障的任务，再对少量候选运行 CPU RRTConnect 等路径规划；
5. 只在多个可行候选之间用轨迹代价选解。

不要引入无法解释的长期累计“运动规划变量”。任务执行所需状态应来自当前场景、当前动作积分目标和控制器本身。

## 七、离线转换为实时 6+1 动作

规划器先生成完整绝对 `TaskFrame` 序列。`PresetTaskExecutor.start()` 随后调用 [compile_task_actions](../tasktol/tasks/planning/presets.py)，在任务开始前一次性转换为动作：

```text
Δp_k = p_k - p_(k-1)
Δr_k = Log(R_(k-1)^T R_k)
g_k  = +1（闭合）或 -1（打开）
action_k = [Δx, Δy, Δz, Δrx, Δry, Δrz, g]
```

其中旋转增量是 SO(3) 旋转向量，不是欧拉角差分。

这一步是项目的重要边界：

- 单子任务轨迹在该子任务开始前完成；多子任务只规划当前段；
- 实时循环每个 10 Hz 时间步只取一个 6+1 增量动作；
- 不在运行中用优化器输出反向改写后续预设动作；
- 子任务结束时以当前已接受的优化目标为新名义零点，清空容差历史和
  release 偏置，再根据实时场景规划下一段；这不会命令机械臂回归旧目标；
- `peek_rate_scaled_trajectory_actions()` 只预览未来动作，不消费动作流。

## 八、实时目标维护与控制器执行

实时控制位于 [tasktol/teleop/app.py](../tasktol/teleop/app.py)，数据采集的对应实现位于 [tasktol/data/collector.py](../tasktol/data/collector.py)。

每个 10 Hz 控制步执行：

```python
target.position += action[:3]
target.rotation = target.rotation @ rotation_matrix(action[3:6])
```

名义目标位姿只能由动作积分得到：

- 位置严格累计预设位置增量；
- 姿态严格累计预设旋转增量；
- 不读取 FK 结果更新目标；
- 不读取上一帧求解器结果更新名义目标；
- 实际 EE 位姿只用于状态观测、误差计算和控制器反馈。

因此不会产生“每步把优化误差继续积分进目标”的累计漂移，也不会在阶段结束时把此前容差一次性加回预设姿态。

控制器接收当前名义目标和容差约束，计算新的关节目标。关节目标随后在 MuJoCo 物理频率内插值执行。正式运行时使用单步 constrained IPOPT；DLS 已删除，操作空间阻抗控制不参与正式链路。

### 8.1 容差如何介入

容差不修改预设动作本身。它改变的是控制器对旋转目标各轴的约束：

- Specific 轴必须跟踪名义姿态；
- Ranged 轴允许优化器在任务容差范围内选择姿态；
- 位置轴目前保持 Specific；
- Grasp 与 Release 默认全部 Specific；
- Pre-grasp 与 Post-grasp 可按任务分别配置；
- 目标位姿的名义积分与优化器最终选择的执行姿态相互独立。

任务级容差入口在 [tasktol/tolerance/annotations.py](../tasktol/tolerance/annotations.py)。正式标注由 `label_franka_nominal_dsp.py` 调用最新连续联合 PRE/POST DSP 贝叶斯搜索；任务声明的阶段和轴通过共享 tolerance context 提供。

## 九、把规划器接入任务执行器

在 [tasktol/tasks/planning/presets.py](../tasktol/tasks/planning/presets.py) 中：

1. 导入任务常量和规划器；
2. 在 `TASKS_BY_SCENE` 注册菜单；
3. 在 `start()` 根据场景和任务构造规划器；
4. 生成 `self.frames`；
5. 调用 `_compile_actions(current_position, current_rotation)`；
6. 初始化 index、速度 credit 和夹爪状态。

最小接入形式：

```python
self.frames = list(ExampleTaskPlanner(
    self.model, self.handles,
).plan(data, current_position, current_rotation, motion_limits))
self._compile_actions(current_position, current_rotation)
self.index = 0
self.active = True
```

规划失败应抛出明确错误，例如对象缺失、没有可行抓取姿态或目标超出工作空间，而不是生成包含 NaN 的轨迹。

## 十、实现权威成功判定

评估器放在：

```text
tasktol/tasks/evaluation/<task_name>.py
```

并实现 [TaskEvaluator](../tasktol/tasks/evaluation/types.py) 协议：

```python
success: bool
should_abort: bool
observe_contacts(data, frame_index, time_s)
observe_frame(data, gripper_closed, frame_index, time_s)
result(executor_finished, timed_out)
```

### 10.1 两种观测频率

- `observe_contacts()`：每个 MuJoCo 物理步调用，不能漏掉短暂碰撞；
- `observe_frame()`：每个 10 Hz 动作帧调用，检查任务状态、速度、姿态和阶段性子目标。

### 10.2 成功必须来自物理状态

不能使用以下条件单独判成功：

- 轨迹脚本已经播放结束；
- 末端目标到达；
- 夹爪发送过闭合指令；
- 视觉上看起来接近；
- 规划器认为自己已经放好。

应根据任务组合物理谓词。例如抓取放置任务通常要求：

- 两侧手指都曾与目标物体建立接触；
- 物体曾离开初始支撑面；
- 物体中心或完整 footprint 位于目标区域；
- 物体高度、姿态和顺序正确；
- 目标支撑接触真实存在；
- 夹爪已完全释放且不再接触物体；
- 线速度和角速度连续若干帧低于阈值；
- 没有机器人—桌面、非手指—物体、自碰撞等禁止接触；
- 执行器已经到达允许结束的位置。

按钮任务则应直接读取滑动 joint 的最大行程，例如达到总行程的 80%，而不是用指尖目标位置代替按钮实际位移。

### 10.3 稳定性不要错误锁存

“曾经稳定一帧”不等于最终稳定。对于堆叠和放置任务，应维护连续稳定计数：

```python
self._stable_count = self._stable_count + 1 if valid else 0
self._success = self._stable_count >= required_frames
```

如果物体之后滑动、倾倒或离开区域，计数必须归零。只有按键已实际按下、旋钮已达到角度等不可逆或任务允许锁存的事件，才适合保存历史最大值。

### 10.4 碰撞规则要按任务明确列出

评估器应把 body 集合划分为：

- robot bodies；
- finger bodies；
- manipulated objects；
- target/device bodies；
- table bodies。

手指接触目标物体通常允许；机械臂其他 link 接触物体、桌面或设备通常禁止。物体与目标容器、堆叠物体之间的预期接触必须允许。

## 十一、注册评估器

在 [tasktol/tasks/registry.py](../tasktol/tasks/registry.py) 的 `_EVALUATOR_FACTORIES` 中建立唯一映射：

```python
(
    "Example Scene",
    EXAMPLE_TASK,
): ExampleTaskEvaluator,
```

数据采集、OpenPI benchmark 和反事实试验都调用 `create_task_evaluator()`。因此成功定义只维护一份，不能在 collector、benchmark 和 UI 中各写一套不同标准。

## 十二、阶段与数据标注

真实阶段由 [PhaseClassifier](../tasktol/tasks/phases.py) 根据两侧手指位置、运动、对称性和夹爪命令识别：

1. `pregrasp`：稳定张开；
2. `grasp`：闭合或接触建立过程；
3. `postgrasp`：稳定夹持且保留非零开口；
4. `release`：打开和物体释放过程。

规划帧中的 `phase` 字符串主要用于 UI 状态和动作段说明；数据集中的标准四阶段来自实际夹爪观测，不应仅靠脚本标签伪造。

采集完成后，`annotate_box_phases()` 按阶段 run 生成：

- stage target pose；
- tolerance frame；
- rotation tolerance profile；
- 每一帧对应的 stage annotation ID。

多次抓取任务会产生多组 Pre-grasp、Grasp、Post-grasp、Release run，每组都独立标注。

## 十三、测试要求

每个新场景建议增加一个独立测试文件：

```text
tests/test_<task_name>.py
```

至少覆盖以下层级。

### 13.1 模型测试

- `load_scene_model(scene, robot)` 可以成功编译；
- body、geom、site、joint 名称都存在；
- 尺寸、颜色、质量、joint range 正确；
- 视觉贴纸无碰撞；
- 插孔有内壁和底；
- 按钮顶面有碰撞；
- 不同机器人模型能加载时，桌面与对象高度保持一致。

### 13.2 随机化测试

- 同 seed 完全复现；
- 多 seed 能覆盖所有 variant；
- 随机位置不越桌边、不重叠且处于可达域；
- yaw 和颜色范围正确；
- 绑定对象保持正确相对关系；
- `seed=-1` 返回名义布局。

### 13.3 规划与动作测试

- 轨迹非空且所有数值有限；
- 抓取、闭合、抬升、操作、释放顺序正确；
- 速度不超过 `MotionLimits`；
- `len(frames) == len(actions)`；
- 将全部 6D 增量积分后能精确恢复最后一个 TaskFrame；
- 随机 yaw 下抓取姿态和目标姿态仍合理；
- 对称对象选择最近的等价姿态，不生成无意义的大角度腕转。

### 13.4 评估器测试

- 正确终态成功；
- 未抓到、未抬升、未释放、放错区域、姿态错误、顺序错误失败；
- 短暂满足后再次滑动不会保持成功；
- 允许接触不误报；
- 禁止接触能立即记录首个 `CollisionEvent`；
- `termination_reason` 能区分 timeout、planner incomplete、collision 和任务条件失败。

### 13.5 完整闭环测试

用真实控制器执行多个代表 seed：

```powershell
uv run python -m pytest tests/test_example_task.py -q
```

也可以直接调用反事实 runner 做无容差名义试验：

```python
result = run_counterfactual_trial(CounterfactualTrialSpec(
    scene="Example Scene",
    task=EXAMPLE_TASK,
    robot_uid="panda",
    seed=0,
    angle_deg=0,
    maximum_frames=900,
))
assert result.success, result.as_dict()
```

不要只测试 `seed=-1`。至少选择能够覆盖全部模型尺寸、主要 yaw 区间和布局分支的 seed。

## 十四、运行与采集

启动指定场景：

```powershell
uv run python main.py --scene "Example Scene"
```

在 UI 中选择任务并执行预设轨迹。先检查：

- 主相机与腕部相机视野；
- 初始物体是否稳定；
- 抓取时是否碰桌；
- 放置或插入时是否有停顿和跳变；
- 速度倍率是否同时影响轨迹和夹爪；
- UI 默认容差是否符合实验要求；
- 任务完成后评估器状态是否与实际物理结果一致。

采集成功轨迹：

```powershell
uv run python collect_dataset.py --scene "Example Scene" --task "Place the example object" --episodes 10
```

collector 会：

1. 选择机器人与 seed；
2. 加载单场景模型；
3. 随机化并等待物体稳定；
4. 从稳定状态生成首个子任务轨迹，后续段在各自边界按实时状态生成；
5. 将当前子任务离线转换为 6+1 动作；
6. 每帧积分名义目标并运行单步 constrained IPOPT；
7. 每个物理步记录接触，每个动作步记录状态；
8. 调用同一个权威评估器；
9. 成功轨迹进入正式数据集，失败轨迹进入 `failed_episodes`；
10. 写入视频、动作、状态、阶段、容差和优化器诊断。

## 十五、推荐的实现顺序

按以下顺序开发，最容易定位问题：

1. 先做一个固定名义模型，不加随机化；
2. 编译 XML，并手动查看视觉和碰撞；
3. 注册场景和单一 variant；
4. 实现最简单的几何轨迹；
5. 实现权威评估器；
6. 跑 `seed=-1` 完整闭环；
7. 加入一个随机维度并测试；
8. 逐步加入尺寸、颜色、位置和 yaw 组合；
9. 加入容差配置与反事实搜索；
10. 最后再优化速度、UI 展示和大批量数据采集。

## 十六、提交前检查表

- [ ] XML 可编译，视觉与碰撞均已人工检查；
- [ ] `scene.xml` 和 `_SCENE_INCLUDES` 已注册；
- [ ] `SceneManager.NAMES`、`_SEEDED_VARIANTS`、`_OBJECTS` 已注册；
- [ ] 随机化可复现且不会生成明显无解布局；
- [ ] 任务常量和自然语言指令已添加；
- [ ] 规划器从当前 `data` 读取真实对象位姿；
- [ ] 绝对 TaskFrame 已离线转换为 6+1 增量；
- [ ] 名义目标仅由动作积分维护；
- [ ] 速度倍率能作用于实时预设轨迹和夹爪；
- [ ] 容差阶段与轴符合任务规则；
- [ ] 评估器基于物理状态，并检查释放、稳定与禁止碰撞；
- [ ] 评估器已注册到唯一 registry；
- [ ] 名义 seed 和多个随机 seed 均完成闭环测试；
- [ ] 临时 XML、日志、视频和数据集未进入 Git 提交。

完成上述步骤后，一个新任务就能同时用于交互式执行、自动数据采集、容差标注、控制器对比、OpenPI benchmark 和统一成功率统计。
