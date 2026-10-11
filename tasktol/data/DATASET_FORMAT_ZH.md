# TaskTol-VLA 数据集格式说明书

本文档说明当前采集器生成的数据集格式。当前格式版本为 **schema 7.0**，数据集发布版本为 **4.0**，生成器版本为 **3.0.0**。本文以 `Blocks / Blue block -> plate` 为例；其他任务应保持相同的层级与字段语义，仅替换任务定义、语言指令、容差规则和成功判据。

## 1. 格式设计目标

当前格式面向三类用途：

1. VLA 模型训练：提供双 RGB 观测、机器人状态、7 维动作和自然语言指令。
2. TaskTol 容差学习：提供抓放阶段、阶段目标姿态、容差坐标系和六维分方向旋转容差。
3. Benchmark 与诊断：提供任务成功、失败原因、碰撞、子目标以及优化器诊断数据。

数据分为任务级、轨迹级和帧级三层。多个 episode 共享的定义只保存在任务目录中；每条轨迹只保存随机化结果、执行结果和逐帧数据，避免重复。

## 2. 目录结构

```text
datasets/
├─ panda/
│  └─ blocks_blue_block_to_plate/
│     ├─ task_metadata.json
│     ├─ instructions.json
│     ├─ manifest.json
│     ├─ episode_0000_seed_-1/
│     │  ├─ main_rgb.mp4
│     │  ├─ wrist_rgb.mp4
│     │  └─ trajectory.json
│     ├─ episode_0001_seed_123456789/
│     │  └─ ...
│     └─ failed_episodes/
│        ├─ manifest.json
│        └─ attempt_.../
│           ├─ main_rgb.mp4
│           ├─ wrist_rgb.mp4
│           └─ trajectory.json
├─ xarm7/
│  └─ blocks_blue_block_to_plate/
│     └─ ...
└─ ur5e/
   └─ blocks_blue_block_to_plate/
      └─ ...
```

第一层按机器人 `uid` 分类，第二层按任务分类。同一任务在不同机器人上的 episode、相机标定、Home 轴角参考和关节轨迹互不覆盖。未传入 `--output` 时，采集器自动使用 `datasets/<robot_uid>/<task_slug>/`；显式传入 `--output` 时，该路径仍被视为完整的任务目录。

各文件职责如下：

| 文件 | 层级 | 作用 |
|---|---|---|
| `task_metadata.json` | 任务级 | 格式版本、任务身份、动作约定、相机标定、控制器配置、容差配置和成功判据 |
| `instructions.json` | 任务级 | 同一任务的等效英文自然语言指令 |
| `manifest.json` | 任务级 | 成功 episode 的索引和最近一次采集摘要 |
| `main_rgb.mp4` | episode | 主视角 RGB 视频 |
| `wrist_rgb.mp4` | episode | 腕部视角 RGB 视频 |
| `trajectory.json` | episode | episode 元数据、阶段注释和逐帧轨迹 |
| `failed_episodes/manifest.json` | 失败归档 | 失败尝试索引；失败数据不进入训练主清单 |

## 3. 任务级元数据 `task_metadata.json`

### 3.1 身份与版本

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema_version` | string | 数据结构版本，当前为 `7.0` |
| `dataset_release_version` | string | 数据集发布版本，当前为 `4.1` |
| `generator.name` | string | 生成器名称 |
| `generator.version` | string | 生成器代码版本 |
| `generator.mujoco_version` | string | 采集所用 MuJoCo 版本 |
| `scene` | string | 场景注册名，例如 `Blocks` |
| `task_id` | string | 稳定的内部任务标识 |
| `task_name` | string | 英文任务名，不带句末标点 |
| `instruction_file` | string | 指令文件名，当前为 `instructions.json` |
| `frequency_hz` | number | 状态、动作和视频的共同频率，当前为 10 Hz |

`robot` 描述该任务目录使用的机械臂：

| 字段 | 含义 |
|---|---|
| `robot.uid` | `panda`、`xarm7` 或 `ur5e` |
| `robot.name` | 机器人展示名称 |
| `robot.arm_dof` | 真实机械臂自由度；Panda/xArm7 为 7，UR5e 为 6 |
| `robot.joint_names` | 真实关节名称，不包含补齐维 |
| `robot.joint_state_dimension` | 数据集关节状态固定维数，当前恒为 7 |
| `robot.joint_state_padding` | 补齐规则；UR5e 在 6 个真实关节后追加一个恒为 0 的占位维 |

读取程序应首先检查 `schema_version`，不能把其他 schema 的文件静默当作 7.0 解析。复现实验时还应同时记录发布版本、生成器版本和 MuJoCo 版本。

### 3.2 动作定义

`action_format.dimension` 固定为 7，逐帧 `action` 的顺序为：

```text
[dx, dy, dz, dRx, dRy, dRz, gripper]
```

| 分量 | 坐标系 | 单位 | 语义 |
|---|---|---|---|
| `dx,dy,dz` | 当前机器人基座系 | m | 当前名义目标到下一名义目标的位置增量 |
| `dRx,dRy,dRz` | 当前机器人基座系 | rad | 相邻名义目标之间、用于左乘的相对旋转向量 |
| `gripper` | 无 | 无量纲 | `-1` 为打开，`+1` 为关闭 |

旋转动作满足：

```text
dR = Log(R_nominal(t+1) · R_nominal(t)^T)
```

因此旋转动作是基座系增量，通过 `R(t+1) = Exp(dR) · R(t)` 左乘更新；它仍然是相对动作，不是基座系绝对姿态。夹爪分量是离散目标命令，不是夹爪位移增量。若 UI 选择末端系遥操作，输入适配层会先将旋转向量转换到基座系，再交给该统一接口。

### 3.3 阶段定义

`phase_labels` 当前固定为：

| 文件值 | 展示名称 | 含义 |
|---|---|---|
| `pregrasp` | Pre-grasp | 抓取前：夹爪完全打开并稳定 |
| `grasp` | Grasp | 夹爪关闭、接触建立过程；旋转容差固定为 0 |
| `postgrasp` | Post-grasp | 抓取后：夹爪稳定且保留非零开度，表示夹持物体 |
| `release` | Release | 夹爪打开和物体释放过程；旋转容差固定为 0 |

阶段由实际对称手指位置和夹爪命令共同判定，而不是只看命令符号。

### 3.4 旋转表示

绝对姿态统一存为三维旋转向量（axis-angle/rotation vector）：

```text
r = theta · axis,       R = Exp([r]x)
```

相关绝对姿态均位于 Franka 基座系，单位为 rad，包括：

- `ee_state.rotation_vector_base_rad`
- `nominal_target_pose.rotation_vector_base_rad`
- `stage_target_pose.rotation_vector_base_rad`
- `tolerance_frame_code` 使用二维 `[cos(phi), sin(phi)]`，不是旋转向量

旋转向量存在 `2π` 等效分支。当前格式使用时间连续化策略：episode 第一帧以 Franka Home 姿态 `[π, 0, 0]` 为分支参考，此后每帧选择与前一帧最近的等效 `2π` 分支。实际末端姿态还会对齐当前名义目标的分支。这可避免姿态在 `+π/-π` 附近无物理原因地跳变。

注意：连续旋转向量可能超出主值区间，消费者不要把每帧重新压回 `[-π,π]`。如需旋转矩阵，应直接通过指数映射重建。相机外参例外，使用 `wxyz` 顺序的四元数。

### 3.5 视频与相机标定

`video` 描述两个同步 RGB 流：

- `main_rgb.mp4`
- `wrist_rgb.mp4`

当前编码为 H.264、`yuv420p`、10 fps。分辨率由采集参数决定，宽高必须为偶数且为 4:3。

`camera_calibration` 保存任务不变的名义标定：

| 字段 | 含义 |
|---|---|
| `camera_frame_convention` | 相机系约定：`+X right, +Y up, -Z optical axis` |
| `quaternion_order` | 外参四元数顺序，当前为 `wxyz` |
| `main_rgb` / `wrist_rgb` | 两个相机各自的参数 |
| `resolution` | `[width, height]` |
| `intrinsics.fx/fy/cx/cy` | 像素内参 |
| `intrinsics.fovy_deg` | MuJoCo 垂直视场角 |
| `distortion` | 当前为理想针孔模型，无畸变 |
| `nominal_pose_parent` | 相机相对父 body 的名义位置和四元数 |

MuJoCo 当前使用方形像素，因此 `fx=fy`。每个 episode 的主相机域随机化偏移不写回任务级名义外参，而保存在该 episode 的 `domain_randomization` 中；腕部相机使用固定标定。

### 3.6 控制器与优化目标

`controller` 记录演示生成时使用的控制方法。当前演示使用单步
constrained IPOPT，六个笛卡尔轴全部设为 Specific，不在数据采集控制
过程中释放旋转容差。当前优化目标固定为三项：

- `Δq²` 关节增量平方项；
- conditioning safeguard，当前暂时禁用，默认权重为 `0.0`；指标仍可用于诊断，
  但不进入正式控制目标；
- 名义动作 EMA 缩放的本周期额外容差释放项，默认权重为 `1`
  （全 Specific 数采中结构性为零）。

加速度和 jerk 只作为评测指标，不参与优化。

`objective_weights` 中保存真实权重。逐帧 `optimizer` 只是诊断结果，不是 VLA 的监督动作。

### 3.7 任务级容差定义

`annotation.rotation_tolerance_profiles_rad` 保存任务级六维分方向旋转容差，顺序固定为容差坐标系中的 `[Rx负向, Rx正向, Ry负向, Ry正向, Rz负向, Rz正向]`。这里的三个坐标是容差系中的固定轴 XYZ/RPY 角：依次绕固定 X、固定 Y、固定 Z 轴作用；若记为 `[roll, pitch, yaw]`，组合矩阵为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。因此多轴容差是同一个有序欧拉角坐标图上的联合边界，不是旋转向量三个分量的独立裁剪。六个数均保存非负绝对值，单位为弧度；负向的实际下界由读取端取相反数。当前长方体任务为：

机器可读的顺序同时写入 `annotation.rotation_tolerance_profile_order`，其值固定为 `["rx_negative", "rx_positive", "ry_negative", "ry_positive", "rz_negative", "rz_positive"]`；`annotation.rotation_tolerance_coordinate_convention="fixed_axis_xyz_rpy"` 和 `annotation.rotation_tolerance_composition="Rz(yaw) @ Ry(pitch) @ Rx(roll)"` 明确记录坐标约定，`annotation.rotation_tolerance_value_encoding` 明确记录绝对值编码规则。

```json
{
  "pregrasp":  [0.0, 0.0, 0.5235987756, 0.5235987756, 0.0, 0.0],
  "grasp":     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "postgrasp": [0.0, 0.0, 0.0, 0.0, 0.7853981634, 0.7853981634],
  "release":   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}
```

即 Pre-grasp 阶段允许 `Ry ∈ [-30°, +30°]`，Post-grasp 阶段允许 `Rz ∈ [-45°, +45°]`；Grasp 和 Release 全部严格跟踪。六个值必须大于等于 0；同一轴的负向、正向幅值都为 0 时必须严格跟踪。两个方向的幅值相互独立，因此该格式也能直接表达非对称容差。这里保存的是旋转容差，平移容差尚未纳入当前 schema。

### 3.8 成功判据

`success_evaluation` 给出任务判定所需的稳定帧数、速度阈值、盘边缘余量以及物体倾倒阈值。判定来自 MuJoCo 特权状态和物理接触，属于评测/筛选信息，不应作为策略输入。普通碰撞只作为诊断记录，不再单独否决任务成功；可倾倒的非目标物超过倾角阈值时才会失败。

## 4. 自然语言指令 `instructions.json`

示例：

```json
{
  "task_id": "Blue block -> plate",
  "instructions": [
    "Place the blue block on the red plate",
    "Move the rectangular block onto the plate"
  ]
}
```

要求：

- 至少包含一条指令。
- 使用英文，含义必须在当前场景中无歧义。
- 不带句末句号或其他结尾标点。
- episode 按 `episode_index % instruction_count` 循环选择，并将 `instruction_index` 和解析后的字符串同时写入 episode。

`overwrite` 会覆盖旧 episode 和 manifest，但保留人工维护的 `instructions.json`；`append` 会读取并继续使用它。

## 5. 成功轨迹索引 `manifest.json`

核心结构：

```json
{
  "schema_version": "7.0",
  "task_metadata_file": "task_metadata.json",
  "instruction_file": "instructions.json",
  "episode_count": 5,
  "last_operation": {
    "mode": "overwrite",
    "workers": 5,
    "episodes_added": 5,
    "failed_attempts": 0,
    "total_attempts": 5
  },
  "episodes": [
    {
      "episode_index": 0,
      "seed": -1,
      "path": "episode_0000_seed_-1",
      "frames": 184,
      "instruction_index": 0,
      "instruction": "Place the blue block on the red plate",
      "success": true,
      "termination_reason": "success"
    }
  ]
}
```

`episodes` 只包含成功且可用于训练的轨迹，并按 `episode_index` 排序。`last_operation.workers` 是本次实际并发 worker 数，而非一定等于命令行参数。`last_operation.status` 可为 `in_progress`、`complete` 或 `exhausted`；同时记录目标新增数、实际新增数以及尝试上限。采集器会在每条成功或失败结果完成后原子更新该文件，因此中断不会丢失已完成轨迹的索引。

## 6. Episode 文件 `trajectory.json`

顶层包含三部分：

```json
{
  "episode": {},
  "stage_annotations": [],
  "trajectory": []
}
```

### 6.1 `episode` 元数据

| 字段 | 含义 |
|---|---|
| `instruction_index` | 本 episode 选择的指令编号 |
| `instruction` | 已解析的完整指令文本 |
| `seed` | 随机种子；`-1` 为无随机化名义场景 |
| `episode_index` | 任务目录内的成功 episode 编号 |
| `frame_count` | 逐帧记录数量，也应等于两段视频的帧数 |
| `frame_filter` | 原始控制帧数、删除帧数及采集时空帧过滤规则 |
| `domain_randomization` | 本 episode 实际采用的环境随机化结果 |
| `result` | 成功、失败、碰撞和最终几何/动态判据 |

`domain_randomization` 当前包括：

- `table_offset_m`：桌面三维平移偏移。
- `front_camera_local_translation_m`：主相机局部平移偏移，三轴默认标准差均为1cm，截断到半径2.5cm的球内。
- `front_camera_local_angles_deg`：自动构图后的残余角度扰动，tilt 两轴各 ±2°、roll ±1°；不包含 look-at 或构图补偿。
- `front_camera_framing_angles_deg`：相对于 look-at 朝向的自动构图补偿角，独立于随机扰动；不改变视场、位置或采样的 roll。
- `front_camera_tabletop_visible_fraction_before`／`after`：构图前后落在视锥内的物理桌面面积比例（0–1），不计算机械臂或物体的遮挡；没有桌面／相机时为 `null`。
- `front_camera_tabletop_visible_fraction_reference`：原始／校准相机与未随机化桌面的基准入画比例；只补偿相对该基准的覆盖损失，不改善初始构图自带的裁切。
- `lighting_brightness`：各灯光实际亮度。
- `object_layout.minimum_clearance_m`：物体布局最小间距。
- `object_layout.placements`：绑定物体组、XY 锚点和绕 Z 轴偏航角。

种子 `-1` 固定为名义环境；其他 seed 是唯一的无符号 32 位整数。相同代码、依赖版本和 seed 下应得到相同的随机化结果。为了长期复现，应同时保留任务元数据中的生成器和 MuJoCo 版本。

`result` 包括：

- `success` 与 `termination_reason`
- 抓住、抬起、到达目标、释放、放置、稳定等 `subgoals`
- 位置、有效高度、释放、稳定帧、线速度、角速度等 `final_conditions`
- 首次诊断碰撞，若无则 `collision=null`；碰撞本身不否决成功
- 非目标物倾倒事件，若无则 `knocked_over=null`
- 当前任务的 `final_block_plate_xy_error_m`

碰撞记录包含数据集相对的 `frame_index`、`time_s`、body、geom 和碰撞类别。预录制稳定阶段不计入 episode 时间。倾倒记录包含物体名称、倾角和判定阈值。

### 6.2 `stage_annotations`

容差三件套不会在每帧重复，而是集中存放：

```json
{
  "id": 0,
  "source_phase": "pregrasp",
  "stage_target_pose": {
    "position_m": [0.50, -0.20, 1.01],
    "rotation_vector_base_rad": [3.05, 0.74, 0.0]
  },
  "tolerance_frame_code": [0.8776, 0.4794],
  "rotation_tolerance_profile": "pregrasp"
}
```

三件套的解析方式为：

1. 阶段目标姿态：`stage_target_pose`。
2. 容差坐标系 heading：`tolerance_frame_code=[cos(phi), sin(phi)]`，以世界重力方向为 Z 轴重建完整 frame。
3. 容差值：用 `rotation_tolerance_profile` 到任务级 `annotation.rotation_tolerance_profiles_rad` 查表，得到 `[Rx负向, Rx正向, Ry负向, Ry正向, Rz负向, Rz正向]` 六个非负幅值。

解析容差值时，应在固定的阶段容差系中使用上述 XYZ/RPY 顺序。`stage_target_pose` 仅保留为离线标注来源；训练监督直接使用二维 `tolerance_frame_code`，不能将 stage target 作为模型输出。

每个连续阶段段生成一条 annotation。阶段目标姿态取该段最后一帧的 `nominal_target_pose`，不是实际 `ee_state`；否则控制器跟踪误差会污染容差标注。

长方体任务的容差系构造规则为：

- Z 轴与世界竖直方向一致。
- Y 轴为阶段目标工具 Y 轴在水平面上的投影。
- X 轴由右手系自然确定。

执行控制时 Grasp 和 Release 均为零容差。数据监督中，Grasp 帧仍保持 `phase="grasp"`，但前半段的 `stage_annotation_id` 指向标准 Pre-grasp annotation，后半段指向标准 Post-grasp annotation；Grasp 不单独生成 annotation。Release 指向自己的零容差 annotation。进入 Post-grasp 时捕获阶段误差偏置；该偏置只修正容差边界误差坐标，并在 Release 完成、进入下一 Pre-grasp 后清零。

### 6.3 逐帧 `trajectory`

单帧示意：

```json
{
  "index": 56,
  "time_s": 5.6,
  "video_frame_index": 56,
  "joint_state": {
    "position_rad": [0.0, -0.7, 0.1, -2.0, 0.0, 1.5, 0.7],
    "velocity_rad_s": [0.0, 0.01, 0.0, -0.02, 0.0, 0.01, 0.0]
  },
  "ee_state": {
    "position_m": [0.50, -0.20, 1.00],
    "rotation_vector_base_rad": [3.05, 0.74, -0.02]
  },
  "gripper_state": {
    "finger_positions_m": [0.04, 0.04],
    "aperture_m": 0.08
  },
  "action": [0.0, 0.0, -0.0017, 0.0, 0.0, 0.0, -1.0],
  "phase": "pregrasp",
  "nominal_target_pose": {
    "position_m": [0.50, -0.20, 0.9983],
    "rotation_vector_base_rad": [3.05, 0.74, 0.0]
  },
  "optimizer": {
    "iterations": 6,
    "cost": 0.0068
  },
  "stage_annotation_id": 0
}
```

字段定义：

| 字段 | 形状/类型 | 说明 |
|---|---|---|
| `index` | int | 从 0 开始的轨迹帧号 |
| `time_s` | float | `index / frequency_hz`，第一帧为 0 |
| `video_frame_index` | int | 两个 MP4 中对应的零基帧号，当前等于 `index` |
| `joint_state.position_rad` | `[7]` | 机械臂关节位置；Panda/xArm7 为 7 个真实关节，UR5e 为 6 个真实关节后补一个 `0` |
| `joint_state.velocity_rad_s` | `[7]` | 机械臂关节速度；UR5e 的最后一维同样恒为 `0` |
| `ee_state.position_m` | `[3]` | 实际末端在基座系的位置 |
| `ee_state.rotation_vector_base_rad` | `[3]` | 实际末端连续旋转向量 |
| `gripper_state.finger_positions_m` | `[2]` | 左右手指关节位置 |
| `gripper_state.aperture_m` | float | 两个手指位置之和，即总开度 |
| `action` | `[7]` | 本观测之后执行的动作 |
| `phase` | string | `pregrasp/grasp/postgrasp/release` 阶段标签 |
| `nominal_target_pose` | pose | 执行该步动作后要求到达的名义目标 |
| `optimizer.iterations` | int | 本步 IK 优化迭代次数，仅诊断 |
| `optimizer.cost` | float | 本步最终优化代价，仅诊断 |
| `stage_annotation_id` | int | 指向顶层 `stage_annotations` 的 `id` |

浮点时间可能出现 JSON 二进制浮点尾差。同步应优先使用整数 `index/video_frame_index`，不要对 `time_s` 做严格相等比较。

## 7. 最重要的时序与因果对齐

当前格式采用标准的 observation-to-action 对齐：

```text
视频帧 i + 状态 i  ──action i──>  下一控制周期的状态
       time=i/10 s                 区间 [i/10,(i+1)/10)
```

每个原始 10 Hz 控制步的顺序是：

1. 取得预定义专家轨迹的下一名义目标并计算 `action[i]`。
2. 在动作尚未执行前生成当前关节、末端、夹爪状态候选记录。
3. 按相邻原始帧判定空帧；仅对保留帧写入候选记录和两张 RGB 图像。
4. 求解 IK，并在后续 100 ms 内以 MuJoCo 高频控制执行该动作。
5. 进入下一原始控制步。

因此 `trajectory[i]`、`main_rgb` 第 i 帧、`wrist_rgb` 第 i 帧共同组成 `observation[i]`，监督标签是同一 JSON 记录中的 `action[i]`。

首个原始帧始终保留。后续帧仅在以下条件同时成立时删除：当前位姿动作前
6 维严格为零、相对上一原始帧的最大关节位置变化不超过 `0.002 rad`、
夹爪开度变化不超过 `0.0001 m`，且夹爪动作与上一原始帧相同。判定始终
比较相邻原始帧，即使上一原始帧也被删除。保留帧会重新连续编号，
`time_s=index/10`；因此这是用于训练和视频同步的紧凑时间，不表示过滤前
的绝对仿真时长。具体源帧数、删除数和阈值记录在 `episode.frame_filter`。

其他边界规则：

- 录制前先让夹爪完全打开并稳定 1 秒，这部分不写入数据集。
- 规划器开头的静止帧会被删除，所以第 0 帧必须已有非零笛卡尔动作。
- 抓取和释放期间允许 6D 位姿动作为零，因为夹爪动作仍然有效。
- 任务在最后一个打开动作物理执行完、双指到达最大开度后立即终止，不附加无动作尾帧。
- 因最后一条记录是动作执行前的观测，其 `gripper_state.aperture_m` 可能尚未达到最大值；成功判定是在该动作执行后计算。这不是视频/JSON 错位。
- `frame_count`、`len(trajectory)` 和两个 MP4 的解码帧数必须完全相同。

## 8. 采集、覆盖与并行

基础命令：

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 15
```

默认机器人比例为 `panda:xarm7:ur5e = 1:1:1`。`--episodes` 表示所有机器人合计的成功 episode 数；若总数不能按比例整除，则使用最大余数法进行确定性分配。自定义比例示例：

```powershell
# 总计 15 条：Panda、xArm7、UR5e 各 5 条
uv run python collect_dataset.py --episodes 15

# 总计 20 条：Panda 10 条、xArm7 5 条、UR5e 5 条
uv run python collect_dataset.py --episodes 20 --robot-ratio 2:1:1

# 只生成 xArm7 5 条
uv run python collect_dataset.py --robot xarm7 --episodes 5
```

比例顺序固定为 `Panda:xArm7:UR5e`，允许用 `0` 跳过某种机器人，但不能全部为 0。显式 `--robot` 会覆盖比例设置。

常用参数：

```powershell
# 保留已有成功 episode 并继续追加
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 5 --mode append

# 指定并行进程数；排查问题时建议使用 1
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 15 --bs 10
```

`--episodes` 表示所需的成功 episode 总数，不是尝试次数；`--bs` 表示并发采集进程数。默认模式是 `overwrite`；它删除旧 episode、失败归档和 manifest，但保留人工维护的 `instructions.json`。`append` 要求现有 `task_metadata.json` 与当前配置完全一致；它会优先补齐缺失的 episode 编号，再分配新编号。若旧批次在写出主清单前中断，append 还能从完整的 `episode_*` 目录恢复清单。

Windows 下使用 spawn 多进程。每个采集进程独占 MuJoCo 模型、数据、渲染器、优化器和视频编码器；父进程统一排序结果并写 manifest。单种机器人采集时的实际并发数为 `min(--bs, 分配给该机器人的 episode 数)`。

首次尝试使用 seed `-1`。之后每次尝试使用不重复的随机无符号 32 位 seed。失败轨迹完整转移到 `failed_episodes`，随后用新 seed 补采，直到成功数达到 `--episodes` 或达到 `--max-attempts`。未显式指定上限时，每种机器人默认总尝试数为 `episodes + max(10, ceil(0.30×episodes))`；例如某种机器人分配到 100 条时最多尝试 130 次。

## 9. 训练读取建议

建议的数据读取流程：

1. 读取 `manifest.json`，只遍历其中列出的成功 episode。
2. 读取一次 `task_metadata.json` 和 `instructions.json`。
3. 对 episode 加载 `trajectory.json`，并验证三个帧数一致。
4. 以整数帧号同步两路视频与 JSON。
5. 将当前 RGB、机器人状态和语言作为观测，将同帧 `action` 作为监督目标。
6. 用 `stage_annotation_id` 联结阶段 annotation，再用 profile 名联结任务级容差值。

若转换为 LeRobot，可采用以下映射：

| 当前字段 | 建议 LeRobot 特征 |
|---|---|
| `main_rgb.mp4` | `observation.images.main_rgb` |
| `wrist_rgb.mp4` | `observation.images.wrist_rgb` |
| 关节和夹爪状态 | `observation.state` |
| `action` | `action` |
| `instruction` | task/language 字段 |
| `episode_index/index/time_s` | episode/frame/timestamp |
| `phase` 与解析后的容差三件套 | TaskTol 扩展特征 |

以下字段属于特权标注或诊断信息，默认不应输入 VLA 策略：

- `episode.result`
- 碰撞与成功判据
- `optimizer.cost/iterations`
- 物体真实布局（除非实验明确研究特权信息）

## 10. 数据完整性检查

每条成功 episode 至少应满足：

- `episode.frame_count == len(trajectory)`。
- 两个 MP4 的解码帧数均等于 `frame_count`。
- 每帧 `index == video_frame_index` 且连续递增。
- 每帧 `action` 长度为 7，关节位置/速度长度为 7。
- 每帧均有合法 `stage_annotation_id`。
- annotation 引用的 profile 存在于任务级元数据。
- 第一帧 6D 笛卡尔动作不全为零。
- `episode.result.success == true`，且 manifest 中也为成功。
- 旋转向量相邻帧不应因为 `±π` 分支切换而产生约 `2π` 的非物理突变。
- 指令非空、无歧义，且 episode 中的字符串与 `instruction_index` 对应。

本地可视化命令：

```powershell
uv run python view_dataset.py
```

浏览器工具可同步播放两路 MP4，并按当前视频帧显示空间轨迹、动作、关节、夹爪、阶段、目标姿态、容差坐标系、容差值和优化器诊断。

## 11. 兼容性约定

- 当前采集器只支持 schema 7.0 的双 MP4 表示，不兼容旧的逐帧图片格式或工具系旋转动作语义。
- 三种机械臂共享完全相同的逐帧字段和张量形状；关节状态统一为 7 维，UR5e 仅在末尾补零，不应把该占位维发送给六轴机器人控制器。
- 任务级字段变化应提升 schema 或数据发布版本，避免新旧语义混用。
- 新任务应复用本说明中的通用字段，只在任务注册处新增规划规则、语言集合、阶段容差和成功判据。
- 下游代码不应依赖 JSON 对象键顺序，也不应假设 episode 的随机 seed 按数值递增。
- 训练集、验证集和测试集划分应基于明确保存的 episode/seed 清单，而不是重新随机后期待得到同一批样本。
