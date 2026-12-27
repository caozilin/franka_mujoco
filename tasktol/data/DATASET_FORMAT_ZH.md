# TaskTol 数据集格式：基础轨迹与延后容差标注

当前格式为 **schema 8.0**。基础采集与容差标注分两步完成。

1. `collect_dataset.py` 通过正式共享执行后端生成基础轨迹和两路视频。
2. 搜索或其他标注脚本完成后，只补写 episode 内的 `tolerance_labels.json`。

基础轨迹不含阶段容差坐标系、阶段目标注释或预填的容差值。阶段由逐帧
`phase` 与 `subtask_index` 表达；名义位姿继续保存在 `nominal_target_pose`。
基础数据可以独立用于七维动作训练。补齐标签后，训练端把同一行的七维
动作与六维容差关联，得到 7+6 监督。

## 目录

```text
task/
  task_metadata.json
  instructions.json
  manifest.json
  episode_XXXX_seed_N/
    trajectory.json
    main_rgb.mp4
    wrist_rgb.mp4
    tolerance_labels.json       # 后补；基础采集时不存在
```

`task_metadata.json` 保存机器人、动作顺序、相机、10 Hz 频率和控制配置。
其中 `tolerance_labels` 只声明标签文件的格式、单位和关联规则，不提供
任务默认容差。`manifest.json` 继续只索引基础 episode，补标签不修改它。

## 基础轨迹

`trajectory.json` 包含 `schema_version`、`episode`、`trajectory`：

```json
{
  "schema_version": "8.0",
  "episode": {
    "robot_uid": "panda",
    "scene": "Blocks",
    "task_id": "Blue block -> plate",
    "episode_index": 0,
    "seed": -1,
    "frame_count": 100,
    "video_frame_counts": {"main_rgb.mp4": 100, "wrist_rgb.mp4": 100}
  },
  "trajectory": []
}
```

`episode` 同时保存语言指令、随机化参数、执行结果和过滤统计。每行
`trajectory` 的字段如下：

| 字段 | 含义 |
|---|---|
| `index` | 过滤后从 0 开始的连续行号 |
| `video_frame_index` | 两路视频中相同的整数帧号，恒等于 `index` |
| `time_s` | 紧凑时间 `index / 10` |
| `joint_state.position_rad / velocity_rad_s` | 机器人关节状态，数据格式补齐至 7 维 |
| `ee_state` | 动作执行前的末端位置与连续旋转向量 |
| `gripper_state` | 动作执行前的双指位置和开度 |
| `action` | 七维名义动作 |
| `phase` | `pregrasp / grasp / postgrasp / release` |
| `subtask_index` | 从 0 开始的语义子任务编号 |
| `nominal_target_pose` | 当前动作积分后的名义目标 |
| `optimizer` | 求解诊断，供复核使用 |

七维动作顺序：

```text
[dx, dy, dz, dRx, dRy, dRz, gripper]
```

前三维为基座系米制位移增量，接下来三维为基座系弧度旋转向量增量，
通过 `R_next = Exp(dR) @ R_current` 左乘积分；夹爪 `-1` 打开、`+1` 关闭。
绝对姿态仍用连续三维旋转向量保存。控制器产生的容差释放不写入名义动作。

预设任务的 `subtask_index` 跟随实际后续规划边界。手指在放置后的停留或回撤
过程中稳定张开，仍属于当前子任务的 Release；只有后续子任务完成实时规划后，
才切换编号并进入对应阶段。终末张开不会生成额外子任务。边界处名义姿态和
释放状态同时重置到已接受姿态，避免重复叠加上一段释放。容差采集与搜索默认
使用标签声明的 `realtime_nominal` 坐标系。

## 视频与轨迹严格对应

采集使用 observation-to-action 约定：

```text
视频帧 i + 状态 i  -- action i --> 后续控制周期
```

同一次采样读取机器人状态并渲染两路图像，随后才执行当前动作。两路视频
均为 H.264、224×224、10 fps；源图像按 OpenPI 的 `resize_with_pad` 处理。

空帧判定使用相邻的原始控制帧。首帧保留；后续帧仅在六维位姿动作均为
零、关节最大变化不超过 0.002 rad、开度变化不超过 0.0001 m 且夹爪命令
不变时删除。轨迹和两路视频共用一次保留决定，重编号后
`index == video_frame_index`。编码器关闭后，采集器实际解码计数，要求
两路视频帧数都等于轨迹行数，才写出轨迹 JSON。

过滤后的 `time_s` 是训练用紧凑时间，不是原始物理仿真的完整时间轴。
后补标签只读取基础轨迹并另写标签文件，不重采样、不重新编号、不编码视频。

## 六维标签接口

每个子任务按阶段提供六个非负弧度幅值，顺序固定为：

```text
[Rx negative, Rx positive, Ry negative, Ry positive, Rz negative, Rz positive]
```

坐标图按阶段定义：Pre-grasp 使用 APP 的 Z-X-Y（Y 为名义夹爪闭合轴本体旋转），
Post-grasp 使用固定轴 XYZ/RPY，分别对应 `Rz(xi_z) @ Rx(xi_x) @ Rref @ Ry_body(xi_y)`
和 `Rz(xi_z) @ Ry(xi_y) @ Rx(xi_x) @ Rref`。
参考系由当前名义目标实时构造（`reference="realtime_nominal"`），标签文件
不保存该坐标系的编码、旋转向量或矩阵。

`tasktol.data.tolerance_labels` 提供三个接口：

- `trajectory_sha256(episode_dir)`：提交搜索前固定输入轨迹的指纹。
- `write_tolerance_labels(...)`：写入外部脚本给出的 Pre/Post 六维弧度标签。
- `load_rotation_tolerance(...)`：按原轨迹行顺序返回 `[N,6]` 数组。

```python
from pathlib import Path
from tasktol.data.tolerance_labels import (
    trajectory_sha256, write_tolerance_labels, load_rotation_tolerance,
)

episode = Path("datasets/new/task/episode_0000_seed_-1")
digest = trajectory_sha256(episode)  # 搜索任务应保存此指纹

# 以下数值是接口示例，实际应由后续搜索/标注脚本提供。
write_tolerance_labels(
    episode,
    [{"subtask_index": 0,
      "pregrasp": [0.1, 0.1, 0.0, 0.0, 0.0, 0.0],
      "postgrasp": [0.0, 0.0, 0.0, 0.0, 0.2, 0.2]}],
    expected_trajectory_sha256=digest,
    source={"method": "external_label_script"},
)
targets = load_rotation_tolerance(episode)  # [N,6]
```

写入和读取都校验轨迹 SHA-256、帧数、子任务和阶段覆盖、维度、有限性及
非负性。已有标签默认不覆盖；显式传 `overwrite=True` 才可替换。

Pre/Post 尚无标签时，默认读取报错；`require_labels=False` 返回 `None`，
不能把未标注轨迹当作全零容差。Grasp/Release 根据当前行的真实阶段统一
返回零，不继承相邻阶段的标签。长任务各子任务单独关联，互不复用。

## 对接贝叶斯搜索结果

Panda 16×50 的正式标注由[鲁棒容差标注流程](../../docs/robust_tolerance_postprocess.md)
完成，稀疏选解按行程超额、收紧方向数和实测行程依次比较已核验的安全中心。本节描述直接导入搜索
observation 的通用接口，其标签来源可通过 `source.label_policy` 区分。

`write_bayesian_tolerance_labels(...)` 接收现有搜索模块的已选 observation。
它复用 `tasktol.tolerance.labeling.label_from_observation`，验证原 trial
文件的 SHA-256、完整成功轨迹与已选结果，直接提取所选容差盒的 PRE/POST
分方向上限，并从度转换为弧度。采用 `speed_best_feasible_search_caps_v1`，
不再缩小到实际释放量，也不取整或自动扩到30°。实际释放峰值仍保存于
`source`，仅供诊断，不作为监督标签。

长任务传入 observation 列表，每段子任务各提供自己的最优搜索结果。
单条 observation 仅标注其 `semantic_subtask_index`，不能将同次执行里其他
子任务的释放峰值当作那些子任务的搜索标签；覆盖不足会报错。已有标签
不会自动迁移或覆盖，旧标签策略仍可从 `source.label_policy` 区分。

```python
from tasktol.data.tolerance_labels import write_bayesian_tolerance_labels

write_bayesian_tolerance_labels(
    episode, selected_observation,
    expected_trajectory_sha256=digest,
)
```

搜索调度脚本负责让 observation 对应这条基础轨迹的场景、seed 和布局，
并随搜索任务保存 `digest`。本接口不启动搜索或 rollout。

也可独立运行后补脚本：

```bash
uv run python annotate_dataset_tolerance.py EPISODE_DIR --labels result.json
uv run python annotate_dataset_tolerance.py EPISODE_DIR --bayesian-observation selected.json
```

第一种输入 JSON 包含 `trajectory_sha256`、`subtasks`（弧度）和 `source`；
第二种包含 `trajectory_sha256` 和 `observation`。输出是独立的
`tolerance_labels.json`，其中记录输入指纹、标签格式、来源及子任务标签。

数据查看器支持未标注轨迹，显示“容差待标注”；补标签后按原帧读取六维
值，坐标系仅在显示时根据名义姿态计算。复用 v3/v4 混合轨迹生成入口时，
新写出的数据同样不携带阶段注释或默认容差；CSV 上限仅用于配置执行。
历史磁盘数据不做转换，本次不重写已有数据集。
