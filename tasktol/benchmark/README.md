# OpenPI benchmark

Managed 1–7 GPU replicas, local episode scheduling, SSH model services,
paired `policy/off/full30` comparisons and resume are available through
`benchmark_openpi.py --gpu-count N`. See the
[multi-GPU simulation commands](../../docs/openpi_parallel_zh.md).

The first benchmark evaluates the conventional, tolerance-disabled output of
the local OpenPI `pi05_franka_mujoco` policy. When a collected dataset exists,
tasks and language instructions are discovered recursively from
`datasets/v1/**/task_metadata.json` and `instructions.json`. If no tasks have
been collected for the selected robot, the benchmark automatically uses the
curated task and instruction registry bundled with this repository. A real
dataset remains authoritative and additionally supplies demonstration-derived
rollout deadlines; the built-in catalogue uses the collection default of 600
frames plus the normal five-second benchmark margin.

For policy-predicted TaskTol mode, use an OpenPI configuration and checkpoint
whose output transform returns `actions[H,7]` and `rotation_tolerance[H,6]`.
Set `TASKTOL_POLICY_CONFIG` and `CKPT_DIR` to that configuration and checkpoint
in your OpenPI checkout, then start the server there:

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 \
uv run --no-sync scripts/serve_policy.py \
  --port=8000 \
  policy:checkpoint \
  --policy.config="$TASKTOL_POLICY_CONFIG" \
  --policy.dir="$CKPT_DIR"
```

The server config and checkpoint are maintained in the separate OpenPI
repository. Existing joint15 outputs include two obsolete frame dimensions
and are rejected by this client; update that training/output transform and
use a matching checkpoint before running policy tolerance mode.

The `pi05_tasktol_mix20_4xloss_7gpu_9k` config takes its dataset ID at training
launch. When serving it, also pass `--policy.asset-id` with that same ID so
the server loads the checkpoint's matching normalization assets:

```bash
uv run --no-sync scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config pi05_tasktol_mix20_4xloss_7gpu_9k \
  --policy.dir "$CKPT_DIR" \
  --policy.asset-id caozilin/franka_nominal80_tolerance20
```

Policy tolerance values use a stage-local EMA by default, with
`--tolerance-ema-alpha 0.25`. Each executed action row updates the filter once;
replanning does not reset it. Episode, phase and semantic subtask boundaries
start fresh histories. A zero prediction decays the filtered bounds within
the current phase. Default policy mode requires six predicted bounds in
every phase, including Grasp and Release. An axis is locked when both
filtered bounds are zero. With `--tolerance-correction ema-tsr` or
`predicted_tolerance_bounds_only=False`, only Pre/Post use predictions
and Grasp/Release remain strict. The gravity-aligned tolerance frame is
constructed from the current integrated nominal orientation without frame
smoothing.

For a policy executing one semantic subtask, set
`BenchmarkEnvironmentConfig(single_semantic_subtask=True)`. The gripper
classifier then uses segment 0 throughout the episode, as in a one-segment
preset. After opening, Release continues through the open hold or retraction.
The controller carries the accepted rotation forward with nominal increments.
The nominal pose stays independent. A new close command starts Grasp again.
Leave this flag off for multi-subtask policies that need automatic subtask
detection and nominal rotation rebasing.

The clipped leaky integrator (`--action-damping leaky-envelope`) is the default
in the UI, OpenPI benchmark, LIBERO client and replay, counterfactual searches,
and tolerance collection. Select `--action-damping ema` in the UI or benchmark
CLIs to reproduce legacy activation. This option
is independent of the tolerance-bound EMA. At 10 Hz, the envelope uses decay
0.85, clips the per-axis accumulated magnitude at 3.00 degrees, and maps
the interval from 0.20 to 3.00 degrees to [0, 1] via cubic smoothstep.
The envelope resets on episode, phase, and semantic subtask boundaries.
Both modes multiply the same incremental release cost and use the same
maximum weight. The rollout records the selected mode and each axis's
activation as `action_damping_mode` and `action_damping_activation`.

To follow EMA with the existing motion generator's TSR scalar correction,
add `--tolerance-correction ema-tsr`. Both modes use the shared
`solve_stage_relative_target` and `PresetSimulationBackend`. TSR uses the
filtered box, a common face-expansion coefficient and the existing ±30 degree
semantic cap. By default it rejects proposed FK commands whose SO(3) rotation
step exceeds `sqrt(3) * 4.5` degrees, or whose recovery search is unresolved.
The step budget applies during Pre/Post. `--tsr-max-step-deg` changes it;
`--tsr-acceptance monitor` records budget violations without rejecting them.
The geometric witness does not ensure the optimizer's command satisfies the
budget, so rejection uses the command's FK as well. Each solve remains
single-step even when `--replan-steps` executes several action-chunk rows.

The 7+6 protocol has no authored stage eligibility mask. TSR therefore
retains axes observed as tolerant so far within the stage, including through
later contractions to zero; an initially zero axis can become tolerant after
a positive prediction. Histories and eligibility reset at handoff. Historical
raw-box experiments retain `SO3PreprocessorSettings(limits_source="raw",
eligibility_mode="stage")`; the CLI selects `limits_source="ema"` and
`eligibility_mode="prediction"` for policy inference.

For the current collected training set:

```bash
uv run python benchmark_openpi.py --all-training-tasks \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 --tolerance policy \
  --tolerance-correction ema-tsr

uv run python benchmark_openpi.py --all-workspace-boundary-tasks \
  --dataset-root datasets/franka_nominal80_tolerance20 \
  --episodes-per-task 3 --seed 19 --tolerance policy \
  --tolerance-correction ema-tsr
```

Omit `--tolerance-correction ema-tsr` for the default EMA comparison. Episode,
task and suite JSON files record the filter and correction settings so runs
can be compared on the same seed plan.

The 0.70 allocation cap leaves CUDA driver and cuBLAS workspace headroom on a
16 GB display GPU. Reserving nearly the entire card can load the checkpoint
successfully but then fail on the first inference with `Failed to initialize
BLAS support`.

Then start a ten-episode benchmark in this repository:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10
```

The OpenPI server advertises its policy config and checkpoint path during the
websocket handshake. The benchmark automatically embeds the config, a version
token such as `v2` or `v3` when present in the checkpoint path, and the final
checkpoint-directory component in every suite and per-task result directory.
It also appends exactly one of `tolerance-off`, `tolerance-full30`, or
`tolerance-policy`, so the three tolerance choices remain distinguishable
without changing the benchmark command. The command does not need to repeat
model information.
`--model-name` remains available only as a manual override for an older or
third-party server that does not advertise model metadata.

To evaluate every Panda training task twice with tolerance completely
disabled, run:

```powershell
uv run python benchmark_openpi.py --all-training-tasks `
  --episodes-per-task 2 `
  --robot panda `
  --dataset-root datasets\v1 `
  --tolerance off `
  --run-name pi05_10k
```

This creates a suite manifest (`suite.json`) plus an independent
`benchmark.json` and two rollout directories for every task. The two rollouts
use deterministic seeds `-1` and one derived seed, allowing another checkpoint
to be compared on exactly the same cases.

Environment randomization is disabled by default. Use
`--environment-randomization-ratio 0.3`, for example, to enable table, front
camera, and lighting randomization for exactly the nearest integer to 30% of
the episodes in each task. Episode selection is deterministically shuffled by
task and seed, so repeated checkpoints use the same plan without coupling the
randomized cases to instruction order or workspace-boundary mode. The aliases
`--environment-randomization` and `--no-environment-randomization` select ratios
one and zero respectively. Every `benchmark.json` records the requested ratio
and the per-episode Boolean plan.

To evaluate spatial generalization at the selected robot's 2 mm IK workspace
boundary, run all 22 short training tasks with any positive episode count.
The three Multi-Subtask Tasks are excluded:

```bash
uv run python benchmark_openpi.py --all-workspace-boundary-tasks \
  --episodes-per-task 3 \
  --robot panda \
  --dataset-root datasets/v1 \
  --workspace-boundary-distance-min 1.0 \
  --workspace-boundary-distance-max 1.0 \
  --tolerance policy \
  --run-name tasktol_workspace_boundary
```

The 15 Geometric Basis Tasks and seven Contextual Tasks move only the source
object or operation device to the workspace boundary. Plates, white regions,
narrow boxes, the whiteboard and pots stay at their normal placement.
The contextual sources are the bottle (two tasks), eraser, lid (two tasks),
complete button device and complete knob device. Buttons use the final press
endpoint as the boundary anchor; the other tasks use their grasp target.
The bottle anchor is the same fixed grasp template used by its CPU planner;
layout sampling does not require the complete stand-up path to be feasible.
Other tasks use the first declared grasp template for placement. Normal
candidate selection and feasibility checks still run during execution planning.
Panda, xArm7 and UR5e each load their own
`<robot>_workspace_boundary_v2.npz` surface. Factor 1 is the IK curve; every
0.1 adds 5 cm along its XY normal. At factor 1 the sampler tries other curve
points until the entire source fits on the live tabletop with clearance from
the stationary objects. If none fits, initialization fails. For other factors
only, clipping is a fallback after all exact candidates have failed.
Every `rollout.json` records the requested/effective factor, signed offset,
normal, saturation and final endpoint. Do not combine this suite with the
legacy `--placement-difficulty` option.

The surface remains a fixed-Home-rotation IK reference. Boundary placement
does not certify the task's full rotation, collision-free path or dynamic
success. An anchor outside the stored Z range is rejected with a rebuild
command instead of silently using a different height.

Batch mode always uses only tasks whose metadata belongs to the selected
robot. Without a collected dataset, the equivalent built-in catalogue contains
25 Panda tasks and all 22 short training tasks each for xArm7 and UR5e.
The default boundary suite requires the 22 short tasks in the dataset catalogue.
With `--fixed-training`, it uses the 16 fixed-training tasks and their fixed
scene profile.
Single-task mode
is intentionally broader. It first prefers real metadata for that robot, then
another robot's matching metadata, and finally the built-in registration. For
example:

```powershell
uv run python benchmark_openpi.py press_button 2 --robot xarm7 --tolerance off
uv run python benchmark_openpi.py adjust_cylindrical_bottle 2 --robot ur5e --tolerance off
```

Use the dataset directory name for tasks whose natural-language/runtime name
is shared by multiple variants, such as the two bottle tasks or upright/lying
geometry tasks.

### Preset-to-VLA pre-grasp handoff

`benchmark_preset_handoff.py` is a separate experiment entrypoint. It keeps
environment randomization off, enables dataset-oracle tolerance, and uses the
single-step constrained IPOPT controller with a stage-relative rotation reference. For each seed it executes the seeded preset trajectory
until the requested number of frames before its first gripper-close command,
then continues in the same simulation episode with closed-loop OpenPI actions.

For 20 Panda button-press episodes, handing control to the VLA 10 frames before
the preset close event:

```bash
uv run python benchmark_preset_handoff.py press_button 20 \
  --handoff-before-grasp 10 \
  --seed -1 \
  --replan-steps 5 \
  --host 127.0.0.1 \
  --port 8000 \
  --run-name v3_press_button_tol_handoff_pregrasp10 \
  --model-name pi05_franka_mujoco_v3_13d_30000
```

Every episode's `rollout.json` records `episode.preset_handoff` and labels each
frame's `action_source` as either `preset_ipopt` or `vla_closed_loop`.

The default is the conventional VLA baseline with all six Cartesian axes
Specific. This remains true even when the 7+6 server returns predicted
tolerance: the prediction is recorded but does not affect control. Enable
policy-predicted tolerance release explicitly with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance policy
```

Do not serve this mode with `--policy.config=pi05_franka_mujoco`; that output
transform omits the TaskTol fields. If `rotation_tolerance` is
missing, the client stops with a configuration-specific error instead of
silently running a different experiment.

The formal benchmark has exactly three tolerance sources: `policy` (model
predictions), `off` (strict), and `full30` (all three rotational axes enabled
with symmetric ±30° bounds during Pre/Post). Enable the constant comparison:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance full30
```

This mode also works with a seven-action policy. It ignores model tolerance
predictions and requires no dataset tolerance labels or oracle table. It uses
the same action-integrated nominal orientation and real-time tolerance frame
as policy mode. Grasp and Release remain fully Specific. Add
`--tolerance-correction ema-tsr` to both tolerant groups for a comparison with
the same correction settings; the off group omits that flag. The historical
dataset oracle remains available to internal diagnostic environments and is
not a formal OpenPI CLI comparison condition.

The two positional arguments are the dataset task name and rollout count.
Useful options are:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --seed -1 --host 127.0.0.1 --port 8000
uv run python benchmark_openpi.py "Blue block -> plate" 10 --seed 1234 --max-steps 600 --replan-steps 5
```

Use the same varying object/grasp cases without camera, table or lighting
interference with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --no-environment-randomization
```

This can be combined with `--tolerance full30` or `--tolerance policy`. The episode seed still controls the
object layout and oracle/scripted grasp-plan parameters; every environmental
randomizer is collectively fixed to seed `-1`.

The requested seed is used by the first episode. Remaining episode seeds are
unique deterministic values derived from it, so the complete domain-randomized
case list is reproducible. Seed `-1` keeps the first episode nominal and uses a
fixed derivation stream for the rest.

By default, each task's rollout deadline is the longest successful
demonstration for that task across all robots in the dataset, plus five
seconds. Thus Panda, xArm7, and UR5e use the same deadline for a shared task.
`--max-steps` remains available as an explicit debugging override. A rollout
ends immediately when the task evaluator reports success or an existing
early-failure condition such as a prohibited robot collision.

## Runtime protocol

The policy observation is exactly the format used to train
`pi05_franka_mujoco`:

```text
state  = [EE XYZ in base, continuous EE rotation vector in base,
          one symmetric finger position]
images = [main RGB, wrist RGB]
prompt = one instruction selected cyclically from instructions.json
```

The returned action is:

```text
[base-frame delta XYZ, base-frame delta rotation vector, gripper command]
```

Actions are integrated at 10 Hz. The maintained controller is the same
single-step constrained IPOPT with a stage-relative rotation reference used by `main.py`; with tolerance disabled,
all six Cartesian axes are Specific. By default, the client executes the
first five actions of a chunk, then requests a new chunk with the latest
observation. SQP is solved anew for each 10 Hz row.

The active single-step secondary objective has two weights: `Δq²` and
nominal-action EMA scaling of only that
cycle's extra tolerance release (default `0.1`).
Acceleration and jerk are recorded for evaluation only. Preset diagnostics can
use optional Block optimization (`preset_horizon=10`): optimize once and then
execute all H targets at 10 Hz. Stage boundaries truncate the block. UI presets use the same solve via
`uv run python main.py --preset-horizon 10`.

To reproduce the real-time nominal frame comparison for the lying cylinder
in the white target area, seed 11, with both pre Rx bounds set to zero:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python benchmark_realtime_block.py --record-media --output analysis_results/realtime_block_seed11_new
```

The two methods share Δq² weight 1, EMA-release weight 0.1, 20 IPOPT iterations
and a 95 ms CPU budget. Other declared axes retain symmetric 30° bounds.
Each condition writes metrics and main/wrist videos through the existing
benchmark environment and canonical physics backend.
The former conditioning objective (`w_c`) is suspended and maintained runtime
and benchmark paths reject attempts to enable it.

Derivative metrics exclude initialization placeholders. Given joint samples
`q_0, ..., q_T`, acceleration is the mean magnitude of the `T - 1` valid
backward second differences for `t = 2, ..., T`; the first two joint samples do
not contribute to either its numerator or denominator. Jerk begins after four
joint samples. Diagnostic RMS and phase-boundary extrema independently ignore
missing acceleration and jerk entries.

Every seven-dimensional action row remains paired with six directional
`rotation_tolerance` values. In Pre-grasp and Post-grasp, the shared backend
constructs the gravity-aligned frame from the current action-integrated nominal
EE orientation. The six tolerance values are clipped independently to
`[0, 30 deg]` and filtered with the stage-local Euclidean EMA. They
bound phase-dependent coordinates in the stage tolerance frame. Pre-grasp uses
APP `Rz(xi_z) @ Rx(xi_x) @ Rref @ Ry_body(xi_y)` and Post-grasp uses EXEC
`Rz(xi_z) @ Ry(xi_y) @ Rx(xi_x) @ Rref`; they are not rotation-vector components.
Grasp and Release remain zero-tolerance Specific stages. The
same runtime phase classifier, intent EMA, one-/two-sided boundary construction,
transition bias, constrained IPOPT objective, and receding optimized target used by
interactive `main.py` are reused. Every raw policy prediction and resulting
per-frame tolerance state is stored in `rollout.json` whether release is enabled
or disabled, supporting controlled ablations.

Every rollout frame also contains `task_tolerance_ground_truth`. For valid
Pre-grasp/Post-grasp stages this records the seeded preset-demonstration endpoint
as position plus 6D/9D/rotation-vector orientation, together with the six
directional tolerances hard-coded from `v1_tolerance_summary_v2.csv`. Repeated
policy-driven gripper cycles are treated as retries of the same short task:
every Pre-grasp maps to the same oracle Pre-grasp target and every Post-grasp
maps to the same oracle Post-grasp target. The record preserves the runtime
cycle index for diagnostics while `oracle_subtask_index` remains zero. Grasp
and Release record this field as `null`.

## Results

Each run creates:

```text
benchmark_results/<task>/<model>_tolerance-<off|full30|policy>_<timestamp>/
  benchmark.json
  episode_0000_seed_-1/
    main_rgb.mp4
    wrist_rgb.mp4
    rollout.json
```

`benchmark.json` contains the exact seed list, server metadata, success and
diagnostic collision rates, trajectory-quality means, policy latency, and one summary per
episode. It is checkpointed after every rollout. `rollout.json` stores the
executed actions, robot state, controller target, phase, optimizer diagnostics,
domain randomization, privileged task result, and trajectory metrics. The two
videos use the same frame indices as the rollout records.

## Paired offline observation benchmark

`benchmark_offline_observations.py` isolates the effect of tolerance release
on observations and subsequent model outputs. For every requested task and
seed it first generates two complete 10 Hz rollouts from the same preset action
sequence:

- `no_tolerance`: all six Cartesian axes remain Specific.
- `with_tolerance`: seeded preset stage targets and the hard-coded v2 task
  tolerances are released.

The model does not control either rollout. Only after both videos have been
closed does the client decode the recorded main/wrist H.264 frames, combine
them with the aligned state in `rollout.json`, and query OpenPI once per action
chunk. Environment randomization is always disabled; the seed still selects
the task/object layout. For example, three tasks with five paired seeds each
and one inference every five frames can be run with:

```bash
uv run python benchmark_offline_observations.py \
  geometry_plate_box_upright geometry_plate_ball apple_then_banana_to_tray \
  --seeds-per-task 5 \
  --replan-steps 5 \
  --host 127.0.0.1 \
  --port 8000
```

Each condition contains `main_rgb.mp4`, `wrist_rgb.mp4`, `rollout.json`, and
`offline_inference.json`. The raw server action blocks are retained without
being executed. Each seed also gets `action_comparison.json`, containing the
aligned `with_tolerance - no_tolerance` action deltas and L2 summaries. The
top-level `paired_offline_benchmark.json` is checkpointed after every seed and
records server metadata, exact seeds, paths, and whether the nominal preset
actions were identical.

### Wrist-frame matching

`match_wrist_frames.py` pairs every `with_tolerance` wrist frame with the
minimum-MAE `no_tolerance` wrist frame in a bounded window around the same
frame index. The default search covers ten frames in each direction:

```bash
uv run python match_wrist_frames.py \
  offline_observation_results/<paired-run> \
  --window 10
```

The matcher compares deterministic 96x72 RGB reductions and breaks ties by
the smallest absolute frame offset. Every seed receives
`wrist_frame_matches.json`, including the selected frame id, offset, match and
same-index MAE, improvement, second-best margin, search-boundary flags, and
non-monotonic reference-index flags. The run root receives
`wrist_frame_matching_summary.json`.

To enumerate the no-tolerance trajectory as the A/master timeline and match a
nearby with-tolerance B frame, run the reverse direction explicitly:

```bash
.venv/bin/python match_wrist_frames.py \
  offline_observation_results/<paired-run> \
  --query no_tolerance \
  --window 10
```

This preserves the original result and writes
`wrist_frame_matches_no_tolerance_query.json` for every seed.

### Matched wrist-frame VLA action viewer

After wrist-frame matching, align every paired frame with the VLA action row
from its own 10-frame inference block and the nominal preset action from its
own rollout:

```bash
.venv/bin/python prepare_wrist_match_analysis.py \
  offline_observation_results/preset_observation_pair_20260826_220433_884016 \
  offline_observation_results/preset_observation_pair_20260826_220947_383330
```

This writes `wrist_frame_action_analysis.json` in every task/seed directory.
Launch the local paired-video viewer with:

```bash
.venv/bin/python view_wrist_matches.py \
  --root offline_observation_results \
  --port 8766
```

The no-tolerance trajectory is the master timeline. For no-tolerance frame
`A=i`, the viewer seeks the with-tolerance wrist video to its matched frame
`B=j`, and shows the four seven-dimensional action curves: A VLA output, A
nominal action, B VLA output, and B nominal action. Each output row is selected
from the action block covering the corresponding A or B frame. The displayed
offset is always `B with-tolerance frame - A no-tolerance frame`.

## 四个标准指标

项目的控制器与轨迹对比表固定按 **速度、加速度、mY、σmin** 的顺序首先展示四项指标。主表统一使用完整的 **10 Hz 优化命令轨迹**（`trajectory_metric_domains.optimized_10hz`），包括求解拒绝后保持的命令。实际反馈或滤波轨迹可单独展示，并明确采样域。成功、求解耗时、拒绝帧、jerk 和位置误差作为辅助信息展示。

| 指标 | 定义与单位 | 已有结果字段 | `standard_metrics` 字段 |
|---|---|---|---|
| 速度 | 有效关节差分的 L2 范数均值，rad/s | `mean_joint_movement_rad / TELEOP_DT` | `velocity_rad_s` |
| 加速度 | 有效关节二阶差分的 L2 范数均值，rad/s² | `mean_joint_acceleration_rad_s2` | `acceleration_rad_s2` |
| mY | 全轨迹 Yoshikawa 可操作度均值 | `mean_manipulability` | `mY` |
| σmin | 完整 Jacobian 经速度能力归一化后的最小奇异值的全轨迹最小值，无量纲 | `minimum_sigma_min_velocity_normalized` | `sigma_min` |

设轨迹有 N 个关节向量 `q_0, ..., q_(N-1)`，`dt = TELEOP_DT = 0.1 s`：

- 速度：`mean(||(q_t - q_(t-1)) / dt||₂)`，有 N−1 个有效样本。
- 加速度：`mean(||(q_t - 2*q_(t-1) + q_(t-2)) / dt²||₂)`，有 N−2 个有效样本。初始化缺失样本不补零。
- mY：对各命令结点计算 `sqrt(max(det(J Jᵀ), 0))`，按当前实现截断到 `[0, 1]` 后取均值。
- σmin：先对每个结点的 `Jbar = Dx^-1 Jg Dq` 做 SVD，再取整条轨迹上的最小值；多 episode 汇总取各 episode 最小值的均值。

Jg 是末端位置和旋转的完整 6×DOF 几何 Jacobian，不删除任务释放轴。
mY 保留原始 Jacobian 定义；σmin 统一使用速度能力归一化：
`Dx = diag(0.15,0.15,0.15,π/4,π/4,π/4)`，Panda 的
`Dq = diag(2.175,2.175,2.175,2.175,2.61,2.61,2.61)`。
其他机器人从对应 `RobotSpec.joint_velocity_limits` 读取右侧尺度。
指标版本为 `velocity_capability_v1`；参考速度固定，不随轨迹限速、倍率、
任务容差或 VLA 动作变化，不新增硬约束，不截断至 `[0,1]`。
优化器 `−wσ·σmin`、UI 当前值和标准离线指标复用同一计算。
旧几何特征长度参数仅保留默认值 1 的接口兼容，非默认值会报错。
历史 profile 名称 `delta_q_squared_sigma_min_legacy` 仅保留名称兼容，
其 σmin 项现也使用该归一化定义，仍是无阈值的软目标。

另提供两个显式启用的奇异性保护模式：
`delta_q_squared_sigma_min_squared_hinge` 使用 `max(0,1-s/sw)²`；
`delta_q_squared_sigma_min_reciprocal_squared_hinge` 使用
`[max(0,(1-s/sw)/(s/sw+epsilon))]²`。后者是阈值不偏移的正则化倒数平方。
`sqp_loss_weights` 依次为 `(Δq², lambda_sigma, EMA release)`，
`sqp_sigma_min_warning_threshold` 与 `sqp_sigma_min_reciprocal_epsilon`
控制阈值及相对正则化。两者均为软损失，阈值以上损失与一阶导数为零。
默认目标不变，阈值不是物理安全保证。
[A/B 公式、梯度与配置设计](../../experiment_records/2026-10-16_sigma_soft_loss_design/design.md)。

当前 EMA release 项为普通平方 L2：`lambda_EMA * sum_i e_i * r_i²`，
`r_i` 是候选姿态相对本周期冻结释放参考的旋转坐标，单位 rad；`e_i`
继续使用原有名义动作 EMA 信号。该项不经过 Groove，不乘以 60 或 1/2，
单步和 Block 共用同一实现。原有 EMA 信号映射、参考姿态和容差约束不变。
维护中的 UI/CLI、控制器和 counterfactual 默认 EMA 系数统一为 10；
显式设置的实验系数仍按其配置执行。
此变更对应 counterfactual 缓存版本 74；历史 Groove 结果保留为历史实验。

原始值继续写入 `minimum_sigma_min_full`，归一化值独立写入
`minimum_sigma_min_velocity_normalized`。历史原始值不能仅靠一个常数
换算成新指标；旧记录缺失归一化值时标为缺失，不混用、不当作 0。
mY 越大、σmin 越大，可操作性越好。

统一提取入口是 `tasktol.benchmark.metrics.standard_kinematic_metrics`。`benchmark_geometry_metric_diagnostics.py` 将四项写入 `standard_metrics`；实时 Block 对比脚本首先打印它们并生成四项主表。关节增量（rad）必须除以 0.1 s 后才能显示为速度（rad/s）。

## Geometric kinematic diagnostics

The multi-rate evaluator records raw and velocity-capability-normalized
full-Jacobian minima at optimized 10 Hz waypoints. The standard four-metric
table uses `minimum_sigma_min_velocity_normalized`; task aggregation exposes
`mean_minimum_sigma_min_velocity_normalized`. The raw diagnostic remains
`minimum_sigma_min_full` / `mean_minimum_sigma_min_full` for historical
comparisons. Missing normalized observations are never filled with raw data.
These observations add no solver loss term and no SVD to the high-frequency
feedback path. Enabling the separate sigma-min objective uses the same
normalization in its cost and gradient.


### H=10 with and without warm starts

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python benchmark_realtime_block.py --compare-warm-start --record-media --output analysis_results/realtime_block_warm_cold_new
```

This runs single step, H=10 initialized by extrapolating the last joint
increment of the previous completed block, and H=10 initialized at the last
accepted joint command. A block is solved once and executed in full. Warm
starts reuse primal values only. All knots must be feasible before executing
the block; a rejected block ends the preset in both UI and offline execution.
The seed source and block knot index are recorded per frame.

The default 20-iteration/95 ms budget stops both seed 11 Block conditions at
the third block. A complete-rollout diagnostic can explicitly increase the
per-block budget while leaving defaults unchanged:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python benchmark_realtime_block.py --compare-warm-start --record-media --ipopt-max-iterations 100 --ipopt-max-time 0.95 --output analysis_results/realtime_block_complete_new
```

Use `--tolerance-frame-mode stage_endpoint` for the same three conditions in
the stage target coordinate system; the default is `realtime_nominal`. The
report and comparison JSON record the selected coordinate system. For example:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python benchmark_realtime_block.py --compare-warm-start --record-media --tolerance-frame-mode stage_endpoint --ipopt-max-iterations 100 --ipopt-max-time 0.95 --output analysis_results/stage_endpoint_block_complete_new
```

Report the chosen budget, actual optimization count and executed frame count
alongside the four standard metrics. Failed partial trajectories must be marked
as partial; they cannot be compared directly with completed trajectories.

For UI presets, append `--no-block-warm-start` to `--preset-horizon 10` to
select initialization from the last accepted command.

### 全开 30° 成功率测试（不搜索容差）

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 uv run python benchmark_full_tolerance_success.py --workers 10 --seeds 100 --output analysis_results/full30_success_20260927_300seeds
```

仅运行竖直圆柱到白区、竖直长方体到白区、球到 tray 三个训练任务，
每个任务 seed 0–99 各一次，共 300 次，默认 Panda、实时名义坐标系、
H=1、仅关节增量平方损失（EMA release=0）。PRE/POST 中任务声明可释放的
各方向均为双边 30°，其余方向保持严格；不启用标注专用的 5mm 限制。
使用 `benchmark_geometry_metric_diagnostics._run_condition` 的共享正式执行链，
不运行 strict 对照、不搜索定量容差。10 个独立进程各限制为一个计算线程。

任务判定成功且所有优化器帧均可发布才计成功。求解拒绝计失败；运行异常
单独记为 `runtime_error`，不得解释为物理不可达。每个 seed 的 `result.json`
保留执行结果、配置和失败原因，`summary.json` 保存数量和 seed 列表，
`manifest.json` 保存完整实验范围。相同配置可恢复，已有结果不重复模拟。

普通任务的机器人接触失败只依据 MuJoCo 原生接触列表中距离不大于 0 的
接触，不再用几何距离查询的零值代替接触。只有容差标注显式启用正的
安全距离阈值时才额外查询距离（当前为 5mm）。距离记录器同时校验最近点
输出和世界坐标包围盒的分离下界，剔除相隔很远却返回零距离的异常查询。
诊断结果中的 `task_evaluation` 保存接触几何对、发生时刻及最终判定详情。
修改接触规则后的复核结果应保存到新的目录，不复用旧规则的缓存。

使用 `--task-set remaining` 测试当前注册表中除上述三个任务之外的全部训练
任务（包括稳定性变体、多子任务和白板任务），每个任务独立使用 seed 0–99；
`--task-set all` 覆盖全部训练任务。默认 `original` 仍只运行最初三个任务。
任务清单在启动时固定到 manifest，统计按所选清单计算，不包含 unseen 任务
或自定义导入布局。全开指任务声明允许释放的 PRE/POST 轴，不覆盖严格轴。

同一入口可用 `--condition strict --task-set all` 对全部训练任务运行无容差
轨迹；仍采用相同的速度损失、优化器预算、接触规则和执行后端。strict 的
PRE/POST 容差均为零，须保存到单独目录，不能混用全开 30° 的缓存。

无容差/30° 速度比较使用 `analyze_strict_full30_velocity.py` 配对相同
任务与 seed。速度是优化后 10Hz 关节轨迹的平均 L2 速度（rad/s），越低越好。
仅两次都成功且速度有效的配对计入“30° 更差比例”的分母；无容差失败、
30° 失败或缺失速度均单列，不能拿部分轨迹作比较。报告保存每个 seed 的
速度、差值、相对变化及是否纳入统计。
注意：旧诊断字段 `stage_tolerance_bounds_deg` 是任务规划所附的参考容差
资料；strict 执行模式为 off，不能以该字段判断实际释放。实际释放应查看
`release_statistics`，本批 2,500 条 strict 轨迹各方向累积释放量均为零。

本批复现实验命令：

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 uv run python benchmark_full_tolerance_success.py --condition strict --task-set all --workers 10 --seeds 100 --output analysis_results/strict_all_training_20260928_2500seeds
uv run python analyze_strict_full30_velocity.py --strict-root analysis_results/strict_all_training_20260928_2500seeds --release-original-root analysis_results/full30_success_20260927_300seeds --release-recheck-root analysis_results/full30_success_20260927_300seeds/contact_rule_recheck --release-remaining-root analysis_results/full30_remaining_training_20260927_2200seeds --output analysis_results/strict_all_training_20260928_2500seeds/full30_velocity_comparison.json
```

[本批 30°/无容差实验报告](../../experiment_records/2026-09-28_training_full30_vs_strict/report_zh.md)
列出原始数据地址、全部 25 个任务的成功/失败及速度对比，并按 30° 失败率
从高到低排列任务；报告还列出各退化任务的代表 seed。

### 自定义布局六维 PRE 网格与逐维拟合

`benchmark_custom_layout_pre_grid.py` 对全部保存的训练任务布局先运行全开
30°，以 PRE 的 `[Rx-, Rx+, Ry-, Ry+, Rz-, Rz+]` 过程中释放峰值向下取整
建立可配置分度的完整笛卡尔网格。默认 5°、10 个工作进程、标注用 5mm
阈值，POST 保持任务声明允许方向 30°。即使全开运行失败，也保留其 PRE
统计量并继续搜索。速度最优组合仅从成功完整轨迹中选择。

同时采集其余五维为 0°、其余五维为 30° 的两组逐维扫描；实际有效上限
相同的点复用，失败点速度置 null。加性模型只读取逐维扫描数据，再用
完整网格评价预测最优组合是否可执行以及速度差距。

[2026-10-07 实验报告](../../experiment_records/2026-10-07_custom_layout_pre_grid/report_zh.md)
列出 12 个布局的网格最优值、两组扫描数据地址和拟合结果。

### 长任务按子任务统计 PRE 搜索规模

`benchmark_subtask_pre_search_cost.py` 分别测量长任务中每个语义子任务，
每次只将选中子任务的任务声明 PRE/POST 轴设为双边 30°，其余子任务
保持零容差。沿用 `benchmark_full_tolerance_success.py` 的共享执行链、
实时名义坐标系、仅速度损失及接触判失败规则，不执行联合网格搜索。

```bash
uv run python benchmark_subtask_pre_search_cost.py --seeds 100 --workers 10 --output analysis_results/subtask_pre_search_cost_20261007
```

三个长任务共 7 个子任务、700 次模拟；其余 22 个单任务复用之前的
100-seed 数据。`pre_search_cost_report.json` 保存各子任务六方向峰值、
5° 对齐上限、有效维数和联合组合数，长任务总次数为各子任务组合数之和。
未到达的 PRE 标记为 unknown/null，不计作一个全零组合；已到达但中途
失败的 PRE 保留已观测峰值，并记录是否完成 PRE。每个子任务的原始结果
位于 `subtask_XX/任务ID/seed_XXX/result.json`，搜索规模位于同目录的
`pre_search_cost.json`。脚本支持断点复用，`--analyze-only` 仅重新汇总。

2026-10-07 重采完成：700 个长任务子任务 PRE 均观测完整，无缺失，
并复用 2,200 个单任务记录，共 2,900 个独立 PRE 实例。5° 联合网格
共 55,076 个组合；其中开盖—放梨—盖盖 18,315、苹果后香蕉→tray
8,083、黄红紫堆叠 602，其余 22 个任务合计 28,076。最高有效方向数为
4（球→tray），没有 5/6 维实例。联合网格加两组逐维曲线及起始点，
去重后共 81,094 个组合。完整统计及各任务最大 seed 见
`analysis_results/subtask_pre_search_cost_20261007/pre_search_cost_report.json`。

### 加速度目标系数与四维运动学指标

`benchmark_acceleration_objective_sweep.py` 使用共享 `run_counterfactual_trial`
的 FK 分支，按任务与 seed 冻结同一名义轨迹、随机场景及初态，比较
`Δq² + λ‖qₖ−2qₖ₋₁+qₖ₋₂‖² + EMA release`，扫描
`λ = 0, 0.1, 1, 10, 100`；其余两项权重均为 1。代价中的二阶差分
不除以控制周期，报告中的加速度指标使用 rad/s²。

```bash
uv run python benchmark_acceleration_objective_sweep.py --seeds 50 --workers 10 --output experiment_records/2026-10-16_acceleration_sweep_self_collision
```

任务为球到浅盘、圆柱竖直/水平到浅盘平稳、圆柱/长方体水平到窄盒子。
域随机化开启；任务声明的 PRE/POST 可释放轴双边 30°，Grasp/Release
保持严格约束。运行中禁止物理步进，不计算任务成功率；每个 10 Hz
关节位姿检查本体几何碰撞，沿用模型排除规则，不检查环境碰撞。

每任务 50 seeds，五组共 1,250 条轨迹，最多 10 个进程同时求解。
报告统计速度、加速度、mY 的时间均值与全轨迹最小 σmin 的跨 seed
分布；原始结果保留求解状态、失败帧、残差与本体碰撞详情。完整轨迹
进入主统计，失败前缀单独保存；另给出五组均完整的同 seed 交集比较。
不补采失败 seed。输出包含冻结名义轨迹和校验值、配置/source manifest、
`summary.csv`、`paired_common_cohort.csv`、`failures.json` 与 `report.md`。
相同配置与源码可断点续跑，`--summarize-only` 仅重新汇总。

`uv run python analyze_acceleration_sweep.py <输出目录>` 审核完整 1,250 条
记录的初态与名义轨迹配对、域随机化、约束、无物理步进及本体碰撞范围，
写入 `completion.json` 校验清单；同时输出相对系数 0 的配对 bootstrap
95% 区间（整体按 seed 成组重采样，保留跨任务相关性）。

### 固定共同状态的单步加速度目标诊断

`benchmark_acceleration_one_step.py` 读取上述实验冻结的名义轨迹和初态，
通过共享 FK 后端的 `kinematic_step_observer` 在每个实际控制步复制
IPOPT 控制器、历史命令、求解初值、容差和 release 状态，调用同一个
`solve_stage_relative_target` 比较五组系数。只有系数 0 推进载体轨迹，
候选结果不改变后续状态，从而排除此前不同轨迹路径的影响。

```bash
uv run python benchmark_acceleration_one_step.py --seeds 50 --workers 10 --output experiment_records/2026-10-16_acceleration_one_step
uv run python analyze_acceleration_one_step.py experiment_records/2026-10-16_acceleration_one_step
```

每步比较 `‖Δq‖/dt` 和 `‖q候选−2q上一命令+q上上命令‖/dt²`。
报告同时包含每个任务/seed 等权和每个控制步等权的均值、逐步改善数量、
配对 bootstrap 区间，以及与此前整段轨迹的变化对照。主表沿用旧指标
有效帧口径（速度去首帧，加速度去首两帧），含初始化帧的结果也保留。
候选保留本体碰撞检查；无物理步进，不检测环境接触，不评价任务成功。
求解失败不按“保持不动”计入改善；主比较使用五组均有效的共同步。

每个任务/seed 的 `steps.jsonl.gz` 保存每步共同历史、目标、冻结约束及
五个候选的关节值、指标、代价、求解状态与碰撞信息。系数 0 的影子求解
须逐帧复现载体命令，载体的全轨迹指标须复现旧记录；审核后生成
`completion.json` 和源码快照。结论适用于系数 0 轨迹形成的状态集合。

### 实时容差扰动与 carry 后的单维限幅

`benchmark_tolerance_boundary_governor.py` 在正式 BenchmarkEnvironment /
PresetSimulationBackend 执行链中进行 MuJoCo 闭环验证，覆盖真正的空场景、
两类扶瓶、躺盒放置和锅盖/梨组合任务。三组采用相同任务、seed 和扰动生成
规则，分别直接使用预测、使用数值 EMA、使用边界修正与优化器硬限幅。

```bash
uv run python benchmark_tolerance_boundary_governor.py --workers 4 --seeds 3
uv run python benchmark_tolerance_boundary_governor.py --audit-only
```

可用 `--group empty`、`--scenario zero_z`、`--task-id adjust_cylindrical_bottle`、
`--pattern noise` 和 `--mode governed` 缩小范围。新实验使用新的
`--output-dir`；已有完整 episode 会复用。审核生成 `audit.json` 与
`episodes.csv`，从保存的完整轨迹重新验证坐标系、carry、边界和优化后的 FK。

正式配置通过 `maximum_release_coordinate_step_rad` 显式开启，默认关闭。
4.5° 约束作用于当前名义动作已推进、旧释放已 carry 后，在同一当前实时系中
计算的候选 XYZ 坐标与 carry 坐标之差，每维分别限制。阶段内保留首次确定的
可释放轴资格；数值预测归零不会取消资格。严格轴保持零，串扰超过预算时
求解拒绝。Grasp/Release 沿用原有严格语义；当前仅支持单步求解。

### SO(3) 联合容差边界预处理

`benchmark_so3_tolerance_preprocessor.py` 通过同一个正式执行链比较原有恢复
包络、旧 carry-Euler 限幅、SO(3) 仅监测和 SO(3) 发布前硬验收。原有包络
基线保留其 contraction recovery，不能解释为完全不含恢复。新方法保留
空间 carry、原始关节目标函数、增量释放损失 EMA 和 IPOPT 约束结构；仅
以最新预测区间替代幅值 EMA，并在输入边界外增加几何计算和发布前检查。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group geometry
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group ik
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group all --workers 4 --seeds 2
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group audit
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group fast
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group summary
```

默认输出 `analysis_results/so3_preprocessor_final_20261024`；重新实验请用新的
`--output-dir`，已有 `summary.json` 的 episode 会复用。支持 `--group empty`、
`--group tasks`、`--scenario zero_z`、`--mode so3_reject`、`--pattern collapse`
和 `--task-id adjust_cylindrical_bottle`。`summary` 汇总上述完整实验产物；
`audit` 从保存的关节命令重新做 MuJoCo FK，并用当前预处理代码重算输入边界。

正式配置为 `BenchmarkEnvironmentConfig(so3_preprocessor=SO3PreprocessorSettings(...))`，
默认关闭；与旧 `maximum_release_coordinate_step_rad` 互斥，且只支持 horizon=1。
实时系需显式设置 `tolerance_frame_mode='realtime_nominal'`。设置的
`acceptance_mode='monitor'` 记录最终 FK 超预算；`'reject'` 在状态提交前
拒绝超预算候选，沿用原有连续失败与保持命令协议。几何搜索无结论或可行集
为空时，两种模式均拒绝提交。Grasp/Release 继续使用原有严格阶段流程。

`maximum_step_rad` 默认 √3×4.5°，表示连续已接受命令 FK 的总转角预算，
不是每维 Euler 差，也不是物理执行器速度保证。4.5° 来自 10 Hz 手动命令
惯例；当前 VLA 接口没有统一的逐分量强制限幅，使用其他输入源时需另行验证
该预算的名义动作假设。最终验收有独立数值容差 1e-6 rad。

阶段 mask 按语义固定；数值归零不会取消资格。如果首帧数值已经为零且上游
知道释放资格，应在 `begin_stage`/`rebase_subtask` 后调用
`RotationReleaseState.set_stage_tolerant_mask(mask)`。未提供时以阶段首次请求
确定资格，无法从零预测反推隐藏的语义。语义上下界默认 ±30°，可在 settings
设置，但必须包含零且处于非奇异的局部 XYZ 分支。

0～1 维使用解析几何；2～3 维仅对找到的候选作独立 SO(3) 复核，不声称
非零扩张全局最小。几何候选只说明输入盒包含预算内姿态，不能保证原 IPOPT
最终选择它或机器人位置/关节约束可行。严格单步发布保证依赖最终 FK 硬验收，
硬验收可能触发原有连续拒绝终止。实测结果、证明范围、耗时和失败轨迹见
`experiment_records/2026-10-24_so3_tolerance_preprocessor/REPORT_zh.md`。

`--group proportional` 另验证共同系数的椭球保守恢复，并保存一个固定比例
路径错过最新盒内可行姿态的数值反例；这是几何对照，不改变正式预处理策略。

### 平方距离扩张目标（2026-10-25）

`SO3PreprocessorSettings` 的默认目标现在为 `expansion_objective='squared_l2'`：
最小化 `0.5 * sum((e - clip(e, lower, upper))**2)`，梯度就是带符号区间残差。
它等价于上下界扩张量的平方和，不是SO(3)上的内禀平方距离；SO(3)测地角
用作候选姿态约束。合法范围内的轴仍可自由调整，不产生扩张代价。

0～1维继续解析求解；多轴采用最多3个确定性初值的低维SLSQP，保留已验证
候选并独立复核SO(3)距离。`max_starts` 可设1～3；旧目标可显式指定
`expansion_objective='l1', max_starts=1`。最新盒可行候选的快速检查、未知/
空集拒绝、固定阶段mask、carry和最终FK验收均保留。非零多轴结果仍不声称
全局最优。日志新增 `expansion_squared_rad2`、`objective_value`、
`expansion_objective` 与 `optimization_starts`，原 `expansion_rad` 仍表示L1
面扩张总量，不能将其当作新目标值。

实验入口的 `so3_monitor` / `so3_reject` 显式保留旧L1单初值配置；新增
`so3_l2_monitor` / `so3_l2_reject` 为平方距离多初值配置。默认输出目录改为
`analysis_results/so3_least_squares_20261025`，避免复用旧算法的回合缓存。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group all --workers 4 --seeds 2
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_least_squares_comparison.py
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py --group audit
```

同状态比较脚本不执行物理步进；它冻结上一姿态、当前名义目标、实时系、carry
和最新区间，比较L1、平方距离、固定姿态路径及旧Euler边界。不同方法的几何
可行性、样本交集和未决结果分别记录；离线密网格与高精度多初值只是数值参考。
正式物理闭环仍由同一后端执行。平方扩张改善不能推出IPOPT选中预算内姿态、
任务成功率提高或异步执行时序有保证。

2026-10-25记录：216次正式闭环、3600个几何输入、20次同初态IK；同状态脚本
另抽取99个闭环状态，并加入同初值预算的L1对照。L2硬验收发布4815个适用阶段
命令，零超限（含1e-6 rad数值容差），但9帧拒绝、3条轨迹连续拒绝终止；
仅监测有5次发布超限。完整结果与限制见
`experiment_records/2026-10-25_so3_least_squares/REPORT_zh.md`。

### TSR式公共系数恢复（2026-10-25）

显式启用 `SO3PreprocessorSettings(recovery_strategy='tsr_scalar',
acceptance_mode='reject')`，通过既有 `BenchmarkEnvironmentConfig.so3_preprocessor`
接入同一正式执行链。默认 `recovery_strategy='joint'` 保留前述平方扩张方案；
本次没有改动原IPOPT的目标、关节变量、约束或执行后端。

新策略先在当前实时系与当前名义参考下表示上一接受命令FK，联合检查最新盒。
兼容则保持边界，未知则拒绝。需要恢复时，仅向该当前Euler坐标的越界侧扩张，
所有越界释放轴共用一个系数，盒内轴不扩张、严格轴始终为零。以
`B/sqrt(3)` 欧氏球充分条件构造保守起点；起点不可用时检查真实转角端点，
并有限扫描。扩张系数受语义盒上限约束。随后16格扫描与24次二分压缩系数，
每次检查真实SO(3)转角，最后独立验算返回点。恢复路径不调用SLSQP；最新盒
和失败诊断仍复用有界L-BFGS-B可达性搜索及不兼容性检查，不能称为全解析方法。

日志增加 `recovery_strategy`、`scalar_coefficient`、`scalar_safe_coefficient`、
`scalar_semantic_cap`、`scalar_safe_source`、`scalar_angle_evaluations`、
`tsr_projection_distance_rad` 和 `tsr_strict_residual_rad`。系数是相对原始越界量的
绝对比例；最终系数与安全系数之比才是方案中的lambda。
`expanded_tsr_scalar`不宣称全局最小扩张；`scalar_path_unresolved`表示固定路径
没有找到可行点，不能解释为语义可行集为空。有限扫描可能漏掉更早的可行区间。
最终发布保证仍来自FK硬验收，monitor只记录超限。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py \
  --mode so3_tsr_monitor --mode so3_tsr_reject --mode so3_l2_monitor --mode so3_l2_reject \
  --workers 4 --seeds 2 --output-dir analysis_results/so3_tsr_scalar_20261025
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tolerance_preprocessor.py \
  --group audit --output-dir analysis_results/so3_tsr_scalar_20261025
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tsr_scalar.py --group geometry
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tsr_scalar.py --group replay
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 uv run python benchmark_so3_tsr_scalar.py --group summary
```

同状态回放、3600个几何输入、144次正式闭环及失败例见
`experiment_records/2026-10-25_so3_tsr_scalar/REPORT_zh.md`。
