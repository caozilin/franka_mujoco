# TaskTol-VLA

**Task-Conditioned Tolerance Learning for Vision-Language-Action Models**

This repository provides a Windows-native MuJoCo workcell for Franka Panda
teleoperation, task-tolerance annotation, constrained IPOPT control, reproducible
demonstration collection, and policy benchmarking.

Task tolerance is an end-effector orientation offset from a VLA nominal target,
expressed in a gravity-aligned stage tolerance frame. The allowed orientation
set keeps the nominal position fixed and uses a phase-specific rotation chart.
During `pregrasp` (APP), X and Z are spatial axes and Y is a body rotation about
the nominal parallel-gripper closing axis; during `postgrasp` (EXEC), the
existing fixed-axis XYZ/RPY chart is used. Ordinary pose/state storage and
base-frame incremental actions remain rotation vectors. A vertical nominal
closing axis temporarily enables strict orientation protection because the APP
chart has no stable horizontal reference. Pick-and-place subtasks use four
canonical phases:

- `pregrasp`: stable open state before grasp;
- `grasp`: closing/contact-establishment process;
- `postgrasp`: stable grasp with a retained object;
- `release`: opening/object-release process.

Pre-grasp and Post-grasp each own an independent nominal stage orientation,
tolerance frame, and six non-negative directional tolerance magnitudes ordered
`[Rx negative, Rx positive, Ry negative, Ry positive, Rz negative, Rz positive]`.
These are joint bounds on one ordered XYZ/RPY chart, not independent components
of an SO(3) logarithm. Grasp and Release are always zero-tolerance Specific
phases. At every semantic stage transition the controller captures the paired
physical and nominal handoff orientations `R_opt,s` and `R_nom,s` without
overwriting the nominal plan.
For example, mask `011` locks roll and releases pitch/yaw in that order. When
the stage tolerance frame has world-vertical Z and its Y axis matches the
nominal tool Y direction (the top-grasp construction), the released pitch/yaw
motion cannot tilt tool Y out of the horizontal plane.
Every mixed-mask constraint is evaluated in one chart about
`R_ref,k = (R_nom,k @ R_nom,s.T) @ R_opt,s`. Each action first advances the
nominal pose; that pose determines the current frozen tolerance frame. The
action is then sampled per axis for damping activation in the same axes used by the
constraints and incremental-release loss. A Specific coordinate equals zero.
A tolerant coordinate stays inside
the EMA-filtered directional box. Rotation of the tolerance frame never
widens that box, even when a large release on one axis projects onto another.
After an explicit contraction, an existing out-of-box command may recover
within a temporary envelope capped by the previous effective bounds; that
envelope can only shrink toward the requested limits.
For supervision only, Grasp frames keep the `grasp` phase token while their
first and second halves reference the standard Pre-grasp and Post-grasp
annotations respectively; this does not alter zero-tolerance execution.

## Run

```powershell
cd G:\Code\franka_mujoco
uv run python main.py
```

See the [fixed training workflow](docs/fixed_training_presets_zh.md) for
trajectory generation, seeded Panda collection, and dataset validation.

**Workspace boundary** starts disabled. Enable it with the checkbox or launch
with `--workspace-boundary` for supported tasks, including fixed training scenes.
Clear the checkbox to restore the seeded object layout.
The checkbox state carries across scene and robot switches.

The main UI uses the maintained single-step IPOPT controller with the current
stage-relative rotation-release reference. It directly optimizes joint angles
under hard Cartesian, tolerance, and joint-limit constraints. Its active
secondary objective has exactly two tunable weights: `Δq²` (joint motion) and
`Release damping` (default `10`), which scales the ordinary squared L2 loss
`sum_i e_i * r_i²` on that frame's extra tolerance release, with `r_i` in
radians and `e_i` the normalized nominal-action activation. The default
is a clipped leaky integrator. Launch with
`uv run python main.py --action-damping ema` to reproduce the previous activation. There is no Groove
transform, factor of 60, or factor of 1/2 in this term. Acceleration and jerk
are evaluation metrics only, not optimization losses. The whole-stage
Block optimizer is available for presets via `--preset-horizon 10`: one solve
produces a feasible whole block, then all H targets are executed in order
through the same runtime as single-step control. For the seed 11 diagnostic,
use `--ipopt-max-iterations 100 --ipopt-max-time 0.95`; defaults remain
20 iterations and 95 ms per solve.
The former conditioning objective (`w_c`) is suspended: it is absent from the
UI and maintained CLI, and maintained execution paths reject attempts to
enable it. Its low-level implementation remains only for historical tests.
Manual tolerance edits remain in effect across EXECUTE and nominal replanning.
Pre-grasp and Post-grasp keep separate limits; each run starts with the edited
Pre-grasp configuration. Ranged-axis, target, and frame edits are retained for
their task and subtask during the UI session. Limits accept 0–180 degrees;
zero makes that axis Specific. Invalid fields must be corrected before EXECUTE.
The launcher also recognizes a user-local native runtime under
`.runtime/ipopt/usr/lib`, which is useful on machines where system-wide IPOPT
installation is unavailable.

Optimizer FK scratch queries use MuJoCo's minimal `mj_kinematics` +
`mj_comPos` pipeline, with private reusable Jacobian buffers. Published
conditioning diagnostics reuse one metric evaluation. These changes preserve
the objective (including release damping), constraints, and solver settings;
physics and contact evaluation continue through the shared execution backend.
The [single-step optimization validation](experiment_records/2026-10-24_ipopt_single_step_optimization/results_zh.md)
records numerical checks and paired training-task closed-loop rollouts with
strict orientation and enabled rotational tolerance.
The subsequent [callback experiment](experiment_records/2026-10-24_ipopt_callback_optimization/results_zh.md)
was withdrawn because end-to-end timing regressions remain unresolved; its
candidate changes are archived and are not enabled in the maintained code.

The UI's **Simulation speed ×** changes playback relative to wall time.
At 5×, it executes more complete simulation steps between display updates;
the trajectory, 10 Hz controller, physics timestep, gripper speed, and solver
budget stay identical to 1×. Use `--simulation-speed-scale 1` to start at 1×
(`--teleop-speed-scale` is retained as an alias). The achieved playback rate
depends on available computation; headless execution remains unthrottled.

The live telemetry panel shows **Current σmin (velocity-normalized, full J)**
at 10 Hz using the measured configuration: `sigma_min(Dx^-1 Jg Dq)`.
`Dx = diag(0.15, 0.15, 0.15, π/4, π/4, π/4)` and `Dq` contains the robot's
joint velocity limits (Panda: 2.175 rad/s for J1–J4, 2.61 for J5–J7).
This dimensionless metric is not clipped to [0, 1]. Reference speeds are
normalization scales, not added motion constraints. The display uses six
decimal places and updates during Home hold independently of the optimizer.
It shows the current-pose singular value; offline trajectory summaries take
its minimum over time. Historical raw σmin values remain in separate fields.

Headless smoke test:

```powershell
uv run python main.py --no-viewer --no-gui --duration 1
```

## Dataset collection

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --bs 5
```

`--bs` counts successful demonstrations. Every attempt is evaluated from
MuJoCo privileged state and 1 kHz contacts. Failed attempts are archived under
`failed_episodes/` and replaced with a fresh random seed. The source dataset
keeps synchronized main/wrist H.264 video, state/action trajectories, phase,
stage annotations, domain-randomization parameters, and optimizer diagnostics.
During collection, idle source frames are removed before JSON and both videos
are written, using the shared action/joint/gripper rule documented below. A
separate exporter will map this synchronized source schema to LeRobot.

Current collection uses schema 8.0: first record the base seven-action trajectory
and both synchronized videos, then attach six-dimensional tolerance labels in
`tolerance_labels.json`. No stage tolerance frame is stored. The optional label
file is bound to the base trajectory by SHA-256 and can be populated through
`annotate_dataset_tolerance.py` or the Bayesian-result adapter. See the
[dataset format](tasktol/data/DATASET_FORMAT_ZH.md) for the two-step interface.

For Panda 16×50, use the [canonical robust tolerance labeling workflow](docs/robust_tolerance_postprocess.md)
to turn a completed 16-step CBO archive into a verified label overlay.

See [tasktol/data/README.md](tasktol/data/README.md) for the current schema.

## OpenPI policy benchmark

After serving a Franka checkpoint from OpenPI, run conventional VLA rollouts
with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10
```

Add `--tolerance dataset` to evaluate the same policy with dataset-equivalent oracle
Pre-grasp/Post-grasp tolerance parameters; the default remains the traditional VLA
baseline with no tolerance release.

The TaskTol policy interface returns `actions[H,7]` and six directional
`rotation_tolerance[H,6]` values in radians. Add `--tolerance policy` to use
the predicted bounds; the shared backend constructs the tolerance frame from
the current action-integrated nominal EE orientation. Without this flag the
extra predictions are recorded for analysis
but control remains fully Specific, enabling a direct release on/off ablation
with the same checkpoint. The exact server command is documented in
[tasktol/benchmark/README.md](tasktol/benchmark/README.md).

Older OpenPI controller-comparison switches are retained only to reproduce
archived experiments. They are not part of the maintained IPOPT runtime.

Run the Panda preset-trajectory closed-loop release-loss ablation without an
OpenPI server using:

```bash
uv run python benchmark_preset_loss_ablation.py \
  --episodes-per-task 20 \
  --workers 4 \
  --rotation-tolerance-deg 45
```

This evaluates every registered training task under tolerance-off and active
tolerance with release-loss weights 1, 0.5, and 0. It shows one global progress
bar and writes overall, per-task, and per-episode success and kinematic metrics.
The episode CSV also reports the Pre-grasp/Post-grasp rotation masks (`rx/ry/rz`),
the cumulative absolute release at the end of each stage, and the maximum
absolute release reached during each stage. These release statistics are kept
at episode level only. For multi-subtask episodes, endpoint release is summed
across subtasks and the stage maximum is taken across subtasks. The JSONL keeps
the corresponding signed final values and extrema for each subtask.

For both collection and benchmark, `--no-environment-randomization` keeps the
table, main camera and lighting nominal while seeds continue to vary object
placement and grasp/planning perturbations.

Main-camera position randomization uses a centered Gaussian (1 cm standard
deviation per camera-local axis), truncated to a 2.5 cm radius. Camera framing
smoothly compensates coverage losses caused by randomization relative to the
initial calibrated camera/table view inside the original 42° vertical FOV,
while keeping the reference focal point in the central half of the image.
Sampled residual tilt (±2° per axis) and roll (±1°) are applied after framing;
these bounds do not constrain the automatic framing/look-at correction.
All execution entries use the current table geometry and the same camera
randomizer. Zero perturbation preserves the initial pose exactly, even when
the initial tabletop is cropped. UI camera calibration defines its own reference focus before
random translation. See the [camera randomization audit](docs/camera_randomization_zh.md).

Scripted goal perturbations use one cached Gaussian draw per episode, semantic
node and axis, with rejection outside ±2σ. Descent and lift inherit pickup XY;
inactive yaw axes stay zero. The parameters and destination classification are
documented in [semantic goal perturbations](docs/semantic_goal_perturbations.md).

Dataset collection defaults to no environmental interference and accepts
`--environment-randomization-probability 0.5` for deterministic per-episode
mixtures of randomized and nominal environments.

The task and equivalent prompts are loaded from dataset JSON when available,
with an automatic fallback to the repository's curated task registry before
any dataset has been collected. Every rollout is offscreen and
seed-reproducible and saves synchronized main/wrist video,
executed actions, task outcome, diagnostic contacts, trajectory metrics, and
policy latency. See [tasktol/benchmark/README.md](tasktol/benchmark/README.md).

### Dataset browser

Launch the read-only local viewer after collection:

```powershell
uv run python view_dataset.py
```

The same browser automatically unifies OpenPI rollouts in `benchmark_results/`,
`analysis_results/`, and the sibling repository's `../openpi/analysis/`,
including local/remote and legacy/parallel experiments.
Open `http://127.0.0.1:8765/` to preview the latest playable rollout in the
full catalog. A direct episode link looks up its task while the full catalog
loads in parallel. Both paths start loading the selected videos while fetching
that episode's trajectory and charts. The sidebar refresh button opens the latest result
matching the execution filter, including runs resumed in older folders.
While the page is visible, the full catalog refreshes every 45 seconds and
when you return to the tab. The current rollout keeps playing. The folder
menu lists newest first using each folder's most recent committed result
(or the legacy benchmark summary), with timestamps in the browser's time zone.
Original videos stay in place.
`--benchmark-root` remains an optional single-directory diagnostic override.

It browses every task and episode under `datasets/`, synchronizes the main and
wrist MP4 streams at 0.5x/1x/2x, and links their active frame to a draggable 3D
view of the actual trajectory, nominal and stage targets, EE/tolerance frames,
rotational bounds, actions, joints, phases, gripper state, and optimizer data.
Clicking any time-series chart seeks both videos to the corresponding frame.

## 标准评估指标

Panda 16×50 默认采用 **16 步标准 CBO、±5° CC-GP 鲁棒参考核验、冻结后验的稀疏选解**。参考与稀疏候选共用同一 GP 后验和 256 组扰动。前向增加、逆序删除收紧方向时，每个子空间用至多三个起点联合重调角度。在满足 95% 预测可靠度和实测运动学、净空、行程约束的候选中优先减少收紧方向数，未找到更优标签时保留鲁棒参考。监督值写入独立覆盖目录。入口与判据见[鲁棒容差标注流程](docs/robust_tolerance_postprocess.md)。

控制器与轨迹对比首先展示四项：**速度、加速度、mY、σmin**，统一采用完整 10 Hz 优化命令轨迹。速度与加速度为关节向量 L2 范数的有效差分均值；mY 为平均 Yoshikawa 可操作度；σmin 为完整 Jacobian 经速度能力归一化后的最小奇异值的全轨迹最小值。定义、单位和结果字段见[指标约定](tasktol/benchmark/README.md#四个标准指标)。

## Architecture

容差搜索的三模型纯运动学观测可通过
`CounterfactualTrialSpec( execution_mode="kinematic", kinematic_record_robot_table_clearance=True, kinematic_continue_after_table_contact=True )`
启用：桌面接触仅记录，不截断运动学求解；求解失败与其他原有硬约束仍终止。完整轨迹的速度和最小净空分别用于建模，最终标注仍要求净空至少5mm。默认仿真和默认闭环的接触失败规则不变。
配对实验入口为 `uv run python benchmark_three_model_uncensored.py --workers 10`，支持检查点恢复；[实现与复测记录](experiment_records/2026-10-09_three_model_uncensored/results_zh.md)记录了观测语义、数据位置及对照结果。

Scripted skills may use absolute Cartesian frames while planning, but those
frames are compiled once into 10 Hz base-frame 6+1 increments before execution. Live UI,
dataset collection, headless rollout, counterfactual simulation and controller
benchmarks all advance one persistent reference pose from those increments.
Their actuator interpolation, joint-reference tracking, gripper motion,
MuJoCo step, and evaluator hooks are implemented once in
`tasktol.simulation.preset_runtime.PresetSimulationBackend`; UI playback speed
only changes wall-clock scheduling of these complete backend steps, and task
modules do not own rollout loops.

Preset trajectories and model rollouts also share the backend's causal
`observe_manipulation_phase` hook before each 10 Hz solve. It uses the current
gripper command and measured total finger opening, with a 0.2 mm motion
threshold and three stable samples. Action names and future commands never
override the phase. Grasp/Release force zero rotational tolerance; stable
Pre-grasp/Post-grasp use the configured or predicted bounds. A terminal open
gripper returns to Pre-grasp after settling, just as in a model rollout.

At every physics step, this backend applies MuJoCo's current `qfrc_bias`
as arm-only torque feedforward to compensate gravity and velocity-dependent
bias forces. Joint position servos and the reference tracker handle residual
tracking error; this compensation is shared by UI and offline execution.
After each tolerance-aware solve, only legal ranged-axis FK release is merged
into that reference; position and Specific-axis solver residuals are never fed
back. Rotation increments are always left-multiplied; tool-frame UI input is
converted to base coordinates before it reaches this runtime. Runtime code must
not re-anchor the reference to an offline frame.

```text
tasktol/
  config.py                  shared runtime constants and project paths
  geometry.py                SO(3), rotvec, fixed XYZ/RPY, and action math
  control/
    ipopt/                   maintained single-step direct-joint optimizer
    block_sqp/               archived whole-stage optimizer (currently disabled)
    task_space/               solver-independent kinematics, tasks, and objectives
    impedance.py             archived controller-comparison implementation
  tolerance/
    projection.py            generic fixed-chart 8-mask projection
    state.py                 stage constraints and intent state
    runtime.py               controller-independent reference orchestration
  simulation/
    robot.py                 Panda handles, home pose, gripper/contact setup
    loader.py                one-scene-per-process MuJoCo model loader
    scenes.py                scene/object registry
    cameras.py               fixed camera calibration
    randomization/           seeded camera/light/table/object randomization
  tasks/
    phases.py                Pre-grasp/Grasp/Post-grasp/Release classifier
    planning/                composable scripted reference skills
    evaluation/              task success, contact diagnostics, and topple checks
    registry.py              scene + task -> authoritative evaluator
  tolerance/
    specification.py         immutable TaskTol annotation schema
    annotations.py           demonstration endpoint annotation
    state.py                 online frame/bounds EMA and intent state
    counterfactual.py        perturbation-trial records and estimators
  data/                      collection, instructions, seeds, source schema, viewer
  benchmark/                 OpenPI rollout environment, outcome and trajectory metrics
  policies/
    base.py                  policy interface
    openpi/                  locally maintained OpenPI client and adapter
  teleop/                    interactive application, UI, playback, windows
```

The dependency direction is deliberate:

```text
tasks + tolerance + control + simulation
                 |-- data / benchmark / teleop
                 +-- policy integrations
```

Collection and benchmarks consume the same task evaluator, so demonstration
filtering and policy success scoring cannot silently diverge. The bundled
OpenPI websocket client remains independent from OpenPI model and JAX training
code, so normal simulation and collection stay lightweight.

More detail is in [docs/architecture.md](docs/architecture.md).
新增 MuJoCo 场景、自动抓取/操作轨迹、6+1 动作、容差和成功判定的完整中文流程见
[docs/new_scene_task_workflow_zh.md](docs/new_scene_task_workflow_zh.md)。

## Verification

```powershell
uv run pytest -q tests/test_conditioning_safeguard.py tests/test_single_sqp_delta_q.py
uv run python -m tests.test_preset_tasks
uv run python -m tests.test_dataset_annotations
uv run python -m tests.test_task_evaluation
uv run python -m tests.test_openpi_benchmark
```

Additional tests cover scene isolation, object assets, phase classification,
domain randomization, workcell geometry, and rotational tolerance behavior.
