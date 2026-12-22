# Offline dataset collection

## Panda 16×50 robust tolerance labels

The [canonical labeling workflow](../../docs/robust_tolerance_postprocess.md)
uses `label_franka_nominal_dsp.py --extra 16` for standard CBO and
`label_franka_robust_postprocess.py` to publish a separate, verified label overlay.
Saved Panda training placements are included in the postprocessing manifest.

## Historical Franka 80 nominal + 20 tolerance mixture

```bash
uv run python build_franka_mixed20.py --workers 10
```

This resumable pipeline uses the existing 100 successful episodes per task in
`datasets/franka_100_nominal`. It selects each semantic subtask's minimum-speed
qualified point from the original structured initialization **plus the first
16 additional DSP queries**. Existing +32 histories are truncated causally;
queries after that prefix cannot win the new label. Only the source tolerance
labels are updated; source trajectories and both RGB streams remain unchanged.

The separate dataset is
`datasets/franka_100_nominal80_tolerance20_dr_dsp16`. For each task, rank its
100 seeds by the sum, over semantic subtasks, of the actual PRE peak SO(3)
rotation angle plus the actual POST peak angle in the selected annotation
rollout. This is not a sum of six directional cap bounds. Ties use seed order.
The highest-ranked 20 physically successful tolerance executions replace their
nominal copies, retaining the same seed set and 80 nominal / 20 tolerance mix.
Failed attempts are recorded outside the dataset and replaced by the next
ranked seed; their nominal copies remain in the mix.

Tolerance executions use `tasktol.data.collector._collect_episode`, the
standard physical backend, observed gripper phases, and the existing canonical
stage-relative tolerance solve. State and RGB are actual pre-action physical
observations; action remains the preset nominal Cartesian increment, not the
optimizer's realized rotation. Long tasks retain live boundary-time successor
planning from the accepted released orientation. Their independently annotated
subtask caps are retained rather than rerunning a search during collection.
Normal empty-frame filtering can retain a different number of dwell frames
because the observed state has changed; JSON and both videos remain aligned.

`--prepare-only` computes and saves rankings without changing labels or
collecting. `--smoke` tests one single-task placement, one white-region task,
and the pear-pot long task before production. Frozen code/configuration,
per-episode receipts, independent source/copy hashes, and both dataset locks
guard resume. Progress and audit records live in
`analysis_results/franka_nominal80_tolerance20_dsp16_20261026`.

## Sequential Franka nominal dataset

Whiteboard contact planning compensates the sampled grasp-height change and
uses a fixed 2 mm requested cloth penetration (compression jitter is zero).
Other domain randomization, including grasp and lift height, remains enabled.
The cloth is 7 mm thick centrally and 6.5 mm at the
edges, with an 8 mm soft-contact impedance transition. The press endpoint and
the entire wiping stroke share that height; lift-height randomization cannot
create a sloping wipe. This is a
geometric target, not a force-control guarantee of the physical deformation.
The value is recorded as `subtask/0/contact/compression_delta` in the episode's
semantic perturbations. Old whiteboard candidate-cache entries are bypassed
using a contact-policy revision; existing dataset episodes are not rewritten.

```bash
uv run python collect_franka_nominal.py --workers 6
```

This resumable entry point collects **50 successful nominal episodes per
training task** (25 tasks, 1,250 episodes) into `datasets/franka_100_nominal`.
The `100` is part of the planned dataset name, not the current collection quota.
It uses Panda, full domain randomization, tolerance disabled, and the shared
standard simulation/data collector. No tolerance search or annotation is run.
Trajectory JSON and the standard main/wrist RGB videos are retained.

Each task tries seeds 0, 1, 2, ...; failures are recorded under
`failed_episodes/` and replaced with subsequent seeds until 50 successes are
saved. Thus the final seed may exceed 49. A total progress bar and root
`progress.json` report successes, failures, and completed tasks. The safety
limit is 10,000 attempts per task per invocation, configurable with
`--max-attempts-per-task`; exhausting it preserves progress and continues to
the next task.

Stop with Ctrl+C and rerun **the same command** to resume. Finished episodes
are not regenerated; partial recordings move to `interrupted_episodes/` and
their seeds are retried, rather than counted as task failures. The collector
also recovers completed episodes/failure receipts not yet indexed in a manifest.
A dataset lock prevents duplicate collectors, and the saved source hashes and
configuration prevent silently mixing changed code or settings on resume.
Keep the collection source/configuration unchanged while filling this dataset.

After reviewing a code-only bug fix, resume with
`uv run python collect_franka_nominal.py --workers 6 --accept-source-update`.
This preserves existing episodes and records the previous source fingerprints
in `source_update_history.json`; dataset-setting changes are still rejected.
Batch workers evaluate nominal candidates serially, keeping parallelism at the
episode level. Persistent candidate pools also have an explicit multiprocessing
exit finalizer, so nested executors cannot block a finished task's shutdown.

Preview all tasks without starting collection:

```bash
uv run python collect_franka_nominal.py --dry-run
```

### Append the next 50 and annotate with DSP +16

```bash
uv run python extend_franka_nominal_dsp16.py --collect-workers 6 --workers 8
```

This resumable pipeline extends the existing `datasets/franka_100_nominal`
from 50 to **100 successful episodes per task**, without replacing the first
50 episodes or their existing +32 search labels. It continues each task's
sequential seeds, archives failed attempts, and uses the same fully randomized,
tolerance-off nominal collector. Only the appended 50 episodes receive new
continuous joint PRE+POST DSP labels, with **16 adaptive evaluations beyond
the unchanged structured initialization**, EMA weight 10, and the existing
whiteboard contact-only clearance exception (other tasks retain 5 mm).

The original collection plan remains the provenance of the first batch. The
fixed extension plan is stored under
`collection_batches/20261026_next50_nominal_dsp16/plan.json` inside the dataset;
rerunning the same command fills to 100 rather than adding another 50.
Search histories, progress, and completion audit are saved separately in
`analysis_results/franka_next50_nominal_dsp_joint16_20261026`. Labels are written
beside their new trajectories in the original dataset. Hash guards verify that
the original trajectories, both videos, and labels remain unchanged. Dataset
and search locks prevent concurrent writers. No shutdown is performed.

Use `--dry-run` to check all current task metadata and continuation seeds
without collecting, labeling, or writing a batch plan. Ctrl+C followed by the
same command resumes completed episodes and per-query search checkpoints.

## Curated scene sets

`tasktol.data.task_sets` is the shared registry for the UI and dataset
orchestration. It exposes the `training_tasks` / `容差判别` / `unseen_objects`
groups,
per-task collection weights, seeded object/size/color selection, and
`task_instruction_record(...)` for the instruction fields stored with an
episode. One complete training weight unit contains 33 episodes; call
`weighted_training_plan(multiplier)` to expand it.

Unseen-object registrations intentionally contain no expert task or trajectory.

`容差判别` contains paired instructions over the same visual scene. Its first
scene shows one lying rectangular block, one plate and one matching white
region. The two tasks use the same seeded size, color and layout: placing on
the plate declares fully ranged Post-grasp rotation, while alignment with the
white region keeps Post-grasp rotation Specific. This group is deliberately
separate from `training_tasks`, so it does not change the weighted training
collection plan.

The collection CLI uses this weighted registry by default. It collects five
complete weight units with the Franka/Panda robot (165 successful episodes):

```powershell
uv run python collect_dataset.py
```

Weighted collection resumes each task from its existing `manifest.json` and
only collects the successful episodes still needed to reach the registered
weight. Completed tasks are skipped. Use `--restart` when a full replacement
of all weighted-task outputs is intentional.

Inspect or resize the plan without starting MuJoCo workers:

```powershell
uv run python collect_dataset.py --dry-run
uv run python collect_dataset.py --copies 2 --output datasets/training_v2
```

The previous direct scene/task workflow remains available explicitly:

```powershell
uv run python collect_dataset.py --single-task --robot panda --scene Blocks --task "Blue block -> plate" --episodes 15
```

To collect only the first industrial-button model
(`press_button_yellow_red`, variant 0), use:

```powershell
uv run python collect_dataset.py --single-task --robot panda --scene "Press Button" --task "Press the button" --episodes 200 --variant-index 0 --output datasets/panda/button/press_button
```

完整的 schema 8.0 中文字段、时序对齐和延后容差标注接口说明见
[DATASET_FORMAT_ZH.md](DATASET_FORMAT_ZH.md)。

Generate the first supported task as a reproducible batch:

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 15
```

To vary only the task case while keeping environmental interference nominal:

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 15 --no-environment-randomization
```

In this mode the episode seed still controls object layout and scripted
grasp/place variation, while table pose, front camera and lighting are all
routed to seed `-1`. A mixed dataset can apply those environmental disturbances
to a deterministic per-episode proportion, for example 50%:

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --episodes 100 --environment-randomization-probability 0.5
```

The value is a Bernoulli probability, not a forced exact episode count. The
decision is deterministically derived from each episode seed, so parallel
collection and reruns agree. Collection defaults to probability `0`;
`--environment-randomization` is equivalent to probability `1`, and
`--no-environment-randomization` explicitly selects `0`. The probability and
per-module seed routing are stored in task and episode JSON.

The default `--mode overwrite` removes the old episodes and manifest while
preserving the task-level `instructions.json`. Use `--mode append` to preserve
existing episodes, continue from the largest episode index, add newly
randomized seeds, and merge the manifest.

Episode collection uses Windows spawn-based processes. The CLI defaults to
`--bs 10` (and only starts as many jobs as the collection needs); each process
owns its MuJoCo model, OpenGL renderers, optimizer,
and video writers, while only the parent process updates manifests.

Each worker filters idle frames before writing the trajectory and both RGB
videos. The first source frame is always retained. A later frame is removed
only when, relative to the immediately preceding source frame, all six
Cartesian action values are exactly zero, maximum joint-position change is at
most `0.002 rad`, gripper-aperture change is at most `0.0001 m`, and the
gripper action is unchanged. Comparison always uses adjacent source frames,
including when the preceding frame was itself removed. Retained JSON and video
frames are compactly reindexed at 10 Hz, and `episode.frame_filter` records the
source and removed counts plus the exact thresholds.

The first attempt uses seed `-1`, which disables domain randomization. If that
attempt succeeds it becomes the first episode; if it fails it is archived and
replaced with a randomized attempt. Every later attempt receives a unique
random unsigned 32-bit seed. Those
values change between batch runs but are persisted in the manifest and episode
JSON; rerunning an individual recorded seed therefore remains deterministic.

`--episodes` is the total number of **successful** episodes requested.
`--bs` is the maximum number of episode processes run concurrently. Every attempt is
checked from MuJoCo ground-truth geometry, velocity, gripper contacts, and
upright-object toppling. Contacts are retained as diagnostics but do not by
themselves invalidate an episode. A failed attempt is moved intact to
`failed_episodes/attempt_.../`, indexed by `failed_episodes/manifest.json`, and
the collector samples a fresh unique random seed until the requested number of
successful episodes has been produced (or `--max-attempts` is reached). When
`--max-attempts` is omitted, the collector reserves 30% retries with a minimum
of 10, so a batch of 100 successes permits 130 total attempts.

The parent process atomically checkpoints `manifest.json` after every finished
success or failure. An interrupted batch therefore keeps all completed
episodes appendable. Append mode can also reconstruct a missing manifest from
complete `episode_*` directories and fills missing episode indices before
allocating new ones.

Task success semantics do not live in the collector. They are registered in
`tasktol/tasks/` and are shared with benchmark runners;
the collector only consumes their result to retain or archive an attempt.
Each non-negative seed controls the table, objects, front camera, lighting, and
task-height randomization.

The block task also requires the released target block to remain within 15
degrees of its initial upright axis for the same five stable frames.

当前正式标注统一使用 `label_franka_nominal_dsp.py` / `extend_franka_nominal_dsp16.py` 的连续联合 PRE6+POST6 DSP 贝叶斯流程，结构化初始化之外默认追加16次自适应查询。只以完整子任务速度选优，5mm净空验收，保留完整但净空不足的速度/距离观测。标签采用所选连续搜索上限，实际释放峰值仅作诊断。旧逐轴离散收紧入口与实现已经移除。

LIBERO 适配入口为 `annotate_libero_tolerance.py`，只读取原始名义轨迹，使用同一个共享运动学后端与当前 DSP 搜索。运行域仅包括原机器人碰撞几何和从记录提取的桌面高度/水平范围，不加载任务物体、不运行物理步进。

## Build the mixed-observation v3 dataset

These mixture generators now emit schema 8.0 base records. Their CSV/search
bounds configure replay only; six-dimensional supervision is attached later
through `tolerance_labels.json`. Existing datasets are not rewritten by this
format change.

`generate_v3_dataset.py` clones v2 and deterministically selects the nearest
20% of episodes in every task by default. Only those rollouts are replayed with SQP
release, using the final task-level bounds merged into
`datasets/v1_tolerance_summary_v2.csv`. Their RGB videos, joint/EE/gripper
states, controller target and actual task result are regenerated from the SQP
rollout. Each 7-D `action` is recorded directly from the preset task sequence
before SQP; optimizer-selected tolerance release is never folded into action.
The released replay is first recorded at its complete preset timing. The v2
idle-frame rule is then recomputed from the new action, joint and gripper state,
and the resulting indices synchronously filter JSON and both RGB videos.

```bash
# Validate seeds, CSV bounds, retained indices and action alignment only.
uv run python generate_v3_dataset.py --dry-run

# Create datasets/v3; by default 20% of physical rollouts are rerun.
uv run python generate_v3_dataset.py --workers 4

# Continue an interrupted generation without rerunning completed episodes.
uv run python generate_v3_dataset.py --workers 4 --resume
```

The default clone mode uses hard links for unchanged v2 files. Pass
`--copy-mode copy` if v3 must be physically independent of v2. Generation
reports any numerical differences between replayed preset actions and v2 for
diagnosis, but does not force the old serialized actions onto the new rollout.

## Build the current-scene mixed v4 dataset

`generate_v4_dataset.py` takes the exact task manifests and episode counts
from v2 and uses every v2 seed as that slot's first attempt, but replays every
episode with the current robot, camera and workspace code. A failed rollout
automatically advances to a deterministic task-unique replacement seed, up to
10 attempts per slot. Per task, deterministic hashing assigns 80% nominal SQP,
10% ordinary SQP tolerance release and 10% workspace-boundary tolerance
release for each of the 33 robot/geometry task combinations. The latter uses
a uniformly sampled boundary factor in `[0.9, 2.0]`. Non-geometry tasks retain
the 80/20 nominal/tolerance split. Exactly 50% of every task's episodes enable
table, main-camera and lighting domain randomization.

Every recorded 7-D action comes from the preset sequence compiled for that
episode's current object placement. SQP-selected release remains observation
state and is never folded into the action. The following command is safe for
both the first run and every interrupted continuation:

```bash
uv run python generate_v4_dataset.py --workers 4 --resume
```

The parent process atomically updates `datasets/v4/v4_generation.json` after
each completed episode. Resume validates both the generation configuration
and the marker inside every previously completed trajectory before skipping it.

Annotation uses the authored enabled directions in a continuous signed PRE6+POST6 domain [0,30] degrees. The current DSP three-model search selects the minimum-speed qualified complete observation, requiring at least 5mm robot/table clearance. Full kinematic trajectories below the clearance threshold remain speed/distance observations; solver failure remains an incomplete observation. No discrete axis tightening or peak clipping is performed.

The task root contains all fields shared by episodes:

```text
blocks_blue_block_to_plate/
  task_metadata.json
  instructions.json
  manifest.json
  episode_XXXX_seed_N/
```

`task_metadata.json` owns the schema, scene and task identity, control
frequency, action and phase conventions, rotation representation, video
format, controller configuration, objective weights, and the optional
six-dimensional label-file contract. `instructions.json` owns equivalent language commands.
`manifest.json` is only the episode index.

Each episode contains only its unique data:

```text
episode_XXXX_seed_N/
  main_rgb.mp4
  wrist_rgb.mp4
  trajectory.json
  tolerance_labels.json  # optional; attached after base collection
```

Every task keeps a stable internal `task_id` and English `task_name` in
`task_metadata.json`. English task strings never end with a period or other
terminal punctuation.

The task root also contains an editable `instructions.json` with at least one
equivalent English instruction. Episodes select it cyclically with
`episode_index % instruction_count` and store both `instruction_index` and the
resolved `instruction` text.
Append preserves and rereads this file.

Both H.264 MP4 streams and state/action records are synchronized at 10 Hz.
Every RGB frame is rendered at the configured 4:3 source resolution and then
passed through OpenPI's aspect-preserving PIL bilinear `resize_with_pad` before
encoding. The stored videos are therefore directly model-ready 224x224 RGB:
for the default 640x480 render, the image occupies 224x168 pixels with 28 black
rows above and below it. `task_metadata.json` records both the stored
`video.resolution` and `video.source_render_resolution`.
Trajectory record `N` has `video_frame_index=N` and corresponds exactly to
frame `N` in both videos. Actions contain
base-frame translation deltas, base-frame rotation-vector deltas, and a gripper
command (`-1` open, `+1` close). Dataset phases are stored as the unhyphenated
tokens `pregrasp`, `grasp`, `postgrasp`, and `release`; UI labels use
Pre-grasp, Grasp, Post-grasp, and Release.
New collection uses the same causal phase observer as model rollouts, sampled
before applying each 10 Hz command. Planned action labels and future actions
do not assign phases. Grasp ends when measured total finger opening settles.
For presets, Release also waits for the next segment's actual live-planning
boundary: settling during the old release/retraction does not activate the
next segment, and terminal opening stays in Release. Without a preset segment
index, model rollouts retain the causal Release-to-Pre-grasp detector.
Every frame also stores a zero-based `subtask_index`. Presets use the live
segment index; model rollouts infer it from the observed Release-to-Pre-grasp
transition. Existing stored episodes are not rewritten.

This MP4 layout is schema version `8.0`; the collector only supports this
two-video representation.

Base collection contains no stage annotations, stored tolerance coordinate
systems or default tolerance values. A separate script later writes
`tolerance_labels.json`, bound by SHA-256 to that episode's `trajectory.json`.
Pre/Post labels are assigned by `subtask_index` and the row's actual `phase`;
Grasp/Release always resolve to zero. Missing labels are unknown rather than
zero. `load_rotation_tolerance` returns row-aligned `[N,6]` targets in radians,
ordered `[Rx-, Rx+, Ry-, Ry+, Rz-, Rz+]`. The reference is constructed from the
current action-integrated nominal pose. Pre-grasp uses the APP Z-X-Y chart
(`Rz(xi_z) @ Rx(xi_x) @ Rref @ Ry_body(xi_y)`); Post-grasp uses fixed-axis
XYZ/RPY (`Rz(xi_z) @ Ry(xi_y) @ Rx(xi_x) @ Rref`).
The canonical tolerance solve defaults to this real-time nominal frame for
both collection and search, matching the UI default. Legacy stage-endpoint
experiments must request `tolerance_frame_mode="stage_endpoint"` explicitly.
At each live successor boundary, nominal rotation and physical release state
are rebased together before another solve, including when the fingers are
still in Release. Updating only the nominal rotation would transport the old
released offset a second time and produce an unintended orientation command.

`write_bayesian_tolerance_labels` connects selected search observations to this
file through the existing verified complete-rollout peak-label interface.
`annotate_dataset_tolerance.py` supports both direct label JSON and selected
Bayesian observations; neither path changes videos, trajectory or manifest.
See [the format specification](DATASET_FORMAT_ZH.md) for Python and CLI examples.

Absolute EE orientations and nominal targets are serialized as continuous
three-component rotation vectors in the selected robot's base frame. Each
episode starts branch lifting from that robot's Home orientation, and every
following sample selects the equivalent `2*pi` branch
nearest its previous value. Actual EE orientation is additionally aligned with
the current nominal-target branch. This keeps sequential axis-angle data
continuous across the principal-logarithm boundary at 180 degrees. Per-step
actions remain small base-frame relative rotation vectors and are applied by
left multiplication. Tool-frame teleoperation is converted at the UI boundary.
The use of rotation vectors for serialized absolute poses and incremental
actions is independent of the fixed-axis XYZ/RPY convention used for tolerance
coordinates.

## Dataset controller

The preset skill generator supplies 6-D end-effector waypoints at 10 Hz. The
collector uses the maintained single-step constrained IPOPT objective with all
six Cartesian axes configured as Specific-Goal tasks; no rotational tolerance
is released while demonstrations are generated. The active loss has three
weights: squared joint increment (`Δq²`), conditioning (temporarily disabled,
default `0.0`), and
nominal-action EMA scaling of only the current cycle's extra tolerance release
(default `0.1`). The EMA release term is inactive
for all-Specific demonstrations but remains in metadata for runtime
consistency. Joint targets are linearly interpolated at the MuJoCo physics
rate before being sent to the position actuators.

Before recording, the simulator settles for one second with the gripper fully
open. Leading stationary planner dwell is discarded, so trajectory frame zero
contains the first nonzero Cartesian expert action. Each video/state frame is
captured before applying its paired action over the following 100 ms interval;
timestamps start at zero. Collection ends when the final release command has
physically opened both fingers to their maximum positions. An intermediate
release advances to the next planned subtask instead of ending a long episode.
If the generated long-task plan exceeds the legacy frame budget, collection
automatically extends the episode to cover the complete scripted plan.

For the blue box task, the controller's declared release axes remain separate
from learned labels. Its runtime frame has world-vertical Z and a
horizontal Y axis derived from the current nominal orientation. Grasp and
Release keep all rotational axes Specific. Their later labels are always zero
and never inherit neighbouring Pre/Post values.

## Local viewer

Run `uv run python view_dataset.py` from the repository root. The browser is
read-only and discovers every schema-compatible task directory recursively. It
also discovers completed episodes under `benchmark_results` and adapts their
`rollout.json` records to the same video, trajectory, action, phase and
tolerance views; fields unavailable in a rollout remain empty.
The sidebar's 执行类型 selector offers 全部 / 仅无容差 / 仅容差 and updates
episode lists and counts together. It uses manifest `execution_variant`, legacy
`trajectory_type` / `trajectory_is_tolerance`, or benchmark `tolerance_mode`;
boundary-tolerance trajectories count as tolerance. Older dataset entries without
execution flags count as nominal. Optional tolerance labels do not change this
classification. The selection is retained in the URL's `execution` parameter.
It streams both MP4 files with byte-range requests and aligns trajectory,
stage/tolerance annotations, coordinate frames, actions, joints, phases,
gripper state, and optimizer diagnostics to the active video frame.
