# Offline dataset collection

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

To collect only the gray Click Bell model (`click_bell_base0`, variant 0),
without sampling the blue model, use:

```powershell
uv run python collect_dataset.py --single-task --robot panda --scene "Click Bell" --task "Click the bell" --episodes 200 --variant-index 0 --output datasets/panda/bell/click_bell
```

完整的 schema 7.0 中文字段、坐标系、时序对齐和训练读取说明见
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
degrees of its initial upright axis for the same five stable frames.  Offline
task-level counterfactual annotation reuses this evaluator:

```powershell
uv run python annotate_tolerance.py --list-training-tasks
uv run python annotate_tolerance.py --scene geometry_plate_box_upright --task geometry_plate_box_upright --robot panda --trials 5 --success-rate 0.8 --bs 5
```

To annotate every registered task that is actually present in a collected
dataset, pass the collection root and select the robot. The annotation and
trial cache remain in each source task directory:

```powershell
uv run python annotate_tolerance.py --dataset-root datasets/v1 --robot panda --trials 50 --bs 10
```

## Build the mixed-observation v3 dataset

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

Passing a rollout output root automatically enables final per-episode SQP
rollout export. The source layout `datasets/v1/panda/<scene>/<task>` is
mirrored as `datasets/v1_tolerance/panda/<scene>/<task>`; source episodes are
not modified. `--bs` controls both counterfactual simulation and final video
rollout rendering; each render worker writes only its own episode directory,
while the parent process writes the manifest and atomically publishes the
completed task:

```powershell
uv run python annotate_tolerance.py --dataset-root datasets/v1 --rollout-output datasets/v1_tolerance --robot panda --trials 50 --bs 10
```

Batch annotation resumes at task granularity. A task is skipped when its final
`tolerance_annotation.json` exists and, when rollout export was requested, its
mirrored final `manifest.json` also exists. Hidden `.render-*` directories are
atomic export staging areas and never count as completion. Incomplete tasks
automatically reuse every compatible completed rollout in their trial cache;
`--restart` explicitly forces all tasks to be recomputed. `--reuse-cache` is
only needed by the legacy single-task interface.

`--scene` and `--task` accept only the canonical IDs from the curated training
registry. The annotator resolves their runtime scene, runtime task, variants,
and tolerance mask from that single registration; generic runtime scenes such
as `Adjust Bottle` are intentionally rejected.

The annotation searches Post-grasp first, testing both directions of each
tolerance-frame axis. A held-out Post-only optimizer simulation is then logged;
its correction hook currently defaults to a no-op. The resulting Post-grasp
bounds are locked and released during every subsequent Pre-grasp single-axis
trial. Finally, a joint optimizer simulation is logged for the Pre-grasp
correction hook, which also defaults to a no-op. Every optimizer rollout stores
task outcome, hard-failure reasons, joint acceleration, joint jerk,
manipulability, and total joint movement. Position and pose tracking errors are
not annotation-quality metrics. Raw resumable trials and the final six
directional task bounds are written beside the robot-specific task dataset.
Reaching an arm-joint limit is likewise diagnostic only: it does not reject or
terminate a rollout because later motion may redistribute the pose across the
remaining joints. Physical joint bounds remain enforced by the controller.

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
format, controller configuration, objective weights, and task-level rotation
tolerance profiles. `instructions.json` owns equivalent language commands.
`manifest.json` is only the episode index.

Each episode contains only its unique data:

```text
episode_XXXX_seed_N/
  main_rgb.mp4
  wrist_rgb.mp4
  trajectory.json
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
Every frame also stores a zero-based `subtask_index`. It advances after a
completed Release-to-Pre-grasp transition, so repeated pick-place cycles in a
long task keep independent stage endpoints and tolerance annotations.

This MP4 layout is schema version `7.0`; the collector only supports this
two-video representation.

Stage targets and tolerance frames vary by episode but repeat for many frames.
They are therefore stored once in each episode's `stage_annotations` array.
Every trajectory frame contains a `stage_annotation_id`. The annotation's
`rotation_tolerance_profile` resolves to six non-negative directional rotation
magnitudes in `[Rx negative, Rx positive, Ry negative, Ry positive, Rz negative,
Rz positive]` order from
task-level `task_metadata.json`. These values bound fixed-axis XYZ/RPY
coordinates in the stage tolerance frame. With `[roll, pitch, yaw]`, the
offset is composed as `Rz(yaw) @ Ry(pitch) @ Rx(roll)` (fixed X, then fixed Y,
then fixed Z). Multi-axis bounds therefore describe one ordered Euler chart,
not component-wise bounds on a rotation vector.

Each phase run's stage target is its final `nominal_target_pose`, not its
measured `ee_state`. The tolerance frame is constructed from that same nominal
orientation, so controller tracking error remains only part of the observation
and cannot bias task-tolerance labels.

All absolute EE orientations, nominal targets, stage targets, and tolerance
frames are serialized as three-component rotation vectors in the Panda base
frame. Each episode starts branch lifting from `[pi, 0, 0]`, the Franka Home
orientation, and every following sample selects the equivalent `2*pi` branch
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

For the blue box task, Pre-grasp uses rotational tolerance `(0, pi/6, 0)` and
Post-grasp uses `(0, 0, pi/4)`. The tolerance frame has world-vertical Z and a
horizontal Y axis aligned with the phase endpoint orientation. Grasp and
Release execute with `(0, 0, 0)` and therefore keep all rotational axes
Specific. In the saved supervision, Grasp retains its `grasp` phase label but
its first half references the Pre-grasp annotation and its second half the
Post-grasp annotation. Release references its own zero-tolerance annotation.

## Local viewer

Run `uv run python view_dataset.py` from the repository root. The browser is
read-only and discovers every schema-compatible task directory recursively. It
also discovers completed episodes under `benchmark_results` and adapts their
`rollout.json` records to the same video, trajectory, action, phase and
tolerance views; fields unavailable in a rollout remain empty.
It streams both MP4 files with byte-range requests and aligns trajectory,
stage/tolerance annotations, coordinate frames, actions, joints, phases,
gripper state, and optimizer diagnostics to the active video frame.
