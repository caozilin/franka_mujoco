# OpenPI benchmark

The first benchmark evaluates the conventional, tolerance-disabled output of
the local OpenPI `pi05_franka_mujoco` policy. When a collected dataset exists,
tasks and language instructions are discovered recursively from
`datasets/v1/**/task_metadata.json` and `instructions.json`. If no tasks have
been collected for the selected robot, the benchmark automatically uses the
curated task and instruction registry bundled with this repository. A real
dataset remains authoritative and additionally supplies demonstration-derived
rollout deadlines; the built-in catalogue uses the collection default of 600
frames plus the normal five-second benchmark margin.

For the complete policy-predicted TaskTol mode, start the server with the
joint15 configuration (the generic server itself is unchanged):

```bash
CKPT_DIR=/root/gpufree-share/checkpoints/pi05_franka_mujoco_joint15/franka_mujoco_joint15_lora/10000

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 \
uv run --no-sync scripts/serve_policy.py \
  --port=8000 \
  policy:checkpoint \
  --policy.config=pi05_franka_mujoco_joint15 \
  --policy.dir="$CKPT_DIR"
```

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
It also appends exactly one of `tolerance-off`, `tolerance-dataset`, or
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
boundary, run the 15 Geometric Basis Tasks with any positive episode count:

```bash
uv run python benchmark_openpi.py --all-workspace-boundary-tasks \
  --episodes-per-task 3 \
  --robot panda \
  --dataset-root datasets/v1 \
  --workspace-boundary-distance-min 1.0 \
  --workspace-boundary-distance-max 1.0 \
  --tolerance policy \
  --run-name joint15_workspace_boundary
```

All 15 tasks move only the source object to the workspace boundary. The
Post-grasp target object stays at its normal placement: the plate remains
nominal in the nine tray tasks, the white target remains nominal in four
region tasks, and the narrow box remains nominal in two insertion tasks.
Panda, xArm7 and UR5e each load their own
`<robot>_workspace_boundary_v2.npz` surface. Factor 1 is the IK curve; every
0.1 adds 5 cm along its XY normal. The complete object footprint is clipped to
the far-50-cm, central-90% rectangle and may touch, but never cross, an edge.
Every `rollout.json` records the requested/effective factor, signed offset,
normal, saturation and final endpoint. Do not combine this suite with the
legacy `--placement-difficulty` option.

Batch mode always uses only tasks whose metadata belongs to the selected
robot. Without a collected dataset, the equivalent built-in catalogue contains
24 Panda tasks and 15 Geometric Basis Tasks each for xArm7 and UR5e.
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
  --replan-steps 10 \
  --host 127.0.0.1 \
  --port 8000 \
  --run-name v3_press_button_tol_handoff_pregrasp10 \
  --model-name pi05_franka_mujoco_v3_joint15_30000
```

Every episode's `rollout.json` records `episode.preset_handoff` and labels each
frame's `action_source` as either `preset_ipopt` or `vla_closed_loop`.

The default is the conventional VLA baseline with all six Cartesian axes
Specific. This remains true even when the joint15 server returns predicted
tolerance: the prediction is recorded but does not affect control. Enable
policy-predicted tolerance release explicitly with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance policy
```

Do not serve this mode with `--policy.config=pi05_franka_mujoco`; that output
transform omits the TaskTol fields. If either required field is
missing, the client stops with a configuration-specific error instead of
silently running a different experiment.

Enable the privileged ground-truth tolerance comparison with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance dataset
```

This mode works with the conventional seven-action `pi05_franka_mujoco`
policy. The policy supplies only physical actions; the benchmark replaces both
the stage target orientation and rotational tolerance with privileged truth.
The target is the seeded preset-demonstration stage endpoint, and the
task/robot directional tolerance values are extracted from
`datasets/v1_tolerance_summary_v2.csv` and hard-coded in the runtime. The CSV
is not read during evaluation. Grasp and Release remain fully Specific.

The two positional arguments are the dataset task name and rollout count.
Useful options are:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --seed -1 --host 127.0.0.1 --port 8000
uv run python benchmark_openpi.py "Blue block -> plate" 10 --seed 1234 --max-steps 600 --replan-steps 10
```

Use the same varying object/grasp cases without camera, table or lighting
interference with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --no-environment-randomization
```

This can be combined with `--tolerance dataset` or `--tolerance policy`. The episode seed still controls the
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
all six Cartesian axes are Specific. The client still executes all ten actions
in a Pi0.5 chunk before requesting the next chunk, while SQP is solved anew for
each 10 Hz row.

The active single-step secondary objective has two weights: `Δq²` and
nominal-action EMA scaling of only that
cycle's extra tolerance release (default `0.1`).
Acceleration and jerk are recorded for evaluation only. Whole-stage Block
optimization is currently disabled.
The former conditioning objective (`w_c`) is suspended and maintained runtime
and benchmark paths reject attempts to enable it.

Derivative metrics exclude initialization placeholders. Given joint samples
`q_0, ..., q_T`, acceleration is the mean magnitude of the `T - 1` valid
backward second differences for `t = 2, ..., T`; the first two joint samples do
not contribute to either its numerator or denominator. Jerk begins after four
joint samples. Diagnostic RMS and phase-boundary extrema independently ignore
missing acceleration and jerk entries.

Every joint15 action row remains paired with its raw 2D `tolerance_frame_code`
and six directional `rotation_tolerance` values. In Pre-grasp and Post-grasp,
the code is normalized (or falls back stage-locally), converted to a
gravity-aligned SO(3) frame, then filtered with the existing SO(3) EMA; the six tolerance
values are first clipped independently to non-negative per-axis maxima. They
bound fixed-axis XYZ/RPY coordinates in the stage tolerance frame, composed as
`Rz(yaw) @ Ry(pitch) @ Rx(roll)`; they are not rotation-vector components.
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
benchmark_results/<task>/<model>_tolerance-<off|dataset|policy>_<timestamp>/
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
and one inference every ten frames can be run with:

```bash
uv run python benchmark_offline_observations.py \
  geometry_plate_box_upright geometry_plate_ball apple_then_banana_to_tray \
  --seeds-per-task 5 \
  --replan-steps 10 \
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

## Geometric kinematic diagnostics

The standard multi-rate evaluator records the full-Jacobian minimum singular
value at optimized 10 Hz waypoints. The `optimized_10hz` trajectory summary
contains `minimum_sigma_min_full`, the minimum of all per-waypoint
`sigma_min_full` values in the complete rollout. The benchmark episode exposes
this as `optimized_10hz_trajectory.minimum_sigma_min_full`, and task
aggregation reports `mean_minimum_sigma_min_full`, the mean of the per-rollout
minima across episodes. This is the worst waypoint within each rollout; higher
is better. The specialized `benchmark_geometry_metric_diagnostics.py` reports
the same metric for each condition and includes strict-versus-release
seed-paired changes. It is computed only at optimized waypoints (no SVD on the
high-frequency feedback path) and adds no solver loss term.
