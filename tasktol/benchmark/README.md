# OpenPI benchmark

The first benchmark evaluates the conventional, tolerance-disabled output of
the local OpenPI `pi05_franka_mujoco` policy. Tasks and language instructions
are discovered recursively from `datasets/v1/**/task_metadata.json` and `instructions.json`;
the CLI does not maintain a second task-name list.

For the complete policy-predicted TaskTol mode, start the server with the
joint19 configuration (the generic server itself is unchanged):

```bash
CKPT_DIR=/root/gpufree-share/checkpoints/pi05_franka_mujoco_joint19/franka_mujoco_joint19_lora/10000

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run --no-sync scripts/serve_policy.py \
  --port=8000 \
  policy:checkpoint \
  --policy.config=pi05_franka_mujoco_joint19 \
  --policy.dir="$CKPT_DIR"
```

Then start a ten-episode benchmark in this repository:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10
```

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

Batch mode always uses only tasks whose metadata belongs to the selected
robot: Panda currently has 25, while xArm7 and UR5e each have 11. Single-task
mode is intentionally broader. It first prefers that robot's own metadata, but
if the task is absent it may reuse another robot's task definition and run the
same registered MuJoCo scene with `--robot`. For example:

```powershell
uv run python benchmark_openpi.py click_bell 2 --robot xarm7 --tolerance off
uv run python benchmark_openpi.py adjust_cylindrical_bottle 2 --robot ur5e --tolerance off
```

Use the dataset directory name for tasks whose natural-language/runtime name
is shared by multiple variants, such as the two bottle tasks or upright/lying
geometry tasks.

The default is the conventional VLA baseline with all six Cartesian axes
Specific. This remains true even when the joint19 server returns predicted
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

This mode uses the joint19 model's filtered target orientation, but replaces
its tolerance prediction with the task/robot directional values extracted
from `datasets/v1_tolerance_summary_v2.csv` and hard-coded in the runtime.
The CSV is not read during evaluation. Grasp and Release remain fully
Specific.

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

Actions are integrated at 10 Hz. Every Cartesian axis is a Specific task in
the same full-objective RangedIK controller used for demonstration generation;
no task tolerance is released. By default the client executes all ten actions
in a Pi0.5 chunk before requesting the next chunk.

Every joint19 action row remains paired with its raw 6D `stage_target_pose`
and six directional `rotation_tolerance` values. The runtime restores the 6D
pose to a 3x3 SO(3) matrix. In Pre-grasp and Post-grasp, pose and tolerance are
filtered independently with `0.75 * old + 0.25 * new`; the six tolerance
values are first clipped independently to non-negative per-axis maxima.
Grasp and Release remain zero-tolerance Specific stages. The runtime derives
`tolerance_frame` from the filtered target using the same deterministic
box-frame rule as dataset annotation. The
same runtime phase classifier, intent EMA, one-/two-sided boundary construction,
transition bias, RangedIK objective, and receding optimized target used by
interactive `main.py` are reused. Every raw policy prediction and resulting
per-frame tolerance state is stored in `rollout.json` whether release is enabled
or disabled, supporting controlled ablations.

Every rollout frame also contains `task_tolerance_ground_truth`. For valid
Pre-grasp/Post-grasp stages this records the seeded preset-demonstration endpoint
as position plus 6D/9D/rotation-vector orientation, together with the six
directional tolerances hard-coded from `v1_tolerance_summary_v2.csv`. Grasp,
Release, and an out-of-range trailing subtask record this field as `null`.

## Results

Each run creates:

```text
benchmark_results/<task>/<timestamp>/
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
