# OpenPI benchmark

The first benchmark evaluates the conventional, tolerance-disabled output of
the local OpenPI `pi05_franka_mujoco` policy. Tasks and language instructions
are discovered from `datasets/*/task_metadata.json` and `instructions.json`;
the CLI does not maintain a second task-name list.

For the complete policy-predicted TaskTol mode, start the server with the new
32-dimensional output configuration (the generic server itself is unchanged):

```bash
CKPT_DIR=/root/gpufree-data/checkpoints/pi05_franka_mujoco_joint16/franka_mujoco_joint16_lora/5000

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run --no-sync scripts/serve_policy.py \
  --port=8000 \
  policy:checkpoint \
  --policy.config=pi05_franka_mujoco_joint16 \
  --policy.dir="$CKPT_DIR"
```

Then start a ten-episode benchmark in this repository:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10
```

The default is the conventional VLA baseline with all six Cartesian axes
Specific. This remains true even when the joint16 server returns predicted
tolerance: the prediction is recorded but does not affect control. Enable
policy-predicted tolerance release explicitly with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance policy
```

Do not serve this mode with `--policy.config=pi05_franka_mujoco`; that output
transform discards the final nine values. If the three required fields are
missing, the client stops with a configuration-specific error instead of
silently running a different experiment.

Enable the privileged TaskTol oracle comparison with:

```powershell
uv run python benchmark_openpi.py "Blue block -> plate" 10 --tolerance dataset
```

Before each rollout,
the benchmark reruns the dataset's deterministic scripted planner against that
seeded scene. Its last open pose before grasp and last closed pose before
release become the Pre-grasp and Post-grasp stage targets. The tolerance frame uses
the same box rule as dataset annotation, and the symmetric values are read
from task-level `task_metadata.json`. Thus the VLA does not predict tolerance
yet; the benchmark receives privileged, precomputed ground-truth parameters.
Grasp and Release remain fully Specific, matching interactive `main.py`.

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
[base-frame delta XYZ, tool-frame delta rotation vector, gripper command]
```

Actions are integrated at 10 Hz. Every Cartesian axis is a Specific task in
the same full-objective RangedIK controller used for demonstration generation;
no task tolerance is released. By default the client executes all ten actions
in a Pi0.5 chunk before requesting the next chunk.

In `dataset-oracle` and `policy-predicted` modes only the rotational TaskTol
interface changes. In predicted mode, each action row is paired with the same
row of `stage_target_pose`, `tolerance_frame`, and `rotation_tolerance` before
chunking. Pre-grasp and Post-grasp use those predicted parameters; Grasp and
Release remain zero-tolerance Specific stages. The
same runtime phase classifier, intent EMA, one-/two-sided boundary construction,
transition bias, RangedIK objective, and receding optimized target used by
interactive `main.py` are reused. Every raw policy prediction and resulting
per-frame tolerance state is stored in `rollout.json` whether release is enabled
or disabled, supporting controlled ablations.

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
