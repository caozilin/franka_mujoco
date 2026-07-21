# TaskTol-VLA

**Task-Conditioned Tolerance Learning for Vision-Language-Action Models**

This repository provides a Windows-native MuJoCo workcell for Franka Panda
teleoperation, task-tolerance annotation, RangedIK control, reproducible
demonstration collection, and policy benchmarking.

Task tolerance is an end-effector orientation offset from a VLA nominal target,
expressed along annotated tolerance-frame axes, that does not change task
success. Pick-and-place subtasks use three canonical phases:

- `0 = Transition`: gripper opening/closing or finger motion;
- `1 = Free`: before grasp;
- `2 = Attached`: stable grasp after transition.

Free and Attached each own an independent stage target orientation, tolerance
frame, and three symmetric tolerance limits. Transition inherits the closest
stable annotation.

## Run

```powershell
cd G:\Code\franka_mujoco
uv run python main.py
```

The UI selects RangedIK, DLS, or operational-space impedance control. RangedIK
combines Cartesian tracking, temporal motion, joint limits, manipulability,
and self-collision objectives. Its rotational ranged axes are conditioned on
the active task phase and filtered VLA intent.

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
A separate exporter will map this lossless source schema to LeRobot.

See [tasktol/data/README.md](tasktol/data/README.md) for the current schema.

### Dataset browser

Launch the read-only local viewer after collection:

```powershell
uv run python view_dataset.py
```

It browses every task and episode under `datasets/`, synchronizes the main and
wrist MP4 streams at 0.5x/1x/2x, and links their active frame to a draggable 3D
view of the actual trajectory, nominal and stage targets, EE/tolerance frames,
rotational bounds, actions, joints, phases, gripper state, and optimizer data.
Clicking any time-series chart seeks both videos to the corresponding frame.

## Architecture

```text
tasktol/
  config.py                  shared runtime constants and project paths
  geometry.py                SO(3), axis-angle, and Cartesian action math
  control/
    dls.py                   DLS and null-space controller
    impedance.py             operational-space impedance controller
    ranged_ik/               TaskTol/RangedIK objective and PANOC solver
  simulation/
    robot.py                 Panda handles, home pose, gripper/contact setup
    loader.py                one-scene-per-process MuJoCo model loader
    scenes.py                scene/object registry
    cameras.py               fixed camera calibration
    randomization/           seeded camera/light/table/object randomization
  tasks/
    phases.py                Free/Transition/Attached classifier
    planning/                composable scripted reference skills
    evaluation/              task success and prohibited-contact predicates
    registry.py              scene + task -> authoritative evaluator
  tolerance/
    specification.py         immutable TaskTol annotation schema
    annotations.py           demonstration endpoint annotation
    state.py                 online bounds, EMA intent, transition bias
    counterfactual.py        perturbation-trial records and estimators
  data/                      collection, instructions, seeds, source schema, viewer
  benchmark/                 task outcome and trajectory-quality metrics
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

## Verification

```powershell
uv run python -m tests.test_ranged_ik
uv run python -m tests.test_preset_tasks
uv run python -m tests.test_dataset_annotations
uv run python -m tests.test_task_evaluation
```

Additional tests cover scene isolation, object assets, phase classification,
domain randomization, workcell geometry, and rotational tolerance behavior.
