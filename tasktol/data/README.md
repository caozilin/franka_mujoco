# Offline dataset collection

Generate the first supported task as a reproducible batch:

```powershell
uv run python collect_dataset.py --scene Blocks --task "Blue block -> plate" --bs 5
```

The default `--mode overwrite` removes the old episodes and manifest while
preserving the task-level `instructions.json`. Use `--mode append` to preserve
existing episodes, continue from the largest episode index, add newly
randomized seeds, and merge the manifest.

The first attempt uses seed `-1`, which disables domain randomization. If that
attempt succeeds it becomes the first episode; if it fails it is archived and
replaced with a randomized attempt. Every later attempt receives a unique
random unsigned 32-bit seed. Those
values change between batch runs but are persisted in the manifest and episode
JSON; rerunning an individual recorded seed therefore remains deterministic.

`--bs` is the number of **successful** episodes requested. Every attempt is
checked from MuJoCo ground-truth geometry, velocity, gripper contacts, and
prohibited contacts. A failed attempt is moved intact to
`failed_episodes/attempt_.../`, indexed by `failed_episodes/manifest.json`, and
the collector samples a fresh unique random seed until the requested number of
successful episodes has been produced (or `--max-attempts` is reached).

Task success semantics do not live in the collector. They are registered in
`tasktol/tasks/` and are shared with benchmark runners;
the collector only consumes their result to retain or archive an attempt.
Each non-negative seed controls the table, objects, front camera, lighting, and
task-height randomization.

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
`episode_index % instruction_count` and store only `instruction_index`.
Append preserves and rereads this file.

Both H.264 MP4 streams and state/action records are synchronized at 10 Hz.
Trajectory record `N` has `video_frame_index=N` and corresponds exactly to
frame `N` in both videos. Actions contain
base-frame translation deltas, tool-frame rotation-vector deltas, and a gripper
command (`-1` open, `+1` close). Dataset phases are `1=Free`, `0=Transition`,
and `2=Attached`.

This MP4 layout is schema version `3.0`; the collector only supports this
two-video representation.

Stage targets and tolerance frames vary by episode but repeat for many frames.
They are therefore stored once in each episode's `stage_annotations` array.
Every trajectory frame contains a `stage_annotation_id`. The annotation's
`rotation_tolerance_profile` resolves to the actual three-axis tolerance in
task-level `task_metadata.json`.

All absolute EE orientations, nominal targets, stage targets, and tolerance
frames are serialized as three-component rotation vectors in the Panda base
frame. Each episode starts branch lifting from `[pi, 0, 0]`, the Franka Home
orientation, and every following sample selects the equivalent `2*pi` branch
nearest its previous value. Actual EE orientation is additionally aligned with
the current nominal-target branch. This keeps sequential axis-angle data
continuous across the principal-logarithm boundary at 180 degrees. Per-step
actions remain small tool-frame relative rotation vectors.

## Dataset controller

The preset skill generator supplies 6-D end-effector waypoints at 10 Hz. The
collector uses the complete RangedIK optimization objective with all six
Cartesian axes configured as Specific-Goal tasks; no rotational tolerance is
released while demonstrations are generated. Pose tracking, temporal motion,
joint-limit, manipulability, and self-collision terms retain their reference
weights. Joint targets are linearly interpolated at the MuJoCo physics rate
before being sent to the position actuators.

For the blue box task, Free uses rotational tolerance `(0, pi/6, 0)` and
Attached uses `(0, 0, pi/4)`. The tolerance frame has world-vertical Z and a
horizontal Y axis aligned with the stable phase's endpoint orientation.
Transition retains phase label zero but inherits the closest stable phase's
target, frame, and tolerance; its first and second halves use the preceding and
following stable phase respectively.

## Local viewer

Run `uv run python view_dataset.py` from the repository root. The browser is
read-only and discovers every schema-compatible task directory recursively.
It streams both MP4 files with byte-range requests and aligns trajectory,
stage/tolerance annotations, coordinate frames, actions, joints, phases,
gripper state, and optimizer diagnostics to the active video frame.
