# TaskTol-VLA architecture

## Stable domain concepts

The project separates task semantics from the process that consumes them.
`tasktol.tasks` defines phases, planners, and authoritative success evaluators.
`tasktol.tolerance` defines labels and online tolerance behavior. Neither is
owned by data collection or benchmarking.

An immutable `StageTolerance` contains exactly three rotational quantities:

1. stage target orientation in base-frame continuous rotation-vector form;
2. tolerance-frame orientation in the same representation;
3. three non-negative symmetric limits in radians.

A zero limit is Specific; a positive limit is Ranged. Translation remains in
the Panda base frame and is currently Specific.

## Runtime path

At each 10 Hz action step:

1. the VLA or keyboard supplies a nominal 6-D Cartesian increment;
2. rotational intent is mapped to the fixed tolerance frame and EMA-filtered;
3. the measured EE orientation is compared with the active stage target in
   tolerance coordinates, including the fixed Attached transition bias;
4. ranged directions receive one- or two-sided per-step intervals according
   to their measured position relative to the task bounds;
5. constrained SQP uses the pre-SQP rotation reference, enforces Cartesian tasks, and optimizes motion
   smoothness, joint limits, manipulability, and self-collision;
6. the resulting joint target is interpolated at the MuJoCo physics rate.

Transition is rigid and carries no released directions. On
Transition-to-Attached, the inherited orientation offset is captured only as
an error-coordinate bias; it does not add a new objective or command motion.

## Data and evaluation

The source dataset is intentionally richer than a training interchange format.
It preserves videos, nominal actions, actual state, stage/tolerance labels,
seeds, domain randomization, and optimizer diagnostics. A versioned exporter
will generate LeRobot without coupling the simulator to a changing external
layout.

Task evaluators inspect MuJoCo privileged geometry, velocity, and 1 kHz
contacts. The same evaluator is used to filter demonstrations and score
benchmark policies. Benchmark aggregation adds completion rate, collision
rate, elapsed time, joint movement, velocity, acceleration, jerk,
manipulability, and pose error.

## Planned extension points

- Counterfactual calibration consumes `PerturbationTrial` records and produces
  task-level symmetric tolerance estimates.
- Benchmark environments implement the small interface in
  `tasktol.benchmark.runner` and may wrap MuJoCo or a real robot.
- VLA clients implement `ActionPolicy`; the OpenPI websocket adapter is kept
  optional under `tasktol.policies.openpi`.
- New task scenes register one planner and one evaluator without modifying the
  collector or benchmark core.
