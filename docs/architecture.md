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

1. a semantic stage transition captures the paired physical and nominal
   orientations `R_opt,s` and `R_nom,s` without overwriting the nominal planner
   state;
2. the VLA or keyboard supplies a nominal 6-D Cartesian increment;
3. the tolerance frame and both directional limits are filtered once with the
   same stage-local EMA coefficient;
4. constrained IPOPT transports the physical handoff by the nominal base-frame
   motion, `R_ref,k = (R_nom,k @ R_nom,s.T) @ R_opt,s`, and evaluates fixed-XYZ
   coordinates about that reference in the filtered tolerance frame;
5. Specific axes are hard zero equalities and tolerant axes are hard box
   inequalities. If the accepted pose is outside a contracted predicted box,
   only that violated side is enlarged to the current coordinate;
6. SQP optimizes the existing motion, joint-limit, manipulability,
   self-collision, and release-preference objectives inside those constraints;
7. the resulting joint target is interpolated at the MuJoCo physics rate.

Grasp and Release are rigid and carry no tolerant directions. Frame, bound,
and mask updates within a semantic stage never recapture the handoff pair.
The pair is scoped to one manipulation subtask: its Pre-grasp realization is
transported through that subtask's Post-grasp motion, then discarded when the
completed Release transitions to the next subtask's Pre-grasp stage.  The new
subtask anchors its rotational reference to its own nominal trajectory.
All subtask frames and nominal actions are planned before execution.  Runtime
tolerance realization never rebuilds a later subtask from the measured
end-effector pose; only the subtask-local constrained controller reacts online.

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
