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
6. The maintained single-step IPOPT solve optimizes direct joint angles. Its
   active secondary objective contains exactly two terms: squared joint
   increment (`Δq²`) and the nominal-action EMA scaling of only that cycle's
   extra release (default
   `0.1`). Acceleration and jerk are evaluation metrics only, not optimization
   losses. The former conditioning term (`w_c`) is suspended and cannot be
   enabled through maintained runtime paths;
7. the resulting joint target is interpolated at the MuJoCo physics rate.

UI execution, counterfactual simulation, dataset collection, and benchmark
rollouts all call the single public `PresetSimulationBackend` in
`tasktol.simulation.preset_runtime`. Tasks provide configuration, targets, and
evaluator implementations; they do not provide execution loops. The backend
owns interpolation, joint-reference tracking, gripper motion, MuJoCo stepping,
and evaluator scheduling. Playback speed is an input to that backend; it is not
a separate execution implementation. All four paths use the same task-specific
controller joint bounds. Any actual robot/table or robot/self geometry contact
(`contact.dist <= 0`) is a terminal collision in every path; penetration depth
is retained only as diagnostic data and is never a failure threshold.

Grasp and Release are rigid and carry no tolerant directions. Frame, bound,
and mask updates within a semantic stage never recapture the handoff pair.
The pair is scoped to one manipulation subtask: its Pre-grasp realization is
transported through that subtask's Post-grasp motion, then discarded when the
completed Release transitions to the next subtask's Pre-grasp stage.  The new
subtask anchors its rotational reference to its own nominal trajectory.
Only the active subtask's frames and nominal actions are planned.  At each
subtask boundary, the accepted optimized end-effector target becomes the new
nominal zero, accumulated tolerance/release bias and filter history are cleared,
and the next subtask is planned from that boundary pose against the live scene.
This is a rebase, not a commanded motion back to an older nominal pose.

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

For a recorded sequence `q_0, ..., q_T`, acceleration uses the backward second
difference
`(q_t - 2 q_(t-1) + q_(t-2)) / dt^2` and is averaged only over `t = 2, ..., T`.
Initialization placeholders are not metric samples, so the denominator is
`T - 1`. Jerk follows the same rule and begins only when four joint samples
exist. Missing derivative samples are retained as missing in diagnostic traces,
not converted to zeros.

The standard benchmark reports the full-Jacobian minimum singular value at
each optimized 10 Hz waypoint. `trajectory_metric_domains.optimized_10hz`
contains `minimum_sigma_min_full`, the minimum value across the complete
rollout. The episode result exposes the same optimized trajectory summary, and
task aggregation reports the mean of these per-rollout minima across episodes.
It captures the worst-conditioned waypoint of the trajectory; higher is
better. This evaluation-only metric is computed at optimized waypoints, so it
adds no high-frequency SVD work to the physics feedback loop and is not an
optimization loss. The geometric metric diagnostic additionally reports its
per-seed paired change between strict and tolerance conditions.

## Planned extension points

- Counterfactual annotation operates independently per episode seed. It
  searches directional Pre/Post bounds per subtask from last to first and does
  not aggregate task-level success percentages.
- Benchmark environments implement the small interface in
  `tasktol.benchmark.runner` and may wrap MuJoCo or a real robot.
- VLA clients implement `ActionPolicy`; the OpenPI websocket adapter is kept
  optional under `tasktol.policies.openpi`.
- New task scenes register one planner and one evaluator without modifying the
  collector or benchmark core.

## Current optimizer boundary

Only the single-step constrained IPOPT path is active. The `block_sqp` package
remains in the repository for historical experiments and future work, but its
runtime entry points are explicitly marked disabled and no current UI,
benchmark, or collector invokes them.
