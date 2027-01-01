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
3. the nominal increment first advances the independent nominal pose. In the
   maintained real-time mode, that advanced pose determines the frozen
   tolerance frame `F`. APP decomposes the world rotation vector in the
   basis `[F[:,0], R_nom[:,1], F[:,2]]` before taking absolute values.
   EXEC uses the orthonormal frame `F`. Transition phases and near-vertical
   closing axes (`abs(R_nom[2,1]) >= 0.98`) reset action history. The
   default clipped leaky integrator uses decay 0.85 and smoothstep thresholds
   0.2° and 3°. The directional limits have their own filter.
4. APP uses the nominal reference and its ZXY chart with a body-axis spin.
   EXEC uses the handoff reference `R_nom,k @ R_nom,s.T @ R_opt,s` and
   extrinsic XYZ. The carry in either phase is
   `R_nom,k @ R_nom,j.T @ R_cmd,j` for the last accepted pair at step j.
5. Specific axes are hard zero equalities. Open axes use the final effective
   bounds after any configured recovery. Keep the raw carry coordinates for
   boundary processing. Clip them to this final box and zero strict axes to
   freeze the damping baseline.
6. The single-step objective adds weighted squared coordinate differences
   to squared joint motion. Candidate coordinates and the clipped baseline
   use the same stage reference and chart. The objective and constraints
   share the coordinate Jacobian. The default maximum damping weight is 10.
   Cache version 89 separates these replays from earlier rotation semantics.
7. the resulting joint target is interpolated at the MuJoCo physics rate.

UI execution, counterfactual simulation, dataset collection, and benchmark
rollouts all call the single public `PresetSimulationBackend` in
`tasktol.simulation.preset_runtime`. Tasks provide configuration, targets, and
evaluator implementations; they do not provide execution loops. The backend
owns interpolation, joint-reference tracking, gripper motion, MuJoCo stepping,
and evaluator scheduling. UI playback speed changes only the wall-clock
scheduler: each display frame executes more or fewer complete calls to this
same backend, with the original physics timestep, 10 Hz action stream,
interpolation, gripper speed, and optimizer budget. It never merges trajectory
frames or multiplies command velocities. The UI's `Simulation speed ×` field
(and `--simulation-speed-scale`, also available as `--teleop-speed-scale`)
controls this presentation multiplier; hardware throughput may limit the
achieved rate. Headless `--no-viewer` execution remains unthrottled. All four
paths use the same task-specific controller joint bounds. Any actual robot/table or robot/self geometry contact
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

The standard comparison table always begins with four metrics in this order:
**joint speed, joint acceleration, Yoshikawa manipulability mY, and σmin**.
All four use the full optimized 10 Hz command trajectory. Speed is mean L2
joint increment divided by `TELEOP_DT`; acceleration is the mean L2 backward
second difference over valid samples. mY is the mean clipped Yoshikawa value
from the full Jacobian, and σmin is the full-trajectory minimum of its smallest
singular value. `standard_kinematic_metrics` extracts these values into
`standard_metrics`. Completion, solver timing, rejection counts, jerk, pose
errors and other sampling domains are supplementary information.
Definitions and field mappings are in [the benchmark documentation](../tasktol/benchmark/README.md#四个标准指标).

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

Robot–table clearance uses the collision geometries. For an invalid MuJoCo
distance, the recorder can recover exact separation from the tabletop's top face
when a lowest collision-mesh or box vertex projects inside that face and the
robot geometry lies above it. Other invalid pairs contribute a conservative
bound from the world-space bounding boxes. The minimum and optional per-frame
samples expose `distance_kind` to identify geometric fallbacks. The recorder
also counts invalid queries and both fallback types.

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

Single-step constrained IPOPT remains the default. Presets can use
`--preset-horizon 10` in the UI or `BenchmarkEnvironmentConfig.preset_horizon=10`
in offline diagnostics. Both enter `solve_stage_relative_target` and
`IpoptIK.solve`. A Block is optimized once, then all H joint targets are executed
in order at 10 Hz through `PresetSimulationBackend`. There is no reoptimization
inside the block. Stage boundaries truncate H; a one-knot block uses single-step
IPOPT. All block knots must pass nonlinear feasibility before execution begins.
Each consumed command is checked against the live constraints without solving
again. Failure ends the preset in both UI and offline execution via the shared
`PresetSimulationBackend.optimizer_should_abort` rule; the last command is held.

Each knot gets its action-integrated nominal target, real-time nominal frame,
and predicted action activation. The current handoff and accepted command
and nominal pair are frozen for transport to future targets. The shared
per-knot objective includes incremental damping, and squared joint motion couples
neighboring knots. The future accepted release is not simulated in the window.

Warm starts initialize the next block by extrapolating the last joint increment
of the previous completed block, clipped to joint limits. With
`--no-block-warm-start` or `block_warm_start=False`, all knots start at the last
accepted command. Warm starts reuse primal values only; executed commands own
physical motion history. Cancellation clears pending knots without resetting
that history. UI speed changes take effect at the next block boundary.

Defaults remain 20 iterations and 95 ms CPU time per solve. The seed 11 full
block diagnostic uses explicit `--ipopt-max-iterations 100 --ipopt-max-time 0.95`
to obtain feasible complete blocks; its budget must be stated with the results.
`solver_called`, `block_horizon`, and `block_knot_index` distinguish optimization
from cached execution in every recorded frame. Solver timing summaries include
only actual optimization calls.


### 训练任务接近距离

训练任务最后一次下降前的预留距离统一使用
`tasktol.tasks.planning.types.PREGRASP_CLEARANCE_M`（0.05 m）。
共用抓取、两种扶瓶和白板按抓取位姿计算；按钮按补偿夹爪几何后的
未按压接触位姿沿表面法向计算，包含其 0.018 m 精细接近段。
搬运、提起和扶瓶翻转的避碰高度由各任务另外计算。
