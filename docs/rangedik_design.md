# RangedIK implementation notes

This directory is a local Python reproduction of the kinematic optimisation
framework in Wang et al., *RangedIK*, ICRA 2023.  It intentionally keeps
MuJoCo rendering/physics separate from optimisation.

## Problem solved each teleoperation update

```text
q* = argmin_q Σj wj fj(χj(q))
     subject to q_lower <= q <= q_upper
```

Joint positions are hard bounds.  The renderer interpolates the resulting
10 Hz joint waypoint at the 1 kHz actuator loop; this interpolation is outside
the optimisation problem, as it is in the original per-instant formulation.

## Implemented paper losses

`tasktol/control/ranged_ik/losses.py` implements equations 6--11:

- `groove`: specific target;
- `swamp`: a range of equally-valid values;
- `swamp_groove`: an acceptable range with a preferred value.

The Wall scale uses the paper's calibration: the boundary has 95% of the wall
height.  All objective components retain their constant offsets, which makes
the diagnostic cost comparable across frames while not changing gradients.

## Current tasks

- Active Cartesian axes (`W/S` ... `U/O`): exact pose tasks (Groove).
- Released axes (`1` ... `6`): omitted tasks, i.e. the full unrestricted
  range.  This preserves the earlier teleoperation semantics.
- Velocity, acceleration and jerk: specific zero tasks over the joint-step
  history.
- Per-joint soft limits and Yoshikawa manipulability.
- The author's centreline self-collision task for all non-adjacent Panda link
  pairs (5 cm capsule radius).

Pose position and scaled-axis orientation errors are evaluated in the target
end-effector frame, following equations 12--13.  Keyboard orientation targets
remain incremented in the current tool frame.

`RangedIK.set_axis_task(axis, AxisTask(...))` exposes the complete Cartesian
task vocabulary to experiments without changing keyboard semantics.  Example:
`AxisTask(TaskKind.PREFERRED_RANGE, lower=-0.02, upper=0.02, goal=0.0)`.

## Symmetric rotational tolerance and VLA intent

The live RangedIK path treats the current VLA rotation increment as an
unfiltered nominal command.  Filtering is applied only to a per-axis activity
memory used by the tolerance-use penalty.  The effective activity is
`max(current_activity, filtered_activity)`, so motion onset is immediate while
recent intent decays gradually after the command stops.

For a symmetric tolerance with half-width `tau`, RangedIK penalizes the
normalized instantaneous release residual: the candidate pose minus the pose
obtained by applying the current VLA increment to the measured pose. Its
smoothly approximated Elastic-Net-shaped cost is
weighted between a strictly positive idle value and the full active value,
quadratically in activity by default.  The existing finite range remains the
admissible interval enforced by the existing range wall, and the existing
joint velocity, acceleration, and jerk terms continue to discourage fast or
oscillatory corrections.  This
dynamic penalty is enabled only by `RangedIK`; the constrained and block SQP
objectives retain their previous behavior.

RangedIK evaluates absolute rotation error from the nominal target, so its
finite bounds remain fixed at the symmetric tolerance centre. The measured
error is not subtracted from those bounds again. If measurement is already
outside the interval, the temporary absolute-error interval includes the
current error and the nearest valid boundary, allowing hold or recovery
without permitting a larger overshoot. There is no accumulated
"tolerance-used" state.

Tolerance membership is always evaluated against the fixed stage target. For
RangedIK, that fixed-target interval is translated into the optimizer's
moving-nominal error coordinate without changing its physical endpoints. The
instantaneous VLA residual goal is clipped to this translated interval: once
OUT, an outward command may hold but cannot request a larger violation, while
an inward command remains available for recovery.

At or outside the fixed-stage boundary, the instantaneous residual reference
is held at the current admissible rotation and that rotational axis receives
full penalty weight. This acts in task space, so translation and redundant
joint motion remain available; the complete joint step is never frozen or
scaled merely because one rotational coordinate reached its bound.

Telemetry keeps all references explicit. `actual_task_error_rad` is the
measured end-effector rotation minus the fixed stage target stored by the
tolerance state. `boundary_error_rad` uses the same fixed reference after
subtracting the captured post-grasp bias. A moving VLA nominal must never be
used for either statistic. `controller_target_error_rad` separately reports
released-controller-target minus measurement, while `nominal_task_error_rad`
reports measurement minus the moving VLA nominal target.

The default UI configuration uses the author branch's full objective
weights (including 0.01 per self-collision pair).  Environment collision is
not included because it is also commented out in the author branch.

## Solver

The pure-Python solver ports the active OpEn 0.7.7 PANOC path used by the
author branch: local-Lipschitz initialisation, projected forward--backward
residual, dynamic Lipschitz update, C-BFGS guarded L-BFGS, and FBE line search.
The desktop integration additionally has iteration and wall-clock budgets for
interactive responsiveness; the returned command is the projected half-step.
