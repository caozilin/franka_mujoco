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

`ranged_ik/losses.py` implements equations 6--11:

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

The default UI intentionally retains the user's pose-only experiment: all
non-pose weights are zero but their original values are kept in code comments.
Use `--ranged-full-objective` to enable the author branch's full objective
weights (including 0.01 per self-collision pair).  Environment collision is
not included because it is also commented out in the author branch.

## Solver

The pure-Python solver ports the active OpEn 0.7.7 PANOC path used by the
author branch: local-Lipschitz initialisation, projected forward--backward
residual, dynamic Lipschitz update, C-BFGS guarded L-BFGS, and FBE line search.
The desktop integration additionally has iteration and wall-clock budgets for
interactive responsiveness; the returned command is the projected half-step.
