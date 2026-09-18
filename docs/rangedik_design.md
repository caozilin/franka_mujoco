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

## Stage-relative rotational tolerance and VLA intent

The live controller path treats the current VLA rotation increment as an
unfiltered nominal command. Filtering is applied only to a per-axis activity
memory that scales the incremental-release penalty. The effective activity is
`max(current_activity, filtered_activity)`, so motion onset is immediate while
recent intent decays gradually after the command stops.

At a semantic stage transition the constrained controller captures the paired
physical and nominal SO(3) handoff `(R_opt,s, R_nom,s)`. Each cycle transports
the physical handoff by the nominal base-frame motion,
`R_ref,k = (R_nom,k @ R_nom,s.T) @ R_opt,s`; the nominal trajectory remains
owned by the action integrator and is never overwritten by an optimized
command. This ordering makes a rigid grasp follow the authored base-frame
motion even when the handoff release and later motion do not commute. Candidate
errors are ordered fixed-XYZ coordinates of
`F_k.T @ R_fk(q) @ R_ref,k.T @ F_k`.

The captured pair belongs to exactly one manipulation subtask.  It transfers
that subtask's Pre-grasp realization into its Post-grasp motion and is cleared
when Release completes and the next subtask enters Pre-grasp.  The next
subtask therefore begins from its own nominal rotational reference rather than
inheriting an offset from the previously manipulated object.
Multi-subtask nominal frames and actions are compiled in full before execution;
accepted tolerance release does not trigger live-pose replanning of a suffix.

The tolerance frame and signed directional limits are filtered once per outer
cycle with one stage-local EMA coefficient. Frame filtering follows the SO(3)
log/exp update, while limit filtering is Euclidean. A stage transition resets
both filters to that stage's first raw prediction; mask, frame, or limit changes
inside the stage do not recapture the handoff pair.

The discrete tolerant/Specific mask comes from the current raw/clipped
descriptor, not from EMA magnitudes: a raw zero becomes Specific immediately
even while an earlier positive bound is still decaying. After axis tasks are
built, their final kinds are the sole constraint truth—`FLAT_RANGE` derives the
release mask and `SPECIFIC` derives equality rows. That same derived mask is
used for active DOFs, the frozen release step, and telemetry.

The constrained IPOPT backend makes every Specific coordinate a hard zero
equality and every tolerant coordinate a hard lower/upper inequality. For a
current predicted box `[l, u]`, the controller first transports the previously
accepted spatial release to the current stage reference, producing `R_carry`.
It then recomputes the carried baseline
`e_base = xyz(F.T @ R_carry @ R_ref.T @ F)` in the current frozen tolerance
chart and uses `[min(l, e_base), max(u, e_base)]`. Normal nominal/reference
motion therefore does not itself enlarge the tolerance region. A carried
realization already outside the newly predicted box may hold or move inward,
but cannot move farther outward. This is a minimal one-sided constraint
relaxation. No accumulated release, Euler bias, clipped release target, or
violation-dependent recovery objective is used.

The accepted optimized rotation and its paired accepted nominal rotation are
physical SO(3) snapshots. Their accepted spatial release is
`D_acc = R_acc @ R_ref,acc.T`. Each outer cycle holds that transform fixed and
forms `R_carry = D_acc @ R_ref,current`; it does not left-multiply the accepted
pose by reference motion. Physical SO(3) release is transported; fixed-XYZ
coordinates are recomputed in the current chart and are never propagated as
state. The stateless
`constraint_consistent_release_loss_reference` projection preserves tolerant
coordinates of `R_carry` and zeros Specific coordinates in the current frame,
producing frozen `R_loss`. The TaskTol objective uses only
`delta(q) = xyz(F.T @ R_fk(q) @ R_loss.T @ F)` on tolerant axes. It never
subtracts coordinates from different frames, clips a solution, or propagates
`R_loss` as a control reference. The published waypoint is exactly the
publishable SQP solution.

The default UI configuration uses the author branch's full objective
weights (including 0.01 per self-collision pair).  Environment collision is
not included because it is also commented out in the author branch.

## Solver

The pure-Python solver ports the active OpEn 0.7.7 PANOC path used by the
author branch: local-Lipschitz initialisation, projected forward--backward
residual, dynamic Lipschitz update, C-BFGS guarded L-BFGS, and FBE line search.
The desktop integration additionally has iteration and wall-clock budgets for
interactive responsiveness; the returned command is the projected half-step.
