# Full-space constrained SQP controller

`tasktol/control/constrained_sqp` implements a single-step nonlinear inverse
kinematics controller with the following problem:

```text
minimize    existing RangedIK secondary objective
subject to  position error = 0
            Specific rotation error = 0
            ranged rotation lower <= error <= upper
            joint lower <= q <= joint upper
```

Position and Specific rotation are deliberately removed from the weighted
objective. They cannot be traded against smoothness, manipulability, collision,
or a ranged-rotation preference.

The rotational constraints and release objective deliberately use different
references. At a stage transition the controller captures the physical and
nominal handoff pair `(R_opt,s, R_nom,s)`. Because planner rotations advance by
left-multiplied base-frame increments, hard admissibility uses
`R_ref,k = (R_nom,k @ R_nom,s.T) @ R_opt,s` and the total stage-relative
coordinate `e(q) = xyz(F.T @ R_fk(q) @ R_ref,k.T @ F)`. Specific axes impose
`e_i = 0`; tolerant axes impose the effective hard box. Transporting the pair
is essential for a rigid grasp: a nominal base rotation `B` maps the actual
handoff to `B @ R_opt,s`, including when the handoff release and `B` do not
commute.

This handoff is subtask-local.  It carries a Pre-grasp realization into the
matching Post-grasp motion, but a completed Pre/Post pair cannot bias the next
subtask.  On the Release-to-Pre-grasp subtask transition, the new reference is
anchored to the new subtask's nominal orientation.  The last physical command
remains the accepted controller state for continuity; only the obsolete
reference offset is cleared.

The effective hard box is initialized from the carried previous realization,
not from the stationary previous accepted pose. After transporting the
accepted spatial release to obtain `R_carry`, the controller recomputes
`e_base = xyz(F.T @ R_carry @ R_ref.T @ F)` in the current frozen tolerance
chart and uses `l_eff = min(l, e_base)` and `u_eff = max(u, e_base)`, component
by component. Normal nominal/reference motion is absorbed by the carried
realization and therefore does not itself enlarge the tolerance box. If the
carried baseline lies inside the predicted interval, that interval remains a
strict hard constraint. If it lies outside, only the violated side is relaxed
to the carried baseline: the next SQP solution may hold or reduce the
violation, but may not worsen it. This is a minimal one-sided constraint
relaxation, not an additional release objective.

The secondary objective charges only current-cycle additional release. The
previous accepted spatial release is
`D_acc = R_acc @ R_ref,acc.T`. It is held fixed while the reference advances,
so `R_carry = D_acc @ R_ref,current` and
`R_carry @ R_ref,current.T = D_acc`, including for noncommuting rotations. The
tolerant coordinates of `R_carry` are retained and its Specific coordinates
are zeroed in the current chart to form a frozen constraint-consistent
`R_loss`. The sole TaskTol rotational preference is then `rho(delta_i(q))`, where
`delta(q) = xyz(F.T @ R_fk(q) @ R_loss.T @ F)`, on tolerant axes only. There is
no total-stage release penalty, range-wall loss, or separate preference-goal
attraction in this path.

## Open-source implementation references

The solver is an independent NumPy implementation following the public
structure of:

- [SciPy SLSQP](https://github.com/scipy/scipy/blob/main/scipy/optimize/_slsqp_py.py)
  and [PySLSQP](https://github.com/anugrahjo/PySLSQP): nonlinear major
  iterations, finite-difference derivatives, a positive-definite BFGS model,
  and an L1 merit line search;
- [qpOASES](https://github.com/coin-or/qpOASES): a QP interface expressed as
  variable bounds and two-sided linear rows, implemented locally as a
  deterministic active-set method because an arm has only six or seven
  decision variables.

No source code from these projects is copied. The local solver is intentionally
smaller: it uses dense KKT least-squares solves, Powell-damped BFGS, and a
most-violated-row active set. It does not implement SLSQP's least-squares QP
subproblem or qpOASES' online homotopy strategy.

## Hard-constraint contract

Nonlinear feasibility and solver termination are separate acceptance checks.
The final candidate waypoint must pass the true nonlinear FK position,
rotation, and range constraints, but feasibility alone is not sufficient for
publishing. A candidate waypoint is publishable only when the nonlinear hard
constraints are satisfied and the solver terminates either normally or because
of an explicitly accepted real-time computation limit. The success whitelist
contains exactly `converged`, `feasible (time limit)`, and
`feasible (major iteration limit)`.

QP subproblem failure, merit line-search failure, numerical failure or NaN,
infeasible termination, and every unknown or unrecognized status are rejected,
even if the last available iterate happens to be nonlinear-feasible. Using a
success whitelist ensures that future abnormal termination statuses are not
executed by default. Feasible time-limit and major-iteration-limit results may
be accepted because they represent ordinary real-time budget exhaustion rather
than an algorithmic or numerical failure.

Publishing is an atomic commit. An accepted result advances the command,
controller warm-start waypoint, motion history, and—when active—the TaskTol
rotation-release accepted physical/nominal pair together. A rejected solve
returns the previous accepted waypoint and advances none of those states; its
TaskTol release snapshot is not committed, and the SQP solver warm-start is
reset so the failed BFGS Hessian and constraint signature cannot enter the next
cycle. A constraint-dimension change also discards the old Hessian instead of
caching it for possible reuse if that dimension later returns. Diagnostics
expose the publish decision, convergence, residuals, QP iterations, and the
terminal solver status.

The hard contract applies to the optimized waypoint. The existing 1 kHz joint
servo interpolates between 10 Hz waypoints, so intermediate simulated poses are
not constrained to the Cartesian manifold.

## Real-time derivative path

The controller uses an accuracy-preserving derivative path distinct from the
paper-faithful PANOC implementation:

- the Cartesian constraint Jacobian is analytic. For TaskTol rotational
  constraints, the world angular-velocity Jacobian is mapped to fixed-axis XYZ
  coordinate rates in the frozen tolerance frame through the exact ordered-XYZ
  rate inverse away from the Euler singularity. The SO(3) logarithm Jacobian is
  used only by the non-tolerance orientation-error path;
- incremental release, velocity, acceleration, jerk, and joint-limit objective
  gradients are analytic;
- manipulability and self-collision retain forward finite differences;
- those two expensive gradients are reused only inside one SQP solve while the
  iterate remains within 0.015 rad of their linearization point;
- every line-search candidate is still checked with the complete original
  objective, and final feasibility is still checked with nonlinear FK;
- the damped-BFGS Hessian is warm-started across controller cycles and cleared
  on a controller reset or constraint-dimension change.

The cache threshold is configurable through
`SQPSettings.expensive_gradient_refresh_rad`; setting it to zero restores an
expensive-gradient refresh at every SQP major iteration.
