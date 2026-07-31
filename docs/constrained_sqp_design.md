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

`ConstrainedSQPIK.solve` returns a new waypoint only when its nonlinear FK
residuals pass the configured position, rotation, and range tolerances. On
failure it returns the previous waypoint and does not advance warm-start or
motion history. Diagnostics expose feasibility, convergence, all residuals,
QP iterations, and the terminal solver status.

The hard contract applies to the optimized waypoint. The existing 1 kHz joint
servo interpolates between 10 Hz waypoints, so intermediate simulated poses are
not constrained to the Cartesian manifold.

## Real-time derivative path

The controller uses an accuracy-preserving derivative path distinct from the
paper-faithful PANOC implementation:

- the Cartesian constraint Jacobian is analytic, including the SO(3)
  left-Jacobian inverse required by the rotation logarithm;
- pose, range, intent, velocity, acceleration, jerk, and joint-limit objective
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
