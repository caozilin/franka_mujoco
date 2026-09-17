# IPOPT single-step backend and candidate evaluation

The IPOPT integration can run either as the publishing controller backend or
as a non-publishing candidate beside the original project SQP. Both solve the
exact single-step NLP prepared by `ConstrainedSQPIK` and validate the returned
point with freshly evaluated nonlinear constraints.

It uses the maintained pre-SQP rotation reference and cumulative-release state
without creating a second reference-propagation branch.

Install the native IPOPT development package first. On Ubuntu:

```bash
sudo apt-get install coinor-libipopt-dev
uv sync --locked --extra ipopt
```

The Python binding is an optional dependency because it requires native IPOPT
headers at installation time. Normal controller installations can continue to
use `uv sync --locked` without building cyipopt.

Evaluate an IPOPT candidate with the same inputs used for the maintained
controller:

```python
result = controller.evaluate_ipopt_candidate(
    data,
    target,
    active_dofs,
    tolerance_rotation,
)
```

`result.validation.feasible` is computed independently from IPOPT's status and
residual report. This candidate method does not update `_xopt`, motion history,
warm-start state, failure counters, MuJoCo state, or actuator commands.

To publish IPOPT commands through the shared acceptance and history path:

```python
joint_target, diagnostics = controller.solve(
    data,
    target,
    active_dofs,
    tolerance_rotation,
    backend="ipopt",
)
```

Only an IPOPT success status that also passes the independent nonlinear check
is publishable. Rejected results hold the last accepted command, increment the
same failure counter, and update temporal motion history exactly as the
original SQP path does. `backend="constrained_sqp"` retains the original
active-set SQP solver for controlled comparisons.

For complete benchmark rollouts, enable candidate evaluation on the shared
backend rather than building a second simulation loop:

```python
config = BenchmarkEnvironmentConfig(
    output_dir=output_dir,
    evaluate_ipopt_candidates=True,
)
```

In candidate mode the maintained SQP result remains the only published joint command. Each
rollout frame stores the independently validated IPOPT result under
`optimizer.ipopt_candidate`, including latency, status, feasibility residuals,
objective difference, and joint-space distance from the published command.
With rotational tolerance enabled, both solvers receive the same immutable
`RotationReleaseStep`; IPOPT evaluation occurs before SQP commits the accepted
release state. An unavailable or failed IPOPT backend is recorded as a
diagnostic error and cannot interrupt or alter the rollout.

For a paired full-trajectory comparison on all geometry tasks, including a
0.95 workspace boundary, run:

```bash
uv run benchmark_optimizer_migration.py -N 1 \
  --workspace-boundary-factor 0.95
```

Pass `--tolerance dataset` to exercise the same stage-relative cumulative
release path. The benchmark directly drives `MuJoCoVLABenchmarkEnvironment`;
it does not contain a duplicate physics, interpolation, evaluator, or metric
loop.

This version deliberately rebuilds a small dense `cyipopt.Problem` for
every evaluation and uses a limited-memory Hessian approximation. It does not
use dual warm starts, structure caches, a sparse Jacobian, the Block solver, or
an automatic runtime fallback. A missing IPOPT installation therefore fails
explicitly when IPOPT is selected, while the retained legacy backend remains
usable without the optional dependency.
