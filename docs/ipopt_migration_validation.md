# IPOPT migration validation

Validation date: 2026-09-17.

## Scope

The IPOPT backend now shares the original controller's:

- single-step NLP construction and every configured objective component;
- Cartesian equalities, tolerance inequalities, and joint bounds;
- stage-relative `RotationReleaseStep` and cumulative release commit;
- command acceptance, failed-solve hold, temporal motion history, and
  diagnostics;
- MuJoCo physics loop, interpolation, tracker, task evaluator, and trajectory
  metrics.

The original project solver remains available as `constrained_sqp` and is the
default. IPOPT is selected explicitly as `ipopt`.

Selection is exposed by the shared benchmark environment, OpenPI benchmark,
offline-observation benchmark, preset handoff, teleoperation worker, dataset
collector, counterfactual runner, and tolerance annotation workflow. Historical
solver-specific experiment scripts continue to exercise the original solver.

## Reproducible geometry benchmark

The paired runner executes identical preset actions and seeds through the
shared `MuJoCoVLABenchmarkEnvironment`:

```bash
uv run benchmark_optimizer_migration.py -N 1

uv run benchmark_optimizer_migration.py -N 1 \
  --workspace-boundary-factor 0.95
```

The suite contains all 15 Geometric Basis training tasks. Results from the
nominal-layout and 0.95-boundary smoke validations were:

| Layout | Backend | Success | Frames | Rejected frames | Mean task P95 | Worst task P95 | Maximum frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | Original SQP | 15/15 | 1804 | 7 | 5.96 ms | 6.26 ms | 10.50 ms |
| Nominal | IPOPT | 15/15 | 1805 | 0 | 8.24 ms | 8.40 ms | 9.50 ms |
| Boundary 0.95 | Original SQP | 15/15 | 2438 | 34 | 6.16 ms | 6.37 ms | 29.43 ms |
| Boundary 0.95 | IPOPT | 15/15 | 2439 | 3 | 7.53 ms | 8.27 ms | 53.55 ms |

All IPOPT task-level P95 values stayed below 10 ms and all observed individual
frames stayed below the 95 ms controller budget. The remaining three rejected
IPOPT frames occur at stage changes in the two upright Region tasks. Increasing
the iteration limit changed termination from iteration-limit to CPU-limit but
did not produce an independently feasible point. They therefore correctly hold
the previous command rather than weakening feasibility checks.

The stage-relative tolerance path was additionally exercised at boundary 0.95
on `geometry_plate_ball` and `geometry_region_box_upright`, and through a direct
IPOPT counterfactual release rollout. All task rollouts succeeded. In the ball
case IPOPT published all 171 frames, while the original SQP held 13 frames.

## Verification

The migration-focused suite passes both with and without a loadable native
IPOPT library:

```text
native IPOPT available: 82 passed
native IPOPT unavailable: 12 passed, 6 skipped
```

The unavailable case verifies that importing and using the retained original
backend does not require IPOPT. Selecting IPOPT without the optional native
dependency raises an explicit `IpoptUnavailableError`; it never silently
switches algorithms.

The repository-wide collection audit currently stops on the pre-existing
`solve_preset_target` import failure in `tests/test_adjust_bottle_task.py` and
`scripts/record_adjust_bottle_test.py`. That failure is outside the optimizer
migration and occurs before migration tests execute.
