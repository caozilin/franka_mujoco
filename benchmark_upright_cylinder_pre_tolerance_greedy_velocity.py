"""Greedily tighten PRE directional tolerance for a selected task.

The initial 30-degree rollout supplies the six observed directional PRE
release maxima.  Each following rollout reduces one currently-largest bound
by one degree, with stable first-index tie breaking.  The single-step SQP soft
objective retains only its velocity term.  Ten seeds can therefore be run by
ten independent processes while every seed preserves its sequential search.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import _run_episode
from benchmark_pre_block_sqp import ExperimentTask
from benchmark_pre_tolerance_velocity_search import _write_json
from benchmark_white_region_pre_tolerance_velocity_search import _task
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.data.task_sets import (
    CONTEXTUAL_SUBCATEGORY,
    GEOMETRIC_BASIS_SUBCATEGORY,
)


TASK_SUBCATEGORIES = {
    "geometry_region_cylinder_upright": GEOMETRIC_BASIS_SUBCATEGORY,
    "adjust_cylindrical_bottle": CONTEXTUAL_SUBCATEGORY,
}
DIRECTION_ORDER = ("Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+")
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def velocity_only_objective() -> ObjectiveSettings:
    """Return the reference one-step objective with only velocity enabled."""
    return ObjectiveSettings(
        position_weight=0.0,
        rotation_weight=0.0,
        velocity_weight=1.0,
        jerk_weight=0.0,
        squared_delta_q_weight=0.0,
        joint_limit_weight=0.0,
        manipulability_weight=0.0,
        self_collision_weight=0.0,
        release_loss_weight=0.0,
        release_loss_offset=0.0,
        release_loss_gain=0.0,
        release_loss_power=2.0,
        ema_release_loss_weight=0.0,
        sigma_min_weight=0.0,
    )


def reduce_largest_bound(
    bounds_deg: np.ndarray,
    step_deg: float = 1.0,
) -> tuple[np.ndarray, int] | None:
    """Reduce the first currently-largest positive bound by ``step_deg``."""
    values = np.asarray(bounds_deg, dtype=float)
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        raise ValueError("bounds_deg must contain six finite values")
    if np.any(values < 0.0) or not np.isfinite(step_deg) or step_deg <= 0.0:
        raise ValueError("bounds and step must be non-negative/positive")
    largest = float(np.max(values))
    if largest <= 0.0:
        return None
    axis = int(np.flatnonzero(np.isclose(values, largest, atol=1.0e-12))[0])
    reduced = values.copy()
    reduced[axis] = max(0.0, largest - step_deg)
    return reduced, axis


def _observed_pre_bounds(result: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        result["single_sqp_release_statistics"]["pregrasp"][
            "observed_directional_bounds_deg"
        ],
        dtype=float,
    )


def _run(
    task: ExperimentTask,
    task_id: str,
    seed: int,
    output_root: str,
    max_iterations: int,
    step_deg: float,
    hit_atol_deg: float,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    root = Path(output_root) / task_id / f"seed_{seed:02d}"
    objective = velocity_only_objective()
    try:
        baseline = _run_episode(
            task, seed, 30.0, 0, root / "baseline_30deg", "single", 1,
            objective_settings=objective,
        )
        if not baseline.get("single_sqp_success"):
            raise RuntimeError(str(baseline.get("single_sqp_failure_status")))
        initial = _observed_pre_bounds(baseline)
        current = initial.copy()
        iterations: list[dict[str, Any]] = []
        for iteration in range(1, max_iterations + 1):
            update = reduce_largest_bound(current, step_deg)
            if update is None:
                break
            current, reduced_index = update
            result = _run_episode(
                task, seed, 30.0, 0,
                root / f"iteration_{iteration:02d}", "single", 1,
                pre_tolerance_bounds_deg=current,
                objective_settings=objective,
            )
            success = bool(result.get("single_sqp_success"))
            observed = _observed_pre_bounds(result) if success else None
            cap = float(current[reduced_index])
            observed_value = (
                float(observed[reduced_index]) if observed is not None else None
            )
            hit = bool(
                success
                and np.isclose(observed_value, cap, atol=hit_atol_deg, rtol=0.0)
            )
            iterations.append({
                "iteration": iteration,
                "bounds_deg": current.tolist(),
                "reduced_direction_index": reduced_index,
                "reduced_direction": DIRECTION_ORDER[reduced_index],
                "success": success,
                "observed_pre_directional_max_deg": (
                    observed.tolist() if observed is not None else None
                ),
                "reduced_bound_reached": hit,
                "reduced_bound_gap_deg": (
                    observed_value - cap if observed_value is not None else None
                ),
                "mean_joint_velocity_rad_s": (
                    float(result["single_sqp_metrics"]["mean_joint_velocity_rad_s"])
                    if success else None
                ),
                "artifact": str(root / f"iteration_{iteration:02d}" / "result.json"),
            })
        feasible = [value for value in iterations if value["success"]]
        best = min(feasible, key=lambda value: value["mean_joint_velocity_rad_s"])
        record = {
            "task_id": task_id,
            "seed": seed,
            "success": True,
            "initial_observed_pre_directional_max_deg": initial.tolist(),
            "baseline_30deg_velocity_rad_s": float(
                baseline["single_sqp_metrics"]["mean_joint_velocity_rad_s"]
            ),
            "iterations_completed": len(iterations),
            "all_reductions_reached_cap": bool(iterations) and all(
                value["reduced_bound_reached"] for value in iterations
            ),
            "cap_hit_count": sum(
                value["reduced_bound_reached"] for value in iterations
            ),
            "best_bounds_deg": best["bounds_deg"],
            "best_iteration": best["iteration"],
            "best_mean_joint_velocity_rad_s": best["mean_joint_velocity_rad_s"],
            "iterations": iterations,
        }
    except Exception as error:
        record = {
            "task_id": task_id,
            "seed": seed,
            "success": False,
            "error": f"{type(error).__name__}: {error}",
        }
    _write_json(root / "greedy_search.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-id",
        choices=tuple(TASK_SUBCATEGORIES),
        default="adjust_cylindrical_bottle",
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--step-deg", type=float, default=1.0)
    parser.add_argument("--hit-atol-deg", type=float, default=1.0e-4)
    parser.add_argument(
        "--output-dir", type=Path,
        default=None,
    )
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.max_iterations) <= 0:
        raise ValueError("seeds, workers, and max-iterations must be positive")
    task_id = args.task_id
    task = _task(task_id, TASK_SUBCATEGORIES[task_id])
    output_dir = args.output_dir or Path(
        f"analysis_results/{task_id}_pre_greedy_velocity_10x50"
    )
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run, task, task_id, seed, str(output_dir), args.max_iterations,
                args.step_deg, args.hit_atol_deg,
            ): seed
            for seed in range(args.seeds)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{completed:02d}/{len(futures):02d}] seed={record['seed']} "
                f"success={record['success']}", flush=True,
            )
    records.sort(key=lambda value: value["seed"])
    successful = [value for value in records if value["success"]]
    payload = {
        "experiment": f"{task_id}_pre_greedy_velocity_only",
        "task_id": task_id,
        "seeds": list(range(args.seeds)),
        "workers": args.workers,
        "max_iterations_per_seed": args.max_iterations,
        "direction_order": list(DIRECTION_ORDER),
        "tolerance_unit": "degree",
        "decrement_deg": args.step_deg,
        "cap_hit_absolute_tolerance_deg": args.hit_atol_deg,
        "objective_weights": asdict(velocity_only_objective()),
        "all_successful_reductions_reached_cap": bool(successful) and all(
            value["all_reductions_reached_cap"] for value in successful
        ),
        "successful_seed_count": len(successful),
        "seed_results": records,
    }
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps({
        "successful_seed_count": len(successful),
        "all_successful_reductions_reached_cap": payload[
            "all_successful_reductions_reached_cap"
        ],
        "best_by_seed": [
            {
                "seed": value["seed"],
                "bounds_deg": value["best_bounds_deg"],
                "velocity_rad_s": value["best_mean_joint_velocity_rad_s"],
            }
            for value in successful
        ],
    }, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
