"""Search directional PRE tolerance bounds on all white-region tasks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import _run_episode
from benchmark_pre_block_sqp import ExperimentTask
from benchmark_pre_tolerance_velocity_search import _evaluate, _velocity, _write_json
from main import _worker_environment
from tasktol.data.task_sets import (
    CONTEXTUAL_SUBCATEGORY,
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


WHITE_REGION_TASK_IDS = (
    "geometry_region_box_upright",
    "geometry_region_box_lying",
    "geometry_region_cylinder_upright",
    "geometry_region_cylinder_lying",
)

BOTTLE_TASK_IDS = (
    "adjust_cylindrical_bottle",
    "adjust_rectangular_bottle",
)

SUITE_TASK_IDS = {
    "white-region": WHITE_REGION_TASK_IDS,
    "bottle": BOTTLE_TASK_IDS,
}

SUITE_SUBCATEGORIES = {
    "white-region": GEOMETRIC_BASIS_SUBCATEGORY,
    "bottle": CONTEXTUAL_SUBCATEGORY,
}

_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _ensure_ipopt_runtime() -> None:
    """Restart once with the same bundled native-library paths as the UI."""
    marker = "TASKTOL_IPOPT_RUNTIME_READY"
    if os.environ.get(marker) == "1":
        return
    environment = _worker_environment()
    environment[marker] = "1"
    os.execve(
        sys.executable,
        [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        environment,
    )


def _task(task_id: str, subcategory: str) -> ExperimentTask:
    matches = [
        (scene, task)
        for scene, task in training_tasks_for_subcategory(
            subcategory,
        )
        if task.task_id == task_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered task {task_id!r}")
    scene, task = matches[0]
    return ExperimentTask(task.task_id, scene.runtime_scene, task.runtime_task)


def _baseline(
    task: ExperimentTask,
    seed: int,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    directory = Path(output_root) / task.dataset_task_id / f"seed_{seed:02d}"
    try:
        result = _run_episode(
            task,
            seed,
            30.0,
            0,
            directory / "baseline_30deg",
            "single",
            1,
        )
        if not result.get("single_sqp_success"):
            return {
                "task_id": task.dataset_task_id,
                "seed": seed,
                "success": False,
                "error": result.get("single_sqp_failure_status", "infeasible"),
            }
        return {
            "task_id": task.dataset_task_id,
            "seed": seed,
            "success": True,
            "mean_joint_velocity_rad_s": float(
                result["single_sqp_metrics"]["mean_joint_velocity_rad_s"]
            ),
            "elapsed_s": float(result["single_sqp_elapsed_s"]),
            "initial_observed_pre_bounds_deg": result[
                "single_sqp_release_statistics"
            ]["pregrasp"]["observed_directional_bounds_deg"],
            "release_statistics": result["single_sqp_release_statistics"],
            "artifact": str(directory / "baseline_30deg" / "result.json"),
        }
    except Exception as error:
        return {
            "task_id": task.dataset_task_id,
            "seed": seed,
            "success": False,
            "error": f"{type(error).__name__}: {error}",
        }


def _candidate(
    task: ExperimentTask,
    seed: int,
    bounds: np.ndarray,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    root = Path(output_root) / task.dataset_task_id / f"seed_{seed:02d}"
    record = _evaluate(task, seed, bounds, root)
    record["task_id"] = task.dataset_task_id
    record["seed"] = seed
    return record


def _mean(records: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(record[key]) for record in records]))


def main() -> None:
    _ensure_ipopt_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=tuple(SUITE_TASK_IDS), default="white-region",
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if min(args.seeds, args.levels, args.workers) <= 0:
        raise ValueError("seeds, levels, and workers must be positive")
    if args.levels <= 1:
        raise ValueError("levels must exceed one")

    task_ids = SUITE_TASK_IDS[args.suite]
    subcategory = SUITE_SUBCATEGORIES[args.suite]
    output_dir = args.output_dir or Path(
        "analysis_results"
        f"/{args.suite.replace('-', '_')}_pre_tolerance_velocity_search"
    )
    tasks = tuple(_task(task_id, subcategory) for task_id in task_ids)
    baseline_jobs = [
        (task, seed) for task in tasks for seed in range(args.seeds)
    ]
    baselines: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_baseline, task, seed, str(output_dir)): (
                task.dataset_task_id,
                seed,
            )
            for task, seed in baseline_jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            baselines.append(record)
            active = (
                int(np.count_nonzero(
                    np.asarray(record["initial_observed_pre_bounds_deg"])
                    > 1.0e-6
                ))
                if record.get("success") else -1
            )
            print(
                f"[baseline {index:02d}/{len(futures):02d}] "
                f"{record['task_id']} seed={record['seed']} "
                f"success={record['success']} active={active}",
                flush=True,
            )

    fractions = np.linspace(0.0, 1.0, args.levels)
    candidate_jobs: list[tuple[ExperimentTask, int, np.ndarray]] = []
    active_dimensions: dict[tuple[str, int], int] = {}
    task_by_id = {task.dataset_task_id: task for task in tasks}
    for baseline in baselines:
        if not baseline.get("success"):
            continue
        initial = np.asarray(
            baseline["initial_observed_pre_bounds_deg"], dtype=float,
        )
        active = np.flatnonzero(initial > 1.0e-6)
        key = (str(baseline["task_id"]), int(baseline["seed"]))
        active_dimensions[key] = len(active)
        for scales in product(fractions, repeat=len(active)):
            bounds = initial.copy()
            bounds[active] *= np.asarray(scales, dtype=float)
            candidate_jobs.append((
                task_by_id[key[0]], key[1], bounds,
            ))
    print(
        f"Prepared {len(candidate_jobs)} candidates from "
        f"{sum(record.get('success', False) for record in baselines)} "
        "successful baselines",
        flush=True,
    )

    candidates: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _candidate, task, seed, bounds, str(output_dir),
            ): (task.dataset_task_id, seed)
            for task, seed, bounds in candidate_jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            candidates.append(record)
            if index == 1 or index % 25 == 0 or index == len(futures):
                print(
                    f"[candidate {index:04d}/{len(futures):04d}] "
                    f"latest={record['task_id']} seed={record['seed']} "
                    f"success={record.get('success', False)}",
                    flush=True,
                )

    baseline_by_key = {
        (str(record["task_id"]), int(record["seed"])): record
        for record in baselines
    }
    candidates_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for record in candidates:
        key = (str(record["task_id"]), int(record["seed"]))
        candidates_by_key.setdefault(key, []).append(record)

    seed_rows: list[dict[str, Any]] = []
    for key, baseline in sorted(baseline_by_key.items()):
        if not baseline.get("success"):
            seed_rows.append({**baseline, "candidate_count": 0})
            continue
        records = candidates_by_key.get(key, [])
        feasible = [record for record in records if record.get("success")]
        best = min(feasible, key=_velocity) if feasible else None
        initial_bounds = np.asarray(
            baseline["initial_observed_pre_bounds_deg"], dtype=float,
        )
        initial_record = min(
            feasible,
            key=lambda record: float(np.max(np.abs(
                np.asarray(record["bounds_deg"], dtype=float) - initial_bounds
            ))),
        ) if feasible else None
        baseline_velocity = float(baseline["mean_joint_velocity_rad_s"])
        initial_velocity = _velocity(initial_record) if initial_record else float("inf")
        best_velocity = _velocity(best) if best else float("inf")
        row = {
            "task_id": key[0],
            "seed": key[1],
            "success": best is not None,
            "active_dimensions": active_dimensions.get(key, 0),
            "candidate_count": len(records),
            "feasible_candidate_count": len(feasible),
            "baseline_30deg_velocity_rad_s": baseline_velocity,
            "initial_observed_pre_bounds_deg": initial_bounds.tolist(),
            "directional_initial_velocity_rad_s": initial_velocity,
            "best_bounds_deg": best["bounds_deg"] if best else None,
            "best_velocity_rad_s": best_velocity,
            "improvement_vs_30deg_percent": 100.0 * (
                1.0 - best_velocity / baseline_velocity
            ),
            "improvement_vs_directional_initial_percent": 100.0 * (
                1.0 - best_velocity / initial_velocity
            ),
        }
        seed_rows.append(row)
        seed_root = output_dir / key[0] / f"seed_{key[1]:02d}"
        _write_json(seed_root / "search.json", {
            **row,
            "objective": "full_trajectory_mean_joint_velocity_rad_s",
            "post_tolerance": "symmetric 30 degrees on annotated axes",
            "direction_order": ["Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+"],
            "grid_levels": fractions.tolist(),
            "baseline": baseline,
            "candidates": sorted(records, key=_velocity),
        })

    task_rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        rows = [
            row for row in seed_rows
            if row["task_id"] == task_id and row.get("success")
        ]
        if not rows:
            task_rows.append({"task_id": task_id, "successful_seeds": 0})
            continue
        paired_improvements = [
            float(row["improvement_vs_directional_initial_percent"])
            for row in rows
        ]
        task_rows.append({
            "task_id": task_id,
            "successful_seeds": len(rows),
            "mean_baseline_30deg_velocity_rad_s": _mean(
                rows, "baseline_30deg_velocity_rad_s",
            ),
            "mean_directional_initial_velocity_rad_s": _mean(
                rows, "directional_initial_velocity_rad_s",
            ),
            "mean_best_velocity_rad_s": _mean(rows, "best_velocity_rad_s"),
            "mean_paired_improvement_vs_30deg_percent": float(np.mean([
                float(row["improvement_vs_30deg_percent"]) for row in rows
            ])),
            "mean_paired_improvement_vs_directional_initial_percent": float(
                np.mean(paired_improvements)
            ),
            "median_paired_improvement_vs_directional_initial_percent": float(
                np.median(paired_improvements)
            ),
            "improved_seed_count_vs_directional_initial": int(np.count_nonzero(
                np.asarray(paired_improvements) > 1.0e-9
            )),
            "mean_initial_observed_pre_bounds_deg": np.mean([
                row["initial_observed_pre_bounds_deg"] for row in rows
            ], axis=0).tolist(),
            "mean_best_bounds_deg": np.mean([
                row["best_bounds_deg"] for row in rows
            ], axis=0).tolist(),
        })

    payload = {
        "suite": args.suite,
        "tasks": list(task_ids),
        "seeds": list(range(args.seeds)),
        "workers": args.workers,
        "objective": "full_trajectory_mean_joint_velocity_rad_s",
        "pre_search": "six independent observed directional bounds, six levels",
        "post_tolerance": "symmetric 30 degrees on annotated axes",
        "direction_order": ["Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+"],
        "grid_levels": fractions.tolist(),
        "candidate_count": len(candidates),
        "task_summary": task_rows,
        "seed_results": seed_rows,
        "baseline_failures": [
            record for record in baselines if not record.get("success")
        ],
    }
    _write_json(output_dir / "summary.json", payload)
    print(json.dumps(task_rows, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
