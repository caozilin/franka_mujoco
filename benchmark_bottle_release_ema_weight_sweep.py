"""Sweep pure nominal-action EMA release-loss weight on both bottle tasks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from main import _worker_environment
from tasktol.data.task_sets import (
    CONTEXTUAL_SUBCATEGORY,
    training_tasks_for_subcategory,
)


TASK_IDS = ("adjust_cylindrical_bottle", "adjust_rectangular_bottle")
DEFAULT_WEIGHTS = (0.0, 0.1, 1.0, 10.0)
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _ensure_ipopt_runtime() -> None:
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


def _task_map() -> dict[str, tuple[Any, Any]]:
    return {
        task.task_id: (scene, task)
        for scene, task in training_tasks_for_subcategory(
            CONTEXTUAL_SUBCATEGORY,
        )
        if task.task_id in TASK_IDS
    }


def _run_job(
    task_id: str,
    seed: int,
    ema_weight: float,
    conditioning_weight: float,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(THREAD_ENV)
    scene, task = _task_map()[task_id]
    output_dir = (
        Path(output_root) / task_id / f"ema_{ema_weight:g}"
        / f"seed_{seed:02d}"
    )
    started = time.perf_counter()
    try:
        result = _run_condition(
            scene.scene_id,
            scene.runtime_scene,
            task.task_id,
            task.runtime_task,
            task.instructions[0],
            seed,
            "release_30deg",
            output_dir,
            robot_uid="panda",
            objective_profile=(
                "delta_q_conditioning"
                if conditioning_weight > 0.0
                else "delta_q_sigma_min"
            ),
            objective_motion_weight=1.0,
            objective_sigma_min_weight=conditioning_weight,
            objective_sigma_min_length_scale_m=1.0,
            objective_ema_release_loss_weight=ema_weight,
        )
        return {
            "task_id": task_id,
            "seed": seed,
            "ema_weight": ema_weight,
            "conditioning_weight": conditioning_weight,
            "completed": True,
            "elapsed_s": time.perf_counter() - started,
            "result": result,
        }
    except Exception as error:
        return {
            "task_id": task_id,
            "seed": seed,
            "ema_weight": ema_weight,
            "conditioning_weight": conditioning_weight,
            "completed": False,
            "elapsed_s": time.perf_counter() - started,
            "error": f"{type(error).__name__}: {error}",
        }


def _metric(record: dict[str, Any], key: str) -> float:
    result = record["result"]
    if key == "mean_joint_movement_rad":
        return float(
            result["trajectory_metric_domains"]["optimized_10hz"][key]
        )
    if key == "mean_joint_acceleration_rad_s2":
        return float(
            result["derivative_rms"]["optimized_10hz"][
                "joint_acceleration_rms_rad_s2"
            ]
        )
    if key == "mean_joint_jerk_rad_s3":
        return float(
            result["derivative_rms"]["optimized_10hz"][
                "joint_jerk_rms_rad_s3"
            ]
        )
    raise KeyError(key)


def _summary(
    records: list[dict[str, Any]],
    weights: tuple[float, ...],
) -> list[dict[str, Any]]:
    rows = []
    for task_id in TASK_IDS:
        for weight in weights:
            selected = [
                record for record in records
                if record["task_id"] == task_id
                and record["ema_weight"] == weight
            ]
            completed = [record for record in selected if record["completed"]]
            task_successes = [
                record for record in completed
                if record["result"]["task_success"]
            ]
            row: dict[str, Any] = {
                "task_id": task_id,
                "ema_weight": weight,
                "seeds": len(selected),
                "completed": len(completed),
                "task_successes": len(task_successes),
                "task_success_rate": (
                    len(task_successes) / len(completed) if completed else 0.0
                ),
            }
            if completed:
                row.update({
                    "mean_joint_movement_rad": float(np.mean([
                        _metric(record, "mean_joint_movement_rad")
                        for record in completed
                    ])),
                    "mean_joint_acceleration_rad_s2": float(np.mean([
                        _metric(
                            record,
                            "mean_joint_acceleration_rad_s2",
                        )
                        for record in completed
                    ])),
                    "mean_joint_jerk_rad_s3": float(np.mean([
                        _metric(record, "mean_joint_jerk_rad_s3")
                        for record in completed
                    ])),
                    "mean_yoshikawa": float(np.mean([
                        record["result"]["jacobian"]["mean_yoshikawa"]
                        for record in completed
                    ])),
                    "mean_sigma_min_full": float(np.mean([
                        record["result"]["jacobian"]["mean_sigma_min_full"]
                        for record in completed
                    ])),
                    "mean_minimum_sigma_min_full": float(np.mean([
                        record["result"]["jacobian"]["minimum_sigma_min_full"]
                        for record in completed
                    ])),
                    "mean_elapsed_s": float(np.mean([
                        record["elapsed_s"] for record in completed
                    ])),
                    "mean_pre_ema_xyz": np.mean([
                        record["result"]["nominal_action_ema"]["pregrasp"][
                            "mean_xyz"
                        ]
                        for record in completed
                    ], axis=0).tolist(),
                    "mean_post_ema_xyz": np.mean([
                        record["result"]["nominal_action_ema"]["postgrasp"][
                            "mean_xyz"
                        ]
                        for record in completed
                    ], axis=0).tolist(),
                    "mean_pre_cumulative_release_deg_xyz": np.mean([
                        record["result"]["release_statistics"]["pregrasp"][
                            "cumulative_absolute_deg_xyz"
                        ]
                        for record in completed
                    ], axis=0).tolist(),
                    "mean_post_cumulative_release_deg_xyz": np.mean([
                        record["result"]["release_statistics"]["postgrasp"][
                            "cumulative_absolute_deg_xyz"
                        ]
                        for record in completed
                    ], axis=0).tolist(),
                    "mean_ema_release_cost_sum": float(np.mean([
                        record["result"]["ema_release_cost_sum"]
                        for record in completed
                    ])),
                })
            rows.append(row)
    return rows


def main() -> None:
    _ensure_ipopt_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--weights", type=float, nargs="+", default=list(DEFAULT_WEIGHTS),
    )
    parser.add_argument("--conditioning-weight", type=float, default=0.0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/bottle_release_ema_weight_sweep"),
    )
    args = parser.parse_args()
    weights = tuple(dict.fromkeys(float(value) for value in args.weights))
    if min(args.seeds, args.workers) <= 0:
        raise ValueError("seeds and workers must be positive")
    if not weights or any(value < 0.0 or not np.isfinite(value) for value in weights):
        raise ValueError("weights must be finite and non-negative")
    if (
        not np.isfinite(args.conditioning_weight)
        or args.conditioning_weight < 0.0
    ):
        raise ValueError("conditioning-weight must be finite and non-negative")
    missing = set(TASK_IDS) - set(_task_map())
    if missing:
        raise ValueError(f"Missing bottle tasks: {sorted(missing)}")

    jobs = [
        (task_id, seed, weight, args.conditioning_weight)
        for task_id in TASK_IDS
        for weight in weights
        for seed in range(args.seeds)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_job,
                task_id,
                seed,
                weight,
                args.conditioning_weight,
                str(args.output_dir),
            ): (task_id, seed, weight)
            for task_id, seed, weight, conditioning_weight in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{index:03d}/{len(jobs):03d}] {record['task_id']} "
                f"ema={record['ema_weight']:g} seed={record['seed']} "
                f"ok={int(record['completed'])}",
                flush=True,
            )

    summary = _summary(records, weights)
    payload = {
        "experiment": "single_step_pure_nominal_action_ema_release_loss",
        "tasks": list(TASK_IDS),
        "seeds": list(range(args.seeds)),
        "ema_weights": list(weights),
        "multiplier": "per-axis normalized nominal-action magnitude EMA",
        "schedule": {"offset": 0.0, "gain": 1.0, "power": 1.0},
        "objective": {
            "squared_delta_q_weight": 1.0,
            "sigma_min_weight": 0.0,
            "conditioning_weight": args.conditioning_weight,
            "release_loss_weight": 0.0,
            "ema_release_loss_weight": "sweep",
        },
        "controller": "shared UI/headless single-step IPOPT backend",
        "summary": summary,
        "records": records,
    }
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
