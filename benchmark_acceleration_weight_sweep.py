"""Sweep the squared-acceleration weight on three 30-degree geometry tasks."""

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
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


TASK_IDS = (
    "geometry_plate_ball",
    "geometry_plate_cylinder_upright",
    "geometry_region_cylinder_upright",
)
ACCELERATION_WEIGHTS = (0.0, 0.1, 0.5, 1.0, 10.0)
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
            GEOMETRIC_BASIS_SUBCATEGORY,
        )
        if task.task_id in TASK_IDS
    }


def _run_job(
    task_id: str,
    seed: int,
    acceleration_weight: float,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(THREAD_ENV)
    scene, task = _task_map()[task_id]
    condition = f"a_{acceleration_weight:g}"
    output_dir = (
        Path(output_root) / task_id / f"a_{acceleration_weight:g}"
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
            objective_profile="delta_q_sigma_min",
            objective_motion_weight=1.0,
            objective_acceleration_weight=acceleration_weight,
            objective_sigma_min_weight=0.0,
            objective_sigma_min_length_scale_m=1.0,
        )
        return {
            "task_id": task_id,
            "seed": seed,
            "acceleration_weight": acceleration_weight,
            "success": True,
            "elapsed_s": time.perf_counter() - started,
            "result": result,
        }
    except Exception as error:
        return {
            "task_id": task_id,
            "seed": seed,
            "acceleration_weight": acceleration_weight,
            "success": False,
            "elapsed_s": time.perf_counter() - started,
            "error": f"{type(error).__name__}: {error}",
        }


def _metric(record: dict[str, Any], key: str) -> float:
    return float(
        record["result"]["trajectory_metric_domains"]["optimized_10hz"][key]
    )


def _summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_id in TASK_IDS:
        for weight in ACCELERATION_WEIGHTS:
            selected = [
                record for record in records
                if record["task_id"] == task_id
                and record["acceleration_weight"] == weight
            ]
            successful = [record for record in selected if record["success"]]
            if not successful:
                rows.append({
                    "task_id": task_id,
                    "acceleration_weight": weight,
                    "seeds": len(selected),
                    "success_rate": 0.0,
                })
                continue
            rows.append({
                "task_id": task_id,
                "acceleration_weight": weight,
                "seeds": len(selected),
                "successful_seeds": len(successful),
                "success_rate": len(successful) / max(len(selected), 1),
                "mean_velocity_rad_s": float(np.mean([
                    _metric(record, "mean_joint_movement_rad") / 0.1
                    for record in successful
                ])),
                "mean_acceleration_rad_s2": float(np.mean([
                    _metric(record, "mean_joint_acceleration_rad_s2")
                    for record in successful
                ])),
                "mean_acceleration_rms_rad_s2": float(np.mean([
                    record["result"]["derivative_rms"]["optimized_10hz"][
                        "joint_acceleration_rms_rad_s2"
                    ]
                    for record in successful
                ])),
                "mean_jerk_rad_s3": float(np.mean([
                    _metric(record, "mean_joint_jerk_rad_s3")
                    for record in successful
                ])),
                "mean_jerk_rms_rad_s3": float(np.mean([
                    record["result"]["derivative_rms"]["optimized_10hz"][
                        "joint_jerk_rms_rad_s3"
                    ]
                    for record in successful
                ])),
                "mean_yoshikawa": float(np.mean([
                    record["result"]["jacobian"]["mean_yoshikawa"]
                    for record in successful
                ])),
                "mean_sigma_min_full": float(np.mean([
                    record["result"]["jacobian"]["mean_sigma_min_full"]
                    for record in successful
                ])),
                "mean_sigma_min_task_conditioned": float(np.mean([
                    record["result"]["jacobian"][
                        "mean_sigma_min_task_conditioned"
                    ]
                    for record in successful
                ])),
                "mean_elapsed_s": float(np.mean([
                    record["elapsed_s"] for record in successful
                ])),
            })
    return rows


def main() -> None:
    _ensure_ipopt_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/acceleration_weight_sweep_30deg"),
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.workers <= 0:
        raise ValueError("seeds and workers must be positive")
    available = _task_map()
    missing = [task_id for task_id in TASK_IDS if task_id not in available]
    if missing:
        raise ValueError(f"Tasks not registered in geometric set: {missing}")

    jobs = [
        (task_id, seed, weight)
        for task_id in TASK_IDS
        for weight in ACCELERATION_WEIGHTS
        for seed in range(args.seeds)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_job, task_id, seed, weight, str(args.output_dir),
            ): (task_id, seed, weight)
            for task_id, seed, weight in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{index:03d}/{len(jobs):03d}] {record['task_id']} "
                f"a={record['acceleration_weight']:g} seed={record['seed']} "
                f"ok={int(record['success'])}",
                flush=True,
            )

    summary = _summary(records)
    payload = {
        "experiment": "acceleration_weight_sweep_single_step_sqp",
        "tasks": list(TASK_IDS),
        "seeds": list(range(args.seeds)),
        "weights": list(ACCELERATION_WEIGHTS),
        "tolerance_deg": 30.0,
        "objective": {
            "profile": "delta_q_squared_sigma_min",
            "motion_weight": 1.0,
            "acceleration_weight": "sweep",
            "sigma_min_weight": 0.0,
            "control_dt_s": 0.1,
        },
        "controller": "single-step constrained IPOPT",
        "statistical_unit": "seed",
        "total_jobs": len(jobs),
        "successful_jobs": sum(record["success"] for record in records),
        "errors": [record for record in records if not record["success"]],
        "summary": summary,
        "records": records,
    }
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
