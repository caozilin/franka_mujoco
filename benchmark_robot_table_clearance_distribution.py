"""Measure robot-table collision-geometry clearance on nominal training runs.

Every episode uses the registered training task's seed ``-1`` selection, which
chooses the first (smallest) size/object variant.  Execution is delegated to
the maintained benchmark/preset backend; this entry point only aggregates its
optional 1 kHz clearance diagnostic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.data.task_sets import seeded_task_selection, training_tasks
from tasktol.simulation.robots import ROBOT_CHOICES


_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_THRESHOLDS_M = (0.0, 0.003, 0.005, 0.010, 0.020)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _run_episode(
    robot_uid: str,
    task_index: int,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    scene, task = training_tasks()[task_index]
    root = Path(output_root) / robot_uid / task.task_id
    record_path = root / "result.json"
    if record_path.is_file():
        return json.loads(record_path.read_text(encoding="utf-8"))
    selection = seeded_task_selection(task, -1)
    try:
        condition = _run_condition(
            scene.scene_id,
            scene.runtime_scene,
            task.task_id,
            task.runtime_task,
            task.instructions[0],
            -1,
            "strict",
            root / "rollout",
            robot_uid=robot_uid,
            environment_randomization=False,
            preset_speed_scale=1.0,
            record_media=False,
            record_robot_table_clearance=True,
        )
        record = {
            "robot_uid": robot_uid,
            "dataset_scene_id": scene.scene_id,
            "runtime_scene": scene.runtime_scene,
            "dataset_task_id": task.task_id,
            "runtime_task": task.runtime_task,
            "seed": -1,
            "selection": selection,
            "task_success": bool(condition["task_success"]),
            "termination_reason": condition["termination_reason"],
            "frames": int(condition["frames"]),
            "clearance": condition["robot_table_clearance"],
            "error": None,
        }
    except Exception as error:
        record = {
            "robot_uid": robot_uid,
            "dataset_scene_id": scene.scene_id,
            "runtime_scene": scene.runtime_scene,
            "dataset_task_id": task.task_id,
            "runtime_task": task.runtime_task,
            "seed": -1,
            "selection": selection,
            "task_success": False,
            "termination_reason": None,
            "frames": 0,
            "clearance": None,
            "error": f"{type(error).__name__}: {error}",
        }
    _write_json(record_path, record)
    return record


def _distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [
        record for record in records
        if (record.get("clearance") or {}).get("minimum") is not None
    ]
    successful = [record for record in completed if record["task_success"]]

    def describe(selected: list[dict[str, Any]]) -> dict[str, Any]:
        values = np.asarray([
            record["clearance"]["minimum"]["distance_m"]
            for record in selected
        ], dtype=float)
        return {
            "episodes": int(len(values)),
            "minimum_m": float(np.min(values)) if len(values) else None,
            "p01_m": float(np.quantile(values, 0.01)) if len(values) else None,
            "p05_m": float(np.quantile(values, 0.05)) if len(values) else None,
            "p10_m": float(np.quantile(values, 0.10)) if len(values) else None,
            "p25_m": float(np.quantile(values, 0.25)) if len(values) else None,
            "p50_m": float(np.quantile(values, 0.50)) if len(values) else None,
            "threshold_counts": {
                f"below_{threshold * 1000:g}mm": int(np.count_nonzero(
                    values < threshold
                ))
                for threshold in _THRESHOLDS_M
            },
        }

    return {
        "requested_episodes": len(records),
        "completed_episodes": len(completed),
        "successful_episodes": len(successful),
        "error_episodes": sum(record["error"] is not None for record in records),
        "all_completed": describe(completed),
        "successful_only": describe(successful),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/robot_table_clearance_smallest_training"),
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--robot", choices=ROBOT_CHOICES, action="append", default=[],
        help="restrict robots; repeat as needed",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    robots = tuple(args.robot) if args.robot else ROBOT_CHOICES
    tasks = training_tasks()
    jobs = [
        (robot_uid, task_index)
        for robot_uid in robots
        for task_index in range(len(tasks))
    ]
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_episode, robot_uid, task_index, str(args.output_dir),
            ): (robot_uid, task_index)
            for robot_uid, task_index in jobs
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            minimum = (
                record["clearance"]["minimum"]["distance_m"]
                if (record.get("clearance") or {}).get("minimum") is not None
                else None
            )
            print(
                f"[{completed:02d}/{len(jobs):02d}] {record['robot_uid']} "
                f"{record['dataset_task_id']} success={record['task_success']} "
                f"min_m={minimum} error={record['error']}",
                flush=True,
            )
    records.sort(key=lambda item: (
        robots.index(item["robot_uid"]),
        next(
            index for index, (_, task) in enumerate(tasks)
            if task.task_id == item["dataset_task_id"]
        ),
    ))
    by_robot = {
        robot_uid: _distribution([
            record for record in records if record["robot_uid"] == robot_uid
        ])
        for robot_uid in robots
    }
    payload = {
        "experiment": "robot_table_clearance_smallest_training_variants",
        "robots": list(robots),
        "training_task_count": len(tasks),
        "episode_count": len(records),
        "selection_policy": (
            "seed=-1: first registered object/size/color variant; "
            "small for sized tasks"
        ),
        "execution": {
            "backend": "MuJoCoVLABenchmarkEnvironment/PresetSimulationBackend",
            "tolerance_mode": "off",
            "environment_randomization": False,
            "distance_sampling": "actual physics state at 1 kHz",
            "geometry": "collidable robot geoms to collidable work_surface geoms",
        },
        "thresholds_m": list(_THRESHOLDS_M),
        "overall": _distribution(records),
        "by_robot": by_robot,
        "episodes": records,
    }
    _write_json(args.output_dir / "summary.json", payload)
    print(json.dumps({
        "overall": payload["overall"],
        "by_robot": by_robot,
    }, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
