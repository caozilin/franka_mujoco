"""Replay only release conditions and merge release histories into a result."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_geometry_metric_diagnostics import (
    _THREAD_ENV,
    _run_condition,
    _write_json,
)
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


def _collect(task_index: int, seed: int, output_root: str) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    scene, task = training_tasks_for_subcategory(
        GEOMETRIC_BASIS_SUBCATEGORY,
    )[task_index]
    condition = _run_condition(
        scene.scene_id,
        scene.runtime_scene,
        task.task_id,
        task.runtime_task,
        task.instructions[0],
        seed,
        "release_30deg",
        Path(output_root) / "release_statistics_rerun" / task.task_id / f"seed_{seed:02d}",
    )
    return {
        "dataset_task_id": task.task_id,
        "seed": seed,
        "release_statistics": condition["release_statistics"],
        "derivative_rms": condition["derivative_rms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    episodes = payload["episodes"]
    tasks = training_tasks_for_subcategory(GEOMETRIC_BASIS_SUBCATEGORY)
    task_indices = {task.task_id: index for index, (_scene, task) in enumerate(tasks)}
    by_key = {(e["dataset_task_id"], int(e["seed"])): e for e in episodes}
    work = sorted((task_indices[task_id], seed) for task_id, seed in by_key)
    output_root = args.results.parent
    validation_max_relative_error = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_collect, index, seed, str(output_root)): (index, seed)
            for index, seed in work
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            key = (record["dataset_task_id"], record["seed"])
            existing = by_key[key]["conditions"]["release_30deg"]
            for domain, metrics in record["derivative_rms"].items():
                for name, value in metrics.items():
                    if name == "samples":
                        continue
                    reference = float(existing["derivative_rms"][domain][name])
                    relative = abs(float(value) - reference) / max(abs(reference), 1e-12)
                    validation_max_relative_error = max(
                        validation_max_relative_error, relative,
                    )
            existing["release_statistics"] = record["release_statistics"]
            payload["release_statistics_augmentation"] = {
                "completed": completed,
                "requested": len(work),
                "deterministic_replay_max_relative_derivative_error": (
                    validation_max_relative_error
                ),
            }
            _write_json(args.results, payload)
            print(
                f"[{completed}/{len(work)}] {key[0]} seed={key[1]}",
                flush=True,
            )
    print(
        "Merged release statistics; max derivative replay relative error="
        f"{validation_max_relative_error:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
