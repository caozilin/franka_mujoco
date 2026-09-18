"""Optimize six directional PRE tolerance bounds for full-trajectory speed."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import TASKS, _run_episode


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _key(bounds: np.ndarray) -> str:
    return "_".join(f"{value:.6f}" for value in bounds)


def _evaluate(task, seed: int, bounds: np.ndarray, root: Path) -> dict[str, object]:
    directory = root / "candidates" / _key(bounds)
    try:
        result = _run_episode(
            task,
            seed,
            30.0,
            0,
            directory,
            "single",
            1,
            pre_tolerance_bounds_deg=np.asarray(bounds, dtype=float),
        )
        return {
            "bounds_deg": np.asarray(bounds, dtype=float).tolist(),
            "success": bool(result["single_sqp_success"]),
            "mean_joint_velocity_rad_s": float(
                result["single_sqp_metrics"]["mean_joint_velocity_rad_s"]
            ),
            "elapsed_s": float(result["single_sqp_elapsed_s"]),
            "release_statistics": result["single_sqp_release_statistics"],
            "artifact": str(directory / "result.json"),
        }
    except Exception as error:
        return {
            "bounds_deg": np.asarray(bounds, dtype=float).tolist(),
            "success": False,
            "error": f"{type(error).__name__}: {error}",
            "artifact": str(directory / "result.json"),
        }


def _velocity(record: dict[str, object]) -> float:
    if not record.get("success"):
        return float("inf")
    return float(record["mean_joint_velocity_rad_s"])


def _evaluate_batch(
    task,
    seed: int,
    candidates: list[np.ndarray],
    root: Path,
    workers: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_evaluate, task, seed, bounds, root): bounds
            for bounds in candidates
        }
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{index:03d}/{len(candidates):03d}] "
                f"v={_velocity(record):.9f} bounds={record['bounds_deg']}",
                flush=True,
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-id", default="geometry_plate_cylinder_upright",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/pre_tolerance_velocity_search"),
    )
    args = parser.parse_args()
    if min(args.levels, args.workers) <= 1:
        raise ValueError("levels and workers must both exceed one")
    task = next(
        (value for value in TASKS if value.dataset_task_id == args.task_id),
        None,
    )
    if task is None:
        raise ValueError(f"Unsupported task id: {args.task_id}")

    root = args.output_dir / args.task_id / f"seed_{args.seed:02d}"
    baseline = _run_episode(
        task,
        args.seed,
        30.0,
        0,
        root / "baseline_30deg",
        "single",
        1,
    )
    initial = np.asarray(
        baseline["single_sqp_release_statistics"]["pregrasp"][
            "observed_directional_bounds_deg"
        ],
        dtype=float,
    )
    active = np.flatnonzero(initial > 1.0e-6)
    fractions = np.linspace(0.0, 1.0, args.levels)
    grid: list[np.ndarray] = []
    for scales in product(fractions, repeat=len(active)):
        bounds = initial.copy()
        bounds[active] *= np.asarray(scales, dtype=float)
        grid.append(bounds)

    records = _evaluate_batch(task, args.seed, grid, root, args.workers)
    best = min(records, key=_velocity)
    payload = {
        "task_id": args.task_id,
        "seed": args.seed,
        "objective": "full_trajectory_mean_joint_velocity_rad_s",
        "post_tolerance": "symmetric 30 degrees on annotated axes",
        "baseline_30deg_velocity_rad_s": baseline["single_sqp_metrics"][
            "mean_joint_velocity_rad_s"
        ],
        "initial_observed_pre_bounds_deg": initial.tolist(),
        "active_bound_indices": active.tolist(),
        "direction_order": ["Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+"],
        "grid_levels": fractions.tolist(),
        "evaluations": len(records),
        "best": best,
        "improvement_vs_30deg_percent": 100.0 * (
            1.0
            - _velocity(best)
            / float(baseline["single_sqp_metrics"][
                "mean_joint_velocity_rad_s"
            ])
        ),
        "candidates": sorted(records, key=_velocity),
    }
    _write_json(root / "search.json", payload)
    print(json.dumps(payload["best"], ensure_ascii=False, indent=2))
    print(
        f"improvement_vs_30deg={payload['improvement_vs_30deg_percent']:.6f}%",
        flush=True,
    )
    print(f"Saved: {root / 'search.json'}", flush=True)


if __name__ == "__main__":
    main()
