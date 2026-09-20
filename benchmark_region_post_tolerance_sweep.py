"""Sweep one stage tolerance on the upright-cylinder Region task."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_geometry_metric_diagnostics import (
    _THREAD_ENV,
    _run_condition,
    _write_json,
)
from tasktol.config import TELEOP_DT
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


TASK_IDS = (
    "geometry_region_cylinder_upright",
)
POST_LIMITS_DEG = tuple(range(30, 9, -2))
PRE_LIMITS_DEG = tuple(range(30, -1, -2))


def _task(task_id: str):
    matches = [
        pair for pair in training_tasks_for_subcategory(
            GEOMETRIC_BASIS_SUBCATEGORY,
        ) if pair[1].task_id == task_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered task {task_id!r}")
    return matches[0]


def _run_candidate(
    task_id: str,
    seed: int,
    swept_limit_deg: int,
    sweep_stage: str,
    output_root: str,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    scene, task = _task(task_id)
    pre_limit_deg = swept_limit_deg if sweep_stage == "pre" else 30
    post_limit_deg = swept_limit_deg if sweep_stage == "post" else 30
    condition = f"pre{pre_limit_deg:02d}_post{post_limit_deg:02d}deg"
    result = _run_condition(
        scene.scene_id,
        scene.runtime_scene,
        task.task_id,
        task.runtime_task,
        task.instructions[0],
        seed,
        condition,
        Path(output_root) / task_id / f"seed_{seed:02d}" / condition,
        oracle_stage_tolerance_limits_rad=(
            math.radians(pre_limit_deg), math.radians(post_limit_deg),
        ),
    )
    return {
        "dataset_task_id": task_id,
        "seed": seed,
        "pre_limit_deg": pre_limit_deg,
        "post_limit_deg": post_limit_deg,
        "swept_limit_deg": swept_limit_deg,
        "condition": result,
    }


def _velocity(condition: dict[str, Any]) -> float:
    return float(
        condition["trajectory_metric_domains"]["optimized_10hz"]
        ["mean_joint_movement_rad"]
    ) / TELEOP_DT


def _higher_is_better_metric(
    condition: dict[str, Any], name: str,
) -> float:
    return float(condition["jacobian"][name])


def _lower_is_better_metric(
    condition: dict[str, Any], name: str,
) -> float:
    return float(
        condition["trajectory_metric_domains"]["optimized_10hz"][name]
    )


def _aggregate(
    candidates: list[dict[str, Any]],
    baselines: dict[tuple[str, int], dict[str, Any]],
    sweep_stage: str,
    limits_deg: tuple[int, ...],
) -> list[dict[str, Any]]:
    rows = []
    for task_id in TASK_IDS:
        for swept_limit_deg in limits_deg:
            selected = sorted(
                (
                    row for row in candidates
                    if row["dataset_task_id"] == task_id
                    and row["swept_limit_deg"] == swept_limit_deg
                ),
                key=lambda row: row["seed"],
            )
            if not selected:
                continue
            strict = [baselines[(task_id, row["seed"])] for row in selected]
            released = [row["condition"] for row in selected]
            strict_velocity = np.asarray([_velocity(row) for row in strict])
            release_velocity = np.asarray([_velocity(row) for row in released])
            velocity_improvement = 100.0 * (
                strict_velocity - release_velocity
            ) / np.maximum(np.abs(strict_velocity), 1e-12)
            metrics: dict[str, Any] = {}
            for name in (
                "mean_joint_acceleration_rad_s2",
                "mean_joint_jerk_rad_s3",
            ):
                reference = np.asarray([
                    _lower_is_better_metric(row, name) for row in strict
                ])
                value = np.asarray([
                    _lower_is_better_metric(row, name) for row in released
                ])
                metrics[name] = {
                    "strict_mean": float(np.mean(reference)),
                    "release_mean": float(np.mean(value)),
                    "mean_paired_improvement_percent": float(np.mean(
                        100.0 * (reference - value)
                        / np.maximum(np.abs(reference), 1e-12)
                    )),
                }
            for name in (
                "mean_yoshikawa",
                "mean_sigma_min_full",
                "minimum_sigma_min_full",
                "mean_sigma_min_task_conditioned",
                "minimum_sigma_min_task_conditioned",
            ):
                reference = np.asarray([
                    _higher_is_better_metric(row, name) for row in strict
                ])
                value = np.asarray([
                    _higher_is_better_metric(row, name) for row in released
                ])
                metrics[name] = {
                    "strict_mean": float(np.mean(reference)),
                    "release_mean": float(np.mean(value)),
                    "mean_paired_improvement_percent": float(np.mean(
                        100.0 * (value - reference)
                        / np.maximum(np.abs(reference), 1e-12)
                    )),
                }
            rows.append({
                "dataset_task_id": task_id,
                "sweep_stage": sweep_stage,
                "pre_limit_deg": selected[0]["pre_limit_deg"],
                "post_limit_deg": selected[0]["post_limit_deg"],
                "swept_limit_deg": swept_limit_deg,
                "seeds": len(selected),
                "successes": int(sum(row["task_success"] for row in released)),
                "success_rate": float(np.mean([
                    row["task_success"] for row in released
                ])),
                "mean_velocity_rad_s": float(np.mean(release_velocity)),
                "mean_paired_velocity_improvement_percent": float(
                    np.mean(velocity_improvement)
                ),
                "median_paired_velocity_improvement_percent": float(
                    np.median(velocity_improvement)
                ),
                "velocity_improved_seed_rate": float(np.mean(
                    velocity_improvement > 0.0
                )),
                "metrics": metrics,
            })
    return rows


def _load_strict_baselines(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for episode in payload["episodes"]:
        task_id = episode["dataset_task_id"]
        if task_id in TASK_IDS:
            result[(task_id, int(episode["seed"]))] = episode["conditions"]["strict"]
    expected = {(task_id, seed) for task_id in TASK_IDS for seed in range(20)}
    if set(result) != expected:
        raise ValueError("strict baseline does not contain every task x 20 seeds")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--sweep-stage", choices=("pre", "post"), default="post",
    )
    parser.add_argument(
        "--strict-results",
        type=Path,
        default=Path(
            "analysis_results/geometry_metric_diagnostics_30deg_20seed_"
            "semantic_masks_fixed_terminal_release/results.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    baselines = _load_strict_baselines(args.strict_results)
    limits_deg = (
        PRE_LIMITS_DEG if args.sweep_stage == "pre" else POST_LIMITS_DEG
    )
    if args.output_dir is None:
        args.output_dir = Path(
            "analysis_results/region_cylinder_upright_"
            + (
                "pre_tolerance_sweep_pre30to0_post30_step2_20seed"
                if args.sweep_stage == "pre"
                else "post_tolerance_sweep_pre30_post30to10_step2_20seed"
            )
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = [
        (task_id, seed, swept_limit)
        for task_id in TASK_IDS
        for seed in range(20)
        for swept_limit in limits_deg
    ]
    candidates: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_candidate,
                task_id,
                seed,
                swept_limit,
                args.sweep_stage,
                str(args.output_dir),
            ): (task_id, seed, swept_limit)
            for task_id, seed, swept_limit in work
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            task_id, seed, swept_limit = futures[future]
            try:
                candidates.append(future.result())
                status = int(candidates[-1]["condition"]["task_success"])
            except Exception as error:
                errors.append({
                    "dataset_task_id": task_id,
                    "seed": seed,
                    "sweep_stage": args.sweep_stage,
                    "swept_limit_deg": swept_limit,
                    "error": f"{type(error).__name__}: {error}",
                })
                status = errors[-1]["error"]
            payload = {
                "experiment": "region_stage_tolerance_sweep",
                "configuration": {
                    "tasks": list(TASK_IDS),
                    "seeds_per_task": 20,
                    "sweep_stage": args.sweep_stage,
                    "fixed_limit_deg": 30,
                    "swept_limits_deg": list(limits_deg),
                    "step_deg": 2,
                    "controller": "single-step constrained IPOPT",
                    "release_loss_weight": 0.0,
                    "statistical_unit": "seed",
                    "strict_baseline": str(args.strict_results),
                    "terminal_release_phase_fix": True,
                },
                "completed_candidates": len(candidates),
                "errors": errors,
                "candidates": sorted(
                    candidates,
                    key=lambda row: (
                        row["dataset_task_id"], row["swept_limit_deg"], row["seed"],
                    ),
                ),
                "aggregate": _aggregate(
                    candidates, baselines, args.sweep_stage, limits_deg,
                ),
            }
            _write_json(args.output_dir / "results.json", payload)
            print(
                f"[{completed}/{len(work)}] {task_id} seed={seed} "
                f"{args.sweep_stage}={swept_limit} success={status}",
                flush=True,
            )
    print(f"Saved: {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
