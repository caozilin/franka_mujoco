"""Compare stage-end and real-time nominal tolerance frames on training tasks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
)


FRAME_MODES = (
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
)
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_METRICS: dict[str, tuple[tuple[str, ...], str]] = {
    "optimized_position_error_m": (
        ("trajectory_metric_domains", "optimized_10hz", "mean_position_error_m"),
        "lower",
    ),
    "optimized_rotation_error_rad": (
        ("trajectory_metric_domains", "optimized_10hz", "mean_rotation_error_rad"),
        "lower",
    ),
    "optimized_joint_movement_rad": (
        ("trajectory_metric_domains", "optimized_10hz", "mean_joint_movement_rad"),
        "lower",
    ),
    "optimized_joint_acceleration_rad_s2": (
        (
            "trajectory_metric_domains",
            "optimized_10hz",
            "mean_joint_acceleration_rad_s2",
        ),
        "lower",
    ),
    "optimized_joint_jerk_rad_s3": (
        ("trajectory_metric_domains", "optimized_10hz", "mean_joint_jerk_rad_s3"),
        "lower",
    ),
    "optimized_manipulability": (
        ("trajectory_metric_domains", "optimized_10hz", "mean_manipulability"),
        "higher",
    ),
    "actual_1khz_position_error_m": (
        ("trajectory_metric_domains", "actual_1khz", "mean_position_error_m"),
        "lower",
    ),
    "actual_1khz_rotation_error_rad": (
        ("trajectory_metric_domains", "actual_1khz", "mean_rotation_error_rad"),
        "lower",
    ),
    "actual_1khz_joint_acceleration_rad_s2": (
        (
            "trajectory_metric_domains",
            "actual_1khz",
            "mean_joint_acceleration_rad_s2",
        ),
        "lower",
    ),
    "actual_1khz_joint_jerk_rad_s3": (
        ("trajectory_metric_domains", "actual_1khz", "mean_joint_jerk_rad_s3"),
        "lower",
    ),
    "actual_1khz_manipulability": (
        ("trajectory_metric_domains", "actual_1khz", "mean_manipulability"),
        "higher",
    ),
    "mean_yoshikawa": (("jacobian", "mean_yoshikawa"), "higher"),
    "mean_sigma_min_full": (("jacobian", "mean_sigma_min_full"), "higher"),
    "minimum_sigma_min_full": (
        ("jacobian", "minimum_sigma_min_full"),
        "higher",
    ),
    "mean_sigma_min_task_conditioned": (
        ("jacobian", "mean_sigma_min_task_conditioned"),
        "higher",
    ),
    "minimum_sigma_min_task_conditioned": (
        ("jacobian", "minimum_sigma_min_task_conditioned"),
        "higher",
    ),
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _value(payload: dict[str, Any], path: Iterable[str]) -> float:
    value: Any = payload
    for key in path:
        value = value[key]
    return float(value)


def _release_magnitude(condition: dict[str, Any], statistic: str) -> float:
    return float(sum(
        np.sum(np.asarray(condition["release_statistics"][phase][statistic]))
        for phase in ("pregrasp", "postgrasp")
    ))


def _run_episode(
    task_index: int,
    seed: int,
    output_root: str,
    robot_uid: str,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    scene, task = training_tasks()[task_index]
    root = Path(output_root) / task.task_id / f"seed_{seed:02d}"
    conditions: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for mode in FRAME_MODES:
        try:
            conditions[mode] = _run_condition(
                scene.scene_id,
                scene.runtime_scene,
                task.task_id,
                task.runtime_task,
                task.instructions[0],
                seed,
                "release_30deg",
                root / mode,
                robot_uid=robot_uid,
                objective_profile="delta_q_conditioning",
                objective_motion_weight=1.0,
                objective_sigma_min_weight=0.0,
                objective_sigma_min_length_scale_m=1.0,
                objective_ema_release_loss_weight=0.1,
                environment_randomization=False,
                preset_speed_scale=1.0,
                record_media=False,
                tolerance_frame_mode=mode,
            )
        except Exception as error:  # Preserve the paired run's other branch.
            errors[mode] = f"{type(error).__name__}: {error}"
    episode = {
        "dataset_scene_id": scene.scene_id,
        "runtime_scene": scene.runtime_scene,
        "dataset_task_id": task.task_id,
        "runtime_task": task.runtime_task,
        "robot_uid": robot_uid,
        "seed": seed,
        "conditions": conditions,
        "errors": errors,
    }
    _write_json(root / "result.json", episode)
    return episode


def _paired(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        episode for episode in episodes
        if all(mode in episode["conditions"] for mode in FRAME_MODES)
    ]


def _metric_summary(
    episodes: list[dict[str, Any]],
    *,
    both_success_only: bool,
) -> dict[str, Any]:
    selected = _paired(episodes)
    if both_success_only:
        selected = [
            episode for episode in selected
            if all(
                episode["conditions"][mode]["task_success"]
                for mode in FRAME_MODES
            )
        ]
    result: dict[str, Any] = {}
    for name, (path, direction) in _METRICS.items():
        endpoint = np.asarray([
            _value(episode["conditions"][FRAME_MODES[0]], path)
            for episode in selected
        ], dtype=float)
        realtime = np.asarray([
            _value(episode["conditions"][FRAME_MODES[1]], path)
            for episode in selected
        ], dtype=float)
        valid = np.isfinite(endpoint) & np.isfinite(realtime)
        endpoint = endpoint[valid]
        realtime = realtime[valid]
        delta = realtime - endpoint
        improvement = delta if direction == "higher" else -delta
        denominator = np.maximum(np.abs(endpoint), 1.0e-12)
        result[name] = {
            "direction": f"{direction}_is_better",
            "pairs": int(len(endpoint)),
            "stage_endpoint_mean": (
                float(np.mean(endpoint)) if len(endpoint) else None
            ),
            "realtime_nominal_mean": (
                float(np.mean(realtime)) if len(realtime) else None
            ),
            "mean_delta_realtime_minus_endpoint": (
                float(np.mean(delta)) if len(delta) else None
            ),
            "mean_paired_improvement_percent": (
                float(np.mean(100.0 * improvement / denominator))
                if len(improvement) else None
            ),
            "median_paired_improvement_percent": (
                float(np.median(100.0 * improvement / denominator))
                if len(improvement) else None
            ),
            "realtime_better": int(np.count_nonzero(improvement > 1.0e-12)),
            "endpoint_better": int(np.count_nonzero(improvement < -1.0e-12)),
            "ties": int(np.count_nonzero(np.abs(improvement) <= 1.0e-12)),
        }
    return result


def _summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = _paired(episodes)
    endpoint_success = np.asarray([
        episode["conditions"][FRAME_MODES[0]]["task_success"]
        for episode in pairs
    ], dtype=bool)
    realtime_success = np.asarray([
        episode["conditions"][FRAME_MODES[1]]["task_success"]
        for episode in pairs
    ], dtype=bool)
    return {
        "episodes_requested": len(episodes),
        "complete_pairs": len(pairs),
        "condition_errors": sum(len(episode["errors"]) for episode in episodes),
        "success": {
            "stage_endpoint_rate": (
                float(np.mean(endpoint_success)) if len(pairs) else None
            ),
            "realtime_nominal_rate": (
                float(np.mean(realtime_success)) if len(pairs) else None
            ),
            "realtime_only_successes": int(np.count_nonzero(
                realtime_success & ~endpoint_success,
            )),
            "endpoint_only_successes": int(np.count_nonzero(
                endpoint_success & ~realtime_success,
            )),
            "both_success": int(np.count_nonzero(
                realtime_success & endpoint_success,
            )),
            "both_failed": int(np.count_nonzero(
                ~realtime_success & ~endpoint_success,
            )),
        },
        "all_complete_pairs": _metric_summary(
            pairs, both_success_only=False,
        ),
        "both_success_pairs": _metric_summary(
            pairs, both_success_only=True,
        ),
    }


def _write_csvs(output: Path, episodes: list[dict[str, Any]]) -> None:
    metric_names = tuple(_METRICS)
    with (output / "episode_metrics.csv").open(
        "w", newline="", encoding="utf-8",
    ) as handle:
        fields = [
            "dataset_task_id", "seed", "frame_mode", "task_success",
            "termination_reason", "frames", *metric_names,
            "release_mean_absolute_deg_sum",
            "release_peak_absolute_deg_sum",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in sorted(
            episodes, key=lambda item: (item["dataset_task_id"], item["seed"]),
        ):
            for mode in FRAME_MODES:
                condition = episode["conditions"].get(mode)
                if condition is None:
                    continue
                row = {
                    "dataset_task_id": episode["dataset_task_id"],
                    "seed": episode["seed"],
                    "frame_mode": mode,
                    "task_success": int(condition["task_success"]),
                    "termination_reason": condition["termination_reason"],
                    "frames": condition["frames"],
                    "release_mean_absolute_deg_sum": _release_magnitude(
                        condition, "mean_absolute_deg_xyz",
                    ),
                    "release_peak_absolute_deg_sum": _release_magnitude(
                        condition, "peak_absolute_deg_xyz",
                    ),
                }
                row.update({
                    name: _value(condition, path)
                    for name, (path, _direction) in _METRICS.items()
                })
                writer.writerow(row)

    task_ids = sorted({episode["dataset_task_id"] for episode in episodes})
    task_summaries = {
        task_id: _summary([
            episode for episode in episodes
            if episode["dataset_task_id"] == task_id
        ])
        for task_id in task_ids
    }
    with (output / "task_comparison.csv").open(
        "w", newline="", encoding="utf-8",
    ) as handle:
        fields = [
            "dataset_task_id", "complete_pairs", "stage_endpoint_success_rate",
            "realtime_nominal_success_rate", "realtime_only_successes",
            "endpoint_only_successes",
        ]
        for metric in (
            "optimized_joint_movement_rad",
            "optimized_joint_acceleration_rad_s2",
            "optimized_joint_jerk_rad_s3",
            "optimized_manipulability",
            "minimum_sigma_min_full",
        ):
            fields.extend((
                f"{metric}_endpoint_mean",
                f"{metric}_realtime_mean",
                f"{metric}_paired_improvement_percent",
            ))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task_id in task_ids:
            summary = task_summaries[task_id]
            row = {
                "dataset_task_id": task_id,
                "complete_pairs": summary["complete_pairs"],
                "stage_endpoint_success_rate": summary["success"][
                    "stage_endpoint_rate"
                ],
                "realtime_nominal_success_rate": summary["success"][
                    "realtime_nominal_rate"
                ],
                "realtime_only_successes": summary["success"][
                    "realtime_only_successes"
                ],
                "endpoint_only_successes": summary["success"][
                    "endpoint_only_successes"
                ],
            }
            for metric in (
                "optimized_joint_movement_rad",
                "optimized_joint_acceleration_rad_s2",
                "optimized_joint_jerk_rad_s3",
                "optimized_manipulability",
                "minimum_sigma_min_full",
            ):
                values = summary["all_complete_pairs"][metric]
                row.update({
                    f"{metric}_endpoint_mean": values["stage_endpoint_mean"],
                    f"{metric}_realtime_mean": values["realtime_nominal_mean"],
                    f"{metric}_paired_improvement_percent": values[
                        "mean_paired_improvement_percent"
                    ],
                })
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument(
        "--task-id", dest="task_ids", action="append", default=None,
        help="Restrict the run to this training task id; may be repeated.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/tolerance_frame_modes_20seed"),
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.workers <= 0 or args.seed_start < 0:
        raise ValueError("seeds/workers must be positive and seed-start non-negative")
    tasks = training_tasks()
    selected_indices = [
        index for index, (_scene, task) in enumerate(tasks)
        if args.task_ids is None or task.task_id in set(args.task_ids)
    ]
    if not selected_indices:
        raise ValueError("No requested --task-id matches a registered training task")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = [
        (task_index, seed)
        for task_index in selected_indices
        for seed in range(args.seed_start, args.seed_start + args.seeds)
    ]
    episodes: list[dict[str, Any]] = []
    worker_errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_episode,
                task_index,
                seed,
                str(args.output_dir),
                args.robot,
            ): (task_index, seed)
            for task_index, seed in work
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            task_index, seed = futures[future]
            task_id = tasks[task_index][1].task_id
            try:
                episode = future.result()
                episodes.append(episode)
                status = "/".join(
                    f"{mode}:{int(episode['conditions'][mode]['task_success'])}"
                    if mode in episode["conditions"]
                    else f"{mode}:ERROR"
                    for mode in FRAME_MODES
                )
            except Exception as error:
                worker_errors.append({
                    "dataset_task_id": task_id,
                    "seed": seed,
                    "error": f"{type(error).__name__}: {error}",
                })
                status = worker_errors[-1]["error"]
            payload = {
                "experiment": "stage_endpoint_vs_realtime_nominal_tolerance_frame",
                "configuration": {
                    "training_tasks": len(selected_indices),
                    "seeds_per_task": args.seeds,
                    "seed_start": args.seed_start,
                    "workers": args.workers,
                    "robot_uid": args.robot,
                    "frame_modes": list(FRAME_MODES),
                    "tolerance_limit_deg_on_annotated_mask": 30.0,
                    "objective_profile": "delta_q_squared_conditioning_safeguard",
                    "objective_motion_weight": 1.0,
                    "objective_ema_release_loss_weight": 0.1,
                    "preset_speed_scale": 1.0,
                    "environment_randomization": False,
                    "statistical_unit": "paired task seed",
                },
                "completed_episodes": len(episodes),
                "worker_errors": worker_errors,
                "summary": _summary(episodes),
                "task_summaries": {
                    current_task_id: _summary([
                        episode for episode in episodes
                        if episode["dataset_task_id"] == current_task_id
                    ])
                    for current_task_id in sorted({
                        episode["dataset_task_id"] for episode in episodes
                    })
                },
                "episodes": sorted(
                    episodes,
                    key=lambda item: (item["dataset_task_id"], item["seed"]),
                ),
            }
            _write_json(args.output_dir / "results.json", payload)
            print(
                f"[{completed}/{len(work)}] {task_id} seed={seed} {status}",
                flush=True,
            )
    _write_csvs(args.output_dir, episodes)
    print(f"Saved: {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
