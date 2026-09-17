"""Run preset closed-loop Panda rollouts for the release-loss ablation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from benchmark_unbounded_tolerance import (
    EpisodeCase,
    build_case,
    episode_record,
    episode_seeds,
    training_tasks,
)
from tasktol.config import PROJECT_ROOT
from tasktol.counterfactual.kinematic import KINEMATIC_METRIC_NAMES
from tasktol.counterfactual.runner import run_counterfactual_trial


_CONDITIONS = (
    ("tolerance_off", False, 0.0),
    ("loss_1", True, 1.0),
    ("loss_0.5", True, 0.5),
    ("loss_0", True, 0.0),
)
_NUMERIC_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_RELEASE_STAGES = ("pregrasp", "postgrasp")
_AXES = ("rx", "ry", "rz")


@dataclass(frozen=True)
class AblationCase:
    condition: str
    tolerance_enabled: bool
    release_loss_weight: float
    episode: EpisodeCase


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--maximum-frames", type=int, default=600)
    parser.add_argument("--object-clearance", type=float, default=0.05)
    parser.add_argument(
        "--rotation-tolerance-deg", type=float, default=45.0,
        help="symmetric bound on each task-masked rotation axis (default: 45)",
    )
    parser.add_argument(
        "--randomize-environment", action="store_true",
        help="also randomize table, cameras, and lighting",
    )
    parser.add_argument(
        "--output", type=Path,
        default=None,
        help="output directory (default: timestamp under analysis_results)",
    )
    args = parser.parse_args()
    if args.episodes_per_task <= 0:
        parser.error("--episodes-per-task must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.maximum_frames <= 0:
        parser.error("--maximum-frames must be positive")
    if args.object_clearance <= 0.0:
        parser.error("--object-clearance must be positive")
    if not 0.0 <= args.rotation_tolerance_deg <= 90.0:
        parser.error("--rotation-tolerance-deg must be in [0, 90]")
    return args


def build_cases(args: argparse.Namespace) -> list[AblationCase]:
    seeds = episode_seeds(args.seed, args.episodes_per_task)
    return [
        AblationCase(
            condition,
            tolerance_enabled,
            weight,
            build_case(
                task,
                episode_index,
                seed,
                robot_uid="panda",
                maximum_frames=args.maximum_frames,
                object_clearance_m=args.object_clearance,
                randomize_environment=args.randomize_environment,
                unbounded_rotation_tolerance_deg=args.rotation_tolerance_deg,
                release_loss_weight=weight,
                tolerance_enabled=tolerance_enabled,
            ),
        )
        for condition, tolerance_enabled, weight in _CONDITIONS
        for task in training_tasks()
        for episode_index, seed in enumerate(seeds)
    ]


def _safe_number(value: object) -> float | int | None:
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _episode_release_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Reduce per-subtask Pre/Post final/extrema telemetry to one episode."""
    masks = record.get("spec", {}).get(
        "sqp_stage_rotation_masks", [[0, 0, 0], [0, 0, 0]],
    )
    output: dict[str, Any] = {}
    for stage_index, stage in enumerate(_RELEASE_STAGES):
        mask = (
            list(masks[stage_index])
            if (
                isinstance(masks, (list, tuple))
                and len(masks) == 2
                and isinstance(masks[stage_index], (list, tuple))
                and len(masks[stage_index]) == 3
            )
            else [0, 0, 0]
        )
        for axis_index, axis in enumerate(_AXES):
            output[f"{stage}_tolerance_mask_{axis}"] = int(mask[axis_index])

        end_totals = np.zeros(3, dtype=float)
        stage_maxima = np.zeros(3, dtype=float)
        observed = False
        for release in record.get("stage_releases", []):
            if release.get("stage") != stage or not release.get("observed"):
                continue
            final = release.get("released_rotation_deg")
            minimum = release.get("release_min_deg")
            maximum = release.get("release_max_deg")
            if not all(
                isinstance(vector, (list, tuple)) and len(vector) == 3
                for vector in (final, minimum, maximum)
            ):
                continue
            safe_final = [_safe_number(value) for value in final]
            safe_minimum = [_safe_number(value) for value in minimum]
            safe_maximum = [_safe_number(value) for value in maximum]
            if any(
                value is None
                for vector in (safe_final, safe_minimum, safe_maximum)
                for value in vector
            ):
                continue
            end_totals += np.abs(np.asarray(safe_final, dtype=float))
            stage_maxima = np.maximum(
                stage_maxima,
                np.maximum(
                    np.abs(np.asarray(safe_minimum, dtype=float)),
                    np.abs(np.asarray(safe_maximum, dtype=float)),
                ),
            )
            observed = True
        for axis_index, axis in enumerate(_AXES):
            output[f"{stage}_end_cumulative_release_{axis}_deg"] = (
                float(end_totals[axis_index]) if observed else None
            )
            output[f"{stage}_max_release_{axis}_deg"] = (
                float(stage_maxima[axis_index]) if observed else None
            )
        output[f"{stage}_end_cumulative_release_l1_deg"] = (
            float(np.sum(end_totals)) if observed else None
        )
        output[f"{stage}_max_release_l1_deg"] = (
            float(np.sum(stage_maxima)) if observed else None
        )
    return output


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = len(records)
    successes = sum(bool(record.get("success")) for record in records)
    output: dict[str, Any] = {
        "episodes": episodes,
        "successes": successes,
        "failures": episodes - successes,
        "success_rate": successes / episodes if episodes else 0.0,
    }
    for metric in KINEMATIC_METRIC_NAMES:
        values = [
            float(record["trajectory_kinematics"][metric])
            for record in records
            if record.get("trajectory_kinematics", {}).get(metric) is not None
        ]
        output[metric] = float(np.mean(values)) if values else None
    return output


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        condition: {
            "overall": _aggregate(selected := [
                record for record in records
                if record["condition"] == condition
            ]),
            "by_task": {
                task_id: _aggregate([
                    record for record in selected
                    if record["task_id"] == task_id
                ])
                for task_id in sorted({record["task_id"] for record in selected})
            },
        }
        for condition, _, _ in _CONDITIONS
    }


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    release_fields = tuple(
        field
        for stage in _RELEASE_STAGES
        for field in (
            *(f"{stage}_tolerance_mask_{axis}" for axis in _AXES),
            *(
                f"{stage}_end_cumulative_release_{axis}_deg"
                for axis in _AXES
            ),
            f"{stage}_end_cumulative_release_l1_deg",
            *(f"{stage}_max_release_{axis}_deg" for axis in _AXES),
            f"{stage}_max_release_l1_deg",
        )
    )
    fields = (
        "condition", "tolerance_enabled", "release_loss_weight", "task_id",
        "scene_id", "episode_index", "seed", "success", "termination_reason",
        *KINEMATIC_METRIC_NAMES, *release_fields,
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            kinematics = record.get("trajectory_kinematics", {})
            writer.writerow({
                "condition": record["condition"],
                "tolerance_enabled": record["tolerance_enabled"],
                "release_loss_weight": record["release_loss_weight"],
                "task_id": record["task_id"],
                "scene_id": record["scene_id"],
                "episode_index": record["episode_index"],
                "seed": record["spec"]["seed"],
                "success": record["success"],
                "termination_reason": record["termination_reason"],
                **{
                    metric: _safe_number(kinematics.get(metric))
                    for metric in KINEMATIC_METRIC_NAMES
                },
                **{field: record.get(field) for field in release_fields},
            })


def _write_task_csv(path: Path, summary: dict[str, Any]) -> None:
    fields = (
        "condition", "task_id", "episodes", "successes", "failures",
        "success_rate", *KINEMATIC_METRIC_NAMES,
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for condition, _, _ in _CONDITIONS:
            for task_id, metrics in summary[condition]["by_task"].items():
                writer.writerow({
                    "condition": condition,
                    "task_id": task_id,
                    **metrics,
                })


def _progress(completed: int, total: int, case: AblationCase, success: bool) -> None:
    width = 32
    fraction = completed / total
    filled = min(width, int(width * fraction))
    bar = (
        "=" * width if filled == width
        else "=" * filled + ">" + "." * (width - filled - 1)
    )
    print(
        f"\r[{bar}] {completed:>5}/{total} {fraction:6.1%} "
        f"{case.condition:<13} {case.episode.task.task_id[:28]:<28} "
        f"ok={int(success)}",
        end="", file=sys.stderr, flush=True,
    )


def _metric_cell(value: object, width: int) -> str:
    return (
        f"{float(value):>{width}.4g}"
        if value is not None
        else f"{'n/a':>{width}}"
    )


def main() -> None:
    args = parse_args()
    cases = build_cases(args)
    output = args.output or (
        PROJECT_ROOT / "analysis_results" / "preset_loss_ablation"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=False)

    previous_thread_env = {key: os.environ.get(key) for key in _NUMERIC_THREAD_ENV}
    os.environ.update(_NUMERIC_THREAD_ENV)
    records: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_counterfactual_trial, case.episode.spec): case
                for case in cases
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                case = futures[future]
                try:
                    result = future.result()
                    record = episode_record(case.episode, result)
                except Exception as error:
                    record = {
                        "spec": asdict(case.episode.spec),
                        "scene_id": case.episode.task.scene_id,
                        "task_id": case.episode.task.task_id,
                        "episode_index": case.episode.episode_index,
                        "success": False,
                        "termination_reason": (
                            f"runner_error:{type(error).__name__}: {error}"
                        ),
                        "trajectory_kinematics": {},
                    }
                record.update({
                    "condition": case.condition,
                    "tolerance_enabled": case.tolerance_enabled,
                    "release_loss_weight": case.release_loss_weight,
                })
                record.update(_episode_release_fields(record))
                records.append(record)
                _progress(completed, len(cases), case, bool(record["success"]))
    finally:
        for key, value in previous_thread_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    print(file=sys.stderr)

    records.sort(key=lambda record: (
        record["condition"], record["task_id"], record["episode_index"],
    ))
    summary = summarize(records)
    csv_path = output / "episode_metrics.csv"
    _write_csv(csv_path, records)
    task_csv_path = output / "task_metrics.csv"
    _write_task_csv(task_csv_path, summary)
    episodes_path = output / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
    payload = {
        "schema_version": "1.1",
        "experiment": "preset_closed_loop_release_loss_ablation",
        "created_at": datetime.now().astimezone().isoformat(),
        "robot_uid": "panda",
        "controller": "sqp_release",
        "execution_mode": "simulation",
        "episodes_per_task_per_condition": args.episodes_per_task,
        "episode_seeds": list(episode_seeds(args.seed, args.episodes_per_task)),
        "rotation_tolerance_deg": args.rotation_tolerance_deg,
        "conditions": [
            {
                "name": name,
                "tolerance_enabled": enabled,
                "release_loss_weight": weight,
            }
            for name, enabled, weight in _CONDITIONS
        ],
        "release_telemetry": {
            "stages": list(_RELEASE_STAGES),
            "axes": list(_AXES),
            "unit": "degree",
            "end_cumulative_release": (
                "per-axis sum across subtasks of the absolute optimizer-owned "
                "stage-relative release at each stage endpoint"
            ),
            "max_release": (
                "per-axis maximum absolute optimizer-owned stage-relative "
                "release observed during the stage across subtasks"
            ),
            "l1": "sum of the three per-axis values",
            "aggregation": "episode only",
        },
        "tasks": [task.task_id for task in training_tasks()],
        "total_episodes": len(cases),
        "workers": args.workers,
        "wall_time_s": time.monotonic() - started,
        "summary": summary,
        "episode_metrics_csv": str(csv_path),
        "task_metrics_csv": str(task_csv_path),
        "episodes_jsonl": str(episodes_path),
    }
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("condition       success   velocity    acceleration  jerk        manipulability")
    for condition, _, _ in _CONDITIONS:
        item = summary[condition]["overall"]
        print(
            f"{condition:<15} {item['success_rate']:>7.1%} "
            f"{_metric_cell(item['mean_joint_velocity_rad_s'], 11)} "
            f"{_metric_cell(item['mean_joint_acceleration_rad_s2'], 13)} "
            f"{_metric_cell(item['mean_joint_jerk_rad_s3'], 11)} "
            f"{_metric_cell(item['mean_manipulability'], 15)}"
        )
    print(f"Saved summary: {summary_path}")
    print(f"Saved per-task CSV: {task_csv_path}")
    print(f"Saved per-episode CSV: {csv_path}")


if __name__ == "__main__":
    main()
