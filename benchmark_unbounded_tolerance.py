"""Measure natural SQP release with each task's declared masks unbounded.

The experiment keeps the normal UI phase semantics: Pre-grasp and Post-grasp
retain their task-authored rotation masks and only masked axes lose their finite
walls. Grasp and Release remain Specific. Each failed first-pass rollout is
replayed deterministically with video enabled.
"""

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
import re
import sys
from typing import Any, Iterable

import numpy as np

# Failure-video replay is always offscreen. EGL avoids depending on whether a
# Linux worker inherited a valid X11/Wayland display; an explicit user choice
# still wins through ``setdefault``.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from tasktol.config import PROJECT_ROOT
from tasktol.counterfactual.runner import (
    CounterfactualTrialResult,
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.counterfactual.video import VIDEO_VIEWS
from tasktol.data.task_sets import TRAINING_DATASET_SCENES
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tasks.catalog import POT_LID_TASKS, pot_lid_task_spec
from tasktol.tolerance.annotations import (
    LYING_CYLINDER_STAGE_ROTATION_MASKS,
    UPRIGHT_CYLINDER_SCENES,
    UPRIGHT_CYLINDER_STAGE_ROTATION_MASKS,
    lying_cylinder_stage_rotation_masks,
    pot_lid_stage_rotation_masks,
    static_stage_rotation_masks,
)
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks


_STABLE_PHASES = ("pregrasp", "postgrasp")
_NUMERIC_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class ExperimentTask:
    scene_id: str
    task_id: str
    runtime_scene: str
    runtime_task: str


@dataclass(frozen=True)
class EpisodeCase:
    task: ExperimentTask
    episode_index: int
    spec: CounterfactualTrialSpec


def _tasks_from_scenes(scenes: Iterable[Any]) -> tuple[ExperimentTask, ...]:
    return tuple(
        ExperimentTask(
            scene.scene_id,
            task.task_id,
            scene.runtime_scene,
            task.runtime_task,
        )
        for scene in scenes
        for task in scene.tasks
    )


def available_tasks() -> tuple[ExperimentTask, ...]:
    return training_tasks()


def training_tasks() -> tuple[ExperimentTask, ...]:
    return _tasks_from_scenes(TRAINING_DATASET_SCENES)


def task_rotation_masks(
    task: ExperimentTask,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the task-declared masks for this legacy benchmark only."""
    long_subtasks = long_task_subtask_stage_rotation_masks(task.runtime_task)
    if long_subtasks:
        return long_subtasks[0][1]
    static = static_stage_rotation_masks(task.runtime_scene, task.runtime_task)
    if static is not None:
        return static
    if task.runtime_task in POT_LID_TASKS:
        lid_kind, _ = pot_lid_task_spec(task.runtime_task)
        return pot_lid_stage_rotation_masks(lid_kind)
    if task.runtime_scene in LYING_CYLINDER_STAGE_ROTATION_MASKS:
        return lying_cylinder_stage_rotation_masks(task.runtime_scene)
    if task.runtime_scene in UPRIGHT_CYLINDER_SCENES:
        return UPRIGHT_CYLINDER_STAGE_ROTATION_MASKS
    if task.task_id == "adjust_rectangular_bottle":
        return ((0, 1, 0), (0, 0, 1))
    return ((0, 1, 0), (0, 0, 1))


def select_tasks(
    requested_task_ids: Iterable[str],
    *,
    select_all: bool = False,
) -> tuple[ExperimentTask, ...]:
    catalog = {task.task_id: task for task in available_tasks()}
    requested = tuple(dict.fromkeys(str(value) for value in requested_task_ids))
    if select_all:
        return tuple(catalog.values())
    missing = [task_id for task_id in requested if task_id not in catalog]
    if missing:
        raise ValueError(
            "Unknown task ID(s): "
            + ", ".join(missing)
            + ". Use --list-tasks to inspect valid IDs."
        )
    return tuple(catalog[task_id] for task_id in requested)


def episode_seeds(base_seed: int, count: int) -> tuple[int, ...]:
    if base_seed < 0:
        raise ValueError("--seed must be non-negative")
    if count <= 0:
        raise ValueError("--episodes must be positive")
    rng = np.random.default_rng(base_seed)
    result: list[int] = []
    while len(result) < count:
        value = int(rng.integers(0, 2**32, dtype=np.uint32))
        if value not in result:
            result.append(value)
    return tuple(result)


def build_case(
    task: ExperimentTask,
    episode_index: int,
    seed: int,
    *,
    robot_uid: str,
    maximum_frames: int,
    object_clearance_m: float,
    randomize_environment: bool,
    unbounded_rotation_tolerance_deg: float = 45.0,
    release_loss_weight: float = 1.0,
    tolerance_enabled: bool = True,
) -> EpisodeCase:
    masks = (
        task_rotation_masks(task)
        if tolerance_enabled
        else ((0, 0, 0), (0, 0, 0))
    )
    tolerance = unbounded_rotation_tolerance_deg
    return EpisodeCase(
        task=task,
        episode_index=episode_index,
        spec=CounterfactualTrialSpec(
            scene=task.runtime_scene,
            task=task.runtime_task,
            robot_uid=robot_uid,
            seed=seed,
            environment_seed=seed if randomize_environment else -1,
            environment_randomization_probability=(
                1.0 if randomize_environment else 0.0
            ),
            stage="pregrasp",
            axis="x",
            direction=1,
            angle_deg=0,
            maximum_frames=maximum_frames,
            object_clearance_m=object_clearance_m,
            controller_mode=(
                "sqp_release" if tolerance_enabled else "sqp_specific"
            ),
            # Use the CLI-provided finite bounds for every stage.  The runner
            # replaces masked axes with +/-inf when this flag is enabled.
            sqp_unbounded_rotation=False,
            sqp_stage_rotation_masks=masks,
            sqp_stage_negative_limits_deg=(
                (tolerance, tolerance, tolerance),
                (tolerance, tolerance, tolerance),
            ),
            sqp_stage_positive_limits_deg=(
                (tolerance, tolerance, tolerance),
                (tolerance, tolerance, tolerance),
            ),
            sqp_loss_weights=(1.0, 0.0, release_loss_weight),
        ),
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _stage_release_records(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    releases = evaluation.get("sqp_subtask_stage_final_release_deg", [])
    extrema = evaluation.get("sqp_subtask_stage_release_extrema_deg", [])
    counts = evaluation.get("sqp_subtask_stage_release_sample_counts", [])
    stage_masks = evaluation.get(
        "sqp_stage_rotation_masks", [[0, 0, 0], [0, 0, 0]],
    )
    extrema_by_subtask = {
        int(record.get("subtask_index", index)): record
        for index, record in enumerate(extrema)
        if isinstance(record, dict)
    }
    count_by_subtask = {
        int(record.get("subtask_index", index)): record
        for index, record in enumerate(counts)
        if isinstance(record, dict)
    }
    if not isinstance(releases, list) or not releases:
        releases = [{
            "subtask_index": 0,
            "pregrasp": [None, None, None],
            "postgrasp": [None, None, None],
        }]

    result: list[dict[str, Any]] = []
    for index, release in enumerate(releases):
        if not isinstance(release, dict):
            continue
        subtask_index = int(release.get("subtask_index", index))
        subtask_counts = count_by_subtask.get(subtask_index, {})
        subtask_extrema = extrema_by_subtask.get(subtask_index, {})
        for stage in ("pregrasp", "grasp", "postgrasp", "release"):
            stable = stage in _STABLE_PHASES
            stage_index = 0 if stage == "pregrasp" else 1
            rotation_mask = (
                list(stage_masks[stage_index])
                if stable
                and isinstance(stage_masks, (list, tuple))
                and len(stage_masks) == 2
                and isinstance(stage_masks[stage_index], (list, tuple))
                and len(stage_masks[stage_index]) == 3
                else [0, 0, 0]
            )
            samples = int(subtask_counts.get(stage, 0))
            values = (
                release.get(stage, [None, None, None])
                if stable else [0.0, 0.0, 0.0]
            )
            vector = list(values) if isinstance(values, (list, tuple)) else [None] * 3
            if len(vector) != 3:
                vector = [None, None, None]
            stage_extrema = subtask_extrema.get(stage, {})
            negative_magnitude = (
                stage_extrema.get("negative", [None, None, None])
                if stable else [0.0, 0.0, 0.0]
            )
            maximum = (
                stage_extrema.get("positive", [None, None, None])
                if stable else [0.0, 0.0, 0.0]
            )
            negative_vector = (
                list(negative_magnitude)
                if (
                    isinstance(negative_magnitude, (list, tuple))
                    and len(negative_magnitude) == 3
                )
                else [None, None, None]
            )
            minimum_vector = [
                -float(value) if value is not None else None
                for value in negative_vector
            ]
            maximum_vector = (
                list(maximum)
                if isinstance(maximum, (list, tuple)) and len(maximum) == 3
                else [None, None, None]
            )
            result.append({
                "subtask_index": subtask_index,
                "stage": stage,
                "rotation_mask": [int(value) for value in rotation_mask],
                "released_rotation_deg": _json_safe(vector),
                "release_min_deg": _json_safe(minimum_vector),
                "release_max_deg": _json_safe(maximum_vector),
                "sample_count": samples,
                "observed": samples > 0,
                "rotation_mode": (
                    "task_mask_unbounded" if stable else "specific"
                ),
            })
    return result


def episode_record(
    case: EpisodeCase,
    result: CounterfactualTrialResult,
) -> dict[str, Any]:
    payload = result.as_dict()
    payload.update({
        "scene_id": case.task.scene_id,
        "task_id": case.task.task_id,
        "episode_index": case.episode_index,
        "stage_releases": _stage_release_records(result.evaluation),
        "failure_video": None,
        "success_video": None,
        "success_release_score_deg": None,
    })
    return _json_safe(payload)


def two_stage_release_score(record: dict[str, Any]) -> float:
    """Return the combined maximum absolute release for stable stages.

    For every Pre-grasp/Post-grasp coordinate, use the larger absolute value
    of its observed stage minimum/maximum, then sum those magnitudes. Grasp and
    Release are intentionally excluded because they are Specific phases.
    """
    score = 0.0
    for release in record.get("stage_releases", []):
        if release.get("stage") not in _STABLE_PHASES:
            continue
        minimum = release.get("release_min_deg", [])
        maximum = release.get("release_max_deg", [])
        fallback = release.get("released_rotation_deg", [])
        if not isinstance(minimum, (list, tuple)):
            minimum = []
        if not isinstance(maximum, (list, tuple)):
            maximum = []
        if not isinstance(fallback, (list, tuple)):
            fallback = []
        if not minimum and not maximum and not fallback:
            continue
        for index in range(3):
            candidates = []
            for values in (minimum, maximum):
                if index < len(values) and values[index] is not None:
                    candidates.append(values[index])
            if not candidates and index < len(fallback):
                candidates.append(fallback[index])
            numeric = []
            for value in candidates:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    numeric.append(abs(number))
            if numeric:
                score += max(numeric)
    return score


def select_success_video_records(
    records: list[dict[str, Any]], *, per_task: int = 2,
) -> list[dict[str, Any]]:
    """Select the highest-scoring successful records for each task."""
    if per_task <= 0:
        return []
    selected: list[dict[str, Any]] = []
    task_ids = sorted({str(record["task_id"]) for record in records})
    for task_id in task_ids:
        candidates = [
            record for record in records
            if record.get("task_id") == task_id and bool(record.get("success"))
        ]
        candidates.sort(
            key=lambda record: (
                -two_stage_release_score(record),
                int(record.get("episode_index", 0)),
                int(record.get("spec", {}).get("seed", 0)),
            )
        )
        selected.extend(candidates[:per_task])
    return selected


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def aggregate(selected: list[dict[str, Any]]) -> dict[str, Any]:
        successes = sum(bool(record.get("success")) for record in selected)
        episodes = len(selected)
        return {
            "episodes": episodes,
            "successes": successes,
            "failures": episodes - successes,
            "success_rate": successes / episodes if episodes else 0.0,
        }

    task_ids = sorted({str(record["task_id"]) for record in records})
    return {
        "overall": aggregate(records),
        "by_task": {
            task_id: aggregate([
                record for record in records
                if record["task_id"] == task_id
            ])
            for task_id in task_ids
        },
    }


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _write_outputs(
    output: Path,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    csv_fields = (
        "task_id", "scene_id", "runtime_scene", "runtime_task",
        "episode_index", "seed", "subtask_index", "stage",
        "rx_mask", "ry_mask", "rz_mask",
        "rx_release_deg", "ry_release_deg", "rz_release_deg",
        "rx_min_release_deg", "ry_min_release_deg", "rz_min_release_deg",
        "rx_max_release_deg", "ry_max_release_deg", "rz_max_release_deg",
        "sample_count", "observed", "rotation_mode", "success",
        "termination_reason", "failure_video", "success_video",
        "success_release_score_deg",
    )
    with (output / "stage_releases.csv").open(
        "w", encoding="utf-8-sig", newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for record in records:
            spec = record["spec"]
            for release in record["stage_releases"]:
                mask = release["rotation_mask"]
                vector = release["released_rotation_deg"]
                minimum = release["release_min_deg"]
                maximum = release["release_max_deg"]
                writer.writerow({
                    "task_id": record["task_id"],
                    "scene_id": record["scene_id"],
                    "runtime_scene": spec["scene"],
                    "runtime_task": spec["task"],
                    "episode_index": record["episode_index"],
                    "seed": spec["seed"],
                    "subtask_index": release["subtask_index"],
                    "stage": release["stage"],
                    "rx_mask": mask[0],
                    "ry_mask": mask[1],
                    "rz_mask": mask[2],
                    "rx_release_deg": vector[0],
                    "ry_release_deg": vector[1],
                    "rz_release_deg": vector[2],
                    "rx_min_release_deg": minimum[0],
                    "ry_min_release_deg": minimum[1],
                    "rz_min_release_deg": minimum[2],
                    "rx_max_release_deg": maximum[0],
                    "ry_max_release_deg": maximum[1],
                    "rz_max_release_deg": maximum[2],
                    "sample_count": release["sample_count"],
                    "observed": release["observed"],
                    "rotation_mode": release["rotation_mode"],
                    "success": record["success"],
                    "termination_reason": record["termination_reason"],
                    "failure_video": record["failure_video"],
                    "success_video": record["success_video"],
                    "success_release_score_deg": record["success_release_score_deg"],
                })

    summary = {
        **metadata,
        "summary": summarize(records),
        "episode_results": records,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", action="append", default=[],
        help="Curated task ID; repeat to select multiple tasks",
    )
    parser.add_argument(
        "--all-tasks", action="store_true",
        help="Compatibility alias for --all-training-tasks",
    )
    parser.add_argument(
        "--all-training-tasks", action="store_true",
        help="Run all registered training tasks, excluding discrimination/unseen",
    )
    parser.add_argument(
        "--list-tasks", action="store_true",
        help="Print selectable task IDs and exit",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per task")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed-list seed")
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--maximum-frames", type=int, default=600)
    parser.add_argument("--object-clearance", type=float, default=0.05)
    parser.add_argument(
        "--unbounded-rotation-tolerance-deg",
        type=float,
        default=45.0,
        help="Finite +/- rotation tolerance used instead of infinite release bounds.",
    )
    parser.add_argument(
        "--release-loss-weight",
        type=float,
        default=1.0,
        help=(
            "weight for release added relative to the frozen per-cycle "
            "physical carry reference; "
            "this does not penalize accumulated or final stage release "
            "(default: 1.0)"
        ),
    )
    parser.add_argument(
        "--randomize-environment", action="store_true",
        help="Also randomize table, front camera and lighting from each episode seed",
    )
    parser.add_argument(
        "--no-failure-videos", action="store_true",
        help="Skip deterministic video replays of failed episodes",
    )
    parser.add_argument("--video-view", choices=VIDEO_VIEWS, default="combined")
    parser.add_argument("--video-width", type=int, default=640)
    parser.add_argument("--video-height", type=int, default=480)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_tasks:
        for task in available_tasks():
            print(
                f"{task.task_id}\t{task.scene_id}\t"
                f"{task.runtime_scene}\t{task.runtime_task}"
            )
        return
    if args.all_tasks and args.all_training_tasks:
        raise ValueError("Choose only one of --all-tasks/--all-training-tasks")
    if not args.task and not args.all_tasks and not args.all_training_tasks:
        raise ValueError(
            "Select at least one --task, or pass "
            "--all-training-tasks/--all-tasks"
        )
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.maximum_frames <= 0:
        raise ValueError("--maximum-frames must be positive")
    if args.object_clearance <= 0.0:
        raise ValueError("--object-clearance must be positive")
    if not 0.0 <= args.unbounded_rotation_tolerance_deg <= 90.0:
        raise ValueError(
            "--unbounded-rotation-tolerance-deg must be in [0, 90] degrees"
        )
    if not np.isfinite(args.release_loss_weight) or args.release_loss_weight < 0.0:
        raise ValueError("--release-loss-weight must be finite and non-negative")
    tasks = (
        training_tasks()
        if args.all_training_tasks
        else select_tasks(args.task, select_all=args.all_tasks)
    )
    seeds = episode_seeds(args.seed, args.episodes)
    cases = [
        build_case(
            task,
            episode_index,
            seed,
            robot_uid=args.robot,
            maximum_frames=args.maximum_frames,
            object_clearance_m=args.object_clearance,
            randomize_environment=args.randomize_environment,
            unbounded_rotation_tolerance_deg=args.unbounded_rotation_tolerance_deg,
            release_loss_weight=args.release_loss_weight,
        )
        for task in tasks
        for episode_index, seed in enumerate(seeds)
    ]
    output = args.output or (
        PROJECT_ROOT
        / "analysis_results"
        / "unbounded_tolerance"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=True)

    previous_thread_env = {
        key: os.environ.get(key) for key in _NUMERIC_THREAD_ENV
    }
    os.environ.update(_NUMERIC_THREAD_ENV)
    completed: list[tuple[EpisodeCase, CounterfactualTrialResult]] = []
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_cases = {
                pool.submit(run_counterfactual_trial, case.spec): case
                for case in cases
            }
            for completed_count, future in enumerate(
                as_completed(future_cases), start=1,
            ):
                case = future_cases[future]
                result = future.result()
                completed.append((case, result))
                print(
                    f"[{completed_count}/{len(cases)}] "
                    f"{case.task.task_id} epo={case.episode_index} "
                    f"seed={case.spec.seed} success={result.success} "
                    f"reason={result.termination_reason}",
                    flush=True,
                )
    finally:
        for key, value in previous_thread_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    completed.sort(key=lambda item: (
        item[0].task.task_id, item[0].episode_index,
    ))
    records = [episode_record(case, result) for case, result in completed]

    if not args.no_failure_videos:
        failures = [
            (case, result, record)
            for (case, result), record in zip(completed, records, strict=True)
            if not result.success
        ]
        for index, (case, _result, record) in enumerate(failures, start=1):
            reason = _safe_name(str(record["termination_reason"]))
            relative_path = Path("failure_videos") / case.task.task_id / (
                f"epo_{case.episode_index:04d}_seed_{case.spec.seed}_{reason}.mp4"
            )
            video_path = output / relative_path
            print(
                f"[video {index}/{len(failures)}] "
                f"{case.task.task_id} epo={case.episode_index}",
                flush=True,
            )
            replay = run_counterfactual_trial(
                case.spec,
                video_path=video_path,
                video_width=args.video_width,
                video_height=args.video_height,
                video_view=args.video_view,
            )
            record["failure_video"] = (
                relative_path.as_posix() if video_path.is_file() else None
            )
            record["video_replay"] = {
                "success": replay.success,
                "termination_reason": replay.termination_reason,
                "matches_first_pass": (
                    replay.success == bool(record["success"])
                    and replay.termination_reason
                    == record["termination_reason"]
                ),
            }

    success_video_records = select_success_video_records(records)
    task_video_ranks: dict[str, int] = {}
    for index, record in enumerate(success_video_records, start=1):
        case = next(
            episode_case
            for (episode_case, _result), candidate in zip(
                completed, records, strict=True,
            )
            if candidate is record
        )
        score = two_stage_release_score(record)
        record["success_release_score_deg"] = score
        task_video_ranks[case.task.task_id] = (
            task_video_ranks.get(case.task.task_id, 0) + 1
        )
        task_rank = task_video_ranks[case.task.task_id]
        relative_path = Path("success_videos") / case.task.task_id / (
            f"rank_{task_rank:02d}_epo_{case.episode_index:04d}_"
            f"seed_{case.spec.seed}_score_{score:.6f}.mp4"
        )
        video_path = output / relative_path
        print(
            f"[success video {index}/{len(success_video_records)}] "
            f"{case.task.task_id} epo={case.episode_index} score={score:.6f}",
            flush=True,
        )
        replay = run_counterfactual_trial(
            case.spec,
            video_path=video_path,
            video_width=args.video_width,
            video_height=args.video_height,
            video_view=args.video_view,
        )
        record["success_video"] = (
            relative_path.as_posix() if video_path.is_file() else None
        )
        record["success_video_replay"] = {
            "success": replay.success,
            "termination_reason": replay.termination_reason,
            "matches_first_pass": (
                replay.success == bool(record["success"])
                and replay.termination_reason == record["termination_reason"]
            ),
        }

    metadata = {
        "schema_version": "1.0",
        "experiment": "task_mask_unbounded_rotation_tolerance_sqp",
        "created_at": datetime.now().astimezone().isoformat(),
        "robot_uid": args.robot,
        "tasks": [asdict(task) for task in tasks],
        "episodes_per_task": args.episodes,
        "episode_seeds": list(seeds),
        "controller": "sqp_release",
        "release_loss_weight": float(args.release_loss_weight),
        "rotation_policy": {
            "pregrasp": "task-mask axes unbounded",
            "grasp": "Rx/Ry/Rz specific",
            "postgrasp": "task-mask axes unbounded",
            "release": "Rx/Ry/Rz specific",
        },
        "task_stage_rotation_masks": {
            task.task_id: {
                "pregrasp": list(task_rotation_masks(task)[0]),
                "grasp": [0, 0, 0],
                "postgrasp": list(task_rotation_masks(task)[1]),
                "release": [0, 0, 0],
            }
            for task in tasks
        },
        "environment_randomization": bool(args.randomize_environment),
        "maximum_frames": args.maximum_frames,
        "failure_video_view": args.video_view,
        "success_video_selection": {
            "count_per_task": 2,
            "score": "sum(max(abs(release_min_deg), abs(release_max_deg)) per coordinate) over pregrasp and postgrasp",
            "videos": "success_videos/<task>/",
        },
        "release_measurement": {
            "rx_release_deg/ry_release_deg/rz_release_deg": (
                "final signed physical release in the stage"
            ),
            "*_min_release_deg/*_max_release_deg": (
                "signed minimum and maximum physical release observed "
                "throughout the stage"
            ),
        },
    }
    _write_outputs(output, records, metadata)
    summary = summarize(records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
