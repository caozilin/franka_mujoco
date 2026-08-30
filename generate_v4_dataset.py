#!/usr/bin/env python3
"""Regenerate v2 seeds as the deterministic mixed-trajectory v4 dataset."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
for _variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import imageio_ffmpeg

from generate_v3_dataset import (
    EpisodeRecord,
    VIDEO_NAMES,
    _atomic_json,
    _clone_v2,
    _episode_records,
    _file_sha256,
    _label_trajectory_payload,
    _load_tolerance_summary,
    _locked_scene_variant_index,
    _specs_from_summary,
    _task_directories,
    _task_resolution,
    _video_frame_count,
)
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.frame_filter import (
    filter_trajectory_payload,
    filter_video,
    retained_source_indices,
)
from tasktol.data import CollectionConfig
from tasktol.data.collector import _camera_calibration
from tasktol.data.instructions import resolve_episode_instruction
from tasktol.tolerance.annotations import annotate_box_phases


PROVENANCE_FILENAME = "v4_generation.json"
V4_REPLAY_SCHEMA = (
    "v4_current_scene_full_replay_v3_boundary_nominal_env_narrow_range"
)
_PREVIOUS_V4_REPLAY_SCHEMA = "v4_current_scene_full_replay_v2_nominal_targets"
_LEGACY_V4_REPLAY_SCHEMA = "v4_current_scene_full_replay_v1"
NOMINAL_TRAJECTORY = "nominal"
TOLERANCE_TRAJECTORY = "tolerance"
BOUNDARY_TOLERANCE_TRAJECTORY = "boundary_tolerance"
_NOMINAL_ENVIRONMENT_SEED = 0x5634454E  # "V4EN" for source seed -1.


@dataclass(frozen=True)
class V4RenderJob:
    v4_task: str
    source_task: str
    record: EpisodeRecord
    spec: CounterfactualTrialSpec
    trajectory_type: str
    environment_randomized: bool
    retry_seeds: tuple[int, ...]
    width: int
    height: int


def _ranked_subset(
    records: tuple[EpisodeRecord, ...],
    count: int,
    *,
    selection_seed: int,
    person: bytes,
) -> tuple[EpisodeRecord, ...]:
    if not 0 <= count <= len(records):
        raise ValueError("Selected record count is outside the task size")
    ranked = sorted(
        records,
        key=lambda record: hashlib.blake2b(
            (
                f"{selection_seed}\0{record.task_relative}\0"
                f"{record.seed}\0{record.episode_index}"
            ).encode("utf-8"),
            digest_size=16,
            person=person,
        ).digest(),
    )
    return tuple(sorted(ranked[:count], key=lambda item: item.episode_index))


def _nearest_count(size: int, fraction: float) -> int:
    return int(math.floor(size * float(fraction) + 0.5))


def _is_boundary_eligible(task_relative: Path) -> bool:
    parts = task_relative.parts
    return len(parts) == 3 and parts[1].startswith("geometry_")


def _nominal_spec(
    release_spec: CounterfactualTrialSpec,
) -> CounterfactualTrialSpec:
    zeros = ((0, 0, 0), (0, 0, 0))
    limits = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return replace(
        release_spec,
        controller_mode="sqp_specific",
        sqp_stage_rotation_masks=zeros,
        sqp_stage_negative_limits_deg=limits,
        sqp_stage_positive_limits_deg=limits,
        sqp_subtask_stage_rotation_masks=(),
        sqp_subtask_stage_negative_limits_deg=(),
        sqp_subtask_stage_positive_limits_deg=(),
    )


def _retry_seed_schedules(
    records: tuple[EpisodeRecord, ...],
    attempts_per_episode: int,
) -> dict[int, tuple[int, ...]]:
    """Allocate deterministic, task-unique replacement seeds to every slot."""
    used = {record.seed for record in records}
    schedules: dict[int, tuple[int, ...]] = {}
    for record in records:
        seeds = [record.seed]
        salt = 0
        while len(seeds) < attempts_per_episode:
            digest = hashlib.blake2b(
                (
                    f"{record.task_relative}\0{record.episode_index}\0"
                    f"{record.seed}\0{salt}"
                ).encode("utf-8"),
                digest_size=8,
                person=b"tasktol-v4-seed",
            ).digest()
            candidate = int.from_bytes(digest[:4], "big")
            salt += 1
            if candidate in used:
                continue
            used.add(candidate)
            seeds.append(candidate)
        schedules[record.episode_index] = tuple(seeds)
    return schedules


def _spec_for_retry_seed(
    job: V4RenderJob,
    seed: int,
) -> CounterfactualTrialSpec:
    environment_seed = (
        seed
        if job.environment_randomized and seed >= 0
        else _NOMINAL_ENVIRONMENT_SEED
        if job.environment_randomized else -1
    )
    return replace(job.spec, seed=seed, environment_seed=environment_seed)


def _render_episode(job: V4RenderJob) -> dict[str, Any]:
    target_task = Path(job.v4_task)
    source_task = Path(job.source_task)
    target_episode = target_task / job.record.path
    source_trajectory_path = source_task / job.record.path / "trajectory.json"
    temporary_root = Path(tempfile.mkdtemp(
        prefix=f".{target_episode.name}.v4-replay-",
        dir=target_task,
    ))
    filtered = temporary_root / "filtered" / job.record.path
    try:
        payload = json.loads(source_trajectory_path.read_text(encoding="utf-8"))
        retry_trace: list[dict[str, Any]] = []
        result = None
        rendered = None
        accepted_spec = None
        for attempt_index, retry_seed in enumerate(job.retry_seeds):
            candidate_spec = _spec_for_retry_seed(job, retry_seed)
            attempt_rendered = (
                temporary_root / f"attempt_{attempt_index:02d}"
                / job.record.path
            )
            candidate_result = run_counterfactual_trial(
                candidate_spec,
                dataset_video_dir=attempt_rendered,
                dataset_video_frame_count=None,
                dataset_nominal_frames=None,
                video_width=job.width,
                video_height=job.height,
            )
            accepted = bool(
                candidate_result.success and candidate_result.task_success
            )
            retry_trace.append({
                "attempt_index": attempt_index,
                "seed": retry_seed,
                "distance_factor": (
                    candidate_result.domain_randomization
                    .get("reachability_guided_layout", {})
                    .get("sampled_distance_factor")
                    if candidate_spec.workspace_boundary
                    and candidate_result.domain_randomization.get(
                        "reachability_guided_layout",
                    ) is not None
                    else None
                ),
                "success": accepted,
                "termination_reason": candidate_result.termination_reason,
                "error": candidate_result.evaluation.get("error"),
            })
            if accepted:
                result = candidate_result
                rendered = attempt_rendered
                accepted_spec = candidate_spec
                break
        if result is None or rendered is None or accepted_spec is None:
            reasons = ", ".join(
                f"seed={item['seed']},factor={item['distance_factor']}:"
                f"{item['error'] or item['termination_reason']}"
                for item in retry_trace
            )
            raise RuntimeError(
                f"v4 replay failed for seed {job.record.seed} after "
                f"{len(retry_trace)} attempt(s): {reasons}",
            )
        if not result.dataset_trajectory:
            raise RuntimeError(
                f"v4 replay produced no dataset trajectory for seed "
                f"{job.record.seed}",
            )

        full_trajectory = list(result.dataset_trajectory)
        retained = retained_source_indices(full_trajectory)
        retained_set = set(retained)
        removed = [
            index for index in range(len(full_trajectory))
            if index not in retained_set
        ]
        payload["trajectory"] = full_trajectory
        payload["episode"]["frame_count"] = len(full_trajectory)
        payload = filter_trajectory_payload(payload, retained, frequency_hz=10.0)
        frames = payload["trajectory"]
        payload["stage_annotations"] = annotate_box_phases(frames)
        output_frame_count = len(frames)

        filtered.mkdir(parents=True)
        video_hashes: dict[str, str] = {}
        for name in VIDEO_NAMES:
            source_video = rendered / name
            if not source_video.is_file() or source_video.stat().st_size <= 0:
                raise RuntimeError(f"v4 replay did not produce {source_video}")
            source_frames = _video_frame_count(source_video)
            if source_frames != len(full_trajectory):
                raise RuntimeError(
                    f"{name} has {source_frames} frames, expected "
                    f"{len(full_trajectory)} for seed {job.record.seed}",
                )
            filtered_video = filtered / name
            filter_video(
                source_video,
                filtered_video,
                removed,
                frequency_hz=10.0,
                ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
            )
            if _video_frame_count(filtered_video) != output_frame_count:
                raise RuntimeError(
                    f"Filtered {name} does not align with trajectory for "
                    f"seed {job.record.seed}",
                )
            video_hashes[name] = _file_sha256(filtered_video)

        is_tolerance = job.trajectory_type != NOMINAL_TRAJECTORY
        is_boundary = job.trajectory_type == BOUNDARY_TOLERANCE_TRAJECTORY
        instruction_payload = json.loads(
            (source_task / "instructions.json").read_text(encoding="utf-8"),
        )
        instruction_index = int(payload["episode"]["instruction_index"])
        instructions = instruction_payload["instructions"]
        payload["episode"]["instruction"] = resolve_episode_instruction(
            str(instructions[instruction_index % len(instructions)]),
            task_id=accepted_spec.task,
            scene=accepted_spec.scene,
            seed=accepted_spec.seed,
            active_body_names=tuple(
                result.domain_randomization.get("active_scene_bodies", ()),
            ),
            geometry_color=result.domain_randomization.get(
                "active_geometry_color",
            ),
        )
        payload["episode"].update({
            "seed": int(accepted_spec.seed),
            "source_v2_seed": int(job.record.seed),
            "seed_replaced_after_failure": (
                accepted_spec.seed != job.record.seed
            ),
            "result": result.evaluation,
            "domain_randomization": result.domain_randomization,
            "trajectory_type": job.trajectory_type,
            "trajectory_is_tolerance": is_tolerance,
            "trajectory_is_workspace_boundary": is_boundary,
            "action_is_nominal": True,
            "target_pose_is_nominal": True,
            "observation_variant": (
                "sqp_tolerance_release_workspace_boundary"
                if is_boundary else
                "sqp_tolerance_release"
                if is_tolerance else
                "nominal_sqp_specific"
            ),
            "action_variant": "current_scene_preset_nominal",
        })
        _label_trajectory_payload(
            payload,
            TOLERANCE_TRAJECTORY if is_tolerance else NOMINAL_TRAJECTORY,
        )
        # Preserve the three-way v4 label after the shared binary label helper.
        payload["episode"]["trajectory_type"] = job.trajectory_type
        for frame in frames:
            frame["trajectory_type"] = job.trajectory_type
            frame["trajectory_is_workspace_boundary"] = is_boundary
            frame["action_is_nominal"] = True
            frame["target_pose_is_nominal"] = True
        payload["v4_replay"] = {
            "schema": V4_REPLAY_SCHEMA,
            "controller": accepted_spec.controller_mode,
            "spec": asdict(accepted_spec),
            "trajectory_type": job.trajectory_type,
            "environment_randomized": job.environment_randomized,
            "workspace_boundary_environment_randomization": (
                "disabled" if is_boundary else "not_applicable"
            ),
            "frame_sampling": "v2_idle_filter_recomputed_on_current_replay",
            "action_source": "current scene preset task sequence before SQP",
            "nominal_target_pose_source": (
                "current scene preset action integration before SQP"
            ),
            "controller_target_pose_source": "SQP projected control reference",
            "sqp_release_excluded_from_action": True,
            "sqp_release_excluded_from_nominal_target_pose": True,
            "seed_retry_policy": (
                "new deterministic unique seed after failed rollout"
            ),
            "rollout_attempts": retry_trace,
            "workspace_boundary_accepted_factor": (
                result.domain_randomization
                .get("reachability_guided_layout", {})
                .get("sampled_distance_factor")
                if accepted_spec.workspace_boundary else None
            ),
        }
        _atomic_json(filtered / "trajectory.json", payload)
        for name in (*VIDEO_NAMES, "trajectory.json"):
            (filtered / name).replace(target_episode / name)
        return {
            "task": job.record.task_relative,
            "path": job.record.path,
            "episode_index": job.record.episode_index,
            "source_v2_seed": job.record.seed,
            "seed": accepted_spec.seed,
            "seed_replaced_after_failure": (
                accepted_spec.seed != job.record.seed
            ),
            "frames": output_frame_count,
            "trajectory_type": job.trajectory_type,
            "environment_randomized": job.environment_randomized,
            "workspace_boundary": is_boundary,
            "workspace_boundary_factor": (
                result.domain_randomization
                .get("reachability_guided_layout", {})
                .get("sampled_distance_factor")
                if is_boundary else None
            ),
            "attempt_count": len(retry_trace),
            "video_sha256": video_hashes,
            "trajectory_sha256": _file_sha256(
                target_episode / "trajectory.json",
            ),
        }
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def _update_task_manifest(
    source_task: Path,
    output_task: Path,
    jobs: tuple[V4RenderJob, ...],
    completed: tuple[dict[str, Any], ...],
) -> None:
    manifest = json.loads((source_task / "manifest.json").read_text(encoding="utf-8"))
    by_index = {job.record.episode_index: job for job in jobs}
    completed_by_index = {
        int(item["episode_index"]): item for item in completed
    }
    for entry in manifest.get("episodes", []):
        episode_index = int(entry["episode_index"])
        job = by_index[episode_index]
        result = completed_by_index[episode_index]
        trajectory_path = output_task / str(entry["path"]) / "trajectory.json"
        payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
        entry.update({
            "source_v2_seed": job.record.seed,
            "seed": int(result["seed"]),
            "seed_replaced_after_failure": bool(
                result["seed_replaced_after_failure"]
            ),
            "attempt_count": int(result["attempt_count"]),
            "frames": len(payload["trajectory"]),
            "instruction": payload["episode"]["instruction"],
            "trajectory_type": job.trajectory_type,
            "trajectory_is_tolerance": (
                job.trajectory_type != NOMINAL_TRAJECTORY
            ),
            "trajectory_is_workspace_boundary": (
                job.trajectory_type == BOUNDARY_TOLERANCE_TRAJECTORY
            ),
            "environment_randomized": job.environment_randomized,
            "action_is_nominal": True,
            "target_pose_is_nominal": True,
            "observation_variant": payload["episode"]["observation_variant"],
            "action_variant": "current_scene_preset_nominal",
        })
    counts = {
        kind: sum(job.trajectory_type == kind for job in jobs)
        for kind in (
            NOMINAL_TRAJECTORY,
            TOLERANCE_TRAJECTORY,
            BOUNDARY_TOLERANCE_TRAJECTORY,
        )
    }
    manifest["v4_observation_mixture"] = {
        "source_seed_and_count_dataset": "v2",
        "selection_scope": "exact_nearest_count_per_task",
        "trajectory_counts": counts,
        "environment_randomized_episodes": sum(
            job.environment_randomized for job in jobs
        ),
        "workspace_boundary_environment_randomization": "disabled",
        "actions": "current-scene preset sequence before SQP; release excluded",
        "nominal_target_pose": (
            "current-scene preset action integration before SQP; release excluded"
        ),
    }
    _atomic_json(output_task / "manifest.json", manifest)


def _update_task_metadata(
    source_task: Path,
    output_task: Path,
    row: dict[str, str],
    *,
    environment_fraction: float,
    tolerance_summary_name: str,
) -> None:
    metadata = json.loads(
        (source_task / "task_metadata.json").read_text(encoding="utf-8"),
    )

    def profile(stage: str) -> list[float]:
        return [
            math.radians(float(row[f"{stage}_r{axis}_{side}"]))
            for axis in "xyz"
            for side in ("neg", "pos")
        ]

    annotation = metadata.setdefault("annotation", {})
    profiles = annotation.setdefault("rotation_tolerance_profiles_rad", {})
    profiles.update({
        "pregrasp": profile("pre"),
        "postgrasp": profile("post"),
        "grasp": [0.0] * 6,
        "release": [0.0] * 6,
    })
    annotation["v4_tolerance_source"] = (
        f"{tolerance_summary_name}:task_level_final_bounds"
    )
    metadata["v4_generation"] = {
        "all_episodes_replayed_with_current_code": True,
        "actions_are_nominal": True,
        "target_poses_are_nominal": True,
        "environment_randomization_fraction": environment_fraction,
        "workspace_boundary_environment_randomization": "disabled",
    }
    instructions = json.loads(
        (source_task / "instructions.json").read_text(encoding="utf-8"),
    )
    width, height = map(
        int, metadata["video"]["source_render_resolution"],
    )
    metadata["camera_calibration"] = _camera_calibration(CollectionConfig(
        robot_uid=str(metadata["robot"]["uid"]),
        scene=str(metadata["scene"]),
        task=str(instructions["task_id"]),
        output_dir=output_task,
        width=width,
        height=height,
    ))
    _atomic_json(output_task / "task_metadata.json", metadata)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/v2"))
    parser.add_argument(
        "--tolerance-summary",
        type=Path,
        default=Path("datasets/v1_tolerance_summary_v2.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/v4"))
    parser.add_argument("--tolerance-fraction", type=float, default=0.20)
    parser.add_argument(
        "--boundary-tolerance-fraction",
        type=float,
        default=0.10,
        help="total per-task fraction; selected as a subset of tolerance episodes",
    )
    parser.add_argument("--environment-randomization-fraction", type=float, default=0.50)
    parser.add_argument("--workspace-boundary-distance-min", type=float, default=0.95)
    parser.add_argument("--workspace-boundary-distance-max", type=float, default=1.1)
    parser.add_argument("--reachability-map-dir", type=Path, default=None)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument(
        "--max-attempts-per-episode",
        type=int,
        default=10,
        help="initial v2 seed plus deterministic replacement seeds after failures",
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--copy-mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    source = args.source.resolve()
    summary_path = args.tolerance_summary.resolve()
    output = args.output.resolve()
    fractions = (
        args.tolerance_fraction,
        args.boundary_tolerance_fraction,
        args.environment_randomization_fraction,
    )
    if any(not 0.0 <= value <= 1.0 for value in fractions):
        raise SystemExit("All mixture fractions must be in [0, 1]")
    if args.boundary_tolerance_fraction > args.tolerance_fraction:
        raise SystemExit("Boundary tolerance must be a subset of tolerance")
    if not (
        0.0 <= args.workspace_boundary_distance_min
        <= args.workspace_boundary_distance_max <= 2.0
    ):
        raise SystemExit("Workspace-boundary factors must satisfy 0 <= min <= max <= 2")
    if (
        args.selection_seed < 0
        or args.workers <= 0
        or args.max_attempts_per_episode <= 0
    ):
        raise SystemExit(
            "Selection seed must be non-negative; workers and attempts must be positive",
        )
    if args.resume and args.overwrite:
        raise SystemExit("Choose only one of --resume and --overwrite")
    if not source.is_dir() or not summary_path.is_file():
        raise SystemExit("Source v2 and tolerance summary must exist")
    if output == source or source in output.parents:
        raise SystemExit("Output must not equal or be nested inside source")

    task_dirs = _task_directories(source)
    summary = _load_tolerance_summary(summary_path)
    plans: list[tuple[Path, tuple[V4RenderJob, ...], dict[str, str]]] = []
    all_jobs: list[V4RenderJob] = []
    boundary_task_count = 0
    for task in task_dirs:
        relative = task.relative_to(source)
        records = _episode_records(task, source)
        row = summary.get(tuple(relative.parts))
        if row is None:
            raise ValueError(f"No tolerance-summary row for {relative}")
        release_specs = _specs_from_summary(
            row,
            records,
            scene_variant_index=_locked_scene_variant_index(task),
        )
        tolerance = _ranked_subset(
            records,
            _nearest_count(len(records), args.tolerance_fraction),
            selection_seed=args.selection_seed,
            person=b"tasktol-v4-tol",
        )
        tolerance_seeds = {record.seed for record in tolerance}
        eligible = _is_boundary_eligible(relative)
        if eligible:
            boundary_task_count += 1
        boundary = (
            _ranked_subset(
                tolerance,
                _nearest_count(len(records), args.boundary_tolerance_fraction),
                selection_seed=args.selection_seed,
                person=b"tasktol-v4-bnd",
            )
            if eligible else ()
        )
        boundary_seeds = {record.seed for record in boundary}
        environment = _ranked_subset(
            records,
            _nearest_count(len(records), args.environment_randomization_fraction),
            selection_seed=args.selection_seed,
            person=b"tasktol-v4-env",
        )
        environment_seeds = {record.seed for record in environment}
        retry_schedules = _retry_seed_schedules(
            records, args.max_attempts_per_episode,
        )
        width, height = _task_resolution(task)
        task_jobs: list[V4RenderJob] = []
        for record in records:
            is_tolerance = record.seed in tolerance_seeds
            is_boundary = record.seed in boundary_seeds
            # Boundary samples isolate workspace distance from appearance and
            # table/camera/light variation. Their scene is always nominal.
            is_environment = (
                record.seed in environment_seeds and not is_boundary
            )
            release = release_specs[record.seed]
            spec = release if is_tolerance else _nominal_spec(release)
            spec = replace(
                spec,
                environment_seed=(
                    record.seed
                    if is_environment and record.seed >= 0
                    else _NOMINAL_ENVIRONMENT_SEED
                    if is_environment else -1
                ),
                environment_randomization_probability=(
                    0.0
                    if is_boundary else args.environment_randomization_fraction
                ),
                workspace_boundary=is_boundary,
                workspace_boundary_distance_min=(
                    args.workspace_boundary_distance_min
                ),
                workspace_boundary_distance_max=(
                    args.workspace_boundary_distance_max
                ),
                workspace_boundary_map_directory=(
                    None
                    if args.reachability_map_dir is None
                    else str(args.reachability_map_dir.resolve())
                ),
            )
            trajectory_type = (
                BOUNDARY_TOLERANCE_TRAJECTORY
                if is_boundary else
                TOLERANCE_TRAJECTORY
                if is_tolerance else
                NOMINAL_TRAJECTORY
            )
            job = V4RenderJob(
                str(output / relative),
                str(task),
                record,
                spec,
                trajectory_type,
                is_environment,
                retry_schedules[record.episode_index],
                width,
                height,
            )
            task_jobs.append(job)
            all_jobs.append(job)
        plans.append((task, tuple(task_jobs), row))
    if boundary_task_count != 33:
        raise ValueError(
            f"Expected 33 robot/geometry boundary tasks, found {boundary_task_count}",
        )

    counts = {
        kind: sum(job.trajectory_type == kind for job in all_jobs)
        for kind in (
            NOMINAL_TRAJECTORY,
            TOLERANCE_TRAJECTORY,
            BOUNDARY_TOLERANCE_TRAJECTORY,
        )
    }
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "dry_run" if args.dry_run else "in_progress",
        "source_v2": str(source),
        "output_v4": str(output),
        "tolerance_summary": str(summary_path),
        "selection_seed": args.selection_seed,
        "tolerance_fraction": args.tolerance_fraction,
        "boundary_tolerance_fraction": args.boundary_tolerance_fraction,
        "environment_randomization_fraction": args.environment_randomization_fraction,
        "workspace_boundary_distance_range": [
            args.workspace_boundary_distance_min,
            args.workspace_boundary_distance_max,
        ],
        "reachability_map_dir": (
            None
            if args.reachability_map_dir is None
            else str(args.reachability_map_dir.resolve())
        ),
        "selection_scope": "exact_nearest_count_per_task",
        "max_attempts_per_episode": args.max_attempts_per_episode,
        "failure_policy": (
            "keep episode slot and trajectory class; replace failed rollout "
            "with a deterministic task-unique seed"
        ),
        "all_episodes_replayed_with_current_code": True,
        "task_count": len(plans),
        "boundary_eligible_task_count": boundary_task_count,
        "episode_count": len(all_jobs),
        "trajectory_counts": counts,
        "environment_randomized_episode_count": sum(
            job.environment_randomized for job in all_jobs
        ),
        "effective_environment_randomization_fraction": (
            sum(job.environment_randomized for job in all_jobs) / len(all_jobs)
        ),
        "workspace_boundary_environment_randomization": "disabled",
        "actions": "current-scene preset sequence before SQP; release excluded",
        "nominal_target_pose": (
            "current-scene preset action integration before SQP; release excluded"
        ),
        "completed": [],
    }
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if output.exists():
        if args.overwrite:
            shutil.rmtree(output)
        elif not args.resume:
            raise SystemExit(f"Output exists: {output}; use --resume or --overwrite")
    if not output.exists():
        _clone_v2(source, output, args.copy_mode)
        _atomic_json(output / PROVENANCE_FILENAME, report)

    state_path = output / PROVENANCE_FILENAME
    if args.resume:
        if not state_path.is_file():
            raise SystemExit(f"Cannot resume without {state_path}")
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        boundary_range_migration = (
            previous.get("workspace_boundary_distance_range") == [0.9, 2.0]
            and report.get("workspace_boundary_distance_range") == [0.95, 1.1]
        )
        for key in (
            "source_v2", "tolerance_summary", "selection_seed",
            "tolerance_fraction", "boundary_tolerance_fraction",
            "environment_randomization_fraction",
            "workspace_boundary_distance_range",
            "reachability_map_dir",
            "max_attempts_per_episode",
        ):
            previous_value = previous.get(
                key,
                report.get(key) if key == "max_attempts_per_episode" else None,
            )
            if previous_value != report.get(key) and not (
                key == "workspace_boundary_distance_range"
                and boundary_range_migration
            ):
                raise SystemExit(f"Resume configuration mismatch for {key}")
        for item in previous.get("completed", ()):
            trajectory_path = (
                output / str(item["task"]) / str(item["path"])
                / "trajectory.json"
            )
            try:
                payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
                replay_schema = payload.get("v4_replay", {}).get("schema")
                trajectory_type = payload.get("episode", {}).get(
                    "trajectory_type",
                )
                legacy_nominal = (
                    replay_schema == _LEGACY_V4_REPLAY_SCHEMA
                    and trajectory_type == NOMINAL_TRAJECTORY
                )
                previous_non_boundary = (
                    replay_schema == _PREVIOUS_V4_REPLAY_SCHEMA
                    and trajectory_type != BOUNDARY_TOLERANCE_TRAJECTORY
                )
                valid = (
                    replay_schema == V4_REPLAY_SCHEMA
                    or previous_non_boundary
                    or legacy_nominal
                )
                if previous_non_boundary or legacy_nominal:
                    # Non-boundary v2 episodes are unchanged by the new
                    # boundary-only policy. Upgrade only their metadata so
                    # resume replays exactly the 220 boundary episodes.
                    payload["episode"]["target_pose_is_nominal"] = True
                    for frame in payload.get("trajectory", ()):
                        frame["target_pose_is_nominal"] = True
                    payload["v4_replay"].update({
                        "schema": V4_REPLAY_SCHEMA,
                        "nominal_target_pose_source": (
                            "current scene preset action integration before SQP"
                        ),
                        "controller_target_pose_source": (
                            "SQP projected control reference"
                        ),
                        "sqp_release_excluded_from_nominal_target_pose": True,
                        "workspace_boundary_environment_randomization": (
                            "not_applicable"
                        ),
                    })
                    _atomic_json(trajectory_path, payload)
            except (OSError, ValueError, TypeError):
                valid = False
            if valid:
                normalized = dict(item)
                normalized.setdefault(
                    "source_v2_seed", int(normalized["seed"]),
                )
                normalized.setdefault("seed_replaced_after_failure", False)
                normalized.setdefault("attempt_count", 1)
                normalized["trajectory_sha256"] = _file_sha256(
                    trajectory_path,
                )
                report["completed"].append(normalized)

    completed_keys = {
        (
            str(item["task"]),
            int(item.get("source_v2_seed", item["seed"])),
        )
        for item in report["completed"]
    }
    pending = [
        job for job in all_jobs
        if (job.record.task_relative, job.record.seed) not in completed_keys
    ]
    context = multiprocessing.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=min(args.workers, len(pending) or 1),
        mp_context=context,
    )
    futures = {}
    try:
        futures = {executor.submit(_render_episode, job): job for job in pending}
        for completed_count, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                item = future.result()
            except Exception as error:
                raise RuntimeError(
                    f"v4 replay failed for {job.record.task_relative}/"
                    f"{job.record.path} (seed {job.record.seed})",
                ) from error
            report["completed"].append(item)
            _atomic_json(state_path, report)
            print(
                f"Rendered {completed_count}/{len(pending)} pending; "
                f"total {len(report['completed'])}/{len(all_jobs)}",
                flush=True,
            )
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    for source_task, task_jobs, row in plans:
        relative = source_task.relative_to(source)
        output_task = output / relative
        task_completed = tuple(
            item for item in report["completed"]
            if str(item["task"]) == str(relative)
        )
        _update_task_manifest(
            source_task, output_task, task_jobs, task_completed,
        )
        _update_task_metadata(
            source_task,
            output_task,
            row,
            environment_fraction=args.environment_randomization_fraction,
            tolerance_summary_name=summary_path.name,
        )
    report["status"] = "complete"
    report["completed_episode_count"] = len(report["completed"])
    _atomic_json(state_path, report)
    print(json.dumps({
        "status": report["status"],
        "task_count": report["task_count"],
        "episode_count": report["episode_count"],
        "trajectory_counts": report["trajectory_counts"],
        "environment_randomized_episode_count": (
            report["environment_randomized_episode_count"]
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
