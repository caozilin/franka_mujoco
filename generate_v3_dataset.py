"""Build a mixed-observation v3 dataset from filtered v2 trajectories.

Exactly a configurable fraction of successful seeds in every task are replayed
with the final SQP tolerance-release spec stored by the counterfactual
annotation. Their RGB videos, observed trajectory state and preset action
records are regenerated. SQP release affects controller realization only and
is never written into the action. The other episodes are copied unchanged.

Because v2 removed idle frames from v1, released rollouts are rendered at the
original v1 timing and sampled at the exact v1->v2 retained-frame indices.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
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

from tasktol.data.frame_filter import (
    filter_trajectory_payload,
    filter_video,
    retained_source_indices,
)
from tasktol.data.tolerance_labels import DATASET_SCHEMA_VERSION, tolerance_label_metadata
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)


VIDEO_NAMES = ("main_rgb.mp4", "wrist_rgb.mp4")
PROVENANCE_FILENAME = "v3_generation.json"
FRAME_SAMPLING_MODE = "recomputed_v2_idle_filter_on_sqp_replay"
NOMINAL_TRAJECTORY = "nominal"
TOLERANCE_TRAJECTORY = "tolerance"
TRAJECTORY_TYPES = (NOMINAL_TRAJECTORY, TOLERANCE_TRAJECTORY)


@dataclass(frozen=True)
class EpisodeRecord:
    task_relative: str
    path: str
    episode_index: int
    seed: int
    frames: int


@dataclass(frozen=True)
class RenderJob:
    v1_trajectory: str
    v3_task: str
    record: EpisodeRecord
    spec: CounterfactualTrialSpec
    width: int
    height: int


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _trajectory_actions(path: Path) -> list[list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [list(frame["action"]) for frame in payload["trajectory"]]


def _label_trajectory_payload(
    payload: dict[str, Any],
    trajectory_type: str,
) -> dict[str, Any]:
    if trajectory_type not in TRAJECTORY_TYPES:
        raise ValueError(f"Unknown trajectory type: {trajectory_type!r}")
    episode = payload.get("episode")
    trajectory = payload.get("trajectory")
    if not isinstance(episode, dict) or not isinstance(trajectory, list):
        raise ValueError("Trajectory payload must contain episode and trajectory")
    is_tolerance = trajectory_type == TOLERANCE_TRAJECTORY
    episode["trajectory_type"] = trajectory_type
    episode["trajectory_is_tolerance"] = is_tolerance
    episode["action_is_nominal"] = True
    payload["schema_version"] = DATASET_SCHEMA_VERSION
    payload.pop("stage_annotations", None)
    for frame in trajectory:
        if not isinstance(frame, dict):
            raise ValueError("Every trajectory frame must be an object")
        frame["trajectory_type"] = trajectory_type
        frame["trajectory_is_tolerance"] = is_tolerance
        frame.pop("stage_annotation_id", None)
    return payload


def _replace_with_nominal_actions(
    output_frames: list[dict[str, Any]],
    nominal_frames: tuple[dict[str, Any], ...],
    source_indices: tuple[int, ...],
) -> int:
    if len(output_frames) != len(source_indices):
        raise ValueError("Output frames and retained source indices must align")
    mismatch_count = 0
    for output_frame, source_index in zip(output_frames, source_indices, strict=True):
        nominal_action = list(nominal_frames[source_index]["action"])
        mismatch_count += output_frame.get("action") != nominal_action
        output_frame["action"] = nominal_action
    return mismatch_count


def _task_directories(root: Path) -> tuple[Path, ...]:
    return tuple(sorted(
        path.parent
        for path in root.glob("*/*/*/manifest.json")
        if (path.parent / "task_metadata.json").is_file()
    ))


def _episode_records(task: Path, root: Path) -> tuple[EpisodeRecord, ...]:
    manifest = json.loads((task / "manifest.json").read_text(encoding="utf-8"))
    records: list[EpisodeRecord] = []
    for fallback_index, entry in enumerate(manifest.get("episodes", ())):
        if not isinstance(entry, dict):
            continue
        seed = int(entry["seed"])
        episode_index = int(entry.get("episode_index", fallback_index))
        episode_path = str(entry.get(
            "path", f"episode_{episode_index:04d}_seed_{seed}",
        ))
        trajectory_path = task / episode_path / "trajectory.json"
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"Missing v2 trajectory: {trajectory_path}")
        frames = int(entry.get("frames", 0))
        if frames <= 0:
            frames = len(json.loads(
                trajectory_path.read_text(encoding="utf-8"),
            )["trajectory"])
        records.append(EpisodeRecord(
            str(task.relative_to(root)), episode_path,
            episode_index, seed, frames,
        ))
    records.sort(key=lambda item: item.episode_index)
    return tuple(records)


def _selected_records(
    records: tuple[EpisodeRecord, ...],
    fraction: float,
    selection_seed: int,
) -> tuple[EpisodeRecord, ...]:
    selected_count = int(math.floor(len(records) * fraction + 0.5))
    ranked = sorted(
        records,
        key=lambda record: hashlib.blake2b(
            (
                f"{selection_seed}\0{record.task_relative}\0"
                f"{record.seed}\0{record.episode_index}"
            ).encode("utf-8"),
            digest_size=16,
            person=b"tasktol-v3-mix",
        ).digest(),
    )
    return tuple(sorted(
        ranked[:selected_count], key=lambda item: item.episode_index,
    ))


def _load_tolerance_summary(
    path: Path,
) -> dict[tuple[str, str, str], dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        key = (
            row["robot_uid"], row["training_scene_id"],
            row["training_task_id"],
        )
        if key in result:
            raise ValueError(f"Duplicate tolerance-summary row {key}: {path}")
        result[key] = row
    if not result:
        raise ValueError(f"Tolerance summary is empty: {path}")
    return result


def _specs_from_summary(
    row: dict[str, str],
    records: tuple[EpisodeRecord, ...],
    *,
    scene_variant_index: int | None = None,
) -> dict[int, CounterfactualTrialSpec]:
    def stage_limits(stage: str, side: str) -> tuple[float, float, float]:
        return tuple(
            float(row[f"{stage}_r{axis}_{side}"])
            for axis in "xyz"
        )  # type: ignore[return-value]

    negative = (stage_limits("pre", "neg"), stage_limits("post", "neg"))
    positive = (stage_limits("pre", "pos"), stage_limits("post", "pos"))
    masks = tuple(
        tuple(int(negative[s][a] > 0.0 or positive[s][a] > 0.0)
              for a in range(3))
        for s in range(2)
    )
    return {
        record.seed: CounterfactualTrialSpec(
            scene=row["scene"],
            task=row["task"],
            robot_uid=row["robot_uid"],
            seed=record.seed,
            scene_variant_index=scene_variant_index,
            stage="pregrasp",
            axis="x",
            direction=1,
            angle_deg=0,
            controller_mode="sqp_release",
            sqp_stage_rotation_masks=masks,  # type: ignore[arg-type]
            sqp_stage_negative_limits_deg=negative,
            sqp_stage_positive_limits_deg=positive,
        )
        for record in records
    }


def _aligned_source_indices(
    v1_trajectory: Path,
    v2_trajectory: Path,
) -> tuple[int, ...]:
    v1 = json.loads(v1_trajectory.read_text(encoding="utf-8"))
    v2 = json.loads(v2_trajectory.read_text(encoding="utf-8"))
    v1_frames = v1.get("trajectory")
    v2_frames = v2.get("trajectory")
    if not isinstance(v1_frames, list) or not isinstance(v2_frames, list):
        raise ValueError("Both v1 and v2 trajectories must contain frame arrays")
    indices = tuple(retained_source_indices(v1_frames))
    if len(indices) != len(v2_frames):
        raise ValueError(
            f"v1->v2 retained-frame count mismatch: {v1_trajectory} has "
            f"{len(indices)}, {v2_trajectory} has {len(v2_frames)}",
        )
    for output_index, source_index in enumerate(indices):
        source = v1_frames[source_index]
        target = v2_frames[output_index]
        if source.get("action") != target.get("action"):
            raise ValueError(
                f"Nominal action mismatch at v2 frame {output_index}, "
                f"v1 frame {source_index}: {v2_trajectory}",
            )
        if source.get("phase") != target.get("phase"):
            raise ValueError(
                f"Phase mismatch at v2 frame {output_index}: {v2_trajectory}",
            )
    return indices


def _copy_function(mode: str):
    if mode == "copy":
        return shutil.copy2

    def hardlink(source: str, destination: str) -> str:
        os.link(source, destination)
        return destination

    return hardlink


def _clone_v2(source: Path, output: Path, mode: str) -> None:
    shutil.copytree(
        source, output,
        copy_function=_copy_function(mode),
        symlinks=True,
    )


def _video_frame_count(path: Path) -> int:
    frames, _seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    return int(frames)


def _render_episode(job: RenderJob) -> dict[str, Any]:
    v3_task = Path(job.v3_task)
    target_episode = v3_task / job.record.path
    temporary_root = Path(tempfile.mkdtemp(
        prefix=f".{target_episode.name}.sqp-release-",
        dir=v3_task,
    ))
    rendered = temporary_root / job.record.path
    try:
        trajectory_path = target_episode / "trajectory.json"
        trajectory_payload = json.loads(
            trajectory_path.read_text(encoding="utf-8"),
        )
        v2_frames = tuple(trajectory_payload["trajectory"])
        v1_payload = json.loads(
            Path(job.v1_trajectory).read_text(encoding="utf-8"),
        )
        preset_template_frames = tuple(v1_payload["trajectory"])
        result = run_counterfactual_trial(
            job.spec,
            dataset_video_dir=rendered,
            dataset_video_frame_count=len(preset_template_frames),
            dataset_nominal_frames=preset_template_frames,
            video_width=job.width,
            video_height=job.height,
        )
        if not result.success or not result.task_success:
            raise RuntimeError(
                f"SQP release replay failed for seed {job.record.seed}: "
                f"{result.termination_reason}",
            )
        if not result.dataset_trajectory:
            raise RuntimeError(
                f"Released replay produced no dataset states for seed "
                f"{job.record.seed}",
            )
        full_trajectory = list(result.dataset_trajectory)
        retained = retained_source_indices(full_trajectory)
        retained_set = set(retained)
        removed = [
            index for index in range(len(full_trajectory))
            if index not in retained_set
        ]
        trajectory_payload["trajectory"] = full_trajectory
        trajectory_payload["episode"]["frame_count"] = len(full_trajectory)
        trajectory_payload = filter_trajectory_payload(
            trajectory_payload, retained, frequency_hz=10.0,
        )
        output_frames = trajectory_payload["trajectory"]
        output_frame_count = len(output_frames)
        controller_action_mismatch_count = _replace_with_nominal_actions(
            output_frames,
            preset_template_frames,
            tuple(retained),
        )

        filtered_video_dir = temporary_root / "filtered" / job.record.path
        filtered_video_dir.mkdir(parents=True)
        video_hashes: dict[str, str] = {}
        for name in VIDEO_NAMES:
            path = rendered / name
            if not path.is_file() or path.stat().st_size <= 0:
                raise RuntimeError(f"Released replay did not produce {path}")
            frames = _video_frame_count(path)
            if frames != len(full_trajectory):
                raise RuntimeError(
                    f"Released {name} has {frames} frames, expected "
                    f"{len(full_trajectory)} before filtering for seed "
                    f"{job.record.seed}",
                )
            filtered_path = filtered_video_dir / name
            filter_video(
                path, filtered_path, removed,
                frequency_hz=10.0,
                ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
            )
            filtered_frames = _video_frame_count(filtered_path)
            if filtered_frames != output_frame_count:
                raise RuntimeError(
                    f"Filtered {name} has {filtered_frames} frames, expected "
                    f"{output_frame_count} for seed {job.record.seed}",
                )
            video_hashes[name] = _file_sha256(filtered_path)

        trajectory_payload["episode"]["result"] = result.evaluation
        trajectory_payload["episode"]["observation_variant"] = (
            "sqp_tolerance_release"
        )
        trajectory_payload["episode"]["action_variant"] = "preset_nominal_replay"
        _label_trajectory_payload(trajectory_payload, TOLERANCE_TRAJECTORY)
        trajectory_payload["counterfactual_replay"] = {
            "controller": "sqp_release",
            "spec": asdict(job.spec),
            "frame_sampling": FRAME_SAMPLING_MODE,
            "action_source": "preset_task_sequence_before_sqp",
            "sqp_release_excluded_from_action": True,
            "controller_action_mismatch_count_before_nominal_overwrite": (
                controller_action_mismatch_count
            ),
            "nominal_action_mismatch_count_after_overwrite": 0,
        }
        _atomic_json(filtered_video_dir / "trajectory.json", trajectory_payload)
        for name in (*VIDEO_NAMES, "trajectory.json"):
            (filtered_video_dir / name).replace(target_episode / name)
        return {
            "task": job.record.task_relative,
            "path": job.record.path,
            "episode_index": job.record.episode_index,
            "seed": job.record.seed,
            "frames": output_frame_count,
            "v2_frames": job.record.frames,
            "controller_mode": job.spec.controller_mode,
            "video_sha256": video_hashes,
            "trajectory_sha256": _file_sha256(
                target_episode / "trajectory.json",
            ),
            "controller_action_mismatch_count_before_nominal_overwrite": (
                controller_action_mismatch_count
            ),
            "nominal_action_mismatch_count_after_overwrite": 0,
        }
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def _task_resolution(task: Path) -> tuple[int, int]:
    metadata = json.loads(
        (task / "task_metadata.json").read_text(encoding="utf-8"),
    )
    resolution = metadata.get("video", {}).get(
        "source_render_resolution", (640, 480),
    )
    width, height = map(int, resolution)
    return width, height


def _locked_scene_variant_index(task: Path) -> int | None:
    metadata = json.loads(
        (task / "task_metadata.json").read_text(encoding="utf-8"),
    )
    indices = metadata.get("collection", {}).get(
        "allowed_scene_variant_indices"
    )
    if indices is None:
        return None
    if not isinstance(indices, list) or any(
        type(index) is not int or index < 0 for index in indices
    ):
        raise ValueError(
            f"{task}: collection.allowed_scene_variant_indices must be "
            "a list of non-negative integers or null"
        )
    return indices[0] if len(indices) == 1 else None


def _update_task_manifest(
    v2_task: Path,
    v3_task: Path,
    selected: tuple[EpisodeRecord, ...],
    *,
    fraction: float,
    selection_seed: int,
    annotation_spec_source: str,
) -> None:
    manifest = json.loads(
        (v2_task / "manifest.json").read_text(encoding="utf-8"),
    )
    selected_seeds = {record.seed for record in selected}
    entries = manifest.get("episodes", [])
    for entry in entries:
        is_selected = int(entry["seed"]) in selected_seeds
        trajectory_type = (
            TOLERANCE_TRAJECTORY if is_selected else NOMINAL_TRAJECTORY
        )
        trajectory_path = v3_task / str(entry["path"]) / "trajectory.json"
        trajectory = _label_trajectory_payload(
            json.loads(trajectory_path.read_text(encoding="utf-8")),
            trajectory_type,
        )
        _atomic_json(trajectory_path, trajectory)
        entry["trajectory_type"] = trajectory_type
        entry["trajectory_is_tolerance"] = is_selected
        entry["action_is_nominal"] = True
        entry["observation_variant"] = (
            "sqp_tolerance_release"
            if is_selected
            else "nominal"
        )
        entry["action_variant"] = (
            "preset_nominal_replay"
            if is_selected
            else "v2_nominal"
        )
        if is_selected:
            entry["tolerance_spec_source"] = annotation_spec_source
            entry["frames"] = len(trajectory["trajectory"])
    manifest["v3_observation_mixture"] = {
        "source_dataset": "v2",
        "selection_fraction": fraction,
        "selection_seed": selection_seed,
        "selection_scope": "exact_nearest_count_per_task",
        "released_episodes": len(selected),
        "nominal_episodes": len(entries) - len(selected),
        "released_seeds": [record.seed for record in selected],
        "released_observation_controller": "final_summary_sqp_release",
        "tolerance_spec_source": annotation_spec_source,
        "actions": "preset task sequence before SQP; release excluded",
        "trajectory_type_field": "trajectory_type: nominal|tolerance",
        "trajectory_binary_field": "trajectory_is_tolerance: false|true",
    }
    manifest["schema_version"] = DATASET_SCHEMA_VERSION
    _atomic_json(v3_task / "manifest.json", manifest)


def _update_task_metadata(
    v2_task: Path,
    v3_task: Path,
    row: dict[str, str],
    *,
    tolerance_summary_name: str,
) -> None:
    metadata = json.loads(
        (v2_task / "task_metadata.json").read_text(encoding="utf-8"),
    )

    # CSV bounds configure replay only. Supervision is attached separately.
    metadata["schema_version"] = DATASET_SCHEMA_VERSION
    metadata.pop("annotation", None)
    for key in tuple(metadata.get("rotation_representation", {})):
        if key.startswith("fixed_tolerance_frame"):
            del metadata["rotation_representation"][key]
    metadata["tolerance_labels"] = tolerance_label_metadata()
    _atomic_json(v3_task / "task_metadata.json", metadata)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/v2"))
    parser.add_argument(
        "--unfiltered-source", type=Path, default=Path("datasets/v1"),
        help="v1 dataset used to recover exact retained-frame indices",
    )
    parser.add_argument(
        "--tolerance-summary", type=Path,
        default=Path("datasets/v1_tolerance_summary_v2.csv"),
        help="final task-level bounds merged from repeated annotations",
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/v3"))
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument(
        "--workers", type=int, default=min(4, os.cpu_count() or 1),
    )
    parser.add_argument(
        "--copy-mode", choices=("hardlink", "copy"), default="hardlink",
        help="hardlink is fast and space-efficient; selected videos are replaced",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    source = args.source.resolve()
    unfiltered = args.unfiltered_source.resolve()
    tolerance_summary_path = args.tolerance_summary.resolve()
    output = args.output.resolve()
    if not 0.0 <= args.fraction <= 1.0:
        raise SystemExit("--fraction must be in [0, 1]")
    if args.selection_seed < 0:
        raise SystemExit("--selection-seed must be non-negative")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.resume and args.overwrite:
        raise SystemExit("Choose only one of --resume and --overwrite")
    if not source.is_dir() or not unfiltered.is_dir():
        raise SystemExit("Both --source and --unfiltered-source must exist")
    if not tolerance_summary_path.is_file():
        raise SystemExit(
            f"--tolerance-summary does not exist: {tolerance_summary_path}",
        )
    if output == source or source in output.parents:
        raise SystemExit("Output must not equal or be nested inside source")

    task_dirs = _task_directories(source)
    if not task_dirs:
        raise SystemExit(f"No annotated v2 task datasets found below {source}")
    tolerance_summary = _load_tolerance_summary(tolerance_summary_path)

    plans: list[
        tuple[
            Path,
            tuple[EpisodeRecord, ...],
            tuple[EpisodeRecord, ...],
            str,
        ]
    ] = []
    jobs: list[RenderJob] = []
    for task in task_dirs:
        records = _episode_records(task, source)
        selected = _selected_records(records, args.fraction, args.selection_seed)
        relative = task.relative_to(source)
        summary_key = tuple(relative.parts)
        if len(summary_key) != 3 or summary_key not in tolerance_summary:
            raise ValueError(
                f"No final tolerance-summary row for dataset task {relative}",
            )
        specs = _specs_from_summary(
            tolerance_summary[summary_key],
            records,
            scene_variant_index=_locked_scene_variant_index(task),
        )
        annotation_spec_source = (
            f"{tolerance_summary_path.name}:task_level_final_bounds"
        )
        v1_task = unfiltered / relative
        width, height = _task_resolution(task)
        for record in selected:
            spec = specs.get(record.seed)
            if spec is None:
                raise ValueError(
                    f"No final per-episode SQP spec for seed {record.seed}: "
                    f"{task}",
                )
            v1_trajectory = v1_task / record.path / "trajectory.json"
            v2_trajectory = task / record.path / "trajectory.json"
            indices = _aligned_source_indices(v1_trajectory, v2_trajectory)
            if len(indices) != record.frames:
                raise ValueError(
                    f"Manifest frame count mismatch for {v2_trajectory}",
                )
            jobs.append(RenderJob(
                str(v1_trajectory), str(output / relative), record, spec,
                width, height,
            ))
        plans.append((task, records, selected, annotation_spec_source))

    report = {
        "schema_version": "1.0",
        "status": "dry_run" if args.dry_run else "in_progress",
        "source_v2": str(source),
        "unfiltered_source_v1": str(unfiltered),
        "tolerance_summary": str(tolerance_summary_path),
        "output_v3": str(output),
        "selection_fraction": args.fraction,
        "selection_seed": args.selection_seed,
        "selection_scope": "exact_nearest_count_per_task",
        "task_count": len(plans),
        "episode_count": sum(len(records) for _, records, _, _ in plans),
        "released_episode_count": len(jobs),
        "nominal_episode_count": (
            sum(len(records) for _, records, _, _ in plans)
            - len(jobs)
        ),
        "actions": "preset task sequence before SQP; release excluded",
        "released_observations": (
            "final task-level SQP bounds from the merged CSV summary, "
            "fully rendered at preset timing and then passed through the "
            "same state-based idle-frame filter as v2"
        ),
        "tasks": [
            {
                "task": str(task.relative_to(source)),
                "episodes": len(records),
                "released_episodes": len(selected),
                "released_seeds": [record.seed for record in selected],
                "tolerance_spec_source": annotation_spec_source,
            }
            for task, records, selected, annotation_spec_source in plans
        ],
        "completed": [],
    }
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if output.exists():
        if args.overwrite:
            shutil.rmtree(output)
        elif not args.resume:
            raise SystemExit(
                f"Output already exists: {output}; use --resume or --overwrite",
            )
    if not output.exists():
        _clone_v2(source, output, args.copy_mode)
        _atomic_json(output / PROVENANCE_FILENAME, report)

    state_path = output / PROVENANCE_FILENAME
    if args.resume:
        if not state_path.is_file():
            raise SystemExit(f"Cannot resume without {state_path}")
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        for key in (
            "source_v2", "unfiltered_source_v1", "selection_fraction",
            "tolerance_summary", "selection_seed",
        ):
            if previous.get(key) != report.get(key):
                raise SystemExit(f"Resume configuration mismatch for {key}")
        previous_completed = list(previous.get("completed", ()))
        report["completed"] = []
        invalidated: list[dict[str, Any]] = []
        for item in previous_completed:
            trajectory_path = (
                output / str(item["task"]) / str(item["path"])
                / "trajectory.json"
            )
            try:
                trajectory = json.loads(
                    trajectory_path.read_text(encoding="utf-8"),
                )
                frame_sampling = (
                    trajectory.get("counterfactual_replay", {})
                    .get("frame_sampling")
                )
            except (OSError, ValueError, TypeError):
                frame_sampling = None
            if frame_sampling == FRAME_SAMPLING_MODE:
                report["completed"].append(item)
            else:
                invalidated.append(item)
        if invalidated:
            print(
                f"Invalidated {len(invalidated)} completed episode(s) with "
                f"obsolete or missing frame filtering; they will be rerun.",
                flush=True,
            )
            report["invalidated_obsolete_episode_count"] = len(invalidated)
            _atomic_json(state_path, report)

    completed_keys = {
        (str(item["task"]), int(item["seed"]))
        for item in report["completed"]
    }
    pending = [
        job for job in jobs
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
                    f"v3 replay failed for {job.record.task_relative}/"
                    f"{job.record.path} (seed {job.record.seed})",
                ) from error
            output_trajectory = (
                output / item["task"] / item["path"] / "trajectory.json"
            )
            output_actions = _trajectory_actions(output_trajectory)
            item["preset_action_count"] = len(output_actions)
            report["completed"].append(item)
            _atomic_json(state_path, report)
            print(
                f"Rendered {completed_count}/{len(pending)} pending release "
                f"episodes; total {len(report['completed'])}/{len(jobs)}",
                flush=True,
            )
    except BaseException:
        for future in futures:
            future.cancel()
        # Wait only for jobs that had already started; cancel every queued job
        # so one bad seed cannot silently run the rest of the dataset.
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    for v2_task, _records, selected, annotation_spec_source in plans:
        relative = v2_task.relative_to(source)
        _update_task_manifest(
            v2_task,
            output / relative,
            selected,
            fraction=args.fraction,
            selection_seed=args.selection_seed,
            annotation_spec_source=annotation_spec_source,
        )
        _update_task_metadata(
            v2_task,
            output / relative,
            tolerance_summary[tuple(relative.parts)],
            tolerance_summary_name=tolerance_summary_path.name,
        )
    report["status"] = "complete"
    report["completed_episode_count"] = len(report["completed"])
    _atomic_json(state_path, report)
    print(json.dumps({
        key: report[key] for key in (
            "status", "task_count", "episode_count",
            "released_episode_count", "nominal_episode_count",
        )
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
