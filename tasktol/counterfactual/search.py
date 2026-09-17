"""Task-level tolerance search with per-episode closed-loop refinement."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass, field
import json
import math
import multiprocessing
import os
import re
from pathlib import Path
import shutil
import tempfile
from typing import Callable

import numpy as np

from ..simulation.robots import get_robot_spec
from ..simulation.randomization.routing import RandomizationSeedRouting
from ..data.task_sets import resolve_training_task
from ..tasks import registered_tasks
from ..tasks.catalog import (
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    POT_LID_TASKS,
    ROTATE_KNOB_TASK,
    pot_lid_task_spec,
)
from ..tolerance.annotations import (
    pot_lid_stage_rotation_masks,
    static_stage_rotation_masks,
)
from ..tolerance.context import long_task_subtask_stage_rotation_masks
from ..tasks.planning.presets import PresetTaskExecutor
from .intervention import COUNTERFACTUAL_STAGES, ROTATION_AXES
from .kinematic import (
    KINEMATIC_METRIC_NAMES,
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from .runner import (
    COUNTERFACTUAL_CACHE_VERSION,
    CounterfactualTrialResult,
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)


DEFAULT_DISCRETE_ANGLES_DEG = (
    (10, 20, 30),
    (10, 20, 30),
    (10, 20, 30),
)

ENVIRONMENT_ROUTING_ANNOTATION_VERSION = 1

_NUMERIC_WORKER_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

_PANDA_Q7_SAFETY_SCENES = frozenset({
    "Geometry Plate - Lying Box",
    "Geometry Plate - Lying Cylinder",
    "Geometry Region - Lying Box",
    "Geometry Region - Lying Cylinder",
})

@contextmanager
def _single_threaded_numeric_worker_environment():
    """Make spawned rollout processes numerically single-threaded.

    The parent already imported NumPy, but spawn children start fresh and read
    these variables before importing their BLAS backend.  Restoring the parent
    environment keeps this policy local to counterfactual worker creation.
    """
    previous = {
        name: os.environ.get(name)
        for name in _NUMERIC_WORKER_THREAD_ENV
    }
    try:
        os.environ.update(_NUMERIC_WORKER_THREAD_ENV)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@dataclass(frozen=True)
class CounterfactualSearchConfig:
    scene: str = "geometry_plate_box_upright"
    task: str = "geometry_plate_box_upright"
    robot_uid: str = "panda"
    execution_mode: str = "simulation"
    sqp_backend: str = "constrained_sqp"
    trials_per_value: int = 50
    sqp_evaluation_trials: int = 20
    minimum_success_rate: float = 0.90
    axis_candidate_angles_deg: tuple[
        tuple[int, ...], tuple[int, ...], tuple[int, ...]
    ] = DEFAULT_DISCRETE_ANGLES_DEG
    stage_rotation_masks: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
    ] | None = None
    search_seed: int = 0
    workers: int = 10
    maximum_frames: int = 600
    target_rotation_tolerance_deg: float = 3.0
    kinematic_quantile: float = 0.95
    maximum_soft_loss_ratio: float = 1.20
    kinematic_weights: tuple[float, float, float, float] = (
        0.15, 0.30, 0.30, 0.25,
    )
    output_dir: Path | None = None
    save_dataset_tolerance_videos: bool = False
    dataset_tolerance_output_dir: Path | None = None
    single_axis_only: tuple[str, ...] | None = None
    post_bounds_path: Path | None = None
    scene_variant_index: int | None = None
    annotation_filename: str = "tolerance_annotation.json"
    training_scene_id: str = field(init=False)
    training_task_id: str = field(init=False)
    subtask_stage_rotation_masks: tuple[
        tuple[str, tuple[tuple[int, int, int], tuple[int, int, int]]], ...
    ] = field(init=False)

    def __post_init__(self) -> None:
        training_scene, training_task = resolve_training_task(
            self.scene, self.task,
        )
        object.__setattr__(self, "training_scene_id", training_scene.scene_id)
        object.__setattr__(self, "training_task_id", training_task.task_id)
        object.__setattr__(self, "scene", training_scene.runtime_scene)
        object.__setattr__(self, "task", training_task.runtime_task)
        get_robot_spec(self.robot_uid)
        if self.execution_mode not in ("simulation", "kinematic"):
            raise ValueError("execution_mode must be 'simulation' or 'kinematic'")
        if self.sqp_backend not in ("constrained_sqp", "ipopt"):
            raise ValueError("sqp_backend must be constrained_sqp or ipopt")
        if (
            self.task not in PresetTaskExecutor.task_names(self.scene)
            or (self.scene, self.task) not in registered_tasks()
        ):
            raise ValueError(
                "Counterfactual search requires a registered preset task: "
                f"scene={self.scene!r}, task={self.task!r}",
            )
        long_masks = long_task_subtask_stage_rotation_masks(self.task)
        object.__setattr__(self, "subtask_stage_rotation_masks", long_masks)
        if self.stage_rotation_masks is None and long_masks:
            # The legacy task-level field remains the first subtask's masks;
            # long-task search uses the complete ordered structure below.
            object.__setattr__(self, "stage_rotation_masks", long_masks[0][1])
        elif self.stage_rotation_masks is None:
            masks = static_stage_rotation_masks(self.scene, self.task)
            if masks is not None:
                pass
            elif self.task in POT_LID_TASKS:
                masks = pot_lid_stage_rotation_masks(
                    pot_lid_task_spec(self.task)[0],
                )
            elif self.task == ROTATE_KNOB_TASK:
                masks = ((0, 1, 0), (0, 0, 0))
            else:
                raise ValueError(
                    "Training task has no declared rotation-tolerance mask: "
                    f"scene={self.training_scene_id!r}, "
                    f"task={self.training_task_id!r}"
                )
            object.__setattr__(self, "stage_rotation_masks", masks)
        elif not long_masks:
            object.__setattr__(
                self,
                "subtask_stage_rotation_masks",
                (("Subtask 1", self.stage_rotation_masks),),
            )
        if not self.subtask_stage_rotation_masks:
            assert self.stage_rotation_masks is not None
            object.__setattr__(
                self,
                "subtask_stage_rotation_masks",
                (("Subtask 1", self.stage_rotation_masks),),
            )
        if self.trials_per_value <= 0:
            raise ValueError("trials_per_value must be positive")
        if self.sqp_evaluation_trials <= 0:
            raise ValueError("sqp_evaluation_trials must be positive")
        if not 0.0 <= self.minimum_success_rate <= 1.0:
            raise ValueError("minimum_success_rate must be in [0, 1]")
        if (
            len(self.axis_candidate_angles_deg) != 3
            or any(len(values) != 3 for values in self.axis_candidate_angles_deg)
            or any(
                angle <= 0 or angle > 180
                for values in self.axis_candidate_angles_deg
                for angle in values
            )
        ):
            raise ValueError(
                "axis_candidate_angles_deg requires exactly three positive "
                "angles per axis within 180 degrees",
            )
        if any(
            tuple(sorted(set(values))) != tuple(values)
            for values in self.axis_candidate_angles_deg
        ):
            raise ValueError("per-axis discrete angles must be unique and ascending")
        masks = self.stage_rotation_masks
        assert masks is not None
        if (
            len(masks) != len(COUNTERFACTUAL_STAGES)
            or any(
                len(mask) != 3
                or any(value not in (0, 1, False, True) for value in mask)
                for mask in masks
            )
        ):
            raise ValueError(
                "stage_rotation_masks must contain one binary XYZ mask per stage",
            )
        if self.workers <= 0:
            raise ValueError("workers must be positive")
        if self.scene_variant_index is not None and self.scene_variant_index < 0:
            raise ValueError("scene_variant_index must be non-negative")
        if not 0.0 <= self.kinematic_quantile <= 1.0:
            raise ValueError("kinematic_quantile must be in [0, 1]")
        if (
            not np.isfinite(self.maximum_soft_loss_ratio)
            or self.maximum_soft_loss_ratio < 1.0
        ):
            raise ValueError("maximum_soft_loss_ratio must be finite and >= 1")
        if (
            len(self.kinematic_weights) != len(KINEMATIC_METRIC_NAMES)
            or any(
                not np.isfinite(weight) or weight < 0.0
                for weight in self.kinematic_weights
            )
            or sum(self.kinematic_weights) <= 0.0
        ):
            raise ValueError("kinematic_weights requires four non-negative values")
        if self.output_dir is None:
            object.__setattr__(
                self,
                "output_dir",
                Path("datasets")
                / self.robot_uid
                / self.training_scene_id
                / self.training_task_id,
            )
        else:
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.dataset_tolerance_output_dir is not None:
            object.__setattr__(
                self,
                "dataset_tolerance_output_dir",
                Path(self.dataset_tolerance_output_dir),
            )
            # An explicit rollout destination is also the enable switch.  The
            # legacy boolean remains supported for callers that want the old
            # automatically-derived ``<robot>_tolerance`` destination.
            object.__setattr__(self, "save_dataset_tolerance_videos", True)

    @property
    def weight_mapping(self) -> dict[str, float]:
        return dict(zip(
            KINEMATIC_METRIC_NAMES,
            self.kinematic_weights,
            strict=True,
        ))


def _search_config_record(config: CounterfactualSearchConfig) -> dict[str, object]:
    """Return the JSON-safe search configuration stored in annotations."""
    payload = asdict(config)
    payload["output_dir"] = str(config.output_dir)
    payload["dataset_tolerance_output_dir"] = (
        None
        if config.dataset_tolerance_output_dir is None
        else str(config.dataset_tolerance_output_dir)
    )
    return payload


def integer_boundary_search(
    evaluate: Callable[[int], bool],
    minimum_angle_deg: int = 1,
    maximum_angle_deg: int = 90,
) -> int:
    """Legacy utility retained for callers; single-axis annotation is discrete."""
    lower = minimum_angle_deg - 1
    upper = maximum_angle_deg + 1
    while upper - lower > 1:
        angle = (lower + upper) // 2
        if evaluate(angle):
            lower = angle
        else:
            upper = angle
    return lower if lower >= minimum_angle_deg else 0


def _case_seeds(config: CounterfactualSearchConfig) -> tuple[int, ...]:
    rng = np.random.default_rng(config.search_seed)
    seeds: list[int] = []
    while len(seeds) < config.trials_per_value:
        value = int(rng.integers(0, 2**32, dtype=np.uint32))
        if value not in seeds:
            seeds.append(value)
    return tuple(seeds)


def _sqp_evaluation_seeds(
    config: CounterfactualSearchConfig,
    excluded: tuple[int, ...],
) -> tuple[int, ...]:
    """Draw a reproducible held-out seed panel for optimizer simulations."""
    rng = np.random.default_rng(np.random.SeedSequence((
        int(config.search_seed),
        0x535150,  # "SQP"
    )))
    blocked = set(excluded)
    seeds: list[int] = []
    while len(seeds) < config.sqp_evaluation_trials:
        value = int(rng.integers(0, 2**32, dtype=np.uint32))
        if value not in blocked and value not in seeds:
            seeds.append(value)
    return tuple(seeds)


_EPISODE_DIRECTORY_PATTERN = re.compile(r"^episode_\d+_seed_(-?\d+)$")


@dataclass(frozen=True)
class _DatasetEpisodeRecord:
    episode_index: int
    seed: int
    path: str
    frames: int
    manifest_entry: dict[str, object]


def _dataset_episode_records(output_dir: Path) -> tuple[_DatasetEpisodeRecord, ...]:
    """Return complete successful dataset records in episode order."""
    manifest_path = output_dir / "manifest.json"
    records: list[_DatasetEpisodeRecord] = []
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            episodes = payload.get("episodes", ())
            if isinstance(episodes, list):
                for fallback_index, episode in enumerate(episodes):
                    if not isinstance(episode, dict) or "seed" not in episode:
                        continue
                    episode_index = int(episode.get("episode_index", fallback_index))
                    seed = int(episode["seed"])
                    episode_path = str(
                        episode.get(
                            "path", f"episode_{episode_index:04d}_seed_{seed}",
                        )
                    )
                    trajectory_path = output_dir / episode_path / "trajectory.json"
                    if not trajectory_path.is_file():
                        continue
                    frames = int(episode.get("frames", 0))
                    if frames <= 0:
                        trajectory = json.loads(
                            trajectory_path.read_text(encoding="utf-8")
                        )
                        frames = len(trajectory.get("trajectory", ()))
                    if frames <= 0:
                        continue
                    records.append(_DatasetEpisodeRecord(
                        episode_index, seed, episode_path, frames, dict(episode),
                    ))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            records = []
    if not records and output_dir.is_dir():
        for fallback_index, directory in enumerate(sorted(
            path for path in output_dir.iterdir() if path.is_dir()
        )):
            match = _EPISODE_DIRECTORY_PATTERN.fullmatch(directory.name)
            if match is not None:
                trajectory_path = directory / "trajectory.json"
                if not trajectory_path.is_file():
                    continue
                try:
                    trajectory = json.loads(
                        trajectory_path.read_text(encoding="utf-8")
                    )
                    episode = trajectory.get("episode", {})
                    frames = len(trajectory.get("trajectory", ()))
                    seed = int(episode.get("seed", match.group(1)))
                    episode_index = int(
                        episode.get("episode_index", fallback_index)
                    )
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    continue
                if frames <= 0:
                    continue
                records.append(_DatasetEpisodeRecord(
                    episode_index,
                    seed,
                    directory.name,
                    frames,
                    {
                        "episode_index": episode_index,
                        "seed": seed,
                        "path": directory.name,
                        "frames": frames,
                        "success": True,
                    },
                ))
    # Dataset collection guarantees unique seeds. Preserve episode order but
    # defensively de-duplicate malformed legacy manifests because rollout
    # cache keys are seed based.
    ordered: list[_DatasetEpisodeRecord] = []
    seen: set[int] = set()
    for record in sorted(records, key=lambda item: item.episode_index):
        if record.seed not in seen:
            seen.add(record.seed)
            ordered.append(record)
    return tuple(ordered)


def _dataset_episode_seeds(output_dir: Path) -> tuple[int, ...]:
    """Return every successful dataset episode seed in episode order."""
    manifest_path = output_dir / "manifest.json"
    indexed: list[tuple[int, int]] = []
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            episodes = payload.get("episodes", ())
            if isinstance(episodes, list):
                indexed = [
                    (
                        int(episode.get("episode_index", fallback_index)),
                        int(episode["seed"]),
                    )
                    for fallback_index, episode in enumerate(episodes)
                    if isinstance(episode, dict) and "seed" in episode
                ]
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            indexed = []
    if not indexed and output_dir.is_dir():
        for fallback_index, directory in enumerate(sorted(
            path for path in output_dir.iterdir() if path.is_dir()
        )):
            match = _EPISODE_DIRECTORY_PATTERN.fullmatch(directory.name)
            if match is not None:
                indexed.append((fallback_index, int(match.group(1))))
    ordered: list[int] = []
    seen: set[int] = set()
    for _, seed in sorted(indexed):
        if seed not in seen:
            seen.add(seed)
            ordered.append(seed)
    return tuple(ordered)


def _dataset_environment_randomization_probability(output_dir: Path) -> float:
    """Read the environment routing probability used to collect a dataset."""
    metadata_path = output_dir / "task_metadata.json"
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata_path = output_dir / str(
                manifest.get("task_metadata_file", "task_metadata.json"),
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    if not metadata_path.is_file():
        return 0.0
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        collection = metadata.get("collection", {})
        probability = float(collection.get(
            "environment_randomization_probability", 0.0,
        ))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 0.0
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            "Dataset environment_randomization_probability must be in [0, 1]"
        )
    return probability


def _dataset_tolerance_directory(dataset_dir: Path, robot_uid: str) -> Path:
    """Mirror ``datasets/<robot>/<scene>/<task>`` below ``<robot>_tolerance``."""
    robot_dir = dataset_dir.parent.parent
    if robot_dir.name != robot_uid:
        raise ValueError(
            "Dataset tolerance video export requires the standard "
            f"<root>/{robot_uid}/<scene>/<task> dataset layout: {dataset_dir}"
        )
    return (
        robot_dir.parent
        / f"{robot_uid}_tolerance"
        / dataset_dir.parent.name
        / dataset_dir.name
    )


def _render_dataset_tolerance_episode(
    job: tuple[
        Path,
        Path,
        _DatasetEpisodeRecord,
        CounterfactualTrialSpec,
    ],
) -> tuple[int, bool]:
    """Render one isolated rollout episode inside a worker process."""
    source, staging, record, spec = job
    source_episode = source / record.path
    target_episode = staging / record.path
    shutil.copytree(
        source_episode,
        target_episode,
        ignore=shutil.ignore_patterns("main_rgb.mp4", "wrist_rgb.mp4"),
    )
    result = run_counterfactual_trial(
        spec,
        dataset_video_dir=target_episode,
        dataset_video_frame_count=record.frames,
    )
    videos_complete = all(
        (target_episode / name).is_file()
        and (target_episode / name).stat().st_size > 0
        for name in ("main_rgb.mp4", "wrist_rgb.mp4")
    )
    saved = bool(result.success and videos_complete)
    if not saved:
        shutil.rmtree(target_episode, ignore_errors=True)
    return record.seed, saved


def _export_dataset_tolerance_videos(
    config: CounterfactualSearchConfig,
    records: tuple[_DatasetEpisodeRecord, ...],
    specs: list[CounterfactualTrialSpec],
) -> dict[str, object]:
    """Clone dataset metadata/actions and replace RGB with final SQP rollouts."""
    assert config.output_dir is not None
    source = config.output_dir
    target = (
        config.dataset_tolerance_output_dir
        if config.dataset_tolerance_output_dir is not None
        else _dataset_tolerance_directory(source, config.robot_uid)
    )
    spec_by_seed = {spec.seed: spec for spec in specs}
    selected = [record for record in records if record.seed in spec_by_seed]
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{target.name}.render-", dir=target.parent,
    ))
    exported: list[_DatasetEpisodeRecord] = []
    try:
        manifest_path = source / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        top_level_files = {
            str(manifest.get("task_metadata_file", "task_metadata.json")),
            str(manifest.get("instruction_file", "instructions.json")),
            "collection_registration.json",
        }
        for name in top_level_files:
            path = source / name
            if path.is_file():
                shutil.copy2(path, staging / name)

        jobs = [
            (source, staging, record, spec_by_seed[record.seed])
            for record in selected
        ]
        record_by_seed = {record.seed: record for record in selected}
        worker_count = min(
            config.workers,
            len(jobs),
            os.cpu_count() or 1,
        )
        print(
            f"  rendering {len(jobs)} tolerance video rollout(s) "
            f"with up to {worker_count} single-threaded worker(s)",
            flush=True,
        )
        if worker_count <= 1:
            results = map(_render_dataset_tolerance_episode, jobs)
            for completed, (seed, saved) in enumerate(results, start=1):
                if saved:
                    exported.append(record_by_seed[seed])
                print(
                    "  tolerance video "
                    f"{completed}/{len(selected)}: seed={seed} saved={saved}",
                    flush=True,
                )
        else:
            context = multiprocessing.get_context("spawn")
            with _single_threaded_numeric_worker_environment():
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=context,
                ) as executor:
                    futures = {
                        executor.submit(
                            _render_dataset_tolerance_episode, job,
                        ): job[2]
                        for job in jobs
                    }
                    for completed, future in enumerate(
                        as_completed(futures), start=1,
                    ):
                        seed, saved = future.result()
                        if saved:
                            exported.append(record_by_seed[seed])
                        print(
                            "  tolerance video "
                            f"{completed}/{len(selected)}: "
                            f"seed={seed} saved={saved}",
                            flush=True,
                        )
        exported.sort(key=lambda record: record.episode_index)

        if len(exported) == len(records):
            shutil.copy2(manifest_path, staging / "manifest.json")
        else:
            filtered_manifest = dict(manifest)
            filtered_manifest["episodes"] = [
                record.manifest_entry for record in exported
            ]
            filtered_manifest["episode_count"] = len(exported)
            _atomic_json(staging / "manifest.json", filtered_manifest)

        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {
        "enabled": True,
        "source": str(source),
        "output": str(target),
        "requested_episodes": len(selected),
        "saved_episodes": len(exported),
        "saved_seeds": [record.seed for record in exported],
        "workers": worker_count,
    }


def _trial_key(spec: CounterfactualTrialSpec) -> str:
    return json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))


def _result_from_payload(payload: dict[str, object]) -> CounterfactualTrialResult:
    spec = CounterfactualTrialSpec(**payload["spec"])  # type: ignore[arg-type]
    return CounterfactualTrialResult(
        spec=spec,
        success=bool(payload["success"]),
        task_success=bool(payload.get("task_success", payload["success"])),
        target_reached=bool(payload.get("target_reached", payload["success"])),
        termination_reason=str(payload.get("termination_reason", "unknown")),
        target_rotation_error_deg=float(
            payload.get("target_rotation_error_deg", 1.0e9),
        ),
        nominal_target_rotation_vector_base_rad=tuple(
            payload.get("nominal_target_rotation_vector_base_rad", (0, 0, 0)),
        ),
        counterfactual_target_rotation_vector_base_rad=tuple(
            payload.get(
                "counterfactual_target_rotation_vector_base_rad", (0, 0, 0),
            ),
        ),
        tolerance_frame_rotation_vector_base_rad=tuple(
            payload.get(
                "tolerance_frame_rotation_vector_base_rad", (0, 0, 0),
            ),
        ),
        evaluation=dict(payload.get("evaluation", {})),  # type: ignore[arg-type]
        hard_failure_reasons=tuple(
            payload.get("hard_failure_reasons", ()),
        ),
        trajectory_kinematics=dict(
            payload.get("trajectory_kinematics", {}),
        ),  # type: ignore[arg-type]
    )


def _load_trial_cache(path: Path) -> dict[str, CounterfactualTrialResult]:
    cache: dict[str, CounterfactualTrialResult] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("counterfactual_cache_version") != (
            COUNTERFACTUAL_CACHE_VERSION
        ):
            continue
        # Pre-v3 records contain only task success and cannot support D_kin or
        # the new hard-failure policy. They must be recomputed, not accepted
        # as a neutral soft-degradation comparison.
        if "trajectory_kinematics" not in payload:
            continue
        result = _result_from_payload(payload)
        has_nonzero_intervention = bool(
            result.spec.angle_deg > 0
            or any(abs(value) > 1.0e-12 for value in (
                *result.spec.pregrasp_rotation_vector_deg,
                *result.spec.postgrasp_rotation_vector_deg,
            ))
        )
        intervention_record = result.evaluation.get(
            "counterfactual_intervention", {},
        )
        stale_persistent_frame_intervention = bool(
            has_nonzero_intervention
            and (
                not isinstance(intervention_record, dict)
                or intervention_record.get("mode")
                != "stage_local_action_injection"
            )
        )
        if stale_persistent_frame_intervention:
            # Keep schema/cache version 16/46 and preserve every compatible
            # baseline. Only non-zero trials generated with the old
            # all-future-frame rotation semantics must be recomputed.
            continue
        stale_panda_q7_trajectory = bool(
            result.spec.robot_uid == "panda"
            and result.spec.scene in _PANDA_Q7_SAFETY_SCENES
            and "joint_position_extrema_deg" not in result.evaluation
        )
        if stale_panda_q7_trajectory:
            # Only these trajectories changed. Preserve all unrelated v46
            # work while forcing the four lying-object tasks to use the new
            # full-path q7 validation and controller reference bounds.
            continue
        final = result.evaluation.get("final_conditions", {})
        sticky_cube_release_failure = bool(
            result.spec.scene == "Geometry Plate - Cube"
            and result.termination_reason == "placement_failed"
            and isinstance(final, dict)
            and final.get("inside_plate") is True
            and final.get("support_contact") is False
        )
        if sticky_cube_release_failure:
            # Preserve every unaffected v46 rollout.  Only the exact failure
            # signature produced by the fixed high-friction cube/finger bug
            # is stale and must be recomputed under the corrected contact.
            continue
        cache[_trial_key(result.spec)] = result
    return cache


def _append_trial(path: Path, result: CounterfactualTrialResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(
            result.as_dict(), ensure_ascii=False, allow_nan=False,
        ))
        stream.write("\n")


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    temporary.replace(path)


def _higher_quantile(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values), quantile, method="higher"))


def _read_post_bounds_from_json(
    post_bounds_path: Path,
) -> dict[str, dict[str, int]]:
    """Read post-grasp signed bounds from an existing tolerance_annotation.json."""
    data = json.loads(post_bounds_path.read_text(encoding="utf-8"))
    sb = data.get("signed_boundaries_deg")
    if sb is not None:
        post = sb.get("postgrasp", {})
    else:
        bounds = data.get("rotation_tolerance_bounds_deg", {})
        post_vals = bounds.get("postgrasp", [0.0] * 6)
        post = {
            "x": {"negative": int(post_vals[0]), "positive": int(post_vals[1])},
            "y": {"negative": int(post_vals[2]), "positive": int(post_vals[3])},
            "z": {"negative": int(post_vals[4]), "positive": int(post_vals[5])},
        }
    return {
        axis: {"negative": int(post.get(axis, {}).get("negative", 0)),
               "positive": int(post.get(axis, {}).get("positive", 0))}
        for axis in ROTATION_AXES
    }


def _search_single_axis_only(
    config: CounterfactualSearchConfig,
) -> Path:
    """Fast path: skip baseline and joint validation, only search specified
    pre-grasp axes with post-grasp bounds locked from an existing JSON."""
    assert config.output_dir is not None
    assert config.single_axis_only is not None
    assert config.post_bounds_path is not None
    output = config.output_dir
    trials_path = output / "counterfactual_trials.jsonl"
    result_path = output / config.annotation_filename
    cache = _load_trial_cache(trials_path)
    seeds = _case_seeds(config)
    environment_randomization_probability = (
        _dataset_environment_randomization_probability(output)
    )

    def trial_spec(
        *, seed: int, **kwargs: object,
    ) -> CounterfactualTrialSpec:
        routing = RandomizationSeedRouting(
            seed, environment_randomization_probability,
        )
        return CounterfactualTrialSpec(
            seed=seed,
            execution_mode=config.execution_mode,
            sqp_backend=config.sqp_backend,
            environment_seed=routing.environment_seed,
            scene_variant_index=config.scene_variant_index,
            **kwargs,  # type: ignore[arg-type]
        )

    required_successes = math.ceil(
        config.minimum_success_rate * config.trials_per_value,
    )
    stage_masks = {
        stage: tuple(int(value) for value in mask)
        for stage, mask in zip(
            COUNTERFACTUAL_STAGES,
            config.stage_rotation_masks,
            strict=True,
        )
    }
    evaluation_log: list[dict[str, object]] = []

    def run_missing(specs: list[CounterfactualTrialSpec]) -> None:
        missing = [spec for spec in specs if _trial_key(spec) not in cache]
        if not missing:
            print(
                f"  rollout cache hit: {len(specs)}/{len(specs)}",
                flush=True,
            )
            return
        worker_count = min(
            config.workers,
            len(missing),
            os.cpu_count() or 1,
        )
        print(
            f"  launching {len(missing)} rollout(s) "
            f"with up to {worker_count} single-threaded worker(s)",
            flush=True,
        )
        if worker_count == 1:
            results = map(run_counterfactual_trial, missing)
        else:
            context = multiprocessing.get_context("spawn")
            with _single_threaded_numeric_worker_environment():
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=context,
                ) as executor:
                    futures = {
                        executor.submit(run_counterfactual_trial, spec): spec
                        for spec in missing
                    }
                    for completed, future in enumerate(
                        as_completed(futures), start=1,
                    ):
                        result = future.result()
                        cache[_trial_key(result.spec)] = result
                        _append_trial(trials_path, result)
                        print(
                            f"  rollout {completed}/{len(missing)} complete: "
                            f"seed={result.spec.seed} success={result.success}",
                            flush=True,
                        )
            return
        for completed, result in enumerate(results, start=1):
            cache[_trial_key(result.spec)] = result
            _append_trial(trials_path, result)
            print(
                f"  rollout {completed}/{len(missing)} complete: "
                f"seed={result.spec.seed} success={result.success}",
                flush=True,
            )

    def execute_specs(
        specs: list[CounterfactualTrialSpec],
        label: str,
        *,
        task_success_only: bool = False,
    ) -> tuple[bool, int, float]:
        panel_trials = len(specs)
        panel_required_successes = math.ceil(
            config.minimum_success_rate * panel_trials,
        )
        run_missing(specs)
        selected = [cache[_trial_key(spec)] for spec in specs]
        accepted_successes = 0
        for result in selected:
            accepted = bool(
                result.task_success
                if task_success_only
                else result.success
            )
            accepted_successes += int(accepted)
        passed = accepted_successes >= panel_required_successes
        evaluation_log.append({
            "label": label,
            "passed": passed,
            "accepted": accepted_successes,
            "trials": panel_trials,
            "required": panel_required_successes,
            "criterion": "task_success_only" if task_success_only else "success",
        })
        print(
            f"  {label}: {accepted_successes}/{panel_trials} "
            f"passed={passed}",
            flush=True,
        )
        return passed, accepted_successes, 0.0

    # Read and lock post-grasp bounds from external JSON
    locked_postgrasp = _read_post_bounds_from_json(config.post_bounds_path)
    print(
        f"Post-grasp bounds loaded from {config.post_bounds_path}: "
        f"x=({locked_postgrasp['x']['negative']},{locked_postgrasp['x']['positive']}), "
        f"y=({locked_postgrasp['y']['negative']},{locked_postgrasp['y']['positive']}), "
        f"z=({locked_postgrasp['z']['negative']},{locked_postgrasp['z']['positive']})",
        flush=True,
    )

    # Build the single-axis search entries for pre-grasp only
    target_axes = set(config.single_axis_only)
    entries: list[tuple[int, str, int, tuple[int, int, int]]] = []
    for axis_index, axis in enumerate(ROTATION_AXES):
        if axis not in target_axes:
            continue
        if not stage_masks["pregrasp"][axis_index]:
            print(
                f"Warning: axis {axis} is masked (0) in pregrasp stage masks, "
                f"skipping",
                flush=True,
            )
            continue
        candidates = tuple(
            int(value)
            for value in config.axis_candidate_angles_deg[axis_index]
        )
        for direction in (-1, 1):
            entries.append((axis_index, axis, direction, candidates))

    if not entries:
        raise ValueError(
            f"No valid search entries for axes {config.single_axis_only} "
            f"with pregrasp mask {stage_masks['pregrasp']}"
        )
    print(
        f"Single-axis search: {len(entries)} entry(s) across "
        f"axes {sorted(target_axes)}, {config.trials_per_value} trial(s) each",
        flush=True,
    )

    # Build locked post-grasp bounds for hybrid_stage_release
    staged_bounds = {
        stage: {
            axis: {"negative": 0, "positive": 0}
            for axis in ROTATION_AXES
        }
        for stage in COUNTERFACTUAL_STAGES
    }
    staged_bounds["postgrasp"] = locked_postgrasp
    locked_negative: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0),
        tuple(float(locked_postgrasp[axis]["negative"]) for axis in ROTATION_AXES),
    )
    locked_positive: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0),
        tuple(float(locked_postgrasp[axis]["positive"]) for axis in ROTATION_AXES),
    )
    locked_masks = (
        (0, 0, 0),
        tuple(
            int(bool(stage_masks["postgrasp"][i]) and (
                locked_negative[1][i] > 0 or locked_positive[1][i] > 0
            ))
            for i in range(3)
        ),
    )  # type: ignore[assignment]
    release_locked_post = any(locked_masks[1])

    def specs(axis: str, direction: int, angle: int) -> list[CounterfactualTrialSpec]:
        return [
            trial_spec(
                scene=config.scene,
                task=config.task,
                robot_uid=config.robot_uid,
                seed=seed,
                stage="pregrasp",
                axis=axis,
                direction=direction,
                angle_deg=angle,
                maximum_frames=config.maximum_frames,
                target_rotation_tolerance_deg=(
                    config.target_rotation_tolerance_deg
                ),
                controller_mode=(
                    "hybrid_stage_release"
                    if release_locked_post else "sqp_specific"
                ),
                sqp_stage_rotation_masks=(
                    locked_masks
                    if release_locked_post else ((0, 0, 0), (0, 0, 0))
                ),
                sqp_stage_negative_limits_deg=(
                    locked_negative
                    if release_locked_post else ((0.0, 0.0, 0.0),) * 2
                ),
                sqp_stage_positive_limits_deg=(
                    locked_positive
                    if release_locked_post else ((0.0, 0.0, 0.0),) * 2
                ),
            )
            for seed in seeds
        ]

    # Run middle-candidate batch
    run_missing([
        spec
        for _, axis, direction, candidates in entries
        for spec in specs(axis, direction, candidates[1])
    ])
    middle_passed: dict[tuple[str, int], bool] = {}
    for _, axis, direction, candidates in entries:
        passed, _, _ = execute_specs(
            specs(axis, direction, candidates[1]),
            f"single pregrasp {axis} {direction:+d} {candidates[1]}deg",
            task_success_only=True,
        )
        middle_passed[(axis, direction)] = passed

    second_angles = {
        (axis, direction): (
            candidates[2]
            if middle_passed[(axis, direction)] else candidates[0]
        )
        for _, axis, direction, candidates in entries
    }
    run_missing([
        spec
        for _, axis, direction, _ in entries
        for spec in specs(axis, direction, second_angles[(axis, direction)])
    ])

    result = {
        axis: {"negative": 0, "positive": 0}
        for axis in ROTATION_AXES
    }
    for completed, (_, axis, direction, candidates) in enumerate(
        entries, start=1,
    ):
        second_angle = second_angles[(axis, direction)]
        second_passed, _, _ = execute_specs(
            specs(axis, direction, second_angle),
            f"single pregrasp {axis} {direction:+d} {second_angle}deg",
            task_success_only=True,
        )
        if middle_passed[(axis, direction)]:
            boundary = candidates[2] if second_passed else candidates[1]
        elif second_passed:
            boundary = candidates[0]
        else:
            fallback_passed, _, _ = execute_specs(
                specs(axis, direction, 5),
                f"single pregrasp {axis} {direction:+d} 5deg fallback",
                task_success_only=True,
            )
            boundary = 5 if fallback_passed else 0
        side = "negative" if direction < 0 else "positive"
        result[axis][side] = boundary
        print(
            f"Discrete signed axis {completed}/{len(entries)}: "
            f"pregrasp {axis} {direction:+d} -> {boundary}deg",
            flush=True,
        )

    # Build output
    signed_bounds = {
        "pregrasp": result,
        "postgrasp": locked_postgrasp,
    }
    directional_bounds = {
        stage: [
            float(signed_bounds[stage][axis][side])
            for axis in ROTATION_AXES
            for side in ("negative", "positive")
        ]
        for stage in COUNTERFACTUAL_STAGES
    }
    symmetric = {
        stage: [
            float(min(
                signed_bounds[stage][axis]["negative"],
                signed_bounds[stage][axis]["positive"],
            ))
            for axis in ROTATION_AXES
        ]
        for stage in COUNTERFACTUAL_STAGES
    }

    payload: dict[str, object] = {
        "schema_version": "16.0",
        "method": "single_axis_only_search",
        "definition": (
            "single-axis pre-grasp search with post-grasp bounds locked "
            "from an existing tolerance annotation; no baseline, joint "
            "validation, or per-episode refinement"
        ),
        "rotation_intervention": (
            "gripper end-effector target rotation vector is expressed in each "
            "stage-local tolerance frame and injected only into that stage's "
            "precompiled actions through the SO(3) exponential map; all "
            "later nominal base-frame increments remain unchanged and the "
            "object pose is not directly rotated"
        ),
        "orientation_reference": {
            "default_for_new_rollouts": "stage_relative_release",
            "legacy_cache_compatibility": (
                "existing records without orientation_reference telemetry "
                "remain readable and retain their original cache keys"
            ),
            "definition": (
                "capture physical and nominal rotations at stage handoff, "
                "transport the physical pose by nominal base-frame motion, "
                "and constrain each cycle in that stage-relative chart"
            ),
        },
        "training_scene_id": config.training_scene_id,
        "training_task_id": config.training_task_id,
        "scene": config.scene,
        "task": config.task,
        "robot_uid": config.robot_uid,
        "robot_independent_annotation": True,
        "search": {
            "scene": config.scene,
            "task": config.task,
            "robot_uid": config.robot_uid,
            "trials_per_value": config.trials_per_value,
            "minimum_success_rate": config.minimum_success_rate,
            "axis_candidate_angles_deg": [
                list(v) for v in config.axis_candidate_angles_deg
            ],
            "stage_rotation_masks": [
                list(m) for m in config.stage_rotation_masks
            ],
            "search_seed": config.search_seed,
            "workers": config.workers,
            "maximum_frames": config.maximum_frames,
            "target_rotation_tolerance_deg": config.target_rotation_tolerance_deg,
            "output_dir": str(config.output_dir),
            "training_scene_id": config.training_scene_id,
            "training_task_id": config.training_task_id,
            "single_axis_only": list(config.single_axis_only),
            "scene_variant_index": config.scene_variant_index,
            "post_bounds_source": str(config.post_bounds_path),
            "environment_randomization_probability": (
                environment_randomization_probability
            ),
            "case_seeds": list(seeds),
            "required_successes_per_value": required_successes,
        },
        "hard_failure_policy": [
            "IK non-finite (rollout cannot continue)",
            "robot-table penetration beyond 3 mm",
            "robot self-collision penetration beyond 3 mm",
        ],
        "stage_rotation_masks": stage_masks,
        "postgrasp_bounds_locked_deg": locked_postgrasp,
        "signed_boundaries_deg": signed_bounds,
        "rotation_tolerance_bounds_order": [
            "rx_negative", "rx_positive",
            "ry_negative", "ry_positive",
            "rz_negative", "rz_positive",
        ],
        "rotation_tolerance_bounds_deg": directional_bounds,
        "rotation_tolerance_bounds_rad": {
            stage: np.radians(values).tolist()
            for stage, values in directional_bounds.items()
        },
        "single_axis_symmetric_rotation_tolerance_deg": symmetric,
        "single_axis_pass_criterion": "task_success_only",
        "evaluation_log": evaluation_log,
        "raw_trials_file": trials_path.name,
    }
    _atomic_json(result_path, payload)
    print(
        f"Single-axis tolerance annotation complete: {result_path}",
        flush=True,
    )
    return result_path


def search_task_tolerance(config: CounterfactualSearchConfig) -> Path:
    """Search Post first, lock it for Pre search, and log optimizer simulations."""
    if config.single_axis_only is not None:
        return _search_single_axis_only(config)

    assert config.output_dir is not None
    output = config.output_dir
    trials_path = output / "counterfactual_trials.jsonl"
    result_path = output / "tolerance_annotation.json"
    cache = _load_trial_cache(trials_path)
    seeds = _case_seeds(config)
    dataset_episode_records = _dataset_episode_records(output)
    dataset_episode_seeds = _dataset_episode_seeds(output)
    environment_randomization_probability = (
        _dataset_environment_randomization_probability(output)
    )

    def trial_spec(
        *, seed: int, **kwargs: object,
    ) -> CounterfactualTrialSpec:
        routing = RandomizationSeedRouting(
            seed, environment_randomization_probability,
        )
        return CounterfactualTrialSpec(
            seed=seed,
            execution_mode=config.execution_mode,
            sqp_backend=config.sqp_backend,
            environment_seed=routing.environment_seed,
            scene_variant_index=config.scene_variant_index,
            trajectory_revision=(
                1
                if kwargs.get("task") in (
                    OPEN_CYLINDRICAL_POT_LID_TASK,
                    OPEN_HANDLE_POT_LID_TASK,
                )
                else 0
            ),
            **kwargs,  # type: ignore[arg-type]
        )

    sqp_evaluation_seeds = (
        dataset_episode_seeds
        if dataset_episode_seeds
        else _sqp_evaluation_seeds(config, seeds)
    )
    sqp_evaluation_seed_source = (
        "all_successful_dataset_episodes"
        if dataset_episode_seeds
        else "deterministic_random_seeds"
    )
    print(
        f"Optimizer simulation panel: {len(sqp_evaluation_seeds)} seed(s) "
        f"from {sqp_evaluation_seed_source}",
        flush=True,
    )
    required_successes = math.ceil(
        config.minimum_success_rate * config.trials_per_value,
    )
    stage_masks = {
        stage: tuple(int(value) for value in mask)
        for stage, mask in zip(
            COUNTERFACTUAL_STAGES,
            config.stage_rotation_masks,
            strict=True,
        )
    }
    evaluation_log: list[dict[str, object]] = []
    baseline_by_seed: dict[int, CounterfactualTrialResult] = {}

    def evaluation_metrics(
        result: CounterfactualTrialResult,
    ) -> TrajectoryKinematicMetrics:
        """Use optimizer-waypoint kinematics for every reported soft metric."""
        optimized = result.evaluation.get(
            "optimized_10hz_trajectory_kinematics",
        )
        return TrajectoryKinematicMetrics.from_mapping(
            optimized
            if isinstance(optimized, dict)
            else result.trajectory_kinematics
        )

    def run_missing(specs: list[CounterfactualTrialSpec]) -> None:
        missing = [spec for spec in specs if _trial_key(spec) not in cache]
        if not missing:
            print(
                f"  rollout cache hit: {len(specs)}/{len(specs)}",
                flush=True,
            )
            return
        worker_count = min(
            config.workers,
            len(missing),
            os.cpu_count() or 1,
        )
        print(
            f"  launching {len(missing)} rollout(s) "
            f"with up to {worker_count} single-threaded worker(s)",
            flush=True,
        )
        if worker_count == 1:
            results = map(run_counterfactual_trial, missing)
        else:
            context = multiprocessing.get_context("spawn")
            with _single_threaded_numeric_worker_environment():
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=context,
                ) as executor:
                    futures = {
                        executor.submit(run_counterfactual_trial, spec): spec
                        for spec in missing
                    }
                    for completed, future in enumerate(
                        as_completed(futures), start=1,
                    ):
                        result = future.result()
                        cache[_trial_key(result.spec)] = result
                        _append_trial(trials_path, result)
                        print(
                            f"  rollout {completed}/{len(missing)} complete: "
                            f"seed={result.spec.seed} success={result.success}",
                            flush=True,
                        )
            return
        for completed, result in enumerate(results, start=1):
            cache[_trial_key(result.spec)] = result
            _append_trial(trials_path, result)
            print(
                f"  rollout {completed}/{len(missing)} complete: "
                f"seed={result.spec.seed} success={result.success}",
                flush=True,
            )

    def execute_specs(
        specs: list[CounterfactualTrialSpec],
        label: str,
        *,
        nominal_panel: bool = False,
        success_only: bool = False,
        task_success_only: bool = False,
        strict_panel: bool = False,
        require_nominal_success: bool = True,
        comparison_baseline_by_seed: (
            dict[int, CounterfactualTrialResult] | None
        ) = None,
    ) -> tuple[bool, int, float]:
        panel_trials = len(specs)
        panel_required_successes = (
            panel_trials
            if strict_panel
            else math.ceil(config.minimum_success_rate * panel_trials)
        )
        run_missing(specs)
        selected = [cache[_trial_key(spec)] for spec in specs]
        details: list[dict[str, object]] = []
        ratios: list[float] = []
        accepted_successes = 0
        for result in selected:
            comparison = (
                baseline_by_seed
                if comparison_baseline_by_seed is None
                else comparison_baseline_by_seed
            )
            nominal = result if nominal_panel else comparison[result.spec.seed]
            degradation = compare_trajectory_kinematics(
                evaluation_metrics(nominal),
                evaluation_metrics(result),
                config.weight_mapping,
            )
            ratio = degradation.weighted_loss_ratio
            ratios.append(ratio)
            nominal_ok = nominal.success
            accepted = bool(
                result.task_success
                if task_success_only
                else (
                    (nominal_ok or not require_nominal_success)
                    and result.success
                    and (
                        success_only
                        or ratio <= config.maximum_soft_loss_ratio
                    )
                )
            )
            accepted_successes += int(accepted)
            detail = {
                "seed": result.spec.seed,
                "spec": asdict(result.spec),
                "selected_direction": result.spec.direction,
                "stage": result.spec.stage,
                "axis": result.spec.axis,
                "nominal_success": nominal_ok,
                "nominal_success_required": require_nominal_success,
                "task_success": result.task_success,
                "target_reached": result.target_reached,
                "accepted": accepted,
                "hard_failure_reasons": list(result.hard_failure_reasons),
                "joint_limit_diagnostics": result.evaluation.get(
                    "joint_limit_diagnostics", [],
                ),
                "termination_reason": result.termination_reason,
                "trajectory_kinematics": result.trajectory_kinematics,
                "optimized_10hz_trajectory_kinematics": (
                    result.evaluation.get(
                        "optimized_10hz_trajectory_kinematics",
                    )
                ),
                "kinematic_evaluation_source": "optimized_10hz",
                "soft_degradation": degradation.as_dict(),
            }
            if "sqp_stage_endpoint_release_deg" in result.evaluation:
                detail["sqp_stage_endpoint_release_deg"] = (
                    result.evaluation[
                        "sqp_stage_endpoint_release_deg"
                    ]
                )
            if "sqp_subtask_stage_release_extrema_deg" in result.evaluation:
                detail["sqp_subtask_stage_release_extrema_deg"] = (
                    result.evaluation[
                        "sqp_subtask_stage_release_extrema_deg"
                    ]
                )
            details.append(detail)
            metrics = evaluation_metrics(result)
            print(
                "  "
                f"seed={result.spec.seed} accepted={accepted} "
                f"task={result.task_success} target={result.target_reached} "
                f"hard={list(result.hard_failure_reasons) or '-'} "
                f"loss_ratio={ratio:.4f}/{config.maximum_soft_loss_ratio:.4f} "
                f"vel={metrics.mean_joint_velocity_rad_s:.4f} "
                f"acc={metrics.mean_joint_acceleration_rad_s2:.4f} "
                f"jerk={metrics.mean_joint_jerk_rad_s3:.4f} "
                f"manip={metrics.mean_manipulability:.6f}",
                flush=True,
            )
            print(
                "    metric_ratios="
                + json.dumps(
                    degradation.metric_ratios,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
        quantile_loss = (
            max(ratios, default=float("inf"))
            if strict_panel
            else _higher_quantile(ratios, config.kinematic_quantile)
        )
        passed = bool(
            accepted_successes >= panel_required_successes
            and (
                task_success_only
                or success_only
                or quantile_loss <= config.maximum_soft_loss_ratio
            )
        )
        pass_criterion = (
            "task_success_only"
            if task_success_only
            else (
                (
                    "nominal_and_trial_success"
                    if require_nominal_success
                    else "trial_success"
                )
                if success_only
                else (
                    "nominal_and_trial_success_with_kinematic_gate"
                    if require_nominal_success
                    else "trial_success_with_kinematic_gate"
                )
            )
        )
        print(
            f"{label}: accepted={accepted_successes}/"
            f"{panel_trials}, "
            f"{'MAX' if strict_panel else f'Q{config.kinematic_quantile:.2f}'}"
            f"(D_kin)={quantile_loss:.4f}"
            f"{' (diagnostic only)' if success_only or task_success_only else ''}, "
            f"criterion={pass_criterion}, "
            f"passed={passed}",
            flush=True,
        )
        evaluation_log.append({
            "label": label,
            "nominal_panel": nominal_panel,
            "success_only": success_only,
            "task_success_only": task_success_only,
            "strict_panel": strict_panel,
            "pass_criterion": pass_criterion,
            "accepted_successes": accepted_successes,
            "trials": panel_trials,
            "required_successes": panel_required_successes,
            "kinematic_quantile": config.kinematic_quantile,
            "quantile_soft_loss_ratio": quantile_loss,
            "maximum_soft_loss_ratio": config.maximum_soft_loss_ratio,
            "passed": passed,
            "trials_detail": details,
        })
        return passed, accepted_successes, quantile_loss

    def lower_discrete_bound(
        axis: str,
        value: int,
        levels: int = 1,
    ) -> int | None:
        axis_index = ROTATION_AXES.index(axis)
        lower_values = sorted({
            0,
            5,
            *(int(item) for item in config.axis_candidate_angles_deg[
                axis_index
            ]),
        }.difference({value}), reverse=True)
        lower_values = [item for item in lower_values if item < value]
        if levels <= 0:
            raise ValueError("levels must be positive")
        return (
            lower_values[levels - 1]
            if levels <= len(lower_values)
            else None
        )

    def measured_release_peak_deg(
        specs: list[CounterfactualTrialSpec],
        coordinate: tuple[object, ...],
    ) -> float | None:
        """Return the largest measured release for one signed coordinate.

        ``None`` is deliberately conservative: synthetic callers or a
        partially migrated cache without extrema must still try the candidate
        instead of incorrectly pruning it.
        """
        if len(coordinate) == 4:
            raw_subtask, raw_stage, raw_axis, raw_side = coordinate
            subtask_index = int(raw_subtask)
        else:
            raw_stage, raw_axis, raw_side = coordinate
            subtask_index = 0
        stage = str(raw_stage)
        axis_index = ROTATION_AXES.index(str(raw_axis))
        side = str(raw_side)
        peaks: list[float] = []
        for spec in specs:
            evaluation = cache[_trial_key(spec)].evaluation
            subtasks = evaluation.get(
                "sqp_subtask_stage_release_extrema_deg",
            )
            try:
                if isinstance(subtasks, list):
                    stages = subtasks[subtask_index]
                    value = stages[stage][side][axis_index]
                else:
                    stages = evaluation["sqp_stage_release_extrema_deg"]
                    value = stages[stage][side][axis_index]
                numeric = float(value)
            except (IndexError, KeyError, TypeError, ValueError):
                return None
            if np.isfinite(numeric):
                peaks.append(numeric)
        return max(peaks) if peaks else None

    def correct_joint_bounds(
        initial_bounds: object,
        coordinates: list[tuple[object, ...]],
        value_at: Callable[[object, tuple[object, ...]], int],
        replace_value: Callable[
            [object, tuple[object, ...], int], None
        ],
        specs_for_bounds: Callable[
            [object], list[CounterfactualTrialSpec]
        ],
        comparison_baseline: dict[int, CounterfactualTrialResult],
        label: str,
    ) -> tuple[
        object, list[CounterfactualTrialSpec], bool, int, float,
        list[dict[str, object]],
    ]:
        """Independently refine a copy of task bounds for each episode."""
        final_specs: list[CounterfactualTrialSpec] = []
        episode_refinements: list[dict[str, object]] = []
        all_passed = True
        total_successes = 0
        maximum_ratio = 0.0

        # Every episode starts from the same task-level bounds. Submit that
        # independent panel in one batch so ``--bs`` can parallelize the
        # expensive initial optimizer validation. The per-episode loop below
        # then reads these results from the cache and only performs dependent
        # refinements for episodes that fail.
        initial_specs = specs_for_bounds(initial_bounds)
        initial_by_seed = {spec.seed: spec for spec in initial_specs}
        missing_initial_seeds = [
            seed for seed in comparison_baseline
            if seed not in initial_by_seed
        ]
        if missing_initial_seeds:
            raise RuntimeError(
                f"{label} initial optimizer panel is missing seed(s): "
                f"{missing_initial_seeds}"
            )
        run_missing([
            initial_by_seed[seed] for seed in comparison_baseline
        ])

        for seed in comparison_baseline:
            current = copy.deepcopy(initial_bounds)
            history: list[dict[str, object]] = []

            def episode_specs(bounds: object) -> list[CounterfactualTrialSpec]:
                selected = [
                    spec for spec in specs_for_bounds(bounds)
                    if spec.seed == seed
                ]
                if len(selected) != 1:
                    raise RuntimeError(
                        f"{label} expected one optimizer spec for seed {seed}, "
                        f"found {len(selected)}",
                    )
                return selected

            def evaluate(
                bounds: object,
                iteration_label: str,
            ) -> tuple[list[CounterfactualTrialSpec], bool, int, float]:
                specs = episode_specs(bounds)
                passed, successes, ratio = execute_specs(
                    specs,
                    iteration_label,
                    strict_panel=True,
                    require_nominal_success=False,
                    comparison_baseline_by_seed=comparison_baseline,
                )
                return specs, passed, successes, ratio

            specs, passed, successes, worst_ratio = evaluate(
                current, f"{label} episode {seed} initial validation",
            )
            history.append({
                "iteration": 0,
                "reduced_coordinate": None,
                "passed": passed,
                "successes": successes,
                "trials": 1,
                "maximum_D_kin": worst_ratio,
                "bounds_deg": copy.deepcopy(current),
            })
            iteration = 0
            while not passed:
                candidate_inputs = []
                candidate_filter: list[dict[str, object]] = []
                reduction_depth = 0
                for depth in range(1, 6):
                    depth_inputs = []
                    depth_filter: list[dict[str, object]] = []
                    any_lower_bound = False
                    for coordinate in coordinates:
                        value = value_at(current, coordinate)
                        axis = str(coordinate[-2])
                        lowered = lower_discrete_bound(axis, value, depth)
                        if lowered is None:
                            continue
                        any_lower_bound = True
                        peak = measured_release_peak_deg(specs, coordinate)
                        effective = bool(
                            peak is None or peak + 1.0e-9 >= lowered
                        )
                        depth_filter.append({
                            "reduction_depth": depth,
                            "coordinate": list(coordinate),
                            "current_deg": value,
                            "candidate_deg": lowered,
                            "measured_peak_deg": peak,
                            "eligible": effective,
                        })
                        if not effective:
                            continue
                        candidate = copy.deepcopy(current)
                        replace_value(candidate, coordinate, lowered)
                        depth_inputs.append((
                            coordinate,
                            value,
                            lowered,
                            candidate,
                            episode_specs(candidate),
                        ))
                    candidate_filter.extend(depth_filter)
                    if depth_inputs:
                        candidate_inputs = depth_inputs
                        reduction_depth = depth
                        break
                    if not any_lower_bound:
                        break
                if not candidate_inputs:
                    raise RuntimeError(
                        f"{label} episode {seed} still fails after all "
                        "tolerance bounds reached zero",
                    )
                run_missing([
                    spec
                    for *_, candidate_specs in candidate_inputs
                    for spec in candidate_specs
                ])
                alternatives = []
                for (
                    coordinate, value, lowered, candidate, candidate_specs,
                ) in candidate_inputs:
                    candidate_passed, candidate_successes, candidate_ratio = (
                        execute_specs(
                            candidate_specs,
                            f"{label} episode {seed} candidate lower "
                            f"{'/'.join(map(str, coordinate))} "
                            f"{value}->{lowered}deg",
                            strict_panel=True,
                            require_nominal_success=False,
                            comparison_baseline_by_seed=comparison_baseline,
                        )
                    )
                    alternatives.append((
                        candidate_passed,
                        candidate_successes,
                        candidate_ratio,
                        coordinate,
                        value,
                        lowered,
                        candidate,
                        candidate_specs,
                    ))
                selected = max(
                    alternatives,
                    key=lambda item: (int(item[0]), item[1], -item[2]),
                )
                (
                    passed, successes, worst_ratio, coordinate, previous,
                    lowered, current, specs,
                ) = selected
                iteration += 1
                history.append({
                    "iteration": iteration,
                    "reduced_coordinate": list(coordinate),
                    "previous_deg": previous,
                    "selected_deg": lowered,
                    "passed": passed,
                    "successes": successes,
                    "trials": 1,
                    "maximum_D_kin": worst_ratio,
                    "release_filter_depth": reduction_depth,
                    "release_candidate_filter": candidate_filter,
                    "bounds_deg": copy.deepcopy(current),
                })
                print(
                    f"{label} episode {seed} correction {iteration}: lowered "
                    f"{'/'.join(map(str, coordinate))} "
                    f"{previous}->{lowered}deg; MAX(D_kin)={worst_ratio:.4f}",
                    flush=True,
                )

            final_specs.extend(specs)
            all_passed = all_passed and passed
            total_successes += successes
            maximum_ratio = max(maximum_ratio, worst_ratio)
            episode_refinements.append({
                "seed": seed,
                "episode_index": next((
                    record.episode_index
                    for record in dataset_episode_records
                    if record.seed == seed
                ), None),
                "passed": passed,
                "maximum_D_kin": worst_ratio,
                "task_level_initial_bounds_deg": copy.deepcopy(initial_bounds),
                "refined_bounds_deg": copy.deepcopy(current),
                "history": history,
            })

        return (
            copy.deepcopy(initial_bounds),
            final_specs,
            all_passed,
            total_successes,
            maximum_ratio,
            episode_refinements,
        )

    baseline_specs = [
        trial_spec(
            scene=config.scene,
            task=config.task,
            robot_uid=config.robot_uid,
            seed=seed,
            stage="pregrasp",
            axis="x",
            direction=1,
            angle_deg=0,
            maximum_frames=config.maximum_frames,
            target_rotation_tolerance_deg=config.target_rotation_tolerance_deg,
            controller_mode="sqp_specific",
        )
        for seed in seeds
    ]
    run_missing(baseline_specs)
    baseline_by_seed.update({
        spec.seed: cache[_trial_key(spec)]
        for spec in baseline_specs
    })
    baseline_passed, _, _ = execute_specs(
        baseline_specs,
        f"nominal {config.robot_uid}",
        nominal_panel=True,
        task_success_only=True,
    )
    if not baseline_passed:
        raise RuntimeError(
            "Nominal zero-perturbation panel does not reach the requested task "
            "success rate; tolerance annotation would be invalid. See printed "
            "hard-failure and trajectory diagnostics.",
        )

    def limits_from_bounds(
        bounds: dict[str, dict[str, dict[str, int]]],
    ) -> tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]],
        tuple[tuple[float, float, float], tuple[float, float, float]],
    ]:
        negative = tuple(
            tuple(float(bounds[stage][axis]["negative"])
                  for axis in ROTATION_AXES)
            for stage in COUNTERFACTUAL_STAGES
        )
        positive = tuple(
            tuple(float(bounds[stage][axis]["positive"])
                  for axis in ROTATION_AXES)
            for stage in COUNTERFACTUAL_STAGES
        )
        return negative, positive

    def effective_masks(
        negative: tuple[tuple[float, ...], tuple[float, ...]],
        positive: tuple[tuple[float, ...], tuple[float, ...]],
    ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return tuple(
            tuple(int(bool(stage_masks[stage][axis_index]) and (
                negative[stage_index][axis_index] > 0.0
                or positive[stage_index][axis_index] > 0.0
            )) for axis_index in range(3))
            for stage_index, stage in enumerate(COUNTERFACTUAL_STAGES)
        )  # type: ignore[return-value]

    empty_bounds: dict[str, dict[str, dict[str, int]]] = {
        stage: {
            axis: {"negative": 0, "positive": 0}
            for axis in ROTATION_AXES
        }
        for stage in COUNTERFACTUAL_STAGES
    }

    if len(config.subtask_stage_rotation_masks) > 1:
        subtask_definitions = config.subtask_stage_rotation_masks
        subtask_bounds = [
            {
                stage: {
                    axis: {"negative": 0, "positive": 0}
                    for axis in ROTATION_AXES
                }
                for stage in COUNTERFACTUAL_STAGES
            }
            for _ in subtask_definitions
        ]

        def long_limits(bounds=None):
            selected_bounds = subtask_bounds if bounds is None else bounds
            negative = tuple(
                tuple(
                    tuple(float(selected_bounds[index][stage][axis]["negative"])
                          for axis in ROTATION_AXES)
                    for stage in COUNTERFACTUAL_STAGES
                )
                for index in range(len(subtask_definitions))
            )
            positive = tuple(
                tuple(
                    tuple(float(selected_bounds[index][stage][axis]["positive"])
                          for axis in ROTATION_AXES)
                    for stage in COUNTERFACTUAL_STAGES
                )
                for index in range(len(subtask_definitions))
            )
            return negative, positive

        def long_effective_masks(negative, positive):
            return tuple(
                tuple(
                    tuple(
                        int(bool(masks[stage_index][axis_index]) and (
                            negative[subtask_index][stage_index][axis_index] > 0
                            or positive[subtask_index][stage_index][axis_index] > 0
                        ))
                        for axis_index in range(3)
                    )
                    for stage_index in range(2)
                )
                for subtask_index, (_, masks) in enumerate(
                    subtask_definitions,
                )
            )

        def search_long_stage(
            subtask_index: int,
            stage: str,
        ) -> dict[str, dict[str, int]]:
            label, masks = subtask_definitions[subtask_index]
            stage_index = COUNTERFACTUAL_STAGES.index(stage)
            entries = []
            for axis_index, axis in enumerate(ROTATION_AXES):
                if not masks[stage_index][axis_index]:
                    continue
                candidates = tuple(int(value) for value in (
                    config.axis_candidate_angles_deg[axis_index]
                ))
                for direction in (-1, 1):
                    entries.append((axis, direction, candidates))

            locked_negative, locked_positive = long_limits()
            locked_masks = long_effective_masks(
                locked_negative, locked_positive,
            )
            has_locked_release = any(
                value
                for subtask in locked_masks
                for stage_mask in subtask
                for value in stage_mask
            )

            def specs(
                axis: str,
                direction: int,
                angle: int,
            ) -> list[CounterfactualTrialSpec]:
                return [
                    trial_spec(
                        scene=config.scene,
                        task=config.task,
                        robot_uid=config.robot_uid,
                        seed=seed,
                        stage=stage,
                        subtask_index=subtask_index,
                        axis=axis,
                        direction=direction,
                        angle_deg=angle,
                        maximum_frames=config.maximum_frames,
                        target_rotation_tolerance_deg=(
                            config.target_rotation_tolerance_deg
                        ),
                        controller_mode=(
                            "hybrid_stage_release"
                            if has_locked_release else "sqp_specific"
                        ),
                        sqp_subtask_stage_rotation_masks=(
                            locked_masks if has_locked_release else ()
                        ),
                        sqp_subtask_stage_negative_limits_deg=(
                            locked_negative if has_locked_release else ()
                        ),
                        sqp_subtask_stage_positive_limits_deg=(
                            locked_positive if has_locked_release else ()
                        ),
                    )
                    for seed in seeds
                ]

            run_missing([
                spec
                for axis, direction, candidates in entries
                for spec in specs(axis, direction, candidates[1])
            ])
            middle_passed = {}
            for axis, direction, candidates in entries:
                passed, _, _ = execute_specs(
                    specs(axis, direction, candidates[1]),
                    f"subtask {subtask_index + 1} ({label}) {stage} "
                    f"{axis} {direction:+d} {candidates[1]}deg",
                    task_success_only=True,
                )
                middle_passed[(axis, direction)] = passed
            second_angles = {
                (axis, direction): (
                    candidates[2]
                    if middle_passed[(axis, direction)] else candidates[0]
                )
                for axis, direction, candidates in entries
            }
            run_missing([
                spec
                for axis, direction, _ in entries
                for spec in specs(
                    axis, direction, second_angles[(axis, direction)],
                )
            ])
            result = {
                axis: {"negative": 0, "positive": 0}
                for axis in ROTATION_AXES
            }
            for axis, direction, candidates in entries:
                second = second_angles[(axis, direction)]
                second_passed, _, _ = execute_specs(
                    specs(axis, direction, second),
                    f"subtask {subtask_index + 1} ({label}) {stage} "
                    f"{axis} {direction:+d} {second}deg",
                    task_success_only=True,
                )
                if middle_passed[(axis, direction)]:
                    boundary = candidates[2] if second_passed else candidates[1]
                elif second_passed:
                    boundary = candidates[0]
                else:
                    fallback_passed, _, _ = execute_specs(
                        specs(axis, direction, 5),
                        f"subtask {subtask_index + 1} ({label}) {stage} "
                        f"{axis} {direction:+d} 5deg fallback",
                        task_success_only=True,
                    )
                    boundary = 5 if fallback_passed else 0
                side = "negative" if direction < 0 else "positive"
                result[axis][side] = boundary
            return result

        sqp_specific_specs = [
            trial_spec(
                scene=config.scene,
                task=config.task,
                robot_uid=config.robot_uid,
                seed=seed,
                stage="pregrasp",
                subtask_index=0,
                axis="x",
                direction=1,
                angle_deg=0,
                maximum_frames=config.maximum_frames,
                target_rotation_tolerance_deg=(
                    config.target_rotation_tolerance_deg
                ),
                controller_mode="sqp_specific",
            )
            for seed in sqp_evaluation_seeds
        ]
        run_missing(sqp_specific_specs)
        optimizer_baseline = {
            spec.seed: cache[_trial_key(spec)] for spec in sqp_specific_specs
        }
        baseline_ok, baseline_successes, _ = execute_specs(
            sqp_specific_specs,
            "long-task optimizer simulation baseline",
            nominal_panel=True,
            success_only=True,
        )

        search_order = []
        progressive_locked_masks = {}
        for subtask_index in reversed(range(len(subtask_definitions))):
            for stage in ("postgrasp", "pregrasp"):
                label = subtask_definitions[subtask_index][0]
                search_order.append(
                    f"subtask_{subtask_index + 1}_{stage}",
                )
                subtask_bounds[subtask_index][stage] = search_long_stage(
                    subtask_index, stage,
                )
                print(
                    f"Locked subtask {subtask_index + 1} ({label}) "
                    f"{stage} bounds",
                    flush=True,
                )
                progressive_negative, progressive_positive = long_limits()
                progressive_masks = long_effective_masks(
                    progressive_negative, progressive_positive,
                )
                progressive_locked_masks[
                    f"subtask_{subtask_index + 1}_{stage}"
                ] = {
                    "released_masks": progressive_masks,
                }

        def long_value_at(
            bounds: object, coordinate: tuple[object, ...],
        ) -> int:
            subtask_index, stage, axis, side = coordinate
            return int(
                bounds[int(subtask_index)][str(stage)][str(axis)][str(side)]
            )  # type: ignore[index]

        def long_replace_value(
            bounds: object, coordinate: tuple[object, ...], value: int,
        ) -> None:
            subtask_index, stage, axis, side = coordinate
            bounds[int(subtask_index)][str(stage)][str(axis)][str(side)] = (
                int(value)
            )  # type: ignore[index]

        def long_specs_for_bounds(
            bounds: object,
        ) -> list[CounterfactualTrialSpec]:
            negative, positive = long_limits(bounds)
            masks = long_effective_masks(negative, positive)
            has_release = any(
                value for subtask in masks
                for stage_mask in subtask for value in stage_mask
            )
            return [
                trial_spec(
                    scene=config.scene,
                    task=config.task,
                    robot_uid=config.robot_uid,
                    seed=seed,
                    stage="pregrasp",
                    subtask_index=0,
                    axis="x",
                    direction=1,
                    angle_deg=0,
                    maximum_frames=config.maximum_frames,
                    target_rotation_tolerance_deg=(
                        config.target_rotation_tolerance_deg
                    ),
                    controller_mode=(
                        "sqp_release" if has_release else "sqp_specific"
                    ),
                    sqp_subtask_stage_rotation_masks=(
                        masks if has_release else ()
                    ),
                    sqp_subtask_stage_negative_limits_deg=(
                        negative if has_release else ()
                    ),
                    sqp_subtask_stage_positive_limits_deg=(
                        positive if has_release else ()
                    ),
                )
                for seed in sqp_evaluation_seeds
            ]

        long_coordinates = [
            (subtask_index, stage, axis, side)
            for subtask_index, (_, masks) in enumerate(subtask_definitions)
            for stage_index, stage in enumerate(COUNTERFACTUAL_STAGES)
            for axis_index, axis in enumerate(ROTATION_AXES)
            if masks[stage_index][axis_index]
            for side in ("negative", "positive")
        ]
        (
            corrected_subtask_bounds_object,
            release_specs,
            release_ok,
            release_successes,
            release_q,
            joint_correction_history,
        ) = correct_joint_bounds(
            subtask_bounds,
            long_coordinates,
            long_value_at,
            long_replace_value,
            long_specs_for_bounds,
            optimizer_baseline,
            "long-task joint optimizer",
        )
        subtask_bounds = corrected_subtask_bounds_object  # type: ignore[assignment]
        negative_limits, positive_limits = long_limits()
        final_masks = long_effective_masks(
            negative_limits, positive_limits,
        )

        subtask_annotations = []
        for index, (label, masks) in enumerate(subtask_definitions):
            signed = subtask_bounds[index]
            directional = {
                stage: [
                    float(signed[stage][axis][side])
                    for axis in ROTATION_AXES
                    for side in ("negative", "positive")
                ]
                for stage in COUNTERFACTUAL_STAGES
            }
            symmetric = {
                stage: [
                    float(min(
                        signed[stage][axis]["negative"],
                        signed[stage][axis]["positive"],
                    ))
                    for axis in ROTATION_AXES
                ]
                for stage in COUNTERFACTUAL_STAGES
            }
            subtask_annotations.append({
                "index": index,
                "label": label,
                "stage_rotation_masks": {
                    stage: list(masks[stage_index])
                    for stage_index, stage in enumerate(COUNTERFACTUAL_STAGES)
                },
                "signed_boundaries_deg": signed,
                "rotation_tolerance_bounds_deg": directional,
                "rotation_tolerance_bounds_rad": {
                    stage: np.radians(values).tolist()
                    for stage, values in directional.items()
                },
                "symmetric_rotation_tolerance_deg": symmetric,
                "symmetric_rotation_tolerance_rad": {
                    stage: np.radians(values).tolist()
                    for stage, values in symmetric.items()
                },
            })

        dataset_tolerance_export = (
            _export_dataset_tolerance_videos(
                config, dataset_episode_records, release_specs,
            )
            if config.save_dataset_tolerance_videos
            and dataset_episode_records
            else None
        )
        payload = {
            "schema_version": "16.0",
            "method": "task_single_axis_with_per_episode_refinement",
            "definition": (
                "search each long-task stage in reverse temporal order; "
                "during the current single-axis search, every later stage "
                "uses its already locked per-subtask SQP tolerance release; "
                "afterward independently refine a copy of those task-level "
                "bounds for each dataset episode without changing the "
                "task-level single-axis result or any other episode"
            ),
            "tolerance_release_measurement": (
                "running positive and negative XYZ maxima sampled throughout "
                "every subtask stage; joint correction skips reductions whose "
                "new bound remains above the measured directional maximum"
            ),
            "training_scene_id": config.training_scene_id,
            "training_task_id": config.training_task_id,
            "scene": config.scene,
            "task": config.task,
            "robot_uid": config.robot_uid,
            "robot_independent_annotation": True,
            "search": {
                **_search_config_record(config),
                "environment_randomization_probability": (
                    environment_randomization_probability
                ),
                "environment_routing_annotation_version": (
                    ENVIRONMENT_ROUTING_ANNOTATION_VERSION
                ),
                "case_seeds": list(seeds),
                "sqp_evaluation_seeds": list(sqp_evaluation_seeds),
                "sqp_evaluation_seed_source": sqp_evaluation_seed_source,
                "dataset_episode_count": len(dataset_episode_seeds),
                "required_successes_per_value": required_successes,
                "kinematic_weight_mapping": config.weight_mapping,
            },
            "rotation_tolerance_bounds_order": [
                "rx_negative", "rx_positive", "ry_negative", "ry_positive",
                "rz_negative", "rz_positive",
            ],
            "search_order": [
                *search_order,
                "per_episode_greedy_discrete_refinement",
            ],
            "subtasks": subtask_annotations,
            "subtask_signed_boundaries_deg": subtask_bounds,
            "task_level_single_axis_bounds_deg": subtask_bounds,
            "episode_refinements": joint_correction_history,
            "sqp_subtask_stage_rotation_masks": final_masks,
            "sqp_subtask_stage_negative_limits_deg": negative_limits,
            "sqp_subtask_stage_positive_limits_deg": positive_limits,
            "optimizer_simulations": {
                "baseline": {
                    "passed": baseline_ok,
                    "successes": baseline_successes,
                    "trials": len(sqp_specific_specs),
                },
                "progressive_locked_stage_masks": progressive_locked_masks,
                "joint_all_stages": {
                    "passed": release_ok,
                    "successes": release_successes,
                    "trials": len(release_specs),
                    "maximum_D_kin": release_q,
                    "pass_criterion": (
                        "every episode succeeds and every paired weighted "
                        "optimizer metric ratio is <= maximum_soft_loss_ratio"
                    ),
                    "correction": {
                        "mode": (
                            "independent_per_episode_greedy_signed_axis_reduction"
                        ),
                        "applied": any(
                            len(item["history"]) > 1
                            for item in joint_correction_history
                        ),
                        "episode_refinements": joint_correction_history,
                    },
                },
            },
            "evaluation_log": evaluation_log,
            "raw_trials_file": trials_path.name,
            **(
                {"dataset_tolerance_video_export": dataset_tolerance_export}
                if dataset_tolerance_export is not None else {}
            ),
        }
        _atomic_json(result_path, payload)
        print(
            f"Reverse-stage long-task tolerance annotation complete: "
            f"optimizer={release_successes}/{len(release_specs)}; "
            f"annotation={result_path}",
            flush=True,
        )
        return result_path

    def search_stage(
        stage: str,
        locked_postgrasp: dict[str, dict[str, int]] | None = None,
    ) -> dict[str, dict[str, int]]:
        """Search one stage; Pre-grasp trials release locked Post-grasp bounds."""
        entries: list[tuple[int, str, int, tuple[int, int, int]]] = []
        for axis_index, axis in enumerate(ROTATION_AXES):
            if not stage_masks[stage][axis_index]:
                continue
            candidates = tuple(
                int(value)
                for value in config.axis_candidate_angles_deg[axis_index]
            )
            for direction in (-1, 1):
                entries.append((axis_index, axis, direction, candidates))

        locked = {
            name: dict(values)
            for name, values in (locked_postgrasp or {}).items()
        }
        staged_bounds = {
            name: {
                axis: dict(values)
                for axis, values in axes.items()
            }
            for name, axes in empty_bounds.items()
        }
        if locked:
            staged_bounds["postgrasp"] = locked
        locked_negative, locked_positive = limits_from_bounds(staged_bounds)
        locked_masks = effective_masks(locked_negative, locked_positive)
        release_locked_post = stage == "pregrasp" and any(locked_masks[1])

        def specs(axis: str, direction: int, angle: int) -> list[CounterfactualTrialSpec]:
            return [
                trial_spec(
                    scene=config.scene,
                    task=config.task,
                    robot_uid=config.robot_uid,
                    seed=seed,
                    stage=stage,
                    axis=axis,
                    direction=direction,
                    angle_deg=angle,
                    maximum_frames=config.maximum_frames,
                    target_rotation_tolerance_deg=(
                        config.target_rotation_tolerance_deg
                    ),
                    controller_mode=(
                        "hybrid_stage_release"
                        if release_locked_post else "sqp_specific"
                    ),
                    sqp_stage_rotation_masks=(
                        locked_masks
                        if release_locked_post else ((0, 0, 0), (0, 0, 0))
                    ),
                    sqp_stage_negative_limits_deg=(
                        locked_negative
                        if release_locked_post else ((0.0, 0.0, 0.0),) * 2
                    ),
                    sqp_stage_positive_limits_deg=(
                        locked_positive
                        if release_locked_post else ((0.0, 0.0, 0.0),) * 2
                    ),
                )
                for seed in seeds
            ]

        run_missing([
            spec
            for _, axis, direction, candidates in entries
            for spec in specs(axis, direction, candidates[1])
        ])
        middle_passed: dict[tuple[str, int], bool] = {}
        for _, axis, direction, candidates in entries:
            passed, _, _ = execute_specs(
                specs(axis, direction, candidates[1]),
                f"single {stage} {axis} {direction:+d} {candidates[1]}deg",
                task_success_only=True,
            )
            middle_passed[(axis, direction)] = passed

        second_angles = {
            (axis, direction): (
                candidates[2]
                if middle_passed[(axis, direction)] else candidates[0]
            )
            for _, axis, direction, candidates in entries
        }
        run_missing([
            spec
            for _, axis, direction, _ in entries
            for spec in specs(axis, direction, second_angles[(axis, direction)])
        ])

        result = {
            axis: {"negative": 0, "positive": 0}
            for axis in ROTATION_AXES
        }
        for completed, (_, axis, direction, candidates) in enumerate(
            entries, start=1,
        ):
            second_angle = second_angles[(axis, direction)]
            second_passed, _, _ = execute_specs(
                specs(axis, direction, second_angle),
                f"single {stage} {axis} {direction:+d} {second_angle}deg",
                task_success_only=True,
            )
            if middle_passed[(axis, direction)]:
                boundary = candidates[2] if second_passed else candidates[1]
            elif second_passed:
                boundary = candidates[0]
            else:
                fallback_passed, _, _ = execute_specs(
                    specs(axis, direction, 5),
                    f"single {stage} {axis} {direction:+d} 5deg fallback",
                    task_success_only=True,
                )
                boundary = 5 if fallback_passed else 0
            side = "negative" if direction < 0 else "positive"
            result[axis][side] = boundary
            print(
                f"Discrete signed axis {completed}/{len(entries)}: "
                f"{stage} {axis} {direction:+d} -> {boundary}deg",
                flush=True,
            )
        return result

    # Reverse dependency order: establish Post-grasp first. Its corrected
    # result is then immutable input to every Pre-grasp search rollout.
    searched_bounds = {
        stage: {
            axis: {"negative": 0, "positive": 0}
            for axis in ROTATION_AXES
        }
        for stage in COUNTERFACTUAL_STAGES
    }
    searched_bounds["postgrasp"] = search_stage("postgrasp")

    sqp_specific_specs = [
        trial_spec(
            scene=config.scene,
            task=config.task,
            robot_uid=config.robot_uid,
            seed=seed,
            stage="pregrasp",
            axis="x",
            direction=1,
            angle_deg=0,
            maximum_frames=config.maximum_frames,
            target_rotation_tolerance_deg=config.target_rotation_tolerance_deg,
            controller_mode="sqp_specific",
        )
        for seed in sqp_evaluation_seeds
    ]
    run_missing(sqp_specific_specs)
    sqp_baseline_by_seed = {
        spec.seed: cache[_trial_key(spec)]
        for spec in sqp_specific_specs
    }
    sqp_specific_passed, sqp_specific_successes, _ = execute_specs(
        sqp_specific_specs,
        "optimizer simulation baseline",
        nominal_panel=True,
        success_only=True,
    )
    corrected_postgrasp = {
        axis: dict(values)
        for axis, values in searched_bounds["postgrasp"].items()
    }
    searched_bounds["pregrasp"] = search_stage(
        "pregrasp", corrected_postgrasp,
    )
    corrected_bounds = {
        "pregrasp": {
            axis: dict(values)
            for axis, values in searched_bounds["pregrasp"].items()
        },
        "postgrasp": corrected_postgrasp,
    }

    def standard_value_at(bounds: object, coordinate: tuple[object, ...]) -> int:
        stage, axis, side = map(str, coordinate)
        return int(bounds[stage][axis][side])  # type: ignore[index]

    def standard_replace_value(
        bounds: object, coordinate: tuple[object, ...], value: int,
    ) -> None:
        stage, axis, side = map(str, coordinate)
        bounds[stage][axis][side] = int(value)  # type: ignore[index]

    def standard_specs_for_bounds(
        bounds: object,
    ) -> list[CounterfactualTrialSpec]:
        negative, positive = limits_from_bounds(bounds)  # type: ignore[arg-type]
        masks = effective_masks(negative, positive)
        has_release = any(any(mask) for mask in masks)
        return [
            trial_spec(
                scene=config.scene,
                task=config.task,
                robot_uid=config.robot_uid,
                seed=seed,
                stage="pregrasp",
                axis="x",
                direction=1,
                angle_deg=0,
                maximum_frames=config.maximum_frames,
                target_rotation_tolerance_deg=(
                    config.target_rotation_tolerance_deg
                ),
                controller_mode=(
                    "sqp_release" if has_release else "sqp_specific"
                ),
                sqp_stage_rotation_masks=masks,
                sqp_stage_negative_limits_deg=negative,
                sqp_stage_positive_limits_deg=positive,
            )
            for seed in sqp_evaluation_seeds
        ]

    standard_coordinates = [
        (stage, axis, side)
        for stage in COUNTERFACTUAL_STAGES
        for axis_index, axis in enumerate(ROTATION_AXES)
        if stage_masks[stage][axis_index]
        for side in ("negative", "positive")
    ]
    (
        signed_bounds_object,
        joint_optimizer_specs,
        joint_optimizer_passed,
        joint_optimizer_successes,
        joint_optimizer_q,
        joint_correction_history,
    ) = correct_joint_bounds(
        corrected_bounds,
        standard_coordinates,
        standard_value_at,
        standard_replace_value,
        standard_specs_for_bounds,
        sqp_baseline_by_seed,
        "joint optimizer",
    )
    signed_bounds = signed_bounds_object  # type: ignore[assignment]
    negative_limits, positive_limits = limits_from_bounds(signed_bounds)
    final_masks = effective_masks(negative_limits, positive_limits)
    symmetric = {
        stage: [
            float(min(
                signed_bounds[stage][axis]["negative"],
                signed_bounds[stage][axis]["positive"],
            ))
            for axis in ROTATION_AXES
        ]
        for stage in COUNTERFACTUAL_STAGES
    }
    directional_bounds = {
        stage: [
            float(signed_bounds[stage][axis][side])
            for axis in ROTATION_AXES
            for side in ("negative", "positive")
        ]
        for stage in COUNTERFACTUAL_STAGES
    }

    def rollout_log(
        specs: list[CounterfactualTrialSpec],
    ) -> list[dict[str, object]]:
        return [
            {
                "seed": spec.seed,
                "spec": asdict(spec),
                "success": cache[_trial_key(spec)].success,
                "task_success": cache[_trial_key(spec)].task_success,
                "termination_reason": (
                    cache[_trial_key(spec)].termination_reason
                ),
                "hard_failure_reasons": list(
                    cache[_trial_key(spec)].hard_failure_reasons
                ),
                "joint_limit_diagnostics": (
                    cache[_trial_key(spec)].evaluation.get(
                        "joint_limit_diagnostics", [],
                    )
                ),
                "stage_endpoint_release_deg": (
                    cache[_trial_key(spec)].evaluation.get(
                        "sqp_stage_endpoint_release_deg",
                    )
                ),
                "subtask_stage_release_extrema_deg": (
                    cache[_trial_key(spec)].evaluation.get(
                        "sqp_subtask_stage_release_extrema_deg",
                    )
                ),
                "trajectory_kinematics": (
                    cache[_trial_key(spec)].trajectory_kinematics
                ),
                "optimized_10hz_trajectory_kinematics": (
                    cache[_trial_key(spec)].evaluation.get(
                        "optimized_10hz_trajectory_kinematics",
                    )
                ),
                "kinematic_evaluation_source": "optimized_10hz",
            }
            for spec in specs
        ]

    dataset_tolerance_export = (
        _export_dataset_tolerance_videos(
            config, dataset_episode_records, joint_optimizer_specs,
        )
        if config.save_dataset_tolerance_videos
        and dataset_episode_records
        else None
    )
    optimizer_simulations = {
        "baseline": {
            "passed": sqp_specific_passed,
            "successes": sqp_specific_successes,
            "trials": len(sqp_specific_specs),
            "rollouts": rollout_log(sqp_specific_specs),
        },
            "joint_pregrasp_correction": {
                "correction": {
                    "mode": (
                        "independent_per_episode_greedy_signed_axis_reduction"
                    ),
                    "applied": any(
                        len(item["history"]) > 1
                        for item in joint_correction_history
                    ),
                    "input_bounds_deg": corrected_bounds,
                    "task_level_output_bounds_deg": signed_bounds,
                    "episode_refinements": joint_correction_history,
                },
            "postgrasp_bounds_locked_deg": corrected_postgrasp,
            "passed": joint_optimizer_passed,
            "successes": joint_optimizer_successes,
            "trials": len(joint_optimizer_specs),
            "maximum_D_kin": joint_optimizer_q,
            "rollouts": rollout_log(joint_optimizer_specs),
        },
    }

    payload: dict[str, object] = {
        "schema_version": "16.0",
        "method": (
            "task_single_axis_with_per_episode_refinement"
        ),
        "definition": (
            "search Post-grasp single-axis bounds first, lock those bounds "
            "while searching Pre-grasp, then independently validate every "
            "dataset episode and greedily lower only that episode's copied "
            "bounds until task success and the 1.2x optimizer metric gate pass"
        ),
        "rotation_intervention": (
            "gripper end-effector target rotation vector is expressed in each "
            "stage-local tolerance frame and injected only into that stage's "
            "precompiled actions through the SO(3) exponential map; all "
            "later nominal base-frame increments remain unchanged and the "
            "object pose is not directly rotated"
        ),
        "orientation_reference": {
            "default_for_new_rollouts": "stage_relative_release",
            "legacy_cache_compatibility": (
                "existing records without orientation_reference telemetry "
                "remain readable and retain their original cache keys"
            ),
            "definition": (
                "capture physical and nominal rotations at stage handoff, "
                "transport the physical pose by nominal base-frame motion, "
                "and constrain each cycle in that stage-relative chart"
            ),
        },
        "tolerance_release_measurement": (
            "running positive and negative XYZ maxima sampled throughout "
            "every stage; joint correction skips reductions whose new bound "
            "remains above the measured directional maximum"
        ),
        "training_scene_id": config.training_scene_id,
        "training_task_id": config.training_task_id,
        "scene": config.scene,
        "task": config.task,
        "robot_uid": config.robot_uid,
        "robot_independent_annotation": True,
        "search": {
            **_search_config_record(config),
            "environment_randomization_probability": (
                environment_randomization_probability
            ),
            "environment_routing_annotation_version": (
                ENVIRONMENT_ROUTING_ANNOTATION_VERSION
            ),
            "case_seeds": list(seeds),
            "sqp_evaluation_seeds": list(sqp_evaluation_seeds),
            "sqp_evaluation_seed_source": sqp_evaluation_seed_source,
            "dataset_episode_count": len(dataset_episode_seeds),
            "seed_panels_disjoint": not bool(dataset_episode_seeds),
            "required_successes_per_value": required_successes,
            "kinematic_weight_mapping": config.weight_mapping,
            "kinematic_metric_source": (
                "optimized_10hz RangedIK/SQP joint_target trajectory; actual "
                "10 Hz execution metrics are retained for diagnostics only"
            ),
            "excluded_kinematic_metrics": [
                "mean_position_error_m", "mean_rotation_error_rad",
            ],
            "nominal_baseline": (
                "zero perturbation, paired by robot_uid and case seed"
            ),
            "parallel_execution": {
                "process_start_method": "spawn",
                "requested_workers": config.workers,
                "worker_cap": min(config.workers, os.cpu_count() or 1),
                "numeric_threads_per_worker": 1,
                "numeric_thread_environment": _NUMERIC_WORKER_THREAD_ENV,
            },
            "optimizer_reference": {
                "sqp_max_iterations": 20,
                "sqp_wall_clock_deadline": None,
                "orientation_reference_mode": "stage_relative_release",
                "ui_equivalent_arguments": [
                    "--sqp-max-iterations", "20",
                    "--sqp-max-time", "0",
                ],
            },
        },
        "hard_failure_policy": [
            "IK non-finite (rollout cannot continue)",
            "robot-table penetration beyond 3 mm",
            "robot self-collision penetration beyond 3 mm",
        ],
        "joint_limit_policy": (
            "diagnostic_only; joint-limit contact or small constraint "
            "violation never rejects or terminates a trial"
        ),
        "discrete_axis_candidates_deg": {
            axis: list(values)
            for axis, values in zip(
                ROTATION_AXES,
                config.axis_candidate_angles_deg,
                strict=True,
            )
        },
        "stage_rotation_masks": stage_masks,
        "search_order": [
            "postgrasp_single_axis",
            "pregrasp_single_axis_with_locked_postgrasp_release",
            "per_episode_greedy_discrete_refinement",
        ],
        "single_axis_searched_boundaries_deg": searched_bounds,
        "signed_boundaries_deg": signed_bounds,
        "task_level_single_axis_bounds_deg": signed_bounds,
        "episode_refinements": joint_correction_history,
        "rotation_tolerance_bounds_order": [
            "rx_negative", "rx_positive",
            "ry_negative", "ry_positive",
            "rz_negative", "rz_positive",
        ],
        "rotation_tolerance_bounds_deg": directional_bounds,
        "rotation_tolerance_bounds_rad": {
            stage: np.radians(values).tolist()
            for stage, values in directional_bounds.items()
        },
        "single_axis_symmetric_rotation_tolerance_deg": symmetric,
        "single_axis_search_direction": "both negative and positive",
        "single_axis_search_strategy": (
            "test the middle candidate first, then test only the upper "
            "candidate on pass or the lower candidate on failure"
        ),
        "maximum_panels_per_stage_axis_direction": 2,
        "single_axis_kinematic_metrics_in_pass_criterion": False,
        "single_axis_pass_criterion": "task_success_only",
        "joint_validation_pass_criterion": (
            "every episode succeeds and every paired weighted optimizer "
            "metric ratio is <= maximum_soft_loss_ratio"
        ),
        "postgrasp_locked_during_pregrasp_search": True,
        "optimizer_correction_default": (
            "independent_per_episode_greedy_single_signed_axis_reduction"
        ),
        "sqp_release_interval": (
            "full bilateral signed boundary interval on each released axis"
        ),
        "sqp_stage_negative_limits_deg": negative_limits,
        "sqp_stage_positive_limits_deg": positive_limits,
        "optimizer_simulations": optimizer_simulations,
        "evaluation_log": evaluation_log,
        "symmetric_rotation_tolerance_deg": symmetric,
        "symmetric_rotation_tolerance_rad": {
            stage: np.radians(values).tolist()
            for stage, values in symmetric.items()
        },
        "raw_trials_file": trials_path.name,
        **(
            {"dataset_tolerance_video_export": dataset_tolerance_export}
            if dataset_tolerance_export is not None else {}
        ),
    }
    _atomic_json(result_path, payload)
    print(
        f"Post-first tolerance annotation complete: "
        f"joint optimizer={joint_optimizer_successes}/"
        f"{len(joint_optimizer_specs)}; "
        f"annotation={result_path}",
        flush=True,
    )
    return result_path
