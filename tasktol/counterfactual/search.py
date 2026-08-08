"""Executable task-tolerance annotation from full closed-loop trajectories."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import math
import multiprocessing
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np

from ..simulation.robots import get_robot_spec
from ..data.task_sets import resolve_training_task
from ..tasks import registered_tasks
from ..tasks.catalog import (
    POT_LID_TASKS,
    ROTATE_KNOB_TASK,
    pot_lid_task_spec,
)
from ..tolerance.annotations import (
    pot_lid_stage_rotation_masks,
    static_stage_rotation_masks,
)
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
    (15, 30, 45),
)


@dataclass(frozen=True)
class CounterfactualSearchConfig:
    scene: str = "geometry_plate_box_upright"
    task: str = "geometry_plate_box_upright"
    robot_uid: str = "panda"
    trials_per_value: int = 20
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
    maximum_soft_loss_ratio: float = 1.25
    kinematic_weights: tuple[float, float, float, float] = (
        0.15, 0.30, 0.30, 0.25,
    )
    output_dir: Path | None = None
    training_scene_id: str = field(init=False)
    training_task_id: str = field(init=False)

    def __post_init__(self) -> None:
        training_scene, training_task = resolve_training_task(
            self.scene, self.task,
        )
        object.__setattr__(self, "training_scene_id", training_scene.scene_id)
        object.__setattr__(self, "training_task_id", training_task.task_id)
        object.__setattr__(self, "scene", training_scene.runtime_scene)
        object.__setattr__(self, "task", training_task.runtime_task)
        get_robot_spec(self.robot_uid)
        if (
            self.task not in PresetTaskExecutor.task_names(self.scene)
            or (self.scene, self.task) not in registered_tasks()
        ):
            raise ValueError(
                "Counterfactual search requires a registered preset task: "
                f"scene={self.scene!r}, task={self.task!r}",
            )
        if self.stage_rotation_masks is None:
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

    @property
    def weight_mapping(self) -> dict[str, float]:
        return dict(zip(
            KINEMATIC_METRIC_NAMES,
            self.kinematic_weights,
            strict=True,
        ))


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
        postgrasp_error_bias_rad=tuple(
            payload.get("postgrasp_error_bias_rad", (0, 0, 0)),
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


def search_task_tolerance(config: CounterfactualSearchConfig) -> Path:
    """Search Post first, lock it for Pre search, and log optimizer simulations."""
    assert config.output_dir is not None
    output = config.output_dir
    trials_path = output / "counterfactual_trials.jsonl"
    result_path = output / "tolerance_annotation.json"
    cache = _load_trial_cache(trials_path)
    seeds = _case_seeds(config)
    sqp_evaluation_seeds = _sqp_evaluation_seeds(config, seeds)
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
        print(
            f"  launching {len(missing)} rollout(s) "
            f"with up to {min(config.workers, len(missing))} worker(s)",
            flush=True,
        )
        if config.workers == 1:
            results = map(run_counterfactual_trial, missing)
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(config.workers, len(missing)),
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
        comparison_baseline_by_seed: (
            dict[int, CounterfactualTrialResult] | None
        ) = None,
    ) -> tuple[bool, int, float]:
        panel_trials = len(specs)
        panel_required_successes = math.ceil(
            config.minimum_success_rate * panel_trials,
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
                    nominal_ok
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
            if "sqp_release_extrema_deg" in result.evaluation:
                detail["sqp_release_extrema_deg"] = result.evaluation[
                    "sqp_release_extrema_deg"
                ]
                detail["sqp_endpoint_release_deg"] = result.evaluation.get(
                    "sqp_endpoint_release_deg",
                )
                detail["sqp_instantaneous_release_extrema_deg"] = (
                    result.evaluation.get(
                        "sqp_instantaneous_release_extrema_deg",
                    )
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
        quantile_loss = _higher_quantile(ratios, config.kinematic_quantile)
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
                "nominal_and_trial_success"
                if success_only
                else "nominal_and_trial_success_with_kinematic_gate"
            )
        )
        print(
            f"{label}: accepted={accepted_successes}/"
            f"{panel_trials}, "
            f"Q{config.kinematic_quantile:.2f}(D_kin)={quantile_loss:.4f}"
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

    baseline_specs = [
        CounterfactualTrialSpec(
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
                CounterfactualTrialSpec(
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
                        if release_locked_post else "ranged"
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
    post_negative, post_positive = limits_from_bounds(searched_bounds)
    post_masks = effective_masks(post_negative, post_positive)

    sqp_specific_specs = [
        CounterfactualTrialSpec(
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
    post_optimizer_specs = [
        CounterfactualTrialSpec(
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
            controller_mode=(
                "sqp_release" if any(post_masks[1]) else "sqp_specific"
            ),
            sqp_stage_rotation_masks=((0, 0, 0), post_masks[1]),
            sqp_stage_negative_limits_deg=post_negative,
            sqp_stage_positive_limits_deg=post_positive,
        )
        for seed in sqp_evaluation_seeds
    ]
    run_missing(sqp_specific_specs + post_optimizer_specs)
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
    post_optimizer_passed, post_optimizer_successes, post_optimizer_q = execute_specs(
        post_optimizer_specs,
        "postgrasp optimizer correction simulation",
        success_only=True,
        comparison_baseline_by_seed=sqp_baseline_by_seed,
    )

    # Correction is deliberately a no-op placeholder. Future correction code
    # may replace these copied bounds using the simulation records above.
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
    negative_limits, positive_limits = limits_from_bounds(corrected_bounds)
    final_masks = effective_masks(negative_limits, positive_limits)
    joint_optimizer_specs = [
        CounterfactualTrialSpec(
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
            controller_mode=(
                "sqp_release"
                if any(any(mask) for mask in final_masks)
                else "sqp_specific"
            ),
            sqp_stage_rotation_masks=final_masks,
            sqp_stage_negative_limits_deg=negative_limits,
            sqp_stage_positive_limits_deg=positive_limits,
        )
        for seed in sqp_evaluation_seeds
    ]
    run_missing(joint_optimizer_specs)
    joint_optimizer_passed, joint_optimizer_successes, joint_optimizer_q = (
        execute_specs(
            joint_optimizer_specs,
            "joint optimizer correction simulation",
            success_only=True,
            comparison_baseline_by_seed=sqp_baseline_by_seed,
        )
    )
    # Pre-grasp correction is also an explicit no-op; Post-grasp remains locked.
    signed_bounds = corrected_bounds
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
                "release_extrema_deg": cache[_trial_key(spec)].evaluation.get(
                    "sqp_release_extrema_deg",
                ),
                "instantaneous_release_extrema_deg": (
                    cache[_trial_key(spec)].evaluation.get(
                        "sqp_instantaneous_release_extrema_deg",
                    )
                ),
                "endpoint_release_deg": cache[_trial_key(spec)].evaluation.get(
                    "sqp_endpoint_release_deg",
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

    optimizer_simulations = {
        "baseline": {
            "passed": sqp_specific_passed,
            "successes": sqp_specific_successes,
            "trials": len(sqp_specific_specs),
            "rollouts": rollout_log(sqp_specific_specs),
        },
        "postgrasp_correction": {
            "correction": {
                "mode": "disabled_passthrough",
                "applied": False,
                "input_bounds_deg": searched_bounds["postgrasp"],
                "output_bounds_deg": corrected_postgrasp,
            },
            "released_stage": "postgrasp",
            "passed": post_optimizer_passed,
            "successes": post_optimizer_successes,
            "trials": len(post_optimizer_specs),
            "paired_quantile_D_kin": post_optimizer_q,
            "rollouts": rollout_log(post_optimizer_specs),
        },
        "joint_pregrasp_correction": {
            "correction": {
                "mode": "disabled_passthrough",
                "applied": False,
                "input_bounds_deg": searched_bounds["pregrasp"],
                "output_bounds_deg": signed_bounds["pregrasp"],
            },
            "postgrasp_bounds_locked_deg": corrected_postgrasp,
            "passed": joint_optimizer_passed,
            "successes": joint_optimizer_successes,
            "trials": len(joint_optimizer_specs),
            "paired_quantile_D_kin": joint_optimizer_q,
            "rollouts": rollout_log(joint_optimizer_specs),
        },
    }

    payload: dict[str, object] = {
        "schema_version": "11.0",
        "method": (
            "postgrasp_first_locked_dependency_counterfactual_annotation"
        ),
        "definition": (
            "search Post-grasp single-axis bounds first, run a Post-only "
            "optimizer correction simulation, lock the corrected Post-grasp "
            "bounds while searching Pre-grasp, then run a joint optimizer "
            "correction simulation for Pre-grasp"
        ),
        "rotation_intervention": (
            "gripper end-effector target rotation vector is expressed in each "
            "fixed tolerance frame and applied once through the SO(3) "
            "exponential map; object pose is not directly rotated"
        ),
        "training_scene_id": config.training_scene_id,
        "training_task_id": config.training_task_id,
        "scene": config.scene,
        "task": config.task,
        "robot_uid": config.robot_uid,
        "robot_independent_annotation": True,
        "search": {
            **asdict(config),
            "output_dir": str(output),
            "case_seeds": list(seeds),
            "sqp_evaluation_seeds": list(sqp_evaluation_seeds),
            "seed_panels_disjoint": True,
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
        },
        "hard_failure_policy": [
            "IK non-finite or persistent non-convergence",
            "robot self-collision",
            "prohibited robot/environment collision from the task evaluator",
            "robot stagnation while Cartesian error remains",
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
            "postgrasp_optimizer_correction_simulation",
            "pregrasp_single_axis_with_locked_postgrasp_release",
            "joint_optimizer_correction_simulation",
        ],
        "single_axis_searched_boundaries_deg": searched_bounds,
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
        "single_axis_search_direction": "both negative and positive",
        "single_axis_search_strategy": (
            "test the middle candidate first, then test only the upper "
            "candidate on pass or the lower candidate on failure"
        ),
        "maximum_panels_per_stage_axis_direction": 2,
        "single_axis_kinematic_metrics_in_pass_criterion": False,
        "single_axis_pass_criterion": "task_success_only",
        "postgrasp_locked_during_pregrasp_search": True,
        "optimizer_correction_default": "disabled_passthrough",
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
    }
    _atomic_json(result_path, payload)
    print(
        f"Post-first tolerance annotation complete: "
        f"Post optimizer={post_optimizer_successes}/"
        f"{len(post_optimizer_specs)}, joint optimizer="
        f"{joint_optimizer_successes}/{len(joint_optimizer_specs)}; "
        f"annotation={result_path}",
        flush=True,
    )
    return result_path
