"""Executable task-tolerance annotation from full closed-loop trajectories."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np

from ..simulation.robots import get_robot_spec
from ..tasks import registered_tasks
from ..tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    POT_LID_TASKS,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
    pot_lid_task_spec,
)
from ..tolerance.annotations import (
    LYING_CYLINDER_STAGE_ROTATION_MASKS,
    UPRIGHT_CYLINDER_SCENES,
    UPRIGHT_CYLINDER_STAGE_ROTATION_MASKS,
    lying_cylinder_stage_rotation_masks,
    pot_lid_stage_rotation_masks,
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
    (15, 30, 45),
    (15, 30, 45),
)


@dataclass(frozen=True)
class CounterfactualSearchConfig:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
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
    kinematic_weights: tuple[float, float, float, float, float, float] = (
        50.0, 10.0, 0.5, 0.3, 1.0, 0.1,
    )
    output_dir: Path | None = None

    def __post_init__(self) -> None:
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
            if self.scene in LYING_CYLINDER_STAGE_ROTATION_MASKS:
                masks = lying_cylinder_stage_rotation_masks(self.scene)
            elif self.task == BALL_TO_PLATE_TASK:
                masks = ((1, 1, 1), (1, 1, 1))
            elif self.task in POT_LID_TASKS:
                masks = pot_lid_stage_rotation_masks(
                    pot_lid_task_spec(self.task)[0],
                )
            elif self.task == STACK_COLORED_BLOCKS_TASK:
                masks = ((0, 1, 0), (0, 0, 0))
            elif self.task == ROTATE_KNOB_TASK:
                masks = ((0, 1, 0), (0, 0, 0))
            else:
                masks = (
                    ((1, 1, 0), (0, 0, 1))
                    if (
                        self.scene == "Adjust Bottle"
                        and self.task == ADJUST_BOTTLE_TASK
                    )
                    else ((0, 1, 0), (0, 0, 1))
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
            raise ValueError("kinematic_weights requires six non-negative values")
        if self.output_dir is None:
            object.__setattr__(
                self,
                "output_dir",
                Path("datasets")
                / self.robot_uid
                / _task_output_name(self.scene, self.task),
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


def _task_output_name(scene: str, task: str) -> str:
    text = f"{scene}_{task}".lower()
    return "_".join(
        token for token in "".join(
            character if character.isalnum() else " "
            for character in text
        ).split()
        if token
    )


def _case_seeds(config: CounterfactualSearchConfig) -> tuple[int, ...]:
    rng = np.random.default_rng(config.search_seed)
    seeds: list[int] = []
    while len(seeds) < config.sqp_evaluation_trials:
        value = int(rng.integers(0, 2**32, dtype=np.uint32))
        if value not in seeds:
            seeds.append(value)
    return tuple(seeds)


def _sqp_evaluation_seeds(
    config: CounterfactualSearchConfig,
    excluded: tuple[int, ...],
) -> tuple[int, ...]:
    """Draw a reproducible held-out seed panel for post-search SQP rollouts."""
    rng = np.random.default_rng(np.random.SeedSequence((
        int(config.search_seed),
        0x535150,  # "SQP"
    )))
    blocked = set(excluded)
    seeds: list[int] = []
    while len(seeds) < config.trials_per_value:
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
    """Search bilateral axes, then run the held-out 2x2 controller ablation."""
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
        executable_successes = 0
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
            executable = bool(
                nominal_ok
                and result.success
                and (
                    success_only
                    or ratio <= config.maximum_soft_loss_ratio
                )
            )
            executable_successes += int(executable)
            detail = {
                "seed": result.spec.seed,
                "spec": asdict(result.spec),
                "selected_direction": result.spec.direction,
                "stage": result.spec.stage,
                "axis": result.spec.axis,
                "nominal_success": nominal_ok,
                "task_success": result.task_success,
                "target_reached": result.target_reached,
                "hard_failure_reasons": list(result.hard_failure_reasons),
                "termination_reason": result.termination_reason,
                "trajectory_kinematics": result.trajectory_kinematics,
                "optimized_10hz_trajectory_kinematics": (
                    result.evaluation.get(
                        "optimized_10hz_trajectory_kinematics",
                    )
                ),
                "kinematic_evaluation_source": "optimized_10hz",
                "soft_degradation": degradation.as_dict(),
                "executable": executable,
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
                f"seed={result.spec.seed} executable={executable} "
                f"task={result.task_success} target={result.target_reached} "
                f"hard={list(result.hard_failure_reasons) or '-'} "
                f"loss_ratio={ratio:.4f}/{config.maximum_soft_loss_ratio:.4f} "
                f"pos={metrics.mean_position_error_m:.6f}m "
                f"rot={metrics.mean_rotation_error_rad:.6f}rad "
                f"acc={metrics.mean_joint_acceleration_rad_s2:.4f} "
                f"jerk={metrics.mean_joint_jerk_rad_s3:.4f} "
                f"manip={metrics.mean_manipulability:.6f} "
                f"joint_move={metrics.total_joint_movement_rad:.4f}",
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
            executable_successes >= panel_required_successes
            and (
                success_only
                or quantile_loss <= config.maximum_soft_loss_ratio
            )
        )
        print(
            f"{label}: executable={executable_successes}/"
            f"{panel_trials}, "
            f"Q{config.kinematic_quantile:.2f}(D_kin)={quantile_loss:.4f}"
            f"{' (diagnostic only)' if success_only else ''}, "
            f"passed={passed}",
            flush=True,
        )
        evaluation_log.append({
            "label": label,
            "nominal_panel": nominal_panel,
            "success_only": success_only,
            "executable_successes": executable_successes,
            "trials": panel_trials,
            "required_successes": panel_required_successes,
            "kinematic_quantile": config.kinematic_quantile,
            "quantile_soft_loss_ratio": quantile_loss,
            "maximum_soft_loss_ratio": config.maximum_soft_loss_ratio,
            "passed": passed,
            "trials_detail": details,
        })
        return passed, executable_successes, quantile_loss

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
        success_only=True,
    )
    if not baseline_passed:
        raise RuntimeError(
            "Nominal zero-perturbation panel is not executable at the requested "
            "success rate; tolerance annotation would be invalid. See printed "
            "hard-failure and trajectory diagnostics.",
        )

    def single_specs(
        stage: str,
        axis: str,
        direction: int,
        angle: int,
    ) -> list[CounterfactualTrialSpec]:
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
            )
            for seed in seeds
        ]

    total_searches = sum(
        int(enabled)
        for mask in stage_masks.values()
        for enabled in mask
    ) * 2
    completed = 0
    search_entries: list[tuple[str, int, str, int, tuple[int, int, int]]] = []
    for stage in COUNTERFACTUAL_STAGES:
        for axis_index, axis in enumerate(ROTATION_AXES):
            if not stage_masks[stage][axis_index]:
                continue
            for direction in (-1, 1):
                candidates = tuple(
                    int(value)
                    for value in config.axis_candidate_angles_deg[axis_index]
                )
                search_entries.append((
                    stage, axis_index, axis, direction, candidates,
                ))

    # With exactly three ordered candidates, starting at the middle requires
    # only one additional panel: upper if the middle passes, lower otherwise.
    run_missing([
        spec
        for stage, _, axis, direction, candidates in search_entries
        for spec in single_specs(stage, axis, direction, candidates[1])
    ])
    middle_passed: dict[tuple[str, str, int], bool] = {}
    for stage, _, axis, direction, candidates in search_entries:
        passed, _, _ = execute_specs(
            single_specs(stage, axis, direction, candidates[1]),
            f"single {stage} {axis} {direction:+d} {candidates[1]}deg",
            success_only=True,
        )
        middle_passed[(stage, axis, direction)] = passed

    second_angles = {
        (stage, axis, direction): (
            candidates[2]
            if middle_passed[(stage, axis, direction)] else candidates[0]
        )
        for stage, _, axis, direction, candidates in search_entries
    }
    run_missing([
        spec
        for stage, _, axis, direction, _ in search_entries
        for spec in single_specs(
            stage, axis, direction,
            second_angles[(stage, axis, direction)],
        )
    ])

    signed_bounds: dict[str, dict[str, dict[str, int]]] = {
        stage: {
            axis: {"negative": 0, "positive": 0}
            for axis in ROTATION_AXES
        }
        for stage in COUNTERFACTUAL_STAGES
    }
    for stage, _, axis, direction, candidates in search_entries:
        second_angle = second_angles[(stage, axis, direction)]
        second_passed, _, _ = execute_specs(
            single_specs(stage, axis, direction, second_angle),
            f"single {stage} {axis} {direction:+d} {second_angle}deg",
            success_only=True,
        )
        if middle_passed[(stage, axis, direction)]:
            boundary = candidates[2] if second_passed else candidates[1]
        elif second_passed:
            boundary = candidates[0]
        else:
            # The middle failed and the lowest discrete candidate also
            # failed.  Try a 5 deg fallback before declaring the bound
            # unsuppressible.  This keeps sub-zero reported boundaries
            # from silently collapsing the ranged task to a SPECIFIC
            # task at the cost of one extra eval per failing axis.
            fallback_passed, _, _ = execute_specs(
                single_specs(stage, axis, direction, 5),
                f"single {stage} {axis} {direction:+d} 5deg fallback",
                success_only=True,
            )
            boundary = 5 if fallback_passed else 0
        side = "negative" if direction < 0 else "positive"
        signed_bounds[stage][axis][side] = boundary
        completed += 1
        print(
            f"Discrete signed axis {completed}/{total_searches}: "
            f"{stage} {axis} {direction:+d} -> {boundary}deg",
            flush=True,
        )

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
    negative_limits = tuple(
        tuple(float(signed_bounds[stage][axis]["negative"])
              for axis in ROTATION_AXES)
        for stage in COUNTERFACTUAL_STAGES
    )
    positive_limits = tuple(
        tuple(float(signed_bounds[stage][axis]["positive"])
              for axis in ROTATION_AXES)
        for stage in COUNTERFACTUAL_STAGES
    )
    ranged_specific_specs = [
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
        for seed in sqp_evaluation_seeds
    ]
    ranged_release_specs = [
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
            controller_mode="ranged_release",
            sqp_stage_rotation_masks=config.stage_rotation_masks,
            sqp_stage_negative_limits_deg=negative_limits,
            sqp_stage_positive_limits_deg=positive_limits,
        )
        for seed in sqp_evaluation_seeds
    ]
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
    sqp_release_specs = [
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
            controller_mode="sqp_release",
            sqp_stage_rotation_masks=config.stage_rotation_masks,
            sqp_stage_negative_limits_deg=negative_limits,
            sqp_stage_positive_limits_deg=positive_limits,
        )
        for seed in sqp_evaluation_seeds
    ]
    run_missing(
        ranged_specific_specs
        + ranged_release_specs
        + sqp_specific_specs
        + sqp_release_specs
    )
    ranged_baseline_by_seed = {
        spec.seed: cache[_trial_key(spec)]
        for spec in ranged_specific_specs
    }
    baseline_by_seed.update(ranged_baseline_by_seed)
    ranged_specific_passed, ranged_specific_successes, _ = execute_specs(
        ranged_specific_specs,
        "held-out RangedIK specific",
        nominal_panel=True,
        success_only=True,
    )
    if not ranged_specific_passed:
        raise RuntimeError(
            "Held-out RangedIK Specific panel is below the requested success "
            "rate; paired tolerance evaluation is invalid.",
        )
    ranged_release_passed, ranged_release_successes, ranged_release_q = (
        execute_specs(
            ranged_release_specs,
            "held-out RangedIK bilateral release",
            success_only=True,
            comparison_baseline_by_seed=ranged_baseline_by_seed,
        )
    )
    sqp_baseline_by_seed = {
        spec.seed: cache[_trial_key(spec)]
        for spec in sqp_specific_specs
    }
    sqp_specific_passed, sqp_specific_successes, _ = execute_specs(
        sqp_specific_specs,
        "held-out SQP specific",
        nominal_panel=True,
        success_only=True,
    )
    if not sqp_specific_passed:
        raise RuntimeError(
            "Held-out SQP Specific panel is below the requested success rate; "
            "paired tolerance evaluation is invalid.",
        )
    sqp_release_passed, sqp_release_successes, sqp_release_q = execute_specs(
        sqp_release_specs,
        "held-out SQP bilateral release",
        success_only=True,
        comparison_baseline_by_seed=sqp_baseline_by_seed,
    )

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

    evaluation_matrix = {
        "ranged_ik": {
            "specific": {
                "passed": ranged_specific_passed,
                "successes": ranged_specific_successes,
                "trials": len(ranged_specific_specs),
                "rollouts": rollout_log(ranged_specific_specs),
            },
            "release": {
                "passed": ranged_release_passed,
                "successes": ranged_release_successes,
                "trials": len(ranged_release_specs),
                "paired_quantile_D_kin": ranged_release_q,
                "rollouts": rollout_log(ranged_release_specs),
            },
        },
        "sqp": {
            "specific": {
                "passed": sqp_specific_passed,
                "successes": sqp_specific_successes,
                "trials": len(sqp_specific_specs),
                "rollouts": rollout_log(sqp_specific_specs),
            },
            "release": {
                "passed": sqp_release_passed,
                "successes": sqp_release_successes,
                "trials": len(sqp_release_specs),
                "paired_quantile_D_kin": sqp_release_q,
                "rollouts": rollout_log(sqp_release_specs),
            },
        },
    }
    sqp_rollout_log = evaluation_matrix["sqp"]["release"]["rollouts"]

    payload: dict[str, object] = {
        "schema_version": "9.0",
        "method": (
            "bilateral_axis_search_then_held_out_controller_release_ablation"
        ),
        "definition": (
            "single-axis boundaries require the configured success rate on "
            "the search seed panel; the resulting bilateral bounds are then "
            "evaluated on independent held-out seeds in a 2x2 matrix: "
            "RangedIK/SQP by Specific/released tolerance"
        ),
        "rotation_intervention": (
            "gripper end-effector target rotation vector is expressed in each "
            "fixed tolerance frame and applied once through the SO(3) "
            "exponential map; object pose is not directly rotated"
        ),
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
            "nominal_baseline": (
                "zero perturbation, paired by robot_uid and case seed"
            ),
        },
        "hard_failure_policy": [
            "IK non-finite or persistent non-convergence",
            "robot self-collision",
            "prohibited robot/environment collision from the task evaluator",
            "joint limit violation beyond the physical range",
            "robot stagnation while Cartesian error remains",
        ],
        "discrete_axis_candidates_deg": {
            axis: list(values)
            for axis, values in zip(
                ROTATION_AXES,
                config.axis_candidate_angles_deg,
                strict=True,
            )
        },
        "stage_rotation_masks": stage_masks,
        "signed_boundaries_deg": signed_bounds,
        "single_axis_symmetric_rotation_tolerance_deg": symmetric,
        "single_axis_search_direction": "both negative and positive",
        "single_axis_search_strategy": (
            "test the middle candidate first, then test only the upper "
            "candidate on pass or the lower candidate on failure"
        ),
        "maximum_panels_per_stage_axis_direction": 2,
        "single_axis_kinematic_metrics_in_pass_criterion": False,
        "full_task_joint_validation": "removed",
        "sqp_release_interval": (
            "full bilateral signed boundary interval on each released axis"
        ),
        "sqp_stage_negative_limits_deg": negative_limits,
        "sqp_stage_positive_limits_deg": positive_limits,
        "evaluation_rollouts_per_seed": 4,
        "controller_tolerance_evaluation": evaluation_matrix,
        "sqp_rollouts_per_seed": 1,
        "sqp_rollout_passed": sqp_release_passed,
        "sqp_rollout_successes": sqp_release_successes,
        "sqp_rollout_trials": config.sqp_evaluation_trials,
        "sqp_rollout_required_successes": math.ceil(
            config.minimum_success_rate * config.sqp_evaluation_trials,
        ),
        "sqp_rollout_quantile_soft_loss_ratio_diagnostic": sqp_release_q,
        "sqp_rollout_log": sqp_rollout_log,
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
        f"Held-out 2x2 controller/tolerance evaluation complete: "
        f"RangedIK specific={ranged_specific_successes}/"
        f"{config.sqp_evaluation_trials}, "
        f"RangedIK release={ranged_release_successes}/"
        f"{config.sqp_evaluation_trials}, "
        f"SQP specific={sqp_specific_successes}/"
        f"{config.sqp_evaluation_trials}, "
        f"SQP release={sqp_release_successes}/"
        f"{config.sqp_evaluation_trials}; "
        f"annotation={result_path}",
        flush=True,
    )
    return result_path
