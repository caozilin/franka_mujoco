"""Executable task-tolerance annotation from full closed-loop trajectories."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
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
    BLOCK_TO_PLATE_TASK,
    STACK_COLORED_BLOCKS_TASK,
)
from ..tasks.planning.presets import PresetTaskExecutor
from .intervention import COUNTERFACTUAL_STAGES, ROTATION_AXES
from .kinematic import (
    KINEMATIC_METRIC_NAMES,
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from .runner import (
    CounterfactualTrialResult,
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)


DEFAULT_DISCRETE_ANGLES_DEG = (
    (10, 20, 30),
    (15, 30, 45),
    (20, 40, 60),
)


@dataclass(frozen=True)
class CounterfactualSearchConfig:
    scene: str = "Blocks"
    task: str = BLOCK_TO_PLATE_TASK
    robot_uid: str = "panda"
    trials_per_value: int = 5
    minimum_success_rate: float = 0.80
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
    kinematic_weights: tuple[float, float, float, float, float, float, float] = (
        50.0, 10.0, 0.7, 0.5, 0.3, 1.0, 0.1,
    )
    overall_coefficient_precision: float = 0.1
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
            if self.task == STACK_COLORED_BLOCKS_TASK:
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
        if not 0.0 <= self.minimum_success_rate <= 1.0:
            raise ValueError("minimum_success_rate must be in [0, 1]")
        if (
            len(self.axis_candidate_angles_deg) != 3
            or any(not values for values in self.axis_candidate_angles_deg)
            or any(
                angle <= 0 or angle > 180
                for values in self.axis_candidate_angles_deg
                for angle in values
            )
        ):
            raise ValueError(
                "axis_candidate_angles_deg requires three non-empty positive "
                "angle lists within 180 degrees",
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
            raise ValueError("kinematic_weights requires seven non-negative values")
        if not math.isclose(self.overall_coefficient_precision, 0.1):
            raise ValueError("overall_coefficient_precision is fixed at 0.1")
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
    while len(seeds) < config.trials_per_value:
        value = int(rng.integers(0, 2**32, dtype=np.uint32))
        if value not in seeds:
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
    """Annotate discrete signed bounds, then one full-task joint coefficient."""
    assert config.output_dir is not None
    output = config.output_dir
    trials_path = output / "counterfactual_trials.jsonl"
    result_path = output / "tolerance_annotation.json"
    cache = _load_trial_cache(trials_path)
    seeds = _case_seeds(config)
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
    signed_bounds: dict[str, dict[str, dict[str, int]]] = {
        stage: {axis: {} for axis in ROTATION_AXES}
        for stage in COUNTERFACTUAL_STAGES
    }
    evaluation_log: list[dict[str, object]] = []
    baseline_by_seed: dict[int, CounterfactualTrialResult] = {}

    def run_missing(specs: list[CounterfactualTrialSpec]) -> None:
        missing = [spec for spec in specs if _trial_key(spec) not in cache]
        if not missing:
            return
        if config.workers == 1:
            results = map(run_counterfactual_trial, missing)
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(config.workers, len(missing)),
                mp_context=context,
            ) as executor:
                results = executor.map(run_counterfactual_trial, missing)
        for result in results:
            cache[_trial_key(result.spec)] = result
            _append_trial(trials_path, result)

    def execute_specs(
        specs: list[CounterfactualTrialSpec],
        label: str,
        *,
        nominal_panel: bool = False,
    ) -> tuple[bool, int, float]:
        run_missing(specs)
        selected = [cache[_trial_key(spec)] for spec in specs]
        details: list[dict[str, object]] = []
        ratios: list[float] = []
        executable_successes = 0
        for result in selected:
            nominal = result if nominal_panel else baseline_by_seed[result.spec.seed]
            degradation = compare_trajectory_kinematics(
                TrajectoryKinematicMetrics.from_mapping(
                    nominal.trajectory_kinematics,
                ),
                TrajectoryKinematicMetrics.from_mapping(
                    result.trajectory_kinematics,
                ),
                config.weight_mapping,
            )
            ratio = degradation.weighted_loss_ratio
            ratios.append(ratio)
            nominal_ok = nominal.success
            executable = bool(
                nominal_ok
                and result.success
                and ratio <= config.maximum_soft_loss_ratio
            )
            executable_successes += int(executable)
            detail = {
                "seed": result.spec.seed,
                "nominal_success": nominal_ok,
                "task_success": result.task_success,
                "target_reached": result.target_reached,
                "hard_failure_reasons": list(result.hard_failure_reasons),
                "termination_reason": result.termination_reason,
                "trajectory_kinematics": result.trajectory_kinematics,
                "soft_degradation": degradation.as_dict(),
                "executable": executable,
            }
            details.append(detail)
            metrics = TrajectoryKinematicMetrics.from_mapping(
                result.trajectory_kinematics,
            )
            print(
                "  "
                f"seed={result.spec.seed} executable={executable} "
                f"task={result.task_success} target={result.target_reached} "
                f"hard={list(result.hard_failure_reasons) or '-'} "
                f"loss_ratio={ratio:.4f}/{config.maximum_soft_loss_ratio:.4f} "
                f"pos={metrics.mean_position_error_m:.6f}m "
                f"rot={metrics.mean_rotation_error_rad:.6f}rad "
                f"vel={metrics.mean_joint_velocity_rad_s:.4f} "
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
            executable_successes >= required_successes
            and quantile_loss <= config.maximum_soft_loss_ratio
        )
        print(
            f"{label}: executable={executable_successes}/"
            f"{config.trials_per_value}, "
            f"Q{config.kinematic_quantile:.2f}(D_kin)={quantile_loss:.4f}, "
            f"passed={passed}",
            flush=True,
        )
        evaluation_log.append({
            "label": label,
            "nominal_panel": nominal_panel,
            "executable_successes": executable_successes,
            "trials": config.trials_per_value,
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
    for stage in COUNTERFACTUAL_STAGES:
        for axis_index, axis in enumerate(ROTATION_AXES):
            if not stage_masks[stage][axis_index]:
                signed_bounds[stage][axis] = {
                    "negative": 0,
                    "positive": 0,
                }
                continue
            candidates = config.axis_candidate_angles_deg[axis_index]
            for direction in (-1, 1):
                passing: list[int] = []
                for angle in candidates:
                    passed, _, _ = execute_specs(
                        single_specs(stage, axis, direction, angle),
                        f"single {stage} {axis} {direction:+d} {angle}deg",
                    )
                    if passed:
                        passing.append(angle)
                boundary = max(passing, default=0)
                signed_bounds[stage][axis][
                    "negative" if direction < 0 else "positive"
                ] = boundary
                completed += 1
                print(
                    f"Discrete direction {completed}/{total_searches}: "
                    f"{stage} {axis} {direction:+d} -> {boundary}deg",
                    flush=True,
                )

    single_axis_symmetric = {
        stage: [
            min(
                signed_bounds[stage][axis]["negative"],
                signed_bounds[stage][axis]["positive"],
            )
            for axis in ROTATION_AXES
        ]
        for stage in COUNTERFACTUAL_STAGES
    }

    def signed_corners() -> list[dict[str, list[float]]]:
        active: list[tuple[str, int, tuple[float, ...]]] = []
        for stage in COUNTERFACTUAL_STAGES:
            for axis_index, axis in enumerate(ROTATION_AXES):
                negative = signed_bounds[stage][axis]["negative"]
                positive = signed_bounds[stage][axis]["positive"]
                if negative or positive:
                    active.append((
                        stage,
                        axis_index,
                        tuple(dict.fromkeys((-float(negative), float(positive)))),
                    ))
        if not active:
            return []
        corners: list[dict[str, list[float]]] = []
        for values in product(*(entry[2] for entry in active)):
            corner = {
                stage: [0.0, 0.0, 0.0]
                for stage in COUNTERFACTUAL_STAGES
            }
            for (stage, axis_index, _), value in zip(
                active, values, strict=True,
            ):
                corner[stage][axis_index] = value
            corners.append(corner)
        return corners

    base_corners = signed_corners()
    joint_validation_log: list[dict[str, object]] = []

    def scaled_corner(
        corner: dict[str, list[float]],
        coefficient: float,
    ) -> dict[str, list[float]]:
        return {
            stage: [
                round(value * coefficient, 6)
                for value in corner[stage]
            ]
            for stage in COUNTERFACTUAL_STAGES
        }

    def validate_coefficient(coefficient: float) -> bool:
        if not base_corners:
            return True
        all_passed = True
        for corner_index, base_corner in enumerate(base_corners, start=1):
            corner = scaled_corner(base_corner, coefficient)
            specs = [
                CounterfactualTrialSpec(
                    scene=config.scene,
                    task=config.task,
                    robot_uid=config.robot_uid,
                    seed=seed,
                    stage="joint",
                    axis="vector",
                    direction=1,
                    angle_deg=0,
                    maximum_frames=config.maximum_frames,
                    target_rotation_tolerance_deg=(
                        config.target_rotation_tolerance_deg
                    ),
                    pregrasp_rotation_vector_deg=tuple(corner["pregrasp"]),
                    postgrasp_rotation_vector_deg=tuple(corner["postgrasp"]),
                )
                for seed in seeds
            ]
            passed, successes, quantile_loss = execute_specs(
                specs,
                f"full-task k={coefficient:.1f} "
                f"corner={corner_index:02d}/{len(base_corners):02d}",
            )
            joint_validation_log.append({
                "coefficient": coefficient,
                "corner_index": corner_index,
                "corner_count": len(base_corners),
                "stage_vectors_deg": corner,
                "executable_successes": successes,
                "trials": config.trials_per_value,
                "quantile_soft_loss_ratio": quantile_loss,
                "passed": passed,
            })
            all_passed = all_passed and passed
        return all_passed

    if not base_corners or validate_coefficient(1.0):
        overall_coefficient = 1.0
    else:
        lower_tick = 0
        upper_tick = 10
        while upper_tick - lower_tick > 1:
            middle_tick = (lower_tick + upper_tick) // 2
            coefficient = middle_tick / 10.0
            if validate_coefficient(coefficient):
                lower_tick = middle_tick
            else:
                upper_tick = middle_tick
        overall_coefficient = lower_tick / 10.0

    executable_signed_bounds = {
        stage: {
            axis: {
                side: round(value * overall_coefficient, 6)
                for side, value in signed_bounds[stage][axis].items()
            }
            for axis in ROTATION_AXES
        }
        for stage in COUNTERFACTUAL_STAGES
    }
    symmetric = {
        stage: [
            round(value * overall_coefficient, 6)
            for value in single_axis_symmetric[stage]
        ]
        for stage in COUNTERFACTUAL_STAGES
    }

    payload: dict[str, object] = {
        "schema_version": "3.0",
        "method": "full_task_executable_kinematic_tolerance",
        "definition": (
            "P(S(delta)=1 and no hard kinematic failure)>=rho_s, and "
            "Q_beta(D_kin(tau_delta,tau_0))<=epsilon"
        ),
        "rotation_intervention": (
            "joint rotation vector is expressed in each fixed tolerance frame "
            "and applied once through the SO(3) exponential map"
        ),
        "scene": config.scene,
        "task": config.task,
        "robot_uid": config.robot_uid,
        "robot_independent_annotation": True,
        "search": {
            **asdict(config),
            "output_dir": str(output),
            "case_seeds": list(seeds),
            "required_successes_per_value": required_successes,
            "kinematic_weight_mapping": config.weight_mapping,
            "nominal_baseline": (
                "zero perturbation, paired by robot_uid and case seed"
            ),
        },
        "hard_failure_policy": [
            "IK non-finite or persistent non-convergence",
            "robot self-collision",
            "prohibited robot/environment collision from the task evaluator",
            "joint limit reached",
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
        "signed_boundaries_deg": signed_bounds,
        "stage_rotation_masks": stage_masks,
        "single_axis_symmetric_rotation_tolerance_deg": single_axis_symmetric,
        "same_stage_joint_validation": "skipped",
        "full_task_joint_coefficient": overall_coefficient,
        "full_task_joint_coefficient_precision": 0.1,
        "executable_signed_boundaries_deg": executable_signed_bounds,
        "joint_validation_log": joint_validation_log,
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
        f"Full-task executable coefficient={overall_coefficient:.1f}; "
        f"annotation={result_path}",
        flush=True,
    )
    return result_path
