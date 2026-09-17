"""Paired preset rollouts for legacy-SQP versus IPOPT migration checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..control.ranged_ik.objective import ObjectiveSettings
from ..policies.base import PolicyStep
from ..tolerance.oracle import TOLERANCE_MODE_OFF, TOLERANCE_MODES
from .catalog import (
    DatasetTaskSpec,
    benchmark_seed_plan,
    builtin_training_tasks_for_robot,
)
from .environment import (
    CONTROLLER_MODES,
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from .metrics import aggregate_episode_results
from .openpi_runner import WORKSPACE_BOUNDARY_GEOMETRY_TASKS
from .preset_handoff_runner import _preset_actions
from .runner import BenchmarkCase


@dataclass(frozen=True)
class OptimizerMigrationConfig:
    output_root: Path = Path("optimizer_migration_results")
    robot_uid: str = "panda"
    task_names: tuple[str, ...] = ()
    seeds_per_task: int = 1
    initial_seed: int = -1
    controller_modes: tuple[str, ...] = ("constrained_sqp", "ipopt")
    tolerance_mode: str = TOLERANCE_MODE_OFF
    tolerance_limit_deg: float | None = None
    workspace_boundary_factor: float | None = None
    maximum_steps: int | None = None
    record_media: bool = False
    loss_profile: str = "ranged"
    loss_weights: tuple[float, float, float] = (1.0, 0.0, 0.1)

    def __post_init__(self) -> None:
        if self.seeds_per_task <= 0:
            raise ValueError("seeds_per_task must be positive")
        if not self.controller_modes or any(
            mode not in CONTROLLER_MODES for mode in self.controller_modes
        ):
            raise ValueError("controller_modes must contain constrained_sqp/ipopt")
        if self.tolerance_mode not in TOLERANCE_MODES:
            raise ValueError("unknown tolerance_mode")
        if (
            self.tolerance_limit_deg is not None
            and (
                not np.isfinite(self.tolerance_limit_deg)
                or not 0.0 <= self.tolerance_limit_deg <= 180.0
            )
        ):
            raise ValueError("tolerance_limit_deg must be in [0, 180]")
        if (
            self.workspace_boundary_factor is not None
            and not 0.0 <= self.workspace_boundary_factor <= 2.0
        ):
            raise ValueError("workspace_boundary_factor must be in [0, 2]")
        if self.maximum_steps is not None and self.maximum_steps <= 0:
            raise ValueError("maximum_steps must be positive")
        if self.loss_profile not in (
            "ranged",
            "delta_q_squared_conditioning_safeguard",
        ):
            raise ValueError("unsupported optimizer migration loss profile")
        if len(self.loss_weights) != 3 or not all(
            np.isfinite(value) and value >= 0.0
            for value in self.loss_weights
        ):
            raise ValueError(
                "loss_weights must contain three non-negative values",
            )


def _objective_settings(config: OptimizerMigrationConfig) -> ObjectiveSettings:
    if config.loss_profile == "ranged":
        return ObjectiveSettings.reference_defaults()
    motion, acceleration, conditioning = config.loss_weights
    return ObjectiveSettings.delta_q_squared_conditioning_safeguard(
        motion_weight=motion,
        acceleration_weight=acceleration,
        conditioning_weight=conditioning,
    )


def geometry_training_tasks(config: OptimizerMigrationConfig) -> tuple[DatasetTaskSpec, ...]:
    tasks = tuple(
        task
        for task in builtin_training_tasks_for_robot(
            Path("datasets/v1"), config.robot_uid,
        )
        if task.directory.name in WORKSPACE_BOUNDARY_GEOMETRY_TASKS
    )
    if config.task_names:
        requested = set(config.task_names)
        tasks = tuple(task for task in tasks if task.directory.name in requested)
        missing = sorted(requested - {task.directory.name for task in tasks})
        if missing:
            raise ValueError("unknown geometry tasks: " + ", ".join(missing))
    return tasks


def _run_preset_episode(
    environment: MuJoCoVLABenchmarkEnvironment,
    case: BenchmarkCase,
) -> tuple[Any, dict[str, Any]]:
    environment.reset(case)
    actions = _preset_actions(environment, case.task, case.scene)
    last_phase = actions[-1].phase_override if actions else None
    terminated = False
    for frame_index in range(case.maximum_steps):
        if frame_index < len(actions):
            step = actions[frame_index]
            last_phase = step.phase_override
        else:
            step = PolicyStep(
                np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)),
                phase_override=last_phase,
            )
        _, terminated = environment.step(step)
        if terminated:
            break
    if not terminated:
        environment.mark_timeout()
    result = environment.result()
    optimizer = [frame["optimizer"] for frame in environment._frames]
    elapsed = np.asarray([item["elapsed_ms"] for item in optimizer], dtype=float)
    iterations = np.asarray(
        [item["iterations"] for item in optimizer], dtype=float,
    )
    manipulability = np.asarray(
        [item["manipulability"] for item in optimizer], dtype=float,
    )
    sigma_min_raw = np.asarray(
        [item["sigma_min_raw"] for item in optimizer], dtype=float,
    )
    sigma_min_normalized = np.asarray(
        [item["sigma_min_normalized"] for item in optimizer], dtype=float,
    )
    status_counts = Counter(str(item["status"]) for item in optimizer)
    longest_rejected_streak = 0
    rejected_streak = 0
    for item in optimizer:
        if item["publishable"]:
            rejected_streak = 0
        else:
            rejected_streak += 1
            longest_rejected_streak = max(
                longest_rejected_streak, rejected_streak,
            )
    return result, {
        "frames": len(optimizer),
        "publishable_frames": sum(bool(item["publishable"]) for item in optimizer),
        "rejected_frames": sum(not bool(item["publishable"]) for item in optimizer),
        "status_counts": dict(sorted(status_counts.items())),
        "latency_mean_ms": float(np.mean(elapsed)) if elapsed.size else 0.0,
        "latency_p50_ms": float(np.percentile(elapsed, 50)) if elapsed.size else 0.0,
        "latency_p95_ms": float(np.percentile(elapsed, 95)) if elapsed.size else 0.0,
        "latency_max_ms": float(np.max(elapsed)) if elapsed.size else 0.0,
        "latency_budget_exceeded_frames": int(np.sum(elapsed > 95.0)),
        "iterations_mean": (
            float(np.mean(iterations)) if iterations.size else 0.0
        ),
        "iterations_max": int(np.max(iterations)) if iterations.size else 0,
        "longest_rejected_streak": longest_rejected_streak,
        "mean_manipulability": (
            float(np.mean(manipulability)) if manipulability.size else 0.0
        ),
        "mean_sigma_min_raw": (
            float(np.mean(sigma_min_raw)) if sigma_min_raw.size else 0.0
        ),
        "minimum_sigma_min_raw": (
            float(np.min(sigma_min_raw)) if sigma_min_raw.size else 0.0
        ),
        "mean_sigma_min_normalized": (
            float(np.mean(sigma_min_normalized))
            if sigma_min_normalized.size else 0.0
        ),
        "minimum_sigma_min_normalized": (
            float(np.min(sigma_min_normalized))
            if sigma_min_normalized.size else 0.0
        ),
        "maximum_position_residual": max(
            (float(item["position_residual"]) for item in optimizer), default=0.0,
        ),
        "maximum_strict_rotation_residual": max(
            (float(item["strict_rotation_residual"]) for item in optimizer),
            default=0.0,
        ),
    }


def run_optimizer_migration_benchmark(
    config: OptimizerMigrationConfig,
) -> Path:
    tasks = geometry_training_tasks(config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_root = config.output_root / f"optimizer_migration_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    grouped_results: dict[str, list[Any]] = {
        mode: [] for mode in config.controller_modes
    }
    for task in tasks:
        seeds = benchmark_seed_plan(config.seeds_per_task, config.initial_seed)
        for seed_index, seed in enumerate(seeds):
            for mode in config.controller_modes:
                label = (
                    f"{task.directory.name}/seed_{seed_index:03d}_{seed}/{mode}"
                )
                environment = MuJoCoVLABenchmarkEnvironment(
                    BenchmarkEnvironmentConfig(
                        output_dir=run_root / label,
                        robot_uid=config.robot_uid,
                        width=640,
                        height=480,
                        tolerance_mode=config.tolerance_mode,
                        dataset_task_id=task.directory.name,
                        environment_randomization=False,
                        controller_mode=mode,
                        workspace_boundary_mode=(
                            "pre_boundary"
                            if config.workspace_boundary_factor is not None
                            else None
                        ),
                        workspace_boundary_distance_min=(
                            config.workspace_boundary_factor
                            if config.workspace_boundary_factor is not None
                            else 1.0
                        ),
                        workspace_boundary_distance_max=(
                            config.workspace_boundary_factor
                            if config.workspace_boundary_factor is not None
                            else 1.0
                        ),
                        record_media=config.record_media,
                        write_rollout=config.record_media,
                        objective_settings=_objective_settings(config),
                        oracle_tolerance_limit_rad=(
                            None
                            if config.tolerance_limit_deg is None
                            else np.radians(config.tolerance_limit_deg)
                        ),
                    ),
                )
                try:
                    result, optimizer = _run_preset_episode(
                        environment,
                        BenchmarkCase(
                            scene=task.scene,
                            task=task.task_id,
                            seed=seed,
                            instruction=task.instructions[
                                seed_index % len(task.instructions)
                            ],
                            maximum_steps=(
                                config.maximum_steps or task.maximum_steps
                            ),
                            replan_steps=1,
                        ),
                    )
                finally:
                    environment.close()
                grouped_results[mode].append(result)
                records.append({
                    "task": task.directory.name,
                    "seed": seed,
                    "controller_mode": mode,
                    "episode": result.as_dict(),
                    "optimizer": optimizer,
                })
                print(
                    f"{task.directory.name} seed={seed} backend={mode} "
                    f"success={result.success} frames={result.frames} "
                    f"p95={optimizer['latency_p95_ms']:.3f} ms",
                    flush=True,
                )
    payload = {
        "schema_version": "1.0",
        "configuration": asdict(config),
        "task_count": len(tasks),
        "episode_count": len(records),
        "summaries": {
            mode: aggregate_episode_results(results).as_dict()
            for mode, results in grouped_results.items()
        },
        "episodes": records,
    }
    payload["configuration"]["output_root"] = str(config.output_root)
    path = run_root / "summary.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


__all__ = (
    "OptimizerMigrationConfig",
    "geometry_training_tasks",
    "run_optimizer_migration_benchmark",
)
