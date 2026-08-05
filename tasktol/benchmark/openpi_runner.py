"""Batch orchestration for an OpenPI websocket policy and MuJoCo benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy
from .catalog import benchmark_seed_plan, resolve_dataset_task
from .environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from .metrics import BenchmarkEpisodeResult, aggregate_episode_results
from .runner import BenchmarkCase, BenchmarkRunner
from ..tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODES,
)
from ..simulation.robots import get_robot_spec


@dataclass(frozen=True)
class OpenPIBenchmarkConfig:
    task: str
    count: int
    robot_uid: str = "panda"
    dataset_root: Path = Path("datasets")
    output_root: Path = Path("benchmark_results")
    seed: int = -1
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None
    maximum_steps: int | None = None
    replan_steps: int = 10
    tolerance_mode: str = TOLERANCE_MODE_OFF
    environment_randomization: bool = True
    controller_mode: str = "ranged"
    placement_difficulty: float = 0.0
    reachability_map_dir: Path | None = None

    def __post_init__(self) -> None:
        get_robot_spec(self.robot_uid)
        if self.count <= 0:
            raise ValueError("count must be positive")
        if self.maximum_steps is not None and self.maximum_steps <= 0:
            raise ValueError("maximum_steps must be positive")
        if self.replan_steps <= 0:
            raise ValueError("replan_steps must be positive")
        if self.tolerance_mode not in TOLERANCE_MODES:
            raise ValueError(f"Unknown tolerance mode: {self.tolerance_mode}")
        if self.controller_mode not in {"ranged", "block_sqp"}:
            raise ValueError(f"Unknown controller: {self.controller_mode}")
        if not 0.0 <= self.placement_difficulty <= 1.0:
            raise ValueError("placement_difficulty must be in [0, 1]")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _write_summary(
    path: Path,
    *,
    config: OpenPIBenchmarkConfig,
    task: Any,
    seeds: tuple[int, ...],
    policy_metadata: dict[str, Any],
    results: list[BenchmarkEpisodeResult],
    status: str,
    error: str | None = None,
) -> None:
    aggregate = aggregate_episode_results(results)
    payload = {
        "benchmark_version": "1.0",
        "status": status,
        "task": {
            "scene": task.scene,
            "task_id": task.task_id,
            "task_name": task.task_name,
            "dataset_directory": str(task.directory),
        },
        "configuration": {
            "robot": {
                "uid": (spec := get_robot_spec(config.robot_uid)).uid,
                "name": spec.label,
                "arm_dof": spec.arm_dof,
            },
            "requested_episodes": config.count,
            "initial_seed": config.seed,
            "seeds": list(seeds),
            "frequency_hz": 10.0,
            "maximum_steps": config.maximum_steps or task.maximum_steps,
            "replan_steps": config.replan_steps,
            "controller": (
                "BlockSQP coordinated action block"
                if config.controller_mode == "block_sqp"
                else "RangedIK complete objective"
            ),
            "tolerance_mode": config.tolerance_mode,
            "tolerance_release": config.tolerance_mode != TOLERANCE_MODE_OFF,
            "tolerance_parameter_source": (
                None if config.tolerance_mode == TOLERANCE_MODE_OFF
                else (
                    "precomputed dataset scripted-plan oracle"
                    if config.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE
                    else "OpenPI pi05_franka_mujoco_joint16 output"
                )
            ),
            "environment_randomization": config.environment_randomization,
            "placement_difficulty": config.placement_difficulty,
            "reachability_map_dir": (
                None
                if config.reachability_map_dir is None
                else str(config.reachability_map_dir)
            ),
            "seed_groups": {
                "environment": ["table", "front_camera", "lighting"],
                "task": ["object_layout"],
            },
        },
        "policy_server": {
            "host": config.host,
            "port": config.port,
            "metadata": _jsonable(policy_metadata),
        },
        "completed_episodes": len(results),
        "summary": aggregate.as_dict(),
        "episodes": [
            {
                **result.as_dict(),
                "path": f"episode_{index:04d}_seed_{result.seed}",
            }
            for index, result in enumerate(results)
        ],
    }
    if error is not None:
        payload["error"] = error
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    temporary.replace(path)


def run_openpi_benchmark(config: OpenPIBenchmarkConfig) -> Path:
    task = resolve_dataset_task(config.dataset_root, config.task, config.robot_uid)
    seeds = benchmark_seed_plan(config.count, config.seed)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_root = config.output_root / task.directory.name / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    summary_path = run_root / "benchmark.json"

    policy = OpenPIWebsocketPolicy(OpenPIClientConfig(
        host=config.host, port=config.port, api_key=config.api_key,
    ))
    policy_metadata = policy.server_metadata
    results: list[BenchmarkEpisodeResult] = []
    _write_summary(
        summary_path, config=config, task=task, seeds=seeds,
        policy_metadata=policy_metadata, results=results, status="in_progress",
    )

    maximum_steps = config.maximum_steps or task.maximum_steps
    try:
        for index, seed in enumerate(seeds):
            instruction = task.instructions[index % len(task.instructions)]
            episode_dir = run_root / f"episode_{index:04d}_seed_{seed}"
            environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
                output_dir=episode_dir,
                robot_uid=config.robot_uid,
                width=task.width,
                height=task.height,
                tolerance_mode=config.tolerance_mode,
                rotation_tolerance_profiles_rad=(
                    task.rotation_tolerance_profiles_rad
                ),
                environment_randomization=config.environment_randomization,
                controller_mode=config.controller_mode,
                placement_difficulty=config.placement_difficulty,
                reachability_map_dir=config.reachability_map_dir,
            ))
            try:
                result = BenchmarkRunner(environment).run_case(
                    policy,
                    BenchmarkCase(
                        scene=task.scene,
                        task=task.task_id,
                        seed=seed,
                        instruction=instruction,
                        maximum_steps=maximum_steps,
                        replan_steps=config.replan_steps,
                    ),
                )
            finally:
                environment.close()
            results.append(result)
            _write_summary(
                summary_path, config=config, task=task, seeds=seeds,
                policy_metadata=policy_metadata, results=results, status="in_progress",
            )
            print(
                f"[{index + 1}/{config.count}] seed={seed} "
                f"success={result.success} reason={result.termination_reason} "
                f"frames={result.frames}",
                flush=True,
            )
    except Exception as error:
        _write_summary(
            summary_path, config=config, task=task, seeds=seeds,
            policy_metadata=policy_metadata, results=results, status="failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise

    _write_summary(
        summary_path, config=config, task=task, seeds=seeds,
        policy_metadata=policy_metadata, results=results, status="complete",
    )
    return summary_path
