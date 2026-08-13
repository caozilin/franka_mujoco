"""Batch orchestration for an OpenPI websocket policy and MuJoCo benchmark."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy
from .catalog import (
    benchmark_only_tasks_for_robot,
    benchmark_seed_plan,
    dataset_tasks_for_robot,
    resolve_dataset_task,
)
from .environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from .metrics import BenchmarkEpisodeResult, aggregate_episode_results
from .runner import BenchmarkCase, BenchmarkRunner
from ..tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
    TOLERANCE_MODES,
)
from ..tolerance.state import (
    ORIENTATION_REFERENCE_MODES,
    ORIENTATION_REFERENCE_SHADOW,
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
    orientation_reference_mode: str = ORIENTATION_REFERENCE_SHADOW
    placement_difficulty: float = 0.0
    reachability_map_dir: Path | None = None
    run_name: str | None = None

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
        if self.orientation_reference_mode not in ORIENTATION_REFERENCE_MODES:
            raise ValueError(
                "Unknown SQP orientation-reference mode: "
                f"{self.orientation_reference_mode}",
            )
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
            "metadata_robot": task.robot_uid,
            "benchmark_only": task.benchmark_only,
            "reference_task_directory": task.reference_task_directory,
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
            "maximum_duration_s": (
                (config.maximum_steps or task.maximum_steps) / 10.0
            ),
            "dataset_maximum_demonstration_duration_s": (
                task.maximum_demonstration_duration_s
            ),
            "dataset_duration_margin_s": 5.0,
            "maximum_duration_source": (
                "explicit_maximum_steps"
                if config.maximum_steps is not None
                else (
                    "reference_task_maximum_demonstration_duration_plus_5s"
                    if task.benchmark_only
                    else "dataset_maximum_demonstration_duration_plus_5s"
                )
            ),
            "replan_steps": config.replan_steps,
            "controller": (
                "BlockSQP coordinated action block"
                if config.controller_mode == "block_sqp"
                else "RangedIK complete objective"
            ),
            "tolerance_mode": config.tolerance_mode,
            "tolerance_release": config.tolerance_mode != TOLERANCE_MODE_OFF,
            "orientation_reference_mode": config.orientation_reference_mode,
            "tolerance_parameter_source": (
                None if config.tolerance_mode == TOLERANCE_MODE_OFF
                else (
                    "hard-coded datasets/v1_tolerance_summary_v2.csv"
                    if config.tolerance_mode == TOLERANCE_MODE_DATASET_ORACLE
                    else "OpenPI pi05_franka_mujoco_joint19 output"
                )
            ),
            "environment_randomization": config.environment_randomization,
            "placement_difficulty": config.placement_difficulty,
            "reachability_map_dir": (
                None
                if config.reachability_map_dir is None
                else str(config.reachability_map_dir)
            ),
            "run_name": config.run_name,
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
                dataset_task_id=task.directory.name,
                environment_randomization=config.environment_randomization,
                controller_mode=config.controller_mode,
                orientation_reference_mode=config.orientation_reference_mode,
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
    finally:
        policy.close()

    _write_summary(
        summary_path, config=config, task=task, seeds=seeds,
        policy_metadata=policy_metadata, results=results, status="complete",
    )
    return summary_path


def run_openpi_training_suite(config: OpenPIBenchmarkConfig) -> Path:
    """Run every dataset-backed training task for the selected robot."""
    tasks = dataset_tasks_for_robot(config.dataset_root, config.robot_uid)
    if not tasks:
        raise ValueError(
            f"No dataset tasks found for robot {config.robot_uid!r} under "
            f"{config.dataset_root}"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    label = config.run_name or "openpi"
    suite_root = config.output_root / f"{label}_{config.robot_uid}_training_tasks" / timestamp
    suite_root.mkdir(parents=True, exist_ok=False)
    suite_path = suite_root / "suite.json"
    entries: list[dict[str, Any]] = []

    def write_suite(status: str, error: str | None = None) -> None:
        completed_episodes = sum(int(entry["completed_episodes"]) for entry in entries)
        successful_episodes = sum(int(entry["successful_episodes"]) for entry in entries)
        payload = {
            "benchmark_version": "1.0",
            "status": status,
            "run_name": config.run_name,
            "robot": config.robot_uid,
            "tolerance_mode": config.tolerance_mode,
            "requested_tasks": len(tasks),
            "episodes_per_task": config.count,
            "requested_episodes": len(tasks) * config.count,
            "completed_tasks": len(entries),
            "completed_episodes": completed_episodes,
            "successful_episodes": successful_episodes,
            "success_rate": (
                successful_episodes / completed_episodes
                if completed_episodes else 0.0
            ),
            "tasks": entries,
        }
        if error is not None:
            payload["error"] = error
        temporary = suite_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        temporary.replace(suite_path)

    write_suite("in_progress")
    try:
        for index, task in enumerate(tasks):
            print(
                f"[task {index + 1}/{len(tasks)}] {task.directory.name}: "
                f"{config.count} rollout(s), tolerance={config.tolerance_mode}",
                flush=True,
            )
            summary_path = run_openpi_benchmark(replace(
                config,
                task=task.directory.name,
                output_root=suite_root / "tasks",
            ))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            entries.append({
                "task_id": task.task_id,
                "task_name": task.task_name,
                "dataset_directory": str(task.directory),
                "summary_path": str(summary_path.relative_to(suite_root)),
                "completed_episodes": int(summary["completed_episodes"]),
                "successful_episodes": int(summary["summary"]["successes"]),
                "success_rate": float(summary["summary"]["success_rate"]),
            })
            write_suite("in_progress")
    except Exception as error:
        write_suite("failed", f"{type(error).__name__}: {error}")
        raise

    write_suite("complete")
    return suite_path


def run_openpi_unseen_object_suite(config: OpenPIBenchmarkConfig) -> Path:
    """Run the benchmark-only held-out-object series without demonstrations."""
    tasks = benchmark_only_tasks_for_robot(config.dataset_root, config.robot_uid)
    if not tasks:
        raise ValueError(
            f"No unseen-object tasks available for {config.robot_uid!r} under "
            f"{config.dataset_root}",
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    label = config.run_name or "openpi"
    suite_root = config.output_root / f"{label}_{config.robot_uid}_unseen_objects" / timestamp
    suite_root.mkdir(parents=True, exist_ok=False)
    suite_path = suite_root / "suite.json"
    entries: list[dict[str, Any]] = []

    def write_suite(status: str, error: str | None = None) -> None:
        completed = sum(int(item["completed_episodes"]) for item in entries)
        successes = sum(int(item["successful_episodes"]) for item in entries)
        payload = {
            "benchmark_version": "1.0",
            "series": "unseen_objects",
            "status": status,
            "run_name": config.run_name,
            "robot": config.robot_uid,
            "tolerance_mode": config.tolerance_mode,
            "requested_tasks": len(tasks),
            "episodes_per_task": config.count,
            "requested_episodes": len(tasks) * config.count,
            "completed_tasks": len(entries),
            "completed_episodes": completed,
            "successful_episodes": successes,
            "success_rate": successes / completed if completed else 0.0,
            "tasks": entries,
        }
        if error is not None:
            payload["error"] = error
        temporary = suite_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        temporary.replace(suite_path)

    write_suite("in_progress")
    try:
        for index, task in enumerate(tasks):
            print(
                f"[unseen task {index + 1}/{len(tasks)}] {task.directory.name}: "
                f"{config.count} rollout(s), tolerance={config.tolerance_mode}",
                flush=True,
            )
            summary_path = run_openpi_benchmark(replace(
                config,
                task=task.directory.name,
                output_root=suite_root / "tasks",
            ))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            entries.append({
                "task_id": task.task_id,
                "task_name": task.task_name,
                "benchmark_task": task.directory.name,
                "reference_task_directory": task.reference_task_directory,
                "summary_path": str(summary_path.relative_to(suite_root)),
                "completed_episodes": int(summary["completed_episodes"]),
                "successful_episodes": int(summary["summary"]["successes"]),
                "success_rate": float(summary["summary"]["success_rate"]),
            })
            write_suite("in_progress")
    except Exception as error:
        write_suite("failed", f"{type(error).__name__}: {error}")
        raise

    write_suite("complete")
    return suite_path
