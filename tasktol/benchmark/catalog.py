"""Dataset-backed task catalogue and deterministic benchmark seed plans."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..tolerance.specification import rotation_tolerance_bounds


_BENCHMARK_SEED_STREAM = 0x42454E43484D4152  # "BENCHMAR"


@dataclass(frozen=True)
class DatasetTaskSpec:
    directory: Path
    scene: str
    task_id: str
    task_name: str
    instructions: tuple[str, ...]
    width: int
    height: int
    maximum_steps: int
    rotation_tolerance_profiles_rad: dict[str, tuple[float, ...]]
    robot_uid: str = "panda"


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def discover_dataset_tasks(dataset_root: Path) -> tuple[DatasetTaskSpec, ...]:
    """Read benchmark tasks exclusively from task-level dataset JSON."""
    tasks: list[DatasetTaskSpec] = []
    for metadata_path in sorted(dataset_root.glob("*/task_metadata.json")):
        metadata = _read_json(metadata_path)
        instruction_path = metadata_path.parent / str(
            metadata.get("instruction_file", "instructions.json")
        )
        instructions_document = _read_json(instruction_path)
        instructions = tuple(
            str(value).strip() for value in instructions_document.get("instructions", ())
            if str(value).strip()
        )
        if not instructions:
            raise ValueError(f"Task contains no language instructions: {instruction_path}")
        video_metadata = metadata.get("video", {})
        # OpenPI-ready dataset videos are letterboxed to 224x224. Benchmarks
        # must still render at the source camera aspect ratio so the policy's
        # own preprocessing sees the same pixels as collection did.
        resolution = video_metadata.get(
            "source_render_resolution",
            video_metadata.get("resolution", (640, 480)),
        )
        raw_profiles = metadata.get("annotation", {}).get(
            "rotation_tolerance_profiles_rad", {},
        )
        profiles: dict[str, tuple[float, ...]] = {}
        for name, value in raw_profiles.items():
            try:
                vector = rotation_tolerance_bounds(value, f"{name!r} tolerance profile")
            except ValueError as error:
                raise ValueError(
                    f"Invalid {name!r} tolerance profile: {metadata_path}"
                ) from error
            profiles[str(name)] = tuple(float(item) for item in vector)
        tasks.append(DatasetTaskSpec(
            directory=metadata_path.parent,
            scene=str(metadata["scene"]),
            task_id=str(metadata["task_id"]),
            task_name=str(metadata["task_name"]),
            instructions=instructions,
            width=int(resolution[0]),
            height=int(resolution[1]),
            maximum_steps=int(
                metadata.get("collection", {}).get("maximum_frames_per_episode", 600)
            ),
            rotation_tolerance_profiles_rad=profiles,
            robot_uid=str(metadata.get("robot", {}).get("uid", "panda")),
        ))
    return tuple(tasks)


def resolve_dataset_task(
    dataset_root: Path, requested: str, robot_uid: str | None = None,
) -> DatasetTaskSpec:
    tasks = discover_dataset_tasks(dataset_root)
    normalized = requested.strip().casefold()
    matches = [
        task for task in tasks
        if normalized in {task.task_id.casefold(), task.task_name.casefold()}
        and (robot_uid is None or task.robot_uid == robot_uid)
    ]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(sorted({f"{task.task_name} [{task.robot_uid}]" for task in tasks})) or "<none>"
    if not matches:
        raise ValueError(f"Unknown dataset task {requested!r}; available: {available}")
    raise ValueError(f"Ambiguous dataset task {requested!r}; available: {available}")


def benchmark_seed_plan(count: int, initial_seed: int) -> tuple[int, ...]:
    """Use the requested seed first, then deterministically derive unique seeds."""
    if count <= 0:
        raise ValueError("Benchmark count must be positive")
    if initial_seed < -1 or initial_seed >= 2**32:
        raise ValueError("Seed must be -1 or an unsigned 32-bit integer")
    result = [int(initial_seed)]
    used = set(result)
    root = 0 if initial_seed == -1 else int(initial_seed)
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence((root, _BENCHMARK_SEED_STREAM))
    ))
    while len(result) < count:
        candidate = int(rng.integers(0, 2**32, dtype=np.uint64))
        if candidate not in used:
            used.add(candidate)
            result.append(candidate)
    return tuple(result)
