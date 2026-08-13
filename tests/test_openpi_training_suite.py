"""Dataset discovery and orchestration checks for the OpenPI training suite."""

from __future__ import annotations

import json
from pathlib import Path

from tasktol.benchmark import openpi_runner
from tasktol.benchmark.catalog import dataset_tasks_for_robot, resolve_dataset_task
from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig


def _write_task(root: Path, group: str, name: str, *, robot: str = "panda") -> None:
    directory = root / robot / group / name
    directory.mkdir(parents=True)
    (directory / "task_metadata.json").write_text(json.dumps({
        "scene": f"Scene {name}",
        "task_id": "shared runtime task",
        "task_name": f"Task {name}",
        "instruction_file": "instructions.json",
        "robot": {"uid": robot},
        "video": {"source_render_resolution": [64, 48]},
        "collection": {"maximum_frames_per_episode": 20},
    }), encoding="utf-8")
    (directory / "instructions.json").write_text(json.dumps({
        "instructions": [f"Do {name}"],
    }), encoding="utf-8")


def _write_manifest(directory: Path, *frames: int) -> None:
    (directory / "manifest.json").write_text(json.dumps({
        "episodes": [
            {"frames": value, "success": True}
            for value in frames
        ],
    }), encoding="utf-8")


def test_recursive_training_suite_runs_each_task_twice(monkeypatch, tmp_path):
    dataset_root = tmp_path / "datasets" / "v1"
    _write_task(dataset_root, "group_a", "task_a")
    _write_task(dataset_root, "group_b", "task_b")
    _write_task(dataset_root, "group_c", "other_robot", robot="ur5e")

    tasks = dataset_tasks_for_robot(dataset_root, "panda")
    assert [task.directory.name for task in tasks] == ["task_a", "task_b"]
    assert resolve_dataset_task(dataset_root, "task_b", "panda").task_name == "Task task_b"

    calls: list[OpenPIBenchmarkConfig] = []

    def fake_run(config: OpenPIBenchmarkConfig) -> Path:
        calls.append(config)
        summary_path = config.output_root / config.task / "run" / "benchmark.json"
        summary_path.parent.mkdir(parents=True)
        summary_path.write_text(json.dumps({
            "completed_episodes": config.count,
            "summary": {"successes": 1, "success_rate": 0.5},
        }), encoding="utf-8")
        return summary_path

    monkeypatch.setattr(openpi_runner, "run_openpi_benchmark", fake_run)
    config = OpenPIBenchmarkConfig(
        task="*",
        count=2,
        dataset_root=dataset_root,
        output_root=tmp_path / "results",
        tolerance_mode="off",
        run_name="pi05_10k",
    )
    suite_path = openpi_runner.run_openpi_training_suite(config)
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    assert suite["status"] == "complete"
    assert suite["requested_tasks"] == 2
    assert suite["requested_episodes"] == 4
    assert suite["completed_episodes"] == 4
    assert suite["successful_episodes"] == 2
    assert [call.task for call in calls] == ["task_a", "task_b"]
    assert all(call.count == 2 and call.tolerance_mode == "off" for call in calls)


def test_single_task_prefers_execution_robot_then_falls_back(tmp_path):
    dataset_root = tmp_path / "datasets" / "v1"
    _write_task(dataset_root, "panda_group", "shared", robot="panda")
    _write_task(dataset_root, "xarm_group", "shared", robot="xarm7")
    _write_task(dataset_root, "panda_group", "panda_only", robot="panda")

    own = resolve_dataset_task(dataset_root, "shared", "xarm7")
    fallback = resolve_dataset_task(dataset_root, "panda_only", "xarm7")

    assert own.robot_uid == "xarm7"
    assert fallback.robot_uid == "panda"
    assert [task.directory.name for task in dataset_tasks_for_robot(
        dataset_root, "xarm7",
    )] == ["shared"]


def test_task_deadline_uses_longest_demonstration_across_robots(tmp_path):
    dataset_root = tmp_path / "datasets" / "v1"
    _write_task(dataset_root, "panda_group", "shared", robot="panda")
    _write_task(dataset_root, "xarm_group", "shared", robot="xarm7")
    _write_manifest(
        dataset_root / "panda" / "panda_group" / "shared", 80, 125,
    )
    _write_manifest(
        dataset_root / "xarm7" / "xarm_group" / "shared", 140,
    )

    panda = resolve_dataset_task(dataset_root, "shared", "panda")
    xarm = resolve_dataset_task(dataset_root, "shared", "xarm7")
    assert panda.maximum_demonstration_duration_s == 14.0
    assert xarm.maximum_demonstration_duration_s == 14.0
    assert panda.maximum_steps == xarm.maximum_steps == 190
