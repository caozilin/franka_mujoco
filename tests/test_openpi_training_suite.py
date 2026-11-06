"""Dataset discovery and orchestration checks for the OpenPI training suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    monkeypatch.setattr(
        openpi_runner,
        "_read_policy_server_metadata",
        lambda config: {
            "policy_config": "pi05_franka_mujoco",
            "checkpoint_path": "/checkpoints/franka/10000",
        },
    )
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

    assert suite_path.parent.name.startswith("pi05_franka_mujoco_10000_")
    assert "_tolerance-off_" in suite_path.parent.name
    assert suite["status"] == "complete"
    assert suite["model_name"] == "pi05_franka_mujoco_10000"
    assert suite["policy_server_metadata"]["checkpoint_path"].endswith(
        "/10000"
    )
    assert suite["requested_tasks"] == 2
    assert suite["requested_episodes"] == 4
    assert suite["completed_episodes"] == 4
    assert suite["successful_episodes"] == 2
    assert [call.task for call in calls] == ["task_a", "task_b"]
    assert all(call.count == 2 and call.tolerance_mode == "off" for call in calls)


def test_model_directory_label_includes_checkpoint_version(tmp_path):
    config = OpenPIBenchmarkConfig(
        task="*", count=1, output_root=tmp_path / "results",
    )
    v2 = openpi_runner._model_directory_label(config, {
        "policy_config": "tasktol_13d",
        "checkpoint_path": "/checkpoints/franka_mujoco_v2_13d_lora/30000",
    })
    v3 = openpi_runner._model_directory_label(config, {
        "policy_config": "tasktol_13d",
        "checkpoint_path": "/checkpoints/franka_mujoco_v3_13d_lora/30000",
    })
    assert v2 == "tasktol_13d_v2_30000"
    assert v3 == "tasktol_13d_v3_30000"


@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
def test_workspace_boundary_suite_marks_all_tasks_and_accepts_any_count(
    monkeypatch, tmp_path, robot_uid,
):
    dataset_root = tmp_path / "datasets" / "v1"
    for name in sorted(openpi_runner.WORKSPACE_BOUNDARY_TASKS):
        _write_task(dataset_root, "training", name, robot=robot_uid)
    _write_task(dataset_root, "other", "bell", robot=robot_uid)
    _write_task(dataset_root, "other", "apple_then_banana_to_tray", robot=robot_uid)
    calls: list[OpenPIBenchmarkConfig] = []

    def fake_run(config: OpenPIBenchmarkConfig) -> Path:
        calls.append(config)
        path = config.output_root / config.task / "run" / "benchmark.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "completed_episodes": config.count,
            "summary": {"successes": config.count, "success_rate": 1.0},
        }), encoding="utf-8")
        return path

    monkeypatch.setattr(openpi_runner, "run_openpi_benchmark", fake_run)
    monkeypatch.setattr(
        openpi_runner, "_read_policy_server_metadata", lambda config: {},
    )
    config = OpenPIBenchmarkConfig(
        task="*", count=3, dataset_root=dataset_root,
        output_root=tmp_path / "results", robot_uid=robot_uid,
    )
    suite_path = openpi_runner.run_openpi_workspace_boundary_suite(config)
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    assert suite["series"] == "workspace_boundary"
    assert suite["workspace_boundary"] is True
    assert suite["workspace_boundary_strategy_schedule"] == (
        "object_pre_boundary_only"
    )
    assert suite["requested_tasks"] == 22
    assert suite["episodes_per_task"] == 3
    assert calls and all(call.workspace_boundary for call in calls)
    assert {
        call.task for call in calls
    } == openpi_runner.WORKSPACE_BOUNDARY_TASKS

    arbitrary = OpenPIBenchmarkConfig(
        task="*", count=2, dataset_root=dataset_root,
        output_root=tmp_path / "arbitrary", robot_uid=robot_uid,
    )
    arbitrary_path = openpi_runner.run_openpi_workspace_boundary_suite(
        arbitrary,
    )
    arbitrary_suite = json.loads(arbitrary_path.read_text(encoding="utf-8"))
    assert arbitrary_suite["episodes_per_task"] == 2


def test_boundary_suite_requires_contextual_tasks_before_connecting(monkeypatch, tmp_path):
    for name in openpi_runner.WORKSPACE_BOUNDARY_GEOMETRY_TASKS:
        _write_task(tmp_path / "datasets", "geometry", name)

    def unexpected_connection(config):
        raise AssertionError("Incomplete catalogue must fail before contacting the policy server")

    monkeypatch.setattr(openpi_runner, "_read_policy_server_metadata", unexpected_connection)
    with pytest.raises(ValueError, match="missing short training tasks:.*adjust_cylindrical_bottle"):
        openpi_runner.run_openpi_workspace_boundary_suite(OpenPIBenchmarkConfig(
            task="*", count=1, dataset_root=tmp_path / "datasets",
            output_root=tmp_path / "results",
        ))


def test_environment_randomization_ratio_has_exact_reproducible_count() -> None:
    seeds = tuple(range(-1, 9))
    first = openpi_runner._environment_randomization_plan(
        "task_a", seeds, 0.3,
    )
    second = openpi_runner._environment_randomization_plan(
        "task_a", seeds, 0.3,
    )
    assert first == second
    assert len(first) == 10
    assert sum(first) == 3
    assert not any(openpi_runner._environment_randomization_plan(
        "task_a", seeds, 0.0,
    ))
    assert all(openpi_runner._environment_randomization_plan(
        "task_a", seeds, 1.0,
    ))

    try:
        OpenPIBenchmarkConfig(
            task="task_a", count=1,
            environment_randomization_probability=1.01,
        )
    except ValueError as error:
        assert "must be in [0, 1]" in str(error)
    else:
        raise AssertionError("Invalid environment ratio was accepted")


def test_workspace_boundary_mode_is_object_only_for_every_task() -> None:
    class Task:
        def __init__(self, name: str) -> None:
            self.directory = Path(name)

    for task_id in openpi_runner.WORKSPACE_BOUNDARY_TASKS:
        assert tuple(
            openpi_runner._workspace_boundary_mode(Task(task_id), index)
            for index in range(3)
        ) == ("pre_boundary",) * 3
    for task_id in ("apple_then_banana_to_tray", "unknown_task"):
        with pytest.raises(ValueError, match="short training"):
            openpi_runner._workspace_boundary_mode(Task(task_id), 0)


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


def test_builtin_catalogue_is_used_without_a_dataset(tmp_path):
    dataset_root = tmp_path / "missing_dataset"

    panda_tasks = dataset_tasks_for_robot(dataset_root, "panda")
    xarm_tasks = dataset_tasks_for_robot(dataset_root, "xarm7")
    ur5e_tasks = dataset_tasks_for_robot(dataset_root, "ur5e")

    assert len(panda_tasks) == 25
    assert len(xarm_tasks) == len(ur5e_tasks) == 22
    assert all(not task.directory.exists() for task in panda_tasks)
    assert all(task.width == 640 and task.height == 480 for task in panda_tasks)

    task = resolve_dataset_task(
        dataset_root, "geometry_plate_box_upright", "panda",
    )
    assert task.scene == "Geometry Plate - Upright Box"
    assert task.instructions == ("Place the rectangular block on the tray",)
    assert task.maximum_steps == 650

    fruit = resolve_dataset_task(
        dataset_root, "apple_then_banana_to_tray", "panda",
    )
    assert fruit.scene == "Banana and Apple to Tray"
    assert fruit.task_id == "Apple -> tray, then banana -> tray"
    assert fruit.instructions == (
        "Place the apple on the tray, then place the banana on the tray",
    )


def test_single_task_uses_builtin_fallback_when_real_catalogue_lacks_it(tmp_path):
    dataset_root = tmp_path / "datasets" / "v1"
    _write_task(dataset_root, "custom", "custom_task")

    task = resolve_dataset_task(dataset_root, "press_button", "panda")

    assert task.directory.name == "press_button"
    assert task.scene == "Press Button"
    from tasktol.data.task_sets import training_tasks
    registered = next(item for _, item in training_tasks() if item.task_id == 'press_button')
    assert task.instructions == registered.instructions

    cross_robot = resolve_dataset_task(dataset_root, "press_button", "xarm7")
    assert cross_robot.robot_uid == "xarm7"
    assert cross_robot.scene == "Press Button"
