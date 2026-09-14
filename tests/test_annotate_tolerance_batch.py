"""Batch counterfactual-annotation dataset routing checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from annotate_tolerance import (
    ToleranceAnnotationJob,
    _search_config,
    annotation_job_complete,
    dataset_annotation_plan,
    main,
)
from tasktol.counterfactual.search import (
    _search_config_record,
    CounterfactualSearchConfig,
)
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


def _arguments() -> argparse.Namespace:
    return argparse.Namespace(
        robot="panda",
        trials=7,
        sqp_episodes=9,
        success_rate=0.8,
        seed=123,
        bs=3,
        max_frames=400,
        target_error_deg=2.0,
        kinematic_quantile=0.9,
        max_soft_loss_ratio=1.1,
        kinematic_weights=(0.1, 0.2, 0.3, 0.4),
        save_dataset_tolerance_videos=False,
    )


def test_dataset_annotation_plan_discovers_only_present_registered_tasks(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "v1"
    rollout_root = tmp_path / "v1_tolerance"
    first = (
        dataset_root / "panda" / "geometry_plate_box_upright"
        / "geometry_plate_box_upright"
    )
    second = (
        dataset_root / "panda" / "banana_apple_to_tray"
        / "apple_then_banana_to_tray"
    )
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "manifest.json").write_text('{"episodes": []}', encoding="utf-8")
    (second / "episode_0000_seed_5").mkdir()

    # A directory that is not part of the training registry must not turn into
    # an invalid counterfactual job merely because it contains a manifest.
    unknown = dataset_root / "panda" / "unknown_scene" / "unknown_task"
    unknown.mkdir(parents=True)
    (unknown / "manifest.json").write_text("{}", encoding="utf-8")

    jobs = dataset_annotation_plan(dataset_root, "panda", rollout_root)

    assert [(job.scene, job.task) for job in jobs] == [
        ("geometry_plate_box_upright", "geometry_plate_box_upright"),
        ("banana_apple_to_tray", "apple_then_banana_to_tray"),
    ]
    assert jobs[0].dataset_dir == first
    assert jobs[0].rollout_dir == (
        rollout_root / "panda" / "geometry_plate_box_upright"
        / "geometry_plate_box_upright"
    )
    assert jobs[1].rollout_dir == (
        rollout_root / "panda" / "banana_apple_to_tray"
        / "apple_then_banana_to_tray"
    )


def test_explicit_rollout_path_automatically_enables_export(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "v1" / "panda" / "geometry_plate_cube" / "task"
    rollout_dir = (
        tmp_path / "v1_tolerance" / "panda" / "geometry_plate_cube" / "task"
    )
    config = _search_config(
        _arguments(),
        scene="geometry_plate_cube",
        task="geometry_plate_cube",
        dataset_dir=dataset_dir,
        rollout_dir=rollout_dir,
    )

    assert config.output_dir == dataset_dir
    assert config.dataset_tolerance_output_dir == rollout_dir
    assert config.save_dataset_tolerance_videos
    assert config.trials_per_value == 7
    assert config.sqp_evaluation_trials == 9


@pytest.mark.parametrize("robot_uid", ("xarm7", "ur5e"))
def test_non_franka_batch_plan_is_limited_to_geometry_tasks(
    tmp_path: Path,
    robot_uid: str,
) -> None:
    dataset_root = tmp_path / "v1"
    geometry_pairs = training_tasks_for_subcategory(
        GEOMETRIC_BASIS_SUBCATEGORY,
    )
    assert len(geometry_pairs) == 15
    for scene, task in geometry_pairs:
        directory = (
            dataset_root / robot_uid / scene.scene_id / task.task_id
        )
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            '{"episodes": []}', encoding="utf-8",
        )
    unsupported = (
        dataset_root / robot_uid / "fruit_receptacles" / "pear_to_bowl"
    )
    unsupported.mkdir(parents=True)
    (unsupported / "manifest.json").write_text(
        '{"episodes": []}', encoding="utf-8",
    )

    jobs = dataset_annotation_plan(dataset_root, robot_uid)

    assert len(jobs) == 15
    assert {(job.scene, job.task) for job in jobs} == {
        (scene.scene_id, task.task_id) for scene, task in geometry_pairs
    }


def test_config_path_alone_is_the_rollout_export_switch(tmp_path: Path) -> None:
    rollout_dir = tmp_path / "custom_rollouts"
    config = CounterfactualSearchConfig(
        dataset_tolerance_output_dir=rollout_dir,
    )

    assert config.dataset_tolerance_output_dir == rollout_dir
    assert config.save_dataset_tolerance_videos
    record = _search_config_record(config)
    assert record["dataset_tolerance_output_dir"] == str(rollout_dir)
    json.dumps(record)


def test_batch_completion_requires_annotation_and_requested_rollout(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "v1" / "panda" / "scene" / "task"
    rollout_dir = tmp_path / "v1_tolerance" / "panda" / "scene" / "task"
    dataset_dir.mkdir(parents=True)
    rollout_dir.mkdir(parents=True)
    without_rollout = ToleranceAnnotationJob(
        "scene", "task", dataset_dir, None,
    )
    with_rollout = ToleranceAnnotationJob(
        "scene", "task", dataset_dir, rollout_dir,
    )

    assert not annotation_job_complete(without_rollout)
    (dataset_dir / "tolerance_annotation.json").write_text(
        "{}", encoding="utf-8",
    )
    assert annotation_job_complete(without_rollout)
    assert not annotation_job_complete(with_rollout)
    # A staging directory is deliberately not completion evidence.
    (rollout_dir.parent / ".task.render-interrupted").mkdir()
    assert not annotation_job_complete(with_rollout)
    (rollout_dir / "manifest.json").write_text("{}", encoding="utf-8")
    assert annotation_job_complete(with_rollout)


def test_batch_mode_resumes_cache_by_default_and_restart_discards(
    tmp_path: Path,
) -> None:
    task_dir = (
        tmp_path / "v1" / "panda" / "geometry_plate_box_upright"
        / "geometry_plate_box_upright"
    )
    task_dir.mkdir(parents=True)
    (task_dir / "manifest.json").write_text(
        '{"episodes": []}', encoding="utf-8",
    )
    base_argv = [
        "annotate_tolerance.py",
        "--dataset-root", str(tmp_path / "v1"),
        "--robot", "panda",
    ]

    with (
        patch.object(sys, "argv", base_argv),
        patch(
            "annotate_tolerance.search_task_tolerance",
            return_value=task_dir / "tolerance_annotation.json",
        ) as search,
        patch("annotate_tolerance._discard_cached_outputs") as discard,
    ):
        main()
    search.assert_called_once()
    discard.assert_not_called()

    with (
        patch.object(sys, "argv", [*base_argv, "--restart"]),
        patch(
            "annotate_tolerance.search_task_tolerance",
            return_value=task_dir / "tolerance_annotation.json",
        ),
        patch("annotate_tolerance._discard_cached_outputs") as discard,
    ):
        main()
    discard.assert_called_once_with(task_dir)
