from __future__ import annotations

from benchmark_unbounded_tolerance import (
    _stage_release_records,
    build_case,
    episode_seeds,
    select_tasks,
    summarize,
    task_rotation_masks,
    training_tasks,
)


def test_task_selection_and_seed_generation_are_deterministic() -> None:
    selected = select_tasks(("geometry_plate_cube", "click_bell"))
    assert tuple(task.task_id for task in selected) == (
        "geometry_plate_cube", "click_bell",
    )
    assert episode_seeds(42, 4) == episode_seeds(42, 4)
    assert len(set(episode_seeds(42, 4))) == 4
    assert len(training_tasks()) == 25
    assert {task.task_id for task in training_tasks()} >= {
        "geometry_plate_cube", "click_bell", "pear_to_bowl",
    }


def test_case_keeps_task_mask_and_makes_only_masked_axes_unbounded() -> None:
    task = select_tasks(("geometry_plate_cube",))[0]
    case = build_case(
        task, 2, 123,
        robot_uid="ur5e",
        maximum_frames=80,
        object_clearance_m=0.04,
        randomize_environment=True,
    )
    assert case.episode_index == 2
    assert case.spec.controller_mode == "sqp_release"
    assert case.spec.sqp_unbounded_rotation is True
    assert task_rotation_masks(task) == ((0, 1, 0), (1, 1, 1))
    assert case.spec.sqp_stage_rotation_masks == ((0, 1, 0), (1, 1, 1))
    assert case.spec.environment_seed == 123


def test_release_rows_include_strict_zero_stages_and_observation_counts() -> None:
    evaluation = {
        "sqp_stage_rotation_masks": [[0, 1, 0], [1, 1, 1]],
        "sqp_subtask_stage_final_release_deg": [{
            "subtask_index": 0,
            "pregrasp": [1.0, -2.0, 3.0],
            "postgrasp": [4.0, 5.0, -6.0],
        }],
        "sqp_subtask_stage_release_extrema_deg": [{
            "subtask_index": 0,
            "pregrasp": {
                "negative": [1.5, 2.0, 0.0],
                "positive": [1.0, 0.5, 3.5],
            },
            "postgrasp": {
                "negative": [0.0, 0.0, 6.0],
                "positive": [4.0, 5.0, 0.0],
            },
        }],
        "sqp_subtask_stage_release_sample_counts": [{
            "subtask_index": 0,
            "pregrasp": 12,
            "grasp": 3,
            "postgrasp": 0,
            "release": 0,
        }],
    }

    rows = _stage_release_records(evaluation)

    assert [row["stage"] for row in rows] == [
        "pregrasp", "grasp", "postgrasp", "release",
    ]
    assert rows[0]["released_rotation_deg"] == [1.0, -2.0, 3.0]
    assert rows[0]["rotation_mask"] == [0, 1, 0]
    assert rows[0]["release_min_deg"] == [-1.5, -2.0, 0.0]
    assert rows[0]["release_max_deg"] == [1.0, 0.5, 3.5]
    assert rows[0]["observed"] is True
    assert rows[1]["released_rotation_deg"] == [0.0, 0.0, 0.0]
    assert rows[1]["rotation_mask"] == [0, 0, 0]
    assert rows[1]["observed"] is True
    assert rows[2]["observed"] is False


def test_summary_reports_overall_and_per_task_success_rates() -> None:
    records = [
        {"task_id": "a", "success": True},
        {"task_id": "a", "success": False},
        {"task_id": "b", "success": True},
    ]

    summary = summarize(records)

    assert summary["overall"] == {
        "episodes": 3,
        "successes": 2,
        "failures": 1,
        "success_rate": 2 / 3,
    }
    assert summary["by_task"]["a"]["success_rate"] == 0.5
