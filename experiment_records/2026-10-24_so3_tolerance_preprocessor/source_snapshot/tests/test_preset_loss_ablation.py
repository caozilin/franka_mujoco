from __future__ import annotations

from argparse import Namespace
import csv

from benchmark_preset_loss_ablation import (
    _episode_release_fields,
    _write_csv,
    _write_task_csv,
    build_cases,
    summarize,
)
from benchmark_unbounded_tolerance import training_tasks


def test_build_cases_is_paired_and_panda_only() -> None:
    cases = build_cases(Namespace(
        seed=7,
        episodes_per_task=2,
        maximum_frames=20,
        object_clearance=0.05,
        randomize_environment=False,
        rotation_tolerance_deg=45.0,
    ))
    assert len(cases) == len(training_tasks()) * 2 * 4
    assert all(case.episode.spec.robot_uid == "panda" for case in cases)
    assert {
        case.episode.spec.seed for case in cases
    } == {
        case.episode.spec.seed for case in cases if case.condition == "tolerance_off"
    }
    off = next(case for case in cases if case.condition == "tolerance_off")
    assert off.episode.spec.sqp_stage_rotation_masks == ((0, 0, 0),) * 2
    assert off.episode.spec.controller_mode == "sqp_specific"
    assert all(
        case.episode.spec.controller_mode == "sqp_release"
        for case in cases
        if case.condition != "tolerance_off"
    )


def test_summary_reports_success_and_kinematics() -> None:
    records = []
    for condition in ("tolerance_off", "loss_1", "loss_0.5", "loss_0"):
        records.append({
            "condition": condition,
            "task_id": "task",
            "success": condition != "loss_0",
            "trajectory_kinematics": {
                "mean_joint_velocity_rad_s": 1.0,
                "mean_joint_acceleration_rad_s2": 2.0,
                "mean_joint_jerk_rad_s3": 3.0,
                "mean_manipulability": 4.0,
            },
        })
    summary = summarize(records)
    assert summary["loss_1"]["overall"]["success_rate"] == 1.0
    assert summary["loss_0"]["overall"]["success_rate"] == 0.0
    assert summary["loss_0.5"]["by_task"]["task"][
        "mean_joint_acceleration_rad_s2"
    ] == 2.0


def test_episode_summary_includes_endpoint_maxima_and_masks() -> None:
    record = {
        "spec": {"sqp_stage_rotation_masks": [[0, 1, 0], [1, 0, 1]]},
        "stage_releases": [
            {
                "stage": "pregrasp",
                "observed": True,
                "released_rotation_deg": [1.0, -2.0, 3.0],
                "release_min_deg": [-1.5, -2.5, 0.0],
                "release_max_deg": [1.0, 0.5, 3.5],
            },
            {
                "stage": "postgrasp",
                "observed": True,
                "released_rotation_deg": [4.0, -5.0, 6.0],
                "release_min_deg": [-4.5, -5.5, 0.0],
                "release_max_deg": [4.0, 5.0, 6.5],
            },
            {
                "stage": "postgrasp",
                "observed": True,
                "released_rotation_deg": [-0.5, 1.0, -1.5],
                "release_min_deg": [-0.75, 0.0, -2.0],
                "release_max_deg": [0.5, 1.25, 1.5],
            },
        ],
    }

    fields = _episode_release_fields(record)

    assert fields["pregrasp_tolerance_mask_ry"] == 1
    assert fields["postgrasp_tolerance_mask_rz"] == 1
    assert fields["pregrasp_end_cumulative_release_l1_deg"] == 6.0
    assert fields["postgrasp_end_cumulative_release_rx_deg"] == 4.5
    assert fields["pregrasp_max_release_ry_deg"] == 2.5
    assert fields["postgrasp_max_release_rz_deg"] == 6.5
    enriched = {
        **record,
        **fields,
        "condition": "loss_1",
        "task_id": "task",
        "success": True,
        "trajectory_kinematics": {},
    }
    task = summarize([enriched])["loss_1"]["by_task"]["task"]
    assert "pregrasp_tolerance_mask" not in task
    assert "mean_postgrasp_end_cumulative_release_l1_deg" not in task


def test_release_telemetry_is_written_to_both_csvs(tmp_path) -> None:
    base = {
        "spec": {
            "seed": 7,
            "sqp_stage_rotation_masks": [[0, 1, 0], [1, 0, 1]],
        },
        "stage_releases": [{
            "stage": "pregrasp",
            "observed": True,
            "released_rotation_deg": [1.0, -2.0, 3.0],
            "release_min_deg": [-1.5, -2.5, 0.0],
            "release_max_deg": [1.0, 0.5, 3.5],
        }, {
            "stage": "postgrasp",
            "observed": True,
            "released_rotation_deg": [4.0, -5.0, 6.0],
            "release_min_deg": [-4.5, -5.5, 0.0],
            "release_max_deg": [4.0, 5.0, 6.5],
        }],
        "condition": "loss_1",
        "tolerance_enabled": True,
        "release_loss_weight": 1.0,
        "task_id": "task",
        "scene_id": "scene",
        "episode_index": 0,
        "success": True,
        "termination_reason": "success",
        "trajectory_kinematics": {},
    }
    record = {**base, **_episode_release_fields(base)}
    episode_path = tmp_path / "episodes.csv"
    task_path = tmp_path / "tasks.csv"

    _write_csv(episode_path, [record])
    _write_task_csv(task_path, summarize([record]))

    with episode_path.open(encoding="utf-8-sig", newline="") as stream:
        episode_row = next(csv.DictReader(stream))
    with task_path.open(encoding="utf-8-sig", newline="") as stream:
        task_row = next(csv.DictReader(stream))
    assert episode_row["pregrasp_tolerance_mask_ry"] == "1"
    assert episode_row["postgrasp_end_cumulative_release_l1_deg"] == "15.0"
    assert episode_row["pregrasp_max_release_ry_deg"] == "2.5"
    assert "postgrasp_tolerance_mask_rz" not in task_row
