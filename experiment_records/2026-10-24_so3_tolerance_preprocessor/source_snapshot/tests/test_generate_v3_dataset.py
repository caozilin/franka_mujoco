"""Checks for deterministic mixed-observation v3 generation."""

from __future__ import annotations

import json

import numpy as np

from generate_v3_dataset import (
    EpisodeRecord,
    _aligned_source_indices,
    _label_trajectory_payload,
    _replace_with_nominal_actions,
    _selected_records,
    _specs_from_summary,
)
from tasktol.counterfactual.video import (
    CounterfactualDatasetVideoRecorder,
    CounterfactualVideoRecorder,
)


def test_selection_is_deterministic_and_exact_per_task() -> None:
    records = tuple(
        EpisodeRecord("panda/scene/task", f"episode_{index}", index, index, 10)
        for index in range(25)
    )
    first = _selected_records(records, 0.10, 7)
    second = _selected_records(records, 0.10, 7)
    assert first == second
    assert len(first) == 3
    assert tuple(item.episode_index for item in first) == tuple(sorted(
        item.episode_index for item in first
    ))


def test_twenty_percent_selects_exactly_forty_of_two_hundred() -> None:
    records = tuple(
        EpisodeRecord("panda/bell/click_bell", f"episode_{index}", index, index, 79)
        for index in range(200)
    )
    assert len(_selected_records(records, 0.20, 0)) == 40


def test_trajectory_type_is_labeled_on_episode_and_every_frame() -> None:
    payload = {
        "episode": {},
        "stage_annotations": [{"tolerance_frame_code": [1., 0.]}],
        "trajectory": [{"index": 0, "stage_annotation_id": 0}, {"index": 1}],
    }
    result = _label_trajectory_payload(payload, "tolerance")

    assert result["episode"]["trajectory_type"] == "tolerance"
    assert result["episode"]["trajectory_is_tolerance"] is True
    assert result["episode"]["action_is_nominal"] is True
    assert all(frame["trajectory_type"] == "tolerance" for frame in result["trajectory"])
    assert all(frame["trajectory_is_tolerance"] is True for frame in result["trajectory"])
    assert result["schema_version"] == "8.0"
    assert "stage_annotations" not in result
    assert all("stage_annotation_id" not in frame for frame in result["trajectory"])


def test_tolerance_observations_keep_actions_from_nominal_source_frames() -> None:
    nominal = (
        {"action": [1.0] * 7},
        {"action": [2.0] * 7},
        {"action": [3.0] * 7},
    )
    output = [{"action": [9.0] * 7}, {"action": [8.0] * 7}]

    mismatches = _replace_with_nominal_actions(output, nominal, (0, 2))

    assert mismatches == 2
    assert output == [{"action": [1.0] * 7}, {"action": [3.0] * 7}]


def test_summary_bounds_create_reseeded_sqp_release_specs() -> None:
    row = {
        "robot_uid": "panda",
        "scene": "Scene",
        "task": "Task",
        **{
            f"{stage}_r{axis}_{side}": "0"
            for stage in ("pre", "post")
            for axis in "xyz"
            for side in ("neg", "pos")
        },
    }
    row["pre_ry_neg"] = "10"
    row["pre_ry_pos"] = "30"
    row["post_rz_neg"] = "45"
    records = (EpisodeRecord("panda/scene/task", "episode", 0, 123, 4),)
    spec = _specs_from_summary(row, records)[123]
    assert spec.seed == 123
    assert spec.controller_mode == "sqp_release"
    assert spec.sqp_stage_rotation_masks == ((0, 1, 0), (0, 0, 1))
    assert spec.sqp_stage_negative_limits_deg == (
        (0.0, 10.0, 0.0), (0.0, 0.0, 45.0),
    )
    assert spec.sqp_stage_positive_limits_deg == (
        (0.0, 30.0, 0.0), (0.0, 0.0, 0.0),
    )


def test_summary_spec_can_lock_replay_to_gray_bell_variant() -> None:
    row = {
        "robot_uid": "panda",
        "scene": "Click Bell",
        "task": "Click the bell",
        **{
            f"{stage}_r{axis}_{side}": "0"
            for stage in ("pre", "post")
            for axis in "xyz"
            for side in ("neg", "pos")
        },
    }
    records = (
        EpisodeRecord("panda/bell/click_bell", "episode", 0, 123, 79),
    )

    spec = _specs_from_summary(
        row, records, scene_variant_index=0
    )[123]

    assert spec.scene_variant_index == 0


def test_v1_replay_indices_must_reproduce_v2_actions(tmp_path) -> None:
    def frame(index: int, action: float, joint: float) -> dict:
        return {
            "index": index,
            "phase": "pregrasp",
            "action": [action, 0, 0, 0, 0, 0, -1],
            "joint_state": {"position_rad": [joint]},
            "gripper_state": {"aperture_m": 0.08},
        }

    v1_frames = [frame(0, 0.0, 0.0), frame(1, 0.0, 0.001), frame(2, 0.2, 0.2)]
    v2_frames = [v1_frames[0], v1_frames[2]]
    v1 = tmp_path / "v1.json"
    v2 = tmp_path / "v2.json"
    v1.write_text(json.dumps({"trajectory": v1_frames}), encoding="utf-8")
    v2.write_text(json.dumps({"trajectory": v2_frames}), encoding="utf-8")
    assert _aligned_source_indices(v1, v2) == (0, 2)


def test_dataset_recorder_samples_source_indices_without_compressing_time(
    monkeypatch,
) -> None:
    class Writer:
        def __init__(self) -> None:
            self.frames: list[np.ndarray] = []

        def send(self, frame: np.ndarray) -> None:
            self.frames.append(frame)

    recorder = CounterfactualDatasetVideoRecorder.__new__(
        CounterfactualDatasetVideoRecorder,
    )
    recorder._source_frame_index_set = {0, 2}
    recorder.source_frame_index = 0
    recorder.frame_limit = 2
    recorder.frame_count = 0
    recorder.main_renderer = object()
    recorder.wrist_renderer = object()
    recorder.main_writer = Writer()
    recorder.wrist_writer = Writer()
    monkeypatch.setattr(
        CounterfactualVideoRecorder,
        "_render",
        staticmethod(lambda *_args: np.zeros((2, 2, 3), dtype=np.uint8)),
    )
    monkeypatch.setattr(
        CounterfactualDatasetVideoRecorder,
        "_dataset_frame",
        staticmethod(lambda image: image),
    )

    for _ in range(4):
        recorder.capture(object())

    assert recorder.source_frame_index == 4
    assert recorder.frame_count == 2
    assert len(recorder.main_writer.frames) == 2
    assert len(recorder.wrist_writer.frames) == 2
