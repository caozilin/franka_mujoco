"""Unit checks for the shared source-adjacent empty-frame filter."""

from __future__ import annotations

from copy import deepcopy

from tasktol.data.frame_filter import (
    _compact_ranges,
    filter_trajectory_payload,
    frame_filter_metadata,
    is_empty_frame,
    retain_source_frame,
    retained_source_indices,
)


def _frame(
    index: int,
    *,
    pose_action: list[float] | None = None,
    gripper_action: float = -1.0,
    joint: float = 0.0,
    aperture: float = 0.08,
) -> dict:
    return {
        "index": index,
        "time_s": index * 0.1,
        "video_frame_index": index,
        "joint_state": {"position_rad": [joint, 0.0]},
        "gripper_state": {"aperture_m": aperture},
        "action": [*(pose_action or [0.0] * 6), gripper_action],
    }


def test_empty_frame_rule_is_inclusive_at_both_state_thresholds() -> None:
    previous = _frame(0)
    current = _frame(1, joint=0.002, aperture=0.0799)
    assert is_empty_frame(previous, current)

    moving_joint = _frame(1, joint=0.00200001, aperture=0.0799)
    assert not is_empty_frame(previous, moving_joint)
    moving_gripper = _frame(1, joint=0.002, aperture=0.07989999)
    assert not is_empty_frame(previous, moving_gripper)


def test_nonzero_pose_or_changed_gripper_action_is_retained() -> None:
    previous = _frame(0)
    assert not is_empty_frame(
        previous, _frame(1, pose_action=[1e-15, 0, 0, 0, 0, 0]),
    )
    assert not is_empty_frame(previous, _frame(1, gripper_action=1.0))


def test_controlled_alignment_wait_is_retained() -> None:
    hold = dict(_frame(1), preserve_stationary=True)
    assert retained_source_indices([_frame(0), hold, _frame(2)]) == [0, 1]


def test_selection_uses_original_adjacent_frames_and_has_no_extra_protection() -> None:
    frames = [
        _frame(0, joint=0.0, gripper_action=-1.0),
        _frame(1, joint=0.001, gripper_action=-1.0),
        _frame(2, joint=0.0025, gripper_action=-1.0),
        _frame(3, joint=0.0025, gripper_action=1.0),
        _frame(4, joint=0.0025, gripper_action=1.0),
    ]
    assert retained_source_indices(frames) == [0, 3]


def test_online_filter_uses_source_adjacency_and_compact_output_coordinates() -> None:
    source = [
        _frame(0, joint=0.0),
        _frame(1, joint=0.001),
        _frame(2, joint=0.0025),
        _frame(3, joint=0.0025, gripper_action=1.0),
    ]
    retained = []
    previous = None
    for frame in source:
        output = retain_source_frame(
            previous, frame, output_index=len(retained), frequency_hz=10.0,
        )
        previous = frame
        if output is not None:
            retained.append(output)

    assert [frame["index"] for frame in retained] == [0, 1]
    assert [frame["video_frame_index"] for frame in retained] == [0, 1]
    assert [frame["time_s"] for frame in retained] == [0.0, 0.1]
    assert [frame["action"][6] for frame in retained] == [-1.0, 1.0]


def test_filtered_payload_reindexes_time_and_video_frames() -> None:
    source_frames = [
        _frame(index, pose_action=[0.01, 0, 0, 0, 0, 0])
        for index in range(3)
    ]
    payload = {"episode": {"frame_count": 3}, "trajectory": deepcopy(source_frames)}
    filtered = filter_trajectory_payload(payload, [0, 2], frequency_hz=10.0)

    assert filtered["episode"]["frame_count"] == 2
    assert filtered["episode"]["frame_filter"]["removed_frame_count"] == 1
    assert [frame["index"] for frame in filtered["trajectory"]] == [0, 1]
    assert [frame["video_frame_index"] for frame in filtered["trajectory"]] == [0, 1]
    assert [frame["time_s"] for frame in filtered["trajectory"]] == [0.0, 0.1]
    assert payload["trajectory"] == source_frames


def test_filter_metadata_and_compact_ranges() -> None:
    metadata = frame_filter_metadata(5, 2)
    assert metadata["source_frame_count"] == 5
    assert metadata["removed_frame_count"] == 3
    assert metadata["source_adjacency"] is True
    assert _compact_ranges([5, 2, 3, 3, 8]) == [(2, 3), (5, 5), (8, 8)]
