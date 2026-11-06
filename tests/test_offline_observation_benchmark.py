from __future__ import annotations

import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from tasktol.benchmark.offline_observation_runner import (
    OfflineObservationBenchmarkConfig,
    _compare_inferences,
    _offline_infer_episode,
    compare_recorded_actions,
)


class _Policy:
    def __init__(self) -> None:
        self.observations: list[dict] = []
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def infer(self, observation: dict) -> dict:
        self.observations.append(observation)
        value = float(observation["observation/state"][0])
        return {"actions": np.full((4, 7), value, dtype=np.float32)}


def _write_video(path: Path, values: range) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(path), (4, 4), fps=10, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=1,
    )
    writer.send(None)
    for value in values:
        writer.send(np.full((4, 4, 3), value, dtype=np.uint8))
    writer.close()


def test_offline_inference_decodes_video_at_action_chunk_cadence(
    tmp_path: Path,
) -> None:
    frames = [
        {
            "index": index,
            "time_s": index / 10.0,
            "ee_state": {
                "position_m": [index, 0.0, 0.5],
                "rotation_vector_base_rad": [0.0, 0.0, 0.0],
            },
            "gripper_state": {
                "finger_positions_m": [0.03, 0.03],
                "aperture_m": 0.06,
            },
        }
        for index in range(5)
    ]
    (tmp_path / "rollout.json").write_text(json.dumps({
        "episode": {"instruction": "move the object"},
        "rollout": frames,
    }), encoding="utf-8")
    _write_video(tmp_path / "main_rgb.mp4", range(5))
    _write_video(tmp_path / "wrist_rgb.mp4", range(10, 15))

    policy = _Policy()
    result = _offline_infer_episode(policy, tmp_path, replan_steps=2)
    payload = json.loads(result.read_text(encoding="utf-8"))

    assert policy.reset_count == 1
    assert payload["source_frame_count"] == 5
    assert payload["inference_count"] == 3
    assert [row["source_frame_index"] for row in payload["inferences"]] == [0, 2, 4]
    assert [row["observation_state"][0] for row in payload["inferences"]] == [0, 2, 4]
    assert payload["inferences"][-1]["nominal_execution_chunk"] == {
        "start_frame_index": 4,
        "end_frame_index_exclusive": 5,
    }


def test_paired_action_comparison_preserves_raw_delta() -> None:
    left = [{
        "source_frame_index": 0,
        "response": {"actions": [[0.0] * 7, [1.0] * 7]},
    }]
    right = [{
        "source_frame_index": 0,
        "response": {"actions": [[1.0] * 7, [3.0] * 7]},
    }]
    comparison = _compare_inferences(left, right)[0]
    assert comparison["with_minus_without_tolerance"] == [
        [1.0] * 7,
        [2.0] * 7,
    ]
    assert comparison["compared_action_rows"] == 2
    assert comparison["maximum_l2"] == np.sqrt(28.0)


def test_offline_benchmark_defaults_to_no_domain_randomization() -> None:
    config = OfflineObservationBenchmarkConfig(
        tasks=("geometry_plate_box_upright",), seeds_per_task=2,
    )
    assert config.replan_steps == 10
    assert config.initial_seed == -1


def test_recorded_truth_alignment_truncation_and_source_integrity(tmp_path):
    source, output = tmp_path / "source", tmp_path / "result"
    source.mkdir()
    frames = [{
        "index": i, "video_frame_index": i, "time_s": i / 10,
        "ee_state": {"position_m": [i, 0, .5], "rotation_vector_base_rad": [0, 0, 0]},
        "gripper_state": {"finger_positions_m": [.03, .03]},
        "action": [i] * 7, "phase": "pregrasp",
    } for i in range(5)]
    trajectory = source / "trajectory.json"
    trajectory.write_text(json.dumps({"episode": {"instruction": "move"}, "trajectory": frames}))
    original = trajectory.read_bytes()
    _write_video(source / "main_rgb.mp4", range(5))
    _write_video(source / "wrist_rgb.mp4", range(5))
    result = compare_recorded_actions(_Policy(), source, output, replan_steps=2)
    assert result["source_unchanged"]
    assert trajectory.read_bytes() == original
    assert not (source / "inferences.json").exists()
    assert result["executed_prefix"]["compared_rows"] == 5
    assert result["full_chunks"]["compared_rows"] == 8
    chunks = json.loads((output / "inferences.json").read_text())["inferences"]
    assert [c["source_frame_index"] for c in chunks] == [0, 2, 4]
    assert [c["valid_truth_length"] for c in chunks] == [4, 3, 1]
    assert chunks[1]["truth"][0] == [2] * 7
    assert chunks[-1]["truth"] == [[4] * 7]
