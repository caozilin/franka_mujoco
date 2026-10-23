"""Deferred labels preserve the exact base trajectory and RGB alignment."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tasktol.data.tolerance_labels import (
    DATASET_SCHEMA_VERSION,
    TOLERANCE_LABEL_FILE,
    load_rotation_tolerance,
    trajectory_sha256,
    write_bayesian_tolerance_labels,
    write_tolerance_labels,
)


@pytest.fixture
def episode(tmp_path):
    frames = [{
        "index": i, "video_frame_index": i, "time_s": i / 10,
        "phase": phase, "subtask_index": i // 4,
        "action": [i * 0.001, 0., 0., 0., 0., 0., -1.],
        "nominal_target_pose": {"position_m": [0.4, 0., 0.5], "rotation_vector_base_rad": [np.pi, 0., 0.]},
    } for i, phase in enumerate(["pregrasp", "grasp", "postgrasp", "release"] * 2)]
    (tmp_path / "trajectory.json").write_text(json.dumps({
        "schema_version": DATASET_SCHEMA_VERSION,
        "episode": {"frame_count": len(frames), "seed": 123, "episode_index": 0},
        "trajectory": frames,
    }))
    for name in ("main_rgb.mp4", "wrist_rgb.mp4", "manifest.json"):
        (tmp_path / name).write_bytes(f"untouched {name}".encode())
    return tmp_path


def subtasks():
    return [{"subtask_index": i, "pregrasp": [0.1 + i / 10] * 6, "postgrasp": [0.3 + i / 10] * 6} for i in range(2)]


def write(episode, labels=None, **kwargs):
    return write_tolerance_labels(
        episode, subtasks() if labels is None else labels,
        expected_trajectory_sha256=trajectory_sha256(episode),
        source={"method": "external_label_script"}, **kwargs,
    )


def test_missing_labels_are_unknown_and_not_synthetic_zero(episode):
    assert load_rotation_tolerance(episode, require_labels=False) is None
    with pytest.raises(FileNotFoundError, match="no tolerance labels"):
        load_rotation_tolerance(episode)
    assert not (episode / TOLERANCE_LABEL_FILE).exists()


def test_roundtrip_preserves_all_base_files_and_strict_phase_semantics(episode):
    before = {p.name: p.read_bytes() for p in episode.iterdir()}
    path = write(episode)
    labels = load_rotation_tolerance(episode)
    assert labels.shape == (8, 6)
    np.testing.assert_allclose(labels[[0, 2, 4, 6], 0], [0.1, 0.3, 0.2, 0.4])
    np.testing.assert_array_equal(labels[[1, 3, 5, 7]], 0.)
    for name, content in before.items():
        assert (episode / name).read_bytes() == content
    document = json.loads(path.read_text())
    assert document["reference"] == "realtime_nominal"
    assert document["units"] == "rad"
    assert "tolerance_frame" not in path.read_text()
    with pytest.raises(FileExistsError):
        write(episode)


def test_job_fingerprint_rejects_wrong_episode_and_stale_labels(episode):
    digest = trajectory_sha256(episode)
    with pytest.raises(ValueError, match="different episode"):
        write_tolerance_labels(episode, subtasks(), expected_trajectory_sha256="0" * 64, source={"method": "BO"})
    path = write(episode)
    content = path.read_bytes()
    trajectory = episode / "trajectory.json"
    document = json.loads(trajectory.read_text())
    document["trajectory"][0]["action"][0] = 0.05
    trajectory.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="do not match"):
        load_rotation_tolerance(episode)
    with pytest.raises(ValueError, match="changed"):
        write_tolerance_labels(episode, subtasks(), expected_trajectory_sha256=digest, source={"method": "BO"}, overwrite=True)
    assert path.read_bytes() == content


@pytest.mark.parametrize("value", [[0.] * 5, [0.] * 7, [np.nan] * 6, [np.inf] * 6, [-0.1] * 6])
def test_invalid_values_are_rejected_before_any_label_is_written(episode, value):
    labels = subtasks()
    labels[0]["pregrasp"] = value
    with pytest.raises(ValueError, match="six finite nonnegative"):
        write(episode, labels)
    assert not (episode / TOLERANCE_LABEL_FILE).exists()


@pytest.mark.parametrize("variant", ["missing", "duplicate", "unknown", "strict", "frame"])
def test_labels_require_unambiguous_complete_subtask_coverage(episode, variant):
    labels = subtasks()
    if variant == "missing":
        del labels[1]["postgrasp"]
    elif variant == "duplicate":
        labels.append(deepcopy(labels[0]))
    elif variant == "unknown":
        labels[1]["subtask_index"] = 9
    else:
        labels[0]["grasp" if variant == "strict" else "tolerance_frame_code"] = [0.] * 6
    with pytest.raises(ValueError):
        write(episode, labels)


@pytest.mark.parametrize("variant", ["index", "time", "action", "schema", "stage"])
def test_malformed_base_trajectory_cannot_receive_labels(episode, variant):
    path = episode / "trajectory.json"
    document = json.loads(path.read_text())
    frame = document["trajectory"][0]
    if variant == "index":
        frame["video_frame_index"] = 1
    elif variant == "time":
        frame["time_s"] = 0.1
    elif variant == "action":
        frame["action"] = [0.] * 13
    elif variant == "schema":
        document["schema_version"] = "7.0"
    else:
        frame["tolerance_frame_code"] = [1., 0.]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        write(episode)


def test_bayesian_adapter_uses_selected_caps_per_subtask_in_radians(episode):
    raw = dict(success=True, trajectory_complete=True, velocity_rad_s=0.2,
        pre_caps_deg=[30.] * 6, post_caps_deg=[30.] * 6,
        rollout={"semantic_subtask_index": 0, "subtask_release_statistics": [
            {phase: {"negative": [1.123456789 + i, 3., 5.], "positive": [2., 4., 6.]}
             for phase in ("pregrasp", "postgrasp")} for i in range(2)]})
    path = episode / "selected_trial.json"
    content = json.dumps(raw).encode()
    path.write_bytes(content)
    observation = dict(raw, raw_trial_path=str(path), raw_trial_sha256=hashlib.sha256(content).hexdigest())
    # A single annotated subtask cannot label another subtask from its peaks.
    with pytest.raises(ValueError, match='Missing tolerance labels'):
        write_bayesian_tolerance_labels(episode, observation, expected_trajectory_sha256=trajectory_sha256(episode))
    raw2 = json.loads(json.dumps(raw))
    raw2['rollout']['semantic_subtask_index'] = 1
    raw2['pre_caps_deg'][0] = 12.3456789
    path2 = episode / 'selected_trial_1.json'
    content2 = json.dumps(raw2).encode()
    path2.write_bytes(content2)
    observation2 = dict(raw2, raw_trial_path=str(path2), raw_trial_sha256=hashlib.sha256(content2).hexdigest())
    write_bayesian_tolerance_labels(episode, [observation, observation2], expected_trajectory_sha256=trajectory_sha256(episode))
    values = load_rotation_tolerance(episode)
    np.testing.assert_allclose(values[0], np.radians([30.]*6))
    np.testing.assert_allclose(values[4, 0], np.radians(12.3456789))
    doc = json.loads((episode / TOLERANCE_LABEL_FILE).read_text())
    assert doc["source"]["observations"][0]["raw_trial_sha256"] == observation["raw_trial_sha256"]
    assert doc["source"]["observations"][0]["actual_pre_release_peaks_deg"][0] == 1.123456789
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        write_bayesian_tolerance_labels(episode, observation, expected_trajectory_sha256=trajectory_sha256(episode), overwrite=True)


def test_label_cli_uses_only_the_supplement_file(episode, monkeypatch, capsys):
    from annotate_dataset_tolerance import main

    request = episode / "request.json"
    request.write_text(json.dumps({"trajectory_sha256": trajectory_sha256(episode), "subtasks": subtasks(), "source": {"method": "BO"}}))
    monkeypatch.setattr(sys, "argv", ["annotate_dataset_tolerance.py", str(episode), "--labels", str(request)])
    main()
    assert TOLERANCE_LABEL_FILE in capsys.readouterr().out
    assert load_rotation_tolerance(episode).shape == (8, 6)
