"""Legacy label reuse requires evidence from the current shared replay backend."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

import regenerate_phase_end_fps_dataset as dataset
from tasktol.data.tolerance_labels import (
    load_rotation_tolerance,
    tolerance_label_metadata,
    write_tolerance_labels,
)


def test_source_manifest_snapshot_preserves_provenance_after_old_tolerance_deletion(tmp_path, monkeypatch):
    source = tmp_path / "source"
    work = tmp_path / "work"
    output = tmp_path / "output"
    source.mkdir()
    work.mkdir()
    output.mkdir()
    monkeypatch.setattr(dataset, "SOURCE_DATASET", source)
    monkeypatch.setattr(dataset, "WORK", work)
    monkeypatch.setattr(dataset, "OUTPUT_DATASET", output)
    live = source / "dataset_manifest.json"
    live.write_text('{"tolerance_episodes":160}')
    assert dataset.source_dataset_manifest_path() == live
    snapshot = work / "source_dataset_manifest.json"
    shutil.copy2(live, snapshot)
    live.write_text('{"tolerance_episodes":0}')
    assert dataset.source_dataset_manifest_path() == snapshot
    assert dataset.read(dataset.source_dataset_manifest_path())["tolerance_episodes"] == 160
    published = output / "source_dataset_manifest.json"
    shutil.copy2(snapshot, published)
    snapshot.unlink()
    assert dataset.source_dataset_manifest_path() == published
    assert dataset.read(dataset.source_dataset_manifest_path())["tolerance_episodes"] == 160


@pytest.fixture(params=(True, False), ids=("with_aliases", "pair_label_without_aliases"))
def legacy_pair(tmp_path, monkeypatch, request):
    source = tmp_path / "source"
    source.mkdir()
    frames = [dict(index=index, video_frame_index=index, time_s=index / 10,
                   phase=phase, subtask_index=0, action=[0.] * 6 + [-1.])
              for index, phase in enumerate(("pregrasp", "grasp", "postgrasp", "release"))]
    (source / "trajectory.json").write_text(json.dumps(dict(
        schema_version="8.0", episode=dict(frame_count=4), trajectory=frames,
    )))
    for name in ("main_rgb.mp4", "wrist_rgb.mp4"):
        (source / name).write_bytes(name.encode())
    trial = tmp_path / "trial.json"
    trial.write_text("{}")
    write_tolerance_labels(
        source, [dict(subtask_index=0, pregrasp=[.1] * 6, postgrasp=[.1] * 6)],
        expected_trajectory_sha256=dataset.sha256(source / "trajectory.json"),
        source=dict(method="CBO", selected_trials=[dict(path=str(trial), sha256=dataset.sha256(trial))],
                    observed_to_semantic_subtask={"0": 0}),
    )
    label_path = source / "tolerance_labels.json"
    label = dataset.read(label_path)
    if not request.param:
        del label["source"]["observed_to_semantic_subtask"]
    label.update(coordinate_convention="fixed_axis_xyz_rpy",
                 rotation_composition="Rz(yaw) @ Ry(pitch) @ Rx(roll)")
    label_path.write_text(json.dumps(label))
    target = tmp_path / "target"
    shutil.copytree(source, target)
    vector_root = tmp_path / "vectors"
    monkeypatch.setattr(dataset, "VECTOR_ROOT", vector_root)
    record_path = vector_root / "task" / "seed_7.json"
    record_path.parent.mkdir(parents=True)
    record = dict(
        task="task", seed=7, success=True,
        trajectory_sha256=dataset.sha256(source / "trajectory.json"),
        label_path=str(label_path), label_sha256=dataset.sha256(label_path), trial_path=str(trial),
        trial_sha256=dataset.sha256(trial), selected_point=np.degrees([.1] * 12).tolist(),
        vector_deg=[3., 0., 0., 0., 4., 0.],
        evaluation=dict(trajectory_complete=True,
            sqp_subtask_stage_final_release_deg=[dict(subtask_index=0, pregrasp=[3., 0., 0.],
                                                     postgrasp=[0., 4., 0.])],
            sqp_subtask_stage_release_sample_counts=[dict(subtask_index=0, pregrasp=1, postgrasp=1)]),
    )
    record_path.write_text(json.dumps(record))
    return source, target, record_path


def test_revalidated_copy_uses_current_labels_without_editing_source_or_base_files(legacy_pair):
    source, target, record_path = legacy_pair
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    dataset.prepare_nominal_labels(source, target, "task", 7)
    label = dataset.read(target / "tolerance_labels.json")
    assert label["coordinate_convention"] == tolerance_label_metadata()["coordinate_convention"]
    assert label["subtasks"] == json.loads(original["tolerance_labels.json"])["subtasks"]
    assert label["source"]["observed_to_semantic_subtask"] == {"0": 0}
    evidence = label["source"]["chart_revalidation"]
    assert evidence["source_label_sha256"] == dataset.sha256(source / "tolerance_labels.json")
    assert evidence["phase_end_record_sha256"] == dataset.sha256(record_path)
    assert not evidence["cbo_search_rerun"]
    np.testing.assert_allclose(load_rotation_tolerance(target)[[0, 2]], .1)
    np.testing.assert_array_equal(load_rotation_tolerance(target)[[1, 3]], 0.)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    for name in ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4"):
        assert (target / name).read_bytes() == original[name]
    first = (target / "tolerance_labels.json").read_bytes()
    dataset.prepare_nominal_labels(source, target, "task", 7)
    assert (target / "tolerance_labels.json").read_bytes() == first


def test_source_rename_preserves_cached_labels_and_replay_hashes(legacy_pair):
    source, target, record_path = legacy_pair
    dataset.prepare_nominal_labels(source, target, "task", 7)
    label_digest = dataset.sha256(target / "tolerance_labels.json")
    record_digest = dataset.sha256(record_path)
    renamed = source.with_name("nominal_source")
    source.rename(renamed)
    dataset.prepare_nominal_labels(renamed, target, "task", 7)
    assert dataset.sha256(target / "tolerance_labels.json") == label_digest
    assert dataset.sha256(record_path) == record_digest
    np.testing.assert_allclose(load_rotation_tolerance(target)[[0, 2]], .1)


@pytest.mark.parametrize("damage", ["failure", "incomplete", "label", "vector", "point", "trial"])
def test_legacy_caps_require_successful_matching_replay(legacy_pair, damage):
    source, target, record_path = legacy_pair
    record = dataset.read(record_path)
    if damage == "failure":
        record["success"] = False
    elif damage == "incomplete":
        record["evaluation"]["trajectory_complete"] = False
    elif damage == "label":
        record["label_sha256"] = "0" * 64
    elif damage == "vector":
        record["vector_deg"][0] += 1
    elif damage == "point":
        record["selected_point"][0] += 1
    else:
        Path(record["trial_path"]).write_text('{"changed": true}')
    record_path.write_text(json.dumps(record))
    before = (target / "tolerance_labels.json").read_bytes()
    with pytest.raises(ValueError):
        dataset.prepare_nominal_labels(source, target, "task", 7)
    assert (target / "tolerance_labels.json").read_bytes() == before


def test_revalidation_never_overwrites_modified_target_labels(legacy_pair):
    source, target, _ = legacy_pair
    dataset.prepare_nominal_labels(source, target, "task", 7)
    label_path = target / "tolerance_labels.json"
    label = deepcopy(dataset.read(label_path))
    label["subtasks"][0]["pregrasp"][0] = .2
    label_path.write_text(json.dumps(label))
    before = label_path.read_bytes()
    with pytest.raises(ValueError, match="Revalidated nominal labels changed"):
        dataset.prepare_nominal_labels(source, target, "task", 7)
    assert label_path.read_bytes() == before
