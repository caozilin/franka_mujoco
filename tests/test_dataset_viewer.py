"""Read-only API and byte-range checks for the local dataset viewer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pytest

from tasktol.data.viewer import DatasetCatalog, create_server
from tasktol.data.viewer.server import dataset_display_name
from tasktol.data.tolerance_labels import trajectory_sha256, write_tolerance_labels


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(root: Path) -> tuple[str, str]:
    dataset_name = "blocks_task"
    episode_name = "episode_0000_seed_-1"
    dataset = root / dataset_name
    episode = dataset / episode_name
    episode.mkdir(parents=True)
    _write_json(dataset / "task_metadata.json", {
        "schema_version": "3.0", "scene": "Blocks", "task_id": "Blue block -> plate",
        "task_name": "Place the block", "frequency_hz": 10.0,
    })
    _write_json(dataset / "instructions.json", {"instructions": ["Place the block"]})
    _write_json(dataset / "manifest.json", {
        "instruction_file": "instructions.json",
        "episodes": [{"path": episode_name, "seed": -1, "frames": 1, "success": True}],
    })
    _write_json(episode / "trajectory.json", {
        "episode": {
            "seed": -1,
            "domain_randomization": {"object_layout": {"minimum_clearance_m": float("inf")}},
        },
        "stage_annotations": [], "trajectory": [{"index": 0}],
    })
    (episode / "main_rgb.mp4").write_bytes(bytes(range(32)))
    (episode / "wrist_rgb.mp4").write_bytes(bytes(range(32, 64)))
    return dataset_name, episode_name


def _benchmark_fixture(root: Path) -> tuple[str, str]:
    relative = "blocks_task/20260722_000000_000000"
    episode_name = "episode_0000_seed_-1"
    run = root / relative
    episode = run / episode_name
    episode.mkdir(parents=True)
    _write_json(run / "benchmark.json", {
        "status": "complete",
        "task": {
            "scene": "Blocks", "task_id": "Blue block -> plate",
            "task_name": "Place the block",
        },
        "configuration": {"frequency_hz": 10.0, "tolerance_mode": "dataset-oracle"},
        "policy_server": {"metadata": {"config": "pi05_franka_mujoco"}},
        "episodes": [{
            "path": episode_name, "seed": -1, "frames": 1,
            "success": False, "termination_reason": "timeout",
        }],
    })
    _write_json(episode / "rollout.json", {
        "episode": {
            "scene": "Blocks", "task": "Blue block -> plate",
            "instruction": "Place the block", "seed": -1,
            "frequency_hz": 10.0, "tolerance_mode": "dataset-oracle",
            "oracle_tolerance": {
                "pregrasp": {
                    "phase": "pregrasp",
                    "stage_target_pose": {
                        "position_m": [0.5, 0.1, 0.8],
                        "rotation_vector_base_rad": [3.14, 0.0, 0.0],
                    },
                    "tolerance_frame_rotation_vector_base_rad": [0.0, 0.0, -3.14],
                    "rotation_tolerance_rad": [0.0, 0.0, 0.52, 0.52, 0.0, 0.0],
                },
                "postgrasp": {
                    "phase": "postgrasp",
                    "stage_target_pose": {
                        "position_m": [0.6, -0.1, 0.8],
                        "rotation_vector_base_rad": [3.14, 0.0, 0.0],
                    },
                    "tolerance_frame_rotation_vector_base_rad": [0.0, 0.0, -3.14],
                    "rotation_tolerance_rad": [0.0, 0.0, 0.0, 0.0, 0.78, 0.78],
                },
            },
            "result": {"success": False, "termination_reason": "timeout"},
        },
        "trajectory_metrics": {"samples": 1},
        "rollout": [{
            "index": 0, "phase": "pregrasp",
            "ee_state": {"position_m": [0.3, 0.0, 0.9], "rotation_vector_base_rad": [3.14, 0.0, 0.0]},
            "vla_nominal_target_pose": {"position_m": [0.31, 0.0, 0.9], "rotation_vector_base_rad": [3.14, 0.0, 0.0]},
            "tolerance": {"mode": "dataset-oracle", "actual_task_error_rad": [0.0, 0.1, 0.0]},
        }],
    })
    (episode / "main_rgb.mp4").write_bytes(bytes(range(32)))
    (episode / "wrist_rgb.mp4").write_bytes(bytes(range(32, 64)))
    return relative, episode_name


def test_dataset_display_names_are_specific_and_unambiguous() -> None:
    assert dataset_display_name(
        "Geometry Plate - Lying Box", "Blue block -> plate", "Place the block",
    ) == "Lying rectangular block → tray"
    assert dataset_display_name(
        "Geometry Region - Upright Cylinder", "Place the object on the paper",
        "Place the object on the white region",
    ) == "Upright cylinder → white region"
    assert dataset_display_name(
        "Blocks", "Blue block -> plate", "Place the block",
    ) == "Blue block → plate"


def _parallel_fixture(tmp_path, subdir="benchmark_results"):
    source = tmp_path / "legacy_source"
    run, original = _benchmark_fixture(source)
    root = tmp_path / subdir
    suite = root / "parallel_run"
    task = suite / "jobs/off/blocks_task"
    episode = task / "0000_seed_200/attempt_0001/episode"
    shutil.copytree(source / run / original, episode)
    job = dict(
        job_id="off/blocks_task/0000_seed_200",
        config=dict(robot_uid="panda", tolerance_mode="off", maximum_steps=None),
        task=dict(scene="Blocks", task_id="Blue block -> plate", task_name="Place the block",
                  maximum_steps=100),
        environment_randomization=True,
    )
    _write_json(suite / "plan.json", {"jobs": [job], "model": {"policy_config": "test_9000"}})
    _write_json(suite / "suite.json", {"benchmark_version": "parallel-1.0", "status": "running"})
    result = dict(status="complete", job_id=job["job_id"], episode_path=str(episode),
                  result=dict(seed=200, frames=1, success=False, termination_reason="timeout"))
    _write_json(task / "0000_seed_200/result.json", result)
    return root, task, episode, result


def test_default_viewer_unifies_results_without_moving_files(tmp_path):
    _fixture(tmp_path / "datasets")
    legacy, _ = _benchmark_fixture(tmp_path / "benchmark_results")
    root, task, episode, _ = _parallel_fixture(tmp_path, "analysis_results")
    before = (episode / "main_rgb.mp4").read_bytes()
    catalog = DatasetCatalog(tmp_path / "datasets")
    entries = catalog.list_datasets()
    assert len(entries) == 3
    benchmarks = {item["relative_path"]: item for item in entries if item["source_type"] == "benchmark"}
    assert f"benchmark_results/{legacy}" in benchmarks
    assert benchmarks[f"benchmark_results/{legacy}"]["directory_times"]["benchmark_results"] > 0
    parallel_id = "analysis_results/parallel_run/jobs/off/blocks_task"
    assert parallel_id in benchmarks
    assert benchmarks[parallel_id]["directory_times"]["analysis_results/parallel_run"] > 0
    row = benchmarks[parallel_id]["episodes"][0]
    assert catalog.media(parallel_id, row["path"], "main_rgb.mp4", "benchmark") == episode / "main_rgb.mp4"
    assert (episode / "main_rgb.mp4").read_bytes() == before
    # A subsequent experiment is discovered by the same already-running catalogue.
    _benchmark_fixture(tmp_path / "analysis_results" / "later_experiment")
    assert len(catalog.list_datasets()) == 4


def test_unified_benchmark_namespace_cannot_read_other_workspace_files(tmp_path):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "secret.txt").write_text("not a rollout")
    (tmp_path / "analysis_results").mkdir()
    (tmp_path / "analysis_results" / "escape").symlink_to(tmp_path / "secret.txt")
    catalog = DatasetCatalog(tmp_path / "datasets")
    for name in ["secret.txt", "analysis_results/../secret.txt", "analysis_results/escape"]:
        with pytest.raises(ValueError, match="escapes"):
            catalog._resolve(name, "benchmark")


def test_default_viewer_discovers_sibling_openpi_rollouts(tmp_path):
    workspace = tmp_path / "franka_mujoco"
    _fixture(workspace / "datasets")
    _, _, episode, _ = _parallel_fixture(tmp_path, "openpi/analysis/eval_run/results")
    catalog = DatasetCatalog(workspace / "datasets")
    entries = catalog.list_datasets()
    entry, = [item for item in entries if item["source_type"] == "benchmark"]
    relative = "openpi-analysis/eval_run/results/parallel_run/jobs/off/blocks_task"
    assert entry["relative_path"] == relative
    row, = entry["episodes"]
    assert catalog.episode(relative, row["path"], "benchmark")["trajectory"][0]["index"] == 0
    assert catalog.media(relative, row["path"], "main_rgb.mp4", "benchmark") == episode / "main_rgb.mp4"
    secret = tmp_path / "openpi" / "outside.txt"
    secret.write_text("not a rollout")
    (secret.parent / "analysis" / "escape").symlink_to(secret)
    for path in ("openpi-analysis/../outside.txt", "openpi-analysis/escape"):
        with pytest.raises(ValueError, match="escapes"):
            catalog._resolve(path, "benchmark")


def test_parallel_jobs_are_live_read_only_benchmark_records(tmp_path):
    root, task, episode, result = _parallel_fixture(tmp_path)
    catalog = DatasetCatalog(tmp_path / "missing_datasets", root)
    entry, = catalog.list_datasets()
    assert entry["source_type"] == "benchmark"
    assert entry["episode_count"] == 1
    assert entry["tolerance_mode"] == "off"
    assert entry["episodes"][0]["success"] is False  # Valid task failure is still viewable.
    relative = task.relative_to(root).as_posix()
    episode_path = entry["episodes"][0]["path"]
    before = (episode / "rollout.json").read_bytes()
    payload = catalog.episode(relative, episode_path, "benchmark")
    assert payload["trajectory"][0]["index"] == 0
    assert (episode / "rollout.json").read_bytes() == before
    assert catalog.media(relative, episode_path, "main_rgb.mp4", "benchmark") == episode / "main_rgb.mp4"
    assert not list(root.rglob("benchmark.json"))  # No synthetic exports were written.
    result["status"] = "failed"
    _write_json(task / "0000_seed_200/result.json", result)
    assert catalog.list_datasets() == []  # Re-read status; no empty menu or stale cache.


def test_rollout_recency_uses_committed_results_instead_of_directory_mtime(tmp_path):
    root, task, _, result = _parallel_fixture(tmp_path)
    legacy, _ = _benchmark_fixture(root)
    result_path = task / "0000_seed_200/result.json"
    plan_path = task.parents[2] / "plan.json"
    plan = json.loads(plan_path.read_text())
    running_id = "off/blocks_task/0001_seed_201"
    plan["jobs"].append({**plan["jobs"][0], "job_id": running_id})
    _write_json(plan_path, plan)
    unfinished = task / "0001_seed_201/result.json"
    unfinished.parent.mkdir()
    _write_json(unfinished, {**result, "job_id": running_id, "status": "running"})
    os.utime(unfinished, (800, 800))
    os.utime(result_path, (300, 300))
    os.utime(task, (100, 100))
    os.utime(root / legacy / "benchmark.json", (200, 200))
    catalog = DatasetCatalog(tmp_path / "missing", root)
    timestamps = {entry["relative_path"]: entry["updated_at_unix_s"]
                  for entry in catalog.list_datasets()}
    assert timestamps[task.relative_to(root).as_posix()] == 300
    assert timestamps[legacy] == 200
    os.utime(result_path, (400, 400))
    updated = next(entry for entry in catalog.list_datasets()
                   if entry["relative_path"] == task.relative_to(root).as_posix())
    assert updated["updated_at_unix_s"] == 400


def test_parallel_viewer_rejects_episode_paths_outside_job(tmp_path):
    root, task, episode, result = _parallel_fixture(tmp_path)
    result["episode_path"] = str(tmp_path / "outside")
    _write_json(task / "0000_seed_200/result.json", result)
    with pytest.raises(ValueError, match="escapes"):
        DatasetCatalog(tmp_path / "missing", root).list_datasets()


def test_parallel_viewer_does_not_publish_incomplete_attempt(tmp_path):
    root, task, episode, result = _parallel_fixture(tmp_path)
    (episode / "main_rgb.mp4").unlink()
    catalog = DatasetCatalog(tmp_path / "missing", root)
    assert catalog.list_datasets() == []


def test_parallel_viewer_hides_preflight_until_first_committed_rollout(tmp_path):
    root, task, episode, result = _parallel_fixture(tmp_path)
    suite_root = task.parents[2]
    result_path = task / "0000_seed_200/result.json"
    result_path.unlink()
    _write_json(suite_root / "suite.json", {
        "benchmark_version": "parallel-1.0", "status": "planned",
    })
    before = (suite_root / "plan.json").read_bytes()
    catalog = DatasetCatalog(tmp_path / "missing", root)
    assert catalog.list_datasets() == []
    assert (suite_root / "plan.json").read_bytes() == before
    assert (episode / "main_rgb.mp4").is_file()
    _write_json(suite_root / "suite.json", {
        "benchmark_version": "parallel-1.0", "status": "running",
    })
    _write_json(result_path, result)
    entry, = catalog.list_datasets()
    assert entry["episode_count"] == 1


def test_viewer_hides_empty_legacy_benchmark_without_deleting_it(tmp_path):
    root = tmp_path / "benchmark_results"
    relative, _ = _benchmark_fixture(root)
    summary_path = root / relative / "benchmark.json"
    summary = json.loads(summary_path.read_text())
    summary["episodes"] = []
    _write_json(summary_path, summary)
    catalog = DatasetCatalog(tmp_path / "missing", root)
    assert catalog.list_datasets() == []
    assert json.loads(summary_path.read_text()) == summary


def test_catalog_can_show_benchmarks_without_a_dataset_root(tmp_path) -> None:
    dataset_root = tmp_path / "missing_datasets"
    benchmark_root = tmp_path / "benchmark_results"
    benchmark_name, _ = _benchmark_fixture(benchmark_root)

    catalog = DatasetCatalog(dataset_root, benchmark_root)
    listed = catalog.list_datasets()

    assert not dataset_root.exists()
    assert len(listed) == 1
    assert listed[0]["source_type"] == "benchmark"
    assert listed[0]["relative_path"] == benchmark_name


def test_recent_catalog_prioritizes_modified_folders_and_direct_lookup_can_open_history(tmp_path):
    root = tmp_path / "benchmark_results"
    relative, episode_name = _benchmark_fixture(root)
    summary_path = root / relative / "benchmark.json"
    summary = json.loads(summary_path.read_text())
    summary["episodes"][0]["environment_randomization"] = {"example": 1}
    _write_json(summary_path, summary)
    os.utime(root / "blocks_task", (100, 100))
    for index in range(5):
        folder = root / f"recent_{index}"
        folder.mkdir()
        os.utime(folder, (200 + index, 200 + index))
    recent, _ = _benchmark_fixture(root / "recent_4")
    recent_relative = f"recent_4/{recent}"
    catalog = DatasetCatalog(tmp_path / "datasets")

    entry, = catalog.list_datasets(recent=True, compact=True)
    assert entry["relative_path"] == f"benchmark_results/{recent_relative}"
    assert "directory_times" not in entry
    assert len(catalog.list_datasets(compact=True)) == 2
    direct = catalog.dataset_index_entry(f"benchmark_results/{relative}", "benchmark")
    assert direct["episodes"] == [{
        "path": episode_name, "seed": -1, "frames": 1, "success": False,
        "termination_reason": "timeout",
    }]


def test_schema8_viewer_reads_optional_labels_without_changing_base_data(tmp_path) -> None:
    name, episode_name = _fixture(tmp_path)
    episode = tmp_path / name / episode_name
    trajectory = episode / "trajectory.json"
    _write_json(trajectory, {
        "schema_version": "8.0",
        "episode": {"frame_count": 1},
        "trajectory": [{
            "index": 0, "video_frame_index": 0, "time_s": 0.,
            "action": [0.] * 7, "phase": "pregrasp", "subtask_index": 0,
            "nominal_target_pose": {"position_m": [0.4, 0., 0.5], "rotation_vector_base_rad": [np.pi, 0., 0.]},
        }],
    })
    content = trajectory.read_bytes()
    catalog = DatasetCatalog(tmp_path)
    pending = catalog.episode(name, episode_name)
    assert pending["tolerance_label_status"] == "unlabeled"
    assert pending["trajectory"][0]["rotation_tolerance_rad"] is None
    assert "stage_annotations" not in pending
    write_tolerance_labels(
        episode, [{"subtask_index": 0, "pregrasp": [0.1] * 6}],
        expected_trajectory_sha256=trajectory_sha256(episode), source={"method": "test"},
    )
    labeled = catalog.episode(name, episode_name)
    assert labeled["tolerance_label_status"] == "labeled"
    assert labeled["trajectory"][0]["rotation_tolerance_rad"] == [0.1] * 6
    assert "tolerance_frame_code" not in json.dumps(labeled)
    assert trajectory.read_bytes() == content


def test_catalog_and_http_range() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        dataset_name, episode_name = _fixture(root)
        benchmark_root = root / "benchmark_results"
        benchmark_name, benchmark_episode = _benchmark_fixture(benchmark_root)
        rollout_path = (
            benchmark_root / benchmark_name / benchmark_episode / "rollout.json"
        )
        rollout = json.loads(rollout_path.read_text(encoding="utf-8"))
        oracle = rollout["episode"]["oracle_tolerance"]
        first_subtask = {
            "index": 0,
            "label": "Red cube",
            "pregrasp": oracle["pregrasp"],
            "postgrasp": oracle["postgrasp"],
        }
        second_subtask = json.loads(json.dumps(first_subtask))
        second_subtask.update({"index": 1, "label": "Green cube"})
        second_subtask["pregrasp"]["stage_target_pose"]["position_m"][0] = 0.9
        oracle["subtasks"] = [first_subtask, second_subtask]
        second_frame = json.loads(json.dumps(rollout["rollout"][0]))
        second_frame.update({"index": 1, "subtask_index": 1})
        rollout["rollout"].append(second_frame)
        _write_json(rollout_path, rollout)
        catalog = DatasetCatalog(root, benchmark_root)
        listed = catalog.list_datasets()
        assert len(listed) == 2
        assert listed[0]["relative_path"] == dataset_name
        assert {item["source_type"] for item in listed} == {"dataset", "benchmark"}
        episode_payload = catalog.episode(dataset_name, episode_name)
        assert episode_payload["trajectory"][0]["index"] == 0
        camera = episode_payload["viewer"]["default_main_camera"]
        assert camera["source"] == "unrandomized MuJoCo front_view"
        assert abs(np.linalg.norm(camera["forward_world"]) - 1.0) < 1e-9
        rollout_payload = catalog.episode(
            benchmark_name, benchmark_episode, "benchmark",
        )
        assert rollout_payload["trajectory"][0]["nominal_target_pose"]["position_m"][0] == 0.31
        assert rollout_payload["trajectory"][0]["stage_annotation_id"] == 0
        assert rollout_payload["trajectory"][1]["stage_annotation_id"] == 4
        assert len(rollout_payload["stage_annotations"]) == 8
        assert rollout_payload["stage_annotations"][4]["stage_target_pose"]["position_m"][0] == 0.9
        assert rollout_payload["stage_annotations"][0]["rotation_tolerance_rad"][3] == 0.52
        assert rollout_payload["dataset"]["source_type"] == "benchmark"

        # The policy rollout schema is rendered through one dynamic
        # annotation per frame. In tolerance-off mode the prediction remains
        # visible instead of being zeroed by runtime ranged_axes.
        rollout = json.loads(rollout_path.read_text(encoding="utf-8"))
        first = rollout["rollout"][0]
        first["tolerance"] = {
            "mode": "off",
            "ranged_axes": [False, False, False],
        }
        first["task_tolerance_ground_truth"] = {
            "phase": "pregrasp",
            "subtask_index": 0,
            "stage_target_pose": {
                "position_m": [0.55, 0.05, 0.82],
                "rotation_matrix": [
                    [1.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, -1.0],
                ],
                "rotation_vector_base_rad": [3.141592653589793, 0.0, 0.0],
            },
            "rotation_tolerance_rad": [0.0, 0.0, 0.52, 0.52, 0.0, 0.0],
        }
        first["policy_task_tolerance_prediction"] = {
            "descriptor_filter": {
                "rotation_tolerance_rad": [0.01, 0.02, 0.3, 0.4, 0.05, 0.06],
            },
        }
        _write_json(rollout_path, rollout)
        dynamic_payload = catalog.episode(
            benchmark_name, benchmark_episode, "benchmark",
        )
        dynamic = dynamic_payload["trajectory"][0][
            "viewer_tolerance_annotation"
        ]
        assert dynamic["stage_target_pose"]["position_m"] == [0.55, 0.05, 0.82]
        np.testing.assert_allclose(
            dynamic["stage_target_pose"]["rotation_vector_base_rad"],
            (np.pi, 0.0, 0.0), atol=1e-12,
        )
        np.testing.assert_allclose(
            dynamic["rotation_tolerance_rad"],
            (0.01, 0.02, 0.3, 0.4, 0.05, 0.06),
        )
        assert dynamic["viewer_parameter_source"] == {
            "stage_target_pose": "seeded_preset_ground_truth",
            "rotation_tolerance": "policy_tolerance_not_applied",
        }
        assert dynamic["viewer_respect_runtime_ranged_axes"] is False

        server = create_server(root, port=0, benchmark_root=benchmark_root)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            with urlopen(f"{base}/api/datasets") as response:
                sources = json.load(response)["datasets"]
                assert len(sources) == 2
                assert all(item["task_id"] == "Blue block -> plate" for item in sources)
                assert all(item["display_name"] == "Blue block → plate" for item in sources)
            with urlopen(f"{base}/api/datasets?view=recent") as response:
                recent = json.load(response)["datasets"]
                assert {entry["source_type"] for entry in recent} == {"dataset", "benchmark"}
            with urlopen(f"{base}/api/datasets?{urlencode({'dataset': dataset_name})}") as response:
                direct, = json.load(response)["datasets"]
                assert direct["episodes"][0]["path"] == episode_name
            episode_query = urlencode({
                "dataset": dataset_name, "episode": episode_name,
            })
            with urlopen(f"{base}/api/episode?{episode_query}") as response:
                raw_episode = response.read()
                assert b"Infinity" not in raw_episode
                assert json.loads(raw_episode)["episode"]["domain_randomization"][
                    "object_layout"
                ]["minimum_clearance_m"] is None
            query = urlencode({"dataset": dataset_name, "episode": episode_name, "stream": "main_rgb.mp4"})
            request = Request(f"{base}/media?{query}", headers={"Range": "bytes=4-9"})
            with urlopen(request) as response:
                assert response.status == 206
                assert response.headers["Content-Range"] == "bytes 4-9/32"
                assert response.read() == bytes(range(4, 10))
            rollout_query = urlencode({
                "source": "benchmark", "dataset": benchmark_name,
                "episode": benchmark_episode,
            })
            with urlopen(f"{base}/api/episode?{rollout_query}") as response:
                assert json.load(response)["dataset"]["source_type"] == "benchmark"
            with urlopen(f"{base}/") as response:
                html = response.read().decode("utf-8")
                assert "TaskTol Dataset Studio" in html
                assert 'id="toleranceFilter"' in html
                assert '<option value="all">全部</option>' in html
                assert '<option value="nominal">仅无容差</option>' in html
                assert '<option value="tolerance">仅容差</option>' in html
                assert "data-speed=\"0.5\"" in html
                assert "actionTranslationChart" in html
                assert "actionRotationChart" in html
                assert "actionGripperChart" in html
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    test_catalog_and_http_range()
    print("Dataset viewer API and media-range checks passed")
