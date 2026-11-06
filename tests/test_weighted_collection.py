from __future__ import annotations

import json
import sys
from pathlib import Path

import collect_dataset
from collect_dataset import (
    _non_franka_task_allowed,
    _prepare_curated_instructions,
    _weighted_job_progress,
    curated_collection_plan,
)
import tasktol.data.collector as collector
from tasktol.data.collector import CollectionConfig
from tasktol.data.task_sets import GEOMETRIC_BASIS_SUBCATEGORY


def test_default_weighted_plan_is_five_franka_copies() -> None:
    jobs = curated_collection_plan()
    assert len(jobs) == 25
    assert {job.robot_uid for job in jobs} == {"panda"}
    assert sum(job.episode_count for job in jobs) == 160
    assert len({job.output_dir for job in jobs}) == len(jobs)
    assert all(job.output_dir.parts[:2] == ("datasets", "panda") for job in jobs)

    counts = {job.task.task_id: job.episode_count for job in jobs}
    assert counts["press_button"] == 10
    assert counts["adjust_cylindrical_bottle"] == 20
    assert counts["adjust_rectangular_bottle"] == 10
    assert counts["rotate_knob"] == 15
    assert counts["box_to_narrow_box"] == 5
    assert "ball_plate_then_block_paper" not in counts
    assert "banana_plate_then_pear_bowl" not in counts
    assert sum(task_id.startswith("stack_") for task_id in counts) == 1


def test_every_training_task_can_prepare_and_load_its_instructions(tmp_path: Path) -> None:
    from tasktol.data.instructions import load_or_create_instructions

    jobs = curated_collection_plan(1, output_root=tmp_path)
    for job in jobs:
        _prepare_curated_instructions(job)
        path, instructions = load_or_create_instructions(job.output_dir, job.task.runtime_task)
        assert path.exists()
        assert instructions == list(job.task.instructions)
        assert all(not text.endswith((".", "?", "!")) for text in instructions)


def test_weighted_plan_scales_and_limits_registered_variants() -> None:
    jobs = curated_collection_plan(
        2, output_root=Path("custom_dataset"),
    )
    assert sum(job.episode_count for job in jobs) == 64
    by_task = {job.task.task_id: job for job in jobs}
    assert by_task["adjust_cylindrical_bottle"].variant_indices == (0, 1)
    assert by_task["adjust_rectangular_bottle"].variant_indices == (0,)
    assert by_task["adjust_cylindrical_bottle"].scene.runtime_scene == (
        "Adjust Cylindrical Bottle"
    )
    assert by_task["adjust_rectangular_bottle"].scene.runtime_scene == (
        "Adjust Rectangular Bottle"
    )
    assert by_task["geometry_plate_ball"].variant_indices is None

    for job in jobs:
        config = CollectionConfig(
            robot_uid=job.robot_uid,
            scene=job.scene.runtime_scene,
            task=job.task.runtime_task,
            batch_size=job.episode_count,
            output_dir=job.output_dir,
            variant_indices=job.variant_indices,
        )
        assert config.robot_uid == "panda"


def test_non_franka_weighted_plans_only_include_15_geometric_basis_tasks(
    tmp_path: Path,
) -> None:
    for robot_uid in ("xarm7", "ur5e"):
        jobs = curated_collection_plan(
            5, robot_uid=robot_uid, output_root=tmp_path,
        )
        assert len(jobs) == 15
        assert sum(job.episode_count for job in jobs) == 75
        assert {job.robot_uid for job in jobs} == {robot_uid}
        assert all(
            job.scene.subcategory == GEOMETRIC_BASIS_SUBCATEGORY
            for job in jobs
        )
        assert all(job.task.weight == 1 for job in jobs)


def test_non_franka_geometry_instructions_match_franka(
    tmp_path: Path,
) -> None:
    panda = curated_collection_plan(
        1, robot_uid="panda", output_root=tmp_path / "panda_source",
    )[0]
    xarm = curated_collection_plan(
        1, robot_uid="xarm7", output_root=tmp_path / "xarm_source",
    )[0]
    assert (panda.scene.scene_id, panda.task.task_id) == (
        xarm.scene.scene_id, xarm.task.task_id,
    )
    _prepare_curated_instructions(panda)
    _prepare_curated_instructions(xarm)
    panda_payload = json.loads(
        (panda.output_dir / "instructions.json").read_text(encoding="utf-8"),
    )
    xarm_payload = json.loads(
        (xarm.output_dir / "instructions.json").read_text(encoding="utf-8"),
    )
    assert xarm_payload == panda_payload


def test_non_franka_single_task_guard_uses_registered_geometry_pairs() -> None:
    geometry = curated_collection_plan(1, robot_uid="ur5e")[0]
    assert _non_franka_task_allowed(
        geometry.scene.runtime_scene, geometry.task.runtime_task,
    )
    assert not _non_franka_task_allowed("Click Bell", "Press the bell")


def test_single_task_can_lock_click_bell_to_gray_variant(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "gray_bell"
    monkeypatch.setattr(sys, "argv", [
        "collect_dataset.py",
        "--single-task",
        "--robot", "panda",
        "--scene", "Click Bell",
        "--task", "Click the bell",
        "--episodes", "200",
        "--variant-index", "0",
        "--output", str(output),
    ])
    args = collect_dataset.parse_args()
    captured: list[CollectionConfig] = []

    def fake_collect(config: CollectionConfig) -> Path:
        captured.append(config)
        return config.output_dir / "manifest.json"

    monkeypatch.setattr(collect_dataset, "collect_batch", fake_collect)
    manifests = collect_dataset._run_single_task(args)

    assert len(manifests) == 1
    assert captured[0].robot_uid == "panda"
    assert captured[0].batch_size == 200
    assert captured[0].variant_indices == (0,)
    assert captured[0].output_dir == output


def test_weighted_job_progress_resumes_to_target(
    tmp_path: Path,
) -> None:
    job = curated_collection_plan(2, output_root=tmp_path)[0]
    assert _weighted_job_progress(job, restart=False) == (
        job.episode_count, "overwrite",
    )

    job.output_dir.mkdir(parents=True)
    (job.output_dir / "manifest.json").write_text(
        '{"episode_count": 1, "episodes": [{}]}', encoding="utf-8",
    )
    assert _weighted_job_progress(job, restart=False) == (
        job.episode_count - 1, "append",
    )
    assert _weighted_job_progress(job, restart=True) == (
        job.episode_count, "overwrite",
    )

    (job.output_dir / "manifest.json").write_text(
        json.dumps({"episodes": [{}] * job.episode_count}), encoding="utf-8",
    )
    assert _weighted_job_progress(job, restart=False) == (0, "append")


def test_worker_exception_is_archived_and_retried(
    tmp_path: Path,
    monkeypatch,
) -> None:
    attempts = 0

    def fake_collect(
        config, episode_index, seed, instruction_index, instruction, progress=None,
    ):
        nonlocal attempts
        attempts += 1
        directory = collector._episode_directory(
            config.output_dir, episode_index, seed,
        )
        directory.mkdir(parents=True)
        if attempts == 1:
            raise RuntimeError("No placement candidate passed CPU filters")
        return {
            "episode_index": episode_index,
            "seed": seed,
            "path": directory.name,
            "frames": 10,
            "instruction_index": instruction_index,
            "instruction": instruction,
            "success": True,
            "termination_reason": "success",
        }

    monkeypatch.setattr(collector, "_collect_episode", fake_collect)
    monkeypatch.setattr(
        collector, "_task_metadata",
        lambda config, instruction_file: {
            "scene": config.scene,
            "task": config.task,
            "instruction_file": instruction_file,
        },
    )
    output = tmp_path / "retry_dataset"
    output.mkdir()
    tolerance_annotation = output / "tolerance_annotation.json"
    tolerance_annotation.write_text(
        '{"task_level_single_axis_bounds": {}}', encoding="utf-8",
    )
    counterfactual_trials = output / "counterfactual_trials.jsonl"
    counterfactual_trials.write_text('{"trial": 1}\n', encoding="utf-8")
    manifest = collector.collect_batch(CollectionConfig(
        scene="Blocks",
        task="Blue block -> plate",
        output_dir=output,
        batch_size=1,
        workers=1,
        maximum_attempts=2,
    ))
    assert attempts == 2
    assert manifest.exists()
    assert tolerance_annotation.read_text(encoding="utf-8") == (
        '{"task_level_single_axis_bounds": {}}'
    )
    assert counterfactual_trials.read_text(encoding="utf-8") == (
        '{"trial": 1}\n'
    )
    failures = list((output / "failed_episodes").glob("attempt_*"))
    assert len(failures) == 1
    assert (failures[0] / "failure.json").exists()
