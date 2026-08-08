from __future__ import annotations

import json
from pathlib import Path

from collect_dataset import _weighted_job_progress, curated_collection_plan
import tasktol.data.collector as collector
from tasktol.data.collector import CollectionConfig


def test_default_weighted_plan_is_five_franka_copies() -> None:
    jobs = curated_collection_plan()
    assert len(jobs) == 25
    assert {job.robot_uid for job in jobs} == {"panda"}
    assert sum(job.episode_count for job in jobs) == 165
    assert len({job.output_dir for job in jobs}) == len(jobs)
    assert all(job.output_dir.parts[:2] == ("datasets", "panda") for job in jobs)

    counts = {job.task.task_id: job.episode_count for job in jobs}
    assert counts["click_bell"] == 10
    assert counts["press_power_strip"] == 10
    assert counts["adjust_cylindrical_bottle"] == 20
    assert counts["adjust_rectangular_bottle"] == 10
    assert counts["rotate_knob"] == 15


def test_weighted_plan_scales_and_limits_registered_variants() -> None:
    jobs = curated_collection_plan(
        2, output_root=Path("custom_dataset"),
    )
    assert sum(job.episode_count for job in jobs) == 66
    by_task = {job.task.task_id: job for job in jobs}
    assert by_task["press_power_strip"].variant_indices == (0, 1)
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
    failures = list((output / "failed_episodes").glob("attempt_*"))
    assert len(failures) == 1
    assert (failures[0] / "failure.json").exists()
