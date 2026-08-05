from __future__ import annotations

from pathlib import Path

from collect_dataset import curated_collection_plan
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
    assert by_task["adjust_rectangular_bottle"].variant_indices == (2,)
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
