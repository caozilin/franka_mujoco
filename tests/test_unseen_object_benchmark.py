from __future__ import annotations

from pathlib import Path

import mujoco

from tasktol.benchmark.catalog import (
    benchmark_only_tasks_for_robot,
    resolve_dataset_task,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager, UNSEEN_OBJECT_SCENES


def test_unseen_benchmark_catalog_inherits_seen_task_deadlines() -> None:
    root = Path("datasets/v1")
    tasks = benchmark_only_tasks_for_robot(root, "panda")
    assert len(tasks) == 9
    assert all(task.benchmark_only for task in tasks)
    assert all(task.reference_task_directory for task in tasks)
    assert all(task.maximum_steps > 50 for task in tasks)
    assert all(not task.directory.exists() for task in tasks)

    ball = resolve_dataset_task(root, "unseen_sports_ball_to_plate", "panda")
    reference = resolve_dataset_task(root, "geometry_plate_ball", "panda")
    assert ball.maximum_steps == reference.maximum_steps
    assert (
        ball.maximum_demonstration_duration_s
        == reference.maximum_demonstration_duration_s
    )
    assert ball.reference_task_directory == "geometry_plate_ball"


def _active_root_for_geom(
    model: mujoco.MjModel,
    geom_id: int,
    active_roots: dict[int, str],
) -> str | None:
    body_id = int(model.geom_bodyid[geom_id])
    while body_id > 0:
        if body_id in active_roots:
            return active_roots[body_id]
        body_id = int(model.body_parentid[body_id])
    return None


def test_unseen_scenes_start_without_object_interference() -> None:
    """Nominal and seeded layouts must remain separated through settling."""
    for scene in UNSEEN_OBJECT_SCENES:
        model = load_scene_model(scene, "panda")
        data = mujoco.MjData(model)
        manager = SceneManager(model, loaded_scene=scene)
        randomizer = ObjectLayoutRandomizer(model, manager)
        for seed in (-1, 0, 1, 2):
            layout = randomizer.apply(data, seed)
            if seed >= 0 and len(layout.placements) > 1:
                assert layout.minimum_clearance_m >= 0.010
            for _ in range(max(1, int(round(1.0 / model.opt.timestep)))):
                mujoco.mj_step(model, data)

            active_roots = {
                model.body(name).id: name
                for name in manager.active_body_names
            }
            interfering_pairs = set()
            for contact in data.contact:
                first = _active_root_for_geom(
                    model, int(contact.geom1), active_roots,
                )
                second = _active_root_for_geom(
                    model, int(contact.geom2), active_roots,
                )
                if first is not None and second is not None and first != second:
                    interfering_pairs.add(tuple(sorted((first, second))))
            assert not interfering_pairs, (scene, seed, interfering_pairs)
