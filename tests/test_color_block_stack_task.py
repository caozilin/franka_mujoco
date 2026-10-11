"""Fixed yellow/red/purple stack with randomized 3/4/5 cm cubes."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    _setup_trial,
    run_counterfactual_trial,
)
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    COLOR_BLOCK_STACK_TASK_SPECS,
    COLOR_BLOCK_STACK_TASKS,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks
from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks


SCENE = "Color Block Stack"
_BODIES = {"stack_cube_yellow", "stack_cube_red", "stack_cube_purple"}


def test_scene_registers_only_the_yellow_red_purple_stack_task() -> None:
    assert len(COLOR_BLOCK_STACK_TASKS) == 1
    assert set(COLOR_BLOCK_STACK_TASK_SPECS.values()) == {
        ("yellow", "red", "purple"),
    }
    assert PresetTaskExecutor.task_names(SCENE) == COLOR_BLOCK_STACK_TASKS
    assert {(SCENE, task) for task in COLOR_BLOCK_STACK_TASKS} <= set(
        registered_tasks()
    )
    dataset_tasks = {
        task.runtime_task
        for scene, task in training_tasks()
        if scene.runtime_scene == SCENE
    }
    assert dataset_tasks == set(COLOR_BLOCK_STACK_TASKS)


def test_cube_size_position_and_yaw_are_seeded_random_variables() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    edges: set[float] = set()
    poses: set[tuple[float, ...]] = set()
    yaws: set[float] = set()
    for seed in range(24):
        layout = randomizer.apply(data, seed)
        assert set(manager.active_body_names) == _BODIES
        assert len(layout.placements) == 3
        assert layout.minimum_clearance_m >= 0.120 - 1e-9
        for placement in layout.placements:
            color = placement.names[0].removeprefix("stack_cube_")
            geom = model.geom(f"stack_cube_{color}_geom")
            edges.add(round(2.0 * float(geom.size[0]), 6))
            poses.add(tuple(np.round(placement.anchor_xy, 5)))
            yaws.add(round(float(placement.yaw_rad), 4))
    assert edges == {0.03, 0.04, 0.05}
    assert len(poses) > 30
    assert len(yaws) > 30


def test_fixed_order_defers_second_pick_place_cycle_until_boundary() -> None:
    task = COLOR_BLOCK_STACK_TASKS[0]
    _, data, _, plan, executor, _ = _setup_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=task,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1,
    ))
    releases = [
        current.phase
        for previous, current in zip(plan.frames, plan.frames[1:])
        if previous.gripper_closed and not current.gripper_closed
    ]
    order = COLOR_BLOCK_STACK_TASK_SPECS[task]
    assert releases == [f"Release {order[1]} cube"]
    while not executor.needs_subtask_plan:
        executor.trajectory_action()
    executor.plan_next_subtask(data, plan.frames[-1].position, plan.frames[-1].rotation)
    releases.extend(current.phase for previous, current in zip(executor.frames, executor.frames[1:])
                    if previous.gripper_closed and not current.gripper_closed)
    assert releases == [
        f"Release {order[1]} cube",
        f"Release {order[2]} cube",
    ]
    assert long_task_subtask_stage_rotation_masks(task) == (
        (f"{order[1]} cube", ((0, 1, 0), (0, 0, 0))),
        (f"{order[2]} cube", ((0, 1, 0), (0, 0, 0))),
    )


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_all_three_cube_sizes_stack_physically(seed: int) -> None:
    task = COLOR_BLOCK_STACK_TASKS[0]
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=task,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=1000,
    ))
    assert result.success, result.as_dict()
    final = result.evaluation["final_conditions"]
    assert final["cube_edge_m"] in (0.03, 0.04, 0.05)
    assert final["bottom_to_top_order"] == list(
        COLOR_BLOCK_STACK_TASK_SPECS[task]
    )
    assert final["base_on_table"] is True
    assert final["xy_aligned"] is True
    assert all(final["support_contacts"].values())
    assert result.evaluation["collision"] is None
