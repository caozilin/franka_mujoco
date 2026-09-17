"""Round-handle pot long task: open, add pear, and close."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.benchmark.catalog import builtin_training_tasks_for_robot
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    _setup_trial,
    run_counterfactual_trial,
)
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.scenes import ROUND_HANDLE_POT_PEAR_SCENE, SceneManager
from tasktol.tasks.catalog import ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK
from tasktol.tasks.evaluation.pot_fruit_sequence import (
    RoundHandlePotPearSequenceEvaluator,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks
from tasktol.tasks.subtasks import identify_pick_place_subtasks


def test_task_is_registered_for_training_and_external_vla(tmp_path) -> None:
    pair = (ROUND_HANDLE_POT_PEAR_SCENE, ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK)
    assert pair in registered_tasks()
    assert pair in {
        (scene.runtime_scene, task.runtime_task)
        for scene, task in training_tasks()
    }
    assert PresetTaskExecutor.task_names(ROUND_HANDLE_POT_PEAR_SCENE) == (
        ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
    )
    panda = builtin_training_tasks_for_robot(tmp_path, "panda")
    assert any(
        task.scene == pair[0] and task.task_id == pair[1]
        for task in panda
    )
    for robot_uid in ("xarm7", "ur5e"):
        assert not any(
            task.scene == pair[0]
            for task in builtin_training_tasks_for_robot(tmp_path, robot_uid)
        )


def test_scene_contains_only_round_handle_pot_lid_and_pear() -> None:
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=ROUND_HANDLE_POT_PEAR_SCENE)
    manager.activate(data, ROUND_HANDLE_POT_PEAR_SCENE)
    assert set(manager.active_body_names) == {
        "teleop_pot", "teleop_pot_lid", "fruit_task_pear",
    }


def test_pot_is_uniformly_scaled_to_16_cm_outer_diameter() -> None:
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    wall = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM,
        "teleop_pot_wall_collision_00",
    )
    lid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_pot_lid_rim",
    )
    pot = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "teleop_pot",
    )
    lid_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "teleop_pot_lid",
    )

    # Radial wall centre plus radial half-thickness is the 80 mm radius.
    assert model.geom_pos[wall, 0] + model.geom_size[wall, 1] == pytest.approx(
        0.080,
    )
    assert model.geom_size[lid, 0] == pytest.approx(0.0824)
    assert model.body_pos[lid_body, 2] - model.body_pos[pot, 2] == pytest.approx(
        0.072,
    )
    assert np.allclose(model.geom_size[wall], (0.0104, 0.0024, 0.032))


def test_plan_precomputes_open_pear_close_pick_cycles() -> None:
    _, _, _, plan, executor, _ = _setup_trial(CounterfactualTrialSpec(
        scene=ROUND_HANDLE_POT_PEAR_SCENE,
        task=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1,
    ))
    assert [span.label for span in identify_pick_place_subtasks(plan.frames)] == [
        "Pot lid", "Pear", "Pot lid",
    ]
    assert len(executor.actions) == len(plan.frames)
    assert not hasattr(executor, "deferred_replan_index")


def test_closing_the_lid_before_placing_the_pear_is_an_order_violation() -> None:
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=ROUND_HANDLE_POT_PEAR_SCENE)
    manager.activate(data, ROUND_HANDLE_POT_PEAR_SCENE)
    for _ in range(10):
        mujoco.mj_step(model, data)
    evaluator = RoundHandlePotPearSequenceEvaluator(model, data)
    evaluator.completed[0] = True
    evaluator.active_subtask = 1

    evaluator.observe_frame(data, gripper_closed=False)

    assert evaluator.close_lid.success is True
    assert evaluator.pear.success is False
    assert evaluator.order_violation is True


@pytest.mark.parametrize("seed", (0, 1, 3))
def test_randomized_task_completes_all_three_stages(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=ROUND_HANDLE_POT_PEAR_SCENE,
        task=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=700,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"] == {
        "completed_subtasks": [True, True, True],
        "active_subtask": 2,
        "order_violation": False,
    }
    assert result.evaluation["final_conditions"]["pear_in_pot"][
        "radial_error_m"
    ] <= 0.071
    assert result.evaluation["final_conditions"]["lid_closed"][
        "pot_contact"
    ] is True
    assert result.evaluation["collision"] is None
