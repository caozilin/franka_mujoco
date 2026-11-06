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


def test_lid_placement_post_mask_is_z_only_in_both_lid_subtasks() -> None:
    from tasktol.tolerance.context import long_task_subtask_stage_rotation_masks
    descriptors = long_task_subtask_stage_rotation_masks(ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK)
    assert descriptors == (
        ("pot lid", ((0, 1, 1), (0, 0, 1))),
        ("pear", ((1, 1, 1), (1, 1, 1))),
        ("pot lid", ((0, 1, 1), (0, 0, 1))),
    )


def test_scene_contains_only_round_handle_pot_lid_and_pear() -> None:
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=ROUND_HANDLE_POT_PEAR_SCENE)
    manager.activate(data, ROUND_HANDLE_POT_PEAR_SCENE)
    assert set(manager.active_body_names) == {
        "teleop_pot", "teleop_pot_lid", "fruit_task_pear",
    }


def test_simple_cylindrical_pot_matches_178_mm_body_diameter_and_85_mm_height() -> None:
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    interior = model.site("teleop_pot_interior_site")
    lid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "teleop_pot_lid_rim",
    )
    pot = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "teleop_pot",
    )
    lid_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "teleop_pot_lid",
    )

    assert 2. * interior.size[0] == pytest.approx(.16732)
    assert interior.pos[2] + interior.size[1] == pytest.approx(.085)
    assert interior.pos[2] - interior.size[1] == pytest.approx(.010)
    assert 2. * model.geom("teleop_pot_bottom").size[0] == pytest.approx(.16732)
    wall = model.geom("teleop_pot_wall_collision_00")
    assert 2. * (wall.pos[0] + wall.size[1]) == pytest.approx(.178)
    assert wall.pos[2] + wall.size[2] == pytest.approx(.085)
    assert model.site("teleop_pot_lid_footprint").size[0] == pytest.approx(0.09167)
    assert model.body_pos[lid_body, 2] - model.body_pos[pot, 2] == pytest.approx(
        0.089,
    )
    left, right = model.geom("teleop_pot_handle_left"), model.geom("teleop_pot_handle_right")
    np.testing.assert_allclose(left.pos, right.pos * (-1., 1., 1.))
    np.testing.assert_allclose(left.size, right.size)
    assert left.pos[0] < -.089 and right.pos[0] > .089
    grasp = model.site("teleop_pot_lid_grasp_site")
    np.testing.assert_allclose(grasp.pos, (0., 0., .028))
    assert model.geom("teleop_pot_lid_knob").type[0] == mujoco.mjtGeom.mjGEOM_MESH


def test_new_pot_is_hollow_and_mouth_clearance_matches_its_gauge():
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Preserve the original 24 box-wall hollow collision representation.
    pot = model.body("teleop_pot").id
    mouth_point = data.xpos[pot] + (0., 0., .084)
    # Query only the wall boxes, excluding robot/lid/floor/visual meshes.
    for angle in (0., .37, 1.1, 2.4):
        direction = np.array((np.cos(angle), np.sin(angle), 0.))
        hits = [mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g],
                                  mouth_point, direction, mujoco.mjtGeom.mjGEOM_BOX)
                for g in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("teleop_pot_wall_collision_")]
        distance = min(x for x in hits if x >= 0.)
        assert distance == pytest.approx(.08366, abs=.001)


def test_original_cylindrical_render_and_simple_collision_are_restored():
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = model.geom("teleop_pot_exterior")
    mesh = int(geom.dataid[0])
    first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, geom.quat)
    vertices = model.mesh_vert[first:first + count] @ rotation.reshape(3, 3).T + geom.pos
    radius = np.linalg.norm(vertices[:, :2], axis=1)
    assert radius[np.isclose(vertices[:, 2], .005, atol=1e-7)].max() == pytest.approx(.089, abs=1e-6)
    assert radius[np.isclose(vertices[:, 2], .085, atol=1e-7)].max() == pytest.approx(.089, abs=1e-6)
    walls = [g for g in range(model.ngeom)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("teleop_pot_wall_collision_")]
    assert len(walls) == 24
    assert all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in walls)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "round_pot_178_brushed_texture") == -1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "round_pot_178_left_highlight") == -1


def test_pot_pear_radial_margin_tracks_new_mouth_size():
    model = load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE, "panda")
    evaluator = RoundHandlePotPearSequenceEvaluator(model, None)
    assert evaluator.pear.radius_limit_m == pytest.approx(.07946)


def test_other_pot_body_dimensions_remain_unchanged():
    model = load_scene_model("Open Handle Pot Lid", "panda")
    assert model.site("teleop_pot_lift_lid_footprint").size[0] == pytest.approx(.0824)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "teleop_pot_interior_site") == -1


def test_plan_starts_with_open_and_defers_pear_close_to_live_boundaries() -> None:
    _, _, _, plan, executor, _ = _setup_trial(CounterfactualTrialSpec(
        scene=ROUND_HANDLE_POT_PEAR_SCENE,
        task=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1,
    ))
    assert [span.label for span in identify_pick_place_subtasks(plan.frames)] == ["Pot lid"]
    assert [p.__name__ for p in executor._pending_subtask_planners] == [
        "plan_pear_subtask", "plan_close_subtask"]
    assert executor.subtask_index == 0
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
    ] <= 0.07946
    assert result.evaluation["final_conditions"]["lid_closed"][
        "pot_contact"
    ] is True
    assert result.evaluation["collision"] is None
