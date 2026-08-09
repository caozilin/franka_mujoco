"""Ball-to-plate then cube-to-paper long task."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.collector import CollectionConfig
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BALL_PLATE_THEN_BLOCK_PAPER_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.registry import registered_tasks
from tasktol.tasks.subtasks import identify_pick_place_subtasks
from tasktol.tolerance.context import resolve_task_tolerance_context
from tasktol.tolerance.runtime import advance_reference_pose


SCENE = "Ball + Paper Placement"


def _setup(seed: int = -1):
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    return model, data, handles, manager


def test_scene_contains_only_ball_plate_and_matching_cube_pair() -> None:
    _, _, _, manager = _setup()
    active = set(manager.active_body_names)
    assert {"teleop_ball", "teleop_plate"} <= active
    assert len(active) == 4
    paper_objects = {
        name for name in active if name.startswith("paper_object_cube_")
    }
    paper_decals = {
        name for name in active if name.startswith("paper_decal_cube_")
    }
    assert len(paper_objects) == len(paper_decals) == 1
    assert next(iter(paper_objects)).removeprefix("paper_object_") == (
        next(iter(paper_decals)).removeprefix("paper_decal_")
    )


def test_task_is_registered_collectable_and_instructed() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    )
    assert (SCENE, BALL_PLATE_THEN_BLOCK_PAPER_TASK) in registered_tasks()
    config = CollectionConfig(
        scene=SCENE,
        task=BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    )
    assert config.task == BALL_PLATE_THEN_BLOCK_PAPER_TASK
    assert TASK_LANGUAGE[config.task].isascii()
    assert len(TASK_INSTRUCTION_VARIANTS[config.task]) >= 3
    assert "cube" in TASK_LANGUAGE[config.task].lower()
    assert "rectangular" not in TASK_LANGUAGE[config.task].lower()
    assert all(
        "cube" in instruction.lower()
        and "rectangular" not in instruction.lower()
        for instruction in TASK_INSTRUCTION_VARIANTS[config.task]
    )


def test_plan_and_tolerance_split_into_ball_then_cube() -> None:
    model, data, handles, _ = _setup(seed=0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    spans = identify_pick_place_subtasks(executor.frames)
    assert [span.label for span in spans] == ["Ball", "Cube"]

    context = resolve_task_tolerance_context(
        model,
        data,
        handles,
        SCENE,
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        position,
        rotation,
    )
    assert [subtask.label for subtask in context.subtasks] == [
        "Ball", "Cube",
    ]
    np.testing.assert_array_equal(
        context.subtasks[0].pregrasp.ranged_axes,
        (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[0].postgrasp.ranged_axes,
        (1, 1, 1),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].pregrasp.ranged_axes,
        (0, 1, 0),
    )
    np.testing.assert_array_equal(
        context.subtasks[1].postgrasp.ranged_axes,
        (0, 0, 0),
    )


def test_smallest_cube_grasp_is_ten_millimetres_lower() -> None:
    model, data, handles, _ = _setup(seed=2797457568)
    mujoco.mj_forward(model, data)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    cube_body = next(
        body_id for body_id in range(model.nbody)
        if (model.body(body_id).name or "").startswith("paper_object_cube_")
        and np.any(model.geom_contype[np.flatnonzero(
            model.geom_bodyid == body_id,
        )] != 0)
    )
    cube_geom = int(model.body_geomadr[cube_body])
    half_extent = float(model.geom_size[cube_geom, 2])
    size_name = (model.body(cube_body).name or "").rsplit("_", 1)[-1]
    assert size_name == "2"
    baseline_offset = gripper_vertical_envelope(
        model, handles,
    ).upper_box_center_offset(
        half_extent,
        0.0,
    )
    align = next(
        frame for frame in executor.frames
        if frame.phase == "Align at cube"
    )
    np.testing.assert_allclose(
        align.position[2] - data.xpos[cube_body, 2],
        baseline_offset - 0.010,
        atol=1e-12,
    )


def test_seed_minus_one_places_sources_symmetrically_across_table() -> None:
    _, data, _, manager = _setup(seed=-1)
    objects = {
        item.body_name: item for item in manager.layout_objects(data)
    }
    cube_name = next(
        name for name in objects if name.startswith("paper_object_cube_")
    )
    np.testing.assert_allclose(objects["teleop_ball"].position[:2], (0.4835, -0.112))
    np.testing.assert_allclose(objects[cube_name].position[:2], (0.4315, 0.112))


def test_seed_freely_randomizes_sources_and_swaps_targets() -> None:
    model, data, _, manager = _setup(seed=-1)
    randomizer = ObjectLayoutRandomizer(model, manager)
    target_assignments: set[tuple[int, int]] = set()
    sampled_positions: dict[str, set[tuple[float, float]]] = {
        name: set() for name in ("ball", "cube", "plate", "region")
    }
    source_x_centres = {"ball": 0.4835, "cube": 0.4315}
    target_slots = np.array(((0.5745, -0.112), (0.5615, 0.064)))
    for seed in range(64):
        layout = randomizer.apply(data, seed)
        placements = {item.names[0]: item for item in layout.placements}
        cube_name = next(
            name for name in placements
            if name.startswith("paper_object_cube_")
        )
        region_name = next(
            name for name in placements
            if name.startswith("paper_decal_cube_")
        )
        target_assignments.add(tuple(
            int(np.argmin(np.linalg.norm(
                target_slots - placements[name].anchor_xy, axis=1,
            )))
            for name in ("teleop_plate", region_name)
        ))
        semantic_names = {
            "ball": "teleop_ball",
            "cube": cube_name,
            "plate": "teleop_plate",
            "region": region_name,
        }
        for semantic, name in semantic_names.items():
            sampled_positions[semantic].add(tuple(np.round(
                placements[name].anchor_xy, 8,
            )))
        for semantic, name in (("ball", "teleop_ball"), ("cube", cube_name)):
            xy = placements[name].anchor_xy
            assert abs(xy[0] - source_x_centres[semantic]) <= 0.040 + 1e-12
            assert -0.160 <= xy[1] <= 0.160
        for name in ("teleop_plate", region_name):
            nearest = target_slots[np.argmin(np.linalg.norm(
                target_slots - placements[name].anchor_xy, axis=1,
            ))]
            offset = np.abs(placements[name].anchor_xy - nearest)
            assert offset[0] <= 0.040 + 1e-12
            assert offset[1] <= 0.060 + 1e-12
    assert target_assignments == {(0, 1), (1, 0)}
    assert all(len(positions) == 64 for positions in sampled_positions.values())
    for name in ("ball", "cube"):
        y_values = [position[1] for position in sampled_positions[name]]
        assert min(y_values) < -0.120
        assert max(y_values) > 0.120
    assert all(
        max(
            min(abs(position[axis] - slot[axis]) for slot in slots)
            for position in sampled_positions[name]
        ) > 0.020
        for name, slots in (
            ("plate", target_slots),
            ("region", target_slots),
        )
        for axis in (0, 1)
    )


def test_second_subtask_is_replanned_at_runtime_boundary() -> None:
    model, data, handles, _ = _setup(seed=0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    cube_body = next(
        body_id for body_id in range(model.nbody)
        if (model.body(body_id).name or "").startswith("paper_object_cube_")
        and np.any(model.geom_contype[np.flatnonzero(
            model.geom_bodyid == body_id,
        )] != 0)
    )
    cube_joint = int(model.body_jntadr[cube_body])
    cube_qpos = int(model.jnt_qposadr[cube_joint])
    data.qpos[cube_qpos + 1] += 0.025
    mujoco.mj_forward(model, data)
    last_first_subtask_action = None
    while "replanning subtask 2" not in executor.status:
        last_first_subtask_action = executor.trajectory_action()
        assert last_first_subtask_action is not None
    assert last_first_subtask_action.phase == "Retract after ball placement"
    assert executor.dynamic_replan_count == 0
    assert executor.trajectory_action() is not None
    assert executor.dynamic_replan_count == 1
    assert executor.frames[0].phase == "Move above cube"
    final_approach = [
        frame for frame in executor.frames
        if frame.phase == "Move above cube"
    ][-1]
    cube_geom = int(model.body_geomadr[cube_body])
    np.testing.assert_allclose(
        final_approach.position[:2], data.geom_xpos[cube_geom, :2],
        atol=1e-10,
    )


def test_replanned_actions_remove_released_first_subtask_rotation() -> None:
    model, data, handles, _ = _setup(seed=0)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        SCENE,
        data,
        position,
        rotation,
    )
    while "replanning subtask 2" not in executor.status:
        assert executor.trajectory_action() is not None

    # Model a sizeable orientation actually released during ball placement.
    # The complete second plan must telescope from this live pose to each of
    # its absolute frames, rather than applying this offset twice.
    live_position = executor.frames[executor.index - 1].position.copy()
    live_rotation = (
        rotation_matrix(np.deg2rad((20.0, -15.0, 30.0)))
        @ executor.frames[executor.index - 1].rotation
    )
    executor.replan_deferred_subtask(live_position, live_rotation)

    integrated_position = live_position.copy()
    integrated_rotation = live_rotation.copy()
    for action, frame in zip(executor.actions, executor.frames, strict=True):
        integrated_position, integrated_rotation = advance_reference_pose(
            integrated_position,
            integrated_rotation,
            action.value,
        )
        np.testing.assert_allclose(
            integrated_position, frame.position, atol=1e-10,
        )
        np.testing.assert_allclose(
            integrated_rotation, frame.rotation, atol=1e-10,
        )


def test_representative_panda_execution_completes_both_subtasks() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=BALL_PLATE_THEN_BLOCK_PAPER_TASK,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=1500,
    ))
    assert result.success, result.as_dict()
    subgoals = result.evaluation["subgoals"]
    assert subgoals["completed_subtasks"] == [True, True]
    assert set(subgoals["subtasks"]) == {
        "ball_to_plate", "cube_to_paper",
    }
    assert result.evaluation["collision"] is None
    assert result.evaluation["dynamic_replan_count"] == 1
