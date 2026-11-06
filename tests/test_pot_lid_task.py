"""Regression checks for seeded open/close pot-lid tasks."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer,
    body_planar_footprint,
    polygon_distance,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    CLOSE_HANDLE_POT_LID_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    pot_lid_task_variant_index,
)
from tasktol.tasks.planning.pot_lid import active_pot_lid_variant
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import registered_tasks
from tasktol.tolerance.annotations import active_pot_lid_stage_rotation_masks
from tasktol.tolerance.context import resolve_task_tolerance_context


def _case(scene: str, task: str, seed: int, robot_uid: str = "panda"):
    model = load_scene_model(scene, robot_uid)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(
        data, seed, variant_index=pot_lid_task_variant_index(task),
    )
    return model, data, handles, manager


def test_task_selects_exactly_one_fixed_pot_and_lid_variant() -> None:
    expected = (
        ("Open Pot Lid", OPEN_CYLINDRICAL_POT_LID_TASK, "cylindrical", ((0, 1, 1), (0, 0, 1))),
        ("Open Pot Lid", OPEN_HANDLE_POT_LID_TASK, "handle", ((0, 1, 0), (0, 0, 1))),
        ("Close Pot Lid", CLOSE_CYLINDRICAL_POT_LID_TASK, "cylindrical", ((0, 1, 1), (0, 0, 1))),
        ("Close Pot Lid", CLOSE_HANDLE_POT_LID_TASK, "handle", ((0, 1, 0), (0, 0, 1))),
    )
    for scene, task, kind, masks in expected:
        for seed in (0, 1, 17):
            model, _, _, manager = _case(scene, task, seed)
            assert len(manager.active_body_names) == 2
            assert active_pot_lid_variant(model)[0] == kind
            assert active_pot_lid_stage_rotation_masks(model) == masks


def test_open_and_close_have_opposite_initial_lid_placement() -> None:
    for task_open, task_close in (
        (OPEN_CYLINDRICAL_POT_LID_TASK, CLOSE_CYLINDRICAL_POT_LID_TASK),
        (OPEN_HANDLE_POT_LID_TASK, CLOSE_HANDLE_POT_LID_TASK),
    ):
        _, open_data, _, open_manager = _case("Open Pot Lid", task_open, 7)
        open_objects = {item.body_name: item for item in open_manager.layout_objects(open_data)}
        open_pot, open_lid = open_objects.values()
        assert np.linalg.norm(open_pot.position[:2] - open_lid.position[:2]) < 1e-9

        _, close_data, _, close_manager = _case("Close Pot Lid", task_close, 7)
        close_objects = {item.body_name: item for item in close_manager.layout_objects(close_data)}
        close_pot, close_lid = close_objects.values()
        assert np.linalg.norm(close_pot.position[:2] - close_lid.position[:2]) > 0.20
        assert close_lid.position[2] < close_pot.position[2] + 0.010


def test_close_initial_lid_has_clear_vertical_access_past_complete_pot() -> None:
    for task in (CLOSE_CYLINDRICAL_POT_LID_TASK, CLOSE_HANDLE_POT_LID_TASK):
        for seed in (-1, 0, 7, 19):
            model, data, _, manager = _case("Close Pot Lid", task, seed)
            objects = {item.body_name: item for item in manager.layout_objects(data)}
            pot_name = next(name for name in objects if not name.endswith("lid"))
            lid_name = next(name for name in objects if name.endswith("lid"))
            pot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pot_name)
            lid_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, lid_name)
            assert polygon_distance(
                body_planar_footprint(model, data, pot_id),
                body_planar_footprint(model, data, lid_id),
            ) >= 0.049


def test_open_plan_places_lid_clear_of_pot_handle() -> None:
    for task in (OPEN_CYLINDRICAL_POT_LID_TASK, OPEN_HANDLE_POT_LID_TASK):
        for seed in (-1, 0, 7, 19):
            model, data, handles, _ = _case("Open Pot Lid", task, seed)
            position, rotation = ee_pose(data, handles)
            executor = PresetTaskExecutor(model, handles)
            executor.start(task, "Open Pot Lid", data, position, rotation)
            lower = next(
                frame for frame in executor.frames
                if frame.phase == "Lower lid onto table"
            )
            _, pot_name, lid_name = active_pot_lid_variant(model)
            pot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pot_name)
            angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
            destination_lid = lower.position[:2] + model.site(f"{lid_name}_footprint").size[0] * np.column_stack((
                np.cos(angles), np.sin(angles),
            ))
            assert polygon_distance(
                destination_lid,
                body_planar_footprint(model, data, pot_id),
            ) >= 0.034


def test_both_variants_generate_complete_open_and_close_plans() -> None:
    pairs = (
        ("Open Pot Lid", OPEN_CYLINDRICAL_POT_LID_TASK, "Lower lid onto table"),
        ("Open Pot Lid", OPEN_HANDLE_POT_LID_TASK, "Lower lid onto table"),
        ("Close Pot Lid", CLOSE_CYLINDRICAL_POT_LID_TASK, "Lower lid onto pot"),
        ("Close Pot Lid", CLOSE_HANDLE_POT_LID_TASK, "Lower lid onto pot"),
    )
    for scene, task, placement_phase in pairs:
        assert (scene, task) in registered_tasks()
        for seed in (0, 1):
            model, data, handles, _ = _case(scene, task, seed)
            position, rotation = ee_pose(data, handles)
            executor = PresetTaskExecutor(model, handles)
            executor.start(task, scene, data, position, rotation)
            assert executor.active
            assert any(frame.phase == placement_phase for frame in executor.frames)
            assert any(frame.gripper_closed for frame in executor.frames)
            assert executor.frames[-1].phase == "Release pot lid"
            assert not executor.frames[-1].gripper_closed
            assert all(np.all(np.isfinite(frame.position)) for frame in executor.frames)


def test_close_reference_seats_lid_on_each_variants_actual_height():
    for task, pot_name, lid_name, offset in (
        (CLOSE_CYLINDRICAL_POT_LID_TASK, "teleop_pot", "teleop_pot_lid", .089),
        (CLOSE_HANDLE_POT_LID_TASK, "teleop_pot_lift", "teleop_pot_lift_lid", .072),
    ):
        model, data, handles, _ = _case("Close Pot Lid", task, -1)
        executor = PresetTaskExecutor(model, handles)
        executor.start(task, "Close Pot Lid", data, *ee_pose(data, handles),
                       nominal_selection_enabled=False)
        grasp = next(f for f in executor.frames if f.phase == "Close gripper")
        release = executor.frames[-1]
        ee_to_lid_z = grasp.position[2] - data.body(lid_name).xpos[2]
        assert release.position[2] - ee_to_lid_z == pytest.approx(
            data.body(pot_name).xpos[2] + offset)


def test_live_context_resolves_targets_axes_and_task_masks() -> None:
    cases = (
        ("Open Pot Lid", OPEN_CYLINDRICAL_POT_LID_TASK, ((0, 1, 1), (0, 0, 1))),
        ("Open Pot Lid", OPEN_HANDLE_POT_LID_TASK, ((0, 1, 0), (0, 0, 1))),
        ("Close Pot Lid", CLOSE_CYLINDRICAL_POT_LID_TASK, ((0, 1, 1), (0, 0, 1))),
        ("Close Pot Lid", CLOSE_HANDLE_POT_LID_TASK, ((0, 1, 0), (0, 0, 1))),
    )
    for scene, task, masks in cases:
        for seed in (0, 1):
            model, data, handles, _ = _case(scene, task, seed)
            position, rotation = ee_pose(data, handles)
            context = resolve_task_tolerance_context(
                model, data, handles, scene, task, position, rotation,
            )
            np.testing.assert_array_equal(
                context.pregrasp.ranged_axes, masks[0],
            )
            np.testing.assert_array_equal(
                context.postgrasp.ranged_axes, masks[1],
            )
            for stage in (context.pregrasp, context.postgrasp):
                np.testing.assert_allclose(
                    stage.target_rotation.T @ stage.target_rotation,
                    np.eye(3),
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    stage.tolerance_frame.T @ stage.tolerance_frame,
                    np.eye(3),
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    stage.tolerance_frame[:, 2], (0.0, 0.0, 1.0),
                    atol=1e-10,
                )


def test_handle_grasp_targets_the_solid_bar_not_below_it() -> None:
    model, data, handles, _ = _case(
        "Open Pot Lid", OPEN_HANDLE_POT_LID_TASK, 1,
    )
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        OPEN_HANDLE_POT_LID_TASK, "Open Pot Lid", data, position, rotation,
    )
    close = next(
        frame for frame in executor.frames if frame.phase == "Close gripper"
    )
    bar = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "teleop_pot_lift_lid_handle_bar",
    )
    # The compact bar is shorter than Panda's pad. Check the contact interval,
    # not the TCP (which may lie below the bar while the pad overlaps it).
    envelope = gripper_vertical_envelope(model, handles)
    pad_bottom = close.position[2] - envelope.closed_finger_bottom_z_offset_m
    pad_top = pad_bottom + envelope.finger_contact_height_m
    half_height = model.site("teleop_pot_lift_lid_grasp_site").size[2]
    bar_bottom, bar_top = data.geom_xpos[bar, 2] + np.array((-half_height, half_height))
    assert pad_bottom < bar_bottom < bar_top <= pad_top + 1e-9


def test_long_finger_grippers_stay_above_the_lid() -> None:
    for robot_uid in ("xarm7", "ur5e"):
        for task, geom_name in (
            (OPEN_CYLINDRICAL_POT_LID_TASK, "teleop_pot_lid_knob"),
            (OPEN_HANDLE_POT_LID_TASK, "teleop_pot_lift_lid_handle_bar"),
        ):
            model, data, handles, _ = _case(
                "Open Pot Lid", task, 7, robot_uid,
            )
            position, rotation = ee_pose(data, handles)
            executor = PresetTaskExecutor(model, handles)
            executor.start(
                task, "Open Pot Lid", data, position, rotation,
            )
            close = next(
                frame for frame in executor.frames if frame.phase == "Close gripper"
            )
            geom = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, geom_name,
            )
            lid_name = "teleop_pot_lid" if task == OPEN_CYLINDRICAL_POT_LID_TASK else "teleop_pot_lift_lid"
            grasp_site = model.site(f"{lid_name}_grasp_site").id
            half_height = float(model.site_size[grasp_site, 2])
            fingertip_bottom_z = (
                close.position[2]
                - handles.spec.gripper_closed_finger_bottom_z_offset_m
            )
            expected = data.site_xpos[grasp_site, 2] - half_height + 0.002
            assert np.isclose(fingertip_bottom_z, expected, atol=1e-9)
