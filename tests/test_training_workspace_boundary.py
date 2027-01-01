"""Short-task boundary placement and canonical runtime integration."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.data.task_sets import (
    CONTEXTUAL_SUBCATEGORY,
    MULTI_SUBTASK_SUBCATEGORY,
    short_training_tasks,
    tolerance_discrimination_tasks,
    training_tasks,
)
from tasktol.reachability import layout
from tasktol.reachability import boundary_builder
from tasktol.reachability.boundary_surface import WorkspaceBoundarySurface
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer,
    body_planar_footprint,
    polygon_distance,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import ROBOT_CHOICES, get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import ADJUST_BOTTLE_TASK, PRESS_BUTTON_TASK
from tasktol.tasks.planning.adjust_bottle import (
    StandFallenBottle,
    _PREGRASP_CLEARANCE_M,
    _bottle_local_geometry,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor


SHORT_TASKS = short_training_tasks()
CONTEXTUAL_TASKS = tuple(
    pair for pair in SHORT_TASKS if pair[0].subcategory == CONTEXTUAL_SUBCATEGORY
)


def test_boundary_height_scan_uses_current_geometry_variants(monkeypatch):
    pair = next(pair for pair in training_tasks()
                if pair[1].task_id == "geometry_plate_cylinder_upright")
    monkeypatch.setattr(boundary_builder, "training_tasks", lambda: (pair,))
    lower, upper, records = boundary_builder.geometry_grasp_height_range("panda")
    expected = SceneManager.variant_indices_for_bodies(pair[0].runtime_scene, ())
    assert len(records) == len(expected) and len(records) != 33
    heights = [record["pregrasp_z_m"] for record in records]
    assert lower == min(heights) and upper == max(heights)


def _scene_case(scene, robot_uid):
    model = load_scene_model(scene.runtime_scene, robot_uid)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene.runtime_scene)
    manager.activate(data, scene.runtime_scene)
    return model, data, handles, manager


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
@pytest.mark.parametrize("scene,task", SHORT_TASKS, ids=[t.task_id for _, t in SHORT_TASKS])
def test_all_short_tasks_move_only_the_source_and_reproduce_the_boundary(scene, task, robot_uid):
    model, data, handles, manager = _scene_case(scene, robot_uid)
    randomizer = ObjectLayoutRandomizer(model, manager)
    for seed in (-1, 19):
        randomizer.apply(data, seed)
        before = {item.body_name: item for item in manager.layout_objects(data)}
        source, target, role = layout._training_boundary_roles(
            scene.runtime_scene, task.runtime_task, tuple(before),
        )
        assert len(source) == 1 and not target and role == "source_only"
        result = layout.apply_training_workspace_boundary(
            model, data, manager, handles, task.runtime_task, "pre_boundary", seed,
        )
        placement, = result["placements"]
        assert not placement["rectangle_saturated"]
        np.testing.assert_allclose(
            placement["actual_endpoint_m"], placement["boundary_point_m"], atol=1e-6,
        )
        assert placement["body_names"] == list(source)
        assert placement["anchor_kind"] == (
            "press" if task.runtime_task == PRESS_BUTTON_TASK else "grasp"
        )
        assert result["boundary_reference"] == "fixed_home_rotation_ik"
        assert result["path_collision_dynamics_checked"] is False
        np.testing.assert_allclose(
            placement["actual_endpoint_m"], placement["requested_endpoint_m"], atol=1e-6,
        )
        bounds = np.asarray(placement["complete_object_rectangle_bounds_xy_m"])
        after = {item.body_name: item for item in manager.layout_objects(data)}
        for name, item in after.items():
            np.testing.assert_allclose(item.quaternion, before[name].quaternion)
            if name not in source:
                np.testing.assert_allclose(item.position, before[name].position)
                continue
            assert item.position[2] == before[name].position[2]
            footprint = body_planar_footprint(
                model, data, model.body(name).id, include_visual_geoms=True,
            )
            assert np.all(footprint >= bounds[:, 0] - 1e-9)
            assert np.all(footprint <= bounds[:, 1] + 1e-9)
            for other_name in set(after) - set(source):
                other = body_planar_footprint(model, data, model.body(other_name).id)
                assert polygon_distance(footprint, other) >= 0.01 - 1e-9
        randomizer.apply(data, seed)
        repeated = layout.apply_training_workspace_boundary(
            model, data, manager, handles, task.runtime_task, "pre_boundary", seed,
        )
        assert repeated == result


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
@pytest.mark.parametrize("scene,task", CONTEXTUAL_TASKS, ids=[t.task_id for _, t in CONTEXTUAL_TASKS])
def test_contextual_variants_fit_existing_surface_including_table_height_randomization(scene, task, robot_uid):
    model, data, handles, manager = _scene_case(scene, robot_uid)
    surface = WorkspaceBoundarySurface.load(layout.default_boundary_surface_path(robot_uid))
    variants = SceneManager.variant_indices_for_bodies(scene.runtime_scene, task.variants.object_names)
    for variant in variants:
        ObjectLayoutRandomizer(model, manager).apply(data, -1, variant_index=variant)
        anchor, _ = layout.training_workspace_boundary_anchor(
            model, data, handles, task.runtime_task, scene.runtime_scene,
        )
        assert surface.z_m[0] <= anchor[2] - 0.03 + 1e-12
        assert anchor[2] + 0.03 <= surface.z_m[-1] + 1e-12
        for factor in (0.8, 1.2):
            ObjectLayoutRandomizer(model, manager).apply(data, -1, variant_index=variant)
            result = layout.apply_training_workspace_boundary(
                model, data, manager, handles, task.runtime_task, "pre_boundary", 17,
                distance_factor_lower=factor, distance_factor_upper=factor,
            )
            placement, = result["placements"]
            assert placement["requested_distance_factor"] == factor
            np.testing.assert_allclose(
                placement["actual_endpoint_m"], placement["requested_endpoint_m"], atol=1e-6,
            )


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
def test_button_anchor_is_the_press_endpoint_instead_of_gripper_closure(robot_uid):
    scene, task = next(pair for pair in CONTEXTUAL_TASKS if pair[1].runtime_task == PRESS_BUTTON_TASK)
    model, data, handles, manager = _scene_case(scene, robot_uid)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task.runtime_task, scene.runtime_scene, data, position, rotation)
    anchor, kind = layout.training_workspace_boundary_anchor(
        model, data, handles, task.runtime_task, scene.runtime_scene,
    )
    assert kind == "press"
    np.testing.assert_allclose(anchor, executor.frames[-1].position)
    assert np.linalg.norm(anchor - layout._pre_post_endpoints(
        model, data, handles, task.runtime_task, scene.runtime_scene,
    )["pregrasp"]) > 0.03


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
def test_bottle_anchor_uses_the_planners_grasp_template_without_requiring_ik(robot_uid):
    scene, _ = next(pair for pair in CONTEXTUAL_TASKS if pair[1].runtime_task == ADJUST_BOTTLE_TASK)
    model, data, handles, manager = _scene_case(scene, robot_uid)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    planner = StandFallenBottle(model, handles)
    anchor = planner.grasp_position(data)
    body_id = planner._active_body(data)
    low, high, _ = _bottle_local_geometry(model, body_id)
    attempts = []

    def reject_ik(position, rotation, seeds):
        attempts.append(position.copy())
        return None

    assert not planner._fixed_grasp_branches(
        data, SimpleNamespace(solve_ik=reject_ik), body_id, low, high,
        data.qpos[handles.qpos_ids].copy(),
    )
    np.testing.assert_allclose(attempts[0], anchor + (0, 0, _PREGRASP_CLEARANCE_M))


def test_boundary_outside_table_is_not_silently_clipped(monkeypatch):
    scene, task = SHORT_TASKS[0]
    model, data, handles, manager = _scene_case(scene, "panda")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    before = {item.body_name: item.position.copy() for item in manager.layout_objects(data)}
    surface = WorkspaceBoundarySurface.load(layout.default_boundary_surface_path("panda"))
    outside = replace(surface, x_boundary_m=surface.x_boundary_m + 2.0)
    monkeypatch.setattr(layout, "_load_boundary_surface", lambda path: outside)
    with pytest.raises(RuntimeError, match="No legal pregrasp placement"):
        layout.apply_training_workspace_boundary(
            model, data, manager, handles, task.runtime_task, "pre_boundary", -1,
        )
    for item in manager.layout_objects(data):
        np.testing.assert_array_equal(item.position, before[item.body_name])


def test_out_of_range_anchor_is_rejected_without_moving_objects(monkeypatch):
    scene, task = CONTEXTUAL_TASKS[0]
    model, data, handles, manager = _scene_case(scene, "panda")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    original = manager.layout_objects(data)[0].position.copy()
    surface = WorkspaceBoundarySurface.load(layout.default_boundary_surface_path("panda"))
    monkeypatch.setattr(layout, "_load_boundary_surface", lambda path: replace(surface, z_m=surface.z_m + 0.5))
    with pytest.raises(ValueError, match="outside surface range"):
        layout.apply_training_workspace_boundary(
            model, data, manager, handles, task.runtime_task, "pre_boundary", -1,
        )
    np.testing.assert_array_equal(manager.layout_objects(data)[0].position, original)


def test_long_tasks_cannot_enter_boundary_layout_even_if_their_sources_match():
    for scene, task in training_tasks():
        if scene.subcategory == MULTI_SUBTASK_SUBCATEGORY:
            with pytest.raises(ValueError, match="short training task"):
                layout._training_boundary_roles(
                    scene.runtime_scene, task.runtime_task, ("paper_object_box_small",),
                )


def test_existing_paired_geometry_boundary_roles_remain_available():
    for scene, task in tolerance_discrimination_tasks():
        model, data, _, manager = _scene_case(scene, "panda")
        ObjectLayoutRandomizer(model, manager).apply(data, -1)
        names = manager.active_body_names
        source, target, _ = layout._training_boundary_roles(
            scene.runtime_scene, task.runtime_task, names,
        )
        assert source == tuple(name for name in names if name.startswith("paper_object_"))
        assert not target


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
@pytest.mark.parametrize("scene,task", CONTEXTUAL_TASKS, ids=[t.task_id for _, t in CONTEXTUAL_TASKS])
def test_new_boundary_tasks_step_through_the_canonical_backend(scene, task, robot_uid, tmp_path, monkeypatch):
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / task.task_id,
        robot_uid=robot_uid,
        workspace_boundary_mode="pre_boundary",
        record_media=False, write_rollout=False, width=16, height=12,
    ))
    try:
        environment.reset(BenchmarkCase(
            scene=scene.runtime_scene, task=task.runtime_task, seed=19,
            instruction=task.instructions[0], maximum_steps=2, replan_steps=1,
        ))
        assert isinstance(environment.simulation_backend, PresetSimulationBackend)
        recorded = environment._domain_randomization["reachability_guided_layout"]
        assert recorded["placements"][0]["anchor_kind"] == (
            "press" if task.runtime_task == PRESS_BUTTON_TASK else "grasp"
        )
        calls = []
        run_interval = environment.simulation_backend.run_control_interval

        def record_interval(**kwargs):
            calls.append(kwargs)
            return run_interval(**kwargs)

        monkeypatch.setattr(environment.simulation_backend, "run_control_interval", record_interval)
        before = environment.data.time
        environment.step(np.array((0., 0., 0., 0., 0., 0., -1.)))
        assert calls and environment.data.time > before
        assert np.all(np.isfinite(environment.data.qpos))
    finally:
        environment.close()
