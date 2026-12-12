"""Randomly oriented object placement on a matching paper decal."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import (
    GEOMETRY_PLATE_CUBE_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    UNSEEN_BOX_REGION_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import CUBE_TO_PLATE_TASK, PLACE_OBJECT_ON_PAPER_TASK
from tasktol.tasks.planning.paper_placement import PlaceBlockOnPaper
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.planning.types import MotionLimits
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import create_task_evaluator, registered_tasks


SCENE = "Paper Placement"
VARIANTS = (
    ("cube", "2", False, 0.030, 0.030),
    ("cube", "3", False, 0.040, 0.040),
    ("cube", "4", False, 0.050, 0.050),
    ("box", "medium", False, 0.080, 0.060),
    ("box", "large", False, 0.100, 0.070),
    ("box", "small", False, 0.070, 0.040),
    ("cylinder", "medium", False, 0.080, 0.030),
    ("cylinder", "large", False, 0.100, 0.050),
    ("cylinder", "small", False, 0.090, 0.040),
    ("box", "medium", True, 0.060, 0.060),
    ("box", "large", True, 0.070, 0.070),
    ("box", "small", True, 0.040, 0.040),
    ("cylinder", "medium", True, 0.030, 0.030),
    ("cylinder", "large", True, 0.050, 0.050),
    ("cylinder", "small", True, 0.040, 0.040),
)
REPRESENTATIVE_SEEDS = (0, 50, 24, 3, 19, 34, 2, 27, 38, 4, 9, 1, 5, 6, 17)


def _suffix(shape: str, size: str, upright: bool) -> str:
    return f"{shape}_{size}{'_upright' if upright else ''}"


def test_scene_defines_all_fifteen_shape_size_pose_variants() -> None:
    assert set(SceneManager._SEEDED_VARIANTS[SCENE]) == {
        (
            f"paper_object_{_suffix(shape, size, upright)}",
            f"paper_decal_{_suffix(shape, size, upright)}",
        )
        for shape, size, upright, _, _ in VARIANTS
    }


def test_each_seed_has_one_matching_object_and_decal_with_random_yaws() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    observed_variants: set[str] = set()
    observed_colors: set[tuple[float, float, float]] = set()
    yaw_pairs: set[tuple[float, float]] = set()
    for seed in range(256):
        layout = randomizer.apply(data, seed)
        objects = [
            name for name in manager.active_body_names
            if name.startswith("paper_object_")
        ]
        decals = [
            name for name in manager.active_body_names
            if name.startswith("paper_decal_")
        ]
        assert len(objects) == len(decals) == 1
        suffix = objects[0].removeprefix("paper_object_")
        assert decals[0] == f"paper_decal_{suffix}"
        observed_variants.add(suffix)
        object_geom = model.geom(f"{objects[0]}_geom").id
        observed_colors.add(tuple(
            int(round(float(value) * 100.0))
            for value in model.geom_rgba[object_geom, :3]
        ))
        assert len(layout.placements) == 2
        yaw_pairs.add(tuple(
            round(placement.yaw_rad, 4)
            for placement in layout.placements
        ))
    assert observed_variants == {
        _suffix(shape, size, upright)
        for shape, size, upright, _, _ in VARIANTS
    }
    assert observed_colors == {
        (88, 12, 10),
        (95, 78, 8),
        (58, 22, 82),
        (12, 72, 28),
        (10, 56, 92),
        (95, 38, 8),
    }
    assert len(yaw_pairs) > 200
    assert any(abs(object_yaw - decal_yaw) > 0.5 for object_yaw, decal_yaw in yaw_pairs)


@pytest.mark.parametrize(
    "scene_name",
    (
        SCENE,
        GEOMETRY_REGION_BOX_LYING_SCENE,
        GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
        GEOMETRY_REGION_CUBE_SCENE,
        GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
        UNSEEN_BOX_REGION_SCENE,
    ),
)
def test_all_white_region_scenes_randomize_source_and_target_xy(
    scene_name: str,
) -> None:
    model = load_scene_model(scene_name, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene_name)
    manager.activate(data, scene_name)
    randomizer = ObjectLayoutRandomizer(model, manager)
    source_positions: set[tuple[float, float]] = set()
    target_positions: set[tuple[float, float]] = set()
    for seed in range(16):
        layout = randomizer.apply(data, seed, variant_index=0)
        source = next(
            item for item in manager.layout_objects(data)
            if item.body_name.startswith("paper_object_")
            or item.body_name == "ycb_sugar_box"
        )
        target = next(
            item for item in manager.layout_objects(data)
            if item.body_name.startswith("paper_decal_")
            or item.body_name == "unseen_box_white_region"
        )
        source_positions.add(tuple(np.round(source.position[:2], 8)))
        target_positions.add(tuple(np.round(target.position[:2], 8)))
        assert layout.minimum_clearance_m >= randomizer.limits.minimum_clearance_m
    assert len(source_positions) == 16
    assert len(target_positions) == 16


@pytest.mark.parametrize(
    "scene_name",
    (GEOMETRY_REGION_BOX_UPRIGHT_SCENE, UNSEEN_BOX_REGION_SCENE),
)
def test_upright_boxes_do_not_stay_aligned_with_white_region(
    scene_name: str,
) -> None:
    model = load_scene_model(scene_name, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene_name)
    manager.activate(data, scene_name)
    randomizer = ObjectLayoutRandomizer(model, manager)
    relative_yaws: set[float] = set()
    for seed in range(32):
        layout = randomizer.apply(data, seed, variant_index=0)
        assert len(layout.placements) == 2
        object_yaw, region_yaw = (
            placement.yaw_rad for placement in layout.placements
        )
        relative_yaw = float(np.arctan2(
            np.sin(object_yaw - region_yaw),
            np.cos(object_yaw - region_yaw),
        ))
        assert not np.isclose(relative_yaw, 0.0, atol=1e-8)
        relative_yaws.add(round(relative_yaw, 6))
    assert len(relative_yaws) == 32


def test_every_decal_is_one_centimetre_larger_in_each_dimension() -> None:
    model = load_scene_model(SCENE, "panda")
    for shape, size, upright, length, width in VARIANTS:
        suffix = _suffix(shape, size, upright)
        decal = model.geom(f"paper_decal_{suffix}_geom")
        assert int(decal.type[0]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        assert np.allclose(
            2.0 * decal.size[:2],
            (length + 0.020, width + 0.020),
        )
        assert int(decal.contype[0]) == 0
        assert int(decal.conaffinity[0]) == 0


def test_scene_registers_one_generic_object_task() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (
        PLACE_OBJECT_ON_PAPER_TASK,
    )
    assert (SCENE, PLACE_OBJECT_ON_PAPER_TASK) in set(registered_tasks())


def test_fixed_panda_lying_cylinder_grasp_is_at_axis_height() -> None:
    scene = GEOMETRY_REGION_CYLINDER_LYING_SCENE
    model = load_scene_model(scene, "panda", fixed_training=True)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 3, fixed_training=True)
    body, geom = "paper_object_cylinder_large", "paper_object_cylinder_large_geom"
    planner = PlaceBlockOnPaper(model, handles, fixed_training=True)
    pick = planner._pick_cylinder(data, body, geom, *ee_pose(data, handles), MotionLimits(), upright=False)
    np.testing.assert_allclose(pick.grasp_position, data.geom_xpos[model.geom(geom).id], atol=1e-12)
    np.testing.assert_allclose(2 * model.geom("paper_decal_cylinder_large_geom").size[:2], (0.115, 0.075))


def test_fixed_upright_box_target_is_15mm_wider_than_footprint() -> None:
    model = load_scene_model(GEOMETRY_REGION_BOX_UPRIGHT_SCENE, "panda", fixed_training=True)
    box = model.geom("paper_object_box_large_upright_geom").size[:2]
    decal = model.geom("paper_decal_box_large_upright_geom").size[:2]
    np.testing.assert_allclose(2 * (decal - box), (0.015, 0.015))


@pytest.mark.parametrize(
    ("yaw_deg", "roll_deg", "offset_xy_m", "aligned", "inside"),
    (
        (0, 0, (0, 0), True, True),
        (9, 60, (0, 0), True, True),
        (11, 0, (0, 0), False, False),
        (90, 0, (0, 0), False, False),
        (180, 0, (0, 0), True, True),
        (0, 0, (0.0079, 0), True, True),
        (0, 0, (0.0081, 0), True, False),
        (0, 0, (0, -0.0081), True, False),
        (9.6425, 0, (-0.02376, -0.01415), True, False),
        (0, 0, (0.070, 0), True, False),
    ),
)
def test_lying_cylinder_paper_success_requires_alignment_and_footprint_inside(
    yaw_deg, roll_deg, offset_xy_m, aligned, inside,
) -> None:
    scene = GEOMETRY_REGION_CYLINDER_LYING_SCENE
    model = load_scene_model(scene, "panda", fixed_training=True)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 3, fixed_training=True, robot_uid="panda")
    evaluator = create_task_evaluator(scene, PLACE_OBJECT_ON_PAPER_TASK, model, data)

    decal_rotation = data.geom_xmat[evaluator.decal_geom].reshape(3, 3)
    rotation = (
        Rotation.from_matrix(decal_rotation)
        * Rotation.from_euler("z", yaw_deg, degrees=True)
        * Rotation.from_euler("y", 90, degrees=True)
        * Rotation.from_euler("z", roll_deg, degrees=True)
    )
    position = data.geom_xpos[evaluator.decal_geom].copy()
    position += decal_rotation[:, :2] @ offset_xy_m
    table_geom = int(model.body_geomadr[evaluator.table_body])
    position[2] = data.geom_xpos[table_geom, 2] + model.geom_size[table_geom, 2]
    position[2] += model.geom_size[evaluator.cube_geom, 0]
    manager.set_layout_pose(data, evaluator.cube_name, position, np.roll(rotation.as_quat(), 1))
    mujoco.mj_forward(model, data)

    evaluator.observe_frame(data, gripper_closed=False)
    result = evaluator.result(executor_finished=True)
    conditions = result["final_conditions"]
    assert conditions["valid_height"] is True
    assert result["success"] is (aligned and inside)
    assert conditions["inside_paper_region"] is inside
    assert conditions["cylinder_axis_aligned"] is aligned
    assert conditions["cylinder_axis_error_deg"] == pytest.approx(min(yaw_deg, 180 - yaw_deg), abs=1e-6)


@pytest.mark.parametrize(
    ("robot_uid", "expected_adjustment_m"),
    (("panda", -0.010), ("xarm7", 0.0), ("ur5e", 0.0)),
)
def test_smallest_cube_grasp_depth_is_robot_specific(
    robot_uid: str,
    expected_adjustment_m: float,
) -> None:
    model = load_scene_model(SCENE, robot_uid)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(
        data, 0, variant_index=0,
    )
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        PLACE_OBJECT_ON_PAPER_TASK, SCENE, data, position, rotation,
    )
    cube_body = model.body("paper_object_cube_2").id
    cube_geom = model.geom("paper_object_cube_2_geom").id
    np.testing.assert_allclose(
        model.geom_friction[cube_geom], (1.0, 0.010, 0.001),
    )
    assert model.geom_priority[cube_geom] == 1
    baseline = gripper_vertical_envelope(
        model, handles,
    ).upper_box_center_offset(float(model.geom_size[cube_geom, 2]), 0.0)
    align = next(
        frame for frame in executor.frames if frame.phase == "Align at block"
    )
    np.testing.assert_allclose(
        align.position[2] - data.xpos[cube_body, 2],
        baseline + expected_adjustment_m,
        atol=1e-12,
    )


def test_small_cube_does_not_stick_to_open_panda_finger() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_PLATE_CUBE_SCENE,
        task=CUBE_TO_PLATE_TASK,
        robot_uid="panda",
        seed=1014582103,
        angle_deg=0,
        controller_mode="sqp_specific",
    ))

    assert result.success, result.as_dict()
    final = result.evaluation["final_conditions"]
    assert final["inside_plate"] is True
    assert final["support_contact"] is True


def test_lying_cylinder_trajectory_executes_without_q7_margin_rule() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="panda",
        seed=2253453209,
        angle_deg=0,
        controller_mode="sqp_specific",
        maximum_frames=1500,
    ))

    assert result.success, result.as_dict()


@pytest.mark.parametrize("seed", REPRESENTATIVE_SEEDS)
def test_every_shape_size_has_a_successful_panda_execution(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=1500,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["placed"] is True
    assert result.evaluation["collision"] is None
