"""Three randomly oriented cubes stacked red-green-purple on paper."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    _setup_trial,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import STACK_COLORED_BLOCKS_TASK


SCENE = "Color Block Stack"
_CUBES = (
    "stack_cube_red",
    "stack_cube_green",
    "stack_cube_purple",
)


def test_stack_target_is_a_collision_free_trimmed_paper_decal() -> None:
    model = load_scene_model(SCENE, "panda")
    for color in ("red", "green", "purple"):
        cube_geom = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"stack_cube_{color}_geom",
        )
        np.testing.assert_allclose(model.geom_size[cube_geom], (0.02,) * 3)
        np.testing.assert_allclose(
            model.geom_friction[cube_geom], (4.0, 0.03, 0.003),
        )
        np.testing.assert_allclose(model.geom_solref[cube_geom], (0.003, 1.0))
        np.testing.assert_allclose(
            model.geom_solimp[cube_geom, :3], (0.99, 0.999, 0.001),
        )
        cube_body = int(model.geom_bodyid[cube_geom])
        assert model.body_mass[cube_body] == pytest.approx(0.18)
        joint = int(model.body_jntadr[cube_body])
        dof = int(model.jnt_dofadr[joint])
        np.testing.assert_allclose(model.dof_damping[dof:dof + 6], 0.08)
        np.testing.assert_allclose(
            model.dof_frictionloss[dof:dof + 6], 0.02,
        )
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "stack_paper_target_geom",
    )
    assert geom >= 0
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE
    # The former 45 mm target is enlarged by 10 mm in both dimensions.
    np.testing.assert_allclose(model.geom_size[geom, :2], (0.0275, 0.0275))
    assert model.geom_contype[geom] == 0
    assert model.geom_conaffinity[geom] == 0
    for name in (
        "stack_red_table_adhesion",
        "stack_green_red_adhesion",
        "stack_purple_green_adhesion",
    ):
        equality = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_EQUALITY, name,
        )
        assert equality >= 0
        assert not bool(model.eq_active0[equality])


def test_cubes_are_free_in_left_region_and_fixed_yaw_target_stays_right() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)

    layouts = [randomizer.apply(data, seed) for seed in range(32)]
    yaw_by_seed = []
    xy_by_seed = []
    target_xy_by_seed = []
    for layout in layouts:
        placements = {
            placement.names[0]: placement
            for placement in layout.placements
        }
        yaw_by_seed.append(tuple(
            placements[name].yaw_rad for name in _CUBES
        ))
        xy_by_seed.append(tuple(
            tuple(placements[name].anchor_xy) for name in _CUBES
        ))
        target = placements["stack_paper_target"]
        target_xy_by_seed.append(target.anchor_xy)
        assert target.yaw_rad == 0.0
        assert all(
            placements[name].anchor_xy[1] > 0.0
            for name in _CUBES
        )
        assert target.anchor_xy[1] < 0.0

    x_orders = set()
    y_orders = set()
    for positions in xy_by_seed:
        assert all(
            np.linalg.norm(np.asarray(first) - np.asarray(second))
            >= 0.090 - 1e-12
            for index, first in enumerate(positions)
            for second in positions[index + 1:]
        )
        array = np.asarray(positions)
        assert np.all((0.4185 <= array[:, 0]) & (array[:, 0] <= 0.542))
        assert np.all((0.016 <= array[:, 1]) & (array[:, 1] <= 0.144))
        x_orders.add(tuple(np.argsort(array[:, 0])))
        y_orders.add(tuple(np.argsort(array[:, 1])))
    assert len(x_orders) > 2
    assert len(y_orders) > 2
    all_cube_positions = np.asarray(xy_by_seed).reshape(-1, 2)
    assert np.min(all_cube_positions[:, 1]) < 0.032
    assert np.max(all_cube_positions[:, 1]) > 0.128
    assert all(len({tuple(np.round(xy, 8)) for xy in positions}) == 3 for positions in xy_by_seed)
    assert len({tuple(np.round(yaws, 6)) for yaws in yaw_by_seed}) == 32
    assert all(
        len({round(yaw, 6) for yaw in yaws}) == len(_CUBES)
        for yaws in yaw_by_seed
    )
    assert all(
        -np.pi <= yaw <= np.pi
        for yaws in yaw_by_seed
        for yaw in yaws
    )
    target_x = np.asarray(target_xy_by_seed)[:, 0]
    target_y = np.asarray(target_xy_by_seed)[:, 1]
    assert np.all((0.4765 <= target_x) & (target_x <= 0.5165))
    assert np.all((-0.100 <= target_y) & (target_y <= -0.060))


def test_disabled_seed_uses_left_source_row_and_right_target() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    randomizer.apply(data, -1)
    objects = {
        item.body_name: item
        for item in manager.layout_objects(data)
    }
    np.testing.assert_allclose(
        objects["stack_paper_target"].position[:2], (0.4965, -0.08),
    )
    np.testing.assert_allclose(
        objects["stack_cube_red"].position[:2], (0.4315, 0.08),
    )
    np.testing.assert_allclose(
        objects["stack_cube_green"].position[:2], (0.48025, 0.08),
    )
    np.testing.assert_allclose(
        objects["stack_cube_purple"].position[:2], (0.529, 0.08),
    )
    np.testing.assert_allclose(
        objects["stack_paper_target"].quaternion, (1.0, 0.0, 0.0, 0.0),
    )


def test_xarm_first_cube_uses_nearest_equivalent_placement_rotation() -> None:
    _, _, _, plan = _setup_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=STACK_COLORED_BLOCKS_TASK,
        robot_uid="xarm7",
        seed=0,
        angle_deg=0,
        maximum_frames=1,
    ))
    lift_rotation = next(
        frame.rotation for frame in plan.frames if frame.phase == "Lift block"
    )
    placement_rotation = next(
        frame.rotation
        for frame in reversed(plan.frames)
        if frame.phase == "Move red cube above stack"
    )
    cosine = np.clip(
        (np.trace(lift_rotation.T @ placement_rotation) - 1.0) * 0.5,
        -1.0,
        1.0,
    )
    assert np.degrees(np.arccos(cosine)) <= 45.0 + 1e-9


@pytest.mark.parametrize(
    ("robot_uid", "maximum_frames"),
    (("panda", 750), ("xarm7", 1100), ("ur5e", 1100)),
)
def test_random_yaw_stack_remains_stable_after_release(
    robot_uid: str,
    maximum_frames: int,
) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=STACK_COLORED_BLOCKS_TASK,
        robot_uid=robot_uid,
        seed=0,
        angle_deg=0,
        maximum_frames=maximum_frames,
    ))
    assert result.success, result.as_dict()
    final = result.evaluation["final_conditions"]
    assert final["support_contacts"] == {
        "red_table": True,
        "red_green": True,
        "green_purple": True,
    }
    assert final["adhesion_active"] == {
        "red": True,
        "green": True,
        "purple": True,
    }
    assert final["upright"] is True
    assert final["yaw_aligned_to_paper"] is True
    assert max(final["yaw_alignment_errors_deg"].values()) <= 5.0
