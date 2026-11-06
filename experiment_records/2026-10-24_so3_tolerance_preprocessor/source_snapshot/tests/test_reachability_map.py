from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from tasktol.reachability.builder import (
    analytic_reach_bound,
    nominal_stage_endpoints,
    tabletop_reachability_volume,
)
from tasktol.reachability.layout import (
    WORKSPACE_BOUNDARY_MODES,
    _pre_post_endpoints,
    _training_boundary_roles,
    apply_blocks_difficulty,
    apply_task_boundary_placement,
)
from tasktol.reachability.map import ReachabilityMap
from tasktol.reachability.metric import BadnessSettings, ReachabilityProbe
from tasktol.reachability.boundary_surface import WorkspaceBoundarySurface
from tasktol.reachability.visualization import (
    clear_reachability_scene,
    populate_reachability_scene,
    populate_workspace_boundary_surface_scene,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)


def _map(positions: np.ndarray, badness: np.ndarray) -> ReachabilityMap:
    count = len(positions)
    return ReachabilityMap(
        positions=np.asarray(positions, dtype=float),
        badness=np.asarray(badness, dtype=float),
        reachable=np.asarray(badness < 10.0),
        resolution_m=np.full(count, 0.01),
        q=np.zeros((count, 7)),
        position_error_m=np.zeros(count),
        rotation_error_rad=np.zeros(count),
        minimum_singular_value=np.ones(count),
        manipulability=np.ones(count),
        joint_margin_fraction=np.ones(count),
        self_collision_clearance_m=np.ones(count),
        metadata={"robot_uid": "panda"},
    )


def test_badness_is_zero_at_safe_home_and_unbounded_for_bad_pose() -> None:
    model = load_scene_model(SceneManager.EMPTY_SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    home_position, home_rotation = ee_pose(data, handles)
    probe = ReachabilityProbe(
        model, handles, home_rotation,
        BadnessSettings(restart_count=1, maximum_iterations=60),
    )
    safe = probe.probe(home_position)
    bad = probe.probe(home_position + np.array((1.2, 0.0, 0.0)))
    assert safe.reachable
    assert safe.badness == 0.0
    assert not bad.reachable
    assert bad.badness > safe.badness


def test_map_sampling_moves_toward_higher_badness() -> None:
    positions = np.column_stack((
        np.linspace(0.3, 0.8, 101),
        np.zeros(101),
        np.full(101, 0.85),
    ))
    reachability_map = _map(positions, np.linspace(0.0, 100.0, 101))
    easy = reachability_map.sample(0.1, 7)
    hard = reachability_map.sample(0.9, 7)
    assert easy.badness < hard.badness
    assert easy.quantile < hard.quantile


def test_tabletop_volume_covers_full_table_plus_requested_margins() -> None:
    reference, lower, upper = tabletop_reachability_volume()
    np.testing.assert_allclose(reference, (0.49, 0.0, 0.675), atol=1e-9)
    np.testing.assert_allclose(lower, (-0.01, -0.80, 0.575), atol=1e-9)
    np.testing.assert_allclose(upper, (0.99, 0.80, 0.975), atol=1e-9)


def test_analytic_bound_contains_home_and_rejects_far_targets() -> None:
    for robot_uid in ("panda", "xarm7", "ur5e"):
        model = load_scene_model(SceneManager.EMPTY_SCENE, robot_uid)
        data = mujoco.MjData(model)
        handles = find_handles(model, get_robot_spec(robot_uid))
        set_home(model, data, handles)
        home_position, _ = ee_pose(data, handles)
        bound = analytic_reach_bound(model, data, handles)
        assert bound.excess_distance(home_position) < 0.0
        assert bound.excess_distance(
            bound.base_position + np.array((3.0, 0.0, 0.0))
        ) > 0.0


def test_map_populates_mujoco_user_scene() -> None:
    model = load_scene_model(SceneManager.EMPTY_SCENE, "panda")
    scene = mujoco.MjvScene(model, maxgeom=80)
    positions = np.column_stack((
        np.linspace(0.3, 0.8, 101),
        np.zeros(101),
        np.full(101, 0.85),
    ))
    reachability_map = _map(positions, np.linspace(0.0, 100.0, 101))
    point_count = populate_reachability_scene(
        scene, reachability_map, maximum_points=100,
    )
    assert 0 < point_count <= 64
    assert scene.ngeom == point_count + 16
    assert all(
        int(scene.geoms[index].type) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
        for index in range(point_count)
    )
    assert sum(
        int(scene.geoms[index].type) == int(mujoco.mjtGeom.mjGEOM_LINE)
        for index in range(point_count, scene.ngeom)
    ) == 15
    clear_reachability_scene(scene)
    assert scene.ngeom == 0


def test_boundary_surface_can_append_to_main_renderer_scene() -> None:
    model = load_scene_model(SceneManager.EMPTY_SCENE, "panda")
    scene = mujoco.MjvScene(model, maxgeom=120)
    scene.ngeom = 9
    surface = WorkspaceBoundarySurface(
        y_m=np.linspace(-0.2, 0.2, 9),
        z_m=np.linspace(0.7, 0.9, 3),
        x_boundary_m=np.tile(np.linspace(0.55, 0.65, 9), (3, 1)),
        metadata={
            "robot_uid": "panda",
            "search_bounds_xy_m": [[0.2, 0.8], [-0.3, 0.3]],
        },
    )
    count = populate_workspace_boundary_surface_scene(
        scene, surface, maximum_lines=80, append=True,
    )
    assert count > 12
    assert scene.ngeom == 9 + count
    assert all(
        int(scene.geoms[index].type) == int(mujoco.mjtGeom.mjGEOM_LINE)
        for index in range(9, scene.ngeom)
    )


def test_blocks_difficulty_is_zero_noop_and_map_guided(tmp_path: Path) -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    before = {item.body_name: item.position.copy() for item in manager.layout_objects(data)}
    assert apply_blocks_difficulty(
        model, data, manager, handles, BLOCK_TO_PLATE_TASK, 0.0, -1,
        map_directory=tmp_path,
    ) is None
    after = {item.body_name: item.position.copy() for item in manager.layout_objects(data)}
    for name in before:
        np.testing.assert_allclose(after[name], before[name])

    endpoints = nominal_stage_endpoints()
    positions = np.vstack([
        endpoints[stage] + np.array((offset, 0.0, 0.0))
        for stage in ("grasp", "place")
        for offset in (-0.01, 0.0, 0.01)
    ])
    _map(positions, np.tile(np.array((0.0, 1.0, 20.0)), 2)).save(
        tmp_path / "panda_table_home_v1.npz",
    )
    result = apply_blocks_difficulty(
        model, data, manager, handles, BLOCK_TO_PLATE_TASK, 1.0, 5,
        map_directory=tmp_path,
    )
    assert result is not None
    assert result["stage"] in {"grasp", "place"}
    assert float(result["badness"]) == 20.0
    np.testing.assert_allclose(
        np.asarray(result["actual_endpoint_m"])[:2],
        np.asarray(result["requested_endpoint_m"])[:2],
        atol=1e-6,
    )


def test_workspace_boundary_roles_cover_15_geometric_basis_tasks() -> None:
    registered = training_tasks_for_subcategory(
        GEOMETRIC_BASIS_SUBCATEGORY,
    )
    assert len(registered) == 15
    assert WORKSPACE_BOUNDARY_MODES == ("pre_boundary",)
    for scene, task in registered:
        model = load_scene_model(scene.runtime_scene, "panda")
        data = mujoco.MjData(model)
        handles = find_handles(model, get_robot_spec("panda"))
        set_home(model, data, handles)
        manager = SceneManager(model, loaded_scene=scene.runtime_scene)
        manager.activate(data, scene.runtime_scene)
        ObjectLayoutRandomizer(model, manager).apply(data, -1)
        names = tuple(
            item.body_name for item in manager.layout_objects(data)
        )
        pre, post, role_kind = _training_boundary_roles(
            scene.runtime_scene, task.runtime_task, names,
        )
        endpoints = _pre_post_endpoints(
            model, data, handles, task.runtime_task, scene.runtime_scene,
        )
        assert pre
        assert not post
        assert role_kind == "source_only"
        assert set(endpoints) == {"pregrasp", "postgrasp"}


def test_boundary_mode_moves_only_current_task_source_within_band(
    tmp_path: Path,
) -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    endpoints = nominal_stage_endpoints()
    grasp = endpoints["grasp"]
    positions = np.array((
        grasp + (-0.01, -0.01, 0.0),
        grasp + (-0.01, 0.01, 0.0),
        grasp + (0.01, -0.01, 0.0),
        grasp + (0.01, 0.01, 0.0),
    ))
    synthetic = _map(positions, np.array((0.0, 0.0, 20.0, 20.0)))
    synthetic.metadata.update({
        "robot_uid": "panda",
        "lower_m": positions.min(axis=0).tolist(),
        "upper_m": positions.max(axis=0).tolist(),
    })
    synthetic.save(tmp_path / "panda_table_home_v1.npz")
    before = {
        item.body_name: item.position.copy()
        for item in manager.layout_objects(data)
    }
    result = apply_task_boundary_placement(
        model, data, manager, handles, BLOCK_TO_PLATE_TASK, 3,
        map_directory=tmp_path,
    )
    assert result is not None
    assert abs(float(result["signed_boundary_offset_m"])) <= 0.02
    assert float(result["boundary_distance_m"]) <= 0.02 + 1e-6
    after = {
        item.body_name: item.position.copy()
        for item in manager.layout_objects(data)
    }
    moved = [
        name for name in before
        if not np.allclose(before[name], after[name], atol=1e-12)
    ]
    assert moved == ["teleop_tall_block"]
