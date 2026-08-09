"""Matched box/cylinder insertion scene, layouts, and generated plans."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import INSERT_OBJECT_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor


SIZES = {
    "medium": (0.080, 0.030),
    "large": (0.100, 0.050),
    "small": (0.090, 0.040),
}
SHAPES = ("box", "cylinder")
COLORS = ("red", "green", "blue")
MODES = ("up", "front_left", "front_right")


def _body_geoms(model: mujoco.MjModel, body_name: str) -> list[int]:
    body_id = model.body(body_name).id
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == body_id
    ]


def test_insert_objects_have_exact_shape_size_and_three_colors() -> None:
    model = load_scene_model("Insert Object", "panda")
    material_ids = {
        color: model.mat(f"insert_object_{color}").id
        for color in COLORS
    }
    assert len(set(material_ids.values())) == 3

    for shape in SHAPES:
        for size_name, (length, width) in SIZES.items():
            for color in COLORS:
                name = f"insert_object_{shape}_{size_name}_{color}"
                geom = model.geom(f"{name}_geom")
                assert int(model.geom_matid[geom.id]) == material_ids[color]
                if shape == "box":
                    assert int(model.geom_type[geom.id]) == int(
                        mujoco.mjtGeom.mjGEOM_BOX,
                    )
                    np.testing.assert_allclose(
                        model.geom_size[geom.id],
                        (0.5 * width, 0.5 * width, 0.5 * length),
                    )
                else:
                    assert int(model.geom_type[geom.id]) == int(
                        mujoco.mjtGeom.mjGEOM_CYLINDER,
                    )
                    np.testing.assert_allclose(
                        model.geom_size[geom.id, :2],
                        (0.5 * width, 0.5 * length),
                    )


def test_holders_have_exact_clearance_and_upward_depth() -> None:
    model = load_scene_model("Insert Object", "panda")
    for shape in SHAPES:
        for size_name, (_, width) in SIZES.items():
            expected_hole = width + 0.005
            for mode in MODES:
                name = f"insert_container_{shape}_{size_name}_{mode}"
                geom_ids = _body_geoms(model, name)
                assert geom_ids
                collision_geom_ids = [
                    geom_id for geom_id in geom_ids
                    if int(model.geom_contype[geom_id]) != 0
                ]
                def local_z_half(geom_id: int) -> float:
                    if int(model.geom_type[geom_id]) == int(
                        mujoco.mjtGeom.mjGEOM_CYLINDER,
                    ):
                        return float(model.geom_size[geom_id, 1])
                    return float(model.geom_size[geom_id, 2])

                z_low = min(
                    float(model.geom_pos[g, 2] - local_z_half(g))
                    for g in collision_geom_ids
                )
                z_high = max(
                    float(model.geom_pos[g, 2] + local_z_half(g))
                    for g in collision_geom_ids
                )
                if mode == "up":
                    np.testing.assert_allclose(
                        (z_low, z_high), (-0.0325, 0.0325), atol=1e-9,
                    )
                    base = min(
                        collision_geom_ids,
                        key=lambda g: float(model.geom_pos[g, 2]),
                    )
                    np.testing.assert_allclose(
                        2.0 * local_z_half(base),
                        0.005,
                        atol=1e-9,
                    )
                    np.testing.assert_allclose(
                        model.site(f"{name}_hole_site").pos[2],
                        0.0335,
                        atol=1e-9,
                    )
                else:
                    np.testing.assert_allclose(
                        (z_low, z_high), (-0.0325, 0.0325), atol=1e-9,
                    )

                if shape == "box":
                    left = min(
                        (
                            g for g in collision_geom_ids
                            if model.geom_pos[g, 0] < 0
                        ),
                        key=lambda g: float(model.geom_pos[g, 0]),
                    )
                    inner_x = float(
                        model.geom_pos[left, 0] + model.geom_size[left, 0]
                    )
                    np.testing.assert_allclose(
                        -2.0 * inner_x, expected_hole, atol=1e-9,
                    )
                else:
                    ring = [
                        g for g in geom_ids
                        if int(model.geom_contype[g]) != 0
                        and int(model.geom_type[g])
                        == int(mujoco.mjtGeom.mjGEOM_BOX)
                    ]
                    assert len(ring) == 48
                    inner_radius = float(
                        np.linalg.norm(model.geom_pos[ring[0], :2])
                        - model.geom_size[ring[0], 0]
                    )
                    np.testing.assert_allclose(
                        2.0 * inner_radius, expected_hole, atol=2e-6,
                    )
                    collision_bottoms = [
                        g for g in collision_geom_ids
                        if int(model.geom_type[g])
                        == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
                    ]
                    assert len(collision_bottoms) == 1
                    bottom = collision_bottoms[0]
                    np.testing.assert_allclose(
                        model.geom_size[bottom, :2],
                        (0.070, 0.0025),
                        atol=1e-9,
                    )
                    visual_bottoms = [
                        g for g in geom_ids
                        if (
                            int(model.geom_contype[g]) == 0
                            and int(model.geom_type[g])
                            == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
                        )
                    ]
                    assert len(visual_bottoms) == 1
                    visual_bottom = visual_bottoms[0]
                    np.testing.assert_allclose(
                        model.geom_pos[visual_bottom, 2]
                        + model.geom_size[visual_bottom, 1],
                        -0.0275,
                        atol=1e-9,
                    )


def test_cylinder_holder_visual_mesh_exposes_inner_wall_and_floor() -> None:
    mesh_directory = (
        Path(__file__).parents[1] / "assets" / "objects" / "object_insert"
    )
    for size_name, (_, width) in SIZES.items():
        lines = (
            mesh_directory / f"cylinder_holder_{size_name}.obj"
        ).read_text(encoding="utf-8").splitlines()
        vertices = np.asarray([
            tuple(float(value) for value in line.split()[1:])
            for line in lines
            if line.startswith("v ")
        ])
        faces = [
            tuple(int(value) - 1 for value in line.split()[1:])
            for line in lines
            if line.startswith("f ")
        ]
        hole_radius = 0.5 * (width + 0.005)
        inner_wall_faces = []
        floor_faces = []
        for face in faces:
            points = vertices[list(face)]
            radii = np.linalg.norm(points[:, :2], axis=1)
            if np.allclose(radii, hole_radius) and np.ptp(points[:, 2]) > 0:
                inner_wall_faces.append(points)
            if (
                np.isclose(radii, 0.0).any()
                and np.allclose(points[:, 2], -0.0275)
            ):
                floor_faces.append(points)

        assert len(inner_wall_faces) == 192
        assert len(floor_faces) == 96
        for points in inner_wall_faces:
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            radial = points[:, :2].mean(axis=0)
            assert float(normal[:2] @ radial) < 0.0
        for points in floor_faces:
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            assert float(normal[2]) > 0.0


def test_insert_object_exposes_only_18_upward_matched_variants() -> None:
    expected = {
        (
            f"insert_container_{shape}_{size_name}_{mode}",
            f"insert_object_{shape}_{size_name}_{color}",
        )
        for shape in SHAPES
        for size_name in SIZES
        for color in COLORS
        for mode in ("up",)
    }
    assert set(SceneManager._SEEDED_VARIANTS["Insert Object"]) == expected
    hidden_side_holders = {
        f"insert_container_{shape}_{size_name}_{mode}"
        for shape in SHAPES
        for size_name in SIZES
        for mode in ("front_left", "front_right")
    }
    assert hidden_side_holders <= set(
        SceneManager.body_names("Insert Object"),
    )
    assert not any(
        hidden_side_holders & set(variant)
        for variant in SceneManager._SEEDED_VARIANTS["Insert Object"]
    )


def test_random_layout_activates_only_upward_holders() -> None:
    model = load_scene_model("Insert Object", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Insert Object")
    manager.activate(data, "Insert Object")
    randomizer = ObjectLayoutRandomizer(model, manager)
    observed_modes: set[str] = set()

    for seed in range(90):
        randomizer.apply(data, seed)
        container_name = next(
            name for name in manager.active_body_names
            if name.startswith("insert_container_")
        )
        object_name = next(
            name for name in manager.active_body_names
            if name.startswith("insert_object_")
        )
        _, _, container_shape, container_size, mode_a, *mode_b = (
            container_name.split("_")
        )
        mode = "_".join((mode_a, *mode_b))
        _, _, object_shape, object_size, _ = object_name.split("_")
        assert (container_shape, container_size) == (
            object_shape, object_size,
        )
        observed_modes.add(mode)

        body = model.body(container_name)
        position = data.xpos[body.id]
        object_body = model.body(object_name)
        object_axis = data.xmat[object_body.id].reshape(3, 3)[:, 2]
        site = model.site(f"{container_name}_hole_site")
        normal = data.site_xmat[site.id].reshape(3, 3)[:, 2]
        assert mode == "up"
        assert 0.568 <= position[0] <= 0.601
        assert -0.16 <= position[1] <= 0.16
        np.testing.assert_allclose(normal, (0.0, 0.0, 1.0), atol=1e-8)
        np.testing.assert_allclose(
            object_axis,
            (0.0, 0.0, 1.0),
            atol=1e-8,
        )

    assert observed_modes == {"up"}


def test_insert_object_plan_moves_and_orients_box_simultaneously() -> None:
    model = load_scene_model("Insert Object", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Insert Object")
    manager.activate(data, "Insert Object")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        INSERT_OBJECT_TASK,
        "Insert Object",
        data,
        position,
        rotation,
    )
    phases = tuple(frame.phase for frame in executor.frames)
    assert "Close gripper" in phases
    assert "Orient object for insertion" not in phases
    assert "Move and orient object above matching hole" in phases
    assert "Align object with hole" in phases
    assert "Settle at hole" not in phases
    assert "Insert object" in phases
    assert phases[-1] == "Object inserted"
    assert executor.frames[-1].gripper_closed


def test_upright_cylinder_keeps_grasped_axial_orientation() -> None:
    model = load_scene_model("Insert Object", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Insert Object")
    manager.activate(data, "Insert Object")
    ObjectLayoutRandomizer(model, manager).apply(data, 1)
    assert any(
        name.startswith("insert_object_cylinder_")
        for name in manager.active_body_names
    )
    assert any(name.endswith("_up") for name in manager.active_body_names)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        INSERT_OBJECT_TASK,
        "Insert Object",
        data,
        position,
        rotation,
    )

    for frame in executor.frames:
        np.testing.assert_allclose(frame.rotation, rotation, atol=1e-10)
    assert "Orient object for insertion" not in {
        frame.phase for frame in executor.frames
    }


@pytest.mark.parametrize("seed", (-1, 3, 2, 4, 1, 5))
def test_insert_object_representative_panda_execution(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene="Insert Object",
        task=INSERT_OBJECT_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=1300,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["grasped"] is True
    assert result.evaluation["subgoals"]["aligned"] is True
    assert result.evaluation["subgoals"]["inserted"] is True
    assert (
        result.evaluation["final_conditions"]["insertion_depth_m"]
        >= 0.035
    )
    assert result.evaluation["collision"] is None
