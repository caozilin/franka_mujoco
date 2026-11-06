from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from tasktol.simulation.layouts import (
    apply_custom_layout,
    capture_custom_layout,
    list_named_custom_layouts,
    load_custom_layout,
    load_named_custom_layout,
    named_custom_layout_path,
    quaternion_with_yaw,
    save_custom_layout,
    save_named_custom_layout,
    validate_custom_layout_name,
    yaw_from_quaternion,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager
from tasktol.teleop.app import _image_ray_to_z_plane, _project_world_to_image
from tasktol.teleop.layout_visualization import (
    append_placement_region,
    placement_region_points,
)


def test_custom_layout_round_trip_restores_all_active_objects(tmp_path) -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    ObjectLayoutRandomizer(model, manager).apply(data, 27)

    first = manager.layout_objects(data)[0]
    edited_position = first.position.copy()
    edited_position[:2] += (0.031, -0.047)
    edited_quaternion = quaternion_with_yaw(first.quaternion, 0.61)
    manager.set_layout_pose(
        data, first.body_name, edited_position, edited_quaternion,
    )
    mujoco.mj_forward(model, data)

    expected = {
        item.body_name: (item.position.copy(), item.quaternion.copy())
        for item in manager.layout_objects(data)
    }
    path = tmp_path / "created-layout.json"
    save_custom_layout(
        path,
        capture_custom_layout(manager, data, robot="panda", source_seed=27),
    )

    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    apply_custom_layout(
        manager, data, load_custom_layout(path), robot="panda",
    )
    actual = {
        item.body_name: (item.position.copy(), item.quaternion.copy())
        for item in manager.layout_objects(data)
    }
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_allclose(actual[name][0], expected[name][0], atol=1e-12)
        np.testing.assert_allclose(actual[name][1], expected[name][1], atol=1e-12)


def test_world_yaw_edit_preserves_object_tilt() -> None:
    original = np.array((0.8, 0.2, -0.3, 0.45), dtype=float)
    original /= np.linalg.norm(original)
    edited = quaternion_with_yaw(original, -1.2)
    assert math.isclose(yaw_from_quaternion(edited), -1.2, abs_tol=1e-9)

    old_matrix = np.empty(9)
    new_matrix = np.empty(9)
    mujoco.mju_quat2Mat(old_matrix, original)
    mujoco.mju_quat2Mat(new_matrix, edited)
    np.testing.assert_allclose(
        old_matrix.reshape(3, 3)[2],
        new_matrix.reshape(3, 3)[2],
        atol=1e-9,
    )


def test_front_camera_projection_and_drag_plane_are_inverse() -> None:
    camera_position = np.array((0.4, -1.1, 0.9))
    target = np.array((0.2, 0.1, 0.15))
    forward = target - camera_position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack((right, up, -forward))
    pixel = _project_world_to_image(
        target, camera_position, rotation, 45.0, 4.0 / 3.0,
    )
    assert pixel is not None
    recovered = _image_ray_to_z_plane(
        pixel, target[2], camera_position, rotation, 45.0, 4.0 / 3.0,
    )
    assert recovered is not None
    np.testing.assert_allclose(recovered, target, atol=1e-10)


def test_named_layout_library_is_shared_across_robots(tmp_path) -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    layout = capture_custom_layout(
        manager, data, robot="panda", source_seed=-1,
    )

    path = save_named_custom_layout("bench_left", layout, root=tmp_path)
    assert path == tmp_path / "Blocks" / "bench_left.json"
    assert list_named_custom_layouts(
        "Blocks", root=tmp_path,
    ) == ("bench_left",)
    loaded = load_named_custom_layout(
        "Blocks", "bench_left", root=tmp_path,
    )
    assert loaded.scene == "Blocks"
    assert loaded.robot == "panda"
    assert named_custom_layout_path(
        "Blocks", "bench_left", root=tmp_path,
    ) == path

    # The source robot remains provenance only and never changes discovery or
    # application compatibility.
    apply_custom_layout(manager, data, loaded, robot="ur5e")


@pytest.mark.parametrize("name", ("", "has space", "../escape", "中文名"))
def test_named_layout_library_rejects_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError):
        validate_custom_layout_name(name)


def test_applying_custom_layout_resets_knob_articulation() -> None:
    model = load_scene_model("Rotate Knob", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Rotate Knob")
    manager.activate(data, "Rotate Knob")
    layout = capture_custom_layout(
        manager, data, robot="panda", source_seed=-1,
    )
    root_name = manager.active_body_names[0]
    joint = model.joint(f"{root_name}_joint")
    qpos_id = int(joint.qposadr[0])
    dof_id = int(joint.dofadr[0])

    data.qpos[qpos_id] = 0.73
    data.qvel[dof_id] = -1.2
    mujoco.mj_forward(model, data)
    apply_custom_layout(manager, data, layout, robot="ur5e")

    assert data.qpos[qpos_id] == pytest.approx(model.qpos0[qpos_id])
    assert data.qvel[dof_id] == pytest.approx(0.0)


def test_creation_overlay_matches_seed_initializer_anchor_envelope() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Blocks")
    manager.activate(data, "Blocks")
    randomizer = ObjectLayoutRandomizer(model, manager)
    region = randomizer.placement_region(data)
    points = placement_region_points(region, samples_per_axis=25)

    bounds = region.table_bounds_xy
    margin = region.table_edge_margin_m
    radii = np.linalg.norm(points[:, :2], axis=1)
    assert points.shape[0] > 100
    assert np.all(points[:, 0] >= bounds[0, 0] + margin)
    assert np.all(points[:, 0] <= bounds[0, 1] - margin)
    assert np.all(points[:, 1] >= bounds[1, 0] + margin)
    assert np.all(points[:, 1] <= bounds[1, 1] - margin)
    assert np.all(radii >= region.planar_reach_m[0])
    assert np.all(radii <= region.planar_reach_m[1])
    assert np.all(points[:, 2] > region.table_height_m)

    scene = mujoco.MjvScene(model, maxgeom=150)
    scene.ngeom = 7
    appended = append_placement_region(scene, region, maximum_points=100)
    assert appended == 100
    assert scene.ngeom == 107
    assert all(
        int(scene.geoms[index].category)
        == int(mujoco.mjtCatBit.mjCAT_DECOR)
        for index in range(7, 107)
    )


def test_generic_object_layout_uses_uniform_xy_proposals() -> None:
    model = load_scene_model("Geometry Plate - Upright Box", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(
        model, loaded_scene="Geometry Plate - Upright Box",
    )
    manager.activate(data, "Geometry Plate - Upright Box")
    randomizer = ObjectLayoutRandomizer(model, manager)
    samples = []
    for seed in range(256):
        layout = randomizer.apply(data, seed)
        samples.extend(
            (placement.anchor_xy - layout.sampling_center_xy)
            / layout.sampling_half_span_xy
            for placement in layout.placements
        )
    normalized = np.asarray(samples)
    assert np.all(np.abs(normalized) <= 1.0 + 1e-12)

    rng = np.random.default_rng(123)
    proposals = np.asarray([
        randomizer._sample_uniform_anchor(
            rng, layout.sampling_center_xy, layout.sampling_half_span_xy,
        )
        for _ in range(20_000)
    ])
    proposal_normalized = (
        proposals - layout.sampling_center_xy
    ) / layout.sampling_half_span_xy
    assert np.all(np.abs(np.mean(proposal_normalized, axis=0)) < 0.02)
    np.testing.assert_allclose(
        np.quantile(proposal_normalized, (0.1, 0.9), axis=0),
        ((-0.8, -0.8), (0.8, 0.8)),
        atol=0.025,
    )
