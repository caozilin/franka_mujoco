from __future__ import annotations

import mujoco
import numpy as np

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import PEAR_TO_BOWL_TASK
from tasktol.tasks.planning.fruit_receptacles import (
    _PEAR_GRASP_AXIS_DISTANCE_M,
    _PEAR_GRASP_CONTACT_CENTER_ABOVE_COM_M,
    _PEAR_MODEL_AXIS_YAW_BIAS_DEG,
    _axisymmetric_pear_grasp_rotation,
    _pear_model_axis_local,
)
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.planning.presets import PresetTaskExecutor


def test_pear_has_no_hidden_finger_pinch_bands() -> None:
    model = load_scene_model("Fruit Receptacles", "panda")
    pear_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "fruit_task_pear",
    )
    geom_ids = np.flatnonzero(model.geom_bodyid == pear_body)
    collision_ids = geom_ids[model.geom_contype[geom_ids] != 0]
    box_ids = collision_ids[
        model.geom_type[collision_ids] == int(mujoco.mjtGeom.mjGEOM_BOX)
    ]

    # The only invisible box is the inset table support patch. Finger contact
    # must come from the visual-derived mesh hulls, never side-mounted planes.
    assert len(box_ids) == 1
    np.testing.assert_allclose(
        model.geom_pos[int(box_ids[0])], (0.0315, 0.0, 0.042),
    )


def test_pear_rotation_uses_green_silhouette_axis_bias() -> None:
    # Authored side pose: local X is vertical and local Y/Z span the table.
    object_rotation = np.array((
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
    ))
    grasp_rotation = _axisymmetric_pear_grasp_rotation(
        object_rotation, np.eye(3),
    )
    body_axis = object_rotation[:, 2]
    model_axis = object_rotation @ _pear_model_axis_local()
    projected_axis = model_axis.copy()
    projected_axis[2] = 0.0
    projected_axis /= np.linalg.norm(projected_axis)

    assert np.isclose(
        abs(float(grasp_rotation[:, 0] @ projected_axis)), 1.0,
        atol=1e-12,
    )
    assert _PEAR_GRASP_AXIS_DISTANCE_M == 0.036
    assert _PEAR_MODEL_AXIS_YAW_BIAS_DEG == 20.1
    assert np.isclose(
        float(grasp_rotation[:, 1] @ projected_axis), 0.0,
        atol=1e-12,
    )
    assert np.isclose(
        np.degrees(np.arccos(np.clip(
            abs(float(grasp_rotation[:, 0] @ body_axis)), -1.0, 1.0,
        ))),
        _PEAR_MODEL_AXIS_YAW_BIAS_DEG,
        atol=1e-12,
    )


def test_pear_grasp_is_strictly_centered_and_aligned_on_symmetry_axis() -> None:
    model = load_scene_model("Fruit Receptacles", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Fruit Receptacles")
    manager.activate(data, "Fruit Receptacles")
    ObjectLayoutRandomizer(model, manager).apply(data, seed=17)
    mujoco.mj_forward(model, data)

    current_position, current_rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        PEAR_TO_BOWL_TASK,
        "Fruit Receptacles",
        data,
        current_position,
        current_rotation,
    )
    grasp = next(
        frame for frame in executor.frames if frame.phase == "Close gripper"
    )

    pear_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "fruit_task_pear",
    )
    object_rotation = data.xmat[pear_body].reshape(3, 3)
    body_axis = object_rotation[:, 2].copy()
    axis_point = (
        data.xpos[pear_body]
        + _PEAR_GRASP_AXIS_DISTANCE_M * body_axis
    )
    model_axis = object_rotation @ _pear_model_axis_local()
    horizontal_axis = model_axis.copy()
    horizontal_axis[2] = 0.0
    horizontal_axis /= np.linalg.norm(horizontal_axis)

    # The downward tool's longitudinal direction is the projected pear axis;
    # its fingers therefore close in the unique horizontal normal direction.
    assert np.isclose(
        abs(float(grasp.rotation[:, 0] @ horizontal_axis)), 1.0,
        atol=1e-12,
    )
    assert np.isclose(
        float(grasp.rotation[:, 1] @ horizontal_axis), 0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(grasp.rotation[:, 2], (0.0, 0.0, -1.0))

    # EE height includes the gripper-envelope offset, but its XY grasp line
    # passes through the exact point on the pear's local-Z symmetry axis.
    np.testing.assert_allclose(grasp.position[:2], axis_point[:2], atol=1e-12)

    envelope = gripper_vertical_envelope(model, handles)
    contact_band_center_z = grasp.position[2] + 0.5 * (
        envelope.contact_upper_above_ee_m
        - envelope.closed_finger_bottom_z_offset_m
    )
    assert np.isclose(
        contact_band_center_z - data.xipos[pear_body, 2],
        _PEAR_GRASP_CONTACT_CENTER_ABOVE_COM_M,
        atol=1e-12,
    )
