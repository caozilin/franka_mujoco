"""Press-device models, seeded variants, planning, and physical execution."""

from __future__ import annotations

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
from tasktol.tasks.catalog import (
    CLICK_BELL_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
)
from tasktol.tasks.planning.press_device import (
    _APPROACH_CLEARANCE_M,
    _HOVER_CLEARANCE_M,
    _PRECISION_SPEED_M_S,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor


CASES = (
    ("Click Bell", CLICK_BELL_TASK, "click_bell_", (-1, 1)),
    ("Press Button", PRESS_BUTTON_TASK, "press_button_", (-1, 1, 2)),
    (
        "Press Power Strip",
        PRESS_POWER_STRIP_TASK,
        "power_strip_",
        (-1, 1, 2),
    ),
)


def test_bell_uses_robotwin_shell_and_top_button_collisions() -> None:
    model = load_scene_model("Click Bell", "panda")
    for root_name in ("click_bell_base0", "click_bell_base1"):
        root_id = model.body(root_name).id
        shell_geoms = [
            geom_id
            for geom_id in range(model.ngeom)
            if (
                int(model.geom_bodyid[geom_id]) == root_id
                and int(model.geom_contype[geom_id]) != 0
                and int(model.geom_type[geom_id])
                == int(mujoco.mjtGeom.mjGEOM_MESH)
            )
        ]
        assert len(shell_geoms) >= 3
        button = model.geom(f"{root_name}_button_geom")
        assert int(model.geom_type[button.id]) == int(
            mujoco.mjtGeom.mjGEOM_MESH,
        )


def test_power_strip_reference_layouts_and_switch_shapes() -> None:
    model = load_scene_model("Press Power Strip", "panda")
    blue_material_id = model.mat("socket_plate_blue").id
    white_material_id = model.mat("power_strip_white").id
    expected_layouts = {
        "power_strip_525": (5, 2, 5),
        "power_strip_555": (5, 5, 5),
        "power_strip_5225": (5, 2, 2, 5),
    }
    for root_name, expected_layout in expected_layouts.items():
        root_id = model.body(root_name).id
        shell = model.geom(f"{root_name}_base")
        assert int(model.geom_type[shell.id]) == int(
            mujoco.mjtGeom.mjGEOM_MESH,
        )
        button_body_id = model.body(f"{root_name}_button").id
        outlet_children = sorted(
            (
                body_id for body_id in range(model.nbody)
                if (
                    int(model.body_parentid[body_id]) == root_id
                    and body_id != button_body_id
                )
            ),
            key=lambda body_id: float(model.body_pos[body_id, 0]),
        )
        actual_layout: list[int] = []
        for outlet_body_id in outlet_children:
            outlet_geoms = [
                geom_id for geom_id in range(model.ngeom)
                if int(model.geom_bodyid[geom_id]) == outlet_body_id
            ]
            expected_socket_material = (
                white_material_id
                if root_name == "power_strip_5225"
                else blue_material_id
            )
            assert any(
                int(model.geom_matid[geom_id]) == expected_socket_material
                for geom_id in outlet_geoms
            )
            slot_geoms = [
                geom_id for geom_id in outlet_geoms
                if int(model.geom_type[geom_id])
                == int(mujoco.mjtGeom.mjGEOM_BOX)
            ]
            actual_layout.append(len(slot_geoms))
            if len(slot_geoms) == 2:
                np.testing.assert_allclose(
                    sorted(model.geom_pos[geom_id, 0] for geom_id in slot_geoms),
                    [-0.009, 0.009],
                )
                np.testing.assert_allclose(
                    [model.geom_pos[geom_id, 1] for geom_id in slot_geoms],
                    [0.0, 0.0],
                )
                for geom_id in slot_geoms:
                    np.testing.assert_allclose(
                        model.geom_size[geom_id, :2], [0.0022, 0.006],
                    )
                continue

            assert len(slot_geoms) == 5
            straight = sorted(
                [
                    (
                        model.geom_pos[geom_id].copy(),
                        model.geom_size[geom_id].copy(),
                    )
                    for geom_id in slot_geoms
                    if model.geom_pos[geom_id, 1] < 0
                ],
                key=lambda item: float(item[0][0]),
            )
            np.testing.assert_allclose(
                [position[:2] for position, _ in straight],
                [[-0.011, -0.010], [0.0, -0.010], [0.011, -0.010]],
            )
            diagonal = sorted(
                (
                    model.geom_pos[geom_id, :2].copy()
                    for geom_id in slot_geoms
                    if model.geom_pos[geom_id, 1] > 0
                ),
                key=lambda position: float(position[0]),
            )
            np.testing.assert_allclose(
                diagonal,
                [[-0.008, 0.010], [0.008, 0.010]],
            )
        assert tuple(actual_layout) == expected_layout

        button = model.geom(f"{root_name}_button_geom")
        expected_button_type = (
            mujoco.mjtGeom.mjGEOM_BOX
            if root_name == "power_strip_5225"
            else mujoco.mjtGeom.mjGEOM_CYLINDER
        )
        assert int(model.geom_type[button.id]) == int(expected_button_type)
        if root_name == "power_strip_5225":
            assert int(model.geom_matid[button.id]) == white_material_id
        marker_id = next(
            geom_id for geom_id in range(model.ngeom)
            if (
                int(model.geom_bodyid[geom_id]) == button_body_id
                and int(model.geom_type[geom_id])
                == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
            )
        )
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[marker_id])
        marker_axis = rotation.reshape(3, 3)[:, 2]
        assert abs(marker_axis[1]) > abs(marker_axis[0])


@pytest.mark.parametrize(
    "scene,task",
    tuple((scene, task) for scene, task, _, _ in CASES),
)
def test_press_plan_ends_on_press_and_uses_faster_descent(
    scene: str,
    task: str,
) -> None:
    assert _PRECISION_SPEED_M_S == pytest.approx(0.0375)
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, position, rotation)
    phases = tuple(frame.phase for frame in executor.frames)
    assert phases[-1].startswith("Press ")
    assert not any(phase.startswith("Hold ") for phase in phases)
    assert not any(phase.startswith("Retract ") for phase in phases)
    assert "Release gripper" not in phases
    assert executor.frames[-1].gripper_closed
    assert executor.actions[-1].gripper_closed
    assert sum(phase == "Close gripper" for phase in phases) == 12
    if scene == "Press Button":
        approach = next(f for f in executor.frames if f.phase == "Close gripper")
        hover = next(f for f in reversed(executor.frames)
                     if f.phase == "Descend above button")
        assert np.linalg.norm(approach.position - hover.position) + 0.018 == pytest.approx(0.05)


@pytest.mark.parametrize(
    "scene,task",
    (
        ("Click Bell", CLICK_BELL_TASK),
        ("Press Power Strip", PRESS_POWER_STRIP_TASK),
    ),
)
def test_bell_and_power_strip_use_one_rest_to_rest_press_descent(
    scene: str,
    task: str,
) -> None:
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, position, rotation)

    assert not any(
        frame.phase.startswith("Descend above") for frame in executor.frames
    )
    press_frames = [
        frame for frame in executor.frames if frame.phase.startswith("Press ")
    ]
    close_position = [
        frame for frame in executor.frames if frame.phase == "Close gripper"
    ][-1].position
    positions = np.asarray([
        close_position, *(frame.position for frame in press_frames),
    ])
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10.0
    assert np.all(speeds > 0.0)
    assert np.max(speeds) <= _PRECISION_SPEED_M_S * (1.0 + 1e-9)
    assert speeds[0] < 0.25 * np.max(speeds)
    assert speeds[-1] < 0.25 * np.max(speeds)
    cruise = speeds[len(speeds) // 3:2 * len(speeds) // 3]
    assert np.ptp(cruise) < 1e-10


@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
def test_power_strip_press_depth_respects_large_gripper_clearance(
    robot_uid: str,
) -> None:
    scene = "Press Power Strip"
    model = load_scene_model(scene, robot_uid)
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        PRESS_POWER_STRIP_TASK, scene, data, position, rotation,
    )
    approach = [
        frame for frame in executor.frames if frame.phase == "Close gripper"
    ][-1]
    press = executor.frames[-1]
    # The direct descent starts 90 + 18 mm above unpressed contact. Panda
    # retains the original overtravel while larger grippers stop at 80%.
    commanded_depth = (
        approach.position[2]
        - _APPROACH_CLEARANCE_M
        - _HOVER_CLEARANCE_M
        - press.position[2]
    )
    expected = 0.0134 if robot_uid == "panda" else 0.0048
    assert commanded_depth == pytest.approx(expected)

    streamed_translation = np.zeros(3)
    while executor.active:
        action = executor.rate_scaled_trajectory_action(5.0)
        assert action is not None
        streamed_translation += action.value[:3]
    np.testing.assert_allclose(
        position + streamed_translation,
        press.position,
        atol=1e-10,
    )
    assert executor.rate_scaled_trajectory_action(5.0) is None


@pytest.mark.parametrize("scene,task,prefix,seeds", CASES)
def test_seeded_press_device_variants(
    scene: str,
    task: str,
    prefix: str,
    seeds: tuple[int, ...],
) -> None:
    del task
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    randomizer = ObjectLayoutRandomizer(model, manager)
    variants: set[str] = set()
    for seed in seeds:
        randomizer.apply(data, seed)
        assert len(manager.active_body_names) == 1
        active = manager.active_body_names[0]
        assert active.startswith(prefix)
        variants.add(active)
        joint_id = model.joint(f"{active}_button_joint").id
        qpos_address = int(model.jnt_qposadr[joint_id])
        assert float(data.qpos[qpos_address]) == pytest.approx(0.0)
    assert len(variants) == len(seeds)


@pytest.mark.parametrize(
    "scene,task",
    tuple((scene, task) for scene, task, _, _ in CASES),
)
@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
def test_press_device_nominal_execution(
    scene: str,
    task: str,
    robot_uid: str,
) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=scene,
        task=task,
        robot_uid=robot_uid,
        seed=-1,
        angle_deg=0,
        maximum_frames=(
            1200
            if scene == "Press Power Strip" and robot_uid != "panda"
            else 550
        ),
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["pressed"] is True
    assert result.evaluation["collision"] is None
    if task == PRESS_POWER_STRIP_TASK and robot_uid != "panda":
        maximum_press = result.evaluation["final_conditions"][
            "maximum_press_m"
        ]
        assert 0.0048 <= maximum_press < 0.0055
