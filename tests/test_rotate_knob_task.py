"""Three-size, three-color clockwise tabletop knob task."""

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
from tasktol.simulation.robot import (
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import ROTATE_KNOB_TASK
from tasktol.tasks.evaluation.rotate_knob import RotateKnobEvaluator
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.rotate_knob import RotateKnobClockwise
from tasktol.tasks.planning.types import MotionLimits
from tasktol.tasks.registry import registered_tasks


SCENE = "Rotate Knob"
SIZES = {
    "small": 0.030,
    "medium": 0.040,
    "large": 0.050,
}


def test_scene_has_three_fixed_upright_hinge_knobs() -> None:
    model = load_scene_model(SCENE, "panda")
    assert set(SceneManager._SEEDED_VARIANTS[SCENE]) == {
        (f"rotate_knob_{size}",) for size in SIZES
    }
    for size, bezel_radius in SIZES.items():
        root = model.body(f"rotate_knob_{size}")
        knob = model.body(f"rotate_knob_{size}_knob")
        joint = model.joint(f"rotate_knob_{size}_joint")
        base = model.geom(f"rotate_knob_{size}_base_geom")
        bezel = model.geom(f"rotate_knob_{size}_bezel_geom")
        paddle = model.geom(f"rotate_knob_{size}_geom")
        paddle_visual = model.geom(
            f"rotate_knob_{size}_paddle_visual_geom",
        )
        assert int(root.jntnum[0]) == 0
        assert int(knob.jntnum[0]) == 1
        assert int(joint.type[0]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        assert np.allclose(joint.axis, (0.0, 0.0, 1.0))
        assert int(base.type[0]) == int(mujoco.mjtGeom.mjGEOM_BOX)
        assert float(base.pos[2]) == pytest.approx(0.050)
        assert float(base.size[2]) == pytest.approx(0.050)
        assert np.allclose(
            model.mat_rgba[int(base.matid[0])],
            (0.32, 0.34, 0.37, 1.0),
        )
        assert int(bezel.type[0]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        assert float(bezel.size[0]) == pytest.approx(bezel_radius)
        assert int(paddle.type[0]) == int(mujoco.mjtGeom.mjGEOM_BOX)
        assert int(paddle_visual.type[0]) == int(
            mujoco.mjtGeom.mjGEOM_MESH
        )
        assert float(paddle.size[1]) < float(paddle.size[0])
        assert float(paddle.size[2]) > float(paddle.size[1])


def test_seed_randomizes_size_color_base_pose_and_initial_angle() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    observed_sizes: set[str] = set()
    observed_colors: set[tuple[int, int, int]] = set()
    observed_angles: set[float] = set()
    observed_base_yaws: set[float] = set()
    observed_base_positions: set[tuple[float, float]] = set()
    for seed in range(128):
        layout = randomizer.apply(data, seed)
        assert len(layout.placements) == 1
        root_name = manager.active_body_names[0]
        size = root_name.rsplit("_", 1)[1]
        observed_sizes.add(size)
        geom = model.geom(f"{root_name}_paddle_visual_geom")
        observed_colors.add(tuple(
            int(round(float(value) * 100.0))
            for value in geom.rgba[:3]
        ))
        joint = model.joint(f"{root_name}_joint")
        observed_angles.add(round(
            float(data.qpos[int(joint.qposadr[0])]), 4,
        ))
        root = model.body(root_name)
        observed_base_positions.add(tuple(
            round(float(value), 4) for value in root.pos[:2]
        ))
        observed_base_yaws.add(round(
            2.0 * float(np.arctan2(root.quat[3], root.quat[0])),
            4,
        ))
    assert observed_sizes == set(SIZES)
    assert observed_colors == {
        (88, 12, 10),
        (12, 62, 20),
        (10, 32, 88),
    }
    assert len(observed_angles) > 120
    assert min(observed_angles) >= -np.deg2rad(15.0) - 1e-4
    assert max(observed_angles) <= np.deg2rad(15.0) + 1e-4
    assert min(observed_angles) < -np.deg2rad(13.0)
    assert max(observed_angles) > np.deg2rad(13.0)
    assert len(observed_base_positions) > 120
    assert len(observed_base_yaws) > 120
    assert min(observed_base_yaws) < -2.8
    assert max(observed_base_yaws) > 2.8


def test_scene_registers_one_clockwise_quarter_turn_task() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (ROTATE_KNOB_TASK,)
    assert (SCENE, ROTATE_KNOB_TASK) in set(registered_tasks())


@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
def test_knob_uses_robot_morphology_for_shallow_grasp(
    robot_uid: str,
) -> None:
    model = load_scene_model(SCENE, robot_uid)
    spec = get_robot_spec(robot_uid)
    handles = find_handles(model, spec)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    set_gripper_fully_open(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    mujoco.mj_forward(model, data)

    position, rotation = ee_pose(data, handles)
    frames = RotateKnobClockwise(model, handles).plan(
        data, position, rotation, MotionLimits(),
    )
    close_frame = next(
        frame for frame in frames if frame.phase == "Close gripper on knob"
    )
    descent_frames = [
        frame for frame in frames if frame.phase == "Descend to knob"
    ]
    align_frames = [
        frame for frame in frames if frame.phase == "Align at knob"
    ]
    descent_start = next(
        index for index, frame in enumerate(frames)
        if frame.phase == "Descend to knob"
    )
    assert len(descent_frames) == 20
    descent_distance = (
        frames[descent_start - 1].position[2] - close_frame.position[2]
    )
    assert 0.0 < descent_distance <= 0.050 + 1e-9
    assert descent_frames[-1].position[2] == pytest.approx(
        close_frame.position[2],
    )
    assert len(align_frames) == 5
    assert sum(
        frame.phase == "Close gripper on knob" for frame in frames
    ) == 12
    root_name = manager.active_body_names[0]
    geom = model.geom(f"{root_name}_geom")
    half_height = float(geom.size[2])
    envelope = gripper_vertical_envelope(model, handles)
    expected_offset = envelope.upper_box_center_offset(
        half_height, height_bias_m=0.006,
    )
    assert close_frame.position[2] - data.geom_xpos[geom.id, 2] == (
        pytest.approx(expected_offset)
    )

    if robot_uid != "panda":
        deepest, shallowest = envelope.object_center_offset_range(
            half_height,
        )
        previous_offset = min(
            shallowest + 0.001,
            0.5 * (deepest + shallowest) + 0.006,
        )
        assert expected_offset >= previous_offset + 0.020

    evaluator = RotateKnobEvaluator(model, data)
    assert evaluator.robot_spec.uid == robot_uid


@pytest.mark.parametrize("seed", (0, 2, 1))
def test_each_knob_size_executes_clockwise_on_panda(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=ROTATE_KNOB_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=1000,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["rotated_clockwise"] is True
    final = result.evaluation["final_conditions"]
    assert final["within_target"] is True
    assert 70.0 <= final["clockwise_rotation_deg"] <= 110.0
    assert result.evaluation["collision"] is None
