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
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import ROTATE_KNOB_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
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


def test_seed_randomizes_size_color_and_initial_angle() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    observed_sizes: set[str] = set()
    observed_colors: set[tuple[int, int, int]] = set()
    observed_angles: set[float] = set()
    observed_base_yaws: set[float] = set()
    for seed in range(128):
        randomizer.apply(data, seed)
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
    assert min(observed_angles) < -3.0
    assert max(observed_angles) > 3.0
    assert len(observed_base_yaws) > 120
    assert min(observed_base_yaws) < -3.0
    assert max(observed_base_yaws) > 3.0


def test_scene_registers_one_clockwise_quarter_turn_task() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (ROTATE_KNOB_TASK,)
    assert (SCENE, ROTATE_KNOB_TASK) in set(registered_tasks())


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
    assert result.evaluation["subgoals"]["grasped"] is True
    assert result.evaluation["subgoals"]["secure_grip"] is True
    assert (
        result.evaluation["final_conditions"][
            "maximum_finger_asymmetry_mm"
        ]
        <= 0.25
    )
    assert result.evaluation["subgoals"]["rotated_clockwise"] is True
    assert result.evaluation["subgoals"]["released"] is True
    assert result.evaluation["subgoals"]["stable"] is True
    final = result.evaluation["final_conditions"]
    assert 82.0 <= final["clockwise_rotation_deg"] <= 98.0
    assert result.evaluation["collision"] is None
