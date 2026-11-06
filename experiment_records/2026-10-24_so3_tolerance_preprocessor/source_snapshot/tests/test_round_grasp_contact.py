"""Regression coverage for round-object finger contact constraints."""

from __future__ import annotations

import mujoco
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import (
    configure_gripper,
    find_handles,
)
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import (
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
)
from tasktol.tasks.catalog import (
    CYLINDER_TO_PLATE_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
)


@pytest.mark.parametrize("robot_uid", ("ur5e", "xarm7"))
def test_round_objects_enable_torsional_and_rolling_constraints(
    robot_uid: str,
) -> None:
    model = load_scene_model(
        GEOMETRY_REGION_CYLINDER_LYING_SCENE, robot_uid,
    )
    handles = find_handles(model, get_robot_spec(robot_uid))
    configure_gripper(model, handles, 1.0, 80.0, 1.0)
    cylinder_condims = []
    finger_condims = []
    for geom_id in range(model.ngeom):
        body_name = (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                int(model.geom_bodyid[geom_id]),
            )
            or ""
        ).lower()
        if "finger" in body_name or "pad" in body_name:
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
                finger_condims.append(int(model.geom_condim[geom_id]))
        if body_name.startswith("paper_object_cylinder_"):
            cylinder_condims.append(int(model.geom_condim[geom_id]))
    assert finger_condims
    assert cylinder_condims
    assert set(finger_condims) == {3}
    assert set(cylinder_condims) == {6}
    assert model.npair == 12
    assert set(map(int, model.pair_dim)) == {6}


def test_xarm7_lying_cylinder_does_not_roll_in_grasp() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="xarm7",
        seed=2093391576,
        angle_deg=0,
        maximum_frames=1500,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["placed"] is True
    assert result.evaluation["collision"] is None


def test_ur5e_upright_cylinder_clears_upper_finger_link() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
        task=CYLINDER_TO_PLATE_TASK,
        robot_uid="ur5e",
        seed=-1,
        angle_deg=0,
        maximum_frames=600,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["collision"] is None
    assert result.evaluation["subgoals"]["placed"] is True


def test_ur5e_upright_box_is_not_affected_by_round_contact_pairs() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="ur5e",
        seed=4052869132,
        angle_deg=0,
        maximum_frames=800,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["collision"] is None
    assert result.evaluation["subgoals"]["placed"] is True


def test_xarm7_narrow_upright_box_is_centered_on_region() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="xarm7",
        seed=758522052,
        angle_deg=0,
        maximum_frames=800,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["collision"] is None
    assert result.evaluation["subgoals"]["placed"] is True


def test_ur5e_upright_cylinder_region_uses_shallow_grasp() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
        task=PLACE_OBJECT_ON_PAPER_TASK,
        robot_uid="ur5e",
        seed=2903598844,
        angle_deg=0,
        maximum_frames=800,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["collision"] is None
    assert result.evaluation["subgoals"]["placed"] is True
