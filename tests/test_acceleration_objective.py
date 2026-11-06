from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.control.block_sqp.objective import BlockObjective
from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.control.task_space.objective import MotionState, ObjectiveSettings, TaskObjective
from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home


@pytest.mark.parametrize("weight", [0, 0.1, 1, 10, 100])
def test_second_difference_cost_and_single_and_block_gradients(weight):
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    q0 = data.qpos[handles.qpos_ids].copy()
    previous = q0 - np.linspace(-0.01, 0.01, len(q0))
    blocks = q0 + np.array([np.linspace(0.001, 0.014, len(q0)), np.linspace(-0.002, 0.021, len(q0))])
    target = TargetPose(*ee_pose(data, handles))
    tasks = tuple(AxisTask(TaskKind.FREE) for _ in range(6))
    settings = replace(ObjectiveSettings.delta_q_squared_only(), squared_acceleration_weight=weight)
    kinematics = IpoptIK(model, handles).kinematics
    single = TaskObjective(kinematics, target, np.zeros(6, bool), MotionState(q0, previous, previous), settings, tasks)
    a = blocks[0] - 2 * q0 + previous
    dq = blocks[0] - q0
    assert single.evaluate(blocks[0]) == pytest.approx(dq @ dq + weight * (a @ a))
    np.testing.assert_allclose(single.gradient(blocks[0], 1e-7, handles.joint_lower, handles.joint_upper), 2*dq + 2*weight*a, atol=1e-12)
    block = BlockObjective(kinematics, (target, target), (tasks, tasks), (None, None), q0, previous, previous, settings, handles.joint_lower, handles.joint_upper, 1e-7, 0)
    increments = np.diff(np.vstack([q0, blocks]), axis=0)
    accelerations = np.diff(np.vstack([previous, q0, blocks]), n=2, axis=0)
    assert block.evaluate(blocks.ravel()) == pytest.approx(np.sum(increments**2) + weight*np.sum(accelerations**2))
    flat = blocks.ravel()
    numerical = []
    for i in range(flat.size):
        delta = np.zeros_like(flat)
        delta[i] = 1e-7
        numerical.append((block.evaluate(flat+delta)-block.evaluate(flat-delta))/2e-7)
    np.testing.assert_allclose(block.gradient(flat), numerical, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_acceleration_weight_validation(value):
    with pytest.raises(ValueError, match="squared_acceleration_weight"):
        ObjectiveSettings(squared_acceleration_weight=value)
    with pytest.raises(ValueError, match="sqp_squared_acceleration_weight"):
        run_counterfactual_trial(CounterfactualTrialSpec(sqp_squared_acceleration_weight=value))


def test_robot_only_uses_shared_backend_without_physics_or_table_rejection():
    spec = CounterfactualTrialSpec(scene="Geometry Plate - Upright Box", task="Blue block -> plate", execution_mode="kinematic", angle_deg=0, maximum_frames=8, kinematic_check_table_collisions=False, sqp_squared_acceleration_weight=10)
    from tasktol.counterfactual import runner
    original = runner.IpoptIK
    settings_seen = []
    def controller(*args, **kwargs):
        settings_seen.append(args[3])
        return original(*args, **kwargs)
    collision_check = runner._kinematic_collision_failure
    with patch.object(runner.mujoco, "mj_step", side_effect=AssertionError("physics")), patch.object(runner, "_kinematic_collision_failure", wraps=collision_check) as checker, patch.object(runner, "IpoptIK", side_effect=controller):
        result = run_counterfactual_trial(spec)
    assert checker.call_count == 8
    assert all(call.kwargs == {"check_table_collisions": False} for call in checker.call_args_list)
    assert settings_seen[-1].squared_acceleration_weight == 10
    assert settings_seen[-1].squared_delta_q_weight == 1
    assert settings_seen[-1].ema_release_loss_weight == 10
    assert result.evaluation["backend"] == "kinematic_collision_checked"
    assert result.evaluation["physics_steps"] == 0
    assert result.evaluation["executed_frames"] == 8
    assert result.evaluation["collision_scope"] == ["robot_self"]


def test_optimizer_only_rejects_physics_mode():
    with pytest.raises(ValueError, match="kinematic execution"):
        run_counterfactual_trial(CounterfactualTrialSpec(kinematic_check_table_collisions=False))


def test_table_disabled_still_rejects_self_contact():
    from types import SimpleNamespace
    from tasktol.counterfactual.runner import _kinematic_collision_failure
    # Table contact occurs FIRST, followed by a prohibited robot pair.
    model = SimpleNamespace(geom_bodyid=np.array([1, 2, 3, 4]))
    data = SimpleNamespace(ncon=2, contact=[SimpleNamespace(dist=-0.001, geom1=0, geom2=1), SimpleNamespace(dist=-0.002, geom1=2, geom2=3)])
    with patch("tasktol.counterfactual.runner.mujoco.mj_id2name", return_value="geom"):
        collision = _kinematic_collision_failure(model, data, {1, 3, 4}, {2}, set(), check_table_collisions=False)
        assert collision["category"] == "robot_self_collision"
        assert collision["contact_index"] == 1
        data.ncon = 1
        assert _kinematic_collision_failure(model, data, {1, 3, 4}, {2}, set(), check_table_collisions=False) is None


def test_robot_only_self_contact_terminates_with_failure_details():
    spec = CounterfactualTrialSpec(scene="Geometry Plate - Upright Box", task="Blue block -> plate", execution_mode="kinematic", angle_deg=0, maximum_frames=8, kinematic_check_table_collisions=False)
    event = {"category": "robot_self_collision", "geom_a": "link_a", "geom_b": "link_b"}
    with patch("tasktol.counterfactual.runner._kinematic_collision_failure", return_value=event), patch("mujoco.mj_step", side_effect=AssertionError("physics")):
        result = run_counterfactual_trial(spec)
    assert result.hard_failure_reasons == ("robot_self_collision",)
    assert not result.evaluation["trajectory_complete"]
    assert result.evaluation["hard_failure_details"][0]["geom_a"] == "link_a"
