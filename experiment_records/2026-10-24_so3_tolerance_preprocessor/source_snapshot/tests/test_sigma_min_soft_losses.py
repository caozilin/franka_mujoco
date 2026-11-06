from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.control.task_space.singularity import SIGMA_MIN_PENALTY_PROFILES, sigma_min_loss_and_derivative
from tasktol.control.task_space.objective import ObjectiveSettings, TaskObjective, MotionState
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.control.block_sqp.objective import BlockObjective
from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.counterfactual.runner import CounterfactualTrialSpec, _setup_trial, run_counterfactual_trial
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import set_home, find_handles, ee_pose


@pytest.mark.parametrize("s", [0,.1,.2,.5,.8,.9,1,2])
def test_squared_hinge_exact_value_and_scalar_derivative(s):
    value, derivative = sigma_min_loss_and_derivative(s,kind="squared_hinge")
    assert value == pytest.approx(max(0,1-s)**2)
    assert derivative == pytest.approx(-2*(1-s) if s<1 else 0)


@pytest.mark.parametrize("s", [.1,.2,.5,.8,.9,1,2])
def test_regularized_reciprocal_tends_to_user_formula_and_preserves_threshold(s):
    value, derivative = sigma_min_loss_and_derivative(s,kind="reciprocal_squared_hinge",reciprocal_epsilon=1e-12)
    assert value == pytest.approx((1/s-1)**2 if s<1 else 0,rel=1e-9)
    assert derivative == pytest.approx(-2*(1-s)/s**3 if s<1 else 0,rel=1e-9)


@pytest.mark.parametrize("kind", ["squared_hinge","reciprocal_squared_hinge"])
def test_scalar_derivative_for_general_threshold_and_nonzero_regularization(kind):
    sw, eps = 2.3,.02
    for s in (.01,.2,1.1,sw-.001,sw+.001):
        value,gradient=sigma_min_loss_and_derivative(s,kind=kind,warning_threshold=sw,reciprocal_epsilon=eps)
        h=1e-7
        numeric=(sigma_min_loss_and_derivative(s+h,kind=kind,warning_threshold=sw,reciprocal_epsilon=eps)[0]-sigma_min_loss_and_derivative(s-h,kind=kind,warning_threshold=sw,reciprocal_epsilon=eps)[0])/(2*h)
        assert gradient == pytest.approx(numeric,rel=2e-6,abs=1e-8)
        assert value>=0
    assert sigma_min_loss_and_derivative(sw,kind=kind,warning_threshold=sw) == (0,0)
    value,derivative=sigma_min_loss_and_derivative(0,kind=kind,warning_threshold=sw,reciprocal_epsilon=eps)
    assert np.isfinite(value) and np.isfinite(derivative) and derivative<0


@pytest.mark.parametrize("kind", ["squared_hinge","reciprocal_squared_hinge"])
def test_shared_single_and_block_cost_gradients_and_inactive_region(kind):
    model=load_scene_model("Blocks","panda"); data=mujoco.MjData(model)
    handles=find_handles(model); set_home(model,data,handles)
    kin=IpoptIK(model,handles).kinematics
    q0=data.qpos[handles.qpos_ids].copy()
    q=q0+np.linspace(-.003,.003,7)
    target=TargetPose(*ee_pose(data,handles))
    tasks=tuple(AxisTask(TaskKind.FREE) for _ in range(6))
    settings=ObjectiveSettings.delta_q_squared_sigma_min_penalty(kind=kind,warning_threshold=3,sigma_min_weight=.07,reciprocal_epsilon=.03)
    objective=TaskObjective(kin,target,np.zeros(6,bool),MotionState(q0,q0,q0),settings,tasks)
    cost,parts=objective.evaluate(q,include_breakdown=True)
    sigma=objective.minimum_singular_value(kin.evaluate(q))
    loss=sigma_min_loss_and_derivative(sigma,kind=kind,warning_threshold=3,reciprocal_epsilon=.03)[0]
    assert parts["sigma_min"] == pytest.approx(.07*loss)
    assert cost == pytest.approx((q-q0)@(q-q0)+.07*loss)
    assert objective.penalty_breakdown(parts)["Manipulability"] == pytest.approx(.07*loss)
    h=1e-7; basis=np.eye(7)*h
    numeric=np.array([(objective.evaluate(q+d)-objective.evaluate(q-d))/(2*h) for d in basis])
    np.testing.assert_allclose(objective.gradient(q,h,handles.joint_lower,handles.joint_upper),numeric,atol=2e-7,rtol=1e-5)
    inactive=TaskObjective(kin,target,np.zeros(6,bool),MotionState(q0,q0,q0),replace(settings,squared_delta_q_weight=0,sigma_min_warning_threshold=.1),tasks)
    with patch.object(kin,"evaluate",wraps=kin.evaluate) as evaluate:
        np.testing.assert_array_equal(inactive.gradient(q,h,handles.joint_lower,handles.joint_upper),np.zeros(7))
        assert evaluate.call_count == 1  # No singular-value FD probes above sw.
    block=BlockObjective(kin,(target,target),(tasks,tasks),(None,None),q0,q0,q0,settings,handles.joint_lower,handles.joint_upper,h,0)
    flat=np.vstack([q,q+np.linspace(.001,-.001,7)]).ravel()
    numeric=np.array([(block.evaluate(flat+d)-block.evaluate(flat-d))/(2*h) for d in np.eye(14)*h])
    np.testing.assert_allclose(block.gradient(flat),numeric,atol=2e-7,rtol=1e-5)


@pytest.mark.parametrize("profile,kind", SIGMA_MIN_PENALTY_PROFILES.items())
def test_profile_switch_and_zero_weight_preserve_configuration(profile,kind):
    model=load_scene_model("Blocks","panda"); handles=find_handles(model)
    settings=ObjectiveSettings.delta_q_squared_sigma_min_penalty(kind=kind,warning_threshold=.7,sigma_min_weight=0,reciprocal_epsilon=.02)
    controller=IpoptIK(model,handles,objective_settings=settings)
    assert controller.loss_profile == profile
    controller.set_loss_profile(profile,np.array([1,.3,1]),sigma_min_warning_threshold=.9,sigma_min_reciprocal_epsilon=.04)
    assert controller.objective_settings.sigma_min_loss_kind == kind
    assert controller.objective_settings.sigma_min_weight == .3
    assert controller.objective_settings.sigma_min_warning_threshold == .9
    assert controller.objective_settings.sigma_min_reciprocal_epsilon == .04
    controller.set_loss_profile(profile,np.array([1,.2,1]))
    assert controller.objective_settings.sigma_min_warning_threshold == .9
    assert controller.objective_settings.sigma_min_reciprocal_epsilon == .04


@pytest.mark.parametrize("profile,kind", SIGMA_MIN_PENALTY_PROFILES.items())
def test_formal_backend_routes_params_without_physics(profile,kind):
    from tasktol.counterfactual import runner
    original=runner.IpoptIK
    seen=[]
    def controller(*args,**kwargs):
        seen.append(args[3]); return original(*args,**kwargs)
    spec=CounterfactualTrialSpec(scene="Geometry Plate - Ball",task="Ball -> plate",execution_mode="kinematic",angle_deg=0,maximum_frames=6,nominal_plan_selection_enabled=False,sqp_loss_profile=profile,sqp_loss_weights=(1,.02,1),sqp_sigma_min_warning_threshold=3,sqp_sigma_min_reciprocal_epsilon=.03)
    with patch.object(runner,"IpoptIK",side_effect=controller),patch("mujoco.mj_step",side_effect=AssertionError("physics")):
        result=run_counterfactual_trial(spec)
    assert result.evaluation["executed_frames"]==6
    assert seen[-1].sigma_min_loss_kind==kind
    assert seen[-1].sigma_min_warning_threshold==3
    assert seen[-1].sigma_min_reciprocal_epsilon==.03
    assert seen[-1].sigma_min_weight==.02
    assert result.as_dict()["spec"]["sqp_sigma_min_warning_threshold"]==3
    # Inspect the physical branch's constructor without running physics.
    setup=_setup_trial(replace(spec,sqp_loss_profile="delta_q_squared_only"),kinematic_only=True)
    captured=[]
    def capture(*args,**kwargs):
        captured.append(args[3])
        assert args[3].sigma_min_loss_kind==kind
        assert args[3].sigma_min_warning_threshold==3
        assert args[3].sigma_min_reciprocal_epsilon==.03
        raise RuntimeError("test_stop_before_physics")
    with patch.object(runner,"_setup_trial",return_value=setup),patch.object(runner,"IpoptIK",side_effect=capture),patch("mujoco.mj_step",side_effect=AssertionError("physics")):
        stopped=run_counterfactual_trial(replace(spec,execution_mode="simulation"))
    assert len(captured)==1
    assert stopped.evaluation["error"] == "test_stop_before_physics"


@pytest.mark.parametrize("field,value",[("sigma_min_warning_threshold",0),("sigma_min_warning_threshold",np.nan),("sigma_min_reciprocal_epsilon",0),("sigma_min_reciprocal_epsilon",-1),("sigma_min_loss_kind","unknown")])
def test_invalid_loss_settings_are_rejected(field,value):
    with pytest.raises(ValueError):
        replace(ObjectiveSettings(),**{field:value})


def test_threshold_overrides_are_not_silently_ignored_by_other_profiles():
    model=load_scene_model("Blocks","panda")
    controller=IpoptIK(model,find_handles(model))
    with pytest.raises(ValueError,match="require an A/B"):
        controller.set_loss_profile("delta_q_squared_only",sigma_min_warning_threshold=.5)
