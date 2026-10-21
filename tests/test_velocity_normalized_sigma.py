from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.control.task_space.conditioning import (
    TASK_VELOCITY_SCALES, velocity_normalized_jacobian,
    velocity_normalized_sigma_min, conditioning_metrics,
)
from tasktol.control.task_space.objective import ObjectiveSettings, TaskObjective, MotionState
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.control.ipopt import IpoptIK
from tasktol.control.ipopt import IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.simulation.robots import PANDA
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import set_home, find_handles, ee_pose
from tasktol.counterfactual.runner import CounterfactualTrialSpec, _TrajectoryRecorder, run_counterfactual_trial
from tasktol.counterfactual.kinematic import TrajectoryKinematicMetrics
from tasktol.benchmark.metrics import EvaluationRecorder, EvaluationSummary, standard_kinematic_metrics, BenchmarkEpisodeResult, aggregate_episode_results


def test_exact_prescribed_two_sided_scaling_without_clipping():
    dx = np.diag([.15]*3 + [np.pi/4]*3)
    dq = np.diag([2.175]*4+[2.61]*3)
    j = np.hstack([np.eye(6), np.array([[.2],[.4],[.1],[.3],[.2],[.6]])])
    explicit = np.linalg.inv(dx) @ j @ dq
    np.testing.assert_allclose(TASK_VELOCITY_SCALES, np.diag(dx), rtol=0, atol=0)
    np.testing.assert_allclose(velocity_normalized_jacobian(j, PANDA.joint_velocity_limits), explicit)
    expected = np.linalg.svd(explicit, compute_uv=False)[-1]
    assert expected > 1  # Dimensionless does not mean bounded by one.
    assert velocity_normalized_sigma_min(j, PANDA.joint_velocity_limits) == pytest.approx(expected)
    assert conditioning_metrics(j, PANDA.joint_velocity_limits).sigma_min_normalized == pytest.approx(expected)


def test_uniform_frame_rotations_and_consistent_length_unit_changes_preserve_sigma():
    rng = np.random.default_rng(4)
    j = rng.normal(size=(6,7))
    r, _ = np.linalg.qr(rng.normal(size=(3,3)))
    rotated = np.vstack([r@j[:3], r.T@j[3:]])
    expected = velocity_normalized_sigma_min(j, PANDA.joint_velocity_limits)
    assert velocity_normalized_sigma_min(rotated, PANDA.joint_velocity_limits) == pytest.approx(expected)
    millimeters = j.copy(); millimeters[:3] *= 1000
    scales = TASK_VELOCITY_SCALES.copy(); scales[:3] *= 1000
    np.testing.assert_allclose(velocity_normalized_jacobian(millimeters, PANDA.joint_velocity_limits, task_velocity_scales=scales), velocity_normalized_jacobian(j, PANDA.joint_velocity_limits))
    assert velocity_normalized_sigma_min(np.zeros((6,7)), PANDA.joint_velocity_limits) == 0


def test_objective_diagnostics_and_manual_geometric_jacobian_agree():
    model=load_scene_model("Blocks","panda"); data=mujoco.MjData(model)
    handles=find_handles(model); set_home(model,data,handles)
    controller=IpoptIK(model,handles)
    q=data.qpos[handles.qpos_ids].copy()+np.linspace(-.002,.002,7)
    state=controller.kinematics.evaluate(q)
    objective=TaskObjective(controller.kinematics,TargetPose(*ee_pose(data,handles)),np.zeros(6,bool),MotionState(q,q,q),ObjectiveSettings.delta_q_squared_sigma_min(),tuple(AxisTask(TaskKind.FREE) for _ in range(6)))
    scratch=mujoco.MjData(model); scratch.qpos[handles.qpos_ids]=q; mujoco.mj_forward(model,scratch)
    jp=np.zeros((3,model.nv)); jr=np.zeros_like(jp)
    mujoco.mj_jacSite(model,scratch,jp,jr,handles.ee_site_id)
    full=np.vstack([jp[:,handles.dof_ids],jr[:,handles.dof_ids]])
    manual=np.linalg.svd(full*np.array([2.175]*4+[2.61]*3)[None,:]/np.array([.15]*3+[np.pi/4]*3)[:,None],compute_uv=False)[-1]
    assert objective.minimum_singular_value(state) == pytest.approx(manual)
    assert conditioning_metrics(state.jacobian,handles.spec.joint_velocity_limits).sigma_min_normalized == pytest.approx(manual)
    with pytest.raises(ValueError, match="retired"):
        replace(objective.settings, sigma_min_length_scale_m=.2)


def test_raw_and_normalized_trajectory_minima_remain_separate_and_missing_stays_missing():
    fk=_TrajectoryRecorder(); recorder=EvaluationRecorder(); recorder.start()
    pose=(np.zeros(3),np.eye(3),np.zeros(3),np.eye(3))
    for raw,norm in ((.1,2),(.2,1)):
        fk.sample(None,np.zeros(3),np.eye(3),np.zeros(7),.05,sigma_min_full=raw,sigma_min_velocity_normalized=norm)
        recorder.sample(*pose,np.zeros(7),.05,.1,commanded=True,sigma_min_full=raw,sigma_min_velocity_normalized=norm)
    assert fk.result().minimum_sigma_min_full == .1
    assert fk.result().minimum_sigma_min_velocity_normalized == 1
    assert recorder.summary.minimum_sigma_min_full == .1
    assert recorder.summary.minimum_sigma_min_velocity_normalized == 1
    assert recorder.summary.sigma_min_normalization == "velocity_capability_v1"
    assert standard_kinematic_metrics(recorder.summary)["sigma_min"] == 1
    assert standard_kinematic_metrics(EvaluationSummary(minimum_sigma_min_full=.1))["sigma_min"] is None
    assert TrajectoryKinematicMetrics.from_mapping({"minimum_sigma_min_full":.1}).minimum_sigma_min_velocity_normalized is None
    episode=BenchmarkEpisodeResult("scene","task",0,True,"success",0,1,2,EvaluationSummary(),optimized_10hz_trajectory=recorder.summary)
    assert aggregate_episode_results([episode]).mean_minimum_sigma_min_velocity_normalized == 1
    recorder.start()
    assert recorder.summary.minimum_sigma_min_velocity_normalized is None


def test_live_optimizer_cost_and_diagnostics_use_the_same_normalized_scalar():
    model=load_scene_model("Blocks","panda"); data=mujoco.MjData(model)
    handles=find_handles(model); set_home(model,data,handles)
    settings=ObjectiveSettings.delta_q_squared_sigma_min(sigma_min_weight=.01)
    controller=IpoptIK(model,handles,IpoptSettings(max_iterations=80,max_cpu_time_s=1.0),settings)
    with patch("mujoco.mj_step",side_effect=AssertionError("physics")):
        q,diagnostics=controller.solve(data,TargetPose(*ee_pose(data,handles)),np.ones(6,bool))
    assert diagnostics.feasible
    state=controller.kinematics.evaluate(q)
    expected=velocity_normalized_sigma_min(state.jacobian,handles.spec.joint_velocity_limits)
    assert diagnostics.task_costs["sigma_min"] == pytest.approx(-.01*expected)
    assert diagnostics.sigma_min == pytest.approx(expected)
    assert diagnostics.sigma_min_normalized == pytest.approx(expected)
    assert diagnostics.sigma_min_raw == pytest.approx(np.linalg.svd(state.jacobian,compute_uv=False)[-1])


def test_fk_backend_records_normalized_minimum_without_physics():
    observed=[]; original=_TrajectoryRecorder.sample
    def sample(self,*args,**kwargs):
        observed.append(kwargs["sigma_min_velocity_normalized"])
        return original(self,*args,**kwargs)
    with patch.object(_TrajectoryRecorder,"sample",sample),patch("mujoco.mj_step",side_effect=AssertionError("physics")):
        result=run_counterfactual_trial(CounterfactualTrialSpec(scene="Geometry Plate - Ball",task="Ball -> plate",execution_mode="kinematic",angle_deg=0,maximum_frames=8))
    assert result.trajectory_kinematics["minimum_sigma_min_velocity_normalized"] == min(observed)
    metadata=result.as_dict()["sigma_min_normalization"]
    assert metadata["task_reference_velocities"] == [.15]*3+[np.pi/4]*3
    assert metadata["joint_velocity_limits_rad_s"] == [2.175]*4+[2.61]*3


@pytest.mark.parametrize("bad",[-1,np.nan,np.inf])
def test_normalized_recorders_reject_invalid_values(bad):
    with pytest.raises(ValueError,match="finite and non-negative"):
        _TrajectoryRecorder().sample(None,np.zeros(3),np.eye(3),np.zeros(7),.05,sigma_min_velocity_normalized=bad)
    recorder=EvaluationRecorder(); recorder.start()
    with pytest.raises(ValueError,match="finite and non-negative"):
        recorder.sample(np.zeros(3),np.eye(3),np.zeros(3),np.eye(3),np.zeros(7),.05,.1,commanded=True,sigma_min_velocity_normalized=bad)
