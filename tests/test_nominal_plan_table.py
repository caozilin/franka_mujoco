from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial, run_counterfactual_trial
from tasktol.simulation.nominal_plan_table import (
    NominalChoiceNotCached, select_nominal_candidate, SCHEMA_VERSION,
    SELECTION_METRIC, ROTATION_SCORE_POLICY, nominal_selection_score,
    rank_nominal_observations, candidate_rotation_summary, selection_identity,
)
from tasktol.tasks.planning.paper_placement import PlaceBlockOnPaper
from tasktol.simulation.robot import ee_pose
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import PlanningInfeasibleError, PreparedTaskPlan

SCENE = "Geometry Region - Lying Cylinder"
TASK = "Place the object on the paper region"


@pytest.fixture(autouse=True)
def serial_candidate_checks(monkeypatch):
    # Mocked backend observations stay in this process; real process parity
    # has a separate integration test.
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")


def spec(seed=25):
    return CounterfactualTrialSpec(scene=SCENE, task=TASK, seed=seed,
        environment_seed=seed, environment_randomization_probability=1,
        execution_mode="kinematic", angle_deg=0, kinematic_record_robot_table_clearance=True,
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1.,0.,0.))


def setup():
    return _setup_trial(replace(spec(), nominal_plan_selection_enabled=False), kinematic_only=True)


def test_prepared_backend_clones_scene_no_replanning_or_physics():
    model,data,handles,plan,_,_=setup()
    saved=data.qpos.copy()
    with patch("tasktol.counterfactual.runner._setup_trial", side_effect=AssertionError("replanned")), \
         patch("tasktol.counterfactual.runner.mujoco.mj_step", side_effect=AssertionError("physics")):
        result=run_counterfactual_trial(replace(spec(),maximum_frames=8),
            prepared_nominal=PreparedNominalTrial(model,data,"panda",plan.frames))
    assert result.success and not result.evaluation['trajectory_complete']
    assert result.evaluation['physics_steps']==0
    np.testing.assert_array_equal(saved,data.qpos)


def test_executor_adopts_prepared_frames_without_replanning_or_perturbing():
    model,data,handles,plan,_,_=setup()
    frames=tuple(plan.frames)
    prepared=PreparedTaskPlan(SCENE,TASK,'panda',data.qpos.copy(),frames,
                             {'subtask/0/grasp/yaw':.01}, {'nominal_plan_table':{'entry_key':'test'}})
    executor=PresetTaskExecutor(model,handles)
    with patch('tasktol.tasks.planning.presets.PlaceBlockOnPaper.plan',side_effect=AssertionError('replanned')), \
         patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('replayed')):
        executor.start(TASK,SCENE,data,*ee_pose(data,handles),episode_seed=25,prepared_plan=prepared)
    assert executor.active and len(executor.frames)==len(frames)
    assert executor.perturbations.samples==prepared.perturbations
    for a,b in zip(executor.frames,frames):
        np.testing.assert_array_equal(a.position,b.position)
        np.testing.assert_array_equal(a.rotation,b.rotation)
    data.qpos[handles.qpos_ids[0]]+=.001
    with pytest.raises(ValueError,match='current scene/state'):
        executor.start(TASK,SCENE,data,*ee_pose(data,handles),episode_seed=25,prepared_plan=prepared)


def test_seed25_ui_and_offline_cache_only_choice_and_regenerate_winner(tmp_path,monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT",str(tmp_path))
    model,data,handles,_,_,_=setup()
    saved=data.qpos.copy()
    executor=PresetTaskExecutor(model,handles)
    # Cold UI initialization with the maintained TWO-weight default must work.
    executor.start(TASK,SCENE,data,*ee_pose(data,handles),episode_seed=25,
        domain_randomization_enabled=True,
        nominal_validation_options=dict(sqp_loss_profile='delta_q_squared_ema_release',
            sqp_loss_weights=(1.,1.),ipopt_max_iterations=20))
    ui_table=executor.last_planning_stats['nominal_plan_table']
    original_frames=tuple(executor.frames)
    assert executor.active and not ui_table['cache_hit']
    np.testing.assert_array_equal(saved,data.qpos)
    result=run_counterfactual_trial(spec())
    assert result.success and result.evaluation['trajectory_complete']
    table=result.domain_randomization['nominal_plan_table']
    assert table['selected_candidate_id']=='grasp1_place0'
    entry=json.loads(open(table['path']).read())
    assert len(entry['observations'])==4
    assert entry['observations'][0]['feasible'] is False
    assert entry['observations'][2]['feasible'] is True
    assert entry['observations'][2]['annotation_5mm_pass']
    assert entry['validation_settings']['sqp_max_time_s']==0
    assert entry['validation_settings']['sqp_loss_profile']=='delta_q_squared_only'
    assert entry['validation_settings']['sqp_loss_weights']==[1.,0.,0.]
    assert entry['validation_settings']['kinematic_sampling_stride']==2
    assert entry['identity']['schema_version']==SCHEMA_VERSION
    assert entry['identity']['selection_metric']==SELECTION_METRIC
    assert entry['identity']['rotation_score_policy']==ROTATION_SCORE_POLICY
    assert entry['identity']['domain_randomization_enabled'] is True
    assert 'initial_state' not in entry['identity']
    assert entry['cache_payload']=='discrete_selection_and_validation_summaries_only'
    assert all('frames' not in c and 'perturbations' not in c for c in entry['candidates'])
    assert all('result' not in o and 'frames' not in o for o in entry['observations'])
    for observation in entry['observations']:
        assert observation['validation_domain'].startswith('sparse_nominal_screening')
    assert ui_table['entry_key']==table['entry_key']
    # This is the actual executor used by the UI, not a separate experiment hook.
    original_plan=PlaceBlockOnPaper.plan
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('cache miss')), \
         patch('tasktol.tasks.planning.presets.PlaceBlockOnPaper.plan',autospec=True,side_effect=original_plan) as planner:
        for profile,weights in (
            ('delta_q_squared_ema_release',(1.,0.)),
            ('delta_q_squared_ema_release',(3.,100.)),
            ('delta_q_squared_only',(1.,0.,0.)),
            ('delta_q_squared_sigma_min_legacy',(1.,5.,10.)),
        ):
            calls=planner.call_count
            executor.start(TASK,SCENE,data,*ee_pose(data,handles),episode_seed=25,
                domain_randomization_enabled=True,
                nominal_validation_options=dict(sqp_loss_profile=profile,
                    sqp_loss_weights=weights,ipopt_max_iterations=20))
            assert executor.last_planning_stats['nominal_plan_table']['entry_key']==table['entry_key']
            assert executor.last_planning_stats['nominal_plan_table']['cache_hit']
            assert planner.call_count==calls+1
            assert planner.call_args.kwargs['candidate_index']==2
    assert executor.last_planning_stats['nominal_plan_table']['entry_key']==table['entry_key']
    assert executor.last_planning_stats['nominal_plan_table']['cache_hit']
    assert len(executor.frames)==len(original_frames)
    for a,b in zip(executor.frames,original_frames):
        np.testing.assert_array_equal(a.position,b.position)
        np.testing.assert_array_equal(a.rotation,b.rotation)
    np.testing.assert_array_equal(saved,data.qpos)
    again=run_counterfactual_trial(spec())
    assert again.domain_randomization==result.domain_randomization
    assert again.trajectory_kinematics==result.trajectory_kinematics


def fake_result(index,success=True):
    # A complete 3mm observation is executable but not a 5mm annotation.
    e=dict(trajectory_complete=True,optimizer_feasible=True,
           robot_table_clearance={'distribution':{'minimum_m':.003}})
    return SimpleNamespace(task_success=success,evaluation=e,termination_reason='ok',
        trajectory_kinematics={'mean_joint_velocity_rad_s':.3-index*.05,
                              'total_joint_travel_rad':3.-index*.5},
        as_dict=lambda:dict(success=success,evaluation=e))


def test_resume_invalidations_and_corruption_without_failure_speed(tmp_path,monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT',str(tmp_path))
    model,data,handles,plan,_,_=setup()
    candidates=[dict(candidate_id=str(i)) for i in range(4)]
    arguments=dict(scene=SCENE,task=TASK,episode_seed=25,candidates=candidates,
                   build_candidate=lambda i:dict(frames=plan.frames,perturbations={}))
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=[fake_result(0),InterruptedError('pause')]):
        with pytest.raises(InterruptedError):select_nominal_candidate(model,data,handles,**arguments)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=[fake_result(1,False),fake_result(2),fake_result(3)]) as backend:
        index,meta=select_nominal_candidate(model,data,handles,**arguments)
        assert backend.call_count==3
        assert index==3
    entry=json.loads(open(meta['path']).read())
    assert meta['selected_candidate_id']=='3'
    assert entry['observations'][1]['velocity_rad_s'] is None
    assert not entry['observations'][3]['annotation_5mm_pass']
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('cache missed')):
        select_nominal_candidate(model,data,handles,**dict(arguments,
            build_candidate=lambda i:pytest.fail('warm lookup generated candidates')))
    # Direct reuse is independent of joint/object/model state and later
    # solver settings. The domain-randomization switch remains separate.
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('replayed')):
        _,other=select_nominal_candidate(model,data,handles,options={'ipopt_max_iterations':21},**arguments)
        assert other['entry_key']==meta['entry_key'] and other['cache_hit']
    data.qpos[handles.qpos_ids[0]]+=.001
    model.body_pos[-1,0]+=.01
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('replayed')):
        _,changed=select_nominal_candidate(model,data,handles,**arguments)
        assert changed['entry_key']==meta['entry_key'] and changed['cache_hit']
        _,dense=select_nominal_candidate(model,data,handles,options={'kinematic_sampling_stride':1},**arguments)
        assert dense['entry_key']==changed['entry_key'] and dense['cache_hit']
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=[fake_result(i) for i in range(4)]) as backend:
        _,randomized=select_nominal_candidate(model,data,handles,domain_randomization_enabled=True,**arguments)
        assert backend.call_count==4 and randomized['entry_key']!=meta['entry_key']
    boundary_options = {
        "workspace_boundary_placements": [
            {"body_names": ["board_eraser"], "endpoint_m": [0.64, 0.1, 0.72]},
        ],
    }
    with pytest.raises(NominalChoiceNotCached):
        select_nominal_candidate(model, data, handles, options=boundary_options, cache_only=True, **arguments)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=[fake_result(i) for i in range(4)]):
        _, boundary = select_nominal_candidate(model, data, handles, options=boundary_options, **arguments)
    assert boundary["entry_key"] != meta["entry_key"]
    _, cached_boundary = select_nominal_candidate(
        model, data, handles, options=boundary_options, cache_only=True, **arguments,
    )
    assert cached_boundary["entry_key"] == boundary["entry_key"]
    entry['selected_index']=0
    from pathlib import Path
    Path(changed['path']).write_text(json.dumps(entry))
    with pytest.raises(ValueError,match='corrupt'):
        select_nominal_candidate(model,data,handles,**arguments)


def test_warm_choice_survives_changed_live_state_and_rebuilds_targets(tmp_path,monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT',str(tmp_path))
    model,data,handles,_,_,_=setup()
    executor=PresetTaskExecutor(model,handles)
    kwargs=dict(episode_seed=25,domain_randomization_enabled=True)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',
               side_effect=[fake_result(i) for i in range(4)]):
        executor.start(TASK,SCENE,data,*ee_pose(data,handles),**kwargs)
    original_frames=tuple(executor.frames)
    key=executor.last_planning_stats['nominal_plan_table']['entry_key']
    body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'paper_decal_cylinder_medium')
    model.body_pos[body,0]+=.02
    data.qpos[handles.qpos_ids[0]]+=.02
    mujoco.mj_forward(model,data)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('replayed')):
        executor.start(TASK,SCENE,data,*ee_pose(data,handles),**kwargs)
    assert executor.last_planning_stats['nominal_plan_table']['entry_key']==key
    assert executor.last_planning_stats['nominal_plan_table']['cache_hit']
    assert any(not np.array_equal(a.position,b.position) for a,b in zip(original_frames,executor.frames))


def test_cache_only_missing_or_partial_never_solves_or_waits_for_lock(tmp_path, monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    model, data, handles, plan, _, _ = setup()
    arguments = dict(scene=SCENE, task=TASK, episode_seed=25,
        candidates=[dict(candidate_id=str(i)) for i in range(4)],
        build_candidate=lambda i: dict(frames=plan.frames, perturbations={}))
    with patch('tasktol.simulation.nominal_plan_table.entry_lock', side_effect=AssertionError('blocked')), \
         patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('solved')):
        with pytest.raises(NominalChoiceNotCached):
            select_nominal_candidate(model, data, handles, cache_only=True, **arguments)
    assert not list(tmp_path.rglob('*.json'))
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',
               side_effect=[fake_result(0), InterruptedError('pause')]):
        with pytest.raises(InterruptedError):
            select_nominal_candidate(model, data, handles, **arguments)
    with patch('tasktol.simulation.nominal_plan_table.entry_lock', side_effect=AssertionError('blocked')):
        with pytest.raises(NominalChoiceNotCached):
            select_nominal_candidate(model, data, handles, cache_only=True, **arguments)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',
               side_effect=[fake_result(1), fake_result(2), fake_result(3)]):
        select_nominal_candidate(model, data, handles, **arguments)
    with patch('tasktol.simulation.nominal_plan_table.entry_lock', side_effect=AssertionError('blocked')), \
         patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('solved')):
        index, metadata = select_nominal_candidate(model, data, handles, cache_only=True, **arguments)
    assert index == 3 and metadata['cache_hit']


def test_all_candidates_failed_choose_rotation_without_tolerance(tmp_path,monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT',str(tmp_path))
    model,data,handles,plan,_,_=setup()
    candidates=[dict(candidate_id=str(i)) for i in range(4)]
    arguments=dict(scene=SCENE,task=TASK,episode_seed=25,candidates=candidates,
                   build_candidate=lambda i:dict(frames=plan.frames,perturbations={}))
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=[fake_result(i,False) for i in range(4)]):
        index, metadata = select_nominal_candidate(model,data,handles,**arguments)
    entry=json.loads(open(metadata['path']).read())
    assert index == 0 and metadata['selection_reason'] == 'minimum_reference_rotation'
    assert not metadata['selected_nominal_feasible']
    assert entry['complete'] and entry['selected_candidate_id'] == '0'
    assert entry['validation_phase'] == 'strict'
    assert len(entry['observations']) == 4
    assert all(o['validation_tolerance_deg'] == 0 for o in entry['observations'])
    assert all(o['velocity_rad_s'] is None for o in entry['observations'])
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial',side_effect=AssertionError('rerun')):
        warm_index, warm = select_nominal_candidate(model,data,handles,**arguments)
    assert warm_index == index and warm['cache_hit']


def test_selection_uses_absolute_travel_not_mean_velocity(tmp_path, monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    model, data, handles, plan, _, _ = setup()
    slow = fake_result(0)
    slow.trajectory_kinematics.update(mean_joint_velocity_rad_s=.1, total_joint_travel_rad=2.)
    direct = fake_result(1)
    direct.trajectory_kinematics.update(mean_joint_velocity_rad_s=.2, total_joint_travel_rad=1.)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=[slow, direct]):
        index, metadata = select_nominal_candidate(model, data, handles, scene=SCENE, task=TASK,
            episode_seed=25, candidates=[dict(candidate_id='slow'), dict(candidate_id='direct')],
            build_candidate=lambda i: dict(frames=plan.frames, perturbations={}))
    assert index == 1 and metadata['selected_total_joint_travel_rad'] == 1.
    assert metadata['selection_metric'] == SELECTION_METRIC


def observation(travel, angle, feasible=True):
    return dict(feasible=feasible, total_joint_travel_rad=travel, total_rotation_deg=angle)


def test_exec_yaw_tail_prefers_enough_turn_among_feasible_release_orientations():
    short = dict(observation(1.0, 10.0), placement_rotation_deg=5.0)
    long = dict(observation(2.0, 175.0), placement_rotation_deg=170.0)
    infeasible = dict(observation(None, None, False), placement_rotation_deg=175.0)
    assert rank_nominal_observations([short, long, infeasible]) == 0
    assert rank_nominal_observations([short, long, infeasible], minimum_placement_turn_deg=33.0) == 1
    assert rank_nominal_observations([short, infeasible], minimum_placement_turn_deg=33.0) == 0


def test_rotation_penalty_rejects_large_rotation_for_small_gain_but_keeps_good_tradeoff():
    # seed63: >150deg extra for ~3.37% less travel should lose.
    assert rank_nominal_observations([
        observation(6.54042384956212, 13.095078111618385 + 22.146999714899533),
        observation(6.320175370180552, 166.9049218883816 + 22.146999714899533),
    ]) == 0
    # seed93 is the weakest protected tradeoff: still comfortably retained.
    small = observation(4.861180885048175, 86.0016642910839 + 57.319591666699104)
    good = observation(4.799018363417241, 93.99833570891607 + 57.319591666699104)
    assert rank_nominal_observations([small, good]) == 1
    raw_gain = np.log(small['total_joint_travel_rad'] / good['total_joint_travel_rad'])
    assert nominal_selection_score(small) - nominal_selection_score(good) == pytest.approx(raw_gain / 2)
    heavier = dict(ROTATION_SCORE_POLICY, weight=1.5 * ROTATION_SCORE_POLICY['weight'])
    assert rank_nominal_observations([small, good], heavier) == 1


def test_rotation_score_is_scale_invariant_and_excludes_failures():
    rows = [observation(2., 10.), observation(1., 100.), observation(None, None, False)]
    selected = rank_nominal_observations(rows)
    scaled = [dict(o, total_joint_travel_rad=o['total_joint_travel_rad'] * 7)
              if o['feasible'] else o for o in rows]
    assert rank_nominal_observations(scaled) == selected
    assert nominal_selection_score(rows[2]) == float('inf')
    assert rank_nominal_observations([rows[2]]) is None
    assert rank_nominal_observations([observation(1., 10.), observation(1., 10.)]) == 0
    assert np.isfinite(nominal_selection_score(observation(0., 0.)))
    for invalid in (dict(ROTATION_SCORE_POLICY, weight=-1), dict(ROTATION_SCORE_POLICY, power=.5),
                    dict(ROTATION_SCORE_POLICY, scale_deg=0)):
        with pytest.raises(ValueError): nominal_selection_score(rows[0], invalid)


def test_rotation_summary_and_policy_identity():
    _, data, handles, plan, _, _ = setup()
    angles = candidate_rotation_summary(plan.frames, ee_pose(data, handles)[1])
    assert angles['total_rotation_deg'] == pytest.approx(angles['grasp_rotation_deg'] + angles['placement_rotation_deg'])
    assert 0 <= angles['grasp_rotation_deg'] <= 180
    assert 0 <= angles['placement_rotation_deg'] <= 180
    with pytest.raises(ValueError, match='one pick/place'):
        candidate_rotation_summary((), ee_pose(data, handles)[1])
    identity = selection_identity(scene=SCENE, task=TASK, robot_uid='panda', episode_seed=63,
        candidates=[dict(candidate_id='a')], domain_randomization_enabled=True)
    assert identity['rotation_score_policy'] == ROTATION_SCORE_POLICY
