from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from benchmark_paper_cbo import pack, unpack
from benchmark_three_model_uncensored import (
    FullTableSuccessSearch,FullTableThreeModelSearch,full_table_failure,
)
from benchmark_three_model_cbo import solver_outcome
from prepare_spearmint_reference import DEFAULT_CACHE


def row(minimum=.006,velocity=.3,complete=True):
    good=complete and minimum>=.005
    return dict(success=good,velocity_rad_s=velocity if good else None,
        trajectory_complete=complete,clearance_pass=(minimum>=.005) if complete else None,
        other_pass=True if complete else None,observed_velocity_rad_s=velocity if complete else None,
        minimum_clearance_m=minimum if complete else None,completion_provenance='explicit_executor_state',
        solver_pass=complete,solver_provenance='complete' if complete else 'optimizer_failure',
        censored_clearance_upper_bound_m=None)


def feed(search,index,value):
    search.pending=(index,dict(acquisition=None,probability_feasible=None))
    search.tell_outcome(index,value)


@pytest.mark.parametrize('minimum',[-.02,0.,.003])
def test_complete_table_violations_including_contact_are_objective_data(minimum):
    value=row(minimum,velocity=.25)
    assert full_table_failure(value)
    assert not full_table_failure(row(minimum,complete=False))
    raw=dict(rollout=dict(execution_mode='kinematic',physics_steps=0,
        counterfactual_result=dict(evaluation=dict(optimizer_feasible=True,trajectory_complete=True,
            hard_failure_reasons=['robot_table_collision']))))
    assert solver_outcome(value,raw)['solver_pass'] is True
    for cls in (FullTableSuccessSearch,FullTableThreeModelSearch):
        s=cls([[i] for i in range(6)],7,retain=True)
        for i in range(4):
            feed(s,i,row(.006 if i==0 else minimum,velocity=.2+i*.02))
        assert len(s.selected_objective_rows(s.state['observations']))==4
        assert sum(o['success'] for o in s.state['observations'])==1
        assert s.state['objective_normalization']['feasible_anchor_indices']==[0]


def test_full_observation_policy_is_checkpointed_and_incompatible_with_old_data():
    s=FullTableThreeModelSearch([[i] for i in range(6)],7,retain=True)
    feed(s,0,row())
    state=unpack(pack(s.state))
    state['table_observation_policy']['retain']=False
    with pytest.raises(ValueError,match='observation policy'):
        FullTableThreeModelSearch([[i] for i in range(6)],7,retain=True,state=state)
    state=unpack(pack(s.state))
    del state['table_observation_policy']
    with pytest.raises(ValueError,match='censored'):
        FullTableThreeModelSearch([[i] for i in range(6)],7,retain=True,state=state)


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Pinned author unavailable')
def test_full_penetrating_trajectories_are_used_by_all_three_models_and_resume_exactly():
    caps=[list(c) for c in product(range(3),range(3))]
    kwargs=dict(retain=True,burnin=2,mcmc_iters=2,initial_caps=[caps[0],caps[-1]])
    def run(search,n):
        while len(search.state['observations'])<n:
            i=search.ask()
            feed(search,i,row(-.005 if i%3==0 else .006+i*.0001,velocity=.1+i*.01))
        return search
    whole=run(FullTableThreeModelSearch(caps,9,**kwargs),7)
    part=run(FullTableThreeModelSearch(caps,9,**kwargs),4)
    resumed=run(FullTableThreeModelSearch(caps,9,state=unpack(pack(part.state)),**kwargs),7)
    assert pack(whole.state)==pack(resumed.state)
    d=whole.state['diagnostics'][0]
    assert len(d['solver_indices'])==len(d['clearance_indices'])==len(d['objective_indices'])==2
    assert len(d['added_clearance_indices'])==1
    assert d['contact_unknown_indices']==[]


def test_truncated_contacts_are_not_accepted_as_full_observations():
    s=FullTableThreeModelSearch([[i] for i in range(6)],1)
    value=row(complete=False)
    value['solver_pass']=None
    with pytest.raises(ValueError,match='contact-truncated'):
        feed(s,0,value)


def test_annotation_adapter_keeps_solver_success_separate_from_backend_contact_failure():
    from unittest.mock import patch
    from benchmark_custom_layout_pre_grid import _run_kinematic_condition
    from tasktol.counterfactual.runner import CounterfactualTrialResult
    cfg=dict(case=dict(runtime_scene='scene',runtime_task='task',robot='panda',seed=0),
        snapshot=None,ipopt_max_iterations=20,kinematic_continue_after_table_contact=True,
        record_robot_table_clearance=True)
    def backend(spec):
        assert spec.kinematic_continue_after_table_contact
        evaluation=dict(backend='kinematic_collision_checked',physics_steps=0,trajectory_complete=True,
            kinematic_feasible_without_table=True,executed_frames=10,optimizer_feasible=True,
            sqp_subtask_stage_release_extrema_deg=[{stage:dict(negative=[0]*3,positive=[0]*3)
                for stage in ('pregrasp','postgrasp')}],
            sqp_subtask_stage_release_sample_counts=[dict(pregrasp=5,postgrasp=5)],
            declared_subtask_stage_rotation_masks=[[[0]*3]*2])
        return CounterfactualTrialResult(spec=spec,success=False,task_success=False,target_reached=False,
            termination_reason='robot_table_collision',target_rotation_error_deg=0,
            nominal_target_rotation_vector_base_rad=(0,0,0),counterfactual_target_rotation_vector_base_rad=(0,0,0),
            tolerance_frame_rotation_vector_base_rad=(0,0,0),evaluation=evaluation,
            trajectory_kinematics=dict(mean_joint_velocity_rad_s=.3,mean_joint_acceleration_rad_s2=.4,
                                      mean_manipulability=.5))
    with patch('benchmark_custom_layout_pre_grid.run_counterfactual_trial',side_effect=backend):
        result=_run_kinematic_condition(cfg,[0]*6,[0]*6)
    assert result['task_success'] is True  # Non-table solve acceptance, not final task success.
    assert result['backend_task_success'] is False
    assert result['counterfactual_result']['task_success'] is False


def test_atomic_json_writer_preserves_numpy_counts_and_existing_format(tmp_path):
    import json
    from tasktol.data.annotation_io import write_json
    path=tmp_path/'counts.json'
    value=dict(count=np.int64(14),velocity=np.float64(.25),complete=np.bool_(True))
    write_json(path,value)
    assert json.loads(path.read_text())==dict(count=14,velocity=.25,complete=True)
    previous=path.read_bytes()
    with pytest.raises(TypeError,match='not JSON serializable'):
        write_json(path,dict(value=object()))
    assert path.read_bytes()==previous
    assert not (tmp_path/'counts.json.tmp').exists()
