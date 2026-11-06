from copy import deepcopy
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import SpearmintGridSearch, pack
from benchmark_post_then_pre_clearance import (
    TASK_IDS, additional_seeds, best_observation, cohort, observe, run_case, search_stage, trial_file,
)
from benchmark_stage_tolerance_corners import initial_design, stage_config
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.simulation.layouts import CUSTOM_LAYOUT_ROOT


def test_additional_cohort_has_sixty_new_deterministic_cases():
    rows=[]
    for seed in range(30):
        rows.append(dict(seed=seed,selection_category="historical_full30_failed" if seed<15 else
            "historical_velocity_worse",relative_change_vs_strict=seed/100))
    history=dict(cohort={t:deepcopy(rows) for t in TASK_IDS})
    excluded={f"{t}/seed_000" for t in TASK_IDS}
    selected=additional_seeds(history,excluded)
    assert len(selected)==60
    assert not set(selected)&excluded
    assert list(selected)==list(additional_seeds(history,excluded))
    for t in TASK_IDS:
        chosen=[r for name,r in selected.items() if name.startswith(t+"/")]
        assert sum(r['selection_category']=='historical_full30_failed' for r in chosen)==8
        assert sum(r['selection_category']=='historical_velocity_worse' for r in chosen)==7


def test_real_cohort_includes_all_custom_and_old_small():
    cases=cohort(CUSTOM_LAYOUT_ROOT)
    assert len(cases)==75
    assert len({c['case'] for c in cases})==75
    assert sum(c['is_custom'] for c in cases)==12
    assert sum(c['in_previous_small'] for c in cases)==6
    assert sum(c['additional_history'] is not None for c in cases)==60


def test_post_selected_only_from_feasible_queries():
    rows=[dict(index=0,success=False,velocity_rad_s=None,observed_velocity_rad_s=.1),
        dict(index=4,success=True,velocity_rad_s=.3),
        dict(index=2,success=True,velocity_rad_s=.3)]
    assert best_observation(rows)['index']==2
    assert best_observation(rows[:1]) is None


@pytest.mark.parametrize('feasible_post',[True,False])
def test_orchestration_runs_post_first_then_freezes_it_for_all_pre_arms(tmp_path,feasible_post):
    post=config(tmp_path/'post','postgrasp')
    case=dict(case='test/seed_000',post_config=post,base=dict(case={},case_id='test/seed_000',
        pre_mask=[1,0,0],post_mask=[1,0,0]))
    design=initial_design([10,5,0,0,0,0],[1,0,0]);design['grid_point_count']=6
    calls=[]
    def search(c,d,settings,code,*,arm='post',repeat=0):
        calls.append((c['search_stage'],arm,repeat,c['fixed_post_caps_deg']))
        if arm=='post':
            write_json(tmp_path/'post/search/post_000.json',{})
            return dict(observations=[dict(index=0,success=feasible_post,
                velocity_rad_s=.3 if feasible_post else None,post_caps_deg=[10,5,0,0,0,0])])
        assert c['fixed_post_caps_deg']==[10,5,0,0,0,0]
        return {}
    with patch('benchmark_post_then_pre_clearance.probe_design',return_value=design), \
         patch('benchmark_post_then_pre_clearance.search_stage',side_effect=search):
        result=run_case((case,dict(budget=16,replicates=3),{}))
    assert calls[0][0:2]==('postgrasp','post')
    assert len(calls)==(7 if feasible_post else 1)
    if feasible_post:
        assert [(c[1],c[2]) for c in calls[1:]]==[(a,r) for r in range(3) for a in ('a','b')]
        assert result['status']=='searches_complete'
    else:
        assert result['status'].startswith('no_feasible_post')


def config(tmp_path, stage):
    base=dict(case={},case_id="test/seed_000",pre_mask=[1,0,0],post_mask=[1,0,0])
    c=stage_config(base,stage,tmp_path,
        fixed_post=[10,5,0,0,0,0] if stage=='pregrasp' else None)
    c['config_sha256']='test'
    return c


def fake_raw(c,caps,**kwargs):
    pre=caps if c['search_stage']=='pregrasp' else c['fixed_pre_caps_deg']
    post=c['fixed_post_caps_deg'] if c['search_stage']=='pregrasp' else caps
    success=sum(caps)<=15
    velocity=.2+sum((v-5)**2 for v in caps[:2])/1000
    minimum=.008 if success else .003
    row=dict(config_sha256=c['config_sha256'],point_key=trial_file(c,caps).stem,
        pre_caps_deg=pre,post_caps_deg=post,success=success,task_success=True,
        reason='kinematic_success' if success else 'robot_table_clearance',
        trajectory_complete=True,velocity_rad_s=velocity if success else None,
        runtime_error=False,constraint_only_clearance_recording=True,annotation_clearance_pass=success,
        rollout=dict(execution_mode='kinematic',physics_steps=0,optimizer_rejected_frames=0,
            release_statistics={stage:dict(samples=5, peak_directional_deg=[v/2 for v in box])
                                for stage,box in (('pregrasp',pre),('postgrasp',post))},
            frames=10,executor_finished=True,task_success=True,
            trajectory_metric_domains={'optimized_10hz':{'samples':10}},
            standard_metrics={'velocity_rad_s':velocity},
            robot_table_clearance={'distribution':{'minimum_m':minimum}}))
    write_json(trial_file(c,caps),row)
    return row


def test_observation_keeps_selected_post_and_unsafe_full_speed(tmp_path):
    c=config(tmp_path,'pregrasp')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw) as backend:
        row=observe(c,[10,10,0,0,0,0])
    assert backend.call_count==1
    assert row['post_caps_deg']==[10,5,0,0,0,0]
    assert row['velocity_rad_s'] is None
    assert row['observed_velocity_rad_s'] is not None
    assert row['trajectory_complete'] and not row['success']
    with patch('benchmark_post_then_pre_clearance.run_trial',return_value=dict(runtime_error=True,error='bad')):
        with pytest.raises(RuntimeError):observe(c,[0]*6)


def test_post_observation_validates_nonzero_fixed_pre(tmp_path):
    c=config(tmp_path,'postgrasp')
    c['fixed_pre_caps_deg']=[5,0,0,0,0,0]
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw):
        row=observe(c,[10,0,0,0,0,0])
    assert row['pre_caps_deg']==[5,0,0,0,0,0]
    assert row['post_caps_deg']==[10,0,0,0,0,0]


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author implementation unavailable')
def test_paired_search_does_not_query_future_points_and_resume_is_identical(tmp_path):
    settings=dict(budget=8,master_seed=123,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    design=initial_design([10,10,0,0,0,0],[1,0,0])
    design['grid_point_count']=9
    full=config(tmp_path/'full','pregrasp')
    partial=config(tmp_path/'partial','pregrasp')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw) as backend:
        state=search_stage(full,design,settings,{},arm='b')
        assert backend.call_count==8
        ask=SpearmintGridSearch.ask
        def interrupt(search):
            if len(search.state['observations'])==5:raise InterruptedError('test pause')
            return ask(search)
        with patch.object(SpearmintGridSearch,'ask',interrupt):
            with pytest.raises(InterruptedError):search_stage(partial,design,settings,{},arm='b')
        resumed=search_stage(partial,design,settings,{},arm='b')
    # Trial path differs across independent temp directories; model state does not.
    for st in (state,resumed):
        for o in st['observations']:o.pop('raw_trial_path')
    assert pack(state)==pack(resumed)
    assert any(d['added_clearance_indices'] for d in state['diagnostics'])
    assert all(o['post_caps_deg']==[10,5,0,0,0,0] for o in state['observations'])
    assert len({o['index'] for o in state['observations']})==8
    with pytest.raises(ValueError):search_stage(full,design,settings,{},arm='post')


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author implementation unavailable')
def test_post_uses_ordinary_bayesian_search_and_zero_pre(tmp_path):
    c=config(tmp_path,'postgrasp')
    design=initial_design([10,10,0,0,0,0],[1,0,0]);design['grid_point_count']=9
    settings=dict(budget=6,master_seed=123,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw), \
         patch('benchmark_post_then_pre_clearance.ClearanceOnlySearch',side_effect=AssertionError('improved POST')):
        state=search_stage(c,design,settings,{})
    assert all(o['pre_caps_deg']==[0]*6 for o in state['observations'])
    assert 'model_rng' not in state
    assert 'diagnostics' not in state
