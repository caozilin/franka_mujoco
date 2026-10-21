from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest

from benchmark_continuous_t1_60 import (
    HARD,SOFT,compare,point_config,run_case,select_cases,
)
from benchmark_cohort_pre_cbo_ablation import run_arm
from benchmark_stage_joint_search import read,sha
from tests.test_cohort_pre_cbo_ablation import backend,inputs
from prepare_spearmint_reference import DEFAULT_CACHE
from continuous_t1_search import CONTINUOUS_CACHE
from continuous_tolerance_design import continuous_initial_design,match_initial_observations


def test_selection_is_task_balanced_domain_stratified_and_order_independent():
    cases,designs = [],{}
    for task in range(10):
        for seed in range(30):
            name = f'task_{task}/seed_{seed}'
            cases.append(dict(case=name,task_id=f'task_{task}',seed=seed,group=HARD if seed<25 else SOFT))
            designs[name] = dict(grid_point_count=seed+1,effective_dimensions=seed%3+1)
    chosen = select_cases(cases,designs)
    assert chosen==select_cases(list(reversed(cases)),designs)
    assert len(chosen)==60
    assert set(Counter(r['task_id'] for r in chosen).values())=={6}
    for task in range(10):
        rows = [r for r in chosen if r['task_id']==f'task_{task}']
        assert sum(r['group']==HARD for r in rows)==5
        for band in range(5):
            assert band*5<=rows[band]['seed']<(band+1)*5


def test_continuous_cache_directories_do_not_collide_at_six_digit_precision(tmp_path):
    base = dict(root=str(tmp_path),config_sha256='base')
    first = [12.3456781,0,0,0,0,0]
    second = [12.3456782,0,0,0,0,0]
    assert f'{first[0]:g}'==f'{second[0]:g}'
    a,b = point_config(base,first),point_config(base,second)
    assert a['root']!=b['root'] and a['config_sha256']!=b['config_sha256']
    assert point_config(base,[-0.,0,0,0,0,0])==point_config(base,[0]*6)
    with pytest.raises(ValueError,match='Invalid continuous'):
        point_config(base,[float('nan')]*6)


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_end_to_end_extra16_common_initials_no_future_leakage_and_resume(tmp_path):
    source,design,old_manifest = inputs(tmp_path/'old')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=backend):
        old_result = run_arm(source,design,old_manifest,'t1')
    saved = read(old_result['search_path'])
    c = deepcopy(source['config'])
    c['root'] = str(tmp_path/'new/continuous')
    case = dict(case=source['case'],task_id='test',seed=0,group=HARD,
        selection_stratum='test',config=c,design=design,source_discrete_result=old_result,
        initial_observations=saved['state']['observations'][:old_result['initial_queries']],
        search_seed=saved['config']['search_seed'],
        source_query_timings=saved['query_timings'][:old_result['initial_queries']])
    settings = dict(old_manifest['settings'],cache=str(CONTINUOUS_CACHE.resolve()),sobol_points=32,restarts=2,optimizer_maxiter=20,duplicate_tolerance=1e-8)
    manifest = dict(settings=settings,backend_code_sha256='backend',code_sha256={})
    with patch('benchmark_continuous_t1_60.code_fingerprint',return_value='backend'), \
         patch('benchmark_continuous_t1_60.run_trial',side_effect=backend) as evaluate:
        result = run_case((case,manifest))
        calls = evaluate.call_count
        repeated = run_case((case,manifest))
        assert evaluate.call_count==calls==16
    assert result['audited'] and result['adaptive_queries']==16
    assert result['search_sha256']==repeated['search_sha256']
    state = read(result['search_path'])['state']
    assert state['observations'][0]['raw_trial_sha256']==case['initial_observations'][0]['raw_trial_sha256']
    comparison = compare(case,result)
    assert comparison['curves'][0]['improvement_pct']==0
    assert comparison['curves'][-1]['continuous_queries']==len(case['initial_observations'])+16
    assert comparison['curves'][-1]['continuous_velocity_rad_s']==result['velocity_rad_s']


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_unrounded_changed_initials_are_evaluated_and_freeze_new_normalization(tmp_path):
    source,old_design,old_manifest=inputs(tmp_path/'old')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=backend):
        old_result=run_arm(source,old_design,old_manifest,'t1')
    saved=read(old_result['search_path'])
    design=continuous_initial_design([27.4,26.5,0,0,0,0],[1,0,0])
    initial,timings=match_initial_observations(design,
        saved['state']['observations'][:old_result['initial_queries']],
        saved['query_timings'][:old_result['initial_queries']])
    config=deepcopy(source['config']);config['root']=str(tmp_path/'new/continuous')
    case=dict(case=source['case'],task_id='test',seed=0,group=HARD,selection_stratum='test',
        config=config,design=design,source_discrete_result=old_result,
        initial_observations=initial,source_query_timings=timings,search_seed=saved['config']['search_seed'])
    settings=dict(old_manifest['settings'],cache=str(CONTINUOUS_CACHE.resolve()),
                  sobol_points=32,restarts=2,optimizer_maxiter=20,duplicate_tolerance=1e-8)
    manifest=dict(settings=settings,backend_code_sha256='backend',code_sha256={})
    with patch('benchmark_continuous_t1_60.code_fingerprint',return_value='backend'), \
         patch('benchmark_continuous_t1_60.run_trial',side_effect=backend) as evaluate:
        result=run_case((case,manifest))
    assert evaluate.call_count==19  # 3 changed initial corners + extra16.
    state=read(result['search_path'])['state']
    assert state['observations'][1]['pre_caps_deg']==[27.4,26.5,0,0,0,0]
    assert state['observations'][1]['raw_trial_sha256']!=saved['state']['observations'][1]['raw_trial_sha256']
