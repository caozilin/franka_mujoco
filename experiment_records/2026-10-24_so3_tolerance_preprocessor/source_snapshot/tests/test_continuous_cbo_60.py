from copy import deepcopy
from unittest.mock import patch

import pytest

from benchmark_continuous_cbo_60 import run_case,comparison
from benchmark_continuous_t1_60 import run_case as run_t1
from benchmark_cohort_pre_cbo_ablation import run_arm
from benchmark_stage_joint_search import read
from continuous_t1_search import CONTINUOUS_CACHE
from tests.test_cohort_pre_cbo_ablation import inputs,backend


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(),reason='Author unavailable')
def test_ordinary_paired_extra16_audit_resume_and_boundary_statistics(tmp_path):
    source,design,old=inputs(tmp_path/'old')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=backend):
        discrete=run_arm(source,design,old,'t1')
    trace=read(discrete['search_path']);config=deepcopy(source['config'])
    config['root']=str(tmp_path/'t1/continuous')
    case=dict(case=source['case'],task_id='test',seed=0,group='hard',selection_stratum='test',
        config=config,design=design,source_discrete_result=discrete,
        initial_observations=trace['state']['observations'][:discrete['initial_queries']],
        search_seed=trace['config']['search_seed'],source_query_timings=trace['query_timings'][:discrete['initial_queries']])
    settings=dict(old['settings'],cache=str(CONTINUOUS_CACHE.resolve()),sobol_points=32,
                  restarts=2,optimizer_maxiter=20,duplicate_tolerance=1e-8)
    manifest=dict(settings=settings,backend_code_sha256='backend',code_sha256={})
    with patch('benchmark_continuous_t1_60.code_fingerprint',return_value='backend'), \
         patch('benchmark_continuous_t1_60.run_trial',side_effect=backend):
        reference=run_t1((case,manifest))
    ordinary=deepcopy(case);ordinary['config']['root']=str(tmp_path/'ordinary/ordinary')
    ordinary['t1_reference']=reference
    with patch('benchmark_continuous_cbo_60.code_fingerprint',return_value='backend'), \
         patch('benchmark_continuous_t1_60.run_trial',side_effect=backend) as execute:
        result=run_case((ordinary,manifest));calls=execute.call_count
        repeated=run_case((ordinary,manifest))
        assert calls==execute.call_count==16
    assert result['audited'] and result['adaptive_queries']==16
    assert result['search_sha256']==repeated['search_sha256']
    curves=comparison(ordinary,result)['curves']
    assert curves[0]['t1_improvement_pct']==0
    assert curves[0]['ordinary_clearance_mm']==curves[0]['t1_clearance_mm']
    state=read(result['search_path'])['state']
    assert state.get('clearance_hypers') is None
    for d in state['diagnostics']:
        assert not d['clearance_indices'] and not d['added_clearance_indices']
