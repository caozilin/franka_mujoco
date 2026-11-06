from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_post_then_pre_clearance import observe, search_stage
from benchmark_stage_joint_search import candidates, read
from benchmark_stage_tolerance_corners import initial_design
from inspect_cbo_trace32 import continue_trace
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_post_then_pre_clearance import config, fake_raw


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author source unavailable')
def test_trace32_preserves_source_and_uses_truth_only_after_search(tmp_path):
    root=tmp_path/'case'
    c=config(root/'pre','pregrasp')
    d=initial_design([10,10,10,0,0,0],[1,1,0]);d['grid_point_count']=27
    settings=dict(budget=16,master_seed=123,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw):
        state=search_stage(c,d,settings,{},arm='a')
        rows=[observe(c,caps) for caps in candidates(d)]
    write_json(root/'search_summary.json',dict(pre_design=d,pre_config=c,selected_post_caps_deg=c['fixed_post_caps_deg']))
    ref=root/'pre/grid_points.json'
    write_json(ref,dict(points=rows))
    cp=root/'pre/search/a_000.json'
    original=cp.read_bytes()
    output=tmp_path/'trace'
    def watched_read(path):
        if path==ref:
            assert len(read(output/'search.json')['state']['observations'])==27
        return read(path)
    with patch('inspect_cbo_trace32.read',side_effect=watched_read):
        result=continue_trace(cp,root,output)
    assert cp.read_bytes()==original
    assert result['observations'][:16]==state['observations']
    assert result['new_backend_calls']==0
    assert result['scores']['27']['queries']==27
    assert result['scores']['27']['exact']
    assert len((output/'report_zh.md').read_text().split('| BO |'))==20
    assert continue_trace(cp,root,output)['observations']==result['observations']
    # Resume the inspector's own nested original_config checkpoint.
    part=tmp_path/'through20'
    continue_trace(cp,root,part,budget=20)
    resumed=tmp_path/'resumed22'
    resumed_result=continue_trace(part/'search.json',root,resumed,budget=22)
    fresh=tmp_path/'fresh22'
    fresh_result=continue_trace(cp,root,fresh,budget=22)
    assert resumed_result['observations']==fresh_result['observations']
    assert read(resumed/'search.json')['state']==read(fresh/'search.json')['state']
    assert (resumed/'report_zh.md').read_text().startswith('# PRE 22查询逐点记录')


def test_first_hit_diagnostic_queries_one_step_at_a_time_and_stops(tmp_path):
    from benchmark_paper_cbo import pack
    from continue_cbo_until_hit import first_hit
    source=tmp_path/'source.json'
    prior=[dict(index=0,success=True,velocity_rad_s=.4),dict(index=1,success=True,velocity_rad_s=.3)]
    anchor=dict(offset_rad_s=.35,scale_rad_s=.05)
    write_json(source,dict(state=pack(dict(observations=prior,objective_normalization=anchor))))
    root=tmp_path/'case'
    write_json(root/'search_summary.json',dict(pre_design=dict(grid_point_count=5)))
    calls=[]
    def next_query(checkpoint,case_root,output,*,budget):
        calls.append((checkpoint,budget))
        rows=prior+[dict(index=i-1,pre_caps_deg=[i,0,0,0,0,0],success=True,velocity_rad_s=.2 if i==4 else .25) for i in range(3,budget+1)]
        return dict(observations=rows,normalization=anchor,case='test',search_seed=123,arm='a',repeat=0,
            optimum=.2,scores={str(budget):dict(exact=budget==4)})
    with patch('continue_cbo_until_hit.continue_trace',side_effect=next_query):
        result=first_hit(source,root,tmp_path/'output')
    assert [n for _,n in calls]==[3,4]
    assert calls[1][0]==tmp_path/'output/through_003/search.json'
    assert result['first_exact_query']==4
    assert result['additional_queries']==2
    assert result['maximum_distinct_queries']==5
