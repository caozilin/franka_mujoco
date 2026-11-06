from copy import deepcopy
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_dimension_budget import extend_one, query_budget, select_extra, validate_prefix
from benchmark_paper_cbo import pack, unpack
from benchmark_post_then_pre_clearance import search_stage
from benchmark_stage_joint_search import read
from benchmark_stage_tolerance_corners import initial_design
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_post_then_pre_clearance import config, fake_raw


@pytest.mark.parametrize("k,n0,expected", [(0,1,1),(1,2,7),(2,4,16),(3,8,20),(4,10,26),(5,12,32),(6,14,38)])
def test_dimension_scaled_budget(k,n0,expected):
    d=dict(grid_point_count=7**k,effective_dimensions=k,initial_caps_deg=[None]*n0)
    assert query_budget(d)==expected
    if k:
        assert query_budget(d,maximum=16)==min(16,7**k)


def test_budget_cannot_drop_initials_or_exceed_domain():
    d=dict(grid_point_count=18,effective_dimensions=3,initial_caps_deg=[None]*8)
    assert query_budget(d)==18
    with pytest.raises(ValueError):query_budget(d,maximum=7)
    with pytest.raises(ValueError):query_budget(d,per_dimension=0)


def test_prefix_guard_rejects_order_and_normalization_changes():
    prefix=dict(observations=[dict(pre_caps_deg=[0]*6,index=0)],objective_normalization=dict(scale=1))
    state=deepcopy(prefix)
    validate_prefix(state,prefix,[[0]*6])
    state['observations'][0]['index']=1
    with pytest.raises(ValueError,match='prefix'):validate_prefix(state,prefix,[[0]*6])
    state=deepcopy(prefix);state['objective_normalization']['scale']=2
    with pytest.raises(ValueError,match='Normalization'):validate_prefix(state,prefix,[[0]*6])


def test_selection_is_per_semantic_subtask_and_deduplicates_seeds(tmp_path):
    path=tmp_path/'raw.json';write_json(path,dict(rollout={}))
    rows=[dict(task_id='long',seed=s,subtask_index=i,label=str(i),source=str(path),
        status='observed',pre_mask=[1,1,1],post_mask=[1,0,0],
        measured_peak_directional_deg=peaks)
        for s,i,peaks in [(0,0,[5,0,0,0,0,0]),(0,1,[5]*6),(1,1,[10]*6),(2,0,[30,0,30,0,30,0])]]
    with patch('benchmark_dimension_budget.EXTRA_TASKS',('long',)), \
        patch('benchmark_dimension_budget.long_tasks',return_value={'long':(None,None)}):
        chosen=select_extra(dict(instances=rows),set())
        assert [(r['seed'],r['semantic_subtask_index']) for r in chosen]==[(1,1),(0,1)]
        assert [r['historical_design']['effective_dimensions'] for r in chosen]==[6,6]
        assert len(select_extra(dict(instances=rows),{'long/seed_001'},per_task=1))==1


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author source unavailable')
def test_budget_extension_and_resume_match_uninterrupted_author_search(tmp_path):
    source,output=tmp_path/'source',tmp_path/'output'
    name='test/seed_000'
    c=config(source/'cases'/name/'pre','pregrasp')
    d=initial_design([10,10,10,0,0,0],[1,1,0]);d['grid_point_count']=27
    settings=dict(budget=16,master_seed=123,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=fake_raw):
        state=search_stage(c,d,settings,{},arm='b')
    write_json(source/'cases'/name/'search_summary.json',dict(pre_design=d,pre_config=c,
        selected_post_caps_deg=c['fixed_post_caps_deg']))
    from benchmark_stage_joint_search import candidates
    for caps in candidates(d):fake_raw(c,caps)
    manifest=dict(settings=dict(minimum=16,per_dimension=4,maximum=40),protocol_sha256='test',code_sha256={})
    job=(str(output),str(source),name,'b',0,manifest)
    # Real ask/tell, but all outcomes were cached before extension.
    from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch
    ask=ClearanceOnlySearch.ask
    def interrupt(search):
        if len(search.state['observations'])==18:raise InterruptedError('pause')
        return ask(search)
    with patch.object(ClearanceOnlySearch,'ask',interrupt):
        with pytest.raises(InterruptedError):extend_one(job)
    extend_one(job)
    resumed=unpack(read(output/'continuation'/name/'b_000.json')['state'])
    assert len(resumed['observations'])==20
    assert resumed['observations'][:16]==state['observations']
    other=tmp_path/'uninterrupted'
    extend_one((str(other),*job[1:]))
    assert pack(resumed)==read(other/'continuation'/name/'b_000.json')['state']


@pytest.mark.parametrize('known',[True,False])
def test_finalizer_records_only_known_backend_errors_without_infeasible_labels(tmp_path,known):
    from finalize_dimension_budget import finalize
    root=tmp_path/'extra/long/seed_000'
    write_json(tmp_path/'manifest.json',dict(source_cases=[],extra=[dict(case='long/seed_000',semantic_subtask_count=3,
        semantic_subtask_index=1)]))
    write_json(root/'post/trials/baseline_30.json',dict(runtime_error=True,
        error="KeyError: 'sqp_subtask_stage_release_extrema_deg'" if known else 'ValueError: unexpected'))
    with patch('finalize_dimension_budget.parallel') as scheduling,patch('finalize_dimension_budget.analyze',return_value={}):
        if not known:
            with pytest.raises(ValueError):finalize(tmp_path)
            scheduling.assert_not_called()
            return
        finalize(tmp_path)
        summary=read(root/'search_summary.json')
        assert summary['status']=='backend_configuration_error'
        assert 'success' not in summary
        assert read(tmp_path/'recovery.json')['task_failure_labels_assigned'] is False
        assert read(tmp_path/'completion.json')['validated_search_cases']==0
