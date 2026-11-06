from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import pack
from benchmark_stage_joint_search import digest, read, sha
from continue_all_cbo_misses import (
    continue_one, finish_record, first_exact, select_latest, summarize,
)


def save(path, obs, anchor=None):
    config = dict(test=True)
    write_json(path, dict(config=config, config_sha256=digest(config),
        state=pack(dict(observations=obs, objective_normalization=anchor or dict(offset_rad_s=1,scale_rad_s=.1)))))


def obs(values):
    return [dict(index=i, success=v is not None, velocity_rad_s=v, pre_caps_deg=[i,0,0,0,0,0])
            for i, v in enumerate(values)]


def test_first_exact_uses_first_successful_tied_optimum():
    rows = obs([.5,None,.3,.2,.2])
    rows[1]['velocity_rad_s'] = .2
    assert first_exact(rows,.2) == 4
    assert first_exact(rows,.1) is None


def test_select_longest_compatible_checkpoint(tmp_path):
    base, short, long = [tmp_path/f'{n}.json' for n in ('base','short','long')]
    save(base,obs([.5,.4]))
    save(short,obs([.5]))
    save(long,obs([.5,.4,.3]))
    path,state = select_latest(base,[short,long])
    assert path == long
    assert len(state['observations']) == 3


@pytest.mark.parametrize('kind',['observations','normalization'])
def test_divergent_continuation_is_rejected(tmp_path,kind):
    base, other = tmp_path/'base.json',tmp_path/'other.json'
    save(base,obs([.5,.4]))
    save(other,obs([.5,.3]) if kind=='observations' else obs([.5,.4]),
         dict(offset_rad_s=2,scale_rad_s=.1) if kind=='normalization' else None)
    with pytest.raises(ValueError,match='Divergent'):
        select_latest(base,[other])


def test_finish_reports_total_bo_and_added_queries(tmp_path):
    record=dict(optimum=.2, initial_count=2, original_budget=3, starting_queries=4,
                chosen_optimum=None)
    rows=obs([.5,.4,.3,.25,.2])
    result=finish_record(record,rows,tmp_path/'summary.json')
    assert result['first_exact_query'] == 5
    assert result['first_exact_bo_query'] == 3
    assert result['queries_beyond_original_budget'] == 2
    assert result['newly_requested_queries'] == 1
    assert result['chosen_optimum'] == rows[-1]


def record_for(source):
    return dict(case='task/seed_000',arm='a',repeat=0,source=str(source),base_source=str(source),
        source_sha256=sha(source),base_source_sha256=sha(source),optimum=.2,initial_count=2,
        original_budget=2, starting_queries=4, previously_first_exact_query=4,chosen_optimum=None)


def test_previously_hit_runs_are_scored_without_any_new_search(tmp_path):
    source=tmp_path/'source.json'
    save(source,obs([.5,.4,.3,.2]))
    record=record_for(source)
    original=source.read_bytes()
    with patch('continue_all_cbo_misses.first_hit',side_effect=AssertionError('Do not continue')):
        result=continue_one((record,str(tmp_path/'output')))
        assert continue_one((record,str(tmp_path/'output'))) == result
    assert source.read_bytes() == original
    assert result['newly_requested_queries'] == 0


def test_unresolved_run_uses_first_hit_and_keeps_original_checkpoint(tmp_path):
    source=tmp_path/'source.json'
    save(source,obs([.5,.4,.3,.25]))
    record=record_for(source)
    record.update(previously_first_exact_query=None,case_root=str(tmp_path/'case'))
    extended=tmp_path/'extended.json'
    save(extended,obs([.5,.4,.3,.25,.2]))
    original=source.read_bytes()
    with patch('continue_all_cbo_misses.first_hit',return_value=dict(checkpoint=str(extended))) as call:
        result=continue_one((record,str(tmp_path/'output')))
    assert call.call_args.args[:2] == (source,tmp_path/'case')
    assert result['first_exact_query'] == 5
    assert result['newly_requested_queries'] == 1
    assert source.read_bytes() == original
    summary=summarize([result])
    assert summary['all_exact']
    assert summary['new_queries'] == 1
    assert summary['methods']['b']['runs'] == 0
