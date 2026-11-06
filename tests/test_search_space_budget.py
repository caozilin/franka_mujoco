from copy import deepcopy

import pytest

from benchmark_search_space_budget import (
    assign_split, choose_budget, optimum_and_initial, reached, score_prefix,
    size_bin, summarize,
)


def point(caps, velocity, success=True):
    return dict(pre_caps_deg=caps, success=success, velocity_rad_s=velocity if success else None)


def test_initial_exclusion_is_per_metric_and_uses_feasible_values_only():
    rows=[point([0],None,False),point([1],1.0005),point([2],1.)]
    optimum, initial=optimum_and_initial(rows,[[0],[1]])
    assert optimum==1. and initial==1.0005
    assert not reached(initial,optimum,0)
    assert reached(initial,optimum,.001)
    assert optimum_and_initial(rows,[[0]])==(1.,None)
    assert optimum_and_initial([point([0],None,False)],[[0]])==(None,None)


def test_budget_scores_are_prefixes_and_failed_speed_cannot_be_incumbent():
    rows=[point([0],None,False),point([1],1.1),point([2],1.)]
    rows[0]['observed_velocity_rad_s']=.5
    assert score_prefix(rows,1.,1)['best_velocity'] is None
    assert score_prefix(rows,1.,2)['hits']['exact'] is False
    assert score_prefix(rows,1.,100)['hits']['exact'] is True
    assert score_prefix(rows,1.,100)['queries']==3


@pytest.mark.parametrize('n,bucket',[(1,'N<=16'),(16,'N<=16'),(17,'17<=N<=64'),
    (64,'17<=N<=64'),(65,'65<=N<=256'),(256,'65<=N<=256'),(257,'N>256')])
def test_size_bin_boundaries(n,bucket):
    assert size_bin(n)==bucket


def test_split_is_deterministic_and_keeps_case_repeats_together():
    cases=[dict(case=f'task/{i}',size_bin='17<=N<=64') for i in range(9)]
    another=list(reversed(deepcopy(cases)))
    assign_split(cases);assign_split(another)
    assert {c['case']:c['split'] for c in cases}=={c['case']:c['split'] for c in another}
    assert sum(c['split']=='validation' for c in cases)==3


def test_near_denominator_excludes_initial_near_cases_and_budget_choice_uses_only_rates():
    cases=[dict(case='easy',split='calibration',size_bin='N<=16',initial_velocity=1.0005,optimum=1.),
        dict(case='hard',split='calibration',size_bin='N<=16',initial_velocity=1.2,optimum=1.)]
    runs=[dict(case=c['case'],arm='t1',scores={'16':score_prefix([point([0],1.)],1.,16)}) for c in cases]
    near=summarize(runs,cases,'calibration','N<=16','t1',16,'near_0.1pct')
    exact=summarize(runs,cases,'calibration','N<=16','t1',16,'exact')
    assert near['instances']==near['runs']==near['hits']==1
    assert exact['instances']==exact['runs']==exact['hits']==2
    assert choose_budget([(16,.9),(24,.95),(32,1.)])==24
    assert choose_budget([(16,None),(24,.94)]) is None


def test_actual_search_resume_matches_uninterrupted_and_does_not_stop_at_oracle(tmp_path, monkeypatch):
    from tasktol.data.annotation_io import write_json
    from benchmark_paper_cbo import unpack, pack
    from benchmark_search_space_budget import search_one
    from benchmark_stage_joint_search import read
    from benchmark_three_model_uncensored import FullTableThreeModelSearch
    from prepare_spearmint_reference import DEFAULT_CACHE
    from tests.test_three_model_uncensored import row
    if not (DEFAULT_CACHE/'provenance.json').exists():
        pytest.skip('Pinned author unavailable')
    caps=[[i,j] for i in range(3) for j in range(3)]
    values=[dict(row(velocity=.1+i*.01),pre_caps_deg=c,post_caps_deg=[0]*6,
        reason='kinematic_success',raw_trial_path='test',raw_trial_sha256='test') for i,c in enumerate(caps)]
    case=dict(case='task/seed_000',seeds=[9],prior_checkpoints={},initial_caps_deg=[caps[0],caps[-1]],initial_count=2)
    manifest=dict(settings=dict(cache=str(DEFAULT_CACHE),burnin=2,mcmc_iters=2,budget=40),code_sha256={})
    for directory in ('resumed','whole'):
        write_json(tmp_path/directory/'reference/task/seed_000/grid_points.json',dict(points=values))
    ask=FullTableThreeModelSearch.ask
    def interrupted(search):
        if len(search.state['observations'])==5:
            raise InterruptedError('pause')
        return ask(search)
    with monkeypatch.context() as ctx:
        ctx.setattr(FullTableThreeModelSearch,'ask',interrupted)
        with pytest.raises(InterruptedError):
            search_one((str(tmp_path/'resumed'),case,'t1',0,manifest))
    search_one((str(tmp_path/'resumed'),case,'t1',0,manifest))
    search_one((str(tmp_path/'whole'),case,'t1',0,manifest))
    def state(directory):
        return unpack(read(tmp_path/directory/'search/task/seed_000/t1_000.json')['state'])
    assert pack(state('whole'))==pack(state('resumed'))
    # True optimum was the very first initial point, but fixed-budget search
    # still visits all nine points. Oracle scores cannot control sampling.
    assert len(state('whole')['observations'])==9
