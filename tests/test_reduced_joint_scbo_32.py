from copy import deepcopy
from pathlib import Path

import pytest

from benchmark_paper_cbo import pack, unpack
from benchmark_reduced_joint_scbo_32 import validate_prefix
from scbo_joint_search import SCBOJointSearch
from tests.test_scbo_joint_search import row


def test_prefix_guard_checks_observations_diagnostics_timings_and_configuration():
    state = dict(observations=[dict(x=1)], diagnostics=[dict(after_queries=1)],
        configuration=dict(seed=123), initial_queries=1)
    original = dict(state=pack(state), query_timings=[dict(query=2, feedback_seconds=1.)])
    current = deepcopy(original)
    validate_prefix(current, original)
    for field in ('observations', 'diagnostics', 'configuration', 'initial_queries'):
        other = deepcopy(state)
        if field == 'initial_queries':
            other[field] = 2
        elif field == 'configuration':
            other[field]['seed'] = 456
        else:
            other[field][0]['changed'] = True
        with pytest.raises(ValueError, match='prefix'):
            validate_prefix(dict(current, state=pack(other)), original)
    with pytest.raises(ValueError, match='prefix'):
        validate_prefix(dict(current, query_timings=[dict(query=2, feedback_seconds=0.)]), original)


def test_uninterrupted32_and_exact16_continuation_match():
    history = [row(0., .3), row(30., .5)]
    def make(state=None):
        return SCBOJointSearch([30.]+[0.]*11, 101, history, state=state, gp_maxiter=5)
    def feed(search, target):
        while len(search.state['diagnostics']) < target:
            caps = search.ask()
            search.tell(caps, row(caps[0], .2+(caps[0]-9.)**2/1000.))
        return search
    whole = feed(make(), 32)
    part = feed(make(), 16)
    resumed = feed(make(unpack(pack(part.state))), 32)
    assert pack(whole.state) == pack(resumed.state)


def test_no_new_execution_backend_or_rollout_loop():
    code = Path('benchmark_reduced_joint_scbo_32.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import best_row, evaluate' in code
    assert 'run_counterfactual_trial(' not in code
    assert 'Physics forbidden in annotation' in code
