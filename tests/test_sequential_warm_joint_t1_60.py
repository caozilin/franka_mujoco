from copy import deepcopy

import numpy as np
import pytest

from benchmark_paper_cbo import pack, unpack
from benchmark_sequential_warm_joint_t1_60 import append_feedback, merge_history
from continuous_history_t1_search import HistoryInitializedJointT1Search
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search, ContinuousT1Search
from tests.test_three_model_cbo import outcome


def physical(pre, post, *, kind='good', speed=.2, name='raw'):
    return dict(outcome(kind, velocity=speed), actual_pre_caps_deg=pre,
        actual_post_caps_deg=post, raw_trial_path=name, raw_trial_sha256=name,
        pre_caps_deg=pre, reason=kind)


def test_merge_deduplicates_physical_pairs_not_legacy_six_dimensional_fields():
    zero = [0.] * 6
    post = [12.345, 0., 0., 0., 0., 0.]
    a = physical(zero, zero)
    b = physical(zero, post, kind='clearance', name='clearance')
    duplicate = dict(b, pre_caps_deg=post)
    c = physical([5., 0., 0., 0., 0., 0.], post, kind='solver', name='solver')
    rows = merge_history([('post', [a, b]), ('pre', [duplicate, c])], [30.]*12)
    assert len(rows) == 3
    assert rows[1]['pre_caps_deg'] == zero + post
    assert len(rows[1]['history_origins']) == 2
    assert rows[1]['observed_velocity_rad_s'] == .2 and not rows[1]['success']
    assert rows[2]['solver_pass'] is False
    assert rows[2]['observed_velocity_rad_s'] is None
    assert rows[2]['minimum_clearance_m'] is None
    bad = dict(duplicate, observed_velocity_rad_s=.9)
    with pytest.raises(ValueError, match='conflicting'):
        merge_history([('post', [b]), ('pre', [bad])], [30.]*12)
    with pytest.raises(ValueError, match='outside'):
        merge_history([('post', [b])], [0.]*12)


def make(initial, maximum, state=None):
    return HistoryInitializedJointT1Search(maximum, 123, initial_caps=initial, state=state,
        burnin=2, mcmc_iters=2, sobol_points=16, restarts=1, optimizer_maxiter=10)


def test_historical_initialization_does_not_fabricate_a_joint_maximum_or_shrink_domain():
    maximum = [30.] + [0.] * 5 + [30.] + [0.] * 5
    initial = [[0.]*12, [0.]*6 + [30.] + [0.]*5, [10.] + [0.]*5 + [12.] + [0.]*5]
    s = make(initial, maximum)
    assert s.initial_points == 3 and len(s.caps) == 3
    assert not any(np.array_equal(p, maximum) for p in s.caps)
    np.testing.assert_allclose(s.x[s.order[2]], [1/3, .4])
    assert s.maximum.tolist() == maximum
    assert HistoryInitializedJointT1Search.ask is ContinuousT1Search.ask
    assert HistoryInitializedJointT1Search.fit_acquisition is ContinuousT1Search.fit_acquisition
    with pytest.raises(ValueError, match='unique historical'):
        make(initial + [initial[0]], maximum)


def test_import_keeps_all_failure_information_and_preserves_incumbent():
    initial = [[0.]*12, [5.] + [0.]*11, [10.] + [0.]*11]
    s = make(initial, [30.] + [0.]*11)
    for point, row in zip(initial, [outcome(velocity=.3), outcome('clearance', velocity=.1), outcome('solver')]):
        assert s.ask() == point
        append_feedback(s, point, row, 'imported_sequential_history')
    assert len(s.state['observations']) == 3
    assert s.state['observations'][1]['observed_velocity_rad_s'] == .1
    assert s.state['observations'][2]['solver_pass'] is False
    assert s.state['objective_normalization']['offset_rad_s'] == .3
    assert len(s.state['diagnostics']) == 0  # Import is not a hidden adaptive query.


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(), reason='Author unavailable')
def test_history_adapter_predictions_equal_original_t1_for_same_observations():
    maximum = [30.] + [0.]*5 + [30.] + [0.]*5
    initial = [[0.]*12, maximum, [30.] + [0.]*11, [0.]*6 + [30.] + [0.]*5]
    history = make(initial, maximum)
    original = ContinuousPrePostT1Search(maximum, 123, initial_caps=initial,
        burnin=2, mcmc_iters=2, sobol_points=16, restarts=1, optimizer_maxiter=10)
    for s in (history, original):
        for _ in initial:
            caps = s.ask()
            row = outcome(velocity=.2 + (caps[0]+caps[6])/1000, minimum=.01)
            append_feedback(s, caps, row, 'imported_sequential_history')
    a, _ = history.fit_acquisition()
    b, _ = original.fit_acquisition()
    np.testing.assert_allclose(a([[.3, .4], [.7, .8]]), b([[.3, .4], [.7, .8]]), rtol=1e-12)
    for key in ('constraint_hypers', 'clearance_hypers', 'objective_hypers', 'model_rng'):
        assert pack(history.state[key]) == pack(original.state[key])


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(), reason='Author unavailable')
def test_warm_joint_sampling_is_identical_after_resume():
    maximum = [30.] + [0.]*5 + [30.] + [0.]*5
    initial = [[0.]*12, [0.]*6 + [30.] + [0.]*5, [30.] + [0.]*5 + [12.] + [0.]*5]
    def feed(s, count):
        while len(s.state['observations']) < count:
            caps = s.ask()
            speed = .2 + ((caps[0]-10)**2 + (caps[6]-20)**2)/10000
            row = outcome(velocity=speed, minimum=.01)
            append_feedback(s, caps, row, 'imported_sequential_history' if
                            len(s.state['observations']) < len(initial) else 'additional_joint_query')
        return s
    outside = pack(np.random.get_state())
    whole = feed(make(initial, maximum), len(initial)+2)
    partial = feed(make(initial, maximum), len(initial)+1)
    resumed = feed(make(initial, maximum, unpack(pack(deepcopy(partial.state)))), len(initial)+2)
    assert pack(whole.state) == pack(resumed.state)
    assert pack(np.random.get_state()) == outside
