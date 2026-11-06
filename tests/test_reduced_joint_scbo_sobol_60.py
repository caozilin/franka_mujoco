from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from benchmark_paper_cbo import pack, unpack
from benchmark_reduced_joint_scbo_sobol_60 import SobolJointSearch, sobol_design
from tests.test_scbo_joint_search import row


def history():
    return [dict(row(x, v), index=i, query_index=i) for i, (x, v) in enumerate([(0., .3), (30., .5)])]


def test_sobol_block_is_deterministic_bounded_and_balanced_without_forbidden_axes():
    maximum = [30., 0., 30.] + [0.]*9
    points = np.asarray(sobol_design(maximum, 123))
    np.testing.assert_array_equal(points, sobol_design(maximum, 123))
    assert points.shape == (16, 12)
    assert np.all((points >= 0) & (points <= maximum))
    assert np.all(points[:, [0, 2]] > 0) and np.all(points[:, [0, 2]] < 30)
    for i in [0, 2]:
        np.testing.assert_array_equal(np.sort((points[:, i]/30*16).astype(int)), np.arange(16))
    assert len(set(map(tuple, points))) == 16
    assert not np.array_equal(points, sobol_design(maximum, 124))
    with pytest.raises(ValueError):
        sobol_design([0.]*12, 1)
    with pytest.raises(ValueError):
        sobol_design(maximum, 1, budget=15)


def test_sobol_feedback_does_not_change_sequence_and_resume_is_exact():
    maximum = [30.] + [0.]*11
    a = SobolJointSearch(maximum, 123, history())
    b = SobolJointSearch(maximum, 123, history())
    global_rng = pack(np.random.get_state())
    for i in range(16):
        ca, cb = a.ask(), b.ask()
        assert ca == cb
        a.tell(ca, row(ca[0], .2, .01))
        b.tell(cb, row(cb[0], complete=False))
        assert a.last_timing['fit_seconds'] == 0
        if i == 4:
            a = SobolJointSearch(maximum, 123, history(), state=unpack(pack(deepcopy(a.state))))
    assert pack(np.random.get_state()) == global_rng
    assert len(a.state['observations']) == 18
    assert len(a.state['diagnostics']) == 16
    with pytest.raises(RuntimeError, match='exhausted'):
        a.ask()


def test_changed_history_and_unmatched_pending_feedback_rejected():
    h = history()
    a = SobolJointSearch([30.] + [0.]*11, 123, h)
    caps = a.ask()
    with pytest.raises(RuntimeError, match='Tell required'):
        a.ask()
    with pytest.raises(ValueError, match='coordinates'):
        a.tell(caps, row(caps[0]+.1))
    h[0]['observed_velocity_rad_s'] = .9
    with pytest.raises(ValueError, match='history'):
        SobolJointSearch([30.] + [0.]*11, 123, h, state=a.state)


def test_legacy_registry_indices_are_reindexed_without_changing_physical_feedback():
    from benchmark_reduced_joint_scbo_sobol_60 import make_search
    h = history()
    h[1]['index'] = 9  # Legacy T1 registry order differs from evaluation order.
    canonical = [dict(r, index=i, query_index=i) for i, r in enumerate(h)]
    case = dict(design=dict(maximum_caps_deg=[30.] + [0.]*11), history=canonical,
        method_seeds=dict(scbo=123, sobol=123))
    for method in ('scbo', 'sobol'):
        search = make_search(method, case)
        assert search.state['observations'] == canonical
        assert search.state['observations'][1]['actual_pre_caps_deg'] == h[1]['actual_pre_caps_deg']
        assert search.state['observations'][1]['velocity_rad_s'] == h[1]['velocity_rad_s']


def test_only_existing_public_evaluator_is_used():
    source = Path('benchmark_reduced_joint_scbo_sobol_60.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import audit_search, best_row, evaluate' in source
    assert 'run_counterfactual_trial(' not in source
    assert 'Physics forbidden in annotation' in source


def test_final_audit_rejects_future_model_data_and_wrong_budget(tmp_path):
    from tasktol.data.annotation_io import write_json
    from benchmark_reduced_joint_scbo_sobol_60 import audit_state
    from benchmark_stage_joint_search import sha
    from tests.test_scbo_warm_joint_benchmark import feedback

    rows = []
    for i, x in enumerate([0., 12.]):
        value = dict(feedback(), **row(x, .3, .01))
        path = tmp_path/f'{i}.json'
        write_json(path, dict(row=value))
        rows.append(dict(value, index=i, query_index=i,
            raw_trial_path=str(path), raw_trial_sha256=sha(path)))
    case = dict(history=rows[:1], design=dict(maximum_caps_deg=[30.]+[0.]*11))
    state = dict(observations=rows, diagnostics=[dict(after_queries=1,
        solver_indices=[0], objective_indices=[0], clearance_indices=[0])])
    audit_state(state, case, 'scbo', 1)
    with pytest.raises(ValueError, match='budget'):
        audit_state(state, case, 'scbo', 2)
    changed = deepcopy(state)
    changed['diagnostics'][0]['objective_indices'] = [0, 1]
    with pytest.raises(ValueError, match='future'):
        audit_state(changed, case, 'scbo', 1)
