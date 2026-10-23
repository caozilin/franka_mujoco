from pathlib import Path

import numpy as np
import pytest

import benchmark_dsp_random_60 as experiment


def test_uniform_is_deterministic_continuous_full_domain_and_not_sobol():
    maximum = [30., 0., 30., 0., 0., 0., 0., 0., 0., 0., 30., 0.]
    a = [experiment.uniform_point(maximum, 123, i) for i in range(100)]
    assert a == [experiment.uniform_point(maximum, 123, i) for i in range(100)]
    assert a[0] != experiment.uniform_point(maximum, 124, 0)
    values = np.array(a)
    assert np.all(values[:, [1, 3, 4, 5, 6, 7, 8, 9, 11]] == 0)
    assert np.all((values >= 0) & (values <= 30))
    assert np.all(values[:, [0, 2, 10]].min(0) < 3)
    assert np.all(values[:, [0, 2, 10]].max(0) > 27)
    assert all(not float(x).is_integer() for x in values[:, 0])


def test_deadline_excludes_crossing_evaluation_and_uses_chronological_prefix():
    times = [dict(query_seconds=v) for v in (2., 3., 7., 1.)]
    assert experiment.time_prefix(times, 5.) == (2, 5.)
    assert experiment.time_prefix(times, 4.9) == (1, 2.)
    assert experiment.time_prefix(times, 0.) == (0, 0.)
    assert experiment.time_prefix(times, 12.5) == (3, 12.)
    with pytest.raises(ValueError, match='positive'):
        experiment.time_prefix([dict(query_seconds=0.)], 10.)


def test_four_metrics_use_same_speed_selected_point_and_correct_directions(monkeypatch):
    a = dict(velocity_rad_s=.2, acceleration_rad_s2=.3, mY=.5, sigma_min=1.2)
    b = dict(velocity_rad_s=.25, acceleration_rad_s2=.25, mY=.4, sigma_min=1.5)
    result = experiment.summarize_pair(dict(metrics=a), dict(metrics=b))
    assert result == pytest.approx(dict(velocity_rad_s=20., acceleration_rad_s2=-20., mY=25., sigma_min=-20.))
    assert experiment.summarize_pair(dict(metrics=None), dict(metrics=b)) is None


def test_no_private_backend_or_physics_loop_and_cold_dsp_policy():
    text = Path('benchmark_dsp_random_60.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import best_row, evaluate' in text
    assert 'run_counterfactual_trial(' not in text
    assert 'Physics forbidden in annotation' in text
    assert "state=saved['dsp_state'] if saved else None, profile='dsp'" in text
    assert 'kinematic_continue_after_table_contact=True' in text


def test_summary_counts_equal_budget_and_time_separately():
    dsp = dict(best={}, metrics=dict(velocity_rad_s=.2, acceleration_rad_s2=.3, mY=.4, sigma_min=1.),
        total_queries=42, total_seconds=60.)
    random = dict(best={}, metrics=dict(velocity_rad_s=.25, acceleration_rad_s2=.3, mY=.4, sigma_min=1.),
        total_queries=42, total_seconds=40.)
    pair = dict(dsp=dsp, random=random, dsp_improvement_pct=experiment.summarize_pair(dsp, random))
    result = experiment.aggregate([dict(same_budget=pair, same_time=pair)])
    assert result['same_budget']['dsp_improvement_pct']['velocity_rad_s']['mean'] == pytest.approx(20.)
    assert result['same_time']['methods']['random']['mean_total_queries'] == 42
