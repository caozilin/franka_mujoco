import pytest

from analyze_franka_dsp_budget_curve import aggregate, case_curve


def annotation():
    return dict(design=dict(unique_initial_count=2), observations=[
        dict(index=0, success=True, velocity_rad_s=1.),
        dict(index=1, success=True, velocity_rad_s=.8),
        dict(index=2, success=False, velocity_rad_s=.01),
        dict(index=3, success=True, velocity_rad_s=.6),
        dict(index=4, success=True, velocity_rad_s=.7)])


def test_prefix_never_uses_future_or_failed_points_and_counts_extras_only():
    rows = case_curve(annotation(), budgets=(0, 1, 2, 3))
    assert [r['velocity_rad_s'] for r in rows] == [.8, .8, .6, .6]
    assert [r['selected_query_index'] for r in rows] == [1, 1, 3, 3]
    assert rows[0]['improvement_over_initial_pct'] == 0.
    assert rows[2]['improvement_over_initial_pct'] == pytest.approx(25.)
    assert rows[2]['improvement_over_zero_pct'] == pytest.approx(40.)


def test_incomplete_history_is_rejected():
    with pytest.raises(ValueError, match='Incomplete'):
        case_curve(annotation(), budgets=(0, 4))


def test_missing_initial_feasibility_is_not_fabricated():
    a = annotation()
    a['observations'][0]['success'] = False
    a['observations'][1]['success'] = False
    rows = case_curve(a, budgets=(0, 1, 2, 3))
    assert not rows[0]['feasible']
    assert rows[2]['improvement_over_initial_pct'] is None
    assert rows[2]['improvement_over_zero_pct'] is None
    stats = aggregate(rows)
    assert stats['feasible_subtasks'] == 2
    assert stats['comparable_initial'] == 0
