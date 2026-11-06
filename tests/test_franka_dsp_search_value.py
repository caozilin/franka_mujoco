import pytest

from analyze_franka_dsp_search_value import aggregate, analyze


def row(stage, zero_gain, initial_gain, adaptive):
    return dict(task='long', episode_index=0, semantic_subtask=stage,
                improvement_over_zero_pct=zero_gain,
                improvement_over_initial_pct=initial_gain,
                selected_is_adaptive=adaptive)


def test_separates_tiny_noninitial_gains_from_material_gains():
    stats = aggregate([row(0, 10., .000001, True), row(1, 20., 2., True)])
    assert stats['episodes'] == 1
    assert stats['subtask_searches'] == 2
    assert stats['noninitial_selected_pct'] == 100.
    assert stats['mean_improvement_over_zero_pct'] == 15.
    assert stats['mean_improvement_over_initial_pct'] == pytest.approx(1.0000005)
    assert stats['improved_over_initial_gt_0_1pct_rate'] == 50.
    assert stats['episodes_with_any_noninitial_selection'] == 1


def test_missing_baselines_are_not_fabricated_and_long_stages_are_separate():
    rows = [row(0, None, None, True), row(1, 20., 0., False)]
    result = analyze(rows)
    assert result['overall']['comparable_zero'] == 1
    assert result['overall']['mean_improvement_over_zero_pct'] == 20.
    assert result['overall']['mean_improvement_over_initial_pct'] == 0.
    assert len(result['semantic_subtasks']) == 2
    assert result['semantic_subtasks'][0]['mean_improvement_over_zero_pct'] is None
