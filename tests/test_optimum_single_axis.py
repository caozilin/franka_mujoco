import itertools
import json
from pathlib import Path

import pytest

from analyze_optimum_single_axis import evaluate, legacy, matching_copy, modern, summarize


def grid(levels, values=None):
    return [dict(caps=list(c), success=True, velocity=(values or {}).get(c, 2.0))
            for c in itertools.product(*levels)]


def test_complete_grid_exact_one_and_two_changes():
    levels = [[0, 5], [0, 5]]
    one = evaluate(grid(levels, {(5, 0): 1.0}), levels, 4)
    assert one['maximum_deg'] == (5, 5)
    assert one['any_optimum_exactly_one']
    assert one['minimum_changed_dimensions'] == 1
    two = evaluate(grid(levels, {(0, 0): 1.0}), levels)
    assert not two['any_optimum_at_most_one']
    assert two['axis_relative_gap'] == 1


def test_ties_use_existence_not_arbitrary_first_point():
    levels = [[0, 5], [0, 5]]
    row = evaluate(grid(levels, {(0, 0): 1, (5, 0): 1+5e-10, (5, 5): 1}), levels)
    assert row['maximum_is_optimal']
    assert row['any_optimum_exactly_one']
    assert row['minimum_changed_dimensions'] == 0
    assert len(row['optimal_caps_deg']) == 3
    # Exactly-one and maximum-optimal counts can overlap under ties.
    counts = summarize([row])['counts']
    assert counts['any_optimum_at_most_one'] == 1


def test_failed_metric_ignored_and_empty_feasible_denominator():
    levels = [[0, 5]]
    points = grid(levels, {(0,): 1, (5,): .1})
    points[1]['success'] = False
    assert evaluate(points, levels)['best_velocity_rad_s'] == 1
    points[0]['success'] = False
    result = evaluate(points, levels)
    assert not result['has_optimum']
    assert summarize([result])['percentages']['any_optimum_exactly_one'] is None


@pytest.mark.parametrize('error', ['missing', 'duplicate', 'count', 'runtime', 'metric'])
def test_reject_invalid_grid(error):
    levels = [[0, 5], [0, 5]]
    points = grid(levels)
    count = 4
    if error == 'missing':
        points.pop()
    elif error == 'duplicate':
        points.append(points[0])
    elif error == 'count':
        count = 3
    elif error == 'runtime':
        points[0]['runtime_error'] = True
    else:
        points[0]['velocity'] = None
    with pytest.raises(ValueError):
        evaluate(points, levels, count)


def test_zero_dimension_grid():
    r = evaluate(grid([[0], [0]]), [[0], [0]])
    assert r['dimensions'] == 0
    assert r['maximum_is_optimal']
    assert not r['any_optimum_exactly_one']


def test_numerically_tiny_legacy_levels_keep_coverage_but_not_changed_dimension():
    levels = [[0, 1.7e-11], [0, 5]]
    r = evaluate(grid(levels, {(0, 5): 1}), levels, 4)
    assert r['dimensions'] == 1
    assert r['maximum_is_optimal']
    assert not r['any_optimum_exactly_one']


def test_rich_copy_velocity_check_ignores_failed_partial_metric():
    a = dict(case_id='a/seed_000', stage='pregrasp', points=grid([[0, 5]]))
    b = json.loads(json.dumps(a))
    assert matching_copy(a, b)
    b['points'][0]['velocity'] += 1e-5
    assert not matching_copy(a, b)
    a['points'][0]['success'] = b['points'][0]['success'] = False
    assert matching_copy(a, b)
    b['stage'] = 'postgrasp'
    assert not matching_copy(a, b)


def test_legacy_recomputes_velocity_not_weighted_best_index(tmp_path):
    p = tmp_path/'pre_tolerance_grid_delta_q_20x3/task/seed_00/result.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(dict(dataset_task_id='task', seed=0,
        pre_rotation_mask=[1, 0, 0], grid_deg=[0, 45], candidate_count=2,
        best_candidate_index=1, candidates=[
            dict(pre_tolerance_caps_deg_xyz=[0, 0, 0], success=True,
                 metrics=dict(overall=dict(mean_joint_velocity_rad_s=1))),
            dict(pre_tolerance_caps_deg_xyz=[45, 0, 0], success=True,
                 metrics=dict(overall=dict(mean_joint_velocity_rad_s=2)))])))
    r = legacy(p)
    assert r['group'] == 'pre_tolerance_grid_delta_q_20x3'
    assert r['any_optimum_exactly_one']


def test_modern_post_reads_nested_design_and_fixed_pre(tmp_path):
    p = tmp_path/'grid_points.json'
    p.write_text(json.dumps(dict(grid_config=dict(config=dict(case=dict(task_id='task', seed=0),
        execution_mode='kinematic', search_stage='postgrasp', fixed_pre_caps_deg=[0, 0]),
        design=dict(levels_deg=[[0], [0, 5]], grid_point_count=2)), points=[
            dict(post_caps_deg=[0, 0], success=True, velocity_rad_s=2),
            dict(post_caps_deg=[0, 5], success=True, velocity_rad_s=1)])))
    r = modern(p)
    assert r['group'] == 'current_kinematic_postgrasp'
    assert r['maximum_is_optimal']
    assert r['fixed_other_caps_deg'] == [0, 0]
