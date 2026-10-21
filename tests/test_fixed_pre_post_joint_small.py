from copy import deepcopy

import pytest

from benchmark_fixed_pre_post_joint_small import (
    model_row, physical_row, refinement_design, select_cases,
)


def test_post_design_retains_incumbent_and_raw_unrounded_peak():
    old = [0,0,0,0,20,5]
    design = refinement_design([0,0,0,0,12.34567,7.23456], [0,0,1], old)
    assert design['maximum_caps_deg'] == [0,0,0,0,20,7.23456]
    assert old in design['initial_caps_deg']
    assert design['initial_caps_deg'][0] == [0.]*6
    assert design['maximum_caps_deg'] in design['initial_caps_deg']
    assert len({tuple(p) for p in design['initial_caps_deg']}) == design['unique_initial_count']
    with pytest.raises(ValueError):
        refinement_design([0]*6, [0,0,1], [1,0,0,0,0,0])


def test_post_model_coordinate_adapter_preserves_physical_pre_without_mutation():
    physical = dict(pre_caps_deg=[1,2,3,4,0,0], post_caps_deg=[0,0,0,0,5,6], success=True)
    original = deepcopy(physical)
    model = model_row(physical)
    assert model['pre_caps_deg'] == physical['post_caps_deg']
    assert model['actual_pre_caps_deg'] == physical['pre_caps_deg']
    assert physical_row(model)['pre_caps_deg'] == physical['pre_caps_deg']
    assert physical_row(model)['post_caps_deg'] == physical['post_caps_deg']
    assert physical == original
    model['pre_caps_deg'][4] = 7
    assert physical == original


def test_balanced_selection_uses_pre_dimension_count_and_explicit_746_case():
    rows = [dict(task_id=task, seed=seed, design=dict(effective_dimensions=k))
        for task,seed,k in [('a',1,1),('a',2,3),('a',3,3),
                           ('geometry_region_cylinder_upright',1,6),
                           ('geometry_region_cylinder_upright',746,2)]]
    chosen = select_cases(rows)
    assert [r['seed'] for r in chosen] == [2,746]
    assert chosen == select_cases(list(reversed(rows)))
