from copy import deepcopy
from unittest.mock import patch

import pytest

from benchmark_difficult_cohort_revalidation import audit_pair, summarize


def raw(env):
    return dict(runtime_error=False, rollout=dict(physics_steps=0,
        counterfactual_result=dict(spec=dict(execution_mode="kinematic", nominal_plan_selection_enabled=True),
            domain_randomization=env)))


def test_changed_nominal_choice_preserves_original_randomized_initialization():
    old = raw(dict(seed_routing=dict(episode_seed=8), table_offset_m=[.01, .02, 0],
                   semantic_goal_perturbations={"a": .1}))
    new = raw(dict(seed_routing=dict(episode_seed=8), table_offset_m=[.01, .02, 0],
                   semantic_goal_perturbations={"a": .2}, nominal_plan_table=dict(selected_candidate_id="grasp1_place0")))
    audit = audit_pair([new, deepcopy(new)], old)
    assert audit["initialization_metadata_equal"]
    assert not audit["semantic_perturbations_equal"]


def test_changed_layout_or_different_pair_is_an_error_not_a_failure_label():
    old = raw(dict(table_offset_m=[0, 0, 0]))
    new = raw(dict(table_offset_m=[.01, 0, 0]))
    with pytest.raises(ValueError, match="initialization changed"):
        audit_pair([new, new], old)
    with pytest.raises(ValueError, match="same initialization"):
        audit_pair([old, new], old)


@pytest.mark.parametrize("field,value", [("runtime_error", True), ("physics_steps", 1),
                                        ("nominal_plan_selection_enabled", False)])
def test_formal_mode_and_current_nominal_selection_required(field, value):
    trial = raw({})
    if field == "runtime_error":
        trial[field] = value
    elif field == "physics_steps":
        trial["rollout"][field] = value
    else:
        trial["rollout"]["counterfactual_result"]["spec"][field] = value
    with pytest.raises(ValueError, match="Wrong execution"):
        audit_pair([trial, trial], raw({}))


def test_fixed_cohort_reports_dropped_seeds_without_replacing_them(tmp_path):
    rows = [dict(task_id="geometry_region_cylinder_lying", seed=9,
        original_category="full30_failed", current_category="full30_velocity_better_or_equal",
        still_difficult=False, both_failed=False, nominal=dict(success=True)),
        dict(task_id="geometry_region_cylinder_lying", seed=3,
        original_category="full30_failed", current_category="full30_velocity_worse",
        still_difficult=True, both_failed=False, nominal=dict(success=True))]
    with patch("benchmark_difficult_cohort_revalidation.write_json"):
        result = summarize(tmp_path, dict(cases=[{}] * 250), rows)
    assert not result["complete"]
    assert result["completed_cases"] == 2
    assert result["retained"] == 1 and result["no_longer_difficult"] == 1
    assert result["tasks"][0]["no_longer_difficult_seeds"] == [9]
    assert result["tasks"][0]["retained_seeds"] == [3]
    assert [r["seed"] for r in result["rows"]] == [3, 9]
