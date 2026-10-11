import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark_paper_cbo import SpearmintGridSearch, load_author, pack, unpack
from benchmark_paper_cbo_ablation import (
    ObservationAblationSearch, feasible_target_ei, outcome_from_trial, validate_outcome,
)
from prepare_spearmint_reference import DEFAULT_CACHE


def outcome(*, complete=True, clearance=True, other=True, velocity=0.3, minimum=0.006):
    return dict(trajectory_complete=complete, clearance_pass=clearance, other_pass=other,
                observed_velocity_rad_s=velocity, minimum_clearance_m=minimum,
                completion_provenance="explicit_executor_state")


def trial(*, success=False, reason="robot_table_collision", rejected=0, finished=True):
    return {"success": success, "reason": reason, "runtime_error": False, "rollout": {
        "executor_finished": finished, "optimizer_rejected_frames": rejected, "frames": 10,
        "standard_metrics": {"velocity_rad_s": 0.3},
        "trajectory_metric_domains": {"optimized_10hz": {"samples": 10}},
        "task_evaluation": {"collision": {"clearance_m": 0.003}},
        "robot_table_clearance": None,
    }}


def test_raw_objective_is_retained_but_partial_metric_is_missing():
    o = outcome_from_trial(trial())
    assert o["observed_velocity_rad_s"] == 0.3
    assert o["clearance_pass"] is False and o["other_pass"] is None
    for row in (trial(rejected=1), trial(finished=False)):
        o = outcome_from_trial(row)
        assert not o["trajectory_complete"]
        assert all(o[k] is None for k in ("observed_velocity_rad_s", "clearance_pass", "other_pass", "minimum_clearance_m"))


def test_full_action_list_with_truncated_physics_is_not_a_complete_metric():
    row = trial()
    row["rollout"]["trajectory_metric_domains"]["optimized_10hz"]["samples"] = 3
    o = outcome_from_trial(row)
    assert not o["trajectory_complete"]
    assert o["observed_velocity_rad_s"] is None


def test_complete_constraint_only_rollout_retains_other_success_when_clearance_fails():
    row = trial(reason="robot_table_clearance")
    row.update(constraint_only_clearance_recording=True, annotation_clearance_pass=False)
    row["rollout"]["task_success"] = True
    row["rollout"]["robot_table_clearance"] = {"distribution": {"minimum_m": 0.003}}
    o = outcome_from_trial(row)
    assert o["trajectory_complete"] and o["other_pass"] is True
    assert o["clearance_pass"] is False and o["observed_velocity_rad_s"] == 0.3


def test_legacy_completion_is_explicitly_marked_inferred():
    row = trial()
    del row["rollout"]["executor_finished"]
    assert outcome_from_trial(row)["completion_provenance"].startswith("inferred_")


def test_other_failures_and_missing_clearance_are_not_mislabelled():
    o = outcome_from_trial(trial(reason="placement_failed"))
    assert o["clearance_pass"] is True and o["other_pass"] is False
    o = outcome_from_trial(trial(reason="robot_self_collision"))
    assert o["clearance_pass"] is None and o["other_pass"] is False
    with pytest.raises(ValueError, match="Unclassified"):
        outcome_from_trial(trial(reason="unknown"))


def test_full_minimum_must_agree_with_the_binary_label():
    row = trial()
    row["rollout"]["robot_table_clearance"] = {"distribution": {"minimum_m": 0.006}}
    with pytest.raises(ValueError, match="disagrees"):
        outcome_from_trial(row)
    row["rollout"]["robot_table_clearance"]["distribution"]["minimum_m"] = 0.002
    assert outcome_from_trial(row)["minimum_clearance_m"] == 0.002


def test_invalid_and_partial_observations_are_rejected():
    with pytest.raises(ValueError, match="Partial"):
        validate_outcome(False, outcome(complete=False))
    with pytest.raises(ValueError, match="missing conditional"):
        validate_outcome(False, outcome(complete=False, velocity=None))
    with pytest.raises(ValueError, match="all constraints"):
        validate_outcome(True, outcome(clearance=False))
    with pytest.raises(ValueError, match="full-trajectory"):
        validate_outcome(False, outcome(minimum=None), continuous=True)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_author_ei_adapter_uses_feasible_incumbent_not_infeasible_minimum():
    _, _, _, compute_ei = load_author(DEFAULT_CACHE)
    model = SimpleNamespace(values=np.array([0.01, 1.0]),
                            predict=lambda x: (np.full(len(x), 0.5), np.full(len(x), 0.25)))
    original = model.values.copy()
    adapted = feasible_target_ei(model, np.zeros((2, 1)), 1.0, compute_ei)
    expected = compute_ei(SimpleNamespace(values=np.array([1.0]), predict=model.predict),
                          np.zeros((2, 1)), compute_grad=False)
    np.testing.assert_array_equal(adapted, expected)
    assert np.all(adapted > compute_ei(model, np.zeros((2, 1)), compute_grad=False))
    np.testing.assert_array_equal(model.values, original)


CAPS = [list(x) for x in product((0, 5, 10), repeat=2)]


def advance(search, n):
    for _ in range(n):
        i = search.ask()
        a, b = CAPS[i]
        clearance = a + b <= 10
        speed = 0.1 + (a + 2*b) / 100
        o = outcome(clearance=clearance, other=True if clearance else None,
                    velocity=speed, minimum=0.006 if clearance else 0.003)
        search.tell_outcome(i, clearance, speed if clearance else None, o)


@pytest.mark.parametrize("variant", ["m1", "m2", "m3"])
@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_each_increment_is_deterministic_and_resumable(variant):
    kwargs = dict(variant=variant, burnin=2, mcmc_iters=2)
    np.random.seed(19)
    rng = pack(np.random.get_state())
    full = ObservationAblationSearch(CAPS, 123, **kwargs)
    advance(full, 8)
    assert pack(np.random.get_state()) == rng
    fresh = ObservationAblationSearch(CAPS, 123, **kwargs)
    advance(fresh, 8)
    assert pack(fresh.state) == pack(full.state)
    half = ObservationAblationSearch(CAPS, 123, **kwargs)
    advance(half, 6)
    restored = ObservationAblationSearch(CAPS, 123, state=unpack(json.loads(json.dumps(pack(half.state)))), **kwargs)
    advance(restored, 2)
    assert pack(restored.state) == pack(full.state)
    assert any(not o["success"] and o["observed_velocity_rad_s"] is not None for o in full.state["observations"])


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_m1_matches_m0_when_all_observed_points_are_feasible():
    old = SpearmintGridSearch(CAPS, 53, burnin=2, mcmc_iters=2)
    new = ObservationAblationSearch(CAPS, 53, variant="m1", burnin=2, mcmc_iters=2)
    for _ in range(8):
        i, j = old.ask(), new.ask()
        assert i == j
        speed = 0.1 + (CAPS[i][0] + CAPS[i][1]) / 100
        old.tell(i, True, speed)
        new.tell_outcome(j, True, speed, outcome(velocity=speed))
    np.testing.assert_array_equal([o["acquisition"] for o in old.state["observations"]],
                                  [o["acquisition"] for o in new.state["observations"]])


@pytest.mark.parametrize("variant", ["m1", "m2", "m3"])
@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_no_complete_or_feasible_trajectory_never_invents_objective(variant):
    search = ObservationAblationSearch(CAPS, 91, variant=variant, burnin=2, mcmc_iters=2)
    for _ in range(4):
        i = search.ask()
        search.tell_outcome(i,False,None,outcome(complete=False,velocity=None,clearance=None,other=None,minimum=None))
    search.ask()
    assert search.state["objective_hypers"] is None
    assert search.pending[1]["acquisition"] == search.pending[1]["probability_feasible"]
    assert 0 <= search.pending[1]["acquisition"] <= 1
