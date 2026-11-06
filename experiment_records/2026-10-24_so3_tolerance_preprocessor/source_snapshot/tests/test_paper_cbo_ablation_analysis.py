import copy

import pytest

from analyze_paper_cbo_ablation import evaluate_adoption, paired_interval
from collect_paper_cbo_clearance import validate_collected
from benchmark_paper_cbo_ablation import outcome_from_trial


def trial():
    return {"success": False, "reason": "robot_table_collision", "runtime_error": False, "rollout": {
        "executor_finished": True, "optimizer_rejected_frames": 0, "frames": 10,
        "task_success": False, "termination_reason": "robot_table_collision",
        "standard_metrics": {"velocity_rad_s": 0.3},
        "trajectory_metric_domains": {"optimized_10hz": {"samples": 10}},
        "task_evaluation": {"collision": {"clearance_m": 0.003}},
        "robot_table_clearance": None,
    }}


def test_bootstrap_is_paired_and_reproducible():
    result = paired_interval([0.1, 0.2, 0.3], "test")
    assert result == paired_interval([0.1, 0.2, 0.3], "test")
    assert result["confidence"] == pytest.approx(1-0.05/3)
    assert paired_interval([0.2], "singleton")["ci_adjusted"] is None


def test_preregistered_gates_and_cost_exception():
    positive = {"mean": 0.04, "ci_adjusted": [0.01, 0.06]}
    assert evaluate_adoption(positive, 0, 0, {"task": 0}, 1.9)["decision"] == "值得默认添加"
    assert evaluate_adoption(positive, 0, 0, {"task": 0}, 2.1)["decision"] == "质量收益明确，保留可选"
    for weak in ({"mean": 0.02, "ci_adjusted": [0.01,0.04]},
                 {"mean": 0.04, "ci_adjusted": [-0.01,0.06]}):
        assert evaluate_adoption(weak,0,0,{},1)["decision"] == "证据不足，不默认添加"
    assert evaluate_adoption(positive,-0.02,0,{},1)["decision"] == "不建议默认添加"
    assert evaluate_adoption(positive,0,0,{"task":-0.06},1)["decision"] == "不建议默认添加"


def test_collected_distance_replay_must_preserve_the_original_trajectory():
    old = trial()
    old.update(success=True, reason="success")
    old["rollout"].update(task_success=True, termination_reason="success")
    expected = {"success": True, "reason": "success", **outcome_from_trial(old)}
    new = copy.deepcopy(old)
    new["rollout"]["robot_table_clearance"] = {"distribution": {"minimum_m": 0.006}}
    assert validate_collected(expected, old, new)["minimum_clearance_m"] == 0.006
    for field, value in (("frames",11), ("task_success",False), ("optimizer_rejected_frames",1)):
        broken = copy.deepcopy(new)
        broken["rollout"][field] = value
        with pytest.raises(ValueError, match="changed"):
            validate_collected(expected, old, broken)
    broken = copy.deepcopy(new)
    broken["rollout"]["standard_metrics"]["velocity_rad_s"] += 1e-6
    with pytest.raises(ValueError, match="velocity"):
        validate_collected(expected, old, broken)
    broken = copy.deepcopy(new)
    broken["rollout"]["executor_finished"] = False
    with pytest.raises(ValueError, match="incomplete"):
        validate_collected(expected, old, broken)
