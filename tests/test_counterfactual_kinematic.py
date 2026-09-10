from __future__ import annotations

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)


def test_kinematic_counterfactual_has_no_task_interaction() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene="Geometry Plate - Upright Box",
        task="Blue block -> plate",
        execution_mode="kinematic",
        angle_deg=0,
        maximum_frames=8,
    ))
    assert result.success
    assert result.evaluation["backend"] == "kinematic_only"
    assert result.evaluation["physics_steps"] == 0
    assert result.evaluation["task_interaction"] is False
    assert result.evaluation["objects_considered"] is False
    assert result.domain_randomization["execution_mode"] == "kinematic"


def test_unknown_execution_mode_is_rejected() -> None:
    try:
        run_counterfactual_trial(CounterfactualTrialSpec(
            execution_mode="not-a-backend",
        ))
    except ValueError as error:
        assert "execution_mode" in str(error)
    else:
        raise AssertionError("unknown execution mode should fail")
