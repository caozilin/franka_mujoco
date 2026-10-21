from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from benchmark_acceleration_one_step import OneStepObserver, summarize_steps
from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial


def test_fork_probes_preserve_live_replay_and_frozen_constraint_state():
    spec = CounterfactualTrialSpec(scene="Geometry Plate - Upright Box", task="Blue block -> plate", execution_mode="kinematic", angle_deg=0, maximum_frames=10, kinematic_check_table_collisions=False, nominal_plan_selection_enabled=False)
    original = run_counterfactual_trial(spec)
    observer = OneStepObserver()
    with patch("mujoco.mj_step", side_effect=AssertionError("physics")):
        observed = run_counterfactual_trial(spec, kinematic_step_observer=observer)
    assert original.trajectory_kinematics == observed.trajectory_kinematics
    assert len(observer.steps) == 10
    np.testing.assert_allclose(observer.live_controller._xopt, observer.expected_next_q, atol=1e-12, rtol=0)
    assert observer.maximum_replay_q_error <= 1e-12
    rows = summarize_steps(observer.steps)
    assert all(row["valid_steps"] == 10 for row in rows)
    assert rows[0]["velocity_historical_domain_mean"] == pytest.approx(original.trajectory_kinematics["mean_joint_velocity_rad_s"], abs=1e-12)
    assert rows[0]["acceleration_historical_domain_mean"] == pytest.approx(original.trajectory_kinematics["mean_joint_acceleration_rad_s2"], abs=1e-12)
    original_controller = observer.live_controller
    copied = original_controller.fork(objective_settings=replace(original_controller.objective_settings, squared_acceleration_weight=100))
    assert copied.model is original_controller.model
    assert copied.kinematics._data is not original_controller.kinematics._data
    assert copied.objective_settings.squared_acceleration_weight == 100
    assert original_controller.objective_settings.squared_acceleration_weight == 0
    copied._xopt[:] = 0
    copied._axis_tasks[:] = [None]*6
    assert not np.all(original_controller._xopt == 0)
    assert any(t is not None for t in original_controller._axis_tasks)


def test_step_observer_rejects_physics_mode():
    with pytest.raises(ValueError, match="observers require kinematic"):
        run_counterfactual_trial(CounterfactualTrialSpec(), kinematic_step_observer=lambda ctx: None)


def test_step_summary_excludes_failed_probe_instead_of_counting_hold_as_improvement():
    steps = []
    for frame in range(3):
        probes = []
        for weight in (0, .1, 1, 10, 100):
            valid = not (frame == 2 and weight == 100)
            probes.append(dict(weight=weight, feasible=valid, valid=valid, collision=None, velocity=2 if weight==0 else 3, acceleration=4 if weight==0 else 2, cost=1, base_cost=1, raw_acceleration_squared=.1))
        steps.append(dict(frame=frame,probes=probes))
    result = summarize_steps(steps)
    assert result[-1]["solver_failures"] == 1
    assert result[-1]["paired_steps"] == 2
    assert result[-1]["acceleration_improved_steps"] == 2
    assert result[-1]["velocity_worsened_steps"] == 2
    assert result[-1]["acceleration_historical_domain_mean"] is None
