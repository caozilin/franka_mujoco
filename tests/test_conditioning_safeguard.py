from __future__ import annotations

import numpy as np
import mujoco

from tasktol.control.constrained_sqp import ConstrainedSQPIK
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik.conditioning import (
    ConditioningMetrics,
    ConditioningSafeguardConfig,
    TASK_VELOCITY_SCALES,
    bound_aware_finite_difference,
    conditioning_activation,
    conditioning_gradient_consistency,
    conditioning_metrics,
    conditioning_penalty,
)
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.objective import MotionState, RangedObjective
from tasktol.control.ranged_ik.types import AxisTask, TaskKind
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import PANDA, UR5E, XARM7


def test_robot_velocity_limits_match_restricted_arm_jacobian_width() -> None:
    assert PANDA.joint_velocity_limits.shape == (PANDA.arm_dof,)
    assert XARM7.joint_velocity_limits.shape == (XARM7.arm_dof,)
    assert UR5E.joint_velocity_limits.shape == (UR5E.arm_dof,)
    np.testing.assert_allclose(PANDA.joint_velocity_limits[:4], 2.175)
    np.testing.assert_allclose(PANDA.joint_velocity_limits[4:], 2.61)
    np.testing.assert_allclose(XARM7.joint_velocity_limits, np.pi)
    np.testing.assert_allclose(UR5E.joint_velocity_limits, np.pi)


def test_normalized_conditioning_metric_matches_explicit_svd() -> None:
    jacobian = np.arange(42, dtype=float).reshape(6, 7) / 17.0
    jacobian += np.hstack((np.eye(6), np.zeros((6, 1))))
    limits = np.linspace(1.0, 2.0, 7)

    metrics = conditioning_metrics(jacobian, limits)
    normalized = (
        jacobian * limits[np.newaxis, :]
        / TASK_VELOCITY_SCALES[:, np.newaxis]
    )
    raw_singular = np.linalg.svd(jacobian, compute_uv=False)
    normalized_singular = np.linalg.svd(normalized, compute_uv=False)

    assert np.isclose(metrics.sigma_min_raw, raw_singular[-1])
    assert np.isclose(
        metrics.sigma_min_normalized, normalized_singular[-1],
    )
    assert np.isclose(
        metrics.sigma_max_normalized, normalized_singular[0],
    )
    assert np.isclose(
        metrics.inverse_condition_index,
        normalized_singular[-1] / normalized_singular[0],
    )
    assert np.isclose(
        metrics.sigma_min_gap_normalized,
        normalized_singular[-2] - normalized_singular[-1],
    )


def test_gradient_consistency_reports_scale_and_direction() -> None:
    base = np.array((1.0, -2.0, 0.5))
    result = conditioning_gradient_consistency(
        base + np.array((1.0e-4, 0.0, 0.0)),
        base,
        2.0 * base,
    )

    assert np.isclose(result.gradient_norm, np.linalg.norm(base))
    assert result.relative_error_half_step < 1.0e-4
    assert result.cosine_half_step > 0.999999
    assert result.cosine_double_step == 1.0


def test_conditioning_penalty_is_zero_only_in_healthy_region() -> None:
    config = ConditioningSafeguardConfig(
        enabled=True, eta_low=0.05, eta_high=0.1, weight=0.1,
    )
    healthy = conditioning_metrics(np.eye(6), np.ones(6))
    low = conditioning_metrics(
        np.diag((1.0, 1.0, 1.0, 1.0, 1.0, 1.0e-4)),
        np.ones(6),
    )

    assert healthy.inverse_condition_index > config.eta_high
    assert conditioning_penalty(healthy, config) == 0.0
    assert low.inverse_condition_index < config.eta_low
    assert conditioning_penalty(low, config) > 0.0


def test_two_threshold_activation_has_critical_transition_and_healthy_regions(
) -> None:
    config = ConditioningSafeguardConfig(
        enabled=True,
        eta_low=0.05,
        eta_high=0.10,
        weight=0.1,
    )

    def metrics(eta: float) -> ConditioningMetrics:
        return ConditioningMetrics(1.0, eta, 1.0, 0.1, eta)

    assert conditioning_activation(metrics(0.04), config) == 1.0
    assert conditioning_activation(metrics(0.05), config) == 1.0
    assert np.isclose(conditioning_activation(metrics(0.075), config), 0.5)
    assert conditioning_activation(metrics(0.10), config) == 0.0
    assert conditioning_activation(metrics(0.20), config) == 0.0
    assert np.isclose(
        conditioning_penalty(metrics(0.075), config),
        0.1 * 0.5 * (0.10 - 0.075) ** 2,
    )


def test_bound_aware_difference_never_evaluates_illegal_joint_state() -> None:
    q = np.array((0.0, 0.4, 1.0))
    lower = np.zeros(3)
    upper = np.ones(3)
    probes: list[np.ndarray] = []

    def evaluate(value: np.ndarray) -> float:
        assert np.all(value >= lower)
        assert np.all(value <= upper)
        probes.append(value.copy())
        return float(value @ value)

    gradient = bound_aware_finite_difference(
        q, lower, upper, evaluate, relative_step=1.0e-5,
    )

    assert probes
    np.testing.assert_allclose(gradient, 2.0 * q, atol=1.1e-5)


def test_conditioning_profile_contains_only_motion_and_soft_safeguard() -> None:
    settings = ObjectiveSettings.delta_q_squared_conditioning_safeguard()
    nonzero = {
        name: value
        for name, value in vars(settings).items()
        if name.endswith("_weight") and value != 0.0
    }

    assert nonzero == {"squared_delta_q_weight": 1.0}
    assert settings.squared_acceleration_weight == 0.0
    assert settings.sigma_min_weight == 0.0
    assert settings.conditioning.enabled
    assert settings.conditioning.eta_low == 0.05
    assert settings.conditioning.eta_high == 0.1
    assert settings.conditioning.weight == 0.1


def test_conditioning_objective_gradient_matches_full_cost_difference() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(model, handles)
    previous = data.qpos[handles.qpos_ids].copy()
    probe = previous + np.array(
        (0.003, -0.002, 0.001, -0.0015, 0.002, -0.001, 0.0005),
    )
    settings = ObjectiveSettings.delta_q_squared_conditioning_safeguard(
        motion_weight=0.7,
        conditioning_weight=0.1,
        eta_low=0.1,
        eta_high=0.2,
        finite_difference_relative_step=1.0e-5,
    )
    objective = RangedObjective(
        controller.kinematics,
        TargetPose(position, rotation),
        np.zeros(6, dtype=bool),
        MotionState(previous, previous, previous),
        settings,
        tuple(AxisTask(TaskKind.FREE) for _ in range(6)),
    )

    cost, parts = objective.evaluate(probe, include_breakdown=True)
    assert tuple(parts) == ("delta_q_squared", "conditioning")
    assert parts["conditioning"] > 0.0
    assert np.isclose(cost, sum(parts.values()))

    gradient = objective.gradient(
        probe, 1.0e-7, handles.joint_lower, handles.joint_upper,
    )
    numerical = np.empty_like(probe)
    step = 1.0e-5
    for index in range(probe.size):
        lo = probe.copy()
        hi = probe.copy()
        lo[index] -= step
        hi[index] += step
        numerical[index] = (
            objective.evaluate(hi) - objective.evaluate(lo)
        ) / (2.0 * step)
    np.testing.assert_allclose(gradient, numerical, rtol=3.0e-4, atol=3.0e-6)


def test_inactive_conditioning_hinge_uses_exact_zero_gradient_without_probes(
    monkeypatch,
) -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(model, handles)
    q = data.qpos[handles.qpos_ids].copy()
    objective = RangedObjective(
        controller.kinematics,
        TargetPose(position, rotation),
        np.zeros(6, dtype=bool),
        MotionState(q, q, q),
        ObjectiveSettings.delta_q_squared_conditioning_safeguard(
            eta_low=0.0,
            eta_high=0.01,
        ),
        tuple(AxisTask(TaskKind.FREE) for _ in range(6)),
    )
    state = controller.kinematics.evaluate(
        q,
        include_manipulability=False,
        include_link_points=False,
    )
    metrics = objective.conditioning_metrics(state)

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("inactive hinge must not evaluate FD probes")

    monkeypatch.setattr(controller.kinematics, "evaluate", unexpected_probe)
    gradient = objective.conditioning_gradient(
        q,
        handles.joint_lower,
        handles.joint_upper,
        current_metrics=metrics,
    )

    np.testing.assert_array_equal(gradient, np.zeros_like(q))


def test_sqp_reports_complete_conditioning_diagnostics_for_accepted_command() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=(
            ObjectiveSettings.delta_q_squared_conditioning_safeguard(
                eta_low=0.1,
                eta_high=0.2,
            )
        ),
    )

    _, diagnostics = controller.solve(
        data,
        TargetPose(position, rotation),
        np.ones(6, dtype=bool),
        rotation,
    )

    assert diagnostics.sigma_min_raw > 0.0
    assert diagnostics.sigma_min_normalized > 0.0
    assert diagnostics.sigma_max_normalized >= diagnostics.sigma_min_normalized
    assert 0.0 <= diagnostics.inverse_condition_index <= 1.0
    assert diagnostics.conditioning_penalty >= 0.0
    assert diagnostics.conditioning_enabled
    assert diagnostics.conditioning_eta_low == 0.1
    assert diagnostics.conditioning_eta_high == 0.2
    assert 0.0 <= diagnostics.conditioning_activation <= 1.0
    assert diagnostics.conditioning_region in {
        "critical", "transition", "healthy",
    }
    assert diagnostics.conditioning_active == (
        diagnostics.inverse_condition_index < 0.2
    )
    assert diagnostics.sigma_min == diagnostics.sigma_min_raw
