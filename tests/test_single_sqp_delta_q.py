from __future__ import annotations

import mujoco
import numpy as np
import pytest

from benchmark_single_sqp_delta_q import (
    _conditions,
    _masked_symmetric_bounds,
)
from tasktol.control.ipopt import IpoptIK
from tasktol.control.pose import TargetPose
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.control.task_space.objective import (
    MotionState,
    ObjectiveSettings,
    TaskObjective,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home


def test_masked_bounds_are_symmetric_45_degrees() -> None:
    bounds = _masked_symmetric_bounds(
        np.array((True, False, True)),
        45.0,
    )
    np.testing.assert_allclose(
        bounds,
        np.radians((45.0, 45.0, 0.0, 0.0, 45.0, 45.0)),
    )


def test_paired_conditions_zero_tolerance_loss() -> None:
    conditions = {condition.name: condition for condition in _conditions()}

    assert conditions["original_release_loss_0"].objective.release_loss_weight == 0.0
    minimal = conditions["delta_q_squared_only"].objective
    nonzero = {
        name: value
        for name, value in vars(minimal).items()
        if name.endswith("_weight") and value != 0.0
    }
    assert nonzero == {
        "squared_delta_q_weight": 1.0,
        "ema_release_loss_weight": 1.0,
    }


def test_squared_delta_q_objective_and_gradient_are_exact() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(model, handles)
    seed = data.qpos[handles.qpos_ids].copy()
    delta = np.array((0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01))
    probe = seed + delta
    objective = TaskObjective(
        controller.kinematics,
        TargetPose(position, rotation),
        np.zeros(6, dtype=bool),
        MotionState(seed, seed, seed),
        _conditions()[1].objective,
        tuple(AxisTask(TaskKind.FREE) for _ in range(6)),
    )

    cost, parts = objective.evaluate(probe, include_breakdown=True)
    gradient = objective.gradient(
        probe,
        1e-7,
        handles.joint_lower,
        handles.joint_upper,
    )

    assert tuple(parts) == ("delta_q_squared",)
    assert np.isclose(parts["delta_q_squared"], delta @ delta)
    assert np.isclose(cost, delta @ delta)
    np.testing.assert_allclose(gradient, 2.0 * delta, atol=1e-12)


def test_maintained_ipopt_profile_rejects_nonzero_conditioning_weight() -> None:
    model = load_scene_model("Blocks", "panda")
    handles = find_handles(model)
    controller = IpoptIK(model, handles)

    controller.set_loss_profile("delta_q_squared_ema_release")
    assert controller.objective_settings.ema_release_loss_weight == 1.0

    with pytest.raises(ValueError, match=r"conditioning \(w_c\).*suspended"):
        controller.set_loss_profile(
            "delta_q_squared_ema_release",
            np.array((1.0, 0.5, 0.1)),
        )

    controller.set_loss_profile(
        "delta_q_squared_ema_release",
        np.array((1.0, 0.1)),
    )
    assert controller.objective_settings.ema_release_loss_weight == 0.1
    assert not controller.objective_settings.conditioning.enabled
    assert controller.objective_settings.conditioning.weight == 0.0


def test_delta_q_squared_sigma_min_is_an_independent_loss_profile() -> None:
    settings = ObjectiveSettings.delta_q_squared_sigma_min()
    nonzero = {
        name: value
        for name, value in vars(settings).items()
        if name.endswith("_weight") and value != 0.0
    }

    assert nonzero == {
        "squared_delta_q_weight": 1.0,
        "sigma_min_weight": 1.0,
        "ema_release_loss_weight": 1.0,
    }
    assert settings.jerk_weight == 0.0


def test_quadratic_sigma_min_cost_and_gradient_match_definition() -> None:
    model = load_scene_model("Blocks", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(model, handles)
    previous_command = data.qpos[handles.qpos_ids].copy()
    previous2 = previous_command - np.array(
        (0.002, -0.001, 0.0015, 0.0, -0.001, 0.0005, -0.0005),
    )
    probe = previous_command + np.array(
        (0.003, -0.002, 0.001, -0.0015, 0.002, -0.001, 0.0005),
    )
    settings = ObjectiveSettings.delta_q_squared_sigma_min(
        motion_weight=0.7,
        sigma_min_weight=0.2,
        length_scale_m=0.5,
    )
    objective = TaskObjective(
        controller.kinematics,
        TargetPose(position, rotation),
        np.zeros(6, dtype=bool),
        MotionState(previous_command, previous2, previous2),
        settings,
        tuple(AxisTask(TaskKind.FREE) for _ in range(6)),
    )

    cost, parts = objective.evaluate(probe, include_breakdown=True)
    state = controller.kinematics.evaluate(
        probe,
        include_manipulability=False,
        include_link_points=False,
    )
    delta = probe - previous_command
    sigma_min = objective.minimum_singular_value(state)

    assert tuple(parts) == (
        "delta_q_squared",
        "sigma_min",
    )
    assert np.isclose(parts["delta_q_squared"], 0.7 * (delta @ delta))
    assert np.isclose(parts["sigma_min"], -0.2 * sigma_min)
    assert np.isclose(cost, sum(parts.values()))

    epsilon = 1e-7
    gradient = objective.gradient(
        probe,
        epsilon,
        handles.joint_lower,
        handles.joint_upper,
    )
    numerical = np.empty_like(probe)
    for index in range(probe.size):
        lo = probe.copy()
        hi = probe.copy()
        lo[index] -= epsilon
        hi[index] += epsilon
        numerical[index] = (
            objective.evaluate(hi) - objective.evaluate(lo)
        ) / (2.0 * epsilon)
    np.testing.assert_allclose(gradient, numerical, rtol=2e-5, atol=2e-6)
