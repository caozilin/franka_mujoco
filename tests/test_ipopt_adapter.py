from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import mujoco

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.control.constrained_sqp import ConstrainedSQPIK
from tasktol.control.constrained_sqp.solver import ConstraintValues
from tasktol.control.dls import TargetPose
from tasktol.control.ipopt import (
    IpoptAdapter,
    IpoptSettings,
    IpoptUnavailableError,
    validate_candidate,
)
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.types import AxisTask, TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.catalog import CLICK_BELL_TASK


def _constraints(q: np.ndarray) -> ConstraintValues:
    equality = np.array((q[0] + q[1] - 1.0,))
    inequality = np.array((q[0] - 0.2,))
    return ConstraintValues(
        equality=equality,
        inequality=inequality,
        position_residual=float(abs(equality[0])),
        rotation_residual=0.0,
        inequality_violation=float(max(-inequality[0], 0.0)),
    )


def _jacobian(
    _q: np.ndarray,
    _values: ConstraintValues,
) -> tuple[np.ndarray, np.ndarray]:
    return np.array(((1.0, 1.0),)), np.array(((1.0, 0.0),))


def test_validate_candidate_recomputes_solver_independent_feasibility() -> None:
    feasible = validate_candidate(
        np.array((0.5, 0.5)),
        np.zeros(2),
        np.ones(2),
        _constraints(np.array((0.5, 0.5))),
        position_tolerance=1.0e-8,
        rotation_tolerance=1.0e-8,
        inequality_tolerance=1.0e-8,
    )
    assert feasible.feasible

    infeasible = validate_candidate(
        np.array((0.1, 0.9)),
        np.zeros(2),
        np.ones(2),
        _constraints(np.array((0.1, 0.9))),
        position_tolerance=1.0e-8,
        rotation_tolerance=1.0e-8,
        inequality_tolerance=1.0e-8,
    )
    assert not infeasible.feasible
    assert infeasible.inequality_violation == pytest.approx(0.1)


def test_dense_ipopt_adapter_solves_small_constrained_problem() -> None:
    adapter = IpoptAdapter(IpoptSettings(max_iterations=30))
    objective = lambda q: float((q[0] - 0.25) ** 2 + (q[1] - 0.75) ** 2)
    gradient = lambda q: np.array((2.0 * (q[0] - 0.25), 2.0 * (q[1] - 0.75)))
    try:
        result = adapter.solve(
            objective,
            gradient,
            _constraints,
            _jacobian,
            np.array((0.5, 0.5)),
            np.zeros(2),
            np.ones(2),
            position_tolerance=1.0e-7,
            rotation_tolerance=1.0e-7,
            inequality_tolerance=1.0e-7,
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))
    assert result.solver_succeeded
    assert result.validation.feasible
    assert result.q == pytest.approx(np.array((0.25, 0.75)), abs=1.0e-5)
    assert result.cost == pytest.approx(0.0, abs=1.0e-8)


def test_controller_ipopt_candidate_uses_real_problem_without_state_change() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_only(),
    )
    original_qpos = data.qpos.copy()
    original_history = (
        controller._xopt,
        controller._previous_state,
        controller._previous_state2,
    )
    displaced_position = position + np.array((1.0e-3, 0.0, 0.0))
    try:
        result = controller.evaluate_ipopt_candidate(
            data,
            TargetPose(displaced_position, rotation),
            np.ones(6, dtype=bool),
            rotation,
            settings=IpoptSettings(max_iterations=20),
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    assert result.solver_succeeded
    assert result.validation.feasible
    assert result.cost > 0.0
    assert data.qpos == pytest.approx(original_qpos)
    assert (
        controller._xopt,
        controller._previous_state,
        controller._previous_state2,
    ) == original_history


def test_controller_ipopt_candidate_respects_rotation_tolerance() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_only(),
    )
    controller.set_axis_task(
        3,
        AxisTask(TaskKind.FLAT_RANGE, lower=-0.02, upper=0.02),
    )
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0))),
    )
    active = np.array((True, True, True, False, True, True))
    try:
        result = controller.evaluate_ipopt_candidate(
            data,
            target,
            active,
            rotation,
            settings=IpoptSettings(max_iterations=30, max_cpu_time_s=1.0),
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    state = controller.kinematics.evaluate(
        result.q,
        include_manipulability=False,
        include_link_points=False,
    )
    error = controller.kinematics.pose_error(
        state,
        target.position,
        target.rotation,
        rotation,
    )
    assert result.solver_succeeded, result.status
    assert result.validation.feasible
    assert -0.020001 <= error[3] <= 0.020001
    assert np.max(np.abs(error[:3])) <= 1.0e-5
    assert np.max(np.abs(error[4:])) <= 1.0e-4


def test_controller_ipopt_backend_commits_publishable_history() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_only(),
    )
    try:
        command, diagnostics = controller.solve(
            data,
            TargetPose(position + np.array((1.0e-3, 0.0, 0.0)), rotation),
            np.ones(6, dtype=bool),
            rotation,
            backend="ipopt",
            ipopt_settings=IpoptSettings(max_iterations=20),
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    assert diagnostics.controller_mode == "ipopt"
    assert diagnostics.feasible
    assert diagnostics.converged
    assert diagnostics.qp_iterations == 0
    assert np.isfinite(diagnostics.optimality)
    np.testing.assert_allclose(controller._xopt, command)
    np.testing.assert_allclose(controller._previous_state, data.qpos[handles.qpos_ids])


def test_controller_ipopt_backend_holds_last_command_on_rejected_result() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_only(),
    )
    measured = data.qpos[handles.qpos_ids].copy()
    try:
        command, diagnostics = controller.solve(
            data,
            TargetPose(position + np.array((2.0, 0.0, 0.0)), rotation),
            np.ones(6, dtype=bool),
            rotation,
            backend="ipopt",
            ipopt_settings=IpoptSettings(max_iterations=2),
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    assert diagnostics.controller_mode == "ipopt"
    assert not diagnostics.feasible
    assert diagnostics.consecutive_failures == 1
    np.testing.assert_allclose(command, measured)
    np.testing.assert_allclose(controller._xopt, measured)


def test_controller_accepts_feasible_ipopt_iteration_limit_candidate() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = ConstrainedSQPIK(
        model,
        handles,
        objective_settings=ObjectiveSettings.delta_q_squared_only(),
    )
    target = TargetPose(position, rotation)
    active = np.ones(6, dtype=bool)
    try:
        candidate = controller.evaluate_ipopt_candidate(
            data, target, active, rotation,
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))
    limited = replace(
        candidate,
        status_code=-1,
        status="Maximum number of iterations exceeded",
        solver_succeeded=False,
    )

    with patch.object(IpoptAdapter, "solve", return_value=limited):
        command, diagnostics = controller.solve(
            data,
            target,
            active,
            rotation,
            backend="ipopt",
        )

    assert diagnostics.feasible
    assert not diagnostics.converged
    assert diagnostics.controller_mode == "ipopt"
    np.testing.assert_allclose(command, limited.q)


def test_benchmark_candidate_logging_does_not_change_published_command(
    tmp_path,
) -> None:
    case = BenchmarkCase(
        scene="Click Bell",
        task=CLICK_BELL_TASK,
        seed=-1,
        instruction="Press the bell",
        maximum_steps=1,
        replan_steps=1,
    )
    action = np.array((1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0))

    def run(enabled: bool) -> dict:
        environment = MuJoCoVLABenchmarkEnvironment(
            BenchmarkEnvironmentConfig(
                output_dir=tmp_path / ("candidate" if enabled else "control"),
                width=64,
                height=48,
                environment_randomization=False,
                record_media=False,
                write_rollout=False,
                evaluate_ipopt_candidates=enabled,
            ),
        )
        try:
            environment.reset(case)
            environment.step(action)
            return environment._frames[0]["optimizer"]
        finally:
            environment.close()

    control = run(False)
    candidate_run = run(True)
    np.testing.assert_allclose(
        candidate_run["joint_target_rad"],
        control["joint_target_rad"],
        atol=1.0e-12,
    )
    assert candidate_run["cost"] == pytest.approx(control["cost"], abs=1.0e-12)
    assert control["ipopt_candidate"] is None

    candidate = candidate_run["ipopt_candidate"]
    assert candidate is not None
    if "error" in candidate:
        assert candidate["error"]["type"] == "IpoptUnavailableError"
        return
    assert candidate["solver_succeeded"]
    assert candidate["validation"]["feasible"]
    assert candidate["joint_distance_to_published_rad"] < 1.0e-6
