from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.control.pose import TargetPose
from tasktol.control.ipopt import (
    ConstraintValues,
    IpoptAdapter,
    IpoptIK,
    IpoptSettings,
    IpoptUnavailableError,
    validate_candidate,
)
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home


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
        np.array((0.5, 0.5)), np.zeros(2), np.ones(2),
        _constraints(np.array((0.5, 0.5))),
        position_tolerance=1.0e-8,
        rotation_tolerance=1.0e-8,
        inequality_tolerance=1.0e-8,
    )
    assert feasible.feasible

    infeasible = validate_candidate(
        np.array((0.1, 0.9)), np.zeros(2), np.ones(2),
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
    gradient = lambda q: np.array((
        2.0 * (q[0] - 0.25), 2.0 * (q[1] - 0.75),
    ))
    try:
        result = adapter.solve(
            objective, gradient, _constraints, _jacobian,
            np.array((0.5, 0.5)), np.zeros(2), np.ones(2),
            position_tolerance=1.0e-7,
            rotation_tolerance=1.0e-7,
            inequality_tolerance=1.0e-7,
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))
    assert result.solver_succeeded
    assert result.validation.feasible
    assert result.q == pytest.approx(np.array((0.25, 0.75)), abs=1.0e-5)


def test_ipopt_disables_bound_relaxation_for_bound_aware_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, object] = {}

    class FakeProblem:
        def __init__(self, **kwargs) -> None:
            self.callbacks = kwargs["problem_obj"]
            self.lower = np.asarray(kwargs["lb"], dtype=float)

        def add_option(self, name: str, value: object) -> None:
            options[name] = value

        def solve(self, seed: np.ndarray):
            probe = self.lower.copy()
            if options.get("bound_relax_factor") != 0.0:
                probe[0] = np.nextafter(probe[0], -np.inf)
            self.callbacks.gradient(probe)
            return seed.copy(), {
                "status": 0,
                "status_msg": "Solve succeeded",
                "obj_val": 0.0,
            }

    class FakeCyipopt:
        Problem = FakeProblem

    monkeypatch.setattr(
        IpoptAdapter,
        "_load_cyipopt",
        staticmethod(lambda: FakeCyipopt),
    )

    lower = np.zeros(2)
    upper = np.ones(2)

    def bound_checked_gradient(q: np.ndarray) -> np.ndarray:
        if np.any(q < lower) or np.any(q > upper):
            raise ValueError("gradient evaluated outside physical bounds")
        return np.zeros_like(q)

    result = IpoptAdapter().solve(
        lambda _q: 0.0,
        bound_checked_gradient,
        _constraints,
        _jacobian,
        np.array((0.5, 0.5)),
        lower,
        upper,
        position_tolerance=1.0,
        rotation_tolerance=1.0,
        inequality_tolerance=1.0,
    )

    assert options["bound_relax_factor"] == 0.0
    assert result.validation.feasible


def test_single_step_ipopt_commits_feasible_direct_joint_solution() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(
        model,
        handles,
        IpoptSettings(max_iterations=30, max_cpu_time_s=1.0),
        ObjectiveSettings.delta_q_squared_only(),
    )
    original_qpos = data.qpos.copy()
    try:
        command, diagnostics = controller.solve(
            data,
            TargetPose(position + np.array((1.0e-3, 0.0, 0.0)), rotation),
            np.ones(6, dtype=bool),
            rotation,
        )
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    assert diagnostics.controller_mode == "ipopt"
    assert diagnostics.feasible
    np.testing.assert_allclose(controller._xopt, command)
    np.testing.assert_allclose(data.qpos, original_qpos)


def test_single_step_ipopt_respects_rotation_tolerance() -> None:
    model = load_scene_model("Blocks")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(
        model,
        handles,
        IpoptSettings(max_iterations=40, max_cpu_time_s=1.0),
        ObjectiveSettings.delta_q_squared_only(),
    )
    controller.set_axis_task(
        3, AxisTask(TaskKind.FLAT_RANGE, lower=-0.02, upper=0.02),
    )
    target = TargetPose(
        position,
        rotation @ rotation_matrix(np.array((0.08, 0.0, 0.0))),
    )
    active = np.array((True, True, True, False, True, True))
    try:
        command, diagnostics = controller.solve(data, target, active, rotation)
    except IpoptUnavailableError as error:
        pytest.skip(str(error))

    state = controller.kinematics.evaluate(
        command, include_manipulability=False, include_link_points=False,
    )
    error = controller.kinematics.pose_error(
        state, target.position, target.rotation, rotation,
    )
    assert diagnostics.feasible, diagnostics.status
    assert -0.020001 <= error[3] <= 0.020001
    assert np.max(np.abs(error[:3])) <= 1.0e-5
    assert np.max(np.abs(error[4:])) <= 1.0e-4
