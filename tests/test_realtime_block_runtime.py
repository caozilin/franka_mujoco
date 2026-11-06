from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tasks.planning.types import TaskAction
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_REALTIME_NOMINAL
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import preset_stage_lookahead, solve_stage_relative_target
from tasktol.tolerance.state import RotationalToleranceState


def _setup():
    model = load_scene_model('Blocks', 'panda')
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    position, rotation = ee_pose(data, handles)
    controller = IpoptIK(model, handles, IpoptSettings(max_iterations=100, max_cpu_time_s=2.0))
    release = RotationReleaseState(rotation_for_joint=lambda q: controller.kinematics.evaluate(q).rotation)
    release.begin_stage('pre', optimized_rotation=rotation, nominal_rotation=rotation)
    tolerance = RotationalToleranceState(ranged=np.array((False, True, False)))
    return model, data, handles, controller, release, tolerance, TargetPose(position, rotation)


def test_lookahead_stops_at_gripper_phase_boundary():
    def action(closed, label):
        return TaskAction(np.array((0.001, 0, 0, 0, 0, 0, 1 if closed else -1)), label, '')
    actions = (action(False, 'move'), action(True, 'close gripper'), action(True, 'lift'))
    executor = SimpleNamespace(actions=actions, index=0, peek_rate_scaled_trajectory_actions=lambda speed, limit: actions[:limit])
    preview = preset_stage_lookahead(executor, 1.0, ManipulationPhase.PREGRASP, 10)
    assert len(preview) == 1
    np.testing.assert_array_equal(preview[0], actions[0].value)
    assert preset_stage_lookahead(executor, 1.0, ManipulationPhase.PREGRASP, 1) == ()


def test_lookahead_does_not_predict_settling_or_use_action_names():
    actions = tuple(TaskAction(
        np.array((0.001, 0, 0, 0, 0, 0, 1)), label, '',
    ) for label in ('Close gripper', 'Lift object'))
    executor = SimpleNamespace(
        peek_rate_scaled_trajectory_actions=lambda speed, limit: actions[:limit],
    )
    assert preset_stage_lookahead(executor, 1.0, ManipulationPhase.GRASP, 10) == ()
    assert preset_stage_lookahead(executor, 1.0, ManipulationPhase.RELEASE, 10) == ()
    preview = preset_stage_lookahead(executor, 1.0, ManipulationPhase.POSTGRASP, 10)
    assert len(preview) == 2


def test_h10_solves_once_then_executes_all_knots_without_replanning():
    _, data, handles, controller, release, tolerance, target = _setup()
    original_target = deepcopy(target)
    original_intent = tolerance._intent_signed.copy()
    future = tuple(np.array((0.0002, 0, 0, 0, 0.001, 0, -1)) for _ in range(9))
    command, diagnostics, _, mask, step = solve_stage_relative_target(
        controller, data, target, tolerance, release, np.ones(6, dtype=bool),
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL, future_actions=future,
    )
    assert diagnostics.feasible, diagnostics.status
    assert diagnostics.controller_mode == 'ipopt_block'
    assert controller._block_plan.shape == (10, handles.spec.arm_dof)
    np.testing.assert_allclose(command, controller._block_plan[0])
    np.testing.assert_allclose(controller._xopt, command)
    np.testing.assert_allclose(target.position, original_target.position)
    np.testing.assert_allclose(target.rotation, original_target.rotation)
    np.testing.assert_allclose(tolerance._intent_signed, original_intent)
    np.testing.assert_array_equal(mask, (False, True, False))
    assert np.max(np.abs(step.stage_relative_coordinates(release.accepted_rotation)[[0, 2]])) < controller.settings.rotation_tolerance
    from tasktol.tolerance.runtime import advance_reference_pose
    accepted_plan = controller._pending_block_plan.copy()
    for index, action in enumerate(future, 1):
        target.position, target.rotation = advance_reference_pose(
            target.position, target.rotation, action, tolerance=tolerance, dt=0.1,
        )
        command, diagnostics, *_ = solve_stage_relative_target(
            controller, data, target, tolerance, release, np.ones(6, dtype=bool),
            tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
        )
        assert not diagnostics.solver_called
        assert diagnostics.iterations == 0
        assert diagnostics.block_knot_index == index
        assert diagnostics.feasible
        np.testing.assert_allclose(command, accepted_plan[index])
    assert not controller.has_pending_block


def test_block_release_constraints_match_single_including_effective_bounds():
    model, data, handles, controller, release, tolerance, target = _setup()
    release.accepted_rotation = rotation_matrix(np.array((0.0, 0.7, 0.0))) @ target.rotation
    _, _, _, _, step = solve_stage_relative_target(
        controller, data, target, tolerance, release, np.ones(6, dtype=bool),
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    )
    q = data.qpos[handles.qpos_ids].copy()
    tasks = controller._resolve_axis_tasks(np.ones(6, dtype=bool))
    single, single_jac = controller._constraint_values_and_jacobian(q, target, tasks, None, step)
    block = BlockSQPIK(model, handles, BlockSQPSettings(1), ObjectiveSettings.delta_q_squared_only())
    values, jac = block._constraints(q, (target,), (tasks,), (step.tolerance_frame,), (None,), jacobian=True, rotation_release_steps=(step,))
    np.testing.assert_allclose(values.equality, single.equality)
    np.testing.assert_allclose(values.inequality, single.inequality)
    np.testing.assert_allclose(jac[0], single_jac[0])
    np.testing.assert_allclose(jac[1], single_jac[1])


def test_zero_pre_rx_changes_oracle_descriptor_without_changing_post_or_source(tmp_path):
    from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
    bounds = np.radians((30, 30, 30, 30, 0, 0))
    stage = SimpleNamespace(
        rotation=SimpleNamespace(target_rotation_vector_base_rad=np.zeros(3), rotation_tolerance_bounds_rad=bounds),
        target_position_m=np.zeros(3),
    )
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(output_dir=tmp_path, oracle_pre_rx_limit_rad=0.0))
    environment._ground_truth_stage_plan = SimpleNamespace(subtasks=[object()], stable_stage=lambda phase, index: stage)
    environment._active_subtask_index = 0
    pre = environment._task_tolerance_ground_truth_record(ManipulationPhase.PREGRASP)
    post = environment._task_tolerance_ground_truth_record(ManipulationPhase.POSTGRASP)
    np.testing.assert_allclose(pre['rotation_tolerance_rad'][:2], (0, 0))
    np.testing.assert_allclose(pre['rotation_tolerance_rad'][2:], bounds[2:])
    np.testing.assert_allclose(post['rotation_tolerance_rad'], bounds)
    np.testing.assert_allclose(bounds[:2], np.radians((30, 30)))


def test_rejected_block_holds_command_and_does_not_commit_release(monkeypatch):
    _, data, handles, controller, release, tolerance, target = _setup()
    q = data.qpos[handles.qpos_ids].copy()
    accepted_rotation = release.accepted_rotation.copy()

    def rejected(self, *args, **kwargs):
        plan = np.repeat((q + 0.001)[None, :], self.settings.horizon, axis=0)
        return plan, SimpleNamespace(
            iterations=20, optimality=1.0, elapsed_ms=95.0, converged=False,
            status='iteration limit', step_succeeded=False, iteration_succeeded=True, feasible=False,
        )

    monkeypatch.setattr(BlockSQPIK, 'solve_epoch', rejected)
    command, diagnostics, *_ = solve_stage_relative_target(
        controller, data, target, tolerance, release, np.ones(6, dtype=bool),
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
        future_actions=(np.zeros(7),) * 9,
    )
    assert not diagnostics.feasible
    assert diagnostics.consecutive_failures == 1
    assert controller._block_plan is None
    np.testing.assert_allclose(command, q)
    np.testing.assert_allclose(controller._xopt, q)
    np.testing.assert_allclose(release.accepted_rotation, accepted_rotation)


def test_warm_start_toggle_only_changes_the_next_complete_block_seed(monkeypatch):
    from tasktol.geometry import rotation_vector
    for warm_start in (True, False):
        _, data, handles, controller, release, tolerance, target = _setup()
        controller.block_warm_start = warm_start
        q = data.qpos[handles.qpos_ids].copy()
        delta = np.full(handles.spec.arm_dof, 0.0001)
        poses = [controller.kinematics.evaluate(q + k * delta) for k in range(1, 21)]
        seeds = []

        def solved(self, block_data, targets, active, frames, initial_plan, **kwargs):
            seeds.append(initial_plan.copy())
            entry = block_data.qpos[handles.qpos_ids].copy()
            plan = entry[None, :] + np.arange(1, 11)[:, None] * delta
            return plan, SimpleNamespace(
                iterations=1, optimality=0.0, elapsed_ms=1.0, converged=True,
                status='success', step_succeeded=True, iteration_succeeded=True, feasible=True,
            )

        monkeypatch.setattr(BlockSQPIK, 'solve_epoch', solved)
        diagnostics = []
        for index, pose in enumerate(poses):
            target.position, target.rotation = pose.position.copy(), pose.rotation.copy()
            future = tuple(np.concatenate((b.position - a.position,
                           rotation_vector(b.rotation @ a.rotation.T), [-1]))
                           for a, b in zip(poses[index:index + 9], poses[index + 1:index + 10]))
            command, diagnostic, *_ = solve_stage_relative_target(
                controller, data, target, tolerance, release, np.ones(6, dtype=bool),
                tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
                future_actions=future,
            )
            diagnostics.append(diagnostic)
            assert diagnostic.feasible
            np.testing.assert_allclose(command, q + (index + 1) * delta, atol=1e-12)
        assert len(seeds) == 2
        assert sum(d.solver_called for d in diagnostics) == 2
        assert [d.block_knot_index for d in diagnostics] == list(range(10)) * 2
        np.testing.assert_allclose(seeds[0], np.repeat(q[None, :], 10, axis=0))
        if warm_start:
            np.testing.assert_allclose(seeds[1], q[None, :] + np.arange(11, 21)[:, None] * delta)
            assert diagnostics[10].block_warm_start_used
            assert diagnostics[10].block_seed_source == 'extrapolated_previous_block'
        else:
            np.testing.assert_allclose(seeds[1], np.repeat((q + 10 * delta)[None, :], 10, axis=0))
            assert not diagnostics[10].block_warm_start_used
            assert controller._block_plan is None
        assert not controller.has_pending_block
        controller.reset()
        assert not controller.has_pending_block
        assert controller._block_plan is None


def test_ui_exposes_block_warm_start_switch(monkeypatch):
    import sys
    from tasktol.teleop.app import parse_args
    monkeypatch.setattr(sys, 'argv', ['main.py', '--preset-horizon', '10', '--no-block-warm-start'])
    args = parse_args()
    assert args.preset_horizon == 10
    assert args.no_block_warm_start


@pytest.mark.parametrize('ema_weight', (0.0, 0.4, 1.7))
@pytest.mark.parametrize('ema_signal', (0.0, 0.45, 1.0))
def test_block_ema_release_loss_and_gradient_match_single_step(ema_weight, ema_signal):
    from tasktol.control.block_sqp import BlockObjective
    from tasktol.tolerance.runtime import configure_rotation_axis_tasks
    _, data, handles, controller, release, tolerance, target = _setup()
    controller.objective_settings = replace(
        ObjectiveSettings.delta_q_squared_only(), squared_delta_q_weight=0.0,
        ema_release_loss_weight=ema_weight,
    )
    tolerance.update_intent(np.array((0.0, 0.02, 0.0)), 0.1)
    _, mask = configure_rotation_axis_tasks(tolerance, (controller,))
    step = release.prepare_cycle(target.rotation, tolerance.frame, mask,
                                 -tolerance.negative_limits, tolerance.positive_limits)
    problem = controller._prepare_single_step_nlp(data, target, np.ones(6, dtype=bool), tolerance.frame, step)
    # Freeze the signal independently of filtering so the public objective
    # contract is checked at both zero and nonzero per-axis EMA weights.
    problem.objective.axis_tasks = tuple(
        replace(task, ema_nominal_action=ema_signal)
        for task in problem.objective.axis_tasks
    )
    block = BlockObjective(
        controller.kinematics, (target,), (problem.objective.axis_tasks,),
        (step.tolerance_frame,), problem.last_command, problem.previous, problem.previous2,
        controller.objective_settings, handles.joint_lower, handles.joint_upper,
        controller.settings.derivative_epsilon, controller.settings.expensive_gradient_refresh_rad,
        rotation_release_steps=(step,),
    )
    q = problem.last_command.copy()
    q[1] += 0.02
    expected, single_parts = problem.objective.evaluate(q, include_breakdown=True)
    actual, block_parts = block.evaluate(q, include_breakdown=True)
    candidate = controller.kinematics.evaluate(q)
    extra_release = step.incremental_release_coordinates(candidate.rotation)
    assert abs(extra_release[1]) > 0
    squared_l2 = ema_weight * ema_signal * extra_release[1] ** 2
    np.testing.assert_allclose(single_parts['pose_4_ema_release'], squared_l2, atol=1e-14)
    np.testing.assert_allclose(expected, squared_l2, atol=1e-14)
    assert block_parts['pose_4_ema_release'] == single_parts['pose_4_ema_release']
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    gradient = problem.objective.gradient(
        q, controller.settings.derivative_epsilon, handles.joint_lower, handles.joint_upper,
        controller.settings.expensive_gradient_refresh_rad,
    )
    np.testing.assert_allclose(block.gradient(q), gradient, rtol=1e-8, atol=1e-10)
    h = 0.0000001
    numerical = np.array([
        (problem.objective.evaluate(q + direction) - problem.objective.evaluate(q - direction)) / (2 * h)
        for direction in np.eye(q.size) * h
    ])
    np.testing.assert_allclose(gradient, numerical, rtol=0.00001, atol=0.000000001)


def test_full_block_rejects_infeasible_future_knots_even_when_first_is_feasible(monkeypatch):
    for first_offset, status_ok, expected_publish in ((0.0, True, False), (0.002, True, False), (0.0, False, False)):
        _, data, handles, controller, release, tolerance, target = _setup()
        q = data.qpos[handles.qpos_ids].copy()
        plan = np.repeat((q + 0.01)[None, :], 10, axis=0)
        plan[0] = q + first_offset

        def solved(self, *args, **kwargs):
            return plan.copy(), SimpleNamespace(
                iterations=20, optimality=1.0, elapsed_ms=95.0, converged=False,
                status='iteration limit' if status_ok else 'numerical failure',
                feasible=False, step_succeeded=False, iteration_succeeded=status_ok,
            )

        monkeypatch.setattr(BlockSQPIK, 'solve_epoch', solved)
        command, diagnostics, *_ = solve_stage_relative_target(
            controller, data, target, tolerance, release, np.ones(6, dtype=bool),
            tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
            future_actions=(np.zeros(7),) * 9,
        )
        assert diagnostics.feasible == expected_publish
        assert diagnostics.block_window_feasible is False
        assert diagnostics.block_first_knot_feasible == (first_offset == 0)
        np.testing.assert_allclose(command, plan[0] if expected_publish else q)


def test_cancel_discards_pending_knots_without_resetting_command_history():
    _, data, _, controller, release, tolerance, target = _setup()
    command, diagnostics, *_ = solve_stage_relative_target(
        controller, data, target, tolerance, release, np.ones(6, dtype=bool),
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
        future_actions=(np.zeros(7),) * 9,
    )
    assert diagnostics.feasible
    assert controller.has_pending_block
    history = controller._previous_state.copy()
    controller.discard_block_plan()
    assert not controller.has_pending_block
    np.testing.assert_allclose(controller._xopt, command)
    np.testing.assert_allclose(controller._previous_state, history)


def test_shared_failure_rule_terminates_invalid_complete_block():
    from tasktol.simulation.preset_runtime import PresetSimulationBackend
    assert PresetSimulationBackend.optimizer_should_abort(SimpleNamespace(
        controller_mode='ipopt_block', feasible=False, consecutive_failures=1,
    ))
    assert not PresetSimulationBackend.optimizer_should_abort(SimpleNamespace(
        controller_mode='ipopt_block', feasible=True, consecutive_failures=0,
    ))
    assert not PresetSimulationBackend.optimizer_should_abort(SimpleNamespace(
        controller_mode='ipopt', feasible=False, consecutive_failures=2,
    ))
    assert PresetSimulationBackend.optimizer_should_abort(SimpleNamespace(
        controller_mode='ipopt', feasible=False, consecutive_failures=3,
    ))
