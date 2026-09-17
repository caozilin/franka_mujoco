from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tasktol.control.dls import TargetPose
from tasktol.geometry import rotation_matrix
from tasktol.tasks.planning.presets import compile_task_actions, PresetTaskExecutor
from tasktol.tasks.planning.types import TaskAction, TaskFrame
from tasktol.tolerance.runtime import (
    advance_reference_pose,
    solve_stage_relative_target,
)
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.state import RotationalToleranceState


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_offline_frames_compile_to_exact_base_left_increments() -> None:
    initial_position = np.array((0.3, 0.0, 0.5))
    initial_rotation = rotation_matrix(np.array((0.4, -0.2, 0.1)))
    frames = [
        TaskFrame(
            np.array((0.32, -0.01, 0.52)),
            rotation_matrix(np.array((-0.1, 0.3, 0.2))) @ initial_rotation,
            False,
            "move",
        ),
        TaskFrame(
            np.array((0.35, 0.02, 0.48)),
            rotation_matrix(np.array((0.2, -0.1, 0.25))),
            True,
            "grasp",
        ),
    ]
    actions = compile_task_actions(
        frames, initial_position, initial_rotation,
    )
    position = initial_position.copy()
    rotation = initial_rotation.copy()
    for action, frame in zip(actions, frames, strict=True):
        position, rotation = advance_reference_pose(
            position, rotation, action.value,
        )
        np.testing.assert_allclose(position, frame.position, atol=1e-12)
        np.testing.assert_allclose(rotation, frame.rotation, atol=1e-12)
    assert not hasattr(actions[0], "rotation_in_base")


def test_base_post_rotation_is_invariant_to_pregrasp_release() -> None:
    object_at_grasp = rotation_matrix(np.array((0.1, -0.3, 0.2)))
    nominal_gripper = rotation_matrix(np.array((0.5, 0.2, -0.1)))
    pregrasp_release = rotation_matrix(np.array((0.2, 0.0, 0.0)))
    actual_gripper = pregrasp_release @ nominal_gripper
    object_in_gripper = actual_gripper.T @ object_at_grasp

    base_post_rotation = rotation_matrix(np.array((-0.4, 0.25, 0.3)))
    final_gripper = base_post_rotation @ actual_gripper
    final_object = final_gripper @ object_in_gripper

    np.testing.assert_allclose(
        final_object,
        base_post_rotation @ object_at_grasp,
        atol=1e-12,
    )


def test_stage_reference_transports_noncommuting_handoff_as_one_rigid_body() -> None:
    nominal_gripper = rotation_matrix(np.array((0.0, 0.35, 0.0)))
    pregrasp_release = rotation_matrix(np.array((0.25, 0.0, 0.0)))
    actual_gripper = pregrasp_release @ nominal_gripper
    object_at_grasp = rotation_matrix(np.array((0.1, -0.3, 0.2)))
    object_in_gripper = actual_gripper.T @ object_at_grasp

    state = RotationReleaseState()
    state.begin_stage(
        ("adjust_bottle", "postgrasp"),
        optimized_rotation=actual_gripper,
        nominal_rotation=nominal_gripper,
    )
    base_post_rotation = rotation_matrix(np.array((0.0, 0.0, -0.6)))
    current_nominal = base_post_rotation @ nominal_gripper
    step = state.prepare_cycle(
        current_nominal,
        np.eye(3),
        np.zeros(3, dtype=bool),
        np.zeros(3),
        np.zeros(3),
    )

    expected_gripper = base_post_rotation @ actual_gripper
    old_fixed_offset_result = pregrasp_release @ current_nominal
    assert not np.allclose(expected_gripper, old_fixed_offset_result)
    np.testing.assert_allclose(
        step.stage_reference_rotation(), expected_gripper, atol=1e-12,
    )
    np.testing.assert_allclose(
        step.stage_reference_rotation() @ object_in_gripper,
        base_post_rotation @ object_at_grasp,
        atol=1e-12,
    )


def test_rate_scaled_actions_compose_in_base_left_order() -> None:
    first = TaskAction(
        np.array((0.01, 0.0, 0.0, 0.2, -0.1, 0.0, -1.0)),
        "move", "",
    )
    second = TaskAction(
        np.array((0.0, 0.02, 0.0, -0.1, 0.05, 0.3, 1.0)),
        "move", "",
    )
    merged = PresetTaskExecutor._merge_actions([first, second])
    np.testing.assert_allclose(merged[:3], first.value[:3] + second.value[:3])
    np.testing.assert_allclose(
        rotation_matrix(merged[3:6]),
        rotation_matrix(second.value[3:6])
        @ rotation_matrix(first.value[3:6]),
        atol=1e-12,
    )


def test_reference_pose_accepts_only_base_frame_rotation() -> None:
    position = np.array((0.3, -0.1, 0.5))
    rotation = rotation_matrix(np.array((0.4, -0.2, 0.1)))
    action = np.array((0.02, 0.03, -0.01, -0.1, 0.15, 0.05, 1.0))
    delta = rotation_matrix(action[3:6])

    base_position, base_rotation = advance_reference_pose(
        position, rotation, action,
    )

    np.testing.assert_allclose(base_position, position + action[:3])
    np.testing.assert_allclose(base_rotation, delta @ rotation)

    # A tool-frame source is converted at the input boundary; the base-only
    # runtime still left-multiplies and produces the same physical increment.
    tool_action = action.copy()
    converted = tool_action.copy()
    converted[3:6] = rotation @ tool_action[3:6]
    _, converted_rotation = advance_reference_pose(
        position, rotation, converted,
    )
    np.testing.assert_allclose(
        converted_rotation,
        rotation @ rotation_matrix(tool_action[3:6]),
    )


def test_execution_paths_do_not_reanchor_to_absolute_planner_frames() -> None:
    execution_paths = (
        "benchmark_optimized_trajectories.py",
        "benchmark_preset_controllers.py",
        "tasktol/benchmark/environment.py",
        "tasktol/counterfactual/runner.py",
        "tasktol/data/collector.py",
        "tasktol/teleop/app.py",
    )
    for relative_path in execution_paths:
        source = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        assert "advance_reference_pose" in source, relative_path
        assert "target.rotation = frames[" not in source, relative_path
        assert "target.rotation = preset_task.frames[" not in source, relative_path
        assert "task_action.rotation_in_base" not in source, relative_path
        assert "future_action.rotation_in_base" not in source, relative_path
        assert "action.rotation_in_base" not in source, relative_path

    # All tolerance-aware simulation paths share the same atomic subtask
    # rebase instead of spelling their own nominal/release reset sequence.
    teleop_source = (PROJECT_ROOT / "tasktol/teleop/app.py").read_text(
        encoding="utf-8",
    )
    benchmark_source = (
        PROJECT_ROOT / "tasktol/benchmark/environment.py"
    ).read_text(encoding="utf-8")
    counterfactual_source = (
        PROJECT_ROOT / "tasktol/counterfactual/runner.py"
    ).read_text(encoding="utf-8")
    for source in (
        teleop_source,
        benchmark_source,
        counterfactual_source,
    ):
        assert "rebase_rotation_subtask(" in source
        assert "solve_stage_relative_target(" in source
        assert "clear_entry_offset" not in source

    shared_backend_source = (
        PROJECT_ROOT / "tasktol/tolerance/runtime.py"
    ).read_text(encoding="utf-8")
    assert "release_state.prepare_cycle(" in shared_backend_source
    assert "release_state.commit(" in shared_backend_source


def test_candidate_and_published_solver_share_one_frozen_release_step() -> None:
    events: list[tuple[str, object]] = []

    class Controller:
        def set_axis_task(self, _axis: int, _task: object) -> None:
            return None

        def solve(self, *_args: object, rotation_release_step=None, **_kwargs):
            events.append(("published", rotation_release_step))
            return np.zeros(7), SimpleNamespace(feasible=False)

    tolerance = RotationalToleranceState(
        ranged=np.array((True, False, True)),
    )
    release_state = RotationReleaseState()
    active_dofs = np.ones(6, dtype=bool)

    def evaluate_candidate(step) -> None:
        events.append(("candidate", step))

    result = solve_stage_relative_target(
        Controller(),
        object(),
        TargetPose(np.zeros(3), np.eye(3)),
        tolerance,
        release_state,
        active_dofs,
        candidate_evaluator=evaluate_candidate,
    )

    assert [name for name, _ in events] == ["candidate", "published"]
    assert events[0][1] is events[1][1] is result[-1]
    np.testing.assert_array_equal(
        active_dofs,
        np.array((True, True, True, False, True, False)),
    )
