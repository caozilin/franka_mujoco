from __future__ import annotations

from pathlib import Path

import numpy as np

from tasktol.geometry import rotation_matrix
from tasktol.tasks.planning.presets import compile_task_actions, PresetTaskExecutor
from tasktol.tasks.planning.types import TaskAction, TaskFrame
from tasktol.tolerance.runtime import (
    advance_reference_pose,
    project_rotation_cycle_target,
)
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


def test_released_reference_is_the_origin_of_the_next_increment() -> None:
    identity = np.eye(3)
    tolerance = RotationalToleranceState(target=identity, frame=identity)
    tolerance.ranged = np.array((True, False, False))
    tolerance.limits = np.radians((5.0, 30.0, 30.0))
    tolerance.negative_limits = tolerance.limits.copy()
    tolerance.positive_limits = tolerance.limits.copy()

    first_action = np.array((0.01, 0.0, 0.0, 0.0, 0.0, 0.1))
    nominal_position, nominal_rotation = advance_reference_pose(
        np.zeros(3),
        identity,
        first_action,
        tolerance=tolerance,
        dt=0.1,
    )
    # The optimizer has an x release beyond the trigger limit and a Specific
    # y residual. Only x is retained, without clipping it back to the limit.
    optimized_rotation = rotation_matrix(np.array((0.2, 0.12, 0.0))) @ nominal_rotation
    released_rotation, release = project_rotation_cycle_target(
        tolerance, nominal_rotation, optimized_rotation,
    )
    assert release[0] > tolerance.positive_limits[0]
    np.testing.assert_allclose(release[1:], np.zeros(2), atol=1e-12)

    second_action = np.array((0.0, 0.02, 0.0, 0.0, -0.08, 0.0))
    next_position, next_rotation = advance_reference_pose(
        nominal_position,
        released_rotation,
        second_action,
        tolerance=tolerance,
        dt=0.1,
    )
    np.testing.assert_allclose(next_position, nominal_position + second_action[:3])
    np.testing.assert_allclose(
        next_rotation,
        rotation_matrix(second_action[3:6]) @ released_rotation,
        atol=1e-12,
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

    # Stage handoff observes the accepted pose for Q_s/telemetry but must not
    # replace the independent action-integrated nominal branch.
    teleop_source = (PROJECT_ROOT / "tasktol/teleop/app.py").read_text(
        encoding="utf-8",
    )
    benchmark_source = (
        PROJECT_ROOT / "tasktol/benchmark/environment.py"
    ).read_text(encoding="utf-8")
    assert "target.rotation = handoff_rotation.copy()" not in teleop_source
    assert "self.target.rotation = handoff_rotation.copy()" not in benchmark_source
