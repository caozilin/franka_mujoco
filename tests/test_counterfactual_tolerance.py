"""Counterfactual stage-target construction and integer search checks."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from tasktol.counterfactual.intervention import (
    build_counterfactual_plan,
    build_joint_counterfactual_plan,
)
from tasktol.counterfactual.kinematic import (
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from tasktol.counterfactual.runner import CounterfactualTrialResult
from tasktol.counterfactual.runner import CounterfactualTrialSpec
from tasktol.counterfactual.replay_cases import select_replay_cases
from tasktol.counterfactual.search import (
    CounterfactualSearchConfig,
    integer_boundary_search,
    search_task_tolerance,
)
from tasktol.geometry import rotation_error_in_frame
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    ROTATE_KNOB_TASK,
)
from tasktol.tasks.planning.types import TaskFrame


def _frame(closed: bool, phase: str) -> TaskFrame:
    return TaskFrame(np.zeros(3), np.eye(3), closed, phase)


def test_rotate_knob_search_postgrasp_mask_is_zero() -> None:
    config = CounterfactualSearchConfig(
        scene="Rotate Knob",
        task=ROTATE_KNOB_TASK,
    )
    assert config.stage_rotation_masks == (
        (0, 1, 0),
        (0, 0, 0),
    )


def test_lowest_failure_triggers_five_degree_fallback() -> None:
    """When the middle and lowest discrete candidates both fail, the search
    must probe a 5 deg fallback before collapsing the bound to zero.
    """

    seen_angles: list[int] = []

    def fake_trial(spec: CounterfactualTrialSpec) -> CounterfactualTrialResult:
        seen_angles.append(spec.angle_deg)
        # Baseline (0 deg, no perturbation) must succeed; only the 5 deg
        # fallback passes; every other angle fails.
        success = spec.angle_deg == 0 or spec.angle_deg == 5
        return CounterfactualTrialResult(
            spec=spec,
            success=success,
            task_success=success,
            target_reached=success,
            termination_reason="success" if success else "placement_failed",
            target_rotation_error_deg=0.5,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={"success": success},
            trajectory_kinematics=TrajectoryKinematicMetrics(
                samples=1,
                mean_position_error_m=1.0 if success else 100.0,
            ).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(
                CounterfactualSearchConfig(
                    task=BALL_TO_PLATE_TASK,
                    trials_per_value=1,
                    sqp_evaluation_trials=1,
                    minimum_success_rate=0.5,
                    axis_candidate_angles_deg=(
                        (10, 20, 30),
                        (10, 20, 30),
                        (10, 20, 30),
                    ),
                    stage_rotation_masks=((1, 1, 1), (1, 1, 1)),
                    workers=1,
                    output_dir=Path(temporary),
                ),
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        # 5 deg was probed at least once (per axis x direction = 6 times).
        assert 5 in seen_angles, seen_angles
        # The 10/20 probes were also run, in addition to 5.
        assert 20 in seen_angles
        assert 10 in seen_angles
        # The fallback kept the bound at 5 instead of collapsing to 0.
        for stage in ("pregrasp", "postgrasp"):
            for axis in ("x", "y", "z"):
                neg = payload["signed_boundaries_deg"][stage][axis]["negative"]
                pos = payload["signed_boundaries_deg"][stage][axis]["positive"]
                assert neg == 5, (stage, axis, neg)
                assert pos == 5, (stage, axis, pos)


def test_five_degree_fallback_failure_collapses_to_zero() -> None:
    """When middle, lowest, and 5 deg fallback all fail, the bound must
    collapse to zero so the tolerance state can fold the task to SPECIFIC.
    """

    def fake_trial(spec: CounterfactualTrialSpec) -> CounterfactualTrialResult:
        # Baseline (0 deg) must succeed; everything else fails so the
        # boundary search is forced all the way through the 5 deg
        # fallback before declaring the bound unsuppressible.
        success = spec.angle_deg == 0
        return CounterfactualTrialResult(
            spec=spec,
            success=success,
            task_success=success,
            target_reached=success,
            termination_reason="success" if success else "placement_failed",
            target_rotation_error_deg=0.5,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={"success": success},
            trajectory_kinematics=TrajectoryKinematicMetrics(
                samples=1,
                mean_position_error_m=1.0 if success else 100.0,
            ).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(
                CounterfactualSearchConfig(
                    task=BALL_TO_PLATE_TASK,
                    trials_per_value=1,
                    sqp_evaluation_trials=1,
                    minimum_success_rate=0.5,
                    axis_candidate_angles_deg=(
                        (10, 20, 30),
                        (10, 20, 30),
                        (10, 20, 30),
                    ),
                    stage_rotation_masks=((1, 1, 1), (1, 1, 1)),
                    workers=1,
                    output_dir=Path(temporary),
                ),
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        for stage in ("pregrasp", "postgrasp"):
            for axis in ("x", "y", "z"):
                assert payload["signed_boundaries_deg"][stage][axis]["negative"] == 0
                assert payload["signed_boundaries_deg"][stage][axis]["positive"] == 0
                assert payload["symmetric_rotation_tolerance_deg"][stage][
                    {"x": 0, "y": 1, "z": 2}[axis]
                ] == 0


def run_checks() -> None:
    assert CounterfactualSearchConfig().axis_candidate_angles_deg == (
        (10, 20, 30),
        (10, 20, 30),
        (15, 30, 45),
    )
    assert CounterfactualSearchConfig().workers == 10
    bottle_config = CounterfactualSearchConfig(
        scene="Adjust Bottle",
        task=ADJUST_BOTTLE_TASK,
    )
    assert bottle_config.stage_rotation_masks == (
        (1, 1, 0),
        (0, 0, 1),
    )
    ball_config = CounterfactualSearchConfig(task=BALL_TO_PLATE_TASK)
    assert ball_config.stage_rotation_masks == (
        (1, 1, 1),
        (1, 1, 1),
    )
    knob_config = CounterfactualSearchConfig(
        scene="Rotate Knob",
        task=ROTATE_KNOB_TASK,
    )
    assert knob_config.stage_rotation_masks == (
        (0, 1, 0),
        (0, 0, 0),
    )
    assert bottle_config.output_dir == Path(
        "datasets/panda/adjust_bottle_stand_up_the_fallen_bottle",
    )
    frames = (
        _frame(False, "Move above block"),
        _frame(False, "Descend to block"),
        _frame(True, "Close gripper"),
        _frame(True, "Close gripper"),
        _frame(True, "Lift block"),
        _frame(True, "Lower into plate"),
        _frame(False, "Release block"),
    )

    pre = build_counterfactual_plan(
        frames, "pregrasp", "y", math.radians(30.0),
    )
    np.testing.assert_allclose(pre.frames[0].rotation, np.eye(3))
    for index in range(pre.pregrasp_endpoint_index, len(frames)):
        np.testing.assert_allclose(
            pre.frames[index].rotation,
            pre.counterfactual_target_rotation,
            atol=1e-12,
        )
    pre_error = rotation_error_in_frame(
        pre.counterfactual_target_rotation,
        pre.nominal_target_rotation,
        pre.tolerance_frame_rotation,
    )
    np.testing.assert_allclose(pre_error, (0.0, math.radians(30.0), 0.0))
    assert pre.verification_index == 3

    post = build_counterfactual_plan(
        frames, "postgrasp", "z", math.radians(-45.0),
    )
    for index in range(post.postgrasp_start_index + 1):
        np.testing.assert_allclose(post.frames[index].rotation, np.eye(3))
    np.testing.assert_allclose(
        post.frames[post.postgrasp_endpoint_index].rotation,
        post.counterfactual_target_rotation,
    )
    np.testing.assert_allclose(
        post.frames[-1].rotation,
        post.counterfactual_target_rotation,
    )
    post_error = rotation_error_in_frame(
        post.counterfactual_target_rotation,
        post.nominal_target_rotation,
        post.tolerance_frame_rotation,
    )
    np.testing.assert_allclose(post_error, (0.0, 0.0, math.radians(-45.0)))

    joint = build_joint_counterfactual_plan(
        frames,
        {
            "pregrasp": np.radians((0.0, 30.0, 0.0)),
            "postgrasp": np.radians((0.0, 0.0, -45.0)),
        },
    )
    assert joint.stage == "joint"
    assert len(joint.interventions) == 2
    for intervention in joint.interventions:
        np.testing.assert_allclose(
            joint.frames[intervention.endpoint_index].rotation,
            intervention.counterfactual_target_rotation,
            atol=1e-12,
        )

    evaluated: list[int] = []

    def passes(angle: int) -> bool:
        evaluated.append(angle)
        return angle <= 37

    assert integer_boundary_search(passes) == 37
    assert len(evaluated) <= 7
    assert integer_boundary_search(lambda _angle: False) == 0
    assert integer_boundary_search(lambda _angle: True) == 90

    nominal_metrics = TrajectoryKinematicMetrics(
        samples=10,
        mean_position_error_m=0.01,
        mean_rotation_error_rad=0.02,
        mean_joint_velocity_rad_s=1.0,
        mean_joint_acceleration_rad_s2=2.0,
        mean_joint_jerk_rad_s3=3.0,
        mean_manipulability=0.5,
        total_joint_movement_rad=4.0,
    )
    neutral = compare_trajectory_kinematics(nominal_metrics, nominal_metrics)
    assert math.isclose(neutral.weighted_loss_ratio, 1.0)
    degraded = compare_trajectory_kinematics(
        nominal_metrics,
        TrajectoryKinematicMetrics(
            samples=10,
            mean_position_error_m=0.02,
            mean_rotation_error_rad=0.04,
            mean_joint_velocity_rad_s=2.0,
            mean_joint_acceleration_rad_s2=4.0,
            mean_manipulability=0.25,
            mean_joint_movement_rad=8.0,
        ),
    )
    assert math.isclose(degraded.weighted_loss_ratio, 2.0)

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        def fake_trial(spec):
            vector_values = (
                *spec.pregrasp_rotation_vector_deg,
                *spec.postgrasp_rotation_vector_deg,
            )
            sqp_mode = spec.controller_mode != "ranged"
            success = (
                max((abs(value) for value in vector_values), default=0.0) <= 2
                if any(vector_values)
                else spec.angle_deg <= 2
            )
            evaluation = {"success": success}
            if sqp_mode:
                evaluation.update({
                    "sqp_release_signs": {
                        "pregrasp": [0, -1, 0],
                        "postgrasp": [0, 0, 1],
                    },
                    "sqp_release_extrema_deg": {
                        "pregrasp": [0.0, -0.5, 0.0],
                        "postgrasp": [0.0, 0.0, 0.25],
                    },
                    "sqp_endpoint_release_deg": {
                        "pregrasp": [0.0, -0.4, 0.0],
                        "postgrasp": [0.0, 0.0, 0.2],
                    },
                    "sqp_zero_release_fallback_axes": {
                        "pregrasp": [False, False, False],
                        "postgrasp": [False, False, False],
                    },
                })
            return CounterfactualTrialResult(
                spec=spec,
                success=success,
                task_success=success,
                target_reached=True,
                termination_reason="success" if success else "placement_failed",
                target_rotation_error_deg=0.5,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation=evaluation,
                trajectory_kinematics=TrajectoryKinematicMetrics(
                    samples=1,
                    mean_position_error_m=(
                        1.0 if spec.angle_deg == 0 else 100.0
                    ),
                ).as_dict(),
            )

        output = Path(temporary)
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(
                CounterfactualSearchConfig(
                    task=BALL_TO_PLATE_TASK,
                    trials_per_value=1,
                    sqp_evaluation_trials=1,
                    minimum_success_rate=0.5,
                    axis_candidate_angles_deg=(
                        (1, 2, 3),
                        (1, 2, 3),
                        (1, 2, 3),
                    ),
                    workers=1,
                    output_dir=output,
                ),
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        assert payload["symmetric_rotation_tolerance_deg"] == {
            "pregrasp": [2, 2, 2],
            "postgrasp": [2, 2, 2],
        }
        assert payload["stage_rotation_masks"] == {
            "pregrasp": [1, 1, 1],
            "postgrasp": [1, 1, 1],
        }
        assert payload["schema_version"] == "9.0"
        assert payload["search"]["seed_panels_disjoint"]
        assert set(payload["search"]["case_seeds"]).isdisjoint(
            payload["search"]["sqp_evaluation_seeds"],
        )
        assert payload["signed_boundaries_deg"] == {
            stage: {
                axis: {"negative": 2, "positive": 2}
                for axis in ("x", "y", "z")
            }
            for stage in ("pregrasp", "postgrasp")
        }
        assert not payload["single_axis_kinematic_metrics_in_pass_criterion"]
        assert payload["full_task_joint_validation"] == "removed"
        assert payload["sqp_rollouts_per_seed"] == 1
        assert payload["sqp_rollout_passed"]
        assert payload["sqp_rollout_successes"] == 1
        assert len(payload["sqp_rollout_log"]) == 1
        assert payload["evaluation_rollouts_per_seed"] == 4
        matrix = payload["controller_tolerance_evaluation"]
        for controller in ("ranged_ik", "sqp"):
            for tolerance in ("specific", "release"):
                assert matrix[controller][tolerance]["successes"] == 1
                assert len(matrix[controller][tolerance]["rollouts"]) == 1
        assert (output / "counterfactual_trials.jsonl").exists()

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        cache_path = Path(temporary) / "counterfactual_trials.jsonl"
        records = []
        for pre_sign, post_sign in product((-1, 1), repeat=2):
            for magnitude, success in ((2, True), (3, False)):
                spec = CounterfactualTrialSpec(
                    seed=7,
                    stage="joint",
                    axis="vector",
                    angle_deg=0,
                    pregrasp_rotation_vector_deg=(
                        0, pre_sign * magnitude, 0,
                    ),
                    postgrasp_rotation_vector_deg=(
                        0, 0, post_sign * magnitude,
                    ),
                )
                records.append({
                    "spec": asdict(spec),
                    "success": success,
                })
        cache_path.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )
        annotation = {
            "scene": "Blocks",
            "task": "Blue block -> plate",
            "robot_uid": "panda",
            "signed_boundaries_deg": {
                stage: {
                    axis: {"negative": 0, "positive": 0}
                    for axis in ("x", "y", "z")
                }
                for stage in ("pregrasp", "postgrasp")
            },
            "stage_rotation_masks": {
                "pregrasp": [0, 0, 0],
                "postgrasp": [0, 0, 0],
            },
            "same_stage_joint_rotation_tolerance_deg": {
                "pregrasp": [0, 2, 0],
                "postgrasp": [0, 0, 2],
            },
            "symmetric_rotation_tolerance_deg": {
                "pregrasp": [0, 2, 0],
                "postgrasp": [0, 0, 2],
            },
        }
        replay_cases, unavailable = select_replay_cases(
            annotation, cache_path,
        )
        cross = [
            case for case in replay_cases
            if case.category == "cross_stage_joint"
        ]
        assert len(cross) == 8
        assert sum(case.expected_success for case in cross) == 4
        assert sum(not case.expected_success for case in cross) == 4
        assert not [
            item for item in unavailable
            if item["category"] == "cross_stage_joint"
        ]


if __name__ == "__main__":
    run_checks()
    print("Counterfactual tolerance checks passed")
