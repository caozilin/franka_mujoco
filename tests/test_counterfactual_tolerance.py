"""Counterfactual stage-target construction and integer search checks."""

from __future__ import annotations

from dataclasses import asdict, replace
from concurrent.futures import Future
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tasktol.counterfactual.intervention import (
    apply_counterfactual_action_interventions,
    build_counterfactual_plan,
    build_joint_counterfactual_plan,
)
from tasktol.counterfactual.kinematic import (
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from tasktol.counterfactual.runner import (
    _COUNTERFACTUAL_SQP_SETTINGS,
    CounterfactualTrialResult,
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.counterfactual.video import CounterfactualDatasetVideoRecorder
from tasktol.data.collector import _openpi_video_frame
from tasktol.counterfactual.replay_cases import select_replay_cases
from tasktol.counterfactual.search import (
    _dataset_environment_randomization_probability,
    _dataset_episode_records,
    _DatasetEpisodeRecord,
    _dataset_episode_seeds,
    _dataset_tolerance_directory,
    _export_dataset_tolerance_videos,
    _load_trial_cache,
    _NUMERIC_WORKER_THREAD_ENV,
    _single_threaded_numeric_worker_environment,
    CounterfactualSearchConfig,
    integer_boundary_search,
    search_task_tolerance,
)
from tasktol.geometry import rotation_error_in_frame
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
)
from tasktol.tasks.planning.types import TaskFrame
from tasktol.tasks.planning.presets import compile_task_actions


def _frame(closed: bool, phase: str) -> TaskFrame:
    return TaskFrame(np.zeros(3), np.eye(3), closed, phase)


def test_counterfactual_sqp_has_no_wall_clock_deadline() -> None:
    assert _COUNTERFACTUAL_SQP_SETTINGS.max_iterations == 20


def test_optimizer_panel_uses_all_dataset_episode_seeds() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        root = Path(temporary)
        (root / "manifest.json").write_text(json.dumps({
            "episodes": [
                {"episode_index": 2, "seed": 33},
                {"episode_index": 0, "seed": -1},
                {"episode_index": 1, "seed": 22},
            ],
        }), encoding="utf-8")
        assert _dataset_episode_seeds(root) == (-1, 22, 33)


def test_counterfactual_search_reads_dataset_environment_probability() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        root = Path(temporary)
        (root / "manifest.json").write_text(json.dumps({
            "task_metadata_file": "metadata.json",
        }), encoding="utf-8")
        (root / "metadata.json").write_text(json.dumps({
            "collection": {
                "environment_randomization_probability": 0.5,
            },
        }), encoding="utf-8")
        assert _dataset_environment_randomization_probability(root) == 0.5


def test_legacy_trial_spec_defaults_to_nominal_environment() -> None:
    payload = asdict(CounterfactualTrialSpec(seed=123))
    payload.pop("environment_seed")
    restored = CounterfactualTrialSpec(**payload)
    assert restored.seed == 123
    assert restored.environment_seed == -1


def test_cache_keeps_legacy_baseline_but_recomputes_old_nonzero_intervention() -> None:
    def result(angle: int) -> CounterfactualTrialResult:
        return CounterfactualTrialResult(
            spec=CounterfactualTrialSpec(angle_deg=angle),
            success=True,
            task_success=True,
            target_reached=True,
            termination_reason="success",
            target_rotation_error_deg=0.0,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={"success": True},
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        path = Path(temporary) / "counterfactual_trials.jsonl"
        path.write_text(
            "\n".join(json.dumps(result(angle).as_dict()) for angle in (0, 20))
            + "\n",
            encoding="utf-8",
        )
        cache = _load_trial_cache(path)

    assert len(cache) == 1
    assert next(iter(cache.values())).spec.angle_deg == 0


def test_joint_optimizer_metric_limit_defaults_to_one_point_two() -> None:
    assert CounterfactualSearchConfig().maximum_soft_loss_ratio == 1.20
    assert not CounterfactualSearchConfig().save_dataset_tolerance_videos
    assert math.isinf(_COUNTERFACTUAL_SQP_SETTINGS.max_time_s)


def test_counterfactual_dataset_video_uses_collector_preprocessing() -> None:
    source = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3)
    source = np.asarray(source % 256, dtype=np.uint8)
    np.testing.assert_array_equal(
        CounterfactualDatasetVideoRecorder._dataset_frame(source),
        _openpi_video_frame(source),
    )


def test_dataset_tolerance_video_export_mirrors_actions_and_replaces_videos() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        root = Path(temporary) / "datasets"
        source = root / "panda" / "geometry_plate_box_upright" / "task"
        episode = source / "episode_0000_seed_123"
        episode.mkdir(parents=True)
        trajectory = {
            "episode": {"episode_index": 0, "seed": 123},
            "trajectory": [
                {"index": 0, "action": [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, -1.0]},
                {"index": 1, "action": [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]},
            ],
        }
        trajectory_text = json.dumps(trajectory, indent=2)
        (episode / "trajectory.json").write_text(
            trajectory_text, encoding="utf-8",
        )
        (episode / "main_rgb.mp4").write_bytes(b"original-main")
        (episode / "wrist_rgb.mp4").write_bytes(b"original-wrist")
        (source / "task_metadata.json").write_text("{}", encoding="utf-8")
        (source / "instructions.json").write_text("{}", encoding="utf-8")
        manifest = {
            "schema_version": "7.0",
            "task_metadata_file": "task_metadata.json",
            "instruction_file": "instructions.json",
            "episode_count": 1,
            "episodes": [{
                "episode_index": 0,
                "seed": 123,
                "path": episode.name,
                "frames": 2,
                "success": True,
            }],
        }
        manifest_text = json.dumps(manifest, indent=2)
        (source / "manifest.json").write_text(
            manifest_text, encoding="utf-8",
        )
        spec = CounterfactualTrialSpec(
            scene="Geometry Plate - Upright Box",
            task="Place the object on the plate",
            seed=123,
            angle_deg=0,
            controller_mode="sqp_release",
            sqp_stage_rotation_masks=((0, 1, 0), (0, 0, 1)),
        )

        def fake_video_trial(
            trial_spec: CounterfactualTrialSpec,
            *,
            dataset_video_dir: Path,
            dataset_video_frame_count: int,
            **_kwargs: object,
        ) -> CounterfactualTrialResult:
            assert trial_spec.seed == 123
            assert dataset_video_frame_count == 2
            (dataset_video_dir / "main_rgb.mp4").write_bytes(b"tolerance-main")
            (dataset_video_dir / "wrist_rgb.mp4").write_bytes(b"tolerance-wrist")
            return CounterfactualTrialResult(
                spec=trial_spec,
                success=True,
                task_success=True,
                target_reached=True,
                termination_reason="success",
                target_rotation_error_deg=0.0,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation={"success": True},
            )

        config = CounterfactualSearchConfig(
            scene="geometry_plate_box_upright",
            task="geometry_plate_box_upright",
            output_dir=source,
            save_dataset_tolerance_videos=True,
        )
        records = _dataset_episode_records(source)
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_video_trial,
        ):
            exported = _export_dataset_tolerance_videos(
                config, records, [spec],
            )

        target = _dataset_tolerance_directory(source, "panda")
        target_episode = target / episode.name
        assert exported["saved_seeds"] == [123]
        assert (target / "manifest.json").read_text(encoding="utf-8") == manifest_text
        assert (
            target_episode / "trajectory.json"
        ).read_text(encoding="utf-8") == trajectory_text
        assert (target_episode / "main_rgb.mp4").read_bytes() == b"tolerance-main"
        assert (target_episode / "wrist_rgb.mp4").read_bytes() == b"tolerance-wrist"


def test_dataset_tolerance_video_export_uses_requested_workers() -> None:
    class ImmediateExecutor:
        def __init__(self, *, max_workers: int, **_kwargs: object) -> None:
            self.max_workers = max_workers

        def __enter__(self) -> "ImmediateExecutor":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def submit(self, function, *args: object) -> Future:
            future: Future = Future()
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)
            return future

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        source = Path(temporary) / "panda" / "geometry_plate_box_upright" / "task"
        source.mkdir(parents=True)
        records = tuple(
            _DatasetEpisodeRecord(
                index,
                seed,
                f"episode_{index:04d}_seed_{seed}",
                2,
                {
                    "episode_index": index,
                    "seed": seed,
                    "path": f"episode_{index:04d}_seed_{seed}",
                    "frames": 2,
                },
            )
            for index, seed in enumerate((101, 202))
        )
        for record in records:
            episode = source / record.path
            episode.mkdir()
            (episode / "trajectory.json").write_text("{}", encoding="utf-8")
        (source / "manifest.json").write_text(json.dumps({
            "episode_count": 2,
            "episodes": [record.manifest_entry for record in records],
        }), encoding="utf-8")
        specs = [
            CounterfactualTrialSpec(
                scene="Geometry Plate - Upright Box",
                task="Place the object on the plate",
                seed=record.seed,
                angle_deg=0,
            )
            for record in records
        ]
        observed_workers: list[int] = []

        def executor_factory(**kwargs: object) -> ImmediateExecutor:
            executor = ImmediateExecutor(**kwargs)
            observed_workers.append(executor.max_workers)
            return executor

        def fake_render(job) -> tuple[int, bool]:
            _source, staging, record, _spec = job
            (staging / record.path).mkdir()
            return record.seed, True

        config = CounterfactualSearchConfig(
            scene="geometry_plate_box_upright",
            task="geometry_plate_box_upright",
            output_dir=source,
            dataset_tolerance_output_dir=Path(temporary) / "rollouts",
            workers=2,
        )
        with (
            patch(
                "tasktol.counterfactual.search.ProcessPoolExecutor",
                side_effect=executor_factory,
            ),
            patch(
                "tasktol.counterfactual.search._render_dataset_tolerance_episode",
                side_effect=fake_render,
            ),
        ):
            exported = _export_dataset_tolerance_videos(config, records, specs)

        assert observed_workers == [2]
        assert exported["workers"] == 2
        assert exported["saved_seeds"] == [101, 202]


def test_ur5e_nominal_small_cube_clears_table() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene="Geometry Region - Cube",
        task="Place the object on the paper region",
        robot_uid="ur5e",
        seed=175979945,
        angle_deg=0,
        controller_mode="sqp_specific",
    ))
    assert result.success, result.as_dict()
    policy = result.evaluation["collision_policy"]
    assert policy["penetration_tolerance_m"] == 0.003
    assert policy["prohibited"] == [
        "robot_table_collision", "robot_self_collision",
    ]
    assert result.evaluation["collision"] is None
    orientation_reference = result.evaluation["orientation_reference"]
    assert orientation_reference["mode"] == "pre_sqp_rotation_reference"
    assert orientation_reference["pre_sqp_reference_resets"] > 0
    assert orientation_reference[
        "pre_sqp_maximum_non_tolerance_residual_rad"
    ] <= 1.0e-9
    assert result.evaluation["counterfactual_intervention"] == {
        "mode": "stage_local_action_injection",
        "nominal_actions_preserved_outside_stage": True,
    }


def test_counterfactual_plan_targets_one_long_task_stage() -> None:
    frames = (
        _frame(False, "Move above red cube"),
        _frame(False, "Lower red cube"),
        _frame(True, "Close gripper"),
        _frame(True, "Raise red cube"),
        _frame(False, "Release red cube"),
        _frame(False, "Move above green cube"),
        _frame(False, "Lower green cube"),
        _frame(True, "Close gripper"),
        _frame(True, "Raise green cube"),
        _frame(False, "Release green cube"),
    )
    plan = build_counterfactual_plan(
        frames, "pregrasp", "y", math.radians(20), subtask_index=1,
    )
    assert plan.pregrasp_endpoint_index == 6
    assert plan.postgrasp_endpoint_index == 8
    assert all(
        np.allclose(frame.rotation, source.rotation)
        for frame, source in zip(plan.frames, frames, strict=True)
    )
    nominal = compile_task_actions(frames, np.zeros(3), np.eye(3))
    modified, interventions = apply_counterfactual_action_interventions(
        nominal, np.eye(3), plan.interventions,
    )
    assert not np.allclose(
        modified[plan.pregrasp_endpoint_index].value[3:6],
        nominal[plan.pregrasp_endpoint_index].value[3:6],
    )
    for index in range(plan.pregrasp_endpoint_index + 1, len(nominal)):
        np.testing.assert_allclose(modified[index].value, nominal[index].value)
    np.testing.assert_allclose(
        interventions[0].counterfactual_target_rotation,
        plan.counterfactual_target_rotation,
    )


def test_long_task_search_locks_later_stages_in_reverse_order() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        seen_specs: list[CounterfactualTrialSpec] = []

        def fake_trial(spec: CounterfactualTrialSpec):
            seen_specs.append(spec)
            success = spec.angle_deg <= 2
            metrics = TrajectoryKinematicMetrics(
                samples=1,
                mean_joint_velocity_rad_s=1.0,
                mean_joint_acceleration_rad_s2=1.0,
                mean_joint_jerk_rad_s3=1.0,
                mean_manipulability=0.5,
            ).as_dict()
            return CounterfactualTrialResult(
                spec=spec,
                success=success,
                task_success=success,
                target_reached=True,
                termination_reason="success" if success else "failed",
                target_rotation_error_deg=0.0,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation={"success": success},
                trajectory_kinematics=metrics,
            )

        with (
            patch(
                "tasktol.counterfactual.search.resolve_training_task",
                return_value=(
                    SimpleNamespace(
                        scene_id="color_block_stack",
                        runtime_scene="Color Block Stack",
                    ),
                    SimpleNamespace(
                        task_id="stack_colored_blocks",
                        runtime_task=(
                            "Stack the red, green, and purple blocks"
                        ),
                    ),
                ),
            ),
            patch(
                "tasktol.counterfactual.search.run_counterfactual_trial",
                side_effect=fake_trial,
            ),
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="color_block_stack",
                task="stack_colored_blocks",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=(
                    (1, 2, 3), (1, 2, 3), (1, 2, 3),
                ),
                workers=1,
                output_dir=Path(temporary),
            ))

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == "16.0"
        assert payload["search_order"] == [
            "subtask_3_postgrasp", "subtask_3_pregrasp",
            "subtask_2_postgrasp", "subtask_2_pregrasp",
            "subtask_1_postgrasp", "subtask_1_pregrasp",
            "per_episode_greedy_discrete_refinement",
        ]
        searched = [
            spec for spec in seen_specs if spec.angle_deg > 0
        ]
        first_seen = []
        for spec in searched:
            key = (spec.subtask_index, spec.stage)
            if key not in first_seen:
                first_seen.append(key)
        assert first_seen == [
            (2, "pregrasp"), (1, "pregrasp"), (0, "pregrasp"),
        ]
        task2_pre = [
            spec for spec in searched
            if spec.subtask_index == 1 and spec.stage == "pregrasp"
        ]
        assert task2_pre
        assert all(
            spec.controller_mode == "hybrid_stage_release"
            for spec in task2_pre
        )
        assert all(
            spec.sqp_subtask_stage_rotation_masks[2][0] == (0, 1, 0)
            for spec in task2_pre
        )


def test_joint_validation_greedily_reduces_bounds_on_dataset_episodes() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        output = Path(temporary)
        (output / "manifest.json").write_text(json.dumps({
            "episodes": [
                {"episode_index": 0, "seed": 123},
                {"episode_index": 1, "seed": 456},
            ],
        }), encoding="utf-8")

        def fake_trial(spec: CounterfactualTrialSpec):
            limits = (
                *spec.sqp_stage_negative_limits_deg[0],
                *spec.sqp_stage_negative_limits_deg[1],
                *spec.sqp_stage_positive_limits_deg[0],
                *spec.sqp_stage_positive_limits_deg[1],
            )
            degraded = bool(
                spec.seed == 123 and limits and max(limits) > 1.0
            )
            metric_scale = 2.0 if degraded else 1.0
            metrics = TrajectoryKinematicMetrics(
                samples=1,
                mean_joint_velocity_rad_s=metric_scale,
                mean_joint_acceleration_rad_s2=metric_scale,
                mean_joint_jerk_rad_s3=metric_scale,
                mean_manipulability=0.5 / metric_scale,
            ).as_dict()
            return CounterfactualTrialResult(
                spec=spec,
                success=spec.angle_deg <= 2,
                task_success=spec.angle_deg <= 2,
                target_reached=True,
                termination_reason="success",
                target_rotation_error_deg=0.0,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation={
                    "success": True,
                    "optimized_10hz_trajectory_kinematics": metrics,
                },
                trajectory_kinematics=metrics,
            )

        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="rotate_knob",
                task="rotate_knob",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=(
                    (1, 2, 3), (1, 2, 3), (1, 2, 3),
                ),
                workers=1,
                output_dir=output,
            ))

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        assert payload["search"]["sqp_evaluation_seeds"] == [123, 456]
        assert payload["search"]["sqp_evaluation_seed_source"] == (
            "all_successful_dataset_episodes"
        )
        assert payload["signed_boundaries_deg"]["pregrasp"]["y"] == {
            "negative": 2,
            "positive": 2,
        }
        assert payload["task_level_single_axis_bounds_deg"] == (
            payload["signed_boundaries_deg"]
        )
        correction = payload["optimizer_simulations"][
            "joint_pregrasp_correction"
        ]["correction"]
        assert correction["applied"]
        refinements = {
            item["seed"]: item
            for item in correction["episode_refinements"]
        }
        assert payload["episode_refinements"] == (
            correction["episode_refinements"]
        )
        assert refinements[123]["refined_bounds_deg"]["pregrasp"]["y"] == {
            "negative": 1,
            "positive": 1,
        }
        assert refinements[456]["refined_bounds_deg"]["pregrasp"]["y"] == {
            "negative": 2,
            "positive": 2,
        }
        assert len(refinements[123]["history"]) == 3
        assert len(refinements[456]["history"]) == 1
        assert refinements[123]["maximum_D_kin"] <= 1.20


def test_episode_refinement_accepts_successful_release_when_specific_baseline_fails() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        output = Path(temporary)
        (output / "manifest.json").write_text(json.dumps({
            "episodes": [{"episode_index": 0, "seed": 722124}],
        }), encoding="utf-8")

        metrics = TrajectoryKinematicMetrics(
            samples=1,
            mean_joint_velocity_rad_s=1.0,
            mean_joint_acceleration_rad_s2=1.0,
            mean_joint_jerk_rad_s3=1.0,
            mean_manipulability=0.5,
        ).as_dict()

        def fake_trial(spec: CounterfactualTrialSpec):
            successful_release = bool(
                spec.controller_mode != "sqp_specific"
                or spec.seed != 722124
            )
            return CounterfactualTrialResult(
                spec=spec,
                success=successful_release,
                task_success=successful_release,
                target_reached=True,
                termination_reason=(
                    "success" if successful_release else "subtask_failed"
                ),
                target_rotation_error_deg=0.0,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation={
                    "success": successful_release,
                    "optimized_10hz_trajectory_kinematics": metrics,
                },
                trajectory_kinematics=metrics,
            )

        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="rotate_knob",
                task="rotate_knob",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=(
                    (1, 2, 3), (1, 2, 3), (1, 2, 3),
                ),
                workers=1,
                output_dir=output,
            ))

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        refinement = payload["episode_refinements"][0]
        assert refinement["seed"] == 722124
        assert refinement["passed"] is True
        assert len(refinement["history"]) == 1
        matching_logs = [
            item for item in payload["evaluation_log"]
            if "episode 722124 initial validation" in item["label"]
        ]
        assert matching_logs
        assert matching_logs[-1]["pass_criterion"] == (
            "trial_success_with_kinematic_gate"
        )
        detail = matching_logs[-1]["trials_detail"][0]
        assert detail["nominal_success"] is False
        assert detail["nominal_success_required"] is False
        assert detail["accepted"] is True


def test_joint_validation_prunes_bounds_above_measured_release_peak() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        output = Path(temporary)
        (output / "manifest.json").write_text(json.dumps({
            "episodes": [{"episode_index": 0, "seed": 321}],
        }), encoding="utf-8")

        def fake_trial(spec: CounterfactualTrialSpec):
            negative_y = float(spec.sqp_stage_negative_limits_deg[0][1])
            degraded = negative_y > 1.0
            metric_scale = 2.0 if degraded else 1.0
            metrics = TrajectoryKinematicMetrics(
                samples=1,
                mean_joint_velocity_rad_s=metric_scale,
                mean_joint_acceleration_rad_s2=metric_scale,
                mean_joint_jerk_rad_s3=metric_scale,
                mean_manipulability=0.5 / metric_scale,
            ).as_dict()
            extrema = {
                "pregrasp": {
                    "negative": [0.0, 1.5, 0.0],
                    "positive": [0.0, 0.2, 0.0],
                },
                "postgrasp": {
                    "negative": [0.0, 0.0, 0.0],
                    "positive": [0.0, 0.0, 0.0],
                },
            }
            return CounterfactualTrialResult(
                spec=spec,
                success=True,
                task_success=True,
                target_reached=True,
                termination_reason="success",
                target_rotation_error_deg=0.0,
                nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
                postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
                evaluation={
                    "success": True,
                    "optimized_10hz_trajectory_kinematics": metrics,
                    "sqp_stage_release_extrema_deg": extrema,
                    "sqp_subtask_stage_release_extrema_deg": [{
                        "subtask_index": 0,
                        **extrema,
                    }],
                },
                trajectory_kinematics=metrics,
            )

        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="rotate_knob",
                task="rotate_knob",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=(
                    (1, 2, 3), (1, 2, 3), (1, 2, 3),
                ),
                workers=1,
                output_dir=output,
            ))

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        history = payload["optimizer_simulations"][
            "joint_pregrasp_correction"
        ]["correction"]["episode_refinements"][0]["history"]
        assert history[1]["reduced_coordinate"] == [
            "pregrasp", "y", "negative",
        ]
        assert history[1]["release_filter_depth"] == 2
        filtering = history[1]["release_candidate_filter"]
        negative = next(
            item for item in filtering
            if item["coordinate"][-1] == "negative"
            and item["reduction_depth"] == 2
        )
        positive = next(
            item for item in filtering
            if item["coordinate"][-1] == "positive"
            and item["reduction_depth"] == 2
        )
        assert negative["eligible"]
        assert negative["measured_peak_deg"] == 1.5
        assert not positive["eligible"]
        assert positive["measured_peak_deg"] == 0.2


def test_counterfactual_worker_thread_limits_are_scoped() -> None:
    previous = {
        name: os.environ.get(name)
        for name in _NUMERIC_WORKER_THREAD_ENV
    }
    with _single_threaded_numeric_worker_environment():
        assert all(
            os.environ[name] == "1"
            for name in _NUMERIC_WORKER_THREAD_ENV
        )
    assert {
        name: os.environ.get(name)
        for name in _NUMERIC_WORKER_THREAD_ENV
    } == previous


def test_rotate_knob_search_postgrasp_mask_is_zero() -> None:
    config = CounterfactualSearchConfig(
        scene="rotate_knob",
        task="rotate_knob",
    )
    assert config.stage_rotation_masks == (
        (0, 1, 0),
        (0, 0, 0),
    )


def test_counterfactual_uses_requested_composite_metric_weights() -> None:
    config = CounterfactualSearchConfig()
    assert config.weight_mapping == {
        "mean_joint_velocity_rad_s": 0.15,
        "mean_joint_acceleration_rad_s2": 0.30,
        "mean_joint_jerk_rad_s3": 0.30,
        "mean_manipulability": 0.25,
    }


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
                mean_joint_velocity_rad_s=1.0 if success else 100.0,
            ).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(
                CounterfactualSearchConfig(
                    scene="geometry_plate_ball",
                    task="geometry_plate_ball",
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
                mean_joint_velocity_rad_s=1.0 if success else 100.0,
            ).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(
                CounterfactualSearchConfig(
                    scene="geometry_plate_ball",
                    task="geometry_plate_ball",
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


def test_single_axis_search_accepts_task_success_only() -> None:
    def fake_trial(spec: CounterfactualTrialSpec) -> CounterfactualTrialResult:
        single_axis_trial = spec.angle_deg > 0
        return CounterfactualTrialResult(
            spec=spec,
            success=not single_axis_trial,
            task_success=True,
            target_reached=not single_axis_trial,
            termination_reason="success",
            target_rotation_error_deg=99.0 if single_axis_trial else 0.0,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={"success": True},
            trajectory_kinematics=TrajectoryKinematicMetrics(samples=1).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="geometry_plate_ball",
                task="geometry_plate_ball",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=((1, 2, 3),) * 3,
                stage_rotation_masks=((0, 0, 0), (1, 0, 0)),
                workers=1,
                output_dir=Path(temporary),
            ))
        payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert payload["single_axis_pass_criterion"] == "task_success_only"
    assert payload["signed_boundaries_deg"]["postgrasp"]["x"] == {
        "negative": 3, "positive": 3,
    }
    single_axis_logs = [
        item for item in payload["evaluation_log"]
        if item["label"].startswith("single ")
    ]
    assert single_axis_logs
    assert all(
        item["pass_criterion"] == "task_success_only"
        and item["accepted_successes"] == 1
        and item["trials_detail"][0]["target_reached"] is False
        and item["trials_detail"][0]["accepted"] is True
        for item in single_axis_logs
    )


def test_postgrasp_bounds_are_locked_while_pregrasp_is_searched() -> None:
    calls: list[CounterfactualTrialSpec] = []

    def fake_trial(spec: CounterfactualTrialSpec) -> CounterfactualTrialResult:
        calls.append(spec)
        if spec.angle_deg == 0:
            success = True
        elif spec.stage == "postgrasp":
            success = spec.angle_deg <= 2
        else:
            success = bool(
                spec.controller_mode == "hybrid_stage_release"
                and spec.sqp_stage_rotation_masks == ((0, 0, 0), (0, 0, 1))
                and spec.sqp_stage_negative_limits_deg[1][2] == 2.0
                and spec.sqp_stage_positive_limits_deg[1][2] == 2.0
                and spec.angle_deg <= 2
            )
        return CounterfactualTrialResult(
            spec=spec,
            success=success,
            task_success=success,
            target_reached=success,
            termination_reason="success" if success else "placement_failed",
            target_rotation_error_deg=0.0,
            nominal_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            counterfactual_target_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            tolerance_frame_rotation_vector_base_rad=(0.0, 0.0, 0.0),
            postgrasp_error_bias_rad=(0.0, 0.0, 0.0),
            evaluation={"success": success},
            trajectory_kinematics=TrajectoryKinematicMetrics(samples=1).as_dict(),
        )

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        with patch(
            "tasktol.counterfactual.search.run_counterfactual_trial",
            side_effect=fake_trial,
        ):
            result_path = search_task_tolerance(CounterfactualSearchConfig(
                scene="geometry_plate_ball",
                task="geometry_plate_ball",
                trials_per_value=1,
                sqp_evaluation_trials=1,
                minimum_success_rate=0.5,
                axis_candidate_angles_deg=((1, 2, 3),) * 3,
                stage_rotation_masks=((1, 0, 0), (0, 0, 1)),
                scene_variant_index=2,
                workers=1,
                output_dir=Path(temporary),
            ))
        payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert payload["search_order"][0] == "postgrasp_single_axis"
    assert payload["joint_limit_policy"].startswith("diagnostic_only")
    assert all(
        "joint limit" not in reason.lower()
        for reason in payload["hard_failure_policy"]
    )
    assert payload["signed_boundaries_deg"]["postgrasp"]["z"] == {
        "negative": 2, "positive": 2,
    }
    assert payload["signed_boundaries_deg"]["pregrasp"]["x"] == {
        "negative": 2, "positive": 2,
    }
    pre_calls = [
        spec for spec in calls
        if spec.stage == "pregrasp" and spec.angle_deg > 0
    ]
    assert pre_calls
    assert all(spec.controller_mode == "hybrid_stage_release" for spec in pre_calls)
    assert all(spec.scene_variant_index == 2 for spec in calls)


def run_checks() -> None:
    assert CounterfactualSearchConfig().axis_candidate_angles_deg == (
        (10, 20, 30),
        (10, 20, 30),
        (10, 20, 30),
    )
    assert CounterfactualSearchConfig().workers == 10
    bottle_config = CounterfactualSearchConfig(
        scene="adjust_cylindrical_bottle",
        task="adjust_cylindrical_bottle",
    )
    assert bottle_config.stage_rotation_masks == (
        (1, 1, 0),
        (0, 0, 1),
    )
    ball_config = CounterfactualSearchConfig(
        scene="geometry_plate_ball", task="geometry_plate_ball",
    )
    assert ball_config.stage_rotation_masks == (
        (1, 1, 1),
        (1, 1, 1),
    )
    knob_config = CounterfactualSearchConfig(
        scene="rotate_knob",
        task="rotate_knob",
    )
    assert knob_config.stage_rotation_masks == (
        (0, 1, 0),
        (0, 0, 0),
    )
    assert bottle_config.output_dir == Path(
        "datasets/panda/adjust_cylindrical_bottle/adjust_cylindrical_bottle",
    )
    try:
        CounterfactualSearchConfig(
            scene="Adjust Bottle", task=ADJUST_BOTTLE_TASK,
        )
    except ValueError as error:
        assert "training scene" in str(error)
    else:
        raise AssertionError("Generic Adjust Bottle scene was accepted")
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
    assert all(
        np.allclose(frame.rotation, source.rotation)
        for frame, source in zip(pre.frames, frames, strict=True)
    )
    nominal_actions = compile_task_actions(frames, np.zeros(3), np.eye(3))
    pre_actions, pre_interventions = apply_counterfactual_action_interventions(
        nominal_actions, np.eye(3), pre.interventions,
    )
    for index in range(pre.pregrasp_endpoint_index + 1, len(frames)):
        np.testing.assert_allclose(
            pre_actions[index].value, nominal_actions[index].value,
        )
    pre = replace(
        pre,
        counterfactual_target_rotation=(
            pre_interventions[0].counterfactual_target_rotation
        ),
        interventions=pre_interventions,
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
    post_actions, post_interventions = apply_counterfactual_action_interventions(
        nominal_actions, np.eye(3), post.interventions,
    )
    for index in range(post.postgrasp_start_index):
        np.testing.assert_allclose(
            post_actions[index].value, nominal_actions[index].value,
        )
    for index in range(post.postgrasp_endpoint_index + 1, len(frames)):
        np.testing.assert_allclose(
            post_actions[index].value, nominal_actions[index].value,
        )
    post = replace(
        post,
        counterfactual_target_rotation=(
            post_interventions[0].counterfactual_target_rotation
        ),
        interventions=post_interventions,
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
    joint_actions, joint_interventions = apply_counterfactual_action_interventions(
        nominal_actions, np.eye(3), joint.interventions,
    )
    assert len(joint_actions) == len(nominal_actions)
    for intervention in joint_interventions:
        assert np.all(np.isfinite(intervention.counterfactual_target_rotation))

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
        mean_joint_velocity_rad_s=1.0,
        mean_joint_acceleration_rad_s2=2.0,
        mean_joint_jerk_rad_s3=3.0,
        mean_manipulability=0.5,
    )
    neutral = compare_trajectory_kinematics(nominal_metrics, nominal_metrics)
    assert math.isclose(neutral.weighted_loss_ratio, 1.0)
    degraded = compare_trajectory_kinematics(
        nominal_metrics,
        TrajectoryKinematicMetrics(
            samples=10,
            mean_joint_velocity_rad_s=2.0,
            mean_joint_acceleration_rad_s2=4.0,
            mean_joint_jerk_rad_s3=6.0,
            mean_manipulability=0.25,
        ),
    )
    assert math.isclose(degraded.weighted_loss_ratio, 2.0)

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        seen_specs: list[CounterfactualTrialSpec] = []

        def fake_trial(spec):
            seen_specs.append(spec)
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
                    "sqp_stage_endpoint_release_deg": {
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
                    mean_joint_velocity_rad_s=(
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
                    scene="geometry_plate_ball",
                    task="geometry_plate_ball",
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
        assert payload["schema_version"] == "16.0"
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
        assert payload["postgrasp_locked_during_pregrasp_search"]
        assert payload["optimizer_correction_default"] == (
            "independent_per_episode_greedy_single_signed_axis_reduction"
        )
        simulations = payload["optimizer_simulations"]
        assert simulations["joint_pregrasp_correction"]["successes"] == 1
        assert len(simulations["joint_pregrasp_correction"]["rollouts"]) == 1
        for simulation in simulations.values():
            for rollout in simulation["rollouts"]:
                metrics = rollout["trajectory_kinematics"]
                assert "mean_position_error_m" not in metrics
                assert "mean_rotation_error_rad" not in metrics
        post_search_indices = [
            index for index, spec in enumerate(seen_specs)
            if spec.stage == "postgrasp" and spec.angle_deg > 0
        ]
        pre_search_indices = [
            index for index, spec in enumerate(seen_specs)
            if spec.stage == "pregrasp" and spec.angle_deg > 0
        ]
        assert post_search_indices and pre_search_indices
        assert max(post_search_indices) < min(pre_search_indices)
        pre_search_specs = [seen_specs[index] for index in pre_search_indices]
        assert all(spec.controller_mode == "hybrid_stage_release" for spec in pre_search_specs)
        assert all(spec.sqp_stage_rotation_masks[0] == (0, 0, 0) for spec in pre_search_specs)
        assert all(spec.sqp_stage_rotation_masks[1] == (1, 1, 1) for spec in pre_search_specs)
        assert all(spec.sqp_stage_negative_limits_deg[1] == (2.0, 2.0, 2.0) for spec in pre_search_specs)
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
