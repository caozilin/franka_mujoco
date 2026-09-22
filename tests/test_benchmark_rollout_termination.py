"""Benchmark deadlines and terminal-state rollout checks."""

from __future__ import annotations

import numpy as np

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase, BenchmarkRunner
from tasktol.simulation.robot import ee_pose
from tasktol.tasks.catalog import CLICK_BELL_TASK
from tasktol.tasks.evaluation.types import CollisionEvent
from tasktol.tasks.planning.presets import PresetTaskExecutor


class _PresetPolicy:
    """Feed the registered 10 Hz expert plan through the VLA boundary."""

    def __init__(self, environment: MuJoCoVLABenchmarkEnvironment) -> None:
        self.environment = environment
        self.executor: PresetTaskExecutor | None = None

    def reset(self) -> None:
        data = self.environment.data
        model = self.environment.model
        assert data is not None and model is not None
        position, rotation = ee_pose(data, self.environment.handles)
        self.executor = PresetTaskExecutor(model, self.environment.handles)
        self.executor.start(
            CLICK_BELL_TASK, "Click Bell", data, position, rotation,
        )

    def infer(self, observation: dict) -> np.ndarray:
        assert self.executor is not None
        action = self.executor.rate_scaled_trajectory_action(1.0)
        if action is None:
            return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])
        return action.value[None, :]


class _EarlySelfCollisionPolicy:
    def __init__(self, environment: MuJoCoVLABenchmarkEnvironment) -> None:
        self.environment = environment

    def reset(self) -> None:
        self.environment.evaluator.safety.collision = CollisionEvent(
            frame_index=0,
            time_s=0.0,
            body_a="hand",
            body_b="work_surface",
            geom_a="hand_collision",
            geom_b="work_surface_geom",
            category="robot_self_collision",
        )

    def infer(self, observation: dict) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])


def test_preset_rollout_stops_on_success_before_deadline(tmp_path) -> None:
    maximum_steps = 160  # dataset maximum (110) + five seconds at 10 Hz
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "episode",
        robot_uid="panda",
        width=64,
        height=48,
        environment_randomization=False,
    ))
    try:
        result = BenchmarkRunner(environment).run_case(
            _PresetPolicy(environment),
            BenchmarkCase(
                scene="Click Bell",
                task=CLICK_BELL_TASK,
                seed=-1,
                instruction="Press the bell",
                maximum_steps=maximum_steps,
                replan_steps=1,
            ),
        )
    finally:
        environment.close()

    assert result.success, result
    assert result.termination_reason == "success"
    assert result.frames < maximum_steps


def test_explicit_variant_keeps_gray_bell_for_a_seed_that_selects_blue(
    tmp_path,
) -> None:
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "gray_bell_episode",
        robot_uid="panda",
        width=64,
        height=48,
        scene_variant_index=0,
        environment_randomization=False,
    ))
    case = BenchmarkCase(
        scene="Click Bell",
        task=CLICK_BELL_TASK,
        seed=2639784095,
        instruction="Press the bell",
        maximum_steps=1,
        replan_steps=1,
    )
    try:
        environment.reset(case)
        assert environment._domain_randomization["scene_variant_index"] == 0
        assert environment._domain_randomization["active_scene_bodies"] == [
            "click_bell_base0",
        ]
    finally:
        environment.close()


def test_rollout_stops_immediately_on_existing_self_collision(tmp_path) -> None:
    maximum_steps = 160
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "collision_episode",
        robot_uid="panda",
        width=64,
        height=48,
        environment_randomization=False,
    ))
    case = BenchmarkCase(
        scene="Click Bell",
        task=CLICK_BELL_TASK,
        seed=-1,
        instruction="Press the bell",
        maximum_steps=maximum_steps,
        replan_steps=1,
    )
    try:
        result = BenchmarkRunner(environment).run_case(
            _EarlySelfCollisionPolicy(environment), case,
        )
    finally:
        environment.close()

    assert not result.success
    assert result.termination_reason == "robot_self_collision"
    assert result.frames == 1
    assert result.frames < maximum_steps


class _EarlyTableCollisionPolicy:
    def __init__(self, environment: MuJoCoVLABenchmarkEnvironment) -> None:
        self.environment = environment

    def reset(self) -> None:
        self.environment.evaluator.safety.collision = CollisionEvent(
            frame_index=0,
            time_s=0.0,
            body_a="hand",
            body_b="work_surface",
            geom_a="hand_collision",
            geom_b="work_surface_geom",
            category="robot_table_collision",
        )

    def infer(self, observation: dict) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])


def test_table_collision_aborts_rollout(tmp_path) -> None:
    maximum_steps = 2
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "table_collision_episode",
        robot_uid="panda",
        width=64,
        height=48,
        environment_randomization=False,
    ))
    case = BenchmarkCase(
        scene="Click Bell",
        task=CLICK_BELL_TASK,
        seed=-1,
        instruction="Press the bell",
        maximum_steps=maximum_steps,
        replan_steps=1,
    )
    try:
        result = BenchmarkRunner(environment).run_case(
            _EarlyTableCollisionPolicy(environment), case,
        )
    finally:
        environment.close()

    assert result.termination_reason == "robot_table_collision"
    assert result.frames == 1
    assert result.frames < maximum_steps
    assert result.collision_count == 1
