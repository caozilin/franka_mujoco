"""Locate finite-difference spikes in one geometric tolerance benchmark pair."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import time

import numpy as np

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.config import TELEOP_DT
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks_for_subcategory,
)
from tasktol.policies.base import PolicyStep
from tasktol.simulation.robot import ee_pose
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
)


def _run(task_id: str, seed: int, release: bool) -> None:
    matches = [
        pair for pair in training_tasks_for_subcategory(
            GEOMETRIC_BASIS_SUBCATEGORY,
        ) if pair[1].task_id == task_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one task named {task_id!r}, found {len(matches)}")
    scene, task = matches[0]
    objective = replace(
        ObjectiveSettings.reference_defaults(),
        release_loss_weight=0.0,
        release_loss_offset=0.0,
        release_loss_gain=0.0,
    )
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=Path(
            f"/tmp/geometry_metric_spike_diagnostic_{task_id}_{seed}_"
            f"{'release' if release else 'strict'}_{time.time_ns()}"
        ),
        robot_uid="panda",
        width=64,
        height=48,
        tolerance_mode=(
            TOLERANCE_MODE_DATASET_ORACLE if release else TOLERANCE_MODE_OFF
        ),
        dataset_task_id=task_id,
        environment_randomization=False,
        terminate_on_evaluation=False,
        record_media=False,
        write_rollout=False,
        objective_settings=objective,
        oracle_tolerance_limit_rad=(math.radians(30.0) if release else None),
    ))
    try:
        environment.reset(BenchmarkCase(
            scene=scene.runtime_scene,
            task=task.runtime_task,
            seed=seed,
            instruction=task.instructions[0],
            maximum_steps=1,
            replan_steps=1,
        ))
        assert environment.model is not None and environment.data is not None
        position, rotation = ee_pose(environment.data, environment.handles)
        executor = PresetTaskExecutor(environment.model, environment.handles)
        executor.start(
            task.runtime_task,
            scene.runtime_scene,
            environment.data,
            position,
            rotation,
            episode_seed=seed,
        )
        actions = tuple(executor.actions)
        release_starts = [
            index for index in range(1, len(actions))
            if actions[index - 1].gripper_closed and not actions[index].gripper_closed
        ]
        final_release_start = release_starts[-1] if release_starts else len(actions)
        planner_phases = []
        for index, action in enumerate(actions):
            planner_phases.append(str(action.phase))
            environment.step(PolicyStep(
                action.value,
                phase_override=("release" if index >= final_release_start else None),
            ))

        frames = environment._frames
        q = np.asarray([
            frame["optimizer"]["joint_target_rad"] for frame in frames
        ], dtype=float)
        velocity = np.vstack((np.zeros((1, q.shape[1])), np.diff(q, axis=0) / TELEOP_DT))
        acceleration = np.vstack((
            np.zeros((1, q.shape[1])), np.diff(velocity, axis=0) / TELEOP_DT,
        ))
        jerk = np.vstack((
            np.zeros((1, q.shape[1])), np.diff(acceleration, axis=0) / TELEOP_DT,
        ))
        norms = np.column_stack((
            np.linalg.norm(velocity, axis=1),
            np.linalg.norm(acceleration, axis=1),
            np.linalg.norm(jerk, axis=1),
        ))
        print(f"\ncondition={'release' if release else 'strict'} frames={len(frames)}")
        print("mean |v|,|a|,|j|:", np.mean(norms, axis=0))
        print("rms  |v|,|a|,|j|:", np.sqrt(np.mean(norms**2, axis=0)))
        print("top jerk frames:")
        for index in np.argsort(norms[:, 2])[-12:][::-1]:
            frame = frames[int(index)]
            previous_phase = frames[max(0, int(index) - 1)]["phase"]
            release_deg = np.degrees(np.asarray(
                frame["tolerance"].get("optimizer_release_error_rad", (0, 0, 0)),
                dtype=float,
            ))
            print(
                f"  i={index:3d} phase={previous_phase}->{frame['phase']} "
                f"planner_phase={planner_phases[index]} "
                f"|v|={norms[index, 0]:8.3f} |a|={norms[index, 1]:8.3f} "
                f"|j|={norms[index, 2]:8.3f} status={frame['optimizer']['status']} "
                f"release_deg={np.round(release_deg, 3).tolist()} "
                f"dq_deg={np.round(np.degrees(q[index] - q[max(0, index - 1)]), 3).tolist()}"
            )
    finally:
        environment.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    _run(args.task, args.seed, False)
    _run(args.task, args.seed, True)


if __name__ == "__main__":
    main()
