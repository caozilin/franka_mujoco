"""Compare single-step SQP, normal BlockSQP, and single-step seeded BlockSQP.

This is an optimization/kinematics benchmark (not a contact-success benchmark):
all three conditions consume identical preset Cartesian knots and randomized
scene layouts.  Blocks are truncated at phase or gripper transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
from tasktol.simulation.robot import configure_contact_solver, ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.planning.presets import PresetTaskExecutor


TASKS = (
    ("Geometry Plate - Upright Box", "Blue block -> plate"),
    ("Geometry Plate - Ball", "Ball -> plate"),
    ("Geometry Region - Cube", "Place the object on the paper region"),
)
CONDITIONS = ("single_sqp", "block_sqp", "block_sqp_single_seed")


def _targets(executor: PresetTaskExecutor, position: np.ndarray, rotation: np.ndarray):
    current_position = position.copy()
    current_rotation = rotation.copy()
    result = []
    previous_boundary = None
    for action in executor.actions:
        boundary = (action.phase, action.gripper_closed)
        if previous_boundary is not None and boundary != previous_boundary:
            result.append(None)
        current_position = current_position + action.value[:3]
        current_rotation = rotation_matrix(action.value[3:6]) @ current_rotation
        result.append(TargetPose(current_position.copy(), current_rotation.copy()))
        previous_boundary = boundary
    return result


def _metrics(errors, movements):
    e = np.asarray(errors, dtype=float)
    m = np.asarray(movements, dtype=float)
    velocity = np.diff(m, axis=0) if len(m) > 1 else np.zeros((0, m.shape[1]))
    acceleration = np.diff(m, n=2, axis=0) if len(m) > 2 else np.zeros((0, m.shape[1]))
    jerk = np.diff(m, n=3, axis=0) if len(m) > 3 else np.zeros((0, m.shape[1]))
    return {
        "samples": int(len(e)),
        "mean_position_error_m": float(np.mean(e[:, 0])) if len(e) else 0.0,
        "max_position_error_m": float(np.max(e[:, 0])) if len(e) else 0.0,
        "mean_rotation_error_rad": float(np.mean(e[:, 1])) if len(e) else 0.0,
        "max_rotation_error_rad": float(np.max(e[:, 1])) if len(e) else 0.0,
        "mean_joint_movement_rad": float(np.mean(np.linalg.norm(m, axis=1))) if len(m) else 0.0,
        "total_joint_movement_rad": float(np.sum(np.linalg.norm(m, axis=1))) if len(m) else 0.0,
        "mean_joint_acceleration_rad": float(np.mean(np.linalg.norm(acceleration, axis=1))) if len(acceleration) else 0.0,
        "mean_joint_jerk_rad": float(np.mean(np.linalg.norm(jerk, axis=1))) if len(jerk) else 0.0,
    }


def _run(scene: str, task: str, seed: int, condition: str):
    model = load_scene_model(scene, "panda")
    configure_contact_solver(model, 0.001)
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager, limits=ObjectLayoutLimits(minimum_clearance_m=0.05)).apply(data, seed)
    mujoco.mj_forward(model, data)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, position, rotation)
    knots = _targets(executor, position, rotation)
    settings = SQPSettings(max_iterations=20, max_time_s=0.25)
    single = ConstrainedSQPIK(model, handles, settings)
    block = BlockSQPIK(model, handles, BlockSQPSettings(horizon=10, sqp=SQPSettings(max_iterations=3, max_time_s=0.25)))
    active = np.ones(6, dtype=bool)
    errors, movements = [], []
    q_previous = data.qpos[handles.qpos_ids].copy()
    index = 0
    while index < len(knots):
        if knots[index] is None:
            index += 1
            continue
        end = index + 1
        while end < len(knots) and knots[end] is not None and end - index < 10:
            end += 1
        targets = tuple(knots[index:end])
        frames = (rotation,) * len(targets)
        if condition == "single_sqp":
            plan = []
            for target in targets:
                q, _ = single.solve(data, target, active, rotation)
                plan.append(q.copy())
                data.qpos[handles.qpos_ids] = q
                mujoco.mj_forward(model, data)
            plan = np.asarray(plan)
        elif condition == "block_sqp":
            plan, diagnostics = block.solve_block(data, targets, (active,) * len(targets), frames)
            if not diagnostics.feasible:
                plan = np.repeat(data.qpos[handles.qpos_ids][None, :], len(targets), axis=0)
        else:
            seed_plan = []
            seed_data_q = data.qpos[handles.qpos_ids].copy()
            for target in targets:
                q, _ = single.solve(data, target, active, rotation)
                seed_plan.append(q.copy())
                data.qpos[handles.qpos_ids] = q
                mujoco.mj_forward(model, data)
            data.qpos[handles.qpos_ids] = seed_data_q
            mujoco.mj_forward(model, data)
            plan, diagnostics = block.solve_block(
                data, targets, (active,) * len(targets), frames,
                initial_plan=np.asarray(seed_plan),
            )
            if not diagnostics.feasible:
                plan = np.asarray(seed_plan)
        for q, target in zip(plan, targets, strict=True):
            state = block.kinematics.evaluate(q, include_manipulability=False, include_link_points=False)
            pose_error = block.kinematics.pose_error(state, target.position, target.rotation, rotation)
            errors.append((float(np.linalg.norm(pose_error[:3])), float(np.linalg.norm(pose_error[3:]))))
            movements.append(q - q_previous)
            q_previous = q.copy()
            data.qpos[handles.qpos_ids] = q
            mujoco.mj_forward(model, data)
        index = end
    return {"scene": scene, "task": task, "seed": seed, "condition": condition, **_metrics(errors, movements)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("analysis_results/sqp_block_comparison.json"))
    args = parser.parse_args()
    rows = [_run(scene, task, seed, condition) for scene, task in TASKS for seed in range(args.seeds) for condition in CONDITIONS]
    aggregate = []
    for scene, task in TASKS:
        for condition in CONDITIONS:
            selected = [r for r in rows if r["scene"] == scene and r["task"] == task and r["condition"] == condition]
            item = {"scene": scene, "task": task, "condition": condition, "episodes": len(selected)}
            for key in rows[0]:
                if key not in {"scene", "task", "seed", "condition"}:
                    item[key] = float(np.mean([r[key] for r in selected]))
            aggregate.append(item)
    payload = {"experiment": "sqp_block_kinematic_comparison", "tasks": TASKS, "seeds": args.seeds, "episodes": rows, "aggregate": aggregate}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
