"""Compare single-step SQP, normal BlockSQP, and seeded/offline variants.

This is an optimization/kinematics benchmark (not a contact-success benchmark):
all three conditions consume identical preset Cartesian knots and randomized
scene layouts.  Blocks are truncated at phase or gripper transitions.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.ranged_ik.objective import ObjectiveSettings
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


def _metrics(errors, movements, boundary_flags):
    e = np.asarray(errors, dtype=float)
    m = np.asarray(movements, dtype=float)
    # ``m`` already stores D1 q (q_k - q_{k-1}); do not differentiate it
    # twice/three times as that would report D3/D4 under acceleration/jerk.
    velocity = m
    acceleration = np.diff(m, axis=0) if len(m) > 1 else np.zeros((0, m.shape[1]))
    jerk = np.diff(m, n=2, axis=0) if len(m) > 2 else np.zeros((0, m.shape[1]))
    flags = np.asarray(boundary_flags, dtype=bool)
    # Derivative rows are associated with the newest knot.  A boundary row is
    # one touching a phase/gripper transition; all other rows are interior.
    acc_flags = flags[1:] if len(flags) >= 2 else np.zeros(len(acceleration), dtype=bool)
    jerk_flags = flags[2:] if len(flags) >= 3 else np.zeros(len(jerk), dtype=bool)
    def split(values, mask):
        return (
            float(np.mean(np.linalg.norm(values[mask], axis=1)))
            if len(values) and np.any(mask) else 0.0,
            float(np.mean(np.linalg.norm(values[~mask], axis=1)))
            if len(values) and np.any(~mask) else 0.0,
        )
    acc_boundary, acc_interior = split(acceleration, acc_flags)
    jerk_boundary, jerk_interior = split(jerk, jerk_flags)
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
        "boundary_mean_joint_acceleration_rad": acc_boundary,
        "interior_mean_joint_acceleration_rad": acc_interior,
        "boundary_mean_joint_jerk_rad": jerk_boundary,
        "interior_mean_joint_jerk_rad": jerk_interior,
    }


def _run(scene: str, task: str, seed: int, condition: str, max_iterations: int, max_time_s: float | None, horizon: int, joint_episode: bool = False, kinematic_only: bool = False):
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
    if joint_episode:
        # Remove phase/gripper separators and optimize the complete episode as
        # one temporal block.  The target sequence itself remains unchanged.
        knots = [knot for knot in knots if knot is not None]
    solver_time = float("inf") if max_time_s is None else max_time_s
    settings = SQPSettings(
        max_iterations=max_iterations,
        max_time_s=solver_time,
        use_nullspace_reduction=True,
    )
    objective_settings = ObjectiveSettings.reference_defaults()
    if kinematic_only:
        objective_settings = replace(objective_settings, position_weight=0.0, rotation_weight=0.0,
                                     joint_limit_weight=0.0, manipulability_weight=0.0,
                                     self_collision_weight=0.0, tolerance_weight=0.0)
    single = ConstrainedSQPIK(model, handles, settings, objective_settings)
    seed_mode = "dls_until_feasible" if condition == "block_sqp_dls_seed" else "rollout"
    block = BlockSQPIK(model, handles, BlockSQPSettings(
        horizon=horizon,
        sqp=SQPSettings(
            max_iterations=max_iterations,
            max_time_s=solver_time,
            use_nullspace_reduction=True,
        ),
        seed_mode=seed_mode,
        allow_feasible_prefix=True,
    ), objective_settings)
    active = np.ones(6, dtype=bool)
    errors, movements, boundary_flags = [], [], []
    seed_costs, optimized_costs = [], []
    block_deltas: list[float] = []
    objective_parts: list[dict[str, float]] = []
    q_previous = data.qpos[handles.qpos_ids].copy()
    index = 0
    while index < len(knots):
        if knots[index] is None:
            index += 1
            continue
        end = index + 1
        while end < len(knots) and knots[end] is not None and end - index < horizon:
            end += 1
        targets = tuple(knots[index:end])
        frames = (rotation,) * len(targets)
        if condition == "single_sqp":
            plan = []
            for target in targets:
                q, diagnostics = single.solve(data, target, active, rotation)
                optimized_costs.append(float(getattr(diagnostics, "cost", 0.0)))
                objective_parts.append(dict(getattr(diagnostics, "task_costs", {})))
                plan.append(q.copy())
                data.qpos[handles.qpos_ids] = q
                mujoco.mj_forward(model, data)
            plan = np.asarray(plan)
        elif condition in ("block_sqp", "block_sqp_dls_seed"):
            plan, diagnostics = block.solve_block(data, targets, (active,) * len(targets), frames)
            if not diagnostics.feasible:
                plan = np.repeat(data.qpos[handles.qpos_ids][None, :], len(targets), axis=0)
            objective_parts.append(dict(getattr(diagnostics, "task_costs", {})))
            if diagnostics.seed_cost is not None:
                block_deltas.append(float(diagnostics.cost - diagnostics.seed_cost))
        else:
            seed_plan = []
            seed_data_q = data.qpos[handles.qpos_ids].copy()
            for target in targets:
                q, diagnostics = single.solve(data, target, active, rotation)
                seed_plan.append(q.copy())
                seed_costs.append(float(getattr(diagnostics, "cost", 0.0)))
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
            optimized_costs.append(float(diagnostics.cost) / max(len(targets), 1))
            objective_parts.append(dict(getattr(diagnostics, "task_costs", {})))
            if diagnostics.seed_cost is not None:
                block_deltas.append(float(diagnostics.cost - diagnostics.seed_cost))
        if condition in ("block_sqp", "block_sqp_dls_seed"):
            optimized_costs.append(float(diagnostics.cost) / max(len(targets), 1))
        for local_index, (q, target) in enumerate(zip(plan, targets, strict=True)):
            state = block.kinematics.evaluate(q, include_manipulability=False, include_link_points=False)
            pose_error = block.kinematics.pose_error(state, target.position, target.rotation, rotation)
            errors.append((float(np.linalg.norm(pose_error[:3])), float(np.linalg.norm(pose_error[3:]))))
            movements.append(q - q_previous)
            boundary_flags.append(local_index == 0 or local_index == len(plan) - 1)
            q_previous = q.copy()
            data.qpos[handles.qpos_ids] = q
            mujoco.mj_forward(model, data)
        # This benchmark executes the complete returned block.  Override the
        # realtime receding-horizon bookkeeping with terminal states so the
        # next block sees q_H, q_{H-1}, q_{H-2} as its history.
        block.commit_history(np.asarray(plan))
        index = end
    metrics = _metrics(errors, movements, boundary_flags)
    metrics["mean_solver_objective_cost"] = float(np.mean(optimized_costs)) if optimized_costs else 0.0
    metrics["mean_seed_objective_cost"] = float(np.mean(seed_costs)) if seed_costs else 0.0
    metrics["objective_cost_delta"] = (
        metrics["mean_solver_objective_cost"] - metrics["mean_seed_objective_cost"]
        if seed_costs else 0.0
    )
    metrics["same_block_delta_mean"] = float(np.mean(block_deltas)) if block_deltas else 0.0
    metrics["same_block_delta_positive_fraction"] = (
        float(np.mean(np.asarray(block_deltas) > 0.0)) if block_deltas else 0.0
    )
    part_names = sorted({name for parts in objective_parts for name in parts})
    metrics["objective_parts_mean"] = {
        name: float(np.mean([parts.get(name, 0.0) for parts in objective_parts]))
        for name in part_names
    }
    return {"scene": scene, "task": task, "seed": seed, "condition": condition, **metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=50,
                        help="Offline SQP major-iteration budget (A/C).")
    parser.add_argument("--max-time-s", type=float, default=None,
                        help="Optional offline wall-time cap; omitted means uncapped.")
    parser.add_argument("--horizon", type=int, default=999,
                        help="Maximum knots per phase block (999 = whole phase).")
    parser.add_argument("--joint-episode", action="store_true",
                        help="Optimize all phases/gripper transitions in one block.")
    parser.add_argument("--kinematic-only", action="store_true",
                        help="Keep only velocity/acceleration/jerk objective terms.")
    parser.add_argument("--output", type=Path, default=Path("analysis_results/sqp_block_comparison.json"))
    args = parser.parse_args()
    if args.max_iterations <= 0 or args.horizon <= 0 or (args.max_time_s is not None and args.max_time_s <= 0):
        raise ValueError("iteration/time budgets must be positive")
    conditions = CONDITIONS + ("block_sqp_dls_seed",)
    rows = [_run(scene, task, seed, condition, args.max_iterations, args.max_time_s, args.horizon, args.joint_episode, args.kinematic_only)
            for scene, task in TASKS for seed in range(args.seeds) for condition in conditions]
    aggregate = []
    for scene, task in TASKS:
        for condition in conditions:
            selected = [r for r in rows if r["scene"] == scene and r["task"] == task and r["condition"] == condition]
            item = {"scene": scene, "task": task, "condition": condition, "episodes": len(selected)}
            for key in rows[0]:
                if key not in {"scene", "task", "seed", "condition"}:
                    values = [r[key] for r in selected]
                    if isinstance(values[0], dict):
                        names = sorted({name for value in values for name in value})
                        item[key] = {
                            name: float(np.mean([value.get(name, 0.0) for value in values]))
                            for name in names
                        }
                    else:
                        item[key] = float(np.mean(values))
            aggregate.append(item)
    payload = {"experiment": "sqp_block_kinematic_comparison", "tasks": TASKS, "seeds": args.seeds,
               "configuration": {"max_iterations": args.max_iterations, "max_time_s": args.max_time_s,
                                  "horizon": args.horizon,
                                  "joint_episode": args.joint_episode,
                                  "kinematic_only": args.kinematic_only,
                                  "offline_uncapped": args.max_time_s is None, "conditions": conditions},
               "priority_questions": {
                   "A": "rollout seed versus 20-50 major iterations without the realtime time cap",
                   "B": "DLS-until-feasible seed versus fixed two-step rollout",
                   "C": "single-SQP seeded Block-SQP trajectory refinement (compare final costs externally)",
                   "D": "boundary versus interior acceleration and jerk",
               },
               "episodes": rows, "aggregate": aggregate}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
