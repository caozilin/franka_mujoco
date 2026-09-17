"""TEMPORARILY DEPRECATED historical Block-SQP benchmark.

This script is retained only to document and reproduce old experiments. Block
SQP is disabled and must not be used for new measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from tasktol.config import TELEOP_DT
from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik import AxisTask, TaskKind
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.counterfactual.kinematic import (
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from tasktol.simulation.robot import configure_contact_solver, ee_pose, find_handles, set_home
from tasktol.simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    GEOMETRY_PLATE_BALL_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    SceneManager,
)
from tasktol.tasks.catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
)
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tolerance.prediction import ground_truth_tolerance_bounds_rad


@dataclass(frozen=True)
class ExperimentTask:
    dataset_task_id: str
    scene: str
    task: str


TASKS = (
    ExperimentTask("geometry_plate_ball", GEOMETRY_PLATE_BALL_SCENE, BALL_TO_PLATE_TASK),
    ExperimentTask(
        "adjust_cylindrical_bottle",
        ADJUST_CYLINDRICAL_BOTTLE_SCENE,
        ADJUST_BOTTLE_TASK,
    ),
    ExperimentTask(
        "geometry_plate_cylinder_upright",
        GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
        CYLINDER_TO_PLATE_TASK,
    ),
)


def _pre_targets(
    executor: PresetTaskExecutor,
    position: np.ndarray,
    rotation: np.ndarray,
) -> tuple[TargetPose, ...]:
    targets: list[TargetPose] = []
    current_position = position.copy()
    current_rotation = rotation.copy()
    for action in executor.actions:
        if action.gripper_closed:
            break
        current_position += action.value[:3]
        current_rotation = rotation_matrix(action.value[3:6]) @ current_rotation
        targets.append(TargetPose(current_position.copy(), current_rotation.copy()))
    if not targets:
        raise RuntimeError("Preset contains no Pre-grasp Cartesian frames")
    return tuple(targets)


def _trajectory_metrics(
    kinematics,
    plan: np.ndarray,
) -> TrajectoryKinematicMetrics:
    sums = np.zeros(4)
    previous_q = None
    previous_velocity = None
    previous_acceleration = None
    for q in np.asarray(plan, dtype=float):
        state = kinematics.evaluate(
            q,
            include_manipulability=True,
            include_link_points=False,
        )
        velocity = (
            np.zeros_like(q)
            if previous_q is None
            else (q - previous_q) / TELEOP_DT
        )
        acceleration = (
            np.zeros_like(q)
            if previous_velocity is None
            else (velocity - previous_velocity) / TELEOP_DT
        )
        jerk = (
            np.zeros_like(q)
            if previous_acceleration is None
            else (acceleration - previous_acceleration) / TELEOP_DT
        )
        sums += np.asarray((
            np.linalg.norm(velocity),
            np.linalg.norm(acceleration),
            np.linalg.norm(jerk),
            state.manipulability or 0.0,
        ))
        previous_q = q.copy()
        previous_velocity = velocity
        previous_acceleration = acceleration
    means = sums / len(plan)
    return TrajectoryKinematicMetrics(
        samples=len(plan),
        mean_joint_velocity_rad_s=float(means[0]),
        mean_joint_acceleration_rad_s2=float(means[1]),
        mean_joint_jerk_rad_s3=float(means[2]),
        mean_manipulability=float(means[3]),
    )


def _ratio(reference, candidate) -> dict[str, object]:
    return compare_trajectory_kinematics(reference, candidate).as_dict()


def _is_best_candidate(
    best_score: float,
    candidate_score: float,
    feasible: bool,
    *,
    tolerance: float = 1e-12,
) -> bool:
    """Return whether a feasible Block candidate strictly improves the best."""
    return bool(feasible and candidate_score < best_score - tolerance)


def _nominal_pose_seed(
    kinematics,
    handles,
    initial_q: np.ndarray,
    target: TargetPose,
    tolerance_frame: np.ndarray | None,
    *,
    max_iterations: int = 100,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build a hard-pose-feasible initializer for an offline SQP retry."""
    q = np.asarray(initial_q, dtype=float).copy()
    position_residual = float("inf")
    rotation_residual = float("inf")
    for iteration in range(max_iterations + 1):
        state = kinematics.evaluate(
            q,
            include_manipulability=False,
            include_link_points=False,
        )
        error = kinematics.pose_error(
            state,
            target.position,
            target.rotation,
            tolerance_frame,
        )
        position_residual = float(np.max(np.abs(error[:3])))
        rotation_residual = float(np.max(np.abs(error[3:])))
        if position_residual <= 1e-5 and rotation_residual <= 1e-4:
            return q, {
                "used": True,
                "iterations": iteration,
                "position_residual": position_residual,
                "rotation_residual": rotation_residual,
            }
        if iteration == max_iterations:
            break
        jacobian = kinematics.pose_error_jacobian(
            state,
            target.rotation,
            tolerance_frame,
        )
        damping = 1e-5
        step = np.linalg.solve(
            jacobian.T @ jacobian + damping * np.eye(q.size),
            -jacobian.T @ error,
        )
        peak = float(np.linalg.norm(step, ord=np.inf))
        if peak > 0.25:
            step *= 0.25 / peak
        q = np.clip(q + step, handles.joint_lower, handles.joint_upper)
    raise RuntimeError(
        "nominal pose initializer failed: "
        f"position={position_residual:.3e}, rotation={rotation_residual:.3e}",
    )


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    temporary.replace(path)


def _run_episode(
    experiment_task: ExperimentTask,
    seed: int,
    max_epochs: int,
    episode_dir: Path,
    objective_settings: ObjectiveSettings | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    model = load_scene_model(experiment_task.scene, "panda")
    configure_contact_solver(model, 0.001)
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=experiment_task.scene)
    manager.activate(data, experiment_task.scene)
    ObjectLayoutRandomizer(
        model,
        manager,
        limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, seed)
    mujoco.mj_forward(model, data)
    entry_q = data.qpos[handles.qpos_ids].copy()
    position, rotation = ee_pose(data, handles)

    bounds = ground_truth_tolerance_bounds_rad(
        "panda",
        experiment_task.dataset_task_id,
        ManipulationPhase.PREGRASP,
    )
    profiles = {
        "pregrasp": bounds,
        "postgrasp": np.zeros(6),
    }
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=experiment_task.scene,
        task=experiment_task.task,
        profiles_rad=profiles,
    )
    stage = oracle.stable_stage(ManipulationPhase.PREGRASP)
    tolerance_frame = rotation_matrix(
        stage.rotation.tolerance_frame_rotation_vector_base_rad,
    )
    negative = bounds[0::2]
    positive = bounds[1::2]
    mask = (negative > 0.0) | (positive > 0.0)

    executor = PresetTaskExecutor(model, handles)
    executor.start(
        experiment_task.task,
        experiment_task.scene,
        data,
        position,
        rotation,
    )
    targets = _pre_targets(executor, position, rotation)
    horizon = len(targets)
    active = np.concatenate((np.ones(3, dtype=bool), ~mask))
    active_sequence = (active.copy(),) * horizon
    frame_sequence = (tolerance_frame.copy(),) * horizon
    objective_settings = (
        objective_settings or ObjectiveSettings.reference_defaults()
    )

    single = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(
            max_iterations=50,
            max_time_s=float("inf"),
            max_line_search_iterations=24,
            # Keep the warm-start controller on its normal full-space SQP
            # path.  The experiment's required null-space method applies to
            # the whole-stage Block optimizer below.
            use_nullspace_reduction=False,
        ),
        objective_settings,
    )
    rotation_tasks: list[AxisTask] = []
    for axis in range(3):
        task = (
            AxisTask(
                TaskKind.FLAT_RANGE,
                lower=-float(negative[axis]),
                upper=float(positive[axis]),
            )
            if mask[axis]
            else AxisTask(TaskKind.SPECIFIC)
        )
        rotation_tasks.append(task)
        single.set_axis_task(axis + 3, task)

    warm_plan: list[np.ndarray] = []
    single_steps: list[dict[str, object]] = []
    for index, target in enumerate(targets):
        attempts: list[dict[str, object]] = []
        for attempt_index in range(2):
            mode = single.solver.settings.use_nullspace_reduction
            q, diagnostics = single.solve(data, target, active, tolerance_frame)
            attempts.append({
                "attempt": attempt_index + 1,
                "nullspace_reduction": mode,
                "feasible": diagnostics.feasible,
                "status": diagnostics.status,
                "iterations": diagnostics.iterations,
                "qp_iterations": diagnostics.qp_iterations,
                "cost": diagnostics.cost,
                "position_residual": diagnostics.position_residual,
                "strict_rotation_residual": diagnostics.strict_rotation_residual,
                "tolerance_violation": diagnostics.effective_constraint_violation,
            })
            if diagnostics.feasible:
                break
            # The two algebraically equivalent QP paths have different
            # numerical failure sets near redundant Cartesian constraints.
            # Retry once with the other path, preserving the controller's
            # already accepted receding-history state.
            single.solver.settings = replace(
                single.solver.settings,
                use_nullspace_reduction=not mode,
            )
            single.solver.reset()
        initializer = {"used": False}
        if not diagnostics.feasible:
            seed_q, initializer = _nominal_pose_seed(
                single.kinematics,
                handles,
                data.qpos[handles.qpos_ids],
                target,
                tolerance_frame,
            )
            single.set_warm_start(seed_q)
            mode = single.solver.settings.use_nullspace_reduction
            q, diagnostics = single.solve(data, target, active, tolerance_frame)
            attempts.append({
                "attempt": 3,
                "nullspace_reduction": mode,
                "nominal_pose_initializer": True,
                "feasible": diagnostics.feasible,
                "status": diagnostics.status,
                "iterations": diagnostics.iterations,
                "qp_iterations": diagnostics.qp_iterations,
                "cost": diagnostics.cost,
                "position_residual": diagnostics.position_residual,
                "strict_rotation_residual": diagnostics.strict_rotation_residual,
                "tolerance_violation": diagnostics.effective_constraint_violation,
            })
        warm_plan.append(q.copy())
        single_steps.append({
            "index": index,
            "attempts": attempts,
            "initializer": initializer,
            "selected_nullspace_reduction": (
                single.solver.settings.use_nullspace_reduction
            ),
            "feasible": diagnostics.feasible,
            "status": diagnostics.status,
            "iterations": diagnostics.iterations,
            "qp_iterations": diagnostics.qp_iterations,
            "cost": diagnostics.cost,
            "position_residual": diagnostics.position_residual,
            "strict_rotation_residual": diagnostics.strict_rotation_residual,
            "tolerance_violation": diagnostics.effective_constraint_violation,
        })
        if not diagnostics.feasible:
            raise RuntimeError(
                f"single SQP warm start failed at pre knot {index}: "
                f"{diagnostics.status}; attempts={attempts}",
            )
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)
    warm = np.asarray(warm_plan)
    warm_metrics = _trajectory_metrics(single.kinematics, warm)

    data.qpos[handles.qpos_ids] = entry_q
    mujoco.mj_forward(model, data)
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=horizon,
            sqp=SQPSettings(
                max_iterations=1,
                max_time_s=float("inf"),
                max_qp_iterations=96,
                use_nullspace_reduction=True,
            ),
        ),
        objective_settings,
    )
    for axis, task in enumerate(rotation_tasks, start=3):
        block.set_axis_task(axis, task)

    episode_dir.mkdir(parents=True, exist_ok=True)
    plans: dict[str, np.ndarray] = {"epoch_000": warm.copy()}
    epochs: list[dict[str, object]] = [{
        "epoch": 0,
        "source": "single_sqp_warm_start",
        "accepted": True,
        "metrics": warm_metrics.as_dict(),
        "ratio_to_warm_start": _ratio(warm_metrics, warm_metrics),
    }]
    current_plan = warm.copy()
    previous_metrics = warm_metrics
    best_plan = warm.copy()
    best_metrics = warm_metrics
    best_score = 1.0
    best_epoch = 0
    best_updates = 0
    stop_reason = "maximum_epochs"
    first_worse_epoch = None
    worsening_epochs = 0

    for epoch in range(1, max_epochs + 1):
        candidate, diagnostics = block.solve_epoch(
            data,
            targets,
            active_sequence,
            frame_sequence,
            current_plan,
        )
        candidate_metrics = _trajectory_metrics(block.kinematics, candidate)
        ratio_to_warm = _ratio(warm_metrics, candidate_metrics)
        ratio_to_previous = _ratio(previous_metrics, candidate_metrics)
        candidate_score = float(ratio_to_warm["weighted_loss_ratio"])
        worse = (
            float(ratio_to_previous["weighted_loss_ratio"]) > 1.0 + 1e-12
        )
        best_updated = _is_best_candidate(
            best_score,
            candidate_score,
            diagnostics.step_succeeded,
        )
        plans[f"epoch_{epoch:03d}_candidate"] = candidate.copy()
        epoch_record = {
            "epoch": epoch,
            "accepted": best_updated,
            "best_updated": best_updated,
            "candidate_worse": worse,
            "metrics": candidate_metrics.as_dict(),
            "ratio_to_warm_start": ratio_to_warm,
            "ratio_to_previous_candidate": ratio_to_previous,
            "block": asdict(diagnostics),
        }
        epochs.append(epoch_record)
        np.savez_compressed(episode_dir / "plans.npz", **plans)
        _write_json(episode_dir / "epochs.json", epochs)

        if worse:
            worsening_epochs += 1
            if first_worse_epoch is None:
                first_worse_epoch = epoch
        if not diagnostics.iteration_succeeded:
            stop_reason = "block_solver_failed"
            break
        # Always continue from the optimizer's latest iterate.  The external
        # kinematic score only selects the best publishable Block result; it
        # no longer changes or terminates the optimization path.
        current_plan = candidate
        previous_metrics = candidate_metrics
        if best_updated:
            best_plan = candidate.copy()
            best_metrics = candidate_metrics
            best_score = candidate_score
            best_epoch = epoch
            best_updates += 1
            plans[f"epoch_{epoch:03d}_best"] = candidate.copy()
        if diagnostics.converged or diagnostics.optimality <= 1e-7:
            stop_reason = "block_converged"
            break

    plans["best"] = best_plan.copy()
    np.savez_compressed(episode_dir / "plans.npz", **plans)
    record = {
        "dataset_task_id": experiment_task.dataset_task_id,
        "scene": experiment_task.scene,
        "task": experiment_task.task,
        "seed": seed,
        "phase": "pregrasp",
        "horizon": horizon,
        "rotation_tolerance_mask": mask.astype(int).tolist(),
        "rotation_tolerance_bounds_rad": bounds.tolist(),
        "tolerance_frame": tolerance_frame.tolist(),
        "objective_weights": asdict(objective_settings),
        "single_sqp_steps": single_steps,
        "epochs": epochs,
        "accepted_epochs": best_updates,
        "best_epoch": best_epoch,
        "first_worse_epoch": first_worse_epoch,
        "worsening_epochs": worsening_epochs,
        "stop_reason": stop_reason,
        "warm_start_metrics": warm_metrics.as_dict(),
        "final_metrics": best_metrics.as_dict(),
        "final_ratio_to_warm_start": _ratio(warm_metrics, best_metrics),
        "elapsed_s": time.perf_counter() - started,
        "plan_artifact": str(episode_dir / "plans.npz"),
    }
    _write_json(episode_dir / "result.json", record)
    return record


def _aggregate(records: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for task in TASKS:
        selected = [
            record for record in records
            if record.get("dataset_task_id") == task.dataset_task_id
        ]
        completed = [record for record in selected if "error" not in record]
        ratios = [
            float(record["final_ratio_to_warm_start"]["weighted_loss_ratio"])
            for record in completed
        ]
        first_epochs = [
            record["epochs"][1]
            for record in completed
            if len(record["epochs"]) > 1
        ]
        successful_first = [
            epoch for epoch in first_epochs
            if epoch["block"]["step_succeeded"]
        ]
        first_ratios = [
            float(epoch["ratio_to_warm_start"]["weighted_loss_ratio"])
            for epoch in successful_first
        ]
        metric_names = (
            "mean_joint_velocity_rad_s",
            "mean_joint_acceleration_rad_s2",
            "mean_joint_jerk_rad_s3",
            "mean_manipulability",
        )
        horizons = [int(record["horizon"]) for record in completed]
        result.append({
            "dataset_task_id": task.dataset_task_id,
            "scene": task.scene,
            "task": task.task,
            "episodes_requested": len(selected),
            "episodes_completed": len(completed),
            "episodes_failed": len(selected) - len(completed),
            "first_candidate_worse": sum(
                record.get("first_worse_epoch") == 1 for record in completed
            ),
            "first_block_steps_succeeded": len(successful_first),
            "episodes_with_accepted_block_step": sum(
                int(record["accepted_epochs"]) > 0 for record in completed
            ),
            "total_accepted_block_steps": sum(
                int(record["accepted_epochs"]) for record in completed
            ),
            "mean_accepted_epochs": (
                float(np.mean([record["accepted_epochs"] for record in completed]))
                if completed else 0.0
            ),
            "horizon_frames": ({
                "minimum": min(horizons),
                "mean": float(np.mean(horizons)),
                "maximum": max(horizons),
            } if horizons else None),
            "first_successful_block_weighted_ratio": ({
                "minimum": min(first_ratios),
                "mean": float(np.mean(first_ratios)),
                "maximum": max(first_ratios),
            } if first_ratios else None),
            "first_successful_block_mean_metric_ratios": ({
                name: float(np.mean([
                    epoch["ratio_to_warm_start"]["metric_ratios"][name]
                    for epoch in successful_first
                ]))
                for name in metric_names
            } if successful_first else None),
            "objective_decreased_but_metric_worsened": sum(
                bool(epoch["candidate_worse"])
                and float(epoch["block"]["cost"])
                < float(epoch["block"]["seed_cost"])
                for epoch in successful_first
            ),
            "episodes_using_nominal_pose_initializer": sum(
                any(step["initializer"]["used"] for step in record["single_sqp_steps"])
                for record in completed
            ),
            "mean_final_weighted_ratio": float(np.mean(ratios)) if ratios else None,
            "minimum_final_weighted_ratio": min(ratios) if ratios else None,
            "maximum_final_weighted_ratio": max(ratios) if ratios else None,
            "stop_reasons": {
                reason: sum(record.get("stop_reason") == reason for record in completed)
                for reason in sorted({str(record.get("stop_reason")) for record in completed})
            },
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument(
        "--objective-profile",
        choices=("reference", "kinematic-only"),
        default="reference",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.max_epochs <= 0:
        raise ValueError("seeds and max-epochs must be positive")
    objective_settings = (
        ObjectiveSettings.kinematic_only()
        if args.objective_profile == "kinematic-only"
        else ObjectiveSettings.reference_defaults()
    )
    if args.output_dir is None:
        directory_name = (
            "pre_block_sqp_kinematic_only_guarded_20x3"
            if args.objective_profile == "kinematic-only"
            else "pre_block_sqp_guarded_20x3"
        )
        args.output_dir = Path("analysis_results") / directory_name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for task in TASKS:
        for seed in range(args.seeds):
            episode_dir = args.output_dir / task.dataset_task_id / f"seed_{seed:02d}"
            try:
                record = _run_episode(
                    task,
                    seed,
                    args.max_epochs,
                    episode_dir,
                    objective_settings,
                )
            except Exception as error:
                record = {
                    "dataset_task_id": task.dataset_task_id,
                    "scene": task.scene,
                    "task": task.task,
                    "seed": seed,
                    "error": f"{type(error).__name__}: {error}",
                }
                episode_dir.mkdir(parents=True, exist_ok=True)
                _write_json(episode_dir / "result.json", record)
            records.append(record)
            _write_json(args.output_dir / "results.json", {
                "experiment": "guarded_pre_block_sqp",
                "configuration": {
                    "seeds_per_task": args.seeds,
                    "maximum_epochs": args.max_epochs,
                    "phase": "pregrasp only; stop before first gripper-close action",
                    "block_horizon": "all pregrasp frames in each randomized episode",
                    "objective_profile": args.objective_profile,
                    "objective_weights": asdict(objective_settings),
                    "block_major_iterations_per_epoch": 1,
                    "single_sqp_nullspace_reduction": False,
                    "single_sqp_alternate_qp_retry": True,
                    "single_sqp_nominal_pose_initializer_on_failure": True,
                    "block_nullspace_reduction": True,
                    "block_result_selection": "continue through metric regressions and publish the best feasible full-pre kinematic score across all epochs",
                },
                "tasks": [asdict(value) for value in TASKS],
                "episodes": records,
                "aggregate": _aggregate(records),
            })
            status = record.get("error", record.get("stop_reason"))
            print(
                f"[{len(records):02d}/{len(TASKS) * args.seeds}] "
                f"{task.dataset_task_id} seed={seed} {status}",
                flush=True,
            )
    print(json.dumps(_aggregate(records), ensure_ascii=False, indent=2))
    print(f"Saved: {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
