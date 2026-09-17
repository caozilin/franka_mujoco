"""Compare reference single-step SQP against an exact squared-delta-q loss.

The benchmark is kinematic and pregrasp-only. Both conditions consume the
same randomized preset targets and the same task mask with +/-45 degree
rotation bounds. An episode succeeds only if every pregrasp knot produces a
publishable SQP result; no fallback IK or alternate QP retry is used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmark_pre_block_sqp import (
    TASKS,
    ExperimentTask,
    _pre_targets,
    _trajectory_metrics,
    _write_json,
)
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.ranged_ik import AxisTask, TaskKind
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.counterfactual.kinematic import (
    KINEMATIC_METRIC_NAMES,
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from tasktol.geometry import rotation_matrix
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from tasktol.simulation.robot import (
    configure_contact_solver,
    ee_pose,
    find_handles,
    set_home,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tolerance.prediction import ground_truth_tolerance_bounds_rad


@dataclass(frozen=True)
class Condition:
    name: str
    objective: ObjectiveSettings


def _conditions() -> tuple[Condition, ...]:
    original = replace(
        ObjectiveSettings.reference_defaults(),
        release_loss_weight=0.0,
        release_loss_offset=0.0,
        release_loss_gain=0.0,
    )
    return (
        Condition("original_release_loss_0", original),
        Condition(
            "delta_q_squared_only",
            ObjectiveSettings.delta_q_squared_only(),
        ),
    )


def _masked_symmetric_bounds(
    mask: np.ndarray,
    tolerance_deg: float,
) -> np.ndarray:
    radians = np.radians(float(tolerance_deg))
    bounds = np.zeros(6, dtype=float)
    bounds[0::2] = np.where(mask, radians, 0.0)
    bounds[1::2] = np.where(mask, radians, 0.0)
    return bounds


def _diagnostics_record(index: int, diagnostics) -> dict[str, object]:
    return {
        "index": index,
        "feasible": diagnostics.feasible,
        "status": diagnostics.status,
        "iterations": diagnostics.iterations,
        "qp_iterations": diagnostics.qp_iterations,
        "optimality": diagnostics.optimality,
        "elapsed_ms": diagnostics.elapsed_ms,
        "cost": diagnostics.cost,
        "task_costs": diagnostics.task_costs,
        "position_residual": diagnostics.position_residual,
        "strict_rotation_residual": diagnostics.strict_rotation_residual,
        "tolerance_violation": diagnostics.effective_constraint_violation,
    }


def _run_condition(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles,
    entry_q: np.ndarray,
    targets,
    active: np.ndarray,
    tolerance_frame: np.ndarray,
    rotation_tasks: tuple[AxisTask, ...],
    condition: Condition,
) -> tuple[dict[str, object], np.ndarray]:
    data.qpos[handles.qpos_ids] = entry_q
    mujoco.mj_forward(model, data)
    controller = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(
            max_iterations=50,
            max_time_s=float("inf"),
            max_line_search_iterations=24,
            max_qp_iterations=96,
            use_nullspace_reduction=False,
        ),
        condition.objective,
    )
    for axis, task in enumerate(rotation_tasks, start=3):
        controller.set_axis_task(axis, task)

    started = time.perf_counter()
    plan: list[np.ndarray] = []
    steps: list[dict[str, object]] = []
    failed_knot: int | None = None
    for index, target in enumerate(targets):
        q, diagnostics = controller.solve(
            data,
            target,
            active,
            tolerance_frame,
        )
        steps.append(_diagnostics_record(index, diagnostics))
        if not diagnostics.feasible:
            failed_knot = index
            break
        plan.append(q.copy())
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)

    plan_array = np.asarray(plan, dtype=float).reshape(
        -1, handles.spec.arm_dof,
    )
    metrics = (
        _trajectory_metrics(controller.kinematics, plan_array)
        if len(plan_array)
        else TrajectoryKinematicMetrics()
    )
    success = failed_knot is None and len(plan_array) == len(targets)
    return ({
        "condition": condition.name,
        "objective_weights": asdict(condition.objective),
        "success": success,
        "completed_knots": len(plan_array),
        "horizon": len(targets),
        "failed_knot": failed_knot,
        "failure_status": (
            None if failed_knot is None else steps[-1]["status"]
        ),
        "trajectory_kinematics": (
            metrics.as_dict() if success else None
        ),
        "successful_prefix_kinematics": metrics.as_dict(),
        "steps": steps,
        "elapsed_s": time.perf_counter() - started,
    }, plan_array)


def _run_episode(
    experiment_task: ExperimentTask,
    seed: int,
    tolerance_deg: float,
    output_dir: Path,
) -> dict[str, object]:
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

    ground_truth = ground_truth_tolerance_bounds_rad(
        "panda",
        experiment_task.dataset_task_id,
        ManipulationPhase.PREGRASP,
    )
    mask = (ground_truth[0::2] > 0.0) | (ground_truth[1::2] > 0.0)
    bounds = _masked_symmetric_bounds(mask, tolerance_deg)
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=experiment_task.scene,
        task=experiment_task.task,
        # The production annotation schema caps labels at 30 degrees. This
        # benchmark only reuses its stable coordinate frame; the experimental
        # SQP bounds below are intentionally the requested +/-45 degrees.
        profiles_rad={"pregrasp": ground_truth, "postgrasp": np.zeros(6)},
    )
    stage = oracle.stable_stage(ManipulationPhase.PREGRASP)
    tolerance_frame = rotation_matrix(
        stage.rotation.tolerance_frame_rotation_vector_base_rad,
    )

    executor = PresetTaskExecutor(model, handles)
    executor.start(
        experiment_task.task,
        experiment_task.scene,
        data,
        position,
        rotation,
    )
    targets = _pre_targets(executor, position, rotation)
    active = np.concatenate((np.ones(3, dtype=bool), ~mask))
    rotation_tasks = tuple(
        AxisTask(
            TaskKind.FLAT_RANGE,
            lower=-float(bounds[2 * axis]),
            upper=float(bounds[2 * axis + 1]),
        )
        if mask[axis]
        else AxisTask(TaskKind.SPECIFIC)
        for axis in range(3)
    )

    condition_records: dict[str, dict[str, object]] = {}
    plans: dict[str, np.ndarray] = {}
    for condition in _conditions():
        record, plan = _run_condition(
            model,
            data,
            handles,
            entry_q,
            targets,
            active,
            tolerance_frame,
            rotation_tasks,
            condition,
        )
        condition_records[condition.name] = record
        plans[condition.name] = plan

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "plans.npz", **plans)
    episode = {
        "dataset_task_id": experiment_task.dataset_task_id,
        "scene": experiment_task.scene,
        "task": experiment_task.task,
        "seed": seed,
        "phase": "pregrasp",
        "horizon": len(targets),
        "rotation_tolerance_mask": mask.astype(int).tolist(),
        "rotation_tolerance_bounds_rad": bounds.tolist(),
        "rotation_tolerance_deg": tolerance_deg,
        "tolerance_frame": tolerance_frame.tolist(),
        "conditions": condition_records,
        "plan_artifact": str(output_dir / "plans.npz"),
    }
    _write_json(output_dir / "result.json", episode)
    return episode


def _mean_metrics(records: list[dict[str, object]]) -> dict[str, float] | None:
    if not records:
        return None
    return {
        name: float(np.mean([
            record["trajectory_kinematics"][name]
            for record in records
        ]))
        for name in KINEMATIC_METRIC_NAMES
    }


def _aggregate(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    aggregate: list[dict[str, object]] = []
    for task in TASKS:
        task_episodes = [
            episode for episode in episodes
            if episode["dataset_task_id"] == task.dataset_task_id
        ]
        for condition in _conditions():
            records = [
                episode["conditions"][condition.name]
                for episode in task_episodes
            ]
            successful = [record for record in records if record["success"]]
            failure_statuses = sorted({
                str(record["failure_status"])
                for record in records if not record["success"]
            })
            aggregate.append({
                "dataset_task_id": task.dataset_task_id,
                "task": task.task,
                "condition": condition.name,
                "episodes": len(records),
                "successes": len(successful),
                "success_rate": (
                    len(successful) / len(records) if records else 0.0
                ),
                "mean_trajectory_kinematics_successes": _mean_metrics(
                    successful,
                ),
                "failure_statuses": {
                    status: sum(
                        record["failure_status"] == status
                        for record in records
                    )
                    for status in failure_statuses
                },
            })
    return aggregate


def _paired_comparison(
    episodes: list[dict[str, object]],
) -> list[dict[str, object]]:
    comparisons: list[dict[str, object]] = []
    reference_name = "original_release_loss_0"
    candidate_name = "delta_q_squared_only"
    for task in TASKS:
        paired = []
        for episode in episodes:
            if episode["dataset_task_id"] != task.dataset_task_id:
                continue
            reference = episode["conditions"][reference_name]
            candidate = episode["conditions"][candidate_name]
            if not reference["success"] or not candidate["success"]:
                continue
            paired.append(compare_trajectory_kinematics(
                TrajectoryKinematicMetrics.from_mapping(
                    reference["trajectory_kinematics"],
                ),
                TrajectoryKinematicMetrics.from_mapping(
                    candidate["trajectory_kinematics"],
                ),
            ))
        comparisons.append({
            "dataset_task_id": task.dataset_task_id,
            "task": task.task,
            "paired_successes": len(paired),
            "delta_q_squared_better": sum(
                result.weighted_loss_ratio < 1.0 for result in paired
            ),
            "mean_weighted_ratio_original_as_reference": (
                float(np.mean([result.weighted_loss_ratio for result in paired]))
                if paired else None
            ),
            "mean_metric_ratios_original_as_reference": ({
                name: float(np.mean([
                    result.metric_ratios[name] for result in paired
                ]))
                for name in KINEMATIC_METRIC_NAMES
            } if paired else None),
        })
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--tolerance-deg", type=float, default=45.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/single_sqp_delta_q_45deg_20x3"),
    )
    args = parser.parse_args()
    if args.seeds <= 0:
        raise ValueError("--seeds must be positive")
    if not 0.0 < args.tolerance_deg <= 90.0:
        raise ValueError("--tolerance-deg must be in (0, 90]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, object]] = []
    for task in TASKS:
        for seed in range(args.seeds):
            episode_dir = (
                args.output_dir / task.dataset_task_id / f"seed_{seed:02d}"
            )
            try:
                episode = _run_episode(
                    task,
                    seed,
                    args.tolerance_deg,
                    episode_dir,
                )
            except Exception as error:
                episode = {
                    "dataset_task_id": task.dataset_task_id,
                    "scene": task.scene,
                    "task": task.task,
                    "seed": seed,
                    "error": f"{type(error).__name__}: {error}",
                }
                episode_dir.mkdir(parents=True, exist_ok=True)
                _write_json(episode_dir / "result.json", episode)
            episodes.append(episode)
            valid = [value for value in episodes if "error" not in value]
            payload = {
                "experiment": "single_sqp_delta_q_squared_45deg",
                "configuration": {
                    "seeds_per_task": args.seeds,
                    "phase": "pregrasp only",
                    "success_definition": (
                        "every pregrasp knot returns a publishable SQP result"
                    ),
                    "fallback_ik_or_qp_retry": False,
                    "rotation_tolerance_deg_on_masked_axes": (
                        args.tolerance_deg
                    ),
                    "conditions": {
                        condition.name: asdict(condition.objective)
                        for condition in _conditions()
                    },
                },
                "tasks": [asdict(value) for value in TASKS],
                "episodes": episodes,
                "aggregate": _aggregate(valid),
                "paired_comparison": _paired_comparison(valid),
            }
            _write_json(args.output_dir / "results.json", payload)
            conditions = episode.get("conditions", {})
            status = ", ".join(
                f"{name}={'ok' if value['success'] else 'failed'}"
                for name, value in conditions.items()
            ) or episode.get("error", "error")
            print(
                f"[{len(episodes):02d}/{len(TASKS) * args.seeds}] "
                f"{task.dataset_task_id} seed={seed}: {status}",
                flush=True,
            )
    print(json.dumps(_aggregate(valid), ensure_ascii=False, indent=2))
    print(json.dumps(_paired_comparison(valid), ensure_ascii=False, indent=2))
    print(f"Saved: {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
