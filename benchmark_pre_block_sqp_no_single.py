"""TEMPORARILY DEPRECATED historical direct Block-SQP benchmark.

Block SQP is disabled and this script must not be used for new measurements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmark_pre_block_sqp import (
    TASKS,
    ExperimentTask,
    _is_best_candidate,
    _pre_targets,
    _trajectory_metrics,
    _write_json,
)
from benchmark_single_sqp_delta_q import (
    Condition,
    _conditions,
    _masked_symmetric_bounds,
)
from tasktol.control.block_sqp import BlockSQPIK, BlockSQPSettings
from tasktol.control.constrained_sqp import SQPSettings
from tasktol.control.ranged_ik import AxisTask, TaskKind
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


def _ratio(reference, candidate) -> dict[str, object]:
    return compare_trajectory_kinematics(reference, candidate).as_dict()


def _run_direct_condition(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles,
    entry_q: np.ndarray,
    targets,
    active_sequence: tuple[np.ndarray, ...],
    frame_sequence: tuple[np.ndarray, ...],
    rotation_tasks: tuple[AxisTask, ...],
    condition: Condition,
    max_epochs: int,
    output_dir: Path,
) -> dict[str, object]:
    data.qpos[handles.qpos_ids] = entry_q
    mujoco.mj_forward(model, data)
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=len(targets),
            sqp=SQPSettings(
                max_iterations=1,
                max_time_s=float("inf"),
                max_line_search_iterations=24,
                # Direct repeated-entry initialization activates hundreds of
                # bound/range rows simultaneously during elastic Phase-I.
                # The ordinary 96-iteration online budget is too small for
                # this deliberately cold, whole-horizon active-set solve.
                max_qp_iterations=1024,
                use_nullspace_reduction=True,
            ),
        ),
        condition.objective,
    )
    for axis, task in enumerate(rotation_tasks, start=3):
        block.set_axis_task(axis, task)

    output_dir.mkdir(parents=True, exist_ok=True)
    current_plan = np.repeat(entry_q[None, :], len(targets), axis=0)
    plans: dict[str, np.ndarray] = {"epoch_000_direct_seed": current_plan.copy()}
    epochs: list[dict[str, object]] = []
    reference_metrics: TrajectoryKinematicMetrics | None = None
    previous_feasible_metrics: TrajectoryKinematicMetrics | None = None
    best_metrics: TrajectoryKinematicMetrics | None = None
    best_plan: np.ndarray | None = None
    best_score = float("inf")
    best_epoch: int | None = None
    best_updates = 0
    first_feasible_epoch: int | None = None
    worsening_epochs = 0
    stop_reason = "maximum_epochs"

    for epoch in range(1, max_epochs + 1):
        candidate, diagnostics = block.solve_epoch(
            data,
            targets,
            active_sequence,
            frame_sequence,
            current_plan,
        )
        candidate_metrics = _trajectory_metrics(block.kinematics, candidate)
        eligible = diagnostics.step_succeeded
        if eligible and reference_metrics is None:
            reference_metrics = candidate_metrics
            first_feasible_epoch = epoch
        ratio_to_reference = (
            _ratio(reference_metrics, candidate_metrics)
            if eligible and reference_metrics is not None else None
        )
        ratio_to_previous = (
            _ratio(previous_feasible_metrics, candidate_metrics)
            if eligible and previous_feasible_metrics is not None else None
        )
        candidate_score = (
            float(ratio_to_reference["weighted_loss_ratio"])
            if ratio_to_reference is not None else float("inf")
        )
        best_updated = bool(
            eligible
            and (
                best_plan is None
                or _is_best_candidate(best_score, candidate_score, True)
            )
        )
        worse = bool(
            ratio_to_previous is not None
            and float(ratio_to_previous["weighted_loss_ratio"]) > 1.0 + 1e-12
        )
        if worse:
            worsening_epochs += 1
        if best_updated:
            best_plan = candidate.copy()
            best_metrics = candidate_metrics
            best_score = candidate_score
            best_epoch = epoch
            best_updates += 1
            plans[f"epoch_{epoch:03d}_best"] = candidate.copy()
        if eligible:
            previous_feasible_metrics = candidate_metrics

        plans[f"epoch_{epoch:03d}_candidate"] = candidate.copy()
        epochs.append({
            "epoch": epoch,
            "feasible_for_selection": eligible,
            "best_updated": best_updated,
            "candidate_worse_than_previous_feasible": worse,
            "metrics": candidate_metrics.as_dict(),
            "ratio_to_first_feasible": ratio_to_reference,
            "ratio_to_previous_feasible": ratio_to_previous,
            "block": asdict(diagnostics),
        })
        np.savez_compressed(output_dir / "plans.npz", **plans)
        _write_json(output_dir / "epochs.json", epochs)

        if not diagnostics.iteration_succeeded:
            stop_reason = "block_solver_failed"
            break
        current_plan = candidate
        if diagnostics.converged:
            stop_reason = "block_converged"
            break

    if best_plan is not None:
        plans["best"] = best_plan.copy()
    np.savez_compressed(output_dir / "plans.npz", **plans)
    success = best_plan is not None
    record = {
        "condition": condition.name,
        "objective_weights": asdict(condition.objective),
        "initialization": "entry_q repeated for every PRE frame",
        "success": success,
        "first_feasible_epoch": first_feasible_epoch,
        "best_epoch": best_epoch,
        "best_updates": best_updates,
        "worsening_epochs": worsening_epochs,
        "epochs_executed": len(epochs),
        "stop_reason": stop_reason,
        "epochs": epochs,
        "first_feasible_metrics": (
            reference_metrics.as_dict() if reference_metrics is not None else None
        ),
        "final_metrics": best_metrics.as_dict() if best_metrics is not None else None,
        "final_ratio_to_first_feasible": (
            _ratio(reference_metrics, best_metrics)
            if reference_metrics is not None and best_metrics is not None else None
        ),
        "plan_artifact": str(output_dir / "plans.npz"),
    }
    _write_json(output_dir / "result.json", record)
    return record


def _run_episode(
    task: ExperimentTask,
    seed: int,
    tolerance_deg: float,
    max_epochs: int,
    output_dir: Path,
) -> dict[str, object]:
    started = time.perf_counter()
    model = load_scene_model(task.scene, "panda")
    configure_contact_solver(model, 0.001)
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=task.scene)
    manager.activate(data, task.scene)
    ObjectLayoutRandomizer(
        model,
        manager,
        limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, seed)
    mujoco.mj_forward(model, data)
    entry_q = data.qpos[handles.qpos_ids].copy()
    position, rotation = ee_pose(data, handles)

    ground_truth = ground_truth_tolerance_bounds_rad(
        "panda", task.dataset_task_id, ManipulationPhase.PREGRASP,
    )
    mask = (ground_truth[0::2] > 0.0) | (ground_truth[1::2] > 0.0)
    bounds = _masked_symmetric_bounds(mask, tolerance_deg)
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=task.scene,
        task=task.task,
        profiles_rad={"pregrasp": ground_truth, "postgrasp": np.zeros(6)},
    )
    stage = oracle.stable_stage(ManipulationPhase.PREGRASP)
    tolerance_frame = rotation_matrix(
        stage.rotation.tolerance_frame_rotation_vector_base_rad,
    )
    executor = PresetTaskExecutor(model, handles)
    executor.start(task.task, task.scene, data, position, rotation)
    targets = _pre_targets(executor, position, rotation)
    active = np.concatenate((np.ones(3, dtype=bool), ~mask))
    active_sequence = tuple(active.copy() for _ in targets)
    frame_sequence = tuple(tolerance_frame.copy() for _ in targets)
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

    conditions = {
        condition.name: _run_direct_condition(
            model,
            data,
            handles,
            entry_q,
            targets,
            active_sequence,
            frame_sequence,
            rotation_tasks,
            condition,
            max_epochs,
            output_dir / condition.name,
        )
        for condition in _conditions()
    }
    record = {
        "dataset_task_id": task.dataset_task_id,
        "scene": task.scene,
        "task": task.task,
        "seed": seed,
        "phase": "pregrasp",
        "horizon": len(targets),
        "rotation_tolerance_mask": mask.astype(int).tolist(),
        "rotation_tolerance_bounds_rad": bounds.tolist(),
        "rotation_tolerance_deg": tolerance_deg,
        "conditions": conditions,
        "elapsed_s": time.perf_counter() - started,
    }
    _write_json(output_dir / "result.json", record)
    return record


def _aggregate(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for task in TASKS:
        selected = [
            episode for episode in episodes
            if episode.get("dataset_task_id") == task.dataset_task_id
            and "error" not in episode
        ]
        for condition in _conditions():
            records = [episode["conditions"][condition.name] for episode in selected]
            successful = [record for record in records if record["success"]]
            ratios = [
                float(record["final_ratio_to_first_feasible"]["weighted_loss_ratio"])
                for record in successful
            ]
            result.append({
                "dataset_task_id": task.dataset_task_id,
                "task": task.task,
                "condition": condition.name,
                "episodes": len(records),
                "successes": len(successful),
                "success_rate": len(successful) / len(records) if records else 0.0,
                "first_feasible_epoch": ({
                    "minimum": min(record["first_feasible_epoch"] for record in successful),
                    "mean": float(np.mean([
                        record["first_feasible_epoch"] for record in successful
                    ])),
                    "maximum": max(record["first_feasible_epoch"] for record in successful),
                } if successful else None),
                "episodes_improved_after_first_feasible": sum(
                    float(record["final_ratio_to_first_feasible"]["weighted_loss_ratio"])
                    < 1.0 - 1e-12
                    for record in successful
                ),
                "mean_final_weighted_ratio_to_first_feasible": (
                    float(np.mean(ratios)) if ratios else None
                ),
                "median_final_weighted_ratio_to_first_feasible": (
                    float(np.median(ratios)) if ratios else None
                ),
                "mean_final_metric_ratios_to_first_feasible": ({
                    name: float(np.mean([
                        record["final_ratio_to_first_feasible"]["metric_ratios"][name]
                        for record in successful
                    ]))
                    for name in KINEMATIC_METRIC_NAMES
                } if successful else None),
                "mean_best_epoch": (
                    float(np.mean([record["best_epoch"] for record in successful]))
                    if successful else None
                ),
                "total_worsening_epochs": sum(
                    int(record["worsening_epochs"]) for record in records
                ),
                "stop_reasons": {
                    reason: sum(record["stop_reason"] == reason for record in records)
                    for reason in sorted({record["stop_reason"] for record in records})
                },
            })
    return result


def _paired_final(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for task in TASKS:
        comparisons = []
        for episode in episodes:
            if episode.get("dataset_task_id") != task.dataset_task_id:
                continue
            original = episode["conditions"]["original_release_loss_0"]
            minimal = episode["conditions"]["delta_q_squared_only"]
            if not original["success"] or not minimal["success"]:
                continue
            comparisons.append(compare_trajectory_kinematics(
                TrajectoryKinematicMetrics.from_mapping(original["final_metrics"]),
                TrajectoryKinematicMetrics.from_mapping(minimal["final_metrics"]),
            ))
        ratios = [comparison.weighted_loss_ratio for comparison in comparisons]
        result.append({
            "dataset_task_id": task.dataset_task_id,
            "task": task.task,
            "paired_successes": len(comparisons),
            "delta_q_squared_better": sum(ratio < 1.0 for ratio in ratios),
            "mean_weighted_ratio_original_as_reference": (
                float(np.mean(ratios)) if ratios else None
            ),
            "median_weighted_ratio_original_as_reference": (
                float(np.median(ratios)) if ratios else None
            ),
            "mean_metric_ratios_original_as_reference": ({
                name: float(np.mean([
                    comparison.metric_ratios[name] for comparison in comparisons
                ]))
                for name in KINEMATIC_METRIC_NAMES
            } if comparisons else None),
        })
    return result


def _run_case(
    task: ExperimentTask,
    seed: int,
    tolerance_deg: float,
    max_epochs: int,
    episode_dir: Path,
) -> dict[str, object]:
    try:
        return _run_episode(
            task, seed, tolerance_deg, max_epochs, episode_dir,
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
        return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--tolerance-deg", type=float, default=45.0)
    parser.add_argument(
        "--workers", type=int, default=min(4, os.cpu_count() or 1),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/pre_block_sqp_no_single_45deg_20x3"),
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.max_epochs <= 0 or args.workers <= 0:
        raise ValueError("seeds, max-epochs and workers must be positive")
    if not 0.0 < args.tolerance_deg <= 90.0:
        raise ValueError("--tolerance-deg must be in (0, 90]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, object]] = []
    cases = [
        (task, seed, args.output_dir / task.dataset_task_id / f"seed_{seed:02d}")
        for task in TASKS
        for seed in range(args.seeds)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_case,
                task,
                seed,
                args.tolerance_deg,
                args.max_epochs,
                episode_dir,
            ): (task, seed)
            for task, seed, episode_dir in cases
        }
        for future in as_completed(futures):
            task, seed = futures[future]
            episode = future.result()
            episodes.append(episode)
            episodes.sort(key=lambda value: (
                next(
                    index for index, item in enumerate(TASKS)
                    if item.dataset_task_id == value["dataset_task_id"]
                ),
                int(value["seed"]),
            ))
            valid = [episode for episode in episodes if "error" not in episode]
            payload = {
                "experiment": "whole_pre_block_without_single_sqp_initializer",
                "configuration": {
                    "seeds_per_task": args.seeds,
                    "maximum_block_epochs": args.max_epochs,
                    "workers": args.workers,
                    "initialization": "entry_q repeated for every PRE frame",
                    "phase": "pregrasp only",
                    "block_horizon": "all pregrasp frames",
                    "rotation_tolerance_deg_on_masked_axes": args.tolerance_deg,
                    "block_major_iterations_per_epoch": 1,
                    "block_phase_one_for_infeasible_seed": True,
                    "block_nullspace_reduction_after_feasible": True,
                    "block_result_selection": (
                        "continue through metric regressions and publish the "
                        "best feasible full-pre score across all epochs"
                    ),
                    "conditions": {
                        condition.name: asdict(condition.objective)
                        for condition in _conditions()
                    },
                },
                "tasks": [asdict(task) for task in TASKS],
                "episodes": episodes,
                "aggregate": _aggregate(valid),
                "paired_final_comparison": _paired_final(valid),
            }
            _write_json(args.output_dir / "results.json", payload)
            conditions = episode.get("conditions", {})
            status = ", ".join(
                f"{name}={'ok' if record['success'] else record['stop_reason']}"
                for name, record in conditions.items()
            ) or episode.get("error", "error")
            print(
                f"[{len(episodes):02d}/{len(TASKS) * args.seeds}] "
                f"{task.dataset_task_id} seed={seed}: {status}",
                flush=True,
            )

    valid = [episode for episode in episodes if "error" not in episode]
    print(json.dumps(_aggregate(valid), ensure_ascii=False, indent=2))
    print(json.dumps(_paired_final(valid), ensure_ascii=False, indent=2))
    print(f"Saved: {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
