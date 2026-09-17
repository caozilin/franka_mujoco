"""TEMPORARILY DEPRECATED historical Block-SQP loss benchmark.

Block SQP is disabled and this script must not be used for new measurements.
It remains in the repository only for old experiment provenance.

For every paired task/seed, each condition first builds its own PRE trajectory
with the corresponding single-step SQP objective.  The complete trajectory is
then the initializer of a Block SQP whose horizon is every PRE frame.  One
major Block iteration is evaluated at a time and a full-trajectory kinematic
guard stops before accepting the first worsening candidate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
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
    _run_condition as _run_single_condition,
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


def _metric_ratio(
    reference: TrajectoryKinematicMetrics,
    candidate: TrajectoryKinematicMetrics,
) -> dict[str, object]:
    return compare_trajectory_kinematics(reference, candidate).as_dict()


def _run_block_condition(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles,
    entry_q: np.ndarray,
    targets,
    active_sequence: tuple[np.ndarray, ...],
    frame_sequence: tuple[np.ndarray, ...],
    rotation_tasks: tuple[AxisTask, ...],
    condition: Condition,
    single_record: dict[str, object],
    warm_plan: np.ndarray,
    max_epochs: int,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not single_record["success"]:
        record = {
            "condition": condition.name,
            "objective_weights": asdict(condition.objective),
            "single_sqp": single_record,
            "warm_start_success": False,
            "block_attempted": False,
            "block_success": False,
            "accepted_block_epochs": 0,
            "best_epoch": None,
            "first_worse_epoch": None,
            "worsening_epochs": 0,
            "stop_reason": "single_sqp_warm_start_failed",
            "epochs": [],
            "warm_start_metrics": None,
            "final_metrics": None,
            "final_ratio_to_warm_start": None,
        }
        _write_json(output_dir / "result.json", record)
        return record

    warm_metrics = TrajectoryKinematicMetrics.from_mapping(
        single_record["trajectory_kinematics"],
    )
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
                max_qp_iterations=96,
                use_nullspace_reduction=True,
            ),
        ),
        condition.objective,
    )
    for axis, task in enumerate(rotation_tasks, start=3):
        block.set_axis_task(axis, task)

    plans: dict[str, np.ndarray] = {"epoch_000": warm_plan.copy()}
    epochs: list[dict[str, object]] = [{
        "epoch": 0,
        "source": "single_sqp_warm_start",
        "accepted": True,
        "metrics": warm_metrics.as_dict(),
        "ratio_to_warm_start": _metric_ratio(warm_metrics, warm_metrics),
    }]
    current_plan = warm_plan.copy()
    previous_metrics = warm_metrics
    best_plan = warm_plan.copy()
    best_metrics = warm_metrics
    best_score = 1.0
    best_epoch = 0
    best_updates = 0
    first_worse_epoch: int | None = None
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
        ratio_to_warm = _metric_ratio(warm_metrics, candidate_metrics)
        ratio_to_previous = _metric_ratio(previous_metrics, candidate_metrics)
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
        epochs.append({
            "epoch": epoch,
            "accepted": best_updated,
            "best_updated": best_updated,
            "candidate_worse": worse,
            "metrics": candidate_metrics.as_dict(),
            "ratio_to_warm_start": ratio_to_warm,
            "ratio_to_previous_candidate": ratio_to_previous,
            "block": asdict(diagnostics),
        })
        np.savez_compressed(output_dir / "plans.npz", **plans)
        _write_json(output_dir / "epochs.json", epochs)

        if worse:
            worsening_epochs += 1
            if first_worse_epoch is None:
                first_worse_epoch = epoch
        if not diagnostics.iteration_succeeded:
            stop_reason = "block_solver_failed"
            break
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
    np.savez_compressed(output_dir / "plans.npz", **plans)
    record = {
        "condition": condition.name,
        "objective_weights": asdict(condition.objective),
        "single_sqp": single_record,
        "warm_start_success": True,
        "block_attempted": True,
        "block_success": bool(
            len(epochs) > 1 and epochs[1]["block"]["step_succeeded"]
        ),
        "accepted_block_epochs": best_updates,
        "best_epoch": best_epoch,
        "first_worse_epoch": first_worse_epoch,
        "worsening_epochs": worsening_epochs,
        "stop_reason": stop_reason,
        "epochs": epochs,
        "warm_start_metrics": warm_metrics.as_dict(),
        "final_metrics": best_metrics.as_dict(),
        "final_ratio_to_warm_start": _metric_ratio(
            warm_metrics,
            best_metrics,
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
        "panda",
        task.dataset_task_id,
        ManipulationPhase.PREGRASP,
    )
    mask = (ground_truth[0::2] > 0.0) | (ground_truth[1::2] > 0.0)
    bounds = _masked_symmetric_bounds(mask, tolerance_deg)
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=task.scene,
        task=task.task,
        # The annotation oracle only supplies the stable coordinate frame.
        # Experimental SQP bounds are the requested +/-45 degrees below.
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

    conditions: dict[str, dict[str, object]] = {}
    for condition in _conditions():
        single_record, warm_plan = _run_single_condition(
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
        conditions[condition.name] = _run_block_condition(
            model,
            data,
            handles,
            entry_q,
            targets,
            active_sequence,
            frame_sequence,
            rotation_tasks,
            condition,
            single_record,
            warm_plan,
            max_epochs,
            output_dir / condition.name,
        )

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
        "tolerance_frame": tolerance_frame.tolist(),
        "conditions": conditions,
        "elapsed_s": time.perf_counter() - started,
    }
    _write_json(output_dir / "result.json", record)
    return record


def _mean_metric_ratios(records: list[dict[str, object]]) -> dict[str, float] | None:
    if not records:
        return None
    return {
        name: float(np.mean([
            record["final_ratio_to_warm_start"]["metric_ratios"][name]
            for record in records
        ]))
        for name in KINEMATIC_METRIC_NAMES
    }


def _aggregate(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    aggregate: list[dict[str, object]] = []
    for task in TASKS:
        task_episodes = [
            episode for episode in episodes
            if episode.get("dataset_task_id") == task.dataset_task_id
            and "error" not in episode
        ]
        for condition in _conditions():
            records = [
                episode["conditions"][condition.name]
                for episode in task_episodes
            ]
            warm = [record for record in records if record["warm_start_success"]]
            block = [record for record in records if record["block_success"]]
            accepted = [
                record for record in warm
                if record["accepted_block_epochs"] > 0
            ]
            final_ratios = [
                float(record["final_ratio_to_warm_start"]["weighted_loss_ratio"])
                for record in warm
            ]
            aggregate.append({
                "dataset_task_id": task.dataset_task_id,
                "task": task.task,
                "condition": condition.name,
                "episodes": len(records),
                "warm_start_successes": len(warm),
                "warm_start_success_rate": len(warm) / len(records) if records else 0.0,
                "first_block_step_successes": len(block),
                "first_block_step_success_rate": len(block) / len(records) if records else 0.0,
                "first_block_step_success_rate_given_warm_start": (
                    len(block) / len(warm) if warm else 0.0
                ),
                "episodes_with_accepted_block_step": len(accepted),
                "first_candidate_worse": sum(
                    record["first_worse_epoch"] == 1 for record in warm
                ),
                "total_accepted_block_epochs": sum(
                    int(record["accepted_block_epochs"]) for record in warm
                ),
                "mean_final_weighted_ratio_to_warm_start": (
                    float(np.mean(final_ratios)) if final_ratios else None
                ),
                "median_final_weighted_ratio_to_warm_start": (
                    float(np.median(final_ratios)) if final_ratios else None
                ),
                "mean_final_metric_ratios_to_warm_start": _mean_metric_ratios(warm),
                "stop_reasons": {
                    reason: sum(record["stop_reason"] == reason for record in records)
                    for reason in sorted({record["stop_reason"] for record in records})
                },
            })
    return aggregate


def _paired_final_comparison(
    episodes: list[dict[str, object]],
) -> list[dict[str, object]]:
    original_name = "original_release_loss_0"
    minimal_name = "delta_q_squared_only"
    result: list[dict[str, object]] = []
    for task in TASKS:
        paired = []
        for episode in episodes:
            if (
                episode.get("dataset_task_id") != task.dataset_task_id
                or "error" in episode
            ):
                continue
            original = episode["conditions"][original_name]
            minimal = episode["conditions"][minimal_name]
            if not original["block_success"] or not minimal["block_success"]:
                continue
            paired.append(compare_trajectory_kinematics(
                TrajectoryKinematicMetrics.from_mapping(original["final_metrics"]),
                TrajectoryKinematicMetrics.from_mapping(minimal["final_metrics"]),
            ))
        ratios = [comparison.weighted_loss_ratio for comparison in paired]
        result.append({
            "dataset_task_id": task.dataset_task_id,
            "task": task.task,
            "paired_block_successes": len(paired),
            "delta_q_squared_final_better": sum(ratio < 1.0 for ratio in ratios),
            "mean_weighted_ratio_original_final_as_reference": (
                float(np.mean(ratios)) if ratios else None
            ),
            "median_weighted_ratio_original_final_as_reference": (
                float(np.median(ratios)) if ratios else None
            ),
            "mean_metric_ratios_original_final_as_reference": ({
                name: float(np.mean([
                    comparison.metric_ratios[name] for comparison in paired
                ]))
                for name in KINEMATIC_METRIC_NAMES
            } if paired else None),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--tolerance-deg", type=float, default=45.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/pre_block_sqp_delta_q_45deg_20x3"),
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.max_epochs <= 0:
        raise ValueError("seeds and max-epochs must be positive")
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
                    args.max_epochs,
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
            valid = [episode for episode in episodes if "error" not in episode]
            payload = {
                "experiment": "paired_whole_pre_block_sqp_delta_q_45deg",
                "configuration": {
                    "seeds_per_task": args.seeds,
                    "maximum_block_epochs": args.max_epochs,
                    "phase": "pregrasp only",
                    "block_horizon": "all pregrasp frames",
                    "rotation_tolerance_deg_on_masked_axes": args.tolerance_deg,
                    "single_sqp_fallback_or_retry": False,
                    "block_major_iterations_per_epoch": 1,
                    "block_nullspace_reduction": True,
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
                "paired_final_comparison": _paired_final_comparison(valid),
            }
            _write_json(args.output_dir / "results.json", payload)
            conditions = episode.get("conditions", {})
            status = ", ".join(
                f"{name}={record['stop_reason']}"
                for name, record in conditions.items()
            ) or episode.get("error", "error")
            print(
                f"[{len(episodes):02d}/{len(TASKS) * args.seeds}] "
                f"{task.dataset_task_id} seed={seed}: {status}",
                flush=True,
            )

    valid = [episode for episode in episodes if "error" not in episode]
    print(json.dumps(_aggregate(valid), ensure_ascii=False, indent=2))
    print(json.dumps(
        _paired_final_comparison(valid), ensure_ascii=False, indent=2,
    ))
    print(f"Saved: {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
