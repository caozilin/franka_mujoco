"""Full-trajectory single-step and whole-stage IPOPT Block benchmark."""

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
    _trajectory_metrics,
    _write_json,
)
from benchmark_single_sqp_delta_q import _masked_symmetric_bounds
from tasktol.control.block_sqp import (
    BlockSQPIK,
    BlockSQPSettings,
    BlockStageReference,
)
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space import AxisTask, TaskKind
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.counterfactual.kinematic import (
    KINEMATIC_METRIC_NAMES,
    TrajectoryKinematicMetrics,
    compare_trajectory_kinematics,
)
from tasktol.geometry import (
    rotation_matrix,
    rotation_tolerance_coordinates,
    stage_reference_rotation,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.layouts import apply_custom_layout, load_custom_layout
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
from tasktol.tasks.planning.types import TaskAction
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tolerance.prediction import ground_truth_tolerance_bounds_rad


_STABLE_PHASES = {
    ManipulationPhase.PREGRASP,
    ManipulationPhase.POSTGRASP,
}


def _full_targets_and_phases(
    actions: list[TaskAction],
    position: np.ndarray,
    rotation: np.ndarray,
) -> tuple[tuple[TargetPose, ...], tuple[ManipulationPhase, ...]]:
    """Keep every 10 Hz arm/gripper frame and assign its semantic stage."""
    targets: list[TargetPose] = []
    phases: list[ManipulationPhase] = []
    current_position = np.asarray(position, dtype=float).copy()
    current_rotation = np.asarray(rotation, dtype=float).copy()
    closed_seen = False
    postgrasp_started = False
    for action in actions:
        current_position += action.value[:3]
        current_rotation = rotation_matrix(action.value[3:6]) @ current_rotation
        moving = bool(np.linalg.norm(action.value[:6]) > 1e-12)
        if not closed_seen and not action.gripper_closed:
            phase = ManipulationPhase.PREGRASP
        elif action.gripper_closed:
            closed_seen = True
            if moving or postgrasp_started:
                postgrasp_started = True
                phase = ManipulationPhase.POSTGRASP
            else:
                phase = ManipulationPhase.GRASP
        else:
            phase = ManipulationPhase.RELEASE
        targets.append(TargetPose(
            current_position.copy(), current_rotation.copy(),
        ))
        phases.append(phase)
    if not targets:
        raise RuntimeError("Preset contains no full-trajectory frames")
    return tuple(targets), tuple(phases)


def _stage_references(
    targets: tuple[TargetPose, ...],
    phases: tuple[ManipulationPhase, ...],
) -> tuple[BlockStageReference | None, ...]:
    """Compile causal stage handoffs without freezing their FK rotations."""
    references: list[BlockStageReference | None] = []
    active_reference: BlockStageReference | None = None
    previous_phase: ManipulationPhase | None = None
    for knot, phase in enumerate(phases):
        if phase is not previous_phase:
            if knot == 0:
                active_reference = None
            else:
                active_reference = BlockStageReference(
                    anchor_knot=knot - 1,
                    anchor_nominal_rotation=targets[knot - 1].rotation,
                )
            previous_phase = phase
        references.append(active_reference)
    return tuple(references)


def _diagnostics(index: int, phase: ManipulationPhase, value) -> dict[str, object]:
    return {
        "index": index,
        "phase": phase.key,
        "feasible": value.feasible,
        "status": value.status,
        "iterations": value.iterations,
        "optimality": value.optimality,
        "elapsed_ms": value.elapsed_ms,
        "cost": value.cost,
        "position_residual": value.position_residual,
        "strict_rotation_residual": value.strict_rotation_residual,
        "tolerance_violation": value.effective_constraint_violation,
    }


def _release_statistics(
    kinematics,
    plan: np.ndarray,
    targets: tuple[TargetPose, ...],
    phases: tuple[ManipulationPhase, ...],
    stage_references: tuple[BlockStageReference | None, ...],
    frames: dict[ManipulationPhase, np.ndarray],
    masks: dict[ManipulationPhase, np.ndarray],
) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    plan_array = np.asarray(plan, dtype=float)
    states = tuple(
        kinematics.evaluate(
            q,
            include_manipulability=False,
            include_link_points=False,
        )
        for q in plan_array
    )
    for stable_phase in _STABLE_PHASES:
        releases = []
        for knot, (target, phase, reference, state) in enumerate(zip(
            targets,
            phases,
            stage_references,
            states,
            strict=True,
        )):
            if phase is not stable_phase:
                continue
            target_rotation = (
                target.rotation
                if reference is None
                else stage_reference_rotation(
                    states[reference.anchor_knot].rotation,
                    reference.anchor_nominal_rotation,
                    target.rotation,
                )
            )
            release = np.degrees(rotation_tolerance_coordinates(
                state.rotation,
                target_rotation,
                frames[stable_phase],
            ))
            releases.append(np.where(masks[stable_phase], release, 0.0))
        values = np.asarray(releases, dtype=float).reshape(-1, 3)
        if not len(values):
            output[stable_phase.key] = {
                "frames": 0,
                "end_signed_deg_xyz": None,
                "mean_abs_deg_xyz": None,
                "min_signed_deg_xyz": None,
                "max_signed_deg_xyz": None,
                "observed_directional_bounds_deg": [0.0] * 6,
            }
            continue
        negative = np.maximum(-np.min(values, axis=0), 0.0)
        positive = np.maximum(np.max(values, axis=0), 0.0)
        output[stable_phase.key] = {
            "frames": len(values),
            "end_signed_deg_xyz": values[-1].tolist(),
            "mean_abs_deg_xyz": np.mean(np.abs(values), axis=0).tolist(),
            "min_signed_deg_xyz": np.min(values, axis=0).tolist(),
            "max_signed_deg_xyz": np.max(values, axis=0).tolist(),
            "observed_directional_bounds_deg": np.column_stack((
                negative,
                positive,
            )).reshape(6).tolist(),
        }
    return output


def _run_episode(
    task: ExperimentTask,
    seed: int,
    tolerance_deg: float,
    max_epochs: int,
    output_dir: Path,
    block_initialization: str = "single",
    block_max_iterations: int = 100,
    pre_tolerance_bounds_deg: np.ndarray | None = None,
    post_tolerance_bounds_deg: np.ndarray | None = None,
    objective_settings: ObjectiveSettings | None = None,
    custom_layout_path: str | Path | None = None,
    single_max_iterations: int = 50,
) -> dict[str, object]:
    if block_initialization not in ("single", "entry_q"):
        raise ValueError("block_initialization must be 'single' or 'entry_q'")
    if block_max_iterations <= 0:
        raise ValueError("block_max_iterations must be positive")
    if single_max_iterations <= 0:
        raise ValueError("single_max_iterations must be positive")
    started = time.perf_counter()
    model = load_scene_model(task.scene, "panda")
    configure_contact_solver(model, 0.001)
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=task.scene)
    manager.activate(data, task.scene)
    if custom_layout_path is None:
        ObjectLayoutRandomizer(
            model,
            manager,
            limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
        ).apply(data, seed)
    else:
        apply_custom_layout(
            manager,
            data,
            load_custom_layout(custom_layout_path),
            robot="panda",
        )
    mujoco.mj_forward(model, data)
    entry_q = data.qpos[handles.qpos_ids].copy()
    position, rotation = ee_pose(data, handles)

    ground_truth = {
        phase: ground_truth_tolerance_bounds_rad(
            "panda", task.dataset_task_id, phase,
        )
        for phase in _STABLE_PHASES
    }
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=task.scene,
        task=task.task,
        episode_seed=seed,
        profiles_rad={
            phase.key: ground_truth[phase] for phase in _STABLE_PHASES
        },
    )
    masks = {
        phase: (
            (ground_truth[phase][0::2] > 0.0)
            | (ground_truth[phase][1::2] > 0.0)
        )
        for phase in _STABLE_PHASES
    }
    bound_overrides = {
        ManipulationPhase.PREGRASP: pre_tolerance_bounds_deg,
        ManipulationPhase.POSTGRASP: post_tolerance_bounds_deg,
    }
    bounds: dict[ManipulationPhase, np.ndarray] = {}
    for phase in _STABLE_PHASES:
        override = bound_overrides[phase]
        if override is None:
            bounds[phase] = _masked_symmetric_bounds(
                masks[phase], tolerance_deg,
            )
            continue
        degrees = np.asarray(override, dtype=float)
        if (
            degrees.shape != (6,)
            or not np.all(np.isfinite(degrees))
            or np.any(degrees < 0.0)
            or np.any(degrees > 90.0)
        ):
            raise ValueError(
                "stage tolerance bounds must contain six finite magnitudes "
                "in [0, 90] degrees",
            )
        bounds[phase] = np.radians(degrees) * np.repeat(masks[phase], 2)
    frames = {
        phase: rotation_matrix(
            oracle.stable_stage(
                phase,
            ).rotation.tolerance_frame_rotation_vector_base_rad,
        )
        for phase in _STABLE_PHASES
    }

    executor = PresetTaskExecutor(model, handles)
    executor.start(task.task, task.scene, data, position, rotation, episode_seed=seed)
    targets, phases = _full_targets_and_phases(
        executor.actions, position, rotation,
    )
    stage_references = _stage_references(targets, phases)
    active_sequence: list[np.ndarray] = []
    frame_sequence: list[np.ndarray] = []
    task_sequence: list[tuple[AxisTask, ...]] = []
    for phase in phases:
        stable_phase = (
            phase if phase in _STABLE_PHASES
            else ManipulationPhase.PREGRASP
            if phase is ManipulationPhase.GRASP
            else ManipulationPhase.POSTGRASP
        )
        mask = np.zeros(3, dtype=bool)
        if phase in _STABLE_PHASES:
            mask = masks[phase] & (
                (bounds[phase][0::2] > 0.0)
                | (bounds[phase][1::2] > 0.0)
            )
        active_sequence.append(np.concatenate((np.ones(3, dtype=bool), ~mask)))
        frame_sequence.append(frames[stable_phase].copy())
        rotation_tasks = tuple(
            AxisTask(
                TaskKind.FLAT_RANGE,
                lower=-float(bounds[phase][2 * axis]),
                upper=float(bounds[phase][2 * axis + 1]),
            )
            if phase in _STABLE_PHASES and mask[axis]
            else AxisTask(TaskKind.SPECIFIC)
            for axis in range(3)
        )
        task_sequence.append((
            AxisTask(TaskKind.SPECIFIC),
            AxisTask(TaskKind.SPECIFIC),
            AxisTask(TaskKind.SPECIFIC),
            *rotation_tasks,
        ))

    objective = objective_settings or ObjectiveSettings.delta_q_squared_only()
    single = IpoptIK(
        model,
        handles,
        IpoptSettings(
            max_iterations=single_max_iterations,
            max_cpu_time_s=1.0e6,
        ),
        objective,
    )
    single_started = time.perf_counter()
    single_plan: list[np.ndarray] = []
    single_steps: list[dict[str, object]] = []
    failed_knot: int | None = None
    for index, (
        target,
        phase,
        active,
        knot_tasks,
        frame,
        stage_reference,
    ) in enumerate(zip(
        targets,
        phases,
        active_sequence,
        task_sequence,
        frame_sequence,
        stage_references,
        strict=True,
    )):
        solve_target = target
        if stage_reference is not None:
            anchor_q = single_plan[stage_reference.anchor_knot]
            anchor_rotation = single.kinematics.evaluate(
                anchor_q,
                include_manipulability=False,
                include_link_points=False,
            ).rotation
            solve_target = TargetPose(
                target.position,
                stage_reference_rotation(
                    anchor_rotation,
                    stage_reference.anchor_nominal_rotation,
                    target.rotation,
                ),
            )
        for axis, axis_task in enumerate(knot_tasks[3:], start=3):
            single.set_axis_task(axis, axis_task)
        q, diagnostics = single.solve(data, solve_target, active, frame)
        single_steps.append(_diagnostics(index, phase, diagnostics))
        if not diagnostics.feasible:
            failed_knot = index
            break
        single_plan.append(q.copy())
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)

    single_array = np.asarray(single_plan, dtype=float).reshape(
        -1, handles.spec.arm_dof,
    )
    single_success = failed_knot is None and len(single_array) == len(targets)
    single_metrics = (
        _trajectory_metrics(single.kinematics, single_array)
        if len(single_array) else None
    )
    single_elapsed_s = time.perf_counter() - single_started
    output_dir.mkdir(parents=True, exist_ok=True)
    if not single_success:
        record = {
            "dataset_task_id": task.dataset_task_id,
            "scene": task.scene,
            "task": task.task,
            "seed": seed,
            "custom_layout_path": (
                str(Path(custom_layout_path).resolve())
                if custom_layout_path is not None else None
            ),
            "phase": "full preset trajectory",
            "horizon": len(targets),
            "phase_counts": {
                phase.key: phases.count(phase) for phase in ManipulationPhase
            },
            "single_sqp_success": False,
            "single_sqp_failed_knot": failed_knot,
            "single_sqp_failure_status": single_steps[-1]["status"],
            "single_sqp_steps": single_steps,
            "single_sqp_metrics": (
                single_metrics.as_dict() if single_metrics is not None else None
            ),
            "single_sqp_release_statistics": _release_statistics(
                single.kinematics,
                single_array,
                targets[:len(single_array)],
                phases[:len(single_array)],
                stage_references[:len(single_array)],
                frames,
                masks,
            ),
            "block_attempted": False,
            "block_success": False,
        }
        _write_json(output_dir / "result.json", record)
        np.savez_compressed(output_dir / "plans.npz", single=single_array)
        return record

    data.qpos[handles.qpos_ids] = entry_q
    mujoco.mj_forward(model, data)
    block = BlockSQPIK(
        model,
        handles,
        BlockSQPSettings(
            horizon=len(targets),
            ipopt=IpoptSettings(
                max_iterations=block_max_iterations,
                max_cpu_time_s=1.0e6,
            ),
        ),
        objective,
    )
    warm_started = block_initialization == "single"
    current_plan = (
        single_array.copy()
        if warm_started
        else np.repeat(entry_q[None, :], len(targets), axis=0)
    )
    previous_metrics = (
        single_metrics
        if warm_started
        else _trajectory_metrics(block.kinematics, current_plan)
    )
    best_plan = single_array.copy() if warm_started else None
    best_metrics = single_metrics if warm_started else None
    best_score = 1.0 if warm_started else float("inf")
    best_epoch = 0 if warm_started else None
    best_updates = 0
    worsening_epochs = 0
    first_worse_epoch: int | None = None
    stop_reason = "maximum_epochs"
    epochs: list[dict[str, object]] = []
    if warm_started:
        epochs.append({
            "epoch": 0,
            "source": "full_trajectory_single_sqp",
            "best_updated": True,
            "metrics": single_metrics.as_dict(),
            "ratio_to_single_sqp": compare_trajectory_kinematics(
                single_metrics, single_metrics,
            ).as_dict(),
        })
    plans: dict[str, np.ndarray] = {
        "single_sqp": single_array.copy(),
        "block_initial": current_plan.copy(),
    }

    for epoch in range(1, max_epochs + 1):
        candidate, diagnostics = block.solve_epoch(
            data,
            targets,
            tuple(active_sequence),
            tuple(frame_sequence),
            current_plan,
            axis_tasks=tuple(task_sequence),
            stage_references=stage_references,
        )
        candidate_metrics = _trajectory_metrics(block.kinematics, candidate)
        ratio_to_single = compare_trajectory_kinematics(
            single_metrics, candidate_metrics,
        ).as_dict()
        ratio_to_previous = compare_trajectory_kinematics(
            previous_metrics, candidate_metrics,
        ).as_dict()
        candidate_score = float(ratio_to_single["weighted_loss_ratio"])
        worse = float(ratio_to_previous["weighted_loss_ratio"]) > 1.0 + 1e-12
        best_updated = _is_best_candidate(
            best_score, candidate_score, diagnostics.step_succeeded,
        )
        if worse:
            worsening_epochs += 1
            if first_worse_epoch is None:
                first_worse_epoch = epoch
        if best_updated:
            best_plan = candidate.copy()
            best_metrics = candidate_metrics
            best_score = candidate_score
            best_epoch = epoch
            best_updates += 1
            plans[f"epoch_{epoch:03d}_best"] = candidate.copy()
        plans[f"epoch_{epoch:03d}_candidate"] = candidate.copy()
        epochs.append({
            "epoch": epoch,
            "best_updated": best_updated,
            "candidate_worse_than_previous": worse,
            "metrics": candidate_metrics.as_dict(),
            "ratio_to_single_sqp": ratio_to_single,
            "ratio_to_previous_candidate": ratio_to_previous,
            "block": asdict(diagnostics),
        })
        np.savez_compressed(output_dir / "plans.npz", **plans)
        _write_json(output_dir / "epochs.json", epochs)
        if not diagnostics.iteration_succeeded:
            stop_reason = "block_solver_failed"
            break
        current_plan = candidate
        previous_metrics = candidate_metrics
        if diagnostics.converged:
            stop_reason = "block_converged"
            break

    if best_plan is None or best_metrics is None:
        raise RuntimeError("Block IPOPT produced no feasible full trajectory")
    plans["best_block"] = best_plan.copy()
    np.savez_compressed(output_dir / "plans.npz", **plans)
    result = {
        "dataset_task_id": task.dataset_task_id,
        "scene": task.scene,
        "task": task.task,
        "seed": seed,
        "custom_layout_path": (
            str(Path(custom_layout_path).resolve())
            if custom_layout_path is not None else None
        ),
        "phase": "full preset trajectory",
        "horizon": len(targets),
        "phase_counts": {
            phase.key: phases.count(phase) for phase in ManipulationPhase
        },
        "rotation_tolerance_deg": tolerance_deg,
        "rotation_tolerance_bounds_deg": {
            phase.key: np.degrees(bounds[phase]).tolist()
            for phase in _STABLE_PHASES
        },
        "rotation_tolerance_masks": {
            phase.key: masks[phase].astype(int).tolist()
            for phase in _STABLE_PHASES
        },
        "objective_weights": asdict(objective),
        "single_sqp_success": True,
        "single_sqp_failed_knot": None,
        "single_sqp_failure_status": None,
        "single_sqp_steps": single_steps,
        "single_sqp_metrics": single_metrics.as_dict(),
        "single_sqp_release_statistics": _release_statistics(
            single.kinematics,
            single_array,
            targets,
            phases,
            stage_references,
            frames,
            masks,
        ),
        "single_sqp_elapsed_s": single_elapsed_s,
        "block_initialization": block_initialization,
        "block_attempted": True,
        "block_success": bool(
            any(
                "block" in epoch and epoch["block"]["step_succeeded"]
                for epoch in epochs
            )
        ),
        "block_stop_reason": stop_reason,
        "block_epochs": epochs,
        "block_best_epoch": best_epoch,
        "block_best_updates": best_updates,
        "block_first_worse_epoch": first_worse_epoch,
        "block_worsening_epochs": worsening_epochs,
        "block_best_metrics": best_metrics.as_dict(),
        "block_best_ratio_to_single_sqp": compare_trajectory_kinematics(
            single_metrics, best_metrics,
        ).as_dict(),
        "elapsed_s": time.perf_counter() - started,
        "plan_artifact": str(output_dir / "plans.npz"),
    }
    _write_json(output_dir / "result.json", result)
    return result


def _run_case(
    task,
    seed,
    tolerance_deg,
    max_epochs,
    output_dir,
    block_max_iterations=100,
):
    try:
        return _run_episode(
            task,
            seed,
            tolerance_deg,
            max_epochs,
            output_dir,
            "single",
            block_max_iterations,
        )
    except Exception as error:
        record = {
            "dataset_task_id": task.dataset_task_id,
            "scene": task.scene,
            "task": task.task,
            "seed": seed,
            "error": f"{type(error).__name__}: {error}",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "result.json", record)
        return record


def _aggregate(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for task in TASKS:
        records = [
            episode for episode in episodes
            if episode.get("dataset_task_id") == task.dataset_task_id
            and "error" not in episode
        ]
        single = [record for record in records if record["single_sqp_success"]]
        block = [record for record in single if record["block_success"]]
        ratios = [
            record["block_best_ratio_to_single_sqp"]["weighted_loss_ratio"]
            for record in block
        ]
        output.append({
            "dataset_task_id": task.dataset_task_id,
            "task": task.task,
            "episodes": len(records),
            "single_sqp_successes": len(single),
            "single_sqp_success_rate": len(single) / len(records) if records else 0.0,
            "block_successes": len(block),
            "block_success_rate": len(block) / len(records) if records else 0.0,
            "block_success_rate_given_single": len(block) / len(single) if single else 0.0,
            "block_better_than_single": sum(ratio < 1.0 for ratio in ratios),
            "mean_block_weighted_ratio_to_single": (
                float(np.mean(ratios)) if ratios else None
            ),
            "median_block_weighted_ratio_to_single": (
                float(np.median(ratios)) if ratios else None
            ),
            "mean_block_metric_ratios_to_single": ({
                name: float(np.mean([
                    record["block_best_ratio_to_single_sqp"]["metric_ratios"][name]
                    for record in block
                ]))
                for name in KINEMATIC_METRIC_NAMES
            } if block else None),
            "mean_best_epoch": (
                float(np.mean([record["block_best_epoch"] for record in block]))
                if block else None
            ),
            "total_worsening_epochs": sum(
                int(record["block_worsening_epochs"]) for record in block
            ),
            "stop_reasons": {
                reason: sum(record["block_stop_reason"] == reason for record in block)
                for reason in sorted({record["block_stop_reason"] for record in block})
            },
            "single_failure_statuses": {
                status: sum(record.get("single_sqp_failure_status") == status for record in records)
                for status in sorted({
                    str(record.get("single_sqp_failure_status"))
                    for record in records if not record["single_sqp_success"]
                })
            },
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--block-max-iterations", type=int, default=100)
    parser.add_argument("--tolerance-deg", type=float, default=45.0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_results/full_trajectory_block_delta_q_45deg_20x3"),
    )
    args = parser.parse_args()
    if min(
        args.seeds,
        args.max_epochs,
        args.block_max_iterations,
        args.workers,
    ) <= 0:
        raise ValueError(
            "seeds, max-epochs, block-max-iterations and workers must be positive",
        )
    if not 0.0 < args.tolerance_deg <= 90.0:
        raise ValueError("--tolerance-deg must be in (0, 90]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        (task, seed, args.output_dir / task.dataset_task_id / f"seed_{seed:02d}")
        for task in TASKS for seed in range(args.seeds)
    ]
    episodes: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_case,
                task,
                seed,
                args.tolerance_deg,
                args.max_epochs,
                directory,
                args.block_max_iterations,
            ): (task, seed)
            for task, seed, directory in cases
        }
        for future in as_completed(futures):
            task, seed = futures[future]
            episode = future.result()
            episodes.append(episode)
            episodes.sort(key=lambda value: (
                next(i for i, item in enumerate(TASKS)
                     if item.dataset_task_id == value["dataset_task_id"]),
                int(value["seed"]),
            ))
            valid = [value for value in episodes if "error" not in value]
            _write_json(args.output_dir / "results.json", {
                "experiment": "full_trajectory_single_vs_initialized_block_delta_q",
                "configuration": {
                    "seeds_per_task": args.seeds,
                    "maximum_block_epochs": args.max_epochs,
                    "maximum_ipopt_iterations_per_block": (
                        args.block_max_iterations
                    ),
                    "workers": args.workers,
                    "trajectory": "every preset 10 Hz frame through final release",
                    "rotation_tolerance_deg_on_masked_stable_axes": args.tolerance_deg,
                    "objective_weights": asdict(
                        ObjectiveSettings.delta_q_squared_only(),
                    ),
            "single_sqp_fallback_or_retry": (
                "no external fallback or alternate-QP retry; internal elastic "
                "Phase-I feasibility restoration enabled"
            ),
                    "block_initialization": "complete single-SQP trajectory",
                    "block_horizon": "all preset trajectory frames",
                    "block_optimizer": "ipopt_direct_joint",
                    "block_result_selection": (
                        "continue through metric regressions and publish the "
                        "best feasible full-trajectory score"
                    ),
                },
                "tasks": [asdict(task) for task in TASKS],
                "episodes": episodes,
                "aggregate": _aggregate(valid),
            })
            status = episode.get("error") or (
                f"single={'ok' if episode['single_sqp_success'] else 'failed'}, "
                f"block={'ok' if episode['block_success'] else 'not-run/failed'}"
            )
            print(
                f"[{len(episodes):02d}/{len(cases)}] {task.dataset_task_id} "
                f"seed={seed}: {status}",
                flush=True,
            )
    valid = [value for value in episodes if "error" not in value]
    print(json.dumps(_aggregate(valid), ensure_ascii=False, indent=2))
    print(f"Saved: {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
