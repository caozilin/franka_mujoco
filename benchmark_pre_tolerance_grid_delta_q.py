"""Brute-force Pre-grasp tolerance caps with the delta-q-only single SQP.

For each randomized episode, the fully released 45-degree rollout is evaluated
first. Its final Pre-grasp release supplies a seed-specific cap for every
masked axis. The same scene and preset path are then replayed over the
Cartesian product obtained by reducing each cap by one degree down to zero.
Post-grasp masked axes stay at 45 degrees; Grasp and Release remain strict.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmark_full_trajectory_block_sqp_delta_q import _full_targets_and_phases
from benchmark_pre_block_sqp import TASKS, ExperimentTask, _write_json
from tasktol.config import TELEOP_DT
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.dls import TargetPose
from tasktol.control.task_space.objective import ObjectiveSettings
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
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.runtime import (
    advance_reference_pose,
    solve_stage_relative_target,
)
from tasktol.tolerance.state import RotationalToleranceState


GRID_STEP_DEG = 1.0
_STABLE_PHASES = (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP)
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _descending_axis_caps(start_deg: float) -> tuple[float, ...]:
    """Return ``start, start-1, ...`` with an exact zero endpoint."""
    start = max(float(start_deg), 0.0)
    values = [start]
    decrement = 1
    while start - decrement * GRID_STEP_DEG > 0.0:
        values.append(round(start - decrement * GRID_STEP_DEG, 12))
        decrement += 1
    if values[-1] != 0.0:
        values.append(0.0)
    return tuple(values)


def _pre_cap_grid(
    mask: np.ndarray,
    cumulative_release_deg: np.ndarray,
) -> tuple[tuple[float, float, float], ...]:
    """Return the seed-specific one-degree Cartesian decay grid."""
    checked = np.asarray(mask, dtype=bool)
    release = np.asarray(cumulative_release_deg, dtype=float)
    if checked.shape != (3,) or release.shape != (3,):
        raise ValueError("Pre-grasp mask and cumulative release must have shape (3,)")
    if not np.all(np.isfinite(release)):
        raise ValueError("Cumulative release must be finite")
    axes = np.flatnonzero(checked)
    result: list[tuple[float, float, float]] = []
    levels = [_descending_axis_caps(abs(release[axis])) for axis in axes]
    for values in product(*levels):
        cap = np.zeros(3, dtype=float)
        cap[axes] = values
        result.append(tuple(float(value) for value in cap))
    return tuple(result)


def _metrics_from_contributions(values: np.ndarray) -> TrajectoryKinematicMetrics:
    if len(values) == 0:
        return TrajectoryKinematicMetrics()
    array = np.asarray(values, dtype=float)
    means = np.asarray([
        float(np.mean(column[np.isfinite(column)]))
        if np.any(np.isfinite(column)) else 0.0
        for column in array.T
    ])
    return TrajectoryKinematicMetrics(
        samples=len(values),
        mean_joint_velocity_rad_s=float(means[0]),
        mean_joint_acceleration_rad_s2=float(means[1]),
        mean_joint_jerk_rad_s3=float(means[2]),
        mean_manipulability=float(means[3]),
    )


def _continuous_phase_metrics(
    kinematics,
    plan: np.ndarray,
    phases: tuple[ManipulationPhase, ...],
) -> dict[str, TrajectoryKinematicMetrics]:
    """Differentiate continuously, then assign each sample to its phase."""
    contributions: list[np.ndarray] = []
    previous_q = previous_velocity = previous_acceleration = None
    for q in np.asarray(plan, dtype=float):
        state = kinematics.evaluate(
            q, include_manipulability=True, include_link_points=False,
        )
        velocity = (
            None if previous_q is None else (q - previous_q) / TELEOP_DT
        )
        acceleration = (
            None
            if velocity is None or previous_velocity is None
            else (velocity - previous_velocity) / TELEOP_DT
        )
        jerk = (
            None
            if acceleration is None or previous_acceleration is None
            else (acceleration - previous_acceleration) / TELEOP_DT
        )
        contributions.append(np.asarray((
            np.nan if velocity is None else np.linalg.norm(velocity),
            np.nan if acceleration is None else np.linalg.norm(acceleration),
            np.nan if jerk is None else np.linalg.norm(jerk),
            state.manipulability or 0.0,
        )))
        previous_q = q.copy()
        if velocity is not None:
            previous_velocity = velocity
        if acceleration is not None:
            previous_acceleration = acceleration
    array = np.asarray(contributions, dtype=float)
    result = {"overall": _metrics_from_contributions(array)}
    for phase in (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP):
        selected = array[np.asarray([value is phase for value in phases])]
        result[phase.key] = _metrics_from_contributions(selected)
    return result


def _release_statistics(samples_rad: np.ndarray) -> dict[str, list[float] | int]:
    values = np.asarray(samples_rad, dtype=float).reshape(-1, 3)
    if len(values) == 0:
        zeros = [0.0, 0.0, 0.0]
        return {
            "samples": 0,
            "signed_sum_deg": zeros,
            "absolute_sum_deg": zeros,
            "mean_absolute_deg": zeros,
            "peak_absolute_deg": zeros,
            "cumulative_variation_deg": zeros,
            "final_signed_deg": zeros,
            "final_absolute_deg": zeros,
        }
    degrees = np.degrees(values)
    increments = np.diff(degrees, axis=0, prepend=np.zeros((1, 3)))
    return {
        "samples": len(values),
        "signed_sum_deg": np.sum(degrees, axis=0).tolist(),
        "absolute_sum_deg": np.sum(np.abs(degrees), axis=0).tolist(),
        "mean_absolute_deg": np.mean(np.abs(degrees), axis=0).tolist(),
        "peak_absolute_deg": np.max(np.abs(degrees), axis=0).tolist(),
        "cumulative_variation_deg": np.sum(np.abs(increments), axis=0).tolist(),
        "final_signed_deg": degrees[-1].tolist(),
        "final_absolute_deg": np.abs(degrees[-1]).tolist(),
    }


def _rollout(
    model,
    data,
    handles,
    entry_q: np.ndarray,
    initial_position: np.ndarray,
    initial_rotation: np.ndarray,
    actions,
    phases,
    masks,
    frames,
    stage_targets,
    pre_caps_deg: tuple[float, float, float],
) -> tuple[dict[str, object], np.ndarray]:
    data.qpos[handles.qpos_ids] = entry_q
    mujoco.mj_forward(model, data)
    controller = IpoptIK(
        model,
        handles,
        IpoptSettings(
            max_iterations=50,
            max_cpu_time_s=1.0e6,
        ),
        ObjectiveSettings.delta_q_squared_only(),
    )
    tolerance = RotationalToleranceState(
        target=initial_rotation.copy(), frame=initial_rotation.copy(),
    )
    release_state = RotationReleaseState(
        rotation_for_joint=lambda q: controller.kinematics.evaluate(
            q, include_manipulability=False, include_link_points=False,
        ).rotation,
    )
    target = TargetPose(initial_position.copy(), initial_rotation.copy())
    active_dofs = np.ones(6, dtype=bool)
    plan: list[np.ndarray] = []
    pre_release: list[np.ndarray] = []
    phase_entry_joint_step_norm_rad: dict[str, float] = {}
    total_iterations = 0
    failed_knot: int | None = None
    failure_status: str | None = None
    previous_phase: ManipulationPhase | None = None
    previous_q = entry_q.copy()
    for index, (action, phase) in enumerate(zip(actions, phases, strict=True)):
        if phase in _STABLE_PHASES:
            cap_values = np.asarray(
                pre_caps_deg
                if phase is ManipulationPhase.PREGRASP
                else (45.0, 45.0, 45.0),
                dtype=float,
            )
            limits = np.radians(cap_values)
            stage_key = (phase.key, 0)
            tolerance.configure_stage(
                int(phase),
                stage_targets[phase],
                frames[phase],
                limits,
                negative_limits=limits,
                positive_limits=limits,
                stage_key=stage_key,
            )
            tolerance.ranged = masks[phase] & (cap_values > 0.0)
        else:
            tolerance.active_stage = int(phase)
            tolerance.ranged[:] = False

        semantic_key = (phase.key, 0)
        if release_state.stage_key != semantic_key:
            release_state.begin_stage(
                semantic_key,
                optimized_rotation=release_state.rotation_for_joint(previous_q),
                nominal_rotation=target.rotation,
            )

        target.position, target.rotation = advance_reference_pose(
            target.position,
            target.rotation,
            action.value,
            tolerance=tolerance,
            dt=TELEOP_DT,
        )
        (
            q,
            diagnostics,
            _rotation_tasks,
            _release_mask,
            release_step,
        ) = solve_stage_relative_target(
            controller,
            data,
            target,
            tolerance,
            release_state,
            active_dofs,
        )
        total_iterations += diagnostics.iterations
        if not diagnostics.feasible:
            failed_knot = index
            failure_status = diagnostics.status
            break
        plan.append(q.copy())
        if phase is not previous_phase:
            phase_entry_joint_step_norm_rad[phase.key] = float(
                np.linalg.norm(q - previous_q),
            )
        if phase is ManipulationPhase.PREGRASP:
            accepted = release_state.candidate(
                release_state.accepted_rotation, release_step,
            )
            pre_release.append(
                accepted.stage_relative_tolerance_release_rad.copy(),
            )
        data.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, data)
        previous_q = q.copy()
        previous_phase = phase
    plan_array = np.asarray(plan, dtype=float).reshape(-1, handles.spec.arm_dof)
    success = failed_knot is None and len(plan_array) == len(actions)
    metrics = (
        _continuous_phase_metrics(controller.kinematics, plan_array, phases)
        if success else None
    )
    return ({
        "pre_tolerance_caps_deg_xyz": list(pre_caps_deg),
        "success": success,
        "failed_knot": failed_knot,
        "failure_status": failure_status,
        "total_ipopt_iterations": total_iterations,
        "phase_entry_joint_step_norm_rad": phase_entry_joint_step_norm_rad,
        "pre_release": _release_statistics(np.asarray(pre_release)),
        "metrics": (
            {name: value.as_dict() for name, value in metrics.items()}
            if metrics is not None else None
        ),
    }, plan_array)


def _run_episode(task: ExperimentTask, seed: int, output_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    model = load_scene_model(task.scene, "panda")
    configure_contact_solver(model, 0.001)
    handles = find_handles(model)
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=task.scene)
    manager.activate(data, task.scene)
    ObjectLayoutRandomizer(
        model, manager, limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, seed)
    mujoco.mj_forward(model, data)
    entry_q = data.qpos[handles.qpos_ids].copy()
    position, rotation = ee_pose(data, handles)

    ground_truth = {
        phase: ground_truth_tolerance_bounds_rad("panda", task.dataset_task_id, phase)
        for phase in _STABLE_PHASES
    }
    masks = {
        phase: ((ground_truth[phase][0::2] > 0.0) | (ground_truth[phase][1::2] > 0.0))
        for phase in _STABLE_PHASES
    }
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=task.scene,
        task=task.task,
        profiles_rad={phase.key: ground_truth[phase] for phase in _STABLE_PHASES},
    )
    frames = {
        phase: rotation_matrix(
            oracle.stable_stage(phase).rotation.tolerance_frame_rotation_vector_base_rad,
        )
        for phase in _STABLE_PHASES
    }
    stage_targets = {
        phase: rotation_matrix(
            oracle.stable_stage(
                phase,
            ).rotation.target_rotation_vector_base_rad,
        )
        for phase in _STABLE_PHASES
    }
    executor = PresetTaskExecutor(model, handles)
    executor.start(task.task, task.scene, data, position, rotation)
    targets, phases = _full_targets_and_phases(executor.actions, position, rotation)

    full_caps = tuple(45.0 if value else 0.0 for value in masks[ManipulationPhase.PREGRASP])
    baseline, _baseline_plan = _rollout(
        model,
        data,
        handles,
        entry_q,
        position,
        rotation,
        executor.actions,
        phases,
        masks,
        frames,
        stage_targets,
        full_caps,
    )
    candidates: list[dict[str, object]] = []
    best_index: int | None = None
    best_ratio = float("inf")
    cumulative_release = np.asarray(
        baseline["pre_release"]["final_absolute_deg"], dtype=float,
    )
    adaptive_grid = (
        _pre_cap_grid(masks[ManipulationPhase.PREGRASP], cumulative_release)
        if baseline["success"] else ()
    )
    for caps in adaptive_grid:
        candidate, plan = _rollout(
            model,
            data,
            handles,
            entry_q,
            position,
            rotation,
            executor.actions,
            phases,
            masks,
            frames,
            stage_targets,
            caps,
        )
        candidate["reused_full_release_baseline"] = False
        candidate["candidate_index"] = len(candidates)
        candidate["ratio_to_full_release"] = None
        if baseline["success"] and candidate["success"]:
            comparisons = {}
            for stage in ("pregrasp", "postgrasp", "overall"):
                reference = TrajectoryKinematicMetrics.from_mapping(
                    baseline["metrics"][stage],
                )
                value = TrajectoryKinematicMetrics.from_mapping(candidate["metrics"][stage])
                comparisons[stage] = compare_trajectory_kinematics(reference, value).as_dict()
            candidate["ratio_to_full_release"] = comparisons
            ratio = float(comparisons["overall"]["weighted_loss_ratio"])
            if ratio < best_ratio:
                best_ratio = ratio
                best_index = len(candidates)
        candidates.append(candidate)
        if best_index == len(candidates) - 1:
            np.savez_compressed(output_dir / "best_plan.npz", plan=plan)

    result = {
        "dataset_task_id": task.dataset_task_id,
        "scene": task.scene,
        "task": task.task,
        "seed": seed,
        "horizon": len(targets),
        "phase_counts": {phase.key: phases.count(phase) for phase in ManipulationPhase},
        "pre_rotation_mask": masks[ManipulationPhase.PREGRASP].astype(int).tolist(),
        "post_rotation_mask": masks[ManipulationPhase.POSTGRASP].astype(int).tolist(),
        "grid_step_deg": GRID_STEP_DEG,
        "adaptive_grid_start_deg_xyz": cumulative_release.tolist(),
        "candidate_count": len(candidates),
        "full_release_baseline": baseline,
        "best_candidate_index": best_index,
        "best_overall_ratio_to_full_release": best_ratio if best_index is not None else None,
        "full_release_is_strictly_worse": bool(best_ratio < 1.0 - 1e-12),
        "candidates": candidates,
        "elapsed_s": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "result.json", result)
    return result


def _run_case(task: ExperimentTask, seed: int, output_dir: Path) -> dict[str, object]:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        return _run_episode(task, seed, output_dir)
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


def _mean_metrics(records: list[dict[str, object]], path: tuple[str, ...]) -> dict[str, float] | None:
    values = []
    for record in records:
        value = record
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, dict):
            values.append(value)
    if not values:
        return None
    return {
        name: float(np.mean([float(value[name]) for value in values]))
        for name in KINEMATIC_METRIC_NAMES
    }


def _aggregate(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries = []
    for task in TASKS:
        records = [
            value for value in episodes
            if value.get("dataset_task_id") == task.dataset_task_id and "error" not in value
        ]
        baselines = [value["full_release_baseline"] for value in records]
        successful = [value for value in records if value["full_release_baseline"]["success"]]
        better = [value for value in successful if value["full_release_is_strictly_worse"]]
        release_arrays = [
            value["full_release_baseline"]["pre_release"]["absolute_sum_deg"]
            for value in successful
        ]
        summaries.append({
            "dataset_task_id": task.dataset_task_id,
            "task": task.task,
            "episodes": len(records),
            "errors": sum(
                value.get("dataset_task_id") == task.dataset_task_id and "error" in value
                for value in episodes
            ),
            "full_release_successes": sum(bool(value["success"]) for value in baselines),
            "full_release_success_rate": (
                sum(bool(value["success"]) for value in baselines) / len(records)
                if records else 0.0
            ),
            "seeds_with_better_decayed_cap": len(better),
            "rate_full_release_strictly_worse": len(better) / len(successful) if successful else 0.0,
            "mean_best_overall_ratio_to_full_release": (
                float(np.mean([value["best_overall_ratio_to_full_release"] for value in successful]))
                if successful else None
            ),
            "mean_full_release_pre_absolute_sum_deg_xyz": (
                np.mean(release_arrays, axis=0).tolist() if release_arrays else None
            ),
            "mean_full_release_metrics": {
                stage: _mean_metrics(successful, ("full_release_baseline", "metrics", stage))
                for stage in ("pregrasp", "postgrasp", "overall")
            },
        })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/pre_tolerance_adaptive_grid_delta_q_20x3"),
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.workers <= 0:
        raise ValueError("--seeds and --workers must be positive")
    for key, value in _THREAD_ENV.items():
        os.environ.setdefault(key, value)
    cases = [
        (task, seed, args.output_dir / task.dataset_task_id / f"seed_{seed:02d}")
        for task in TASKS for seed in range(args.seeds)
    ]
    episodes: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_case, *case): case for case in cases}
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            episodes.append(result)
            state = "error" if "error" in result else (
                f"best/full={result['best_overall_ratio_to_full_release']:.6f}"
                if result.get("best_overall_ratio_to_full_release") is not None else "failed"
            )
            print(
                f"[{completed:02d}/{len(cases)}] {result['dataset_task_id']} "
                f"seed={result['seed']}: {state}",
                flush=True,
            )
    episodes.sort(key=lambda value: (value["dataset_task_id"], value["seed"]))
    payload = {
        "experiment": "pre_tolerance_grid_delta_q_single_sqp",
        "configuration": {
            "seeds_per_task": args.seeds,
            "grid_step_deg": GRID_STEP_DEG,
            "pre_grid": (
                "per-seed Cartesian grid; each masked axis starts at the "
                "absolute final Pre release under 45 degrees and decreases "
                "by 1 degree to zero"
            ),
            "post_masked_axis_cap_deg": 45.0,
            "grasp_and_release_rotation": "strict",
            "objective_weights": asdict(ObjectiveSettings.delta_q_squared_only()),
            "solver": "single-step full-space SQP with internal elastic Phase-I; no external fallback",
            "phase_metric_derivatives": "continuous over full path, then attributed to each phase",
        },
        "summary": _aggregate(episodes),
        "episodes": episodes,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "results.json", payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
