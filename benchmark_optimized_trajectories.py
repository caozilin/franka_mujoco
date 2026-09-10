"""Paired 10 Hz optimized-waypoint benchmark for TaskTol controllers.

This benchmark deliberately excludes actuator tracking, contact evaluation,
task success, and policy latency.  Each optimized joint waypoint becomes the
state used by the next 10 Hz solve, so the reported trajectory metrics describe
the controller's optimized path only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from tasktol.benchmark.catalog import benchmark_seed_plan
from tasktol.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    PROJECT_ROOT,
    TELEOP_DT,
)
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import TargetPose
from tasktol.control.ranged_ik import RangedIK
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.types import OptimizerSettings
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from tasktol.simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks import ManipulationPhase
from tasktol.tasks.catalog import ADJUST_BOTTLE_TASK, BLOCK_TO_PLATE_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import TaskAction
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tolerance.specification import symmetric_rotation_tolerance_bounds
from tasktol.tolerance.runtime import (
    advance_reference_pose,
    project_rotation_cycle_target,
)
from tasktol.tolerance.state import RotationalToleranceState, stage_handoff_target


_TASKS = (
    ("Adjust Bottle", ADJUST_BOTTLE_TASK),
    ("Blocks", BLOCK_TO_PLATE_TASK),
)
_CONTROLLERS = ("ranged", "sqp")


@dataclass(frozen=True)
class Case:
    scene: str
    task: str
    seed: int
    controller: str
    tolerance: bool
    maximum_ticks: int
    pregrasp_dy_rad: float
    postgrasp_dz_rad: float


def _safe_norm_rows(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(0)
    return np.linalg.norm(values, axis=1)


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def _percentile(values: np.ndarray, percentile: float) -> float:
    return float(np.percentile(values, percentile)) if values.size else 0.0


def _trajectory_metrics(
    positions: np.ndarray,
    rotations: np.ndarray,
    joints: np.ndarray,
    target_positions: np.ndarray,
    target_rotations: np.ndarray,
    manipulability: np.ndarray,
) -> dict[str, Any]:
    position_error = _safe_norm_rows(target_positions - positions)
    rotation_error = np.asarray([
        np.linalg.norm(rotation_vector(target.T @ actual))
        for target, actual in zip(target_rotations, rotations, strict=True)
    ])
    joint_delta = np.diff(joints, axis=0)
    velocity = joint_delta / TELEOP_DT
    acceleration = np.diff(velocity, axis=0) / TELEOP_DT
    jerk = np.diff(acceleration, axis=0) / TELEOP_DT
    movement = _safe_norm_rows(joint_delta)
    acceleration_norm = _safe_norm_rows(acceleration)
    jerk_norm = _safe_norm_rows(jerk)
    return {
        "samples": int(len(joints)),
        "mean_position_error_m": _mean(position_error),
        "p95_position_error_m": _percentile(position_error, 95.0),
        "mean_rotation_error_rad": _mean(rotation_error),
        "p95_rotation_error_rad": _percentile(rotation_error, 95.0),
        "mean_joint_acceleration_rad_s2": _mean(acceleration_norm),
        "mean_joint_jerk_rad_s3": _mean(jerk_norm),
        "p95_joint_jerk_rad_s3": _percentile(jerk_norm, 95.0),
        "max_joint_jerk_rad_s3": float(np.max(jerk_norm)) if jerk_norm.size else 0.0,
        "mean_joint_movement_rad": _mean(movement),
        "total_joint_movement_rad": float(np.sum(movement)),
        "mean_manipulability": _mean(manipulability),
    }


def _script_phase(
    action: TaskAction,
    previous: ManipulationPhase,
) -> ManipulationPhase:
    """Map descriptive preset labels onto the canonical TaskTol phases."""
    label = action.phase.casefold()
    if "release" in label:
        return ManipulationPhase.RELEASE
    if action.gripper_closed:
        if "close gripper" in label:
            return ManipulationPhase.GRASP
        return ManipulationPhase.POSTGRASP
    if previous in (ManipulationPhase.POSTGRASP, ManipulationPhase.RELEASE):
        return ManipulationPhase.RELEASE
    return ManipulationPhase.PREGRASP


def _run(case: Case) -> dict[str, Any]:
    started = time.perf_counter()
    model = load_scene_model(case.scene, "panda")
    configure_contact_solver(model, float(model.opt.timestep))
    handles = find_handles(model)
    configure_gripper(
        model,
        handles,
        DEFAULT_GRIPPER_FORCE_SCALE,
        DEFAULT_MAX_GRIPPER_FORCE,
        DEFAULT_FINGER_SLIDE_FRICTION,
    )
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=case.scene)
    manager.activate(data, case.scene)
    ObjectLayoutRandomizer(
        model,
        manager,
        limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, case.seed)
    set_gripper_fully_open(model, data, handles)
    mujoco.mj_forward(model, data)

    initial_position, initial_rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        case.task,
        case.scene,
        data,
        initial_position,
        initial_rotation,
    )
    actions = list(executor.actions[:case.maximum_ticks])
    profiles = {
        "pregrasp": symmetric_rotation_tolerance_bounds(
            (0.0, case.pregrasp_dy_rad, 0.0),
        ),
        "postgrasp": symmetric_rotation_tolerance_bounds(
            (0.0, 0.0, case.postgrasp_dz_rad),
        ),
    }
    oracle = precompute_dataset_oracle_tolerance(
        model,
        data,
        handles,
        scene=case.scene,
        task=case.task,
        profiles_rad=profiles,
    )

    objective = ObjectiveSettings.reference_defaults()
    ranged = RangedIK(
        model,
        handles,
        OptimizerSettings(max_iterations=100, max_time_s=0.095),
        objective,
    )
    sqp = ConstrainedSQPIK(
        model,
        handles,
        SQPSettings(max_iterations=20, max_time_s=0.095),
        objective,
        hard_tolerance_constraints=case.controller != "sqp_soft",
    )
    tolerance = RotationalToleranceState(
        target=initial_rotation,
        frame=initial_rotation,
    )
    active_dofs = np.ones(6, dtype=bool)
    target = TargetPose(initial_position.copy(), initial_rotation.copy())
    optimized_rotation_target = initial_rotation.copy()
    previous_phase = ManipulationPhase.PREGRASP
    joint_target = data.qpos[handles.qpos_ids].copy()

    positions: list[np.ndarray] = []
    rotations: list[np.ndarray] = []
    joints: list[np.ndarray] = []
    target_positions: list[np.ndarray] = []
    target_rotations: list[np.ndarray] = []
    manipulabilities: list[float] = []
    solver_ms: list[float] = []
    solver_iterations: list[int] = []
    solver_converged: list[bool] = []
    phase_counts = {phase.key: 0 for phase in ManipulationPhase}

    for action in actions:
        phase = _script_phase(action, previous_phase)
        phase_counts[phase.key] += 1
        previous_ranged = tolerance.ranged.copy()
        if case.tolerance and phase in (
            ManipulationPhase.PREGRASP,
            ManipulationPhase.POSTGRASP,
        ):
            planned = oracle.stable_stage(phase).rotation
            tolerance.configure_stage(
                int(phase),
                rotation_matrix(planned.target_rotation_vector_base_rad),
                rotation_matrix(
                    planned.tolerance_frame_rotation_vector_base_rad,
                ),
                planned.maximum_limits_rad,
                negative_limits=planned.negative_limits_rad,
                positive_limits=planned.positive_limits_rad,
                preserve_postgrasp_bias=True,
            )
            tolerance.ranged = planned.ranged_axes
        else:
            tolerance.active_stage = int(phase)
            tolerance.ranged[:] = False

        if phase is not previous_phase:
            target.rotation = stage_handoff_target(
                target.rotation,
                optimized_rotation_target,
                previous_ranged,
                stage_changed=True,
            )
            optimized_rotation_target = target.rotation.copy()
            tolerance.handle_phase_transition(
                int(previous_phase),
                int(phase),
                optimized_rotation_target,
                target.rotation,
            )
            previous_phase = phase

        target.position, target.rotation = advance_reference_pose(
            target.position,
            target.rotation,
            action.value,
            tolerance=tolerance,
            dt=TELEOP_DT,
        )

        active_dofs[:] = True
        active_dofs[3:] = ~tolerance.ranged
        rotation_tasks = []
        for axis in range(3):
            axis_task = tolerance.task(
                axis,
                target.rotation,
                target.rotation,
                target.rotation,
            )
            rotation_tasks.append(axis_task)
            ranged.set_axis_task(axis + 3, axis_task)
            sqp.set_axis_task(axis + 3, axis_task)

        solve_started = time.perf_counter()
        if case.controller in ("sqp", "sqp_soft", "sqp_hard"):
            joint_target, diagnostics = sqp.solve(
                data, target, active_dofs, tolerance.frame,
            )
        else:
            joint_target, diagnostics = ranged.solve(
                data, target, active_dofs, tolerance.frame,
            )
        solver_ms.append((time.perf_counter() - solve_started) * 1000.0)
        solver_iterations.append(int(getattr(diagnostics, "iterations", 0)))
        solver_converged.append(bool(getattr(diagnostics, "converged", True)))

        optimized = ranged.kinematics.evaluate(
            joint_target,
            include_manipulability=True,
            include_link_points=False,
        )
        if np.any(tolerance.ranged):
            optimized_rotation_target, _ = project_rotation_cycle_target(
                tolerance,
                target.rotation,
                optimized.rotation,
                tuple(rotation_tasks),
            )
        else:
            optimized_rotation_target = target.rotation.copy()
        target.rotation = optimized_rotation_target.copy()

        positions.append(optimized.position.copy())
        rotations.append(optimized.rotation.copy())
        joints.append(joint_target.copy())
        target_positions.append(target.position.copy())
        target_rotations.append(optimized_rotation_target.copy())
        manipulabilities.append(float(optimized.manipulability or 0.0))

        previous_q = data.qpos[handles.qpos_ids].copy()
        data.qpos[handles.qpos_ids] = joint_target
        data.qvel[handles.dof_ids] = (joint_target - previous_q) / TELEOP_DT
        mujoco.mj_forward(model, data)

    metrics = _trajectory_metrics(
        np.asarray(positions),
        np.asarray(rotations),
        np.asarray(joints),
        np.asarray(target_positions),
        np.asarray(target_rotations),
        np.asarray(manipulabilities),
    )
    return {
        **asdict(case),
        "controller_hz": 1.0 / TELEOP_DT,
        "frames": len(actions),
        "phase_counts": phase_counts,
        "trajectory": metrics,
        "solver": {
            "mean_ms": _mean(np.asarray(solver_ms)),
            "p95_ms": _percentile(np.asarray(solver_ms), 95.0),
            "mean_iterations": _mean(np.asarray(solver_iterations)),
            "converged_fraction": _mean(np.asarray(solver_converged, dtype=float)),
        },
        "wall_time_s": time.perf_counter() - started,
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    groups = sorted({
        (row["task"], row["controller"], row["tolerance"])
        for row in rows
    })
    metric_names = (
        "mean_position_error_m",
        "p95_position_error_m",
        "mean_rotation_error_rad",
        "p95_rotation_error_rad",
        "mean_joint_acceleration_rad_s2",
        "mean_joint_jerk_rad_s3",
        "p95_joint_jerk_rad_s3",
        "max_joint_jerk_rad_s3",
        "mean_joint_movement_rad",
        "total_joint_movement_rad",
        "mean_manipulability",
    )
    for task, controller, tolerance in groups:
        selected = [
            row for row in rows
            if (
                row["task"] == task
                and row["controller"] == controller
                and row["tolerance"] == tolerance
            )
        ]
        item: dict[str, Any] = {
            "task": task,
            "controller": controller,
            "tolerance": tolerance,
            "episodes": len(selected),
            "mean_solver_ms": float(np.mean([
                row["solver"]["mean_ms"] for row in selected
            ])),
            "mean_solver_iterations": float(np.mean([
                row["solver"]["mean_iterations"] for row in selected
            ])),
            "mean_converged_fraction": float(np.mean([
                row["solver"]["converged_fraction"] for row in selected
            ])),
        }
        for name in metric_names:
            item[name] = float(np.mean([
                row["trajectory"][name] for row in selected
            ]))
        result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument(
        "--seed-value",
        action="append",
        type=int,
        default=[],
        help="Explicit paired seed; repeat to override --seeds/--seed",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-ticks", type=int, default=600)
    parser.add_argument("--pregrasp-dy-deg", type=float, default=45.0)
    parser.add_argument("--postgrasp-dz-deg", type=float, default=60.0)
    parser.add_argument("--sqp-tolerance-backend-comparison", action="store_true",
                        help="Compare SQP soft-range objective against hard QP bounds.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers <= 0 or args.max_ticks <= 0:
        raise ValueError("--workers and --max-ticks must be positive")
    seeds = (
        tuple(args.seed_value)
        if args.seed_value
        else benchmark_seed_plan(args.seeds, args.seed)
    )
    if len(set(seeds)) != len(seeds):
        raise ValueError("Explicit --seed-value entries must be unique")
    controllers = (
        ("sqp_soft", "sqp_hard")
        if args.sqp_tolerance_backend_comparison else _CONTROLLERS
    )
    cases = [
        Case(
            scene,
            task,
            seed,
            controller,
            tolerance,
            args.max_ticks,
            math.radians(args.pregrasp_dy_deg),
            math.radians(args.postgrasp_dz_deg),
        )
        for scene, task in _TASKS
        for seed in seeds
        for controller in controllers
        for tolerance in ((True,) if args.sqp_tolerance_backend_comparison else (False, True))
    ]

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, case): case for case in cases}
        for index, future in enumerate(as_completed(futures), 1):
            case = futures[future]
            try:
                row = future.result()
                rows.append(row)
                state = "ok"
            except Exception as error:
                failures.append({
                    **asdict(case),
                    "error": f"{type(error).__name__}: {error}",
                })
                state = f"error={type(error).__name__}"
            print(
                f"[{index:02d}/{len(cases)}] {case.task} seed={case.seed} "
                f"{case.controller} tol={'on' if case.tolerance else 'off'} {state}",
                flush=True,
            )

    payload = {
        "experiment": "paired_optimized_trajectory_10hz",
        "robot": "panda",
        "controller_hz": 1.0 / TELEOP_DT,
        "seeds": list(seeds),
        "configuration": {
            "tasks": [task for _, task in _TASKS],
            "controllers": list(controllers),
            "tolerance_conditions": [False, True],
            "pregrasp_rotation_tolerance_rad": [
                0.0, 0.0,
                math.radians(args.pregrasp_dy_deg), math.radians(args.pregrasp_dy_deg),
                0.0, 0.0,
            ],
            "postgrasp_rotation_tolerance_rad": [
                0.0, 0.0, 0.0, 0.0,
                math.radians(args.postgrasp_dz_deg), math.radians(args.postgrasp_dz_deg),
            ],
            "evaluation_domain": "optimized joint waypoints at 10 Hz",
            "excluded": [
                "actuator tracking",
                "physics-rate trajectory metrics",
                "contacts and task success",
                "policy inference",
            ],
            "workers": args.workers,
        },
        "episodes": rows,
        "failures": failures,
        "aggregate": _aggregate(rows),
    }
    output = args.output
    if output is None:
        output_dir = PROJECT_ROOT / "analysis_results" / "optimized_trajectory_benchmark"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
        )
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"Failures: {len(failures)}")
    print(f"Saved: {output}")
    if failures:
        raise RuntimeError(f"{len(failures)} benchmark cases failed")


if __name__ == "__main__":
    main()
