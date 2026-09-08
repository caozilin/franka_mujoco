"""Paired task benchmark for DLS, RangedIK and constrained SQP.

Every condition receives the same deterministic scene, scripted 10 Hz 6+1
action sequence and physics budget.  The tolerance condition uses the final
counterfactual annotation stored beside each task dataset.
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

from tasktol.benchmark.metrics import MultiRateEvaluationRecorder
from tasktol.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_PHYSICS_TIMESTEP,
    DEFAULT_MAX_GRIPPER_FORCE,
    GRIPPER_TRAVEL_TIME,
    PROJECT_ROOT,
    TELEOP_DT,
)
from tasktol.control.constrained_sqp import ConstrainedSQPIK, SQPSettings
from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.ranged_ik import RangedIK
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.types import OptimizerSettings
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
from tasktol.simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks import ManipulationPhase, PhaseClassifier, create_task_evaluator
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.oracle import precompute_dataset_oracle_tolerance
from tasktol.tolerance.specification import symmetric_rotation_tolerance_bounds
from tasktol.tolerance.runtime import (
    advance_reference_pose,
    advance_pre_sqp_rotation_reference,
    project_rotation_cycle_target,
)
from tasktol.tolerance.state import (
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_MODES,
    ORIENTATION_REFERENCE_PRE_SQP,
    RotationalToleranceState,
    PreSQPReferenceState,
    stage_handoff_target,
)


_SETTLE_TIME_S = 1.0
_FINAL_HOLD_TICKS = 10
_CONTROLLERS = ("ranged", "dls", "sqp", "sqp_reduced")


@dataclass(frozen=True)
class Case:
    scene: str
    task: str
    annotation_path: str
    seed: int
    controller: str
    tolerance: bool
    orientation_reference_mode: str
    max_frames: int
    pregrasp_tolerance_deg: tuple[float, float, float] | None = None
    postgrasp_tolerance_deg: tuple[float, float, float] | None = None
    tolerance_dimensions: int | None = None


def _annotation(path: str) -> tuple[dict[str, tuple[float, ...]], dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload.get("symmetric_rotation_tolerance_rad")
    if not isinstance(values, dict):
        raise ValueError(f"Missing final symmetric tolerance: {path}")
    profiles = {
        stage: tuple(float(value) for value in symmetric_rotation_tolerance_bounds(
            values[stage],
        ))
        for stage in ("pregrasp", "postgrasp")
    }
    return profiles, payload


def _robot_body_ids(model: mujoco.MjModel, root_name: str) -> set[int]:
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    result: set[int] = set()
    for body in range(model.nbody):
        current = body
        while current > root:
            current = int(model.body_parentid[current])
        if current == root:
            result.add(body)
    return result


def _self_collision(model: mujoco.MjModel, data: mujoco.MjData, bodies: set[int]) -> bool:
    for index in range(data.ncon):
        contact = data.contact[index]
        if float(contact.dist) > 1.0e-6:
            continue
        first = int(model.geom_bodyid[int(contact.geom1)])
        second = int(model.geom_bodyid[int(contact.geom2)])
        if first != second and first in bodies and second in bodies:
            return True
    return False


def _run(case: Case) -> dict[str, Any]:
    started = time.perf_counter()
    profiles, annotation = _annotation(case.annotation_path)
    if case.pregrasp_tolerance_deg is not None:
        profiles["pregrasp"] = tuple(float(value) for value in (
            symmetric_rotation_tolerance_bounds(
                np.radians(case.pregrasp_tolerance_deg),
            )
        ))
    if case.postgrasp_tolerance_deg is not None:
        profiles["postgrasp"] = tuple(float(value) for value in (
            symmetric_rotation_tolerance_bounds(
                np.radians(case.postgrasp_tolerance_deg),
            )
        ))
    if case.tolerance_dimensions is not None:
        dimensions = int(case.tolerance_dimensions)
        for stage in ("pregrasp", "postgrasp"):
            values = list(profiles[stage])
            profiles[stage] = tuple(
                value if index < dimensions else 0.0
                for index, value in enumerate(values)
            )
    model = load_scene_model(case.scene, "panda")
    configure_contact_solver(model, DEFAULT_MAX_PHYSICS_TIMESTEP)
    handles = find_handles(model)
    configure_gripper(
        model, handles, DEFAULT_GRIPPER_FORCE_SCALE,
        DEFAULT_MAX_GRIPPER_FORCE, DEFAULT_FINGER_SLIDE_FRICTION,
    )
    data = mujoco.MjData(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=case.scene)
    manager.activate(data, case.scene)
    ObjectLayoutRandomizer(
        model, manager, limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, case.seed)
    set_gripper_fully_open(model, data, handles)
    for _ in range(max(1, round(_SETTLE_TIME_S / float(model.opt.timestep)))):
        mujoco.mj_step(model, data)

    initial_position, initial_rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(case.task, case.scene, data, initial_position, initial_rotation)
    offline_terminal_rotation = executor.frames[-1].rotation.copy()
    actions = list(executor.actions)
    oracle = precompute_dataset_oracle_tolerance(
        model, data, handles, scene=case.scene, task=case.task,
        profiles_rad=profiles,
    )
    evaluator = create_task_evaluator(case.scene, case.task, model, data)
    phase_classifier = PhaseClassifier(model, handles)
    objective = ObjectiveSettings.reference_defaults()
    ranged = RangedIK(
        model, handles,
        OptimizerSettings(max_iterations=100, max_time_s=0.095), objective,
    )
    dls = NullspaceIK(model, handles)
    sqp = ConstrainedSQPIK(
        model, handles, SQPSettings(max_iterations=20, max_time_s=0.095), objective,
    )
    sqp_reduced = ConstrainedSQPIK(
        model, handles,
        SQPSettings(max_iterations=20, max_time_s=0.095, use_nullspace_reduction=True),
        objective,
    )
    tolerance = RotationalToleranceState(target=initial_rotation, frame=initial_rotation)
    pre_sqp_reference_state = PreSQPReferenceState(initial_rotation)
    active_dofs = np.ones(6, dtype=bool)
    target = TargetPose(initial_position.copy(), initial_rotation.copy())
    instantaneous_rotation = initial_rotation.copy()
    joint_target = data.qpos[handles.qpos_ids].copy()
    joint_command = joint_target.copy()
    previous_dls = joint_target.copy()
    previous_dls2 = joint_target.copy()
    gripper_ctrl = handles.spec.gripper_open_ctrl
    gripper_speed = abs(
        handles.spec.gripper_open_ctrl - handles.spec.gripper_closed_ctrl
    ) / GRIPPER_TRAVEL_TIME
    physics_steps = max(1, round(TELEOP_DT / float(model.opt.timestep)))
    recorder = MultiRateEvaluationRecorder(model, handles, TELEOP_DT)
    recorder.start()
    robot_bodies = _robot_body_ids(model, handles.spec.base_body)
    collision_count = 0
    self_collision = False
    solver_times: list[float] = []
    solver_iterations: list[int] = []
    maximum_raw_non_tolerance_history_rad = 0.0
    maximum_applied_non_tolerance_history_rad = 0.0
    previous_phase = ManipulationPhase.PREGRASP
    executed = 0

    total_ticks = min(case.max_frames, len(actions) + _FINAL_HOLD_TICKS)
    for tick in range(total_ticks):
        evaluation_start_position = target.position.copy()
        evaluation_start_rotation = instantaneous_rotation.copy()
        action = actions[tick] if tick < len(actions) else actions[-1]
        commanded_closed = action.gripper_closed if tick < len(actions) else actions[-1].gripper_closed
        phase_observation = phase_classifier.update_from_data(
            data, commanded_closed,
        )
        phase = phase_observation.phase
        previous_ranged_axes = tolerance.ranged.copy()

        if phase in (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP):
            planned = oracle.stable_stage(phase).rotation
            tolerance.configure_stage(
                int(phase), rotation_matrix(planned.target_rotation_vector_base_rad),
                rotation_matrix(planned.tolerance_frame_rotation_vector_base_rad),
                planned.maximum_limits_rad,
                negative_limits=planned.negative_limits_rad,
                positive_limits=planned.positive_limits_rad,
                preserve_postgrasp_bias=True,
            )
            tolerance.ranged = (
                planned.ranged_axes
                if case.tolerance
                else np.zeros(3, dtype=bool)
            )
        else:
            tolerance.active_stage = int(phase)
            tolerance.ranged[:] = False
        semantic_key = (
            int(phase),
            int(phase_observation.subtask_index),
            tuple(
                float(value)
                for value in np.round(tolerance.target.reshape(-1), 12)
            ),
        )
        if phase != previous_phase:
            # Both reference modes hand off the previous optimized trajectory;
            # physical FK tracking error is not a controller reference.
            target.rotation = stage_handoff_target(
                target.rotation,
                instantaneous_rotation,
                previous_ranged_axes,
                stage_changed=True,
            )
            instantaneous_rotation = target.rotation.copy()
            if (
                case.orientation_reference_mode
                == ORIENTATION_REFERENCE_PRE_SQP
            ):
                pre_sqp_reference_state.reset(
                    instantaneous_rotation,
                    semantic_key=semantic_key,
                    ranged_axes=tolerance.ranged,
                    nominal_rotation_reference=tolerance.target,
                    tolerance_frame=tolerance.frame,
                )
            tolerance.handle_phase_transition(
                int(previous_phase),
                int(phase),
                instantaneous_rotation,
                target.rotation,
            )
            previous_phase = phase

        previous_optimized_rotation = target.rotation.copy()
        if tick < len(actions):
            if (
                case.orientation_reference_mode
                == ORIENTATION_REFERENCE_PRE_SQP
            ):
                tolerance.update_intent(action.value[3:6], TELEOP_DT)
                target.position = target.position + action.value[:3]
                (
                    target.rotation,
                    pre_sqp_diagnostics,
                ) = advance_pre_sqp_rotation_reference(
                    tolerance,
                    pre_sqp_reference_state,
                    previous_optimized_rotation,
                    action.value[3:6],
                    semantic_key=semantic_key,
                )
            else:
                target.position, target.rotation = advance_reference_pose(
                    target.position,
                    target.rotation,
                    action.value,
                    tolerance=tolerance,
                    dt=TELEOP_DT,
                )
                _, pre_sqp_diagnostics = advance_pre_sqp_rotation_reference(
                    tolerance,
                    pre_sqp_reference_state,
                    previous_optimized_rotation,
                    action.value[3:6],
                    semantic_key=semantic_key,
                )
            non_tolerance = ~tolerance.ranged
            if np.any(non_tolerance):
                maximum_raw_non_tolerance_history_rad = max(
                    maximum_raw_non_tolerance_history_rad,
                    float(np.max(np.abs(
                        pre_sqp_diagnostics.candidate_error_tolerance_frame[
                            non_tolerance
                        ],
                    ))),
                )
                applied = (
                    pre_sqp_diagnostics.pre_sqp_error_tolerance_frame
                    if case.orientation_reference_mode
                    == ORIENTATION_REFERENCE_PRE_SQP
                    else pre_sqp_diagnostics.candidate_error_tolerance_frame
                )
                maximum_applied_non_tolerance_history_rad = max(
                    maximum_applied_non_tolerance_history_rad,
                    float(np.max(np.abs(applied[non_tolerance]))),
                )

        active_dofs[:] = True
        active_dofs[3:] = ~tolerance.ranged
        for axis in range(3):
            axis_task = tolerance.task(
                axis,
                target.rotation,
                target.rotation,
                target.rotation,
            )
            if axis == 0:
                rotation_tasks = []
            rotation_tasks.append(axis_task)
            ranged.set_axis_task(axis + 3, axis_task)
            sqp.set_axis_task(axis + 3, axis_task)

        if case.controller == "dls":
            solve_started = time.perf_counter()
            qdot, dls_diag = dls.solve(data, target, active_dofs, tolerance.frame)
            solver_elapsed_ms = (time.perf_counter() - solve_started) * 1000.0
            joint_target = np.clip(
                joint_target + qdot * TELEOP_DT, handles.joint_lower, handles.joint_upper,
            )
            # Objective evaluation is metric instrumentation, not part of the
            # traditional DLS controller latency.
            diagnostics = ranged.evaluate_objective(
                joint_target, target, active_dofs, previous_dls, previous_dls2,
                nullspace_speed=dls_diag.nullspace_speed,
                tolerance_rotation=tolerance.frame,
            )
            previous_dls2, previous_dls = previous_dls, joint_target.copy()
        elif case.controller in ("sqp", "sqp_reduced"):
            solve_started = time.perf_counter()
            backend = sqp if case.controller == "sqp" else sqp_reduced
            joint_target, diagnostics = backend.solve(data, target, active_dofs, tolerance.frame)
            solver_elapsed_ms = (time.perf_counter() - solve_started) * 1000.0
        else:
            solve_started = time.perf_counter()
            joint_target, diagnostics = ranged.solve(data, target, active_dofs, tolerance.frame)
            solver_elapsed_ms = (time.perf_counter() - solve_started) * 1000.0
        solver_times.append(solver_elapsed_ms)
        solver_iterations.append(int(getattr(diagnostics, "iterations", 0)))

        optimized = ranged.kinematics.evaluate(
            joint_target, include_manipulability=False, include_link_points=False,
        )
        if np.any(tolerance.ranged):
            instantaneous_rotation, _ = project_rotation_cycle_target(
                tolerance,
                target.rotation,
                optimized.rotation,
                tuple(rotation_tasks),
            )
        else:
            instantaneous_rotation = target.rotation.copy()
        target.rotation = instantaneous_rotation.copy()

        interpolation_start = joint_command.copy()
        recorder.begin_control_interval(
            evaluation_start_position,
            evaluation_start_rotation,
            target.position,
            instantaneous_rotation,
            joint_target,
        )
        contact_before = getattr(evaluator, "collision", None)
        for physics_index in range(physics_steps):
            alpha = (physics_index + 1) / physics_steps
            joint_command = (1.0 - alpha) * interpolation_start + alpha * joint_target
            data.ctrl[handles.actuator_ids] = joint_command
            gripper_goal = (
                handles.spec.gripper_closed_ctrl if commanded_closed
                else handles.spec.gripper_open_ctrl
            )
            maximum_step = gripper_speed * float(model.opt.timestep)
            gripper_ctrl += float(np.clip(gripper_goal - gripper_ctrl, -maximum_step, maximum_step))
            data.ctrl[handles.gripper_id] = gripper_ctrl
            mujoco.mj_step(model, data)
            recorder.sample_physics(
                data,
                alpha,
                commanded=(tick < len(actions)),
            )
            evaluator.observe_contacts(
                data, tick, tick * TELEOP_DT + (physics_index + 1) * float(model.opt.timestep),
            )
            self_collision = self_collision or _self_collision(model, data, robot_bodies)
        if contact_before is None and getattr(evaluator, "collision", None) is not None:
            collision_count += 1
        evaluator.observe_frame(data, commanded_closed, tick, (tick + 1) * TELEOP_DT)
        executed = tick + 1
        if evaluator.should_abort:
            break

    finished = executed >= len(actions)
    evaluation = evaluator.result(
        executor_finished=finished,
        timed_out=not finished and not evaluator.should_abort,
    )
    success = bool(evaluation["success"]) and not self_collision
    trajectory = recorder.summary.actual_1khz.as_dict()
    trajectory["total_joint_movement_rad"] = (
        max(0, trajectory["samples"] - 1)
        * trajectory["mean_joint_movement_rad"]
        * float(model.opt.timestep)
        / TELEOP_DT
    )
    return {
        "scene": case.scene,
        "task": case.task,
        "seed": case.seed,
        "controller": case.controller,
        "tolerance": case.tolerance,
        "tolerance_dimensions": case.tolerance_dimensions,
        "orientation_reference_mode": case.orientation_reference_mode,
        "maximum_raw_non_tolerance_history_rad": (
            maximum_raw_non_tolerance_history_rad
        ),
        "maximum_applied_non_tolerance_history_rad": (
            maximum_applied_non_tolerance_history_rad
        ),
        "success": success,
        "termination_reason": evaluation.get("termination_reason", "unknown"),
        "final_conditions": evaluation.get("final_conditions"),
        "collision": evaluation.get("collision"),
        "collision_count": collision_count,
        "self_collision": self_collision,
        "terminal_reference_rotation_error_deg": math.degrees(float(
            np.linalg.norm(rotation_vector(
                offline_terminal_rotation.T @ instantaneous_rotation,
            )),
        )),
        "frames": executed,
        "wall_time_s": time.perf_counter() - started,
        "solver_mean_ms": float(np.mean(solver_times)),
        "solver_p95_ms": float(np.percentile(solver_times, 95.0)),
        "solver_mean_iterations": float(np.mean(solver_iterations)),
        "trajectory": trajectory,
        "trajectory_domains": recorder.summary.as_dict(),
        "tolerance_profiles_rad": profiles,
        "annotation_method": annotation.get("method"),
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    metric_names = (
        "mean_position_error_m", "mean_rotation_error_rad",
        "mean_joint_acceleration_rad_s2",
        "mean_joint_jerk_rad_s3", "mean_manipulability",
        "mean_joint_movement_rad",
        "total_joint_movement_rad",
    )
    keys = sorted({
        (
            row["controller"], row["tolerance"],
            row["orientation_reference_mode"], row.get("tolerance_dimensions"),
        )
        for row in rows
    })
    for controller, tolerance, reference_mode, tolerance_dimensions in keys:
        selected = [
            row for row in rows
            if (
                row["controller"] == controller
                and row["tolerance"] == tolerance
                and row["orientation_reference_mode"] == reference_mode
                and row.get("tolerance_dimensions") == tolerance_dimensions
            )
        ]
        item: dict[str, Any] = {
            "controller": controller,
            "tolerance": tolerance,
            "orientation_reference_mode": reference_mode,
            "tolerance_dimensions": tolerance_dimensions,
            "episodes": len(selected),
            "success_rate": float(np.mean([row["success"] for row in selected])),
            "collision_rate": float(np.mean([
                row["collision_count"] > 0 or row["self_collision"] for row in selected
            ])),
            "mean_solver_ms": float(np.mean([row["solver_mean_ms"] for row in selected])),
            "p95_solver_ms": float(np.mean([row["solver_p95_ms"] for row in selected])),
        }
        for name in metric_names:
            item[name] = float(np.mean([row["trajectory"][name] for row in selected]))
        result.append(item)
    return result


def _aggregate_by_task(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        task: _aggregate([row for row in rows if row["task"] == task])
        for task in sorted({str(row["task"]) for row in rows})
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=5, help="Seeds per annotated task")
    parser.add_argument(
        "--seed-value", type=int, action="append", default=[],
        help="Explicit seed; repeat to override annotation search seeds",
    )
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument(
        "--tolerance-dimensions", type=int, action="append", choices=(0, 1, 2, 3),
        default=[], help="Run only selected 0/1/2/3-axis tolerance groups",
    )
    parser.add_argument(
        "--pregrasp-tolerance-deg", type=float, nargs=3, default=None,
        metavar=("RX", "RY", "RZ"),
        help="Override annotation with symmetric Pre-grasp tolerances",
    )
    parser.add_argument(
        "--postgrasp-tolerance-deg", type=float, nargs=3, default=None,
        metavar=("RX", "RY", "RZ"),
        help="Override annotation with symmetric Post-grasp tolerances",
    )
    parser.add_argument("--controller", action="append", choices=_CONTROLLERS, default=[])
    parser.add_argument(
        "--tolerance-only",
        action="store_true",
        help="Run only the maximum annotated tolerance condition",
    )
    parser.add_argument(
        "--orientation-reference",
        action="append",
        choices=tuple(sorted(ORIENTATION_REFERENCE_MODES)),
        default=[],
        help=(
            "Reference propagation to benchmark; repeat to select modes. "
            "The default runs the baseline and pre-SQP reference controller."
        ),
    )
    parser.add_argument("--task", action="append", default=[], help="Exact task label; repeatable")
    parser.add_argument(
        "--scene", action="append", default=[],
        help="Exact scene label; repeatable",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "v1" / "panda",
        help="Panda dataset root containing scene/task annotation folders",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    annotations = sorted(args.dataset_root.glob("*/*/tolerance_annotation.json"))
    discovered: dict[tuple[str, str], tuple[Path, list[int], bool]] = {}
    for path in annotations:
        _, payload = _annotation(str(path))
        task = str(payload["task"])
        if args.task and task not in args.task:
            continue
        scene = str(payload["scene"])
        if args.scene and scene not in args.scene:
            continue
        seeds = [int(value) for value in payload.get("search", {}).get("case_seeds", [])]
        if args.seed_value:
            seeds = [int(value) for value in args.seed_value]
        if not seeds:
            seeds = [-1]
        key = (scene, task)
        has_metadata = (path.parent / "task_metadata.json").is_file()
        previous = discovered.get(key)
        if previous is None or (has_metadata and not previous[2]):
            discovered[key] = (path, seeds[:args.seeds], has_metadata)
    task_specs = [
        (scene, task, path, seeds)
        for (scene, task), (path, seeds, _) in sorted(discovered.items())
    ]
    if not task_specs:
        raise ValueError("No matching annotated Panda tasks")
    controllers = tuple(args.controller) or _CONTROLLERS
    reference_modes = tuple(args.orientation_reference) or (
        ORIENTATION_REFERENCE_BASELINE,
        ORIENTATION_REFERENCE_PRE_SQP,
    )
    tolerance_conditions = (True,) if args.tolerance_only else (False, True)
    tolerance_dimension_groups = tuple(args.tolerance_dimensions) or (None,)
    cases = [
        Case(
            scene, task, str(path), seed, controller, tolerance,
            reference_mode,
            args.max_frames,
            (
                None
                if args.pregrasp_tolerance_deg is None
                else tuple(args.pregrasp_tolerance_deg)
            ),
            (
                None
                if args.postgrasp_tolerance_deg is None
                else tuple(args.postgrasp_tolerance_deg)
            ),
            tolerance_dimensions,
        )
        for scene, task, path, seeds in task_specs
        for seed in seeds
        for controller in controllers
        for tolerance in tolerance_conditions
        for reference_mode in reference_modes
        for tolerance_dimensions in tolerance_dimension_groups
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, case): case for case in cases}
        for index, future in enumerate(as_completed(futures), 1):
            case = futures[future]
            try:
                row = future.result()
            except Exception as error:
                row = {
                    **asdict(case), "success": False,
                    "termination_reason": f"runner_error:{type(error).__name__}: {error}",
                }
            rows.append(row)
            print(
                f"[{index:02d}/{len(cases)}] {case.task} seed={case.seed} "
                f"{case.controller} tol={'on' if case.tolerance else 'off'} "
                f"ref={case.orientation_reference_mode} "
                f"success={row['success']}", flush=True,
            )
    valid = [row for row in rows if "trajectory" in row]
    payload = {
        "experiment": "paired_preset_controller_tolerance_benchmark",
        "robot": "panda",
        "controller_hz": 1.0 / TELEOP_DT,
        "workers": args.workers,
        "orientation_reference_modes": list(reference_modes),
        "tasks": [task for _, task, _, _ in task_specs],
        "episodes": rows,
        "aggregate": _aggregate(valid),
        "aggregate_by_task": _aggregate_by_task(valid),
    }
    if args.output is None:
        output_dir = PROJECT_ROOT / "analysis_results" / "preset_controller_benchmark"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / (datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    else:
        output = args.output
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["aggregate"], ensure_ascii=False, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
