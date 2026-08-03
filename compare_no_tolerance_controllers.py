"""Paired no-tolerance DLS/RangedIK free-space comparison."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path

import mujoco
import numpy as np

from tasktol.benchmark.metrics import MultiRateEvaluationRecorder
from tasktol.config import (
    DEFAULT_FINGER_SLIDE_FRICTION,
    DEFAULT_GRIPPER_FORCE_SCALE,
    DEFAULT_MAX_GRIPPER_FORCE,
    PROJECT_ROOT,
    TELEOP_DT,
)
from tasktol.control.dls import NullspaceIK, TargetPose
from tasktol.control.ranged_ik import RangedIK
from tasktol.control.ranged_ik.objective import ObjectiveSettings
from tasktol.control.ranged_ik.types import OptimizerSettings
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import (
    configure_contact_solver,
    configure_gripper,
    ee_pose,
    find_handles,
    set_gripper_fully_open,
    set_home,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.state import RotationalToleranceState


@dataclass(frozen=True)
class SeriesMetrics:
    samples: int
    mean_position_error_m: float
    mean_rotation_error_rad: float
    mean_joint_velocity_rad_s: float
    mean_joint_acceleration_rad_s2: float
    mean_joint_jerk_rad_s3: float
    p95_joint_jerk_rad_s3: float
    max_joint_jerk_rad_s3: float
    mean_joint_movement_rad: float


def _minimum_jerk(value: float) -> float:
    return 10.0 * value**3 - 15.0 * value**4 + 6.0 * value**5


def _trajectory(
    initial_position: np.ndarray,
    initial_rotation: np.ndarray,
    ticks_per_segment: int,
) -> list[TargetPose]:
    offsets = (
        np.array((0.0, 0.0, 0.0)),
        np.array((0.08, 0.05, -0.06)),
        np.array((0.14, -0.04, -0.10)),
        np.array((0.0, 0.0, 0.0)),
    )
    rotation_vectors = tuple(np.radians(value) for value in (
        np.array((0.0, 0.0, 0.0)),
        np.array((8.0, -5.0, 6.0)),
        np.array((-6.0, 8.0, -8.0)),
        np.array((0.0, 0.0, 0.0)),
    ))
    positions = tuple(initial_position + offset for offset in offsets)
    rotations = tuple(
        initial_rotation @ rotation_matrix(vector)
        for vector in rotation_vectors
    )
    targets: list[TargetPose] = []
    for segment in range(len(positions) - 1):
        start_position, end_position = positions[segment:segment + 2]
        start_rotation, end_rotation = rotations[segment:segment + 2]
        delta_rotation = rotation_vector(start_rotation.T @ end_rotation)
        for tick in range(1, ticks_per_segment + 1):
            phase = _minimum_jerk(tick / ticks_per_segment)
            targets.append(TargetPose(
                start_position + phase * (end_position - start_position),
                start_rotation @ rotation_matrix(phase * delta_rotation),
            ))
    return targets


def _series_metrics(
    positions: np.ndarray,
    rotations: np.ndarray,
    joints: np.ndarray,
    targets: list[TargetPose],
) -> SeriesMetrics:
    position_errors = np.array([
        np.linalg.norm(target.position - position)
        for target, position in zip(targets, positions, strict=True)
    ])
    rotation_errors = np.array([
        np.linalg.norm(rotation_vector(target.rotation.T @ rotation))
        for target, rotation in zip(targets, rotations, strict=True)
    ])
    velocity = np.diff(joints, axis=0) / TELEOP_DT
    acceleration = np.diff(velocity, axis=0) / TELEOP_DT
    jerk = np.diff(acceleration, axis=0) / TELEOP_DT
    velocity_norm = np.linalg.norm(velocity, axis=1)
    acceleration_norm = np.linalg.norm(acceleration, axis=1)
    jerk_norm = np.linalg.norm(jerk, axis=1)
    movement = np.linalg.norm(np.diff(joints, axis=0), axis=1)
    return SeriesMetrics(
        samples=len(joints),
        mean_position_error_m=float(np.mean(position_errors)),
        mean_rotation_error_rad=float(np.mean(rotation_errors)),
        mean_joint_velocity_rad_s=float(np.mean(velocity_norm)),
        mean_joint_acceleration_rad_s2=float(np.mean(acceleration_norm)),
        mean_joint_jerk_rad_s3=float(np.mean(jerk_norm)),
        p95_joint_jerk_rad_s3=float(np.percentile(jerk_norm, 95.0)),
        max_joint_jerk_rad_s3=float(np.max(jerk_norm)),
        mean_joint_movement_rad=float(np.mean(movement)),
    )


def _phase_diagnostics(
    joints: np.ndarray,
    rotations: np.ndarray,
    targets: list[TargetPose],
    tolerance_frame: np.ndarray,
    boundary_index: int,
) -> dict[str, object]:
    jerk_norm = np.linalg.norm(
        np.diff(joints, n=3, axis=0) / TELEOP_DT**3,
        axis=1,
    )
    sample_indices = np.arange(3, len(joints))
    pregrasp = sample_indices < boundary_index
    postgrasp = sample_indices >= boundary_index
    transition = np.abs(sample_indices - boundary_index) <= 3
    y_errors = np.array([
        (
            tolerance_frame.T
            @ target.rotation
            @ rotation_vector(target.rotation.T @ rotation)
        )[1]
        for target, rotation in zip(targets, rotations, strict=True)
    ])

    def mean_where(mask: np.ndarray) -> float:
        return float(np.mean(jerk_norm[mask])) if np.any(mask) else 0.0

    top = np.argsort(jerk_norm)[-5:][::-1]
    return {
        "boundary_index": boundary_index,
        "pregrasp_mean_jerk_rad_s3": mean_where(pregrasp),
        "postgrasp_mean_jerk_rad_s3": mean_where(postgrasp),
        "transition_mean_jerk_rad_s3": mean_where(transition),
        "transition_max_jerk_rad_s3": (
            float(np.max(jerk_norm[transition]))
            if np.any(transition)
            else 0.0
        ),
        "pregrasp_mean_abs_y_error_rad": (
            float(np.mean(np.abs(y_errors[:boundary_index])))
            if boundary_index > 0
            else 0.0
        ),
        "pregrasp_max_abs_y_error_rad": (
            float(np.max(np.abs(y_errors[:boundary_index])))
            if boundary_index > 0
            else 0.0
        ),
        "top_jerk_samples": [
            {
                "sample_index": int(sample_indices[index]),
                "jerk_rad_s3": float(jerk_norm[index]),
            }
            for index in top
        ],
    }


def _run(
    mode: str,
    targets: list[TargetPose],
    *,
    max_time_s: float,
    max_iterations: int,
    gradient_tolerance: float = 5e-4,
    objective_settings: ObjectiveSettings | None = None,
    gripper_closed_sequence: list[bool] | None = None,
    use_measured_history: bool = False,
    tracking_feedback_gain: float = 0.0,
    pregrasp_y_tolerance: bool = False,
) -> dict[str, object]:
    model = load_scene_model("Blocks", "panda")
    configure_contact_solver(model, 0.001)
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
    set_gripper_fully_open(model, data, handles)
    SceneManager(model, loaded_scene="Blocks").activate(data, "Blocks")
    initial_position, initial_rotation = ee_pose(data, handles)
    dls = NullspaceIK(model, handles)
    ranged = RangedIK(
        model,
        handles,
        OptimizerSettings(
            max_iterations=max_iterations,
            max_time_s=max_time_s,
            gradient_tolerance=gradient_tolerance,
        ),
        objective_settings or ObjectiveSettings.reference_defaults(),
        use_measured_history=use_measured_history,
    )
    active_dofs = np.ones(6, dtype=bool)
    joint_target = handles.spec.home_q.copy()
    joint_command = joint_target.copy()
    actual_positions: list[np.ndarray] = []
    actual_rotations: list[np.ndarray] = []
    actual_joints: list[np.ndarray] = []
    waypoint_joints: list[np.ndarray] = []
    diagnostics_rows: list[dict[str, float | int | bool]] = []
    recorder = MultiRateEvaluationRecorder(model, handles, TELEOP_DT)
    recorder.start()
    tolerance_state = RotationalToleranceState(
        target=initial_rotation,
        frame=initial_rotation,
    )
    first_closed_index = (
        len(targets)
        if gripper_closed_sequence is None
        else next(
            (
                index
                for index, closed in enumerate(gripper_closed_sequence)
                if closed
            ),
            len(targets),
        )
    )
    physics_steps = round(TELEOP_DT / float(model.opt.timestep))
    gripper_ctrl = handles.spec.gripper_open_ctrl
    gripper_speed = abs(
        handles.spec.gripper_open_ctrl - handles.spec.gripper_closed_ctrl
    )
    if not np.isclose(
        physics_steps * float(model.opt.timestep),
        TELEOP_DT,
    ):
        raise RuntimeError("Physics timestep must divide the controller period")

    evaluation_start_position = initial_position.copy()
    evaluation_start_rotation = initial_rotation.copy()
    for target_index, target in enumerate(targets):
        active_dofs[:] = True
        for rotation_axis in range(3):
            ranged.set_axis_task(rotation_axis + 3, None)
        if pregrasp_y_tolerance and target_index < first_closed_index:
            tolerance_state.ranged[:] = (False, True, False)
            active_dofs[4] = False
            measured_rotation = ee_pose(data, handles)[1]
            ranged.set_axis_task(
                4,
                tolerance_state.task(
                    1,
                    measured_rotation,
                    target.rotation,
                ),
            )
        if mode == "dls":
            velocity, diagnostics = dls.solve(
                data,
                target,
                active_dofs,
                initial_rotation,
            )
            joint_target = np.clip(
                joint_target + velocity * TELEOP_DT,
                handles.joint_lower,
                handles.joint_upper,
            )
        else:
            controller_target = target
            if tracking_feedback_gain > 0.0:
                measured_position, measured_rotation = ee_pose(data, handles)
                position_correction = (
                    target.position - measured_position
                )
                rotation_correction_world = rotation_vector(
                    target.rotation @ measured_rotation.T
                )
                controller_target = TargetPose(
                    target.position
                    + tracking_feedback_gain * position_correction,
                    rotation_matrix(
                        tracking_feedback_gain * rotation_correction_world
                    ) @ target.rotation,
                )
            joint_target, diagnostics = ranged.solve(
                data,
                controller_target,
                active_dofs,
                initial_rotation,
            )
            diagnostics_rows.append({
                "iterations": diagnostics.iterations,
                "gradient_norm": diagnostics.gradient_norm,
                "elapsed_ms": diagnostics.elapsed_ms,
                "converged": bool(diagnostics.converged),
            })

        interpolation_start = joint_command.copy()
        gripper_closed = (
            False
            if gripper_closed_sequence is None
            else gripper_closed_sequence[target_index]
        )
        gripper_goal = (
            handles.spec.gripper_closed_ctrl
            if gripper_closed
            else handles.spec.gripper_open_ctrl
        )
        recorder.begin_control_interval(
            evaluation_start_position,
            evaluation_start_rotation,
            target.position,
            target.rotation,
            joint_target,
        )
        for physics_index in range(physics_steps):
            alpha = (physics_index + 1) / physics_steps
            joint_command = (
                (1.0 - alpha) * interpolation_start
                + alpha * joint_target
            )
            data.ctrl[handles.actuator_ids] = joint_command
            maximum_gripper_step = (
                gripper_speed * float(model.opt.timestep)
            )
            gripper_ctrl += float(np.clip(
                gripper_goal - gripper_ctrl,
                -maximum_gripper_step,
                maximum_gripper_step,
            ))
            data.ctrl[handles.gripper_id] = gripper_ctrl
            mujoco.mj_step(model, data)
            recorder.sample_physics(data, alpha, commanded=True)

        position, rotation = ee_pose(data, handles)
        joints = data.qpos[handles.qpos_ids].copy()
        actual_positions.append(position)
        actual_rotations.append(rotation)
        actual_joints.append(joints)
        waypoint_joints.append(joint_target.copy())
        evaluation_start_position = target.position.copy()
        evaluation_start_rotation = target.rotation.copy()

    actual = _series_metrics(
        np.asarray(actual_positions),
        np.asarray(actual_rotations),
        np.asarray(actual_joints),
        targets,
    )
    waypoint = _series_metrics(
        np.asarray([
            ranged.kinematics.evaluate(
                q,
                include_manipulability=False,
                include_link_points=False,
            ).position
            for q in waypoint_joints
        ]),
        np.asarray([
            ranged.kinematics.evaluate(
                q,
                include_manipulability=False,
                include_link_points=False,
            ).rotation
            for q in waypoint_joints
        ]),
        np.asarray(waypoint_joints),
        targets,
    )
    result: dict[str, object] = {
        "mode": mode,
        "actual_clean": asdict(actual),
        "waypoint_clean": asdict(waypoint),
        "ui_evaluation": recorder.summary.actual_1khz.as_dict(),
        "evaluation_domains": recorder.summary.as_dict(),
        "actual_phase_diagnostics": _phase_diagnostics(
            np.asarray(actual_joints),
            np.asarray(actual_rotations),
            targets,
            initial_rotation,
            first_closed_index,
        ),
        "waypoint_phase_diagnostics": _phase_diagnostics(
            np.asarray(waypoint_joints),
            np.asarray([
                ranged.kinematics.evaluate(
                    q,
                    include_manipulability=False,
                    include_link_points=False,
                ).rotation
                for q in waypoint_joints
            ]),
            targets,
            initial_rotation,
            first_closed_index,
        ),
    }
    if diagnostics_rows:
        result["solver"] = {
            "mean_iterations": float(np.mean([
                row["iterations"] for row in diagnostics_rows
            ])),
            "min_iterations": int(min(
                row["iterations"] for row in diagnostics_rows
            )),
            "max_iterations": int(max(
                row["iterations"] for row in diagnostics_rows
            )),
            "mean_gradient_norm": float(np.mean([
                row["gradient_norm"] for row in diagnostics_rows
            ])),
            "p95_gradient_norm": float(np.percentile([
                row["gradient_norm"] for row in diagnostics_rows
            ], 95.0)),
            "mean_elapsed_ms": float(np.mean([
                row["elapsed_ms"] for row in diagnostics_rows
            ])),
            "converged_fraction": float(np.mean([
                row["converged"] for row in diagnostics_rows
            ])),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks-per-segment", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument(
        "--preset-block",
        action="store_true",
        help="Use the scripted Blue block -> plate task instead of free space.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Run only a named condition; may be repeated.",
    )
    parser.add_argument(
        "--skip-unlimited",
        action="store_true",
        help="Only compare DLS with the online 95 ms RangedIK condition.",
    )
    args = parser.parse_args()
    if args.ticks_per_segment < 4:
        raise ValueError("--ticks-per-segment must be at least 4")

    probe_model = load_scene_model("Blocks", "panda")
    probe_data = mujoco.MjData(probe_model)
    probe_handles = find_handles(probe_model)
    set_home(probe_model, probe_data, probe_handles)
    set_gripper_fully_open(probe_model, probe_data, probe_handles)
    SceneManager(
        probe_model,
        loaded_scene="Blocks",
    ).activate(probe_data, "Blocks")
    initial_position, initial_rotation = ee_pose(probe_data, probe_handles)
    gripper_closed_sequence: list[bool] | None = None
    if args.preset_block:
        preset = PresetTaskExecutor(probe_model, probe_handles)
        preset.start(
            BLOCK_TO_PLATE_TASK,
            "Blocks",
            probe_data,
            initial_position,
            initial_rotation,
        )
        targets = [
            TargetPose(frame.position.copy(), frame.rotation.copy())
            for frame in preset.frames
        ]
        gripper_closed_sequence = [
            frame.gripper_closed for frame in preset.frames
        ]
    else:
        targets = _trajectory(
            initial_position,
            initial_rotation,
            args.ticks_per_segment,
        )
    reference_settings = ObjectiveSettings.reference_defaults()
    no_manipulability = replace(
        reference_settings,
        manipulability_weight=0.0,
    )
    no_auxiliary = replace(
        reference_settings,
        joint_limit_weight=0.0,
        manipulability_weight=0.0,
        self_collision_weight=0.0,
    )
    conditions = [
        (
            "dls",
            float("inf"),
            5e-4,
            reference_settings,
            False,
            0.0,
            False,
        ),
        (
            "ranged_95ms",
            0.095,
            5e-4,
            reference_settings,
            False,
            0.0,
            False,
        ),
        (
            "ranged_tight_tolerance",
            float("inf"),
            1e-6,
            reference_settings,
            False,
            0.0,
            False,
        ),
        (
            "ranged_tight_pregrasp_y_tolerance",
            float("inf"),
            1e-6,
            reference_settings,
            False,
            0.0,
            True,
        ),
        (
            "ranged_measured_history_tight",
            float("inf"),
            1e-6,
            reference_settings,
            True,
            0.0,
            False,
        ),
        (
            "ranged_tight_tracking_feedback",
            float("inf"),
            1e-6,
            reference_settings,
            False,
            0.5,
            False,
        ),
        (
            "ranged_no_manipulability",
            0.095,
            5e-4,
            no_manipulability,
            False,
            0.0,
            False,
        ),
        (
            "ranged_no_auxiliary",
            0.095,
            5e-4,
            no_auxiliary,
            False,
            0.0,
            False,
        ),
    ]
    if not args.skip_unlimited:
        conditions.append((
            "ranged_unlimited",
            float("inf"),
            5e-4,
            reference_settings,
            False,
            0.0,
            False,
        ))
    if args.only:
        requested = set(args.only)
        conditions = [
            condition
            for condition in conditions
            if condition[0] in requested
        ]
        missing = requested - {condition[0] for condition in conditions}
        if missing:
            raise ValueError(
                "Unknown --only condition(s): " + ", ".join(sorted(missing))
            )

    results = []
    for (
        label,
        max_time_s,
        gradient_tolerance,
        objective_settings,
        use_measured_history,
        tracking_feedback_gain,
        pregrasp_y_tolerance,
    ) in conditions:
        mode = "dls" if label == "dls" else "ranged"
        print(f"Running {label} ({len(targets)} control ticks)...", flush=True)
        result = _run(
            mode,
            targets,
            max_time_s=max_time_s,
            max_iterations=args.max_iterations,
            gradient_tolerance=gradient_tolerance,
            objective_settings=objective_settings,
            gripper_closed_sequence=gripper_closed_sequence,
            use_measured_history=use_measured_history,
            tracking_feedback_gain=tracking_feedback_gain,
            pregrasp_y_tolerance=pregrasp_y_tolerance,
        )
        result["condition"] = label
        results.append(result)

    payload = {
        "experiment": (
            "paired_no_tolerance_block_preset"
            if args.preset_block
            else "paired_no_tolerance_free_space"
        ),
        "controller_hz": 1.0 / TELEOP_DT,
        "physics_hz": 1000.0,
        "ticks_per_segment": args.ticks_per_segment,
        "segments": None if args.preset_block else 3,
        "results": results,
    }
    output_dir = PROJECT_ROOT / "analysis_results" / "controller_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        "no_tolerance_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    output_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
