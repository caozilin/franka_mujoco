"""Compare strict and 30-degree tolerance rollouts on registered tasks.

Each seed replays the same registered preset trajectory through the maintained
benchmark backend twice: strict orientation and dataset-oracle release.  The
release mask comes from the task annotation and every nonzero bound is replaced
by a symmetric 30 degree limit.  Both runs use the legacy single-step SQP
objective with only the tolerance-release loss disabled.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.metrics import standard_kinematic_metrics
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.control.ipopt import IpoptSettings
from tasktol.tolerance.context import (
    declared_stage_rotation_masks,
    long_task_subtask_stage_rotation_masks,
)
from tasktol.data.task_sets import (
    GEOMETRIC_BASIS_SUBCATEGORY,
    training_tasks,
    training_tasks_for_subcategory,
)
from tasktol.policies.base import PolicyStep
from tasktol.simulation.robot import ee_pose
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.phases import ManipulationPhase, scripted_manipulation_phase
from tasktol.tolerance.oracle import (
    TOLERANCE_MODE_DATASET_ORACLE,
    TOLERANCE_MODE_OFF,
)
from tasktol.tolerance.runtime import preset_stage_lookahead
from tasktol.tolerance.frame import TOLERANCE_FRAME_MODE_STAGE_ENDPOINT


DOMAINS = ("optimized_10hz", "filtered_100hz", "actual_1khz")
CONDITIONS = ("strict", "release_30deg")
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _objective_settings(
    profile: str,
    motion_weight: float,
    secondary_weight: float,
    sigma_min_length_scale_m: float,
    ema_release_loss_weight: float = 0.0,
) -> ObjectiveSettings:
    if profile == "legacy":
        return replace(
            ObjectiveSettings.reference_defaults(),
            release_loss_weight=0.0,
            release_loss_offset=0.0,
            release_loss_gain=0.0,
            ema_release_loss_weight=ema_release_loss_weight,
        )
    if profile == "delta_q_sigma_min":
        return ObjectiveSettings.delta_q_squared_sigma_min_legacy(
            motion_weight=motion_weight,
            sigma_min_weight=secondary_weight,
            length_scale_m=sigma_min_length_scale_m,
            ema_release_loss_weight=ema_release_loss_weight,
        )
    if profile == "delta_q_conditioning":
        if secondary_weight != 0.0:
            raise ValueError(
                "The conditioning (w_c) objective is suspended and cannot be enabled",
            )
        return ObjectiveSettings.delta_q_squared_conditioning_safeguard(
            motion_weight=motion_weight,
            conditioning_weight=0.0,
            ema_release_loss_weight=ema_release_loss_weight,
        )
    raise ValueError(f"Unknown objective profile: {profile!r}")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    if np.count_nonzero(valid) < 2:
        return None
    a = _rankdata(left[valid])
    b = _rankdata(right[valid])
    if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _rms_derivatives(trace: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(trace, dtype=float).reshape(-1, 3)
    acceleration = values[np.isfinite(values[:, 1]), 1]
    jerk = values[np.isfinite(values[:, 2]), 2]
    return {
        "samples": int(len(values)),
        "acceleration_samples": int(len(acceleration)),
        "jerk_samples": int(len(jerk)),
        "joint_acceleration_rms_rad_s2": (
            float(np.sqrt(np.mean(acceleration ** 2)))
            if len(acceleration) else 0.0
        ),
        "joint_jerk_rms_rad_s3": (
            float(np.sqrt(np.mean(jerk ** 2))) if len(jerk) else 0.0
        ),
    }


def _phase_boundaries(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    boundaries = []
    for index in range(1, len(frames)):
        previous = str(frames[index - 1]["phase"])
        current = str(frames[index]["phase"])
        if (previous, current) in {
            ("pregrasp", "grasp"),
            ("grasp", "postgrasp"),
        }:
            boundaries.append({
                "transition": f"{previous}->{current}",
                "interval_index": index,
            })
    return boundaries


def _release_statistics(
    frames: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Summarize stage-relative release without signed cancellation."""
    result = {}
    for phase in ("pregrasp", "postgrasp"):
        values = np.asarray([
            frame["tolerance"].get(
                "optimizer_release_error_rad", (0.0, 0.0, 0.0),
            )
            for frame in frames if frame["phase"] == phase
        ], dtype=float).reshape(-1, 3)
        degrees = np.degrees(values)
        absolute = np.abs(degrees)
        negative = np.maximum(-degrees, 0.0)
        positive = np.maximum(degrees, 0.0)
        cumulative_directional = np.column_stack((
            np.sum(negative, axis=0) if len(values) else np.zeros(3),
            np.sum(positive, axis=0) if len(values) else np.zeros(3),
        )).reshape(6)
        peak_directional = np.column_stack((
            np.max(negative, axis=0) if len(values) else np.zeros(3),
            np.max(positive, axis=0) if len(values) else np.zeros(3),
        )).reshape(6)
        result[phase] = {
            "samples": int(len(values)),
            "cumulative_absolute_deg_xyz": (
                np.sum(absolute, axis=0).tolist()
                if len(values) else [0.0, 0.0, 0.0]
            ),
            "mean_absolute_deg_xyz": (
                np.mean(absolute, axis=0).tolist()
                if len(values) else [0.0, 0.0, 0.0]
            ),
            "peak_absolute_deg_xyz": (
                np.max(absolute, axis=0).tolist()
                if len(values) else [0.0, 0.0, 0.0]
            ),
            "final_signed_deg_xyz": (
                degrees[-1].tolist() if len(values) else [0.0, 0.0, 0.0]
            ),
            "final_absolute_deg_xyz": (
                absolute[-1].tolist() if len(values) else [0.0, 0.0, 0.0]
            ),
            "direction_order": ["Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+"],
            "cumulative_directional_deg": cumulative_directional.tolist(),
            "peak_directional_deg": peak_directional.tolist(),
        }
    return result


def _subtask_release_statistics(
    frames: list[dict[str, Any]], runtime_task: str,
) -> list[dict[str, Any]]:
    """Keep semantic PRE/POST runs separate, including unvisited subtasks."""
    descriptors = long_task_subtask_stage_rotation_masks(runtime_task)
    count = max(len(descriptors), 1 + max(
        (int(frame.get("subtask_index", 0)) for frame in frames), default=-1,
    ))
    result = []
    for index in range(count):
        selected = [frame for frame in frames if int(frame.get("subtask_index", 0)) == index]
        phases = {frame["phase"] for frame in selected}
        result.append({
            "subtask_index": index,
            "label": descriptors[index][0] if index < len(descriptors) else f"Subtask {index + 1}",
            "declared_stage_rotation_masks": (
                [list(mask) for mask in descriptors[index][1]]
                if index < len(descriptors) else None
            ),
            "observed": bool(selected),
            "observed_stages": {phase: phase in phases for phase in ("pregrasp", "postgrasp")},
            "completed_stages": {
                "pregrasp": "pregrasp" in phases and bool(phases & {"grasp", "postgrasp", "release"}),
                "postgrasp": "postgrasp" in phases and "release" in phases,
            },
            "release_statistics": _release_statistics(selected) if selected else None,
            "observed_release_axes": {
                phase: [any(
                    frame.get("tolerance", {}).get("ranged_axes", [False] * 3)[axis]
                    for frame in selected if frame["phase"] == phase
                ) for axis in range(3)]
                for phase in ("pregrasp", "postgrasp")
            },
        })
    return result


def _objective_influence_diagnostics(
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize safeguard occupancy and the objective contributions."""
    terms = ("delta_q_squared", "conditioning")

    def summarize(selected: list[dict[str, Any]]) -> dict[str, Any]:
        if not selected:
            return {"samples": 0}
        regions = np.asarray([
            frame["optimizer"]["conditioning"]["region"]
            for frame in selected
        ], dtype=object)
        activations = np.asarray([
            frame["optimizer"]["conditioning"]["activation"]
            for frame in selected
        ], dtype=float)

        def contribution(field: str) -> dict[str, Any]:
            matrix = np.asarray([
                [frame["optimizer"][field].get(term, 0.0) for term in terms]
                for frame in selected
            ], dtype=float)
            row_totals = np.sum(matrix, axis=1)
            frame_shares = np.divide(
                matrix,
                row_totals[:, None],
                out=np.zeros_like(matrix),
                where=row_totals[:, None] > 1.0e-15,
            )
            aggregate_total = float(np.sum(matrix))
            return {
                "mean_norm": {
                    term: float(np.mean(matrix[:, index]))
                    for index, term in enumerate(terms)
                },
                "aggregate_norm_share": {
                    term: (
                        float(np.sum(matrix[:, index]) / aggregate_total)
                        if aggregate_total > 1.0e-15 else 0.0
                    )
                    for index, term in enumerate(terms)
                },
                "mean_per_frame_norm_share": {
                    term: float(np.mean(frame_shares[:, index]))
                    for index, term in enumerate(terms)
                },
                "nonzero_frame_fraction": {
                    term: float(np.mean(matrix[:, index] > 1.0e-15))
                    for index, term in enumerate(terms)
                },
            }

        costs = np.asarray([
            [frame["optimizer"]["task_costs"].get(term, 0.0) for term in terms]
            for frame in selected
        ], dtype=float)
        cost_total = float(np.sum(costs))
        return {
            "samples": len(selected),
            "region_fraction": {
                region: float(np.mean(regions == region))
                for region in ("healthy", "transition", "critical")
            },
            "mean_activation": float(np.mean(activations)),
            "active_fraction": float(np.mean(activations > 0.0)),
            "cost": {
                "mean": {
                    term: float(np.mean(costs[:, index]))
                    for index, term in enumerate(terms)
                },
                "aggregate_share": {
                    term: (
                        float(np.sum(costs[:, index]) / cost_total)
                        if cost_total > 1.0e-15 else 0.0
                    )
                    for index, term in enumerate(terms)
                },
            },
            "gradient": contribution("objective_gradient_norms"),
            "hard_constraint_tangent_gradient": contribution(
                "objective_tangent_gradient_norms",
            ),
            "mean_gradient_cancellation_ratio": float(np.mean([
                frame["optimizer"]["objective_gradient_cancellation_ratio"]
                for frame in selected
            ])),
            "mean_tangent_gradient_cancellation_ratio": float(np.mean([
                frame["optimizer"][
                    "objective_tangent_gradient_cancellation_ratio"
                ]
                for frame in selected
            ])),
        }

    return {
        "overall": summarize(frames),
        "by_phase": {
            phase: summarize([frame for frame in frames if frame["phase"] == phase])
            for phase in ("pregrasp", "grasp", "postgrasp", "release")
        },
    }


def _jacobian_diagnostics(
    environment: MuJoCoVLABenchmarkEnvironment,
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    assert environment.model is not None and environment.data is not None
    model = environment.model
    handles = environment.handles
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = environment.data.qpos
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    yoshikawa_raw = []
    yoshikawa_clipped = []
    sigma_min_full = []
    sigma_min_strict = []
    for frame in frames:
        q = np.asarray(frame["optimizer"]["joint_target_rad"], dtype=float)
        scratch.qpos[handles.qpos_ids] = q
        mujoco.mj_forward(model, scratch)
        mujoco.mj_jacSite(
            model, scratch, jac_pos, jac_rot, handles.ee_site_id,
        )
        base = np.vstack((
            jac_pos[:, handles.dof_ids],
            jac_rot[:, handles.dof_ids],
        ))
        determinant = float(np.linalg.det(base @ base.T))
        raw = math.sqrt(max(0.0, determinant))
        yoshikawa_raw.append(raw)
        yoshikawa_clipped.append(min(raw, 1.0))
        sigma_min_full.append(float(np.linalg.svd(base, compute_uv=False)[-1]))

        tolerance = frame["tolerance"]
        released = np.asarray(
            tolerance.get("ranged_axes", (False, False, False)), dtype=bool,
        )
        tolerance_frame = np.asarray(
            tolerance.get("tolerance_frame_rotation_matrix", np.eye(3)),
            dtype=float,
        )
        angular = tolerance_frame.T @ jac_rot[:, handles.dof_ids]
        conditioned = np.vstack((
            jac_pos[:, handles.dof_ids], angular[~released],
        ))
        sigma_min_strict.append(float(
            np.linalg.svd(conditioned, compute_uv=False)[-1]
        ))

    y_raw = np.asarray(yoshikawa_raw)
    y_clip = np.asarray(yoshikawa_clipped)
    sigma_full = np.asarray(sigma_min_full)
    sigma_strict = np.asarray(sigma_min_strict)
    return {
        "samples": len(frames),
        "frame_values": {
            "yoshikawa_raw": y_raw.tolist(),
            "yoshikawa_clipped": y_clip.tolist(),
            "sigma_min_full": sigma_full.tolist(),
            "sigma_min_task_conditioned": sigma_strict.tolist(),
        },
        "mean_yoshikawa": float(np.mean(y_clip)) if len(y_clip) else 0.0,
        "mean_sigma_min_full": float(np.mean(sigma_full)) if len(sigma_full) else 0.0,
        "minimum_sigma_min_full": float(np.min(sigma_full)) if len(sigma_full) else 0.0,
        "mean_sigma_min_task_conditioned": (
            float(np.mean(sigma_strict)) if len(sigma_strict) else 0.0
        ),
        "minimum_sigma_min_task_conditioned": (
            float(np.min(sigma_strict)) if len(sigma_strict) else 0.0
        ),
        "clip_hit_rate": float(np.mean(y_raw > 1.0)) if len(y_raw) else 0.0,
        "frame_spearman_yoshikawa_sigma_min_full": _spearman(y_clip, sigma_full),
        "frame_spearman_yoshikawa_sigma_min_task_conditioned": _spearman(
            y_clip, sigma_strict,
        ),
    }


def _run_condition(
    scene_id: str,
    runtime_scene: str,
    task_id: str,
    runtime_task: str,
    instruction: str,
    seed: int,
    condition: str,
    output_dir: Path,
    *,
    robot_uid: str = "panda",
    oracle_stage_tolerance_limits_rad: tuple[float, float] | None = None,
    oracle_stage_tolerance_bounds_rad: tuple[
        tuple[float, float, float, float, float, float],
        tuple[float, float, float, float, float, float],
    ] | None = None,
    custom_layout_path: str | Path | None = None,
    objective_settings_override: ObjectiveSettings | None = None,
    workspace_boundary_factor: float | None = None,
    objective_profile: str = "legacy",
    objective_motion_weight: float = 1.0,
    objective_sigma_min_weight: float = 1.0,
    objective_sigma_min_length_scale_m: float = 1.0,
    objective_ema_release_loss_weight: float = 0.0,
    environment_randomization: bool = False,
    preset_speed_scale: float = 1.0,
    record_media: bool = False,
    media_width: int = 64,
    media_height: int = 48,
    tolerance_frame_mode: str = TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    record_robot_table_clearance: bool = False,
    robot_table_clearance_failure_m: float = 0.0,
    ipopt_settings: IpoptSettings | None = None,
    preset_horizon: int = 1,
    block_warm_start: bool = True,
    zero_pre_rx: bool = False,
    oracle_release_subtask_index: int | None = None,
    trajectory_observer: Callable[[list[dict[str, Any]]], None] | None = None,
    policy_step_transform: Callable[[MuJoCoVLABenchmarkEnvironment, PolicyStep], PolicyStep] | None = None,
    tolerance_mode_override: str | None = None,
    maximum_release_coordinate_step_rad: float | None = None,
    so3_preprocessor=None,
) -> dict[str, Any]:
    tolerance = condition != "strict"
    objective_settings = (
        objective_settings_override
        if objective_settings_override is not None
        else _objective_settings(
            objective_profile,
            objective_motion_weight,
            objective_sigma_min_weight,
            objective_sigma_min_length_scale_m,
            objective_ema_release_loss_weight,
        )
    )
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=output_dir,
        robot_uid=robot_uid,
        width=media_width,
        height=media_height,
        tolerance_mode=tolerance_mode_override or (
            TOLERANCE_MODE_DATASET_ORACLE if tolerance else TOLERANCE_MODE_OFF
        ),
        tolerance_frame_mode=tolerance_frame_mode,
        maximum_release_coordinate_step_rad=maximum_release_coordinate_step_rad,
        so3_preprocessor=so3_preprocessor,
        dataset_task_id=task_id,
        custom_layout_path=(
            None if custom_layout_path is None else Path(custom_layout_path)
        ),
        environment_randomization=environment_randomization,
        terminate_on_evaluation=False,
        record_media=record_media,
        write_rollout=record_media,
        record_robot_table_clearance=record_robot_table_clearance,
        robot_table_clearance_failure_m=robot_table_clearance_failure_m,
        objective_settings=objective_settings,
        ipopt_settings=ipopt_settings or IpoptSettings(),
        preset_horizon=preset_horizon,
        block_warm_start=block_warm_start,
        oracle_pre_rx_limit_rad=0.0 if zero_pre_rx else None,
        oracle_release_subtask_index=oracle_release_subtask_index,
        workspace_boundary_mode=(
            "pre_boundary" if workspace_boundary_factor is not None else None
        ),
        workspace_boundary_distance_min=(
            workspace_boundary_factor
            if workspace_boundary_factor is not None else 1.0
        ),
        workspace_boundary_distance_max=(
            workspace_boundary_factor
            if workspace_boundary_factor is not None else 1.0
        ),
        oracle_tolerance_limit_rad=(
            math.radians(30.0)
            if tolerance
            and oracle_stage_tolerance_limits_rad is None
            and oracle_stage_tolerance_bounds_rad is None
            else None
        ),
        oracle_stage_tolerance_limits_rad=(
            oracle_stage_tolerance_limits_rad if tolerance else None
        ),
        oracle_stage_tolerance_bounds_rad=(
            oracle_stage_tolerance_bounds_rad if tolerance else None
        ),
    ))
    case = BenchmarkCase(
        scene=runtime_scene,
        task=runtime_task,
        seed=seed,
        instruction=instruction,
        maximum_steps=1,
        replan_steps=1,
    )
    try:
        environment.reset(case)
        assert environment.model is not None and environment.data is not None
        position, rotation = ee_pose(environment.data, environment.handles)
        executor = PresetTaskExecutor(environment.model, environment.handles)
        executor.start(
            runtime_task, runtime_scene, environment.data, position, rotation,
            episode_seed=seed,
        )
        planning_stats = dict(executor.last_planning_stats)
        scripted_phase = ManipulationPhase.PREGRASP
        terminated = False
        while executor.active and not terminated:
            environment.refresh_dataset_oracle_segment(
                executor.frames,
                subtask_index=executor.subtask_index,
            )
            while executor.active and not executor.needs_subtask_plan:
                action = executor.rate_scaled_trajectory_action(
                    preset_speed_scale,
                )
                if action is None:
                    break
                scripted_phase = scripted_manipulation_phase(
                    action.phase,
                    action.gripper_closed,
                    scripted_phase,
                    has_future_grasp=any(
                        future.gripper_closed
                        for future in executor.actions[executor.index:]
                    ),
                )
                policy_step = PolicyStep(
                    action.value,
                    phase_override=scripted_phase.key,
                )
                if policy_step_transform is not None:
                    policy_step = policy_step_transform(environment, policy_step)
                _, terminated = environment.step(policy_step, future_actions=preset_stage_lookahead(
                    executor, preset_speed_scale, scripted_phase, preset_horizon,
                ))
                if terminated:
                    break
            if terminated:
                break
            if executor.needs_subtask_plan:
                executor.plan_next_subtask(
                    environment.data,
                    environment.target.position,
                    environment.target.rotation,
                )
            elif not executor.active:
                break
        result = environment.result()
        frames = environment._frames
        if trajectory_observer is not None:
            trajectory_observer(frames)
        boundaries = _phase_boundaries(frames)
        boundary_metrics = []
        for boundary in boundaries:
            boundary_metrics.append({
                **boundary,
                "radius_control_intervals": 3,
                "domains": environment.metrics.boundary_extrema(
                    int(boundary["interval_index"]),
                    radius_control_intervals=3,
                ),
            })
        derivative_metrics = {
            domain: _rms_derivatives(environment.metrics.derivative_trace(domain))
            for domain in DOMAINS
        }
        nominal_action_ema = {}
        for phase in ("pregrasp", "postgrasp"):
            values = np.asarray([
                frame["tolerance"].get("nominal_action_ema", (0.0, 0.0, 0.0))
                for frame in frames if frame["phase"] == phase
            ], dtype=float)
            nominal_action_ema[phase] = {
                "samples": int(len(values)),
                "mean_xyz": (
                    np.mean(values, axis=0).tolist()
                    if len(values) else [0.0, 0.0, 0.0]
                ),
                "max_xyz": (
                    np.max(values, axis=0).tolist()
                    if len(values) else [0.0, 0.0, 0.0]
                ),
            }
        ema_release_cost = float(np.sum([
            sum(
                value for name, value in frame["optimizer"]["task_costs"].items()
                if name.endswith("_ema_release")
            )
            for frame in frames
        ]))
        optimizer_statuses = [
            str(frame["optimizer"]["status"]) for frame in frames
        ]
        return {
            "condition": condition,
            "preset_horizon": preset_horizon,
            "block_execution_mode": "execute_all_knots",
            "optimizer_calls": sum(frame["optimizer"]["solver_called"] for frame in frames),
            "block_optimizations": sum(frame["optimizer"]["solver_called"] and frame["optimizer"]["controller_mode"] == "ipopt_block" for frame in frames),
            "block_cached_execution_frames": sum(not frame["optimizer"]["solver_called"] for frame in frames),
            "block_warm_start_enabled": block_warm_start,
            "block_warm_start_used_frames": sum(
                frame["optimizer"]["block_warm_start_used"] for frame in frames
            ),
            "block_seed_source_counts": {
                source: sum(frame["optimizer"]["block_seed_source"] == source for frame in frames)
                for source in sorted({frame["optimizer"]["block_seed_source"] for frame in frames}
                                     - {None})
            },
            "optimizer_elapsed_ms": {
                "mean": float(np.mean([frame["optimizer"]["elapsed_ms"] for frame in frames if frame["optimizer"]["solver_called"]])),
                "p95": float(np.percentile([frame["optimizer"]["elapsed_ms"] for frame in frames if frame["optimizer"]["solver_called"]], 95)),
                "max": float(max(frame["optimizer"]["elapsed_ms"] for frame in frames)),
            },
            "optimizer_controller_modes": {
                mode: sum(frame["optimizer"]["controller_mode"] == mode for frame in frames)
                for mode in sorted({frame["optimizer"]["controller_mode"] for frame in frames})
            },
            "frames": len(frames),
            "executor_finished": bool(not executor.active and not executor.needs_subtask_plan),
            "preset_planning_stats": planning_stats,
            "task_success": bool(result.success),
            "termination_reason": result.termination_reason,
            "task_evaluation": environment.evaluator.result(True, environment._timed_out),
            "declared_stage_rotation_masks": declared_stage_rotation_masks(
                environment.model, runtime_scene, runtime_task,
            ),
            "optimizer_rejected_frames": sum(
                not frame["optimizer"]["publishable"] for frame in frames
            ),
            "optimizer_status_counts": {
                status: optimizer_statuses.count(status)
                for status in sorted(set(optimizer_statuses))
            },
            "standard_metrics": standard_kinematic_metrics(environment.metrics.summary.optimized_10hz),
            "trajectory_metric_domains": environment.metrics.summary.as_dict(),
            "derivative_rms": derivative_metrics,
            "phase_boundaries": boundary_metrics,
            "release_statistics": _release_statistics(frames),
            "subtask_release_statistics": _subtask_release_statistics(frames, runtime_task),
            "stage_tolerance_bounds_deg": {
                phase.key: np.degrees(
                    environment._task_tolerance_ground_truth_record(phase)["rotation_tolerance_rad"]
                ).tolist()
                for phase in environment._ground_truth_tolerance_bounds
            },
            "nominal_action_ema": nominal_action_ema,
            "ema_release_cost_sum": ema_release_cost,
            "objective_ema_release_loss_weight": float(
                objective_settings.ema_release_loss_weight
            ),
            "objective_influence": _objective_influence_diagnostics(frames),
            "jacobian": _jacobian_diagnostics(environment, frames),
            "workspace_boundary": environment._domain_randomization.get(
                "reachability_guided_layout"
            ),
            "domain_randomization": environment._domain_randomization,
            "robot_table_clearance": (
                environment.robot_table_clearance.summary()
                if environment.robot_table_clearance is not None else None
            ),
        }
    finally:
        environment.close()


def _run_episode(
    task_index: int,
    seed: int,
    output_root: str,
    workspace_boundary_factor: float | None,
    objective_profile: str,
    objective_motion_weight: float,
    objective_sigma_min_weight: float,
    objective_sigma_min_length_scale_m: float,
    release_only: bool,
    robot_uid: str,
    all_training_tasks: bool = False,
    environment_randomization: bool = False,
    objective_ema_release_loss_weight: float = 0.0,
    preset_speed_scale: float = 1.0,
) -> dict[str, Any]:
    os.environ.update(_THREAD_ENV)
    tasks = (
        training_tasks()
        if all_training_tasks
        else training_tasks_for_subcategory(GEOMETRIC_BASIS_SUBCATEGORY)
    )
    scene, task = tasks[task_index]
    root = Path(output_root) / task.task_id / f"seed_{seed:02d}"
    conditions = {}
    condition_names = ("release_30deg",) if release_only else CONDITIONS
    for condition in condition_names:
        conditions[condition] = _run_condition(
            scene.scene_id,
            scene.runtime_scene,
            task.task_id,
            task.runtime_task,
            task.instructions[0],
            seed,
            condition,
            root / condition,
            robot_uid=robot_uid,
            workspace_boundary_factor=workspace_boundary_factor,
            objective_profile=objective_profile,
            objective_motion_weight=objective_motion_weight,
            objective_sigma_min_weight=objective_sigma_min_weight,
            objective_sigma_min_length_scale_m=(
                objective_sigma_min_length_scale_m
            ),
            objective_ema_release_loss_weight=(
                objective_ema_release_loss_weight
            ),
            environment_randomization=environment_randomization,
            preset_speed_scale=preset_speed_scale,
        )
    episode = {
        "dataset_scene_id": scene.scene_id,
        "runtime_scene": scene.runtime_scene,
        "dataset_task_id": task.task_id,
        "runtime_task": task.runtime_task,
        "robot_uid": robot_uid,
        "seed": seed,
        "conditions": conditions,
    }
    _write_json(root / "result.json", episode)
    return episode


def _sign(value: float, epsilon: float = 1e-12) -> int:
    return int(value > epsilon) - int(value < -epsilon)


def _median(values: list[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.median(valid)) if valid else None


def _minimum_sigma_min_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    strict = np.asarray([
        episode["conditions"]["strict"]["jacobian"]["minimum_sigma_min_full"]
        for episode in episodes
    ], dtype=float)
    released = np.asarray([
        episode["conditions"]["release_30deg"]["jacobian"][
            "minimum_sigma_min_full"
        ]
        for episode in episodes
    ], dtype=float)
    paired_change_percent = 100.0 * (released - strict) / np.maximum(
        np.abs(strict), 1.0e-12,
    )
    return {
        "strict_mean": float(np.mean(strict)) if len(strict) else 0.0,
        "release_30deg_mean": float(np.mean(released)) if len(released) else 0.0,
        "mean_seed_paired_change_percent": (
            float(np.mean(paired_change_percent))
            if len(paired_change_percent) else 0.0
        ),
        "median_seed_paired_change_percent": (
            float(np.median(paired_change_percent))
            if len(paired_change_percent) else 0.0
        ),
        "improved_seed_count": int(np.count_nonzero(released > strict)),
        "seeds": len(strict),
    }


def _boundary_peak(condition: dict[str, Any], transition: str, domain: str, key: str) -> float | None:
    matches = [
        item["domains"][domain][key]
        for item in condition["phase_boundaries"]
        if item["transition"] == transition
    ]
    return max(matches) if matches else None


def _aggregate_boundaries(
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    condition_names = tuple(episodes[0]["conditions"]) if episodes else CONDITIONS
    result: dict[str, Any] = {}
    for transition in ("pregrasp->grasp", "grasp->postgrasp"):
        result[transition] = {}
        for domain in DOMAINS:
            result[transition][domain] = {}
            for key in (
                "max_joint_acceleration_norm_rad_s2",
                "max_joint_jerk_norm_rad_s3",
            ):
                condition_values: dict[str, list[float]] = {}
                for condition_name in condition_names:
                    values = []
                    for episode in episodes:
                        value = _boundary_peak(
                            episode["conditions"][condition_name],
                            transition,
                            domain,
                            key,
                        )
                        if value is not None:
                            values.append(value)
                    condition_values[condition_name] = values
                result[transition][domain][key] = {
                    f"{condition_name}_mean": (
                        float(np.mean(values)) if values else None
                    )
                    for condition_name, values in condition_values.items()
                }
    return result


def _condition_metric(condition: dict[str, Any], metric: str) -> float:
    if metric in {
        "mean_joint_movement_rad",
        "mean_joint_acceleration_rad_s2",
        "mean_joint_jerk_rad_s3",
    }:
        return float(condition["trajectory_metric_domains"]["optimized_10hz"][metric])
    return float(condition["jacobian"][metric])


def _kinematic_metric_comparison(
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate absolute values and paired improvements per task."""
    directions = {
        "mean_joint_movement_rad": "lower_is_better",
        "mean_joint_acceleration_rad_s2": "lower_is_better",
        "mean_joint_jerk_rad_s3": "lower_is_better",
        "mean_yoshikawa": "higher_is_better",
        "mean_sigma_min_full": "higher_is_better",
        "minimum_sigma_min_full": "higher_is_better",
        "mean_sigma_min_task_conditioned": "higher_is_better",
        "minimum_sigma_min_task_conditioned": "higher_is_better",
    }
    result: dict[str, Any] = {}
    for metric, direction in directions.items():
        strict = np.asarray([
            _condition_metric(episode["conditions"]["strict"], metric)
            for episode in episodes
        ], dtype=float)
        release = np.asarray([
            _condition_metric(episode["conditions"]["release_30deg"], metric)
            for episode in episodes
        ], dtype=float)
        sign = -1.0 if direction == "lower_is_better" else 1.0
        paired_improvement = sign * (release - strict)
        paired_percent = 100.0 * paired_improvement / np.maximum(
            np.abs(strict), 1.0e-12,
        )
        strict_mean = float(np.mean(strict))
        release_mean = float(np.mean(release))
        result[metric] = {
            "direction": direction,
            "strict_mean": strict_mean,
            "release_30deg_mean": release_mean,
            "absolute_change_release_minus_strict": release_mean - strict_mean,
            "improvement_percent_from_means": (
                100.0 * sign * (release_mean - strict_mean)
                / max(abs(strict_mean), 1.0e-12)
            ),
            "mean_seed_paired_improvement_percent": float(np.mean(paired_percent)),
            "median_seed_paired_improvement_percent": float(np.median(paired_percent)),
            "improved_seed_count": int(np.count_nonzero(paired_improvement > 0.0)),
            "unchanged_seed_count": int(np.count_nonzero(np.abs(paired_improvement) <= 1.0e-12)),
            "seeds": len(episodes),
        }
    return result


def _aggregate(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    task_ids = sorted({episode["dataset_task_id"] for episode in episodes})
    for task_id in task_ids:
        selected = [e for e in episodes if e["dataset_task_id"] == task_id]
        if selected and "strict" not in selected[0]["conditions"]:
            rows.append({
                "dataset_task_id": task_id,
                "seeds": len(selected),
                "release_task_success_rate": float(np.mean([
                    e["conditions"]["release_30deg"]["task_success"]
                    for e in selected
                ])),
                "minimum_sigma_min_full_mean": float(np.mean([
                    e["conditions"]["release_30deg"]["jacobian"][
                        "minimum_sigma_min_full"
                    ]
                    for e in selected
                ])),
                "boundary": _aggregate_boundaries(selected),
            })
            continue
        pairs = []
        for episode in selected:
            strict = episode["conditions"]["strict"]
            release = episode["conditions"]["release_30deg"]
            sa = strict["derivative_rms"]["optimized_10hz"]["joint_acceleration_rms_rad_s2"]
            sj = strict["derivative_rms"]["optimized_10hz"]["joint_jerk_rms_rad_s3"]
            ra = release["derivative_rms"]["optimized_10hz"]["joint_acceleration_rms_rad_s2"]
            rj = release["derivative_rms"]["optimized_10hz"]["joint_jerk_rms_rad_s3"]
            da, dj = ra - sa, rj - sj
            rank_rho = None if _sign(da) == 0 or _sign(dj) == 0 else float(_sign(da) * _sign(dj))
            pairs.append({
                "seed": episode["seed"],
                "delta_acceleration_rms": da,
                "delta_jerk_rms": dj,
                "seed_rank_spearman": rank_rho,
                "direction_agrees": _sign(da) == _sign(dj),
                "argmin_agrees": _sign(da) == _sign(dj),
                "a_down_j_up": da < 0.0 and dj > 0.0,
            })
        delta_a = np.asarray([pair["delta_acceleration_rms"] for pair in pairs])
        delta_j = np.asarray([pair["delta_jerk_rms"] for pair in pairs])
        method_rank = {}
        for metric in (
            "mean_yoshikawa",
            "mean_sigma_min_full",
            "mean_sigma_min_task_conditioned",
            "minimum_sigma_min_task_conditioned",
        ):
            method_rank[metric] = [
                _sign(
                    episode["conditions"]["release_30deg"]["jacobian"][metric]
                    - episode["conditions"]["strict"]["jacobian"][metric]
                )
                for episode in selected
            ]
        y_rank = method_rank["mean_yoshikawa"]
        sigma_rank = method_rank["mean_sigma_min_full"]
        conditioned_rank = method_rank["mean_sigma_min_task_conditioned"]
        rows.append({
            "dataset_task_id": task_id,
            "seeds": len(selected),
            "strict_task_success_rate": float(np.mean([
                e["conditions"]["strict"]["task_success"] for e in selected
            ])),
            "release_task_success_rate": float(np.mean([
                e["conditions"]["release_30deg"]["task_success"] for e in selected
            ])),
            "kinematic_metrics": _kinematic_metric_comparison(selected),
            "jerk": {
                "median_seed_rank_spearman_a_j": _median([
                    pair["seed_rank_spearman"] for pair in pairs
                ]),
                "spearman_seed_deltas_a_j": _spearman(delta_a, delta_j),
                "direction_agreement_rate": float(np.mean([
                    pair["direction_agrees"] for pair in pairs
                ])),
                "argmin_tolerance_agreement_rate": float(np.mean([
                    pair["argmin_agrees"] for pair in pairs
                ])),
                "a_down_j_up_count": sum(pair["a_down_j_up"] for pair in pairs),
                "paired_seed_details": pairs,
                "median_absolute_method_gap_by_domain": {
                    domain: {
                        metric: float(np.median([
                            abs(
                                e["conditions"]["release_30deg"]["derivative_rms"][domain][metric]
                                - e["conditions"]["strict"]["derivative_rms"][domain][metric]
                            ) / max(
                                abs(e["conditions"]["strict"]["derivative_rms"][domain][metric]),
                                1e-12,
                            )
                            for e in selected
                        ]))
                        for metric in (
                            "joint_acceleration_rms_rad_s2",
                            "joint_jerk_rms_rad_s3",
                        )
                    }
                    for domain in DOMAINS
                },
            },
            "jacobian": {
                "minimum_sigma_min_full": _minimum_sigma_min_summary(selected),
                "median_frame_spearman_yoshikawa_sigma_min_full": _median([
                    condition["jacobian"]["frame_spearman_yoshikawa_sigma_min_full"]
                    for e in selected for condition in e["conditions"].values()
                ]),
                "median_frame_spearman_yoshikawa_sigma_min_task_conditioned": _median([
                    condition["jacobian"]["frame_spearman_yoshikawa_sigma_min_task_conditioned"]
                    for e in selected for condition in e["conditions"].values()
                ]),
                "mean_clip_hit_rate": float(np.mean([
                    condition["jacobian"]["clip_hit_rate"]
                    for e in selected for condition in e["conditions"].values()
                ])),
                "method_ranking_agreement_yoshikawa_vs_sigma_min_full": float(np.mean([
                    left == right for left, right in zip(y_rank, sigma_rank, strict=True)
                ])),
                "method_ranking_agreement_yoshikawa_vs_sigma_min_task_conditioned": float(np.mean([
                    left == right for left, right in zip(y_rank, conditioned_rank, strict=True)
                ])),
            },
            "boundary": _aggregate_boundaries(selected),
        })
    return rows


def _svg_scatter(path: Path, points: list[tuple[float, float, str]], x_label: str, y_label: str) -> None:
    width, height, margin = 900, 620, 70
    xs = np.asarray([point[0] for point in points], dtype=float)
    ys = np.asarray([point[1] for point in points], dtype=float)
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xspan = max(xmax - xmin, 1e-12)
    yspan = max(ymax - ymin, 1e-12)
    colors = {"strict": "#2563eb", "release_30deg": "#dc2626"}
    circles = []
    for x, y, label in points:
        px = margin + (x - xmin) / xspan * (width - 2 * margin)
        py = height - margin - (y - ymin) / yspan * (height - 2 * margin)
        circles.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{colors[label]}" fill-opacity="0.42"/>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#111"/>
<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#111"/>
{''.join(circles)}
<text x="{width/2}" y="{height-15}" text-anchor="middle" font-family="sans-serif" font-size="16">{x_label}</text>
<text x="18" y="{height/2}" text-anchor="middle" transform="rotate(-90 18 {height/2})" font-family="sans-serif" font-size="16">{y_label}</text>
<circle cx="{width-220}" cy="28" r="5" fill="#2563eb"/><text x="{width-208}" y="33" font-family="sans-serif">strict</text>
<circle cx="{width-120}" cy="28" r="5" fill="#dc2626"/><text x="{width-108}" y="33" font-family="sans-serif">30° release</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def _write_plots(output_dir: Path, episodes: list[dict[str, Any]]) -> None:
    jerk_points = []
    jacobian_points = []
    for episode in episodes:
        for name, condition in episode["conditions"].items():
            derivative = condition["derivative_rms"]["optimized_10hz"]
            jerk_points.append((
                derivative["joint_acceleration_rms_rad_s2"],
                derivative["joint_jerk_rms_rad_s3"],
                name,
            ))
            frame = condition["jacobian"]["frame_values"]
            jacobian_points.extend(zip(
                frame["yoshikawa_clipped"],
                frame["sigma_min_full"],
                [name] * len(frame["yoshikawa_clipped"]),
            ))
    _svg_scatter(
        output_dir / "acceleration_rms_vs_jerk_rms.svg",
        jerk_points,
        "Acceleration RMS (rad/s²)",
        "Jerk RMS (rad/s³)",
    )
    _svg_scatter(
        output_dir / "yoshikawa_vs_sigma_min.svg",
        jacobian_points,
        "Yoshikawa manipulability",
        "Full-Jacobian σmin",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument(
        "--seed-start", type=int, default=0,
        help="First deterministic domain-randomization seed.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--robot", choices=ROBOT_CHOICES, default="panda",
        help="Robot model used by the shared benchmark backend.",
    )
    parser.add_argument(
        "--workspace-boundary-factor",
        type=float,
        default=None,
        help=(
            "Place each task's pregrasp object at this fixed signed workspace-"
            "boundary distance factor; omit to retain the ordinary layout."
        ),
    )
    parser.add_argument(
        "--objective-profile",
        choices=("legacy", "delta_q_sigma_min", "delta_q_conditioning"),
        default="legacy",
    )
    parser.add_argument("--objective-motion-weight", type=float, default=1.0)
    parser.add_argument("--objective-sigma-min-weight", type=float, default=0.0)
    parser.add_argument(
        "--objective-ema-release-loss-weight", type=float, default=0.0,
    )
    parser.add_argument(
        "--objective-sigma-min-length-scale-m", type=float, default=1.0,
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis_results/geometry_metric_diagnostics_30deg_20seed"),
    )
    parser.add_argument(
        "--release-only", action="store_true",
        help="Run only the 30 degree release condition; skip strict replay.",
    )
    parser.add_argument(
        "--all-training-tasks", action="store_true",
        help="Run every registered training task instead of only geometry tasks.",
    )
    parser.add_argument(
        "--randomize-environment", action="store_true",
        help="Enable the shared backend's seeded domain randomization.",
    )
    parser.add_argument(
        "--task-id", dest="task_ids", action="append", default=None,
        help="Restrict the run to this dataset task id; may be repeated.",
    )
    args = parser.parse_args()
    if args.seeds <= 0 or args.workers <= 0 or args.seed_start < 0:
        raise ValueError("--seeds and --workers must be positive")
    if (
        args.workspace_boundary_factor is not None
        and not 0.0 <= args.workspace_boundary_factor <= 2.0
    ):
        raise ValueError("--workspace-boundary-factor must be in [0, 2]")
    tasks = (
        training_tasks()
        if args.all_training_tasks
        else training_tasks_for_subcategory(GEOMETRIC_BASIS_SUBCATEGORY)
    )
    selected_indices = [
        index for index, (_, task) in enumerate(tasks)
        if args.task_ids is None or task.task_id in set(args.task_ids)
    ]
    if not selected_indices:
        raise ValueError("No requested --task-id matches the selected task set")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = [
        (index, seed)
        for index in selected_indices
        for seed in range(args.seed_start, args.seed_start + args.seeds)
    ]
    episodes: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _run_episode,
                index,
                seed,
                str(args.output_dir),
                args.workspace_boundary_factor,
                args.objective_profile,
                args.objective_motion_weight,
                args.objective_sigma_min_weight,
                args.objective_sigma_min_length_scale_m,
                args.release_only,
                args.robot,
                args.all_training_tasks,
                args.randomize_environment,
                args.objective_ema_release_loss_weight,
            ): (index, seed)
            for index, seed in work
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            index, seed = futures[future]
            task_id = tasks[index][1].task_id
            try:
                episode = future.result()
                episodes.append(episode)
                status = "/".join(
                    f"{name}:{int(value['task_success'])}"
                    for name, value in episode["conditions"].items()
                )
            except Exception as error:
                errors.append({
                    "dataset_task_id": task_id,
                    "seed": seed,
                    "error": f"{type(error).__name__}: {error}",
                })
                status = errors[-1]["error"]
            print(f"[{completed}/{len(work)}] {task_id} seed={seed} {status}", flush=True)
            payload = {
                "experiment": "training_task_strict_vs_30deg_randomized",
                "configuration": {
                    "tasks": len(selected_indices),
                    "robot_uid": args.robot,
                    "seeds_per_task": args.seeds,
                    "seed_start": args.seed_start,
                    "conditions": (
                        ["release_30deg"] if args.release_only
                        else list(CONDITIONS)
                    ),
                    "tolerance_limit_deg_on_annotated_mask": 30.0,
                    "tolerance_release_loss_weight": 0.0,
                    "environment_randomization": args.randomize_environment,
                    "objective_profile": args.objective_profile,
                    "objective": asdict(_objective_settings(
                        args.objective_profile,
                        args.objective_motion_weight,
                        args.objective_sigma_min_weight,
                        args.objective_sigma_min_length_scale_m,
                        args.objective_ema_release_loss_weight,
                    )),
                    "controller": "single-step constrained IPOPT",
                    "control_hz": 10.0,
                    "filtered_feedback_hz": 100.0,
                    "actual_feedback_hz": 1000.0,
                    "boundary_radius_control_intervals": 3,
                    "workspace_boundary_strategy": (
                        "pre_boundary"
                        if args.workspace_boundary_factor is not None else None
                    ),
                    "workspace_boundary_distance_factor": (
                        args.workspace_boundary_factor
                    ),
                    "statistical_unit": "seed",
                },
                "completed_episodes": len(episodes),
                "errors": errors,
                "episodes": sorted(episodes, key=lambda e: (e["dataset_task_id"], e["seed"])),
                "task_diagnostics": _aggregate(episodes),
            }
            _write_json(args.output_dir / "results.json", payload)
    ordered = sorted(episodes, key=lambda e: (e["dataset_task_id"], e["seed"]))
    _write_plots(args.output_dir, ordered)
    print(f"Saved: {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
