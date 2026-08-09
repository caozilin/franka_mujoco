"""Measure how much orientation freedom RangedIK uses over a tabletop workspace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..config import PROJECT_ROOT
from ..control.dls import TargetPose
from ..control.ranged_ik import RangedIK
from ..control.ranged_ik.objective import ObjectiveSettings
from ..control.ranged_ik.types import AxisTask, OptimizerSettings, TaskKind
from ..geometry import (
    canonical_rotation_vector,
    rotation_error_in_frame,
    rotation_vector,
)
from ..simulation.loader import load_scene_model
from ..simulation.robot import ee_pose, find_handles, set_home
from ..simulation.robots import ROBOT_CHOICES, get_robot_spec


_AXIS_NAMES = ("rx", "ry", "rz")
_PERCENTILES = (50.0, 90.0, 95.0, 99.0, 99.5, 99.9)


@dataclass(frozen=True)
class FreeRotationScanConfig:
    """Settings for a deterministic, position-only RangedIK workspace scan."""

    robot_uids: tuple[str, ...] = ROBOT_CHOICES
    scene: str = "Blocks"
    paths_per_robot: int = 6
    interior_points_per_path: int = 12
    seed: int = 20260723
    cartesian_step_m: float = 0.025
    position_tolerance_m: float = 0.015
    table_edge_inset_m: float = 0.055
    minimum_height_above_table_m: float = 0.065
    maximum_height_above_table_m: float = 0.400
    max_iterations: int = 24
    output_dir: Path = PROJECT_ROOT / "analysis_results" / "free_rotation"

    def __post_init__(self) -> None:
        unknown = set(self.robot_uids).difference(ROBOT_CHOICES)
        if unknown:
            raise ValueError(f"Unknown robots: {sorted(unknown)}")
        if self.paths_per_robot < 1 or self.interior_points_per_path < 0:
            raise ValueError("Path count must be positive and interior point count non-negative")
        if self.cartesian_step_m <= 0.0 or self.position_tolerance_m <= 0.0:
            raise ValueError("Cartesian step and position tolerance must be positive")
        if self.minimum_height_above_table_m <= 0.0:
            raise ValueError("Minimum tabletop clearance must be positive")
        if self.maximum_height_above_table_m <= self.minimum_height_above_table_m:
            raise ValueError("Maximum tabletop clearance must exceed the minimum")


@dataclass(frozen=True)
class _TabletopVolume:
    center_xy: np.ndarray
    half_xy: np.ndarray
    table_top_z: float
    z_min: float
    z_max: float

    def point(self, normalized_xyz: tuple[float, float, float]) -> np.ndarray:
        normalized = np.asarray(normalized_xyz, dtype=float)
        xy = self.center_xy + normalized[:2] * self.half_xy
        z = self.z_min + 0.5 * (normalized[2] + 1.0) * (self.z_max - self.z_min)
        return np.array((xy[0], xy[1], z), dtype=float)


def _tabletop_volume(
    model: mujoco.MjModel,
    edge_inset_m: float,
    minimum_height_m: float,
    maximum_height_m: float,
) -> _TabletopVolume:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    if body_id < 0:
        raise RuntimeError("Scene has no work_surface body")
    geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
    box_ids = [
        int(geom_id) for geom_id in geom_ids
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_BOX)
    ]
    if not box_ids:
        raise RuntimeError("work_surface has no box tabletop geom")
    tabletop_id = max(
        box_ids,
        key=lambda geom_id: float(model.geom_size[geom_id, 0] * model.geom_size[geom_id, 1]),
    )
    center = model.body_pos[body_id] + model.geom_pos[tabletop_id]
    half_xy = np.maximum(
        model.geom_size[tabletop_id, :2] - float(edge_inset_m),
        np.array((0.05, 0.05)),
    )
    table_top_z = float(center[2] + model.geom_size[tabletop_id, 2])
    return _TabletopVolume(
        center_xy=center[:2].copy(),
        half_xy=half_xy,
        table_top_z=table_top_z,
        z_min=table_top_z + minimum_height_m,
        z_max=table_top_z + maximum_height_m,
    )


def _extreme_points(volume: _TabletopVolume) -> list[tuple[str, np.ndarray]]:
    """Face and corner targets near the usable tabletop-volume boundary."""
    points: list[tuple[str, np.ndarray]] = [
        ("near", volume.point((-1.0, 0.0, -0.15))),
        ("far", volume.point((1.0, 0.0, -0.15))),
        ("right", volume.point((0.0, -1.0, -0.15))),
        ("left", volume.point((0.0, 1.0, -0.15))),
        ("low", volume.point((0.0, 0.0, -1.0))),
        ("high", volume.point((0.0, 0.0, 1.0))),
    ]
    for x_name, x in (("near", -1.0), ("far", 1.0)):
        for y_name, y in (("right", -1.0), ("left", 1.0)):
            points.append((f"{x_name}_{y_name}_low", volume.point((x, y, -0.75))))
            points.append((f"{x_name}_{y_name}_high", volume.point((x, y, 0.75))))
    return points


def _random_interior_points(
    volume: _TabletopVolume,
    rng: np.random.Generator,
    count: int,
) -> list[tuple[str, np.ndarray]]:
    # A clipped normal emphasizes the task-relevant centre while retaining
    # occasional targets near the table boundary.
    normalized = np.clip(rng.normal(0.0, 0.52, size=(count, 3)), -0.92, 0.92)
    normalized[:, 2] = np.clip(rng.normal(-0.18, 0.48, size=count), -0.92, 0.92)
    return [
        (f"interior_{index:03d}", volume.point(tuple(point)))
        for index, point in enumerate(normalized)
    ]


def build_scan_paths(
    volume: _TabletopVolume,
    paths_per_robot: int,
    interior_points_per_path: int,
    seed: int,
) -> list[list[tuple[str, np.ndarray]]]:
    """Build reproducible mixed interior/boundary paths.

    Most paths stay in the ordinary tabletop interior. Roughly one quarter
    also visit every explicit relative-extreme target. Alternating paths
    reverse their order to expose warm-start and path dependence.
    """
    anchor = ("anchor", volume.point((0.0, 0.0, -0.15)))
    extremes = _extreme_points(volume)
    paths: list[list[tuple[str, np.ndarray]]] = []
    extreme_path_count = max(1, int(math.ceil(paths_per_robot * 0.25)))
    for path_index in range(paths_per_robot):
        rng = np.random.default_rng(np.random.SeedSequence((seed, path_index)))
        interior = _random_interior_points(volume, rng, interior_points_per_path)
        waypoints = list(interior)
        if path_index < extreme_path_count:
            waypoints += [extremes[index] for index in rng.permutation(len(extremes))]
        if path_index % 2:
            waypoints.reverse()
        paths.append([anchor, *waypoints, anchor])
    return paths


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _percentile_summary(values_rad: np.ndarray) -> dict[str, float]:
    degrees = np.degrees(values_rad)
    return {
        f"p{percentile:g}_deg": float(np.percentile(degrees, percentile))
        for percentile in _PERCENTILES
    }


def summarize_rotation_errors(errors_rad: np.ndarray) -> dict[str, Any]:
    if errors_rad.ndim != 2 or errors_rad.shape[1] != 3 or len(errors_rad) == 0:
        raise ValueError("Expected at least one 3-D rotation error")
    absolute = np.abs(errors_rad)
    axes: dict[str, Any] = {}
    for axis, name in enumerate(_AXIS_NAMES):
        axes[name] = {
            "minimum_signed_deg": float(np.degrees(np.min(errors_rad[:, axis]))),
            "maximum_signed_deg": float(np.degrees(np.max(errors_rad[:, axis]))),
            "maximum_absolute_deg": float(np.degrees(np.max(absolute[:, axis]))),
            **_percentile_summary(absolute[:, axis]),
        }
    geodesic = np.linalg.norm(errors_rad, axis=1)
    return {
        "sample_count": int(len(errors_rad)),
        "axes": axes,
        "geodesic": {
            "maximum_deg": float(np.degrees(np.max(geodesic))),
            **_percentile_summary(geodesic),
        },
    }


def _waypoint_group(name: str) -> str:
    if name.startswith("interior_"):
        return "interior"
    if name == "anchor":
        return "anchor"
    return "relative_extreme"


def _grouped_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[np.ndarray]] = {
        "interior": [],
        "relative_extreme": [],
        "anchor": [],
    }
    for record in records:
        if record["accepted"]:
            grouped[_waypoint_group(record["waypoint"])].append(
                np.asarray(record["rotation_error_tolerance_frame_rad"]),
            )
    return {
        name: summarize_rotation_errors(np.asarray(values))
        for name, values in grouped.items()
        if values
    }


def _path_family_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[np.ndarray]] = {}
    for record in records:
        if not record["accepted"]:
            continue
        grouped.setdefault(record["path_family"], []).append(
            np.asarray(record["rotation_error_tolerance_frame_rad"]),
        )
    return {
        name: summarize_rotation_errors(np.asarray(values))
        for name, values in grouped.items()
        if values
    }


def _extreme_occurrences(records: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [record for record in records if record["accepted"]]
    occurrences: dict[str, Any] = {}
    for axis, axis_name in enumerate(_AXIS_NAMES):
        record = max(
            accepted,
            key=lambda item: abs(item["rotation_error_tolerance_frame_rad"][axis]),
        )
        occurrences[axis_name] = {
            "signed_error_deg": float(record["rotation_error_tolerance_frame_deg"][axis]),
            "path": record["path"],
            "waypoint": record["waypoint"],
            "waypoint_group": _waypoint_group(record["waypoint"]),
            "path_family": record["path_family"],
            "target_position_m": record["target_position_m"],
            "actual_position_m": record["actual_position_m"],
            "position_error_m": record["position_error_m"],
            "joint_position_rad": record["joint_position_rad"],
        }
    return occurrences


def _reset_to_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: Any,
) -> tuple[np.ndarray, np.ndarray]:
    mujoco.mj_resetData(model, data)
    set_home(model, data, handles)
    return ee_pose(data, handles)


def _scan_robot(config: FreeRotationScanConfig, robot_uid: str) -> dict[str, Any]:
    spec = get_robot_spec(robot_uid)
    model = load_scene_model(config.scene, robot_uid)
    handles = find_handles(model, spec)
    data = mujoco.MjData(model)
    home_position, home_rotation = _reset_to_home(model, data, handles)
    volume = _tabletop_volume(
        model,
        config.table_edge_inset_m,
        config.minimum_height_above_table_m,
        config.maximum_height_above_table_m,
    )
    paths = build_scan_paths(
        volume,
        config.paths_per_robot,
        config.interior_points_per_path,
        config.seed,
    )
    active_dofs = np.array((True, True, True, False, False, False))
    errors: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    reached_waypoints = 0
    total_waypoints = 0

    for path_index, waypoints in enumerate(paths):
        path_family = (
            "relative_extreme"
            if any(_waypoint_group(name) == "relative_extreme" for name, _ in waypoints)
            else "tabletop"
        )
        current_position, _ = _reset_to_home(model, data, handles)
        controller = RangedIK(
            model,
            handles,
            OptimizerSettings(
                max_iterations=config.max_iterations,
                max_time_s=float("inf"),
            ),
            ObjectiveSettings.reference_defaults(),
        )
        for axis in range(3, 6):
            controller.set_axis_task(axis, AxisTask(TaskKind.FREE))

        for waypoint_index, (waypoint_name, waypoint) in enumerate(waypoints):
            start = current_position.copy()
            distance = float(np.linalg.norm(waypoint - start))
            steps = max(1, int(math.ceil(distance / config.cartesian_step_m)))
            final_error = math.inf
            for interpolation_index in range(1, steps + 1):
                alpha = interpolation_index / steps
                requested_position = (1.0 - alpha) * start + alpha * waypoint
                target = TargetPose(requested_position, home_rotation)
                joint_target, diagnostics = controller.solve(
                    data, target, active_dofs, tolerance_rotation=home_rotation,
                )
                data.qpos[handles.qpos_ids] = joint_target
                data.qvel[handles.dof_ids] = 0.0
                mujoco.mj_forward(model, data)
                actual_position, actual_rotation = ee_pose(data, handles)
                final_error = float(np.linalg.norm(actual_position - requested_position))
                rotation_error = rotation_error_in_frame(
                    actual_rotation, home_rotation, home_rotation,
                )
                accepted = final_error <= config.position_tolerance_m
                if accepted:
                    errors.append(rotation_error)
                records.append({
                    "path": path_index,
                    "path_family": path_family,
                    "waypoint_index": waypoint_index,
                    "waypoint": waypoint_name,
                    "interpolation_index": interpolation_index,
                    "interpolation_steps": steps,
                    "target_position_m": requested_position,
                    "actual_position_m": actual_position,
                    "position_error_m": final_error,
                    "accepted": accepted,
                    "rotation_error_tolerance_frame_rad": rotation_error,
                    "rotation_error_tolerance_frame_deg": np.degrees(rotation_error),
                    "geodesic_rotation_error_deg": math.degrees(float(np.linalg.norm(rotation_error))),
                    "joint_position_rad": joint_target,
                    "optimizer_iterations": diagnostics.iterations,
                    "optimizer_cost": diagnostics.cost,
                })
            total_waypoints += 1
            if final_error <= config.position_tolerance_m:
                reached_waypoints += 1
            current_position = ee_pose(data, handles)[0]

    if not errors:
        raise RuntimeError(f"{spec.label}: no target samples met the position tolerance")
    summary = summarize_rotation_errors(np.asarray(errors))
    summary.update({
        "robot_uid": robot_uid,
        "robot_label": spec.label,
        "home_position_m": home_position,
        "home_rotation_vector_base_rad": rotation_vector(home_rotation),
        "tolerance_frame_rotation_vector_base_rad": canonical_rotation_vector(
            home_rotation,
        ),
        "tabletop_volume": {
            "center_xy_m": volume.center_xy,
            "half_xy_m": volume.half_xy,
            "table_top_z_m": volume.table_top_z,
            "z_min_m": volume.z_min,
            "z_max_m": volume.z_max,
        },
        "waypoints_reached": reached_waypoints,
        "waypoints_total": total_waypoints,
        "waypoint_reach_rate": reached_waypoints / total_waypoints,
        "rejected_sample_count": len(records) - len(errors),
        "groups": _grouped_summaries(records),
        "path_families": _path_family_summaries(records),
        "maximum_occurrences": _extreme_occurrences(records),
    })
    return {"summary": summary, "samples": records}


def run_free_rotation_scan(config: FreeRotationScanConfig) -> Path:
    """Run all requested robots and write one self-contained JSON result."""
    started = datetime.now().astimezone()
    robot_results = []
    for robot_index, robot_uid in enumerate(config.robot_uids, start=1):
        print(
            f"[{robot_index}/{len(config.robot_uids)}] "
            f"Scanning {get_robot_spec(robot_uid).label} ...",
            flush=True,
        )
        result = _scan_robot(config, robot_uid)
        robot_results.append(result)
        axes = result["summary"]["axes"]
        print(
            "  max |Rx/Ry/Rz| = "
            + " / ".join(f"{axes[name]['maximum_absolute_deg']:.2f} deg" for name in _AXIS_NAMES)
            + f"; reach={result['summary']['waypoint_reach_rate']:.1%}",
            flush=True,
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"free_rotation_scan_{stamp}.json"
    payload = {
        "schema_version": 1,
        "created_at": started.isoformat(),
        "interpretation": (
            "Position axes are Specific; all rotation axes are FREE. Rotation "
            "errors are principal SO(3) logarithms expressed in the fixed Home "
            "EE tolerance frame. Dynamics and actuator tracking are excluded."
        ),
        "config": asdict(config),
        "robots": robot_results,
    }
    output_path.write_text(
        json.dumps(_json_ready(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path
