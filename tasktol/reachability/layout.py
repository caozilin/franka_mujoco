"""Translate Blocks objects using one global tabletop reachability map."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import zlib

import mujoco
import numpy as np

from ..config import PROJECT_ROOT
from ..simulation.robot import RobotHandles, ee_pose
from ..simulation.scenes import SceneManager
from ..tasks.catalog import (
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
)
from ..tasks.planning.presets import PresetTaskExecutor
from .map import ReachabilityMap


_TASK_SOURCE = {
    BLOCK_TO_PLATE_TASK: "teleop_tall_block",
    CUBE_TO_PLATE_TASK: "teleop_cube",
    BALL_TO_PLATE_TASK: "teleop_ball",
    CYLINDER_TO_PLATE_TASK: "teleop_cylinder",
}

_BOUNDARY_CACHE: dict[
    tuple[str, int], tuple[np.ndarray, np.ndarray]
] = {}


def default_map_path(robot_uid: str = "panda") -> Path:
    return (
        PROJECT_ROOT / "assets" / "reachability"
        / f"{robot_uid}_table_home_v1.npz"
    )


def _stage_endpoints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
    task_name: str,
    scene_name: str = "Blocks",
) -> dict[str, np.ndarray]:
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(task_name, scene_name, data, position, rotation)
    endpoints: dict[str, np.ndarray] = {}
    previous_closed = False
    for frame in executor.frames:
        if frame.gripper_closed and not previous_closed and "grasp" not in endpoints:
            endpoints["grasp"] = frame.position.copy()
        if not frame.gripper_closed and previous_closed and "place" not in endpoints:
            endpoints["place"] = frame.position.copy()
        previous_closed = frame.gripper_closed
    return endpoints


@lru_cache(maxsize=8)
def _load_reachability_map(path: str) -> ReachabilityMap:
    return ReachabilityMap.load(path)


def _boundary_pairs(
    reachability_map: ReachabilityMap,
    map_path: Path,
    fixed_z_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearby 3-D boundary midpoints and horizontal outward normals."""
    cache_key = (str(map_path.resolve()), int(round(fixed_z_m * 1000.0)))
    cached = _BOUNDARY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    z_distance = np.abs(reachability_map.positions[:, 2] - fixed_z_m)
    nearest_z = float(np.min(z_distance))
    indices = np.flatnonzero(z_distance <= max(0.025, nearest_z + 1e-9))
    positions = reachability_map.positions[indices]
    reachable = reachability_map.reachable[indices]
    if not np.any(reachable) or np.all(reachable):
        raise RuntimeError("Map slice has no reachable/unreachable boundary")

    bucket_width = 0.02
    buckets: dict[tuple[int, int, int, bool], list[int]] = {}
    bucket_xyz = np.floor(positions / bucket_width).astype(int)
    for local_index, (bx, by, bz) in enumerate(bucket_xyz):
        key = (int(bx), int(by), int(bz), bool(reachable[local_index]))
        buckets.setdefault(key, []).append(local_index)

    # Keep the closest opposite-label pair per centimetre of boundary. The
    # adaptive map resolves mixed cells at roughly 1 cm, so 3 cm is a
    # deliberately conservative pairing ceiling.
    best: dict[tuple[int, int, int], tuple[float, np.ndarray, np.ndarray]] = {}
    source_label = bool(np.sum(reachable) <= np.sum(~reachable))
    for local_index in np.flatnonzero(reachable == source_label):
        bx, by, bz = bucket_xyz[local_index]
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    opposite = buckets.get((
                        int(bx + dx), int(by + dy), int(bz + dz),
                        not source_label,
                    ), ())
                    if not opposite:
                        continue
                    other_positions = positions[
                        np.asarray(opposite, dtype=int)
                    ]
                    distances = np.linalg.norm(
                        other_positions - positions[local_index], axis=1,
                    )
                    nearest_index = int(np.argmin(distances))
                    distance = float(distances[nearest_index])
                    if not 1e-9 < distance <= 0.03:
                        continue
                    other_local = int(opposite[nearest_index])
                    reachable_position = (
                        positions[local_index]
                        if source_label else positions[other_local]
                    )
                    unreachable_position = (
                        positions[other_local]
                        if source_label else positions[local_index]
                    )
                    midpoint = 0.5 * (
                        reachable_position + unreachable_position
                    )
                    if abs(float(midpoint[2] - fixed_z_m)) > 0.02:
                        continue
                    horizontal = (
                        unreachable_position[:2] - reachable_position[:2]
                    )
                    horizontal_norm = float(np.linalg.norm(horizontal))
                    if horizontal_norm <= 1e-6:
                        continue
                    normal = horizontal / horizontal_norm
                    bin_key = tuple(
                        np.round(midpoint / 0.01).astype(int)
                    )
                    previous = best.get(bin_key)
                    if previous is None or distance < previous[0]:
                        best[bin_key] = (distance, midpoint, normal)
    if not best:
        raise RuntimeError("No refined reachability boundary found on map slice")
    midpoints = np.asarray([item[1] for item in best.values()])
    normals = np.asarray([item[2] for item in best.values()])
    result = (midpoints, normals)
    _BOUNDARY_CACHE[cache_key] = result
    return result


def _inside_table(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_body_id: int,
    margin_m: float = 0.005,
) -> bool:
    table_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    if table_body < 0:
        return True
    table_geoms = np.flatnonzero(model.geom_bodyid == table_body)
    table_geom = int(table_geoms[np.argmax(np.prod(model.geom_size[table_geoms, :2], axis=1))])
    center = data.geom_xpos[table_geom]
    half = np.abs(data.geom_xmat[table_geom].reshape(3, 3)[:2]) @ model.geom_size[table_geom]
    descendants = []
    for candidate in range(model.nbody):
        ancestor = candidate
        while ancestor > object_body_id:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == object_body_id:
            descendants.append(candidate)
    for geom_id in np.flatnonzero(np.isin(model.geom_bodyid, descendants)):
        radius = float(model.geom_rbound[geom_id])
        xy = data.geom_xpos[geom_id, :2]
        if np.any(xy - radius < center[:2] - half + margin_m):
            return False
        if np.any(xy + radius > center[:2] + half - margin_m):
            return False
    return True


def apply_blocks_difficulty(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene_manager: SceneManager,
    handles: RobotHandles,
    task_name: str,
    difficulty: float,
    seed: int,
    *,
    map_directory: Path | None = None,
) -> dict[str, object] | None:
    """Apply difficulty after the legacy layout; zero is an exact no-op."""
    difficulty = float(difficulty)
    if difficulty == 0.0:
        return None
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError("Placement difficulty must be in [0, 1]")
    if scene_manager.current_name != "Blocks" or task_name not in _TASK_SOURCE:
        raise ValueError("Reachability-guided placement currently supports the two Blocks pick/place tasks")
    source_name = _TASK_SOURCE[task_name]
    objects = {item.body_name: item for item in scene_manager.layout_objects(data)}
    source = objects[source_name]
    plate = objects["teleop_plate"]
    # The map is fixed at Home orientation. Reset the selected top grasp to the
    # seed=-1 yaw while retaining its randomized position.
    scene_manager.set_layout_pose(
        data, source_name, source.position, np.array((1.0, 0.0, 0.0, 0.0)),
    )
    mujoco.mj_forward(model, data)
    endpoints = _stage_endpoints(model, data, handles, task_name)
    root_seed = 0 if seed == -1 else int(seed)
    stage_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((
        root_seed, zlib.crc32(b"placement difficulty stage"),
    ))))
    stage = "grasp" if int(stage_rng.integers(0, 2)) == 0 else "place"
    directory = PROJECT_ROOT / "assets" / "reachability" if map_directory is None else Path(map_directory)
    map_path = directory / f"{handles.spec.uid}_table_home_v1.npz"
    if not map_path.exists():
        raise FileNotFoundError(
            f"Missing tabletop reachability map: {map_path}. "
            "Run tools/build_reachability_map.py first."
        )
    reachability_map = _load_reachability_map(str(map_path.resolve()))
    if reachability_map.metadata.get("robot_uid") != handles.spec.uid:
        raise ValueError(
            f"Reachability map {map_path} is not a {handles.spec.uid} map"
        )
    target_name = source_name if stage == "grasp" else "teleop_plate"
    target = source if stage == "grasp" else plate
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_name)
    original_position = target.position.copy()
    original_quaternion = (
        np.array((1.0, 0.0, 0.0, 0.0))
        if stage == "grasp" else target.quaternion.copy()
    )
    chosen = None
    for attempt in range(64):
        sample = reachability_map.sample(
            difficulty, root_seed + attempt * 104729,
            fixed_z_m=float(endpoints[stage][2]),
        )
        delta = sample.position - endpoints[stage]
        candidate = original_position.copy()
        candidate[:2] += delta[:2]
        # Tabletop objects retain their physical support height; Z is queried
        # from the 3-D map only as the nearest terminal-pose slice.
        scene_manager.set_layout_pose(
            data, target_name, candidate, original_quaternion,
        )
        mujoco.mj_forward(model, data)
        if _inside_table(model, data, body_id):
            chosen = sample
            break
    if chosen is None:
        scene_manager.set_layout_pose(
            data, target_name, original_position, original_quaternion,
        )
        mujoco.mj_forward(model, data)
        raise RuntimeError("No map-guided placement fit on the physical table")
    actual = _stage_endpoints(model, data, handles, task_name)[stage]
    return {
        "placement_difficulty": difficulty,
        "stage": stage,
        "map_path": str(map_path),
        "map_index": chosen.index,
        "requested_endpoint_m": chosen.position.tolist(),
        "actual_endpoint_m": actual.tolist(),
        "badness": chosen.badness,
        "reachable": chosen.reachable,
        "quantile": chosen.quantile,
        "resolution_m": chosen.resolution_m,
    }


def apply_task_boundary_placement(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene_manager: SceneManager,
    handles: RobotHandles,
    task_name: str,
    seed: int,
    *,
    map_directory: Path | None = None,
    boundary_half_width_m: float = 0.02,
) -> dict[str, object] | None:
    """Place only the task's pickup object within +/-2 cm of the map boundary."""
    if boundary_half_width_m <= 0.0:
        raise ValueError("Boundary half-width must be positive")
    if scene_manager.current_name != "Blocks" or task_name not in _TASK_SOURCE:
        return None
    source_name = _TASK_SOURCE[task_name]
    objects = {
        item.body_name: item for item in scene_manager.layout_objects(data)
    }
    source = objects[source_name]
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, source_name,
    )
    original_position = source.position.copy()
    home_yaw = np.array((1.0, 0.0, 0.0, 0.0))
    scene_manager.set_layout_pose(
        data, source_name, original_position, home_yaw,
    )
    mujoco.mj_forward(model, data)
    endpoints = _stage_endpoints(
        model, data, handles, task_name, scene_manager.current_name,
    )
    if "grasp" not in endpoints:
        raise RuntimeError("Selected task has no grasp endpoint")
    grasp_endpoint = endpoints["grasp"]
    directory = (
        PROJECT_ROOT / "assets" / "reachability"
        if map_directory is None else Path(map_directory)
    )
    map_path = directory / f"{handles.spec.uid}_table_home_v1.npz"
    if not map_path.exists():
        raise FileNotFoundError(f"Missing tabletop reachability map: {map_path}")
    reachability_map = _load_reachability_map(str(map_path.resolve()))
    if reachability_map.metadata.get("robot_uid") != handles.spec.uid:
        raise ValueError(f"Reachability map {map_path} belongs to another robot")
    midpoints, normals = _boundary_pairs(
        reachability_map, map_path, float(grasp_endpoint[2]),
    )
    root_seed = 0 if seed == -1 else int(seed)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((
        root_seed, zlib.crc32(b"task boundary unreachable placement"),
    ))))
    order = rng.permutation(len(midpoints))
    for boundary_index in order[:min(len(order), 512)]:
        vertical_gap = abs(float(
            midpoints[boundary_index, 2] - grasp_endpoint[2]
        ))
        horizontal_limit = float(np.sqrt(max(
            boundary_half_width_m**2 - vertical_gap**2, 0.0,
        )))
        signed_offset = float(rng.uniform(
            -horizontal_limit, horizontal_limit,
        ))
        target_xy = (
            midpoints[boundary_index, :2]
            + signed_offset * normals[boundary_index]
        )
        candidate = original_position.copy()
        candidate[:2] += target_xy - grasp_endpoint[:2]
        scene_manager.set_layout_pose(
            data, source_name, candidate, home_yaw,
        )
        mujoco.mj_forward(model, data)
        if not _inside_table(model, data, body_id):
            continue
        actual = _stage_endpoints(
            model, data, handles, task_name, scene_manager.current_name,
        )["grasp"]
        boundary_distance = float(np.linalg.norm(
            actual - midpoints[boundary_index],
        ))
        if boundary_distance > boundary_half_width_m + 1e-6:
            continue
        return {
            "mode": "boundary_unreachable",
            "task": task_name,
            "source_body": source_name,
            "map_path": str(map_path),
            "boundary_midpoint_m": midpoints[boundary_index].tolist(),
            "signed_boundary_offset_m": signed_offset,
            "boundary_distance_m": boundary_distance,
            "actual_grasp_endpoint_m": actual.tolist(),
        }
    scene_manager.set_layout_pose(
        data, source_name, original_position, source.quaternion,
    )
    mujoco.mj_forward(model, data)
    raise RuntimeError(
        "No reachability-boundary placement fit completely on the fixed table"
    )
