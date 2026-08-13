"""Validate the dataset rotvec -> 6D rotation conversion on real task plans.

The validation follows the collection path without rendering videos:

    planner R_gt -> 6+1 actions -> integrated target R
      -> temporally continuous dataset rotvec -> reconstructed R
      -> first-two-columns 6D -> Gram-Schmidt R_pred

Run from the repository root, for example:

    uv run python tools/validate_rotation_6d_roundtrip.py
    uv run python tools/validate_rotation_6d_roundtrip.py --seeds -1 7 19
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from tasktol.data.task_sets import resolve_training_task
from tasktol.geometry import (
    continuous_rotation_vector,
    rotation_matrix,
    rotation_vector,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import (
    ObjectLayoutLimits,
    ObjectLayoutRandomizer,
)
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tolerance.runtime import advance_reference_pose


DEFAULT_TASKS = (
    "geometry_plate_box_upright",
    "geometry_plate_cylinder_lying",
    "geometry_region_cube",
    "adjust_cylindrical_bottle",
    "rotate_knob",
)


def matrix_to_rotation_6d(rotation: np.ndarray) -> np.ndarray:
    """Return Zhou et al.'s 6D representation as two matrix columns."""
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {matrix.shape}")
    return np.concatenate((matrix[:, 0], matrix[:, 1]))


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Decode two 3D vectors with the requested Gram-Schmidt construction."""
    value = np.asarray(rotation_6d, dtype=float)
    if value.shape != (6,):
        raise ValueError(f"rotation_6d must have shape (6,), got {value.shape}")
    a1, a2 = value[:3], value[3:]
    norm1 = float(np.linalg.norm(a1))
    if norm1 <= 1e-12:
        raise ValueError("rotation_6d has a zero first vector")
    b1 = a1 / norm1
    a2_orthogonal = a2 - float(b1 @ a2) * b1
    norm2 = float(np.linalg.norm(a2_orthogonal))
    if norm2 <= 1e-12:
        raise ValueError("rotation_6d vectors are parallel")
    b2 = a2_orthogonal / norm2
    b3 = np.cross(b1, b2)
    return np.column_stack((b1, b2, b3))


def geodesic_error_rad(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
    """SO(3) geodesic error acos((trace(R_pred^T R_gt) - 1) / 2)."""
    relative = np.asarray(predicted, dtype=float).T @ np.asarray(
        ground_truth, dtype=float,
    )
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.acos(cosine)


@dataclass
class ErrorSummary:
    samples: int = 0
    integration_rad: float = 0.0
    rotvec_rad: float = 0.0
    sixd_float64_rad: float = 0.0
    sixd_float32_rad: float = 0.0
    matrix_max_abs: float = 0.0
    orthogonality: float = 0.0
    determinant: float = 0.0

    def update(
        self,
        *,
        planned: np.ndarray,
        integrated: np.ndarray,
        reconstructed: np.ndarray,
    ) -> None:
        predicted64 = rotation_6d_to_matrix(matrix_to_rotation_6d(reconstructed))
        representation32 = matrix_to_rotation_6d(reconstructed).astype(np.float32)
        predicted32 = rotation_6d_to_matrix(representation32)
        self.samples += 1
        self.integration_rad = max(
            self.integration_rad, geodesic_error_rad(integrated, planned),
        )
        self.rotvec_rad = max(
            self.rotvec_rad, geodesic_error_rad(reconstructed, integrated),
        )
        self.sixd_float64_rad = max(
            self.sixd_float64_rad, geodesic_error_rad(predicted64, integrated),
        )
        self.sixd_float32_rad = max(
            self.sixd_float32_rad, geodesic_error_rad(predicted32, integrated),
        )
        self.matrix_max_abs = max(
            self.matrix_max_abs,
            float(np.max(np.abs(predicted64 - integrated))),
        )
        self.orthogonality = max(
            self.orthogonality,
            float(np.linalg.norm(predicted64.T @ predicted64 - np.eye(3), ord="fro")),
        )
        self.determinant = max(
            self.determinant, abs(float(np.linalg.det(predicted64)) - 1.0),
        )


def _task_summary(scene_id: str, seed: int, robot_uid: str) -> ErrorSummary:
    scene, task = resolve_training_task(scene_id, scene_id)
    model = load_scene_model(scene.runtime_scene, robot_uid)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene.runtime_scene)
    manager.activate(data, scene.runtime_scene)
    allowed_indices = (
        SceneManager.variant_indices_for_bodies(
            scene.runtime_scene, task.variants.object_names,
        )
        if task.variants.object_names else None
    )
    ObjectLayoutRandomizer(
        model, manager, limits=ObjectLayoutLimits(minimum_clearance_m=0.05),
    ).apply(data, seed, variant_indices=allowed_indices)
    mujoco.mj_forward(model, data)

    initial_position, initial_rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        task.runtime_task,
        scene.runtime_scene,
        data,
        initial_position,
        initial_rotation,
    )
    if len(executor.actions) != len(executor.frames):
        raise RuntimeError("Planner frame/action count mismatch")

    integrated_position = initial_position.copy()
    integrated_rotation = initial_rotation.copy()
    previous_rotvec = rotation_vector(initial_rotation)
    summary = ErrorSummary()
    for frame, action in zip(executor.frames, executor.actions, strict=True):
        integrated_position, integrated_rotation = advance_reference_pose(
            integrated_position, integrated_rotation, action.value,
        )
        dataset_rotvec = continuous_rotation_vector(
            integrated_rotation, previous_rotvec,
        )
        previous_rotvec = dataset_rotvec
        reconstructed = rotation_matrix(dataset_rotvec)
        summary.update(
            planned=frame.rotation,
            integrated=integrated_rotation,
            reconstructed=reconstructed,
        )
    return summary


def _degrees(value: float) -> float:
    return math.degrees(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[-1, 7])
    parser.add_argument("--robot", default="panda")
    parser.add_argument(
        "--maximum-error-deg", type=float, default=1e-5,
        help="Fail when float64 6D reconstruction exceeds this angle.",
    )
    args = parser.parse_args()

    total = ErrorSummary()
    print(
        "task seed samples integrate_deg rotvec_deg 6d_f64_deg "
        "6d_f32_deg matrix_max_abs orthogonality det_error"
    )
    for scene_id in args.tasks:
        for seed in args.seeds:
            result = _task_summary(scene_id, seed, args.robot)
            print(
                f"{scene_id} {seed:>4} {result.samples:>7} "
                f"{_degrees(result.integration_rad):.3e} "
                f"{_degrees(result.rotvec_rad):.3e} "
                f"{_degrees(result.sixd_float64_rad):.3e} "
                f"{_degrees(result.sixd_float32_rad):.3e} "
                f"{result.matrix_max_abs:.3e} {result.orthogonality:.3e} "
                f"{result.determinant:.3e}"
            )
            total.samples += result.samples
            total.integration_rad = max(total.integration_rad, result.integration_rad)
            total.rotvec_rad = max(total.rotvec_rad, result.rotvec_rad)
            total.sixd_float64_rad = max(
                total.sixd_float64_rad, result.sixd_float64_rad,
            )
            total.sixd_float32_rad = max(
                total.sixd_float32_rad, result.sixd_float32_rad,
            )
            total.matrix_max_abs = max(total.matrix_max_abs, result.matrix_max_abs)
            total.orthogonality = max(total.orthogonality, result.orthogonality)
            total.determinant = max(total.determinant, result.determinant)

    print(
        f"TOTAL samples={total.samples} "
        f"max_6d_float64_deg={_degrees(total.sixd_float64_rad):.3e} "
        f"max_6d_float32_deg={_degrees(total.sixd_float32_rad):.3e}"
    )
    if _degrees(total.sixd_float64_rad) > args.maximum_error_deg:
        raise SystemExit(
            "6D float64 reconstruction exceeded "
            f"{args.maximum_error_deg:.3e} deg"
        )


if __name__ == "__main__":
    main()
