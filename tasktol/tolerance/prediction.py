"""Joint19 prediction filtering and benchmark ground-truth tolerances."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import project_to_rotation_matrix, rotation_6d_to_matrix
from ..tasks.phases import ManipulationPhase


PREDICTION_EMA_NEW_WEIGHT = 0.25
PREDICTION_EMA_OLD_WEIGHT = 0.75
MODEL_TOLERANCE_MAXIMUM_RAD = np.radians(
    (30.0, 30.0, 30.0, 30.0, 30.0, 30.0),
)


@dataclass(frozen=True)
class FilteredStagePrediction:
    target_rotation: np.ndarray
    tolerance_bounds_rad: np.ndarray
    raw_target_rotation_6d: np.ndarray
    raw_target_rotation: np.ndarray
    raw_tolerance_bounds_rad: np.ndarray
    clipped_tolerance_bounds_rad: np.ndarray
    initialized: bool


class StagePredictionEMA:
    """Filter joint19 target orientation and directional tolerances by stage."""

    def __init__(self, new_weight: float = PREDICTION_EMA_NEW_WEIGHT) -> None:
        self.new_weight = float(new_weight)
        if not 0.0 < self.new_weight <= 1.0:
            raise ValueError("Prediction EMA new weight must be in (0, 1]")
        self.old_weight = 1.0 - self.new_weight
        self._semantic_key: tuple[int, int] | None = None
        self._target: np.ndarray | None = None
        self._tolerance: np.ndarray | None = None

    def reset(self) -> None:
        self._semantic_key = None
        self._target = None
        self._tolerance = None

    def update(
        self,
        phase: ManipulationPhase,
        subtask_index: int,
        target_rotation_6d: np.ndarray,
        tolerance_bounds_rad: np.ndarray,
    ) -> FilteredStagePrediction:
        if phase not in (ManipulationPhase.PREGRASP, ManipulationPhase.POSTGRASP):
            raise ValueError("Joint19 predictions are filtered only in Pre/Post")
        raw_6d = np.asarray(target_rotation_6d, dtype=float).copy()
        raw_rotation = rotation_6d_to_matrix(
            raw_6d, "joint19 stage_target_pose",
        )
        raw_tolerance = np.asarray(tolerance_bounds_rad, dtype=float).copy()
        if raw_tolerance.shape != (6,) or not np.all(np.isfinite(raw_tolerance)):
            raise ValueError("joint19 rotation_tolerance must contain six finite values")
        clipped = np.clip(raw_tolerance, 0.0, MODEL_TOLERANCE_MAXIMUM_RAD)
        semantic_key = (int(phase), int(subtask_index))
        initialized = self._semantic_key != semantic_key or self._target is None
        if initialized:
            self._target = raw_rotation.copy()
            self._tolerance = clipped.copy()
            self._semantic_key = semantic_key
        else:
            assert self._tolerance is not None
            self._target = project_to_rotation_matrix(
                self.old_weight * self._target
                + self.new_weight * raw_rotation
            )
            self._tolerance = (
                self.old_weight * self._tolerance
                + self.new_weight * clipped
            )
        return FilteredStagePrediction(
            target_rotation=self._target.copy(),
            tolerance_bounds_rad=self._tolerance.copy(),
            raw_target_rotation_6d=raw_6d,
            raw_target_rotation=raw_rotation,
            raw_tolerance_bounds_rad=raw_tolerance,
            clipped_tolerance_bounds_rad=clipped,
            initialized=initialized,
        )


# Extracted from datasets/v1_tolerance_summary_v2.csv. Values are directional
# degrees ordered as Pre [Rx-, Rx+, Ry-, Ry+, Rz-, Rz+] followed by Post in
# the same order. This table is intentionally runtime-independent of the CSV.
_GROUND_TRUTH_DEG: dict[tuple[str, str], tuple[float, ...]] = {
    ('panda', 'adjust_cylindrical_bottle'): (30,30,30,10,0,0, 0,0,0,0,45,45),
    ('panda', 'adjust_rectangular_bottle'): (0,0,30,10,0,0, 0,0,0,0,45,45),
    ('panda', 'click_bell'): (30,30,30,30,45,45, 30,30,30,30,45,45),
    ('panda', 'close_cylindrical_pot_lid'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('panda', 'close_handle_pot_lid'): (30,30,30,30,0,0, 0,0,0,0,45,45),
    ('panda', 'banana_to_plate'): (10,10,0,0,0,0, 30,30,30,30,45,45),
    ('panda', 'pear_to_bowl'): (30,30,30,30,45,45, 30,30,30,30,45,45),
    ('panda', 'pear_to_plate'): (30,30,30,30,45,45, 30,30,30,30,45,45),
    ('panda', 'strawberry_to_bowl'): (20,20,0,0,0,0, 30,30,30,30,45,45),
    ('panda', 'strawberry_to_plate'): (20,20,0,0,0,0, 30,30,30,30,45,45),
    ('panda', 'geometry_plate_ball'): (20,20,30,30,45,45, 20,20,30,30,45,45),
    ('panda', 'geometry_plate_box_lying'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('panda', 'geometry_plate_box_upright'): (0,0,30,30,0,0, 0,0,0,0,45,45),
    ('panda', 'geometry_plate_cube'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('panda', 'geometry_plate_cylinder_lying'): (5,5,0,0,0,0, 20,20,30,30,45,45),
    ('panda', 'geometry_plate_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('panda', 'geometry_region_box_lying'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('panda', 'geometry_region_box_upright'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('panda', 'geometry_region_cube'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('panda', 'geometry_region_cylinder_lying'): (10,10,30,30,0,0, 30,30,0,0,0,0),
    ('panda', 'geometry_region_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('panda', 'open_cylindrical_pot_lid'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('panda', 'open_handle_pot_lid'): (30,30,30,30,0,0, 0,0,0,0,45,45),
    ('panda', 'press_power_strip'): (30,30,30,30,45,45, 30,30,30,30,45,45),
    ('panda', 'rotate_knob'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('ur5e', 'geometry_plate_ball'): (30,30,30,30,45,45, 30,30,30,30,45,45),
    ('ur5e', 'geometry_plate_box_lying'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('ur5e', 'geometry_plate_box_upright'): (0,0,30,30,0,0, 0,0,0,0,45,45),
    ('ur5e', 'geometry_plate_cube'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('ur5e', 'geometry_plate_cylinder_lying'): (30,30,30,30,0,0, 30,30,30,30,45,45),
    ('ur5e', 'geometry_plate_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('ur5e', 'geometry_region_box_lying'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('ur5e', 'geometry_region_box_upright'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('ur5e', 'geometry_region_cube'): (0,0,10,30,0,0, 0,0,0,0,0,0),
    ('ur5e', 'geometry_region_cylinder_lying'): (30,30,30,30,0,0, 30,30,0,0,0,0),
    ('ur5e', 'geometry_region_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('xarm7', 'geometry_plate_ball'): (30,20,30,30,45,45, 30,30,30,30,45,45),
    ('xarm7', 'geometry_plate_box_lying'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('xarm7', 'geometry_plate_box_upright'): (0,0,30,30,0,0, 0,0,0,0,45,45),
    ('xarm7', 'geometry_plate_cube'): (0,0,30,30,0,0, 30,30,30,30,45,45),
    ('xarm7', 'geometry_plate_cylinder_lying'): (30,30,30,30,0,0, 30,30,30,30,45,45),
    ('xarm7', 'geometry_plate_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
    ('xarm7', 'geometry_region_box_lying'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('xarm7', 'geometry_region_box_upright'): (0,0,30,30,0,0, 0,0,0,0,0,0),
    ('xarm7', 'geometry_region_cube'): (0,0,30,20,0,0, 0,0,0,0,0,0),
    ('xarm7', 'geometry_region_cylinder_lying'): (30,30,30,30,0,0, 30,30,0,0,0,0),
    ('xarm7', 'geometry_region_cylinder_upright'): (0,0,30,30,45,45, 0,0,0,0,45,45),
}


def ground_truth_tolerance_bounds_rad(
    robot_uid: str,
    dataset_task_id: str,
    phase: ManipulationPhase,
) -> np.ndarray:
    """Return the hard-coded v2 directional tolerance for Pre or Post."""
    try:
        values = _GROUND_TRUTH_DEG[(str(robot_uid), str(dataset_task_id))]
    except KeyError as error:
        raise KeyError(
            "No v1_tolerance_summary_v2 ground truth for "
            f"robot={robot_uid!r}, task={dataset_task_id!r}"
        ) from error
    if phase is ManipulationPhase.PREGRASP:
        selected = values[:6]
    elif phase is ManipulationPhase.POSTGRASP:
        selected = values[6:]
    else:
        return np.zeros(6)
    return np.radians(np.asarray(selected, dtype=float))


__all__ = (
    "FilteredStagePrediction",
    "MODEL_TOLERANCE_MAXIMUM_RAD",
    "PREDICTION_EMA_NEW_WEIGHT",
    "PREDICTION_EMA_OLD_WEIGHT",
    "StagePredictionEMA",
    "ground_truth_tolerance_bounds_rad",
)
