from __future__ import annotations

import math

import numpy as np

from tasktol.tolerance.annotations import BOX_ROTATION_TOLERANCE_RAD, annotate_box_phases, box_tolerance_frame
from tasktol.data.collector import (
    CollectionConfig,
    ROTATION_VECTOR_INITIAL_REFERENCE,
    _task_metadata,
)
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE, validate_instructions
from tasktol.data.seeding import sample_batch_seeds
from tasktol.geometry import continuous_rotation_vector, rotation_matrix
from tasktol.tasks.catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK


def _frame(index: int, phase: int, yaw: float) -> dict[str, object]:
    return {
        "index": index,
        "phase": phase,
        "ee_state": {
            "position_m": [0.4 + 0.01 * index, 0.0, 0.5],
            "rotation_vector_base_rad": [0.0, 0.0, yaw],
        },
    }


def run_checks() -> None:
    frames = [
        _frame(0, 1, 0.0), _frame(1, 1, 0.1),
        _frame(2, 0, 0.2), _frame(3, 0, 0.3),
        _frame(4, 2, 0.4), _frame(5, 2, 0.5),
    ]
    annotations = annotate_box_phases(frames)
    first_annotation = annotations[frames[0]["stage_annotation_id"]]
    attached_annotation = annotations[frames[5]["stage_annotation_id"]]
    assert np.allclose(first_annotation["stage_target_pose"]["position_m"], (0.41, 0.0, 0.5))
    assert np.allclose(attached_annotation["stage_target_pose"]["position_m"], (0.45, 0.0, 0.5))
    assert frames[2]["stage_annotation_id"] == frames[1]["stage_annotation_id"]
    assert frames[3]["stage_annotation_id"] == frames[5]["stage_annotation_id"]
    assert first_annotation["rotation_tolerance_profile"] == "free"
    assert attached_annotation["rotation_tolerance_profile"] == "attached"
    frame = rotation_matrix(np.asarray(attached_annotation["tolerance_frame_rotation_vector_base_rad"]))
    assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-10)
    assert np.allclose(frame[:, 2], (0.0, 0.0, 1.0))
    assert np.linalg.det(box_tolerance_frame(np.eye(3))) > 0.999999
    assert set(frames[0]["ee_state"]) == {"position_m", "rotation_vector_base_rad"}
    assert "stage_target_pose" not in frames[0]
    assert set(first_annotation["stage_target_pose"]) == {"position_m", "rotation_vector_base_rad"}
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["free"], (0.0, math.radians(30.0), 0.0))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["attached"], (0.0, 0.0, math.radians(45.0)))

    metadata = _task_metadata(CollectionConfig(), "instructions.json")
    assert metadata["schema_version"] == "3.0"
    assert metadata["instruction_file"] == "instructions.json"
    assert metadata["frequency_hz"] == 10.0
    assert metadata["video"]["streams"]["main_rgb"] == "main_rgb.mp4"
    assert metadata["annotation"]["rotation_tolerance_profiles_rad"]["free"] == [0.0, math.radians(30.0), 0.0]

    # The initial [pi, 0, 0] reference fixes the Franka Home branch, and the
    # temporal lift must pass through pi without changing sign.
    previous = ROTATION_VECTOR_INITIAL_REFERENCE.copy()
    continuous_degrees = []
    for degrees in range(170, 191):
        rotation = rotation_matrix(np.radians((degrees, 0.0, 0.0)))
        previous = continuous_rotation_vector(rotation, previous)
        continuous_degrees.append(float(np.degrees(previous[0])))
    np.testing.assert_allclose(continuous_degrees, np.arange(170.0, 191.0), atol=1e-7)
    home = continuous_rotation_vector(
        rotation_matrix(np.array((math.pi, 0.0, 0.0))),
        ROTATION_VECTOR_INITIAL_REFERENCE,
    )
    np.testing.assert_allclose(home, ROTATION_VECTOR_INITIAL_REFERENCE, atol=1e-10)

    seeds = sample_batch_seeds(5)
    assert seeds[0] == -1
    assert len(seeds) == len(set(seeds)) == 5
    assert all(0 <= seed < 2**32 for seed in seeds[1:])
    assert sample_batch_seeds(1) == [-1]
    appended = sample_batch_seeds(3, include_nominal=False, excluded=set(seeds))
    assert len(appended) == 3
    assert -1 not in appended
    assert not set(appended) & set(seeds)
    assert set(TASK_LANGUAGE) >= {
        BLOCK_TO_PLATE_TASK, BALL_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK,
    }
    assert all(value.isascii() for value in TASK_LANGUAGE.values())
    assert all(not value.endswith((".", "?", "!")) for value in TASK_LANGUAGE.values())
    variants = validate_instructions(
        BLOCK_TO_PLATE_TASK, TASK_INSTRUCTION_VARIANTS[BLOCK_TO_PLATE_TASK],
    )
    assert len(variants) == 10
    assert len(set(variants)) == 10
    assert any("blue" not in instruction.lower() for instruction in variants)
    assert all("plate" in instruction.lower() for instruction in variants)
    assert all("white plate" in instruction.lower() for instruction in variants)
    assert all(
        "blue" in instruction.lower()
        or "tall" in instruction.lower()
        or "upright" in instruction.lower()
        for instruction in variants
    )
    try:
        validate_instructions(BLOCK_TO_PLATE_TASK, [])
    except ValueError:
        pass
    else:
        raise AssertionError("An empty instruction set must be rejected")


if __name__ == "__main__":
    run_checks()
    print("Dataset annotation checks passed")
