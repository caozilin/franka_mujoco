from __future__ import annotations

import math

import numpy as np

from tasktol.tolerance.annotations import BOX_ROTATION_TOLERANCE_RAD, annotate_box_phases, box_tolerance_frame
from tasktol.data.collector import (
    CollectionConfig,
    ROTATION_VECTOR_INITIAL_REFERENCE,
    _maximum_attempts,
    _next_episode_indices,
    _task_metadata,
)
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE, validate_instructions
from tasktol.data.seeding import sample_batch_seeds
from tasktol.simulation.randomization.routing import RandomizationSeedRouting
from tasktol.geometry import continuous_rotation_vector, rotation_matrix
from tasktol.tasks.catalog import BALL_TO_PLATE_TASK, BLOCK_TO_PLATE_TASK, CYLINDER_TO_PLATE_TASK


def _frame(index: int, phase: str, yaw: float) -> dict[str, object]:
    return {
        "index": index,
        "phase": phase,
        "ee_state": {
            "position_m": [0.4 + 0.01 * index, 0.0, 0.5],
            "rotation_vector_base_rad": [0.0, 0.0, yaw],
        },
        # Deliberately differs from measured state: annotations must follow
        # the scripted/VLA target and never absorb controller tracking error.
        "nominal_target_pose": {
            "position_m": [0.401 + 0.01 * index, -0.002, 0.503],
            "rotation_vector_base_rad": [0.0, 0.0, yaw + 0.05],
        },
    }


def run_checks() -> None:
    frames = [
        _frame(0, "pregrasp", 0.0), _frame(1, "pregrasp", 0.1),
        _frame(2, "grasp", 0.2), _frame(3, "grasp", 0.3),
        _frame(4, "postgrasp", 0.4), _frame(5, "postgrasp", 0.5),
        _frame(6, "release", 0.6), _frame(7, "release", 0.7),
    ]
    annotations = annotate_box_phases(frames)
    first_annotation = annotations[frames[0]["stage_annotation_id"]]
    postgrasp_annotation = annotations[frames[5]["stage_annotation_id"]]
    assert np.allclose(first_annotation["stage_target_pose"]["position_m"], (0.411, -0.002, 0.503))
    assert np.allclose(postgrasp_annotation["stage_target_pose"]["position_m"], (0.451, -0.002, 0.503))
    assert np.allclose(first_annotation["stage_target_pose"]["rotation_vector_base_rad"], (0.0, 0.0, 0.15))
    assert np.allclose(postgrasp_annotation["stage_target_pose"]["rotation_vector_base_rad"], (0.0, 0.0, 0.55))
    assert len(annotations) == 3
    assert [annotation["source_phase"] for annotation in annotations] == [
        "pregrasp", "postgrasp", "release",
    ]
    assert first_annotation["rotation_tolerance_profile"] == "pregrasp"
    assert postgrasp_annotation["rotation_tolerance_profile"] == "postgrasp"
    assert frames[2]["phase"] == "grasp"
    assert frames[3]["phase"] == "grasp"
    assert frames[2]["stage_annotation_id"] == frames[1]["stage_annotation_id"]
    assert frames[3]["stage_annotation_id"] == frames[4]["stage_annotation_id"]
    assert annotations[2]["rotation_tolerance_profile"] == "release"
    frame = rotation_matrix(np.asarray(postgrasp_annotation["tolerance_frame_rotation_vector_base_rad"]))
    assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-10)
    assert np.allclose(frame[:, 2], (0.0, 0.0, 1.0))
    assert np.linalg.det(box_tolerance_frame(np.eye(3))) > 0.999999
    assert set(frames[0]["ee_state"]) == {"position_m", "rotation_vector_base_rad"}
    assert "stage_target_pose" not in frames[0]
    assert set(first_annotation["stage_target_pose"]) == {"position_m", "rotation_vector_base_rad"}
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["pregrasp"], (0.0, math.radians(30.0), 0.0))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["grasp"], np.zeros(3))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["postgrasp"], (0.0, 0.0, math.radians(45.0)))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_RAD["release"], np.zeros(3))

    metadata = _task_metadata(CollectionConfig(), "instructions.json")
    assert metadata["schema_version"] == "5.0"
    assert metadata["dataset_release_version"] == "2.0"
    assert metadata["generator"]["version"] == "1.0.0"
    assert metadata["generator"]["mujoco_version"]
    assert metadata["instruction_file"] == "instructions.json"
    assert metadata["frequency_hz"] == 10.0
    assert metadata["video"]["streams"]["main_rgb"] == "main_rgb.mp4"
    assert metadata["camera_calibration"]["main_rgb"]["intrinsics"]["fx"] > 0.0
    assert metadata["camera_calibration"]["wrist_rgb"]["nominal_pose_parent"]["parent_body"]
    assert metadata["annotation"]["rotation_tolerance_profiles_rad"]["pregrasp"] == [0.0, math.radians(30.0), 0.0]
    assert metadata["phase_labels"]["release"] == "Release"
    assert metadata["collection"]["environment_randomization_probability"] == 0.0
    assert metadata["collection"]["seed_groups"]["environment"] == [
        "table", "front_camera", "lighting",
    ]
    assert "nominal target" in metadata["annotation"]["stage_target_source"]
    assert _maximum_attempts(CollectionConfig(batch_size=100)) == 130
    assert _maximum_attempts(CollectionConfig(batch_size=5)) == 15
    assert _maximum_attempts(CollectionConfig(batch_size=5, maximum_attempts=8)) == 8
    assert _next_episode_indices([
        {"episode_index": 0}, {"episode_index": 2}, {"episode_index": 3},
    ], 3) == [1, 4, 5]
    full_routing = RandomizationSeedRouting(123, True)
    fixed_environment = RandomizationSeedRouting(123, False)
    assert full_routing.environment_seed == 123
    assert fixed_environment.environment_seed == -1
    assert fixed_environment.object_layout_seed == 123
    assert fixed_environment.task_planning_seed == 123
    assert {
        fixed_environment.as_dict()[name]
        for name in ("table_seed", "front_camera_seed", "lighting_seed")
    } == {-1}
    half_a = RandomizationSeedRouting(9876, 0.5)
    half_b = RandomizationSeedRouting(9876, 0.5)
    assert half_a.environment_randomization == half_b.environment_randomization
    assert half_a.as_dict()["environment_randomization_probability"] == 0.5
    selected = sum(
        RandomizationSeedRouting(seed, 0.5).environment_randomization
        for seed in range(1000)
    )
    assert 440 <= selected <= 560
    assert RandomizationSeedRouting(-1, 1.0).environment_randomization is False
    for invalid_probability in (-0.01, 1.01):
        try:
            RandomizationSeedRouting(1, invalid_probability)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid environment probability was accepted")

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
