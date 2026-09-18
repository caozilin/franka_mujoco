from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from collect_dataset import collection_plan, parse_robot_ratio
from tasktol.tolerance.annotations import BOX_ROTATION_TOLERANCE_BOUNDS_RAD, annotate_box_phases, box_tolerance_frame
from tasktol.data.collector import (
    CollectionConfig,
    DATASET_RELEASE_VERSION,
    GENERATOR_VERSION,
    _maximum_attempts,
    _next_episode_indices,
    _task_metadata,
)
from tasktol.data.instructions import TASK_INSTRUCTION_VARIANTS, TASK_LANGUAGE, validate_instructions
from tasktol.data.seeding import sample_batch_seeds
from tasktol.simulation.randomization.routing import RandomizationSeedRouting
from tasktol.geometry import (
    canonical_rotation_vector,
    continuous_rotation_vector,
    rotation_matrix,
    rotation_vector,
)
from tasktol.tolerance.frame import frame_from_heading, heading_code
from tasktol.tasks.catalog import (
    BALL_TO_PLATE_TASK,
    BLOCK_TO_PLATE_TASK,
    CYLINDER_TO_PLATE_TASK,
    OPEN_HANDLE_POT_LID_TASK,
)


def test_fixed_rotation_labels_use_one_principal_branch() -> None:
    source = np.radians((0.0, 0.0, -206.4))
    canonical = canonical_rotation_vector(rotation_matrix(source))
    np.testing.assert_allclose(np.degrees(canonical), (0.0, 0.0, 153.6), atol=1e-9)
    assert np.linalg.norm(canonical) <= math.pi + 1.0e-12

    negative_pi = canonical_rotation_vector(
        rotation_matrix(np.array((-math.pi, 0.0, 0.0))),
    )
    np.testing.assert_allclose(negative_pi, (math.pi, 0.0, 0.0), atol=1e-10)

    code = heading_code(rotation_matrix(source))
    np.testing.assert_allclose(frame_from_heading(code)[:, 2], (0.0, 0.0, 1.0))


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
    assert parse_robot_ratio("1:1:1") == (1, 1, 1)
    assert parse_robot_ratio("2:0:1") == (2, 0, 1)
    assert collection_plan(15) == (
        ("panda", 5), ("xarm7", 5), ("ur5e", 5),
    )
    assert collection_plan(15, (1, 1, 1)) == (
        ("panda", 5), ("xarm7", 5), ("ur5e", 5),
    )
    assert collection_plan(15, (2, 1, 0)) == (
        ("panda", 10), ("xarm7", 5),
    )
    assert collection_plan(5, robot="ur5e") == (("ur5e", 5),)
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
    assert "tolerance_frame_rotation_vector_base_rad" not in postgrasp_annotation
    frame = frame_from_heading(np.asarray(postgrasp_annotation["tolerance_frame_code"]))
    assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-10)
    assert np.allclose(frame[:, 2], (0.0, 0.0, 1.0))
    assert np.linalg.det(box_tolerance_frame(np.eye(3))) > 0.999999
    assert set(frames[0]["ee_state"]) == {"position_m", "rotation_vector_base_rad"}
    assert "stage_target_pose" not in frames[0]
    assert set(first_annotation["stage_target_pose"]) == {"position_m", "rotation_vector_base_rad"}
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_BOUNDS_RAD["pregrasp"], (0.0, 0.0, math.radians(30.0), math.radians(30.0), 0.0, 0.0))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_BOUNDS_RAD["grasp"], np.zeros(6))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_BOUNDS_RAD["postgrasp"], (0.0, 0.0, 0.0, 0.0, math.radians(30.0), math.radians(30.0)))
    np.testing.assert_allclose(BOX_ROTATION_TOLERANCE_BOUNDS_RAD["release"], np.zeros(6))

    metadata = _task_metadata(CollectionConfig(), "instructions.json")
    assert CollectionConfig().output_dir == Path(
        "datasets/panda/blocks_blue_block_to_plate"
    )
    assert CollectionConfig(robot_uid="ur5e").output_dir == Path(
        "datasets/ur5e/blocks_blue_block_to_plate"
    )
    assert metadata["schema_version"] == "7.0"
    assert metadata["dataset_release_version"] == DATASET_RELEASE_VERSION
    assert metadata["generator"]["version"] == GENERATOR_VERSION
    assert metadata["generator"]["mujoco_version"]
    assert metadata["rotation_representation"]["fixed_tolerance_frame_type"] == (
        "2-D horizontal heading code [cos(phi), sin(phi)]"
    )
    assert metadata["instruction_file"] == "instructions.json"
    assert metadata["frequency_hz"] == 10.0
    assert metadata["robot"]["joint_state_dimension"] == 7
    assert metadata["video"]["streams"]["main_rgb"] == "main_rgb.mp4"
    assert metadata["camera_calibration"]["main_rgb"]["intrinsics"]["fx"] > 0.0
    assert metadata["camera_calibration"]["wrist_rgb"]["nominal_pose_parent"]["parent_body"]
    assert metadata["annotation"]["rotation_tolerance_profiles_rad"]["pregrasp"] == [0.0, 0.0, math.radians(30.0), math.radians(30.0), 0.0, 0.0]
    assert metadata["annotation"]["rotation_tolerance_profile_order"] == [
        "rx_negative", "rx_positive", "ry_negative",
        "ry_positive", "rz_negative", "rz_positive",
    ]
    assert metadata["annotation"]["rotation_tolerance_coordinate_convention"] == (
        "fixed_axis_xyz_rpy"
    )
    assert metadata["annotation"]["rotation_tolerance_composition"] == (
        "Rz(yaw) @ Ry(pitch) @ Rx(roll)"
    )
    assert "non-negative" in metadata["annotation"]["rotation_tolerance_value_encoding"]
    assert metadata["phase_labels"]["release"] == "Release"
    assert metadata["collection"]["environment_randomization_probability"] == 0.0
    assert metadata["collection"]["seed_groups"]["environment"] == [
        "table", "front_camera", "lighting",
    ]
    assert metadata["controller"]["method"] == (
        "IPOPT constrained NLP with all six Cartesian axes Specific"
    )
    assert metadata["controller"]["max_iterations"] == 20
    assert metadata["controller"]["objective_weights"]["tolerance"] == 1.0
    sqp_metadata = _task_metadata(CollectionConfig(
        scene="Open Pot Lid",
        task=OPEN_HANDLE_POT_LID_TASK,
    ), "instructions.json")
    assert sqp_metadata["controller"]["method"] == (
        "IPOPT constrained NLP with all six Cartesian axes Specific"
    )
    assert sqp_metadata["controller"]["max_iterations"] == 20
    assert sqp_metadata["controller"]["objective_weights"]["tolerance"] == 1.0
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
    assert "task_planning_seed" not in fixed_environment.as_dict()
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

    # A robot-specific Home reference fixes the initial branch, and the
    # temporal lift must pass through pi without changing sign.
    home_reference = np.array((math.pi, 0.0, 0.0))
    previous = home_reference.copy()
    continuous_degrees = []
    for degrees in range(170, 191):
        rotation = rotation_matrix(np.radians((degrees, 0.0, 0.0)))
        previous = continuous_rotation_vector(rotation, previous)
        continuous_degrees.append(float(np.degrees(previous[0])))
    np.testing.assert_allclose(continuous_degrees, np.arange(170.0, 191.0), atol=1e-7)
    home = continuous_rotation_vector(
        rotation_matrix(np.array((math.pi, 0.0, 0.0))),
        home_reference,
    )
    np.testing.assert_allclose(home, home_reference, atol=1e-10)

    # The SO(3) logarithm must remain stable just outside the exact-pi
    # branch as well. This previously divided by a ~1e-6 sine and amplified
    # round-off into a ~1e-3 rotation-matrix error.
    tilted_axis = np.array((1.0, 2e-4, -3e-4))
    tilted_axis /= np.linalg.norm(tilted_axis)
    for epsilon in np.concatenate((
        -np.logspace(-12, -3, 100),
        np.array((0.0,)),
        np.logspace(-12, -3, 100),
    )):
        near_pi = rotation_matrix(tilted_axis * (math.pi + epsilon))
        recovered = rotation_vector(near_pi)
        np.testing.assert_allclose(
            rotation_matrix(recovered), near_pi, atol=2e-10,
        )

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
    assert all("tray" in instruction.lower() for instruction in variants)
    assert all("blue" not in instruction.lower() for instruction in variants)
    assert all("white plate" not in instruction.lower() for instruction in variants)
    try:
        validate_instructions(BLOCK_TO_PLATE_TASK, [])
    except ValueError:
        pass
    else:
        raise AssertionError("An empty instruction set must be rejected")


if __name__ == "__main__":
    run_checks()
    print("Dataset annotation checks passed")
