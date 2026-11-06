from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np

from collect_dataset import collection_plan, parse_robot_ratio
from tasktol.tolerance.annotations import box_tolerance_frame
from tasktol.data.tolerance_labels import tolerance_label_metadata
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
    assert np.linalg.det(box_tolerance_frame(np.eye(3))) > 0.999999

    metadata = _task_metadata(CollectionConfig(), "instructions.json")
    assert CollectionConfig().output_dir == Path(
        "datasets/panda/blocks_blue_block_to_plate"
    )
    assert CollectionConfig(robot_uid="ur5e").output_dir == Path(
        "datasets/ur5e/blocks_blue_block_to_plate"
    )
    assert metadata["schema_version"] == "8.0"
    assert metadata["dataset_release_version"] == DATASET_RELEASE_VERSION
    assert metadata["generator"]["version"] == GENERATOR_VERSION
    assert metadata["generator"]["mujoco_version"]
    assert not any("tolerance_frame" in key for key in metadata["rotation_representation"])
    assert metadata["instruction_file"] == "instructions.json"
    assert metadata["frequency_hz"] == 10.0
    assert metadata["robot"]["joint_state_dimension"] == 7
    assert metadata["video"]["streams"]["main_rgb"] == "main_rgb.mp4"
    assert metadata["camera_calibration"]["main_rgb"]["intrinsics"]["fx"] > 0.0
    assert metadata["camera_calibration"]["wrist_rgb"]["nominal_pose_parent"]["parent_body"]
    assert "annotation" not in metadata
    assert metadata["tolerance_labels"] == tolerance_label_metadata()
    assert "tolerance_frame" not in json.dumps(metadata)
    assert metadata["phase_labels"]["release"] == "Release"
    assert metadata["collection"]["environment_randomization_probability"] == 0.0
    assert metadata["collection"]["seed_groups"]["environment"] == [
        "table", "front_camera", "lighting",
    ]
    assert metadata["controller"]["method"] == (
        "IPOPT constrained NLP with all six Cartesian axes Specific"
    )
    assert metadata["controller"]["max_iterations"] == 20
    assert "release_loss" in metadata["controller"]["objective_weights"]
    sqp_metadata = _task_metadata(CollectionConfig(
        scene="Open Pot Lid",
        task=OPEN_HANDLE_POT_LID_TASK,
    ), "instructions.json")
    assert sqp_metadata["controller"]["method"] == (
        "IPOPT constrained NLP with all six Cartesian axes Specific"
    )
    assert sqp_metadata["controller"]["max_iterations"] == 20
    assert "release_loss" in sqp_metadata["controller"]["objective_weights"]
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
