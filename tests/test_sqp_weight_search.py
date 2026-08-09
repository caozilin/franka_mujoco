from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tasktol.analysis.sqp_weight_search import (
    DEFAULT_MULTIPLIER_BOUNDS,
    latin_hypercube_candidates,
    load_task_config,
    release_retention_ratio,
)


def test_log_latin_hypercube_candidates_are_bounded_and_reproducible() -> None:
    first = latin_hypercube_candidates(8, 17)
    second = latin_hypercube_candidates(8, 17)
    assert first == second
    assert first[0].candidate_id == "default"
    assert first[0].multipliers == (1.0, 1.0, 1.0, 1.0)
    assert len(first) == 9
    for candidate in first[1:]:
        for multiplier, (lower, upper) in zip(
            candidate.multipliers, DEFAULT_MULTIPLIER_BOUNDS, strict=True,
        ):
            assert lower <= multiplier <= upper


def test_stage_endpoint_release_retention_uses_signed_active_axes() -> None:
    baseline = {"stage_endpoint_release_deg": {
        "pregrasp": [10.0, -20.0, 99.0],
        "postgrasp": [99.0, 99.0, 30.0],
    }}
    candidate = {"stage_endpoint_release_deg": {
        "pregrasp": [8.0, -16.0, -99.0],
        "postgrasp": [-99.0, -99.0, 24.0],
    }}
    masks = ((1, 1, 0), (0, 0, 1))
    assert np.isclose(
        release_retention_ratio(baseline, candidate, masks), 0.8,
    )
    reversed_candidate = {"stage_endpoint_release_deg": {
        "pregrasp": [-8.0, 16.0, 0.0],
        "postgrasp": [0.0, 0.0, -24.0],
    }}
    assert release_retention_ratio(
        baseline, reversed_candidate, masks,
    ) == 0.0


def test_load_task_config_reads_existing_annotation_contract(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path / "panda" / "geometry_plate_ball"
        / "geometry_plate_ball" / "tolerance_annotation.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "stage_rotation_masks": {
            "pregrasp": [1, 1, 1],
            "postgrasp": [1, 1, 1],
        },
        "sqp_stage_negative_limits_deg": [[10, 20, 30], [5, 6, 7]],
        "sqp_stage_positive_limits_deg": [[11, 21, 31], [8, 9, 10]],
    }), encoding="utf-8")
    config = load_task_config(
        "geometry_plate_ball", "geometry_plate_ball", "panda", tmp_path,
    )
    assert config.runtime_scene == "Geometry Plate - Ball"
    assert config.masks == ((1, 1, 1), (1, 1, 1))
    assert config.negative_limits_deg[0] == (10.0, 20.0, 30.0)


def test_load_task_config_discovers_legacy_runtime_named_annotation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "panda" / "fruit_receptacles_banana_plate" / (
        "tolerance_annotation.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "scene": "Fruit Receptacles",
        "task": "Banana -> plate",
        "stage_rotation_masks": {
            "pregrasp": [1, 1, 0],
            "postgrasp": [1, 1, 1],
        },
        "sqp_stage_negative_limits_deg": [[10, 20, 0], [5, 6, 7]],
        "sqp_stage_positive_limits_deg": [[11, 21, 0], [8, 9, 10]],
    }), encoding="utf-8")
    config = load_task_config(
        "fruit_receptacles", "banana_to_plate", "panda", tmp_path,
    )
    assert Path(config.annotation_path) == path
    assert config.masks == ((1, 1, 0), (1, 1, 1))
