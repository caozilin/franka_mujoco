"""Deterministic seed ordering from signed phase-end release vectors."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


PHASE_END_FIELD = "sqp_subtask_stage_final_release_deg"
PHASE_SAMPLE_COUNTS_FIELD = "sqp_subtask_stage_release_sample_counts"
STAGES = ("pregrasp", "postgrasp")
DEFAULT_MIN_COMPONENT_DEG = 2.0


def phase_end_release_vector(
    evaluation: Mapping[str, object],
    expected_subtask_indices: Sequence[int] | None = None,
) -> tuple[float, ...]:
    """Return APP/EXEC signed offsets in subtask order, without normalization."""
    rows = evaluation.get(PHASE_END_FIELD)
    counts = evaluation.get(PHASE_SAMPLE_COUNTS_FIELD)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Missing {PHASE_END_FIELD}; stage extrema cannot replace it")
    if not isinstance(counts, list):
        raise ValueError(f"Missing {PHASE_SAMPLE_COUNTS_FIELD}")

    by_index = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Phase-end rows must be objects")
        index = row.get("subtask_index")
        if type(index) is not int or index < 0 or index in by_index:
            raise ValueError("Phase-end rows need unique nonnegative subtask indices")
        by_index[index] = row

    counts_by_index = {}
    for row in counts:
        if not isinstance(row, Mapping):
            raise ValueError("Phase sample-count rows must be objects")
        index = row.get("subtask_index")
        if type(index) is not int or index < 0 or index in counts_by_index:
            raise ValueError("Phase sample-count rows need unique nonnegative subtask indices")
        counts_by_index[index] = row

    indices = (tuple(expected_subtask_indices) if expected_subtask_indices is not None
               else tuple(sorted(by_index)))
    if (not indices or any(type(index) is not int or index < 0 for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Expected subtask indices must be nonempty and unique")
    if set(indices) != set(by_index) or set(indices) != set(counts_by_index):
        raise ValueError("Phase-end rows do not match the expected subtasks")

    vector = []
    for index in indices:
        row = by_index[index]
        count_row = counts_by_index[index]
        for stage in STAGES:
            sample_count = count_row.get(stage)
            if type(sample_count) is not int or sample_count <= 0:
                raise ValueError(f"Subtask {index} {stage} has no valid control samples")
            values = row.get(stage)
            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ValueError(f"Subtask {index} {stage} must contain a signed three-vector")
            for value in values:
                angle = float(value)
                if not math.isfinite(angle) or abs(angle) > 30.0 + 1e-9:
                    raise ValueError("Phase-end offsets must be finite and within +/-30 degrees")
                vector.append(angle)
    return tuple(vector)


def order_phase_end_fps(
    vectors_by_seed: Mapping[int, Sequence[float]],
    *,
    min_component_deg: float = DEFAULT_MIN_COMPONENT_DEG,
) -> list[int]:
    """Order eligible seeds by Euclidean FPS anchored at the zero vector."""
    threshold = float(min_component_deg)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("min_component_deg must be a finite nonnegative value")

    vectors = {}
    dimension = None
    for seed, values in vectors_by_seed.items():
        if type(seed) is not int or seed < 0:
            raise ValueError("Seeds must be nonnegative integers")
        vector = tuple(float(value) for value in values)
        if (not vector or any(not math.isfinite(value) or abs(value) > 30.0 + 1e-9
                              for value in vector)):
            raise ValueError("Release vectors must be finite and within +/-30 degrees")
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ValueError("All release vectors must have the same dimension")
        vectors[seed] = vector

    remaining = {
        seed for seed, vector in vectors.items()
        if max(abs(value) for value in vector) >= threshold
    }
    if not remaining:
        return []

    nearest = {
        seed: math.sqrt(sum(value * value for value in vectors[seed]))
        for seed in remaining
    }
    order = []
    while remaining:
        # Seed order resolves exact distance ties independently of input order.
        selected = min(remaining, key=lambda seed: (-nearest[seed], seed))
        remaining.remove(selected)
        order.append(selected)
        chosen = vectors[selected]
        for seed in remaining:
            distance = math.sqrt(sum(
                (left - right) ** 2
                for left, right in zip(vectors[seed], chosen)
            ))
            nearest[seed] = min(nearest[seed], distance)
    return order
