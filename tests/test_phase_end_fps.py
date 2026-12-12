import pytest

from tasktol.tolerance.phase_end_fps import (
    PHASE_END_FIELD,
    PHASE_SAMPLE_COUNTS_FIELD,
    order_phase_end_fps,
    phase_end_release_vector,
)


def evaluation():
    return {
        PHASE_END_FIELD: [
            {"subtask_index": 0, "pregrasp": [1.0, -2.0, 0.0],
             "postgrasp": [-3.0, 4.0, 5.0]},
            {"subtask_index": 1, "pregrasp": [6.0, 0.0, -7.0],
             "postgrasp": [8.0, -9.0, 10.0]},
        ],
        PHASE_SAMPLE_COUNTS_FIELD: [
            {"subtask_index": 0, "pregrasp": 4, "postgrasp": 3},
            {"subtask_index": 1, "pregrasp": 2, "postgrasp": 1},
        ],
    }


def test_phase_end_vector_keeps_signed_axes_and_subtask_phase_order():
    vector = phase_end_release_vector(evaluation(), [0, 1])
    assert vector == (1.0, -2.0, 0.0, -3.0, 4.0, 5.0,
                      6.0, 0.0, -7.0, 8.0, -9.0, 10.0)


def test_phase_end_vector_rejects_missing_or_invalid_observations():
    data = evaluation()
    del data[PHASE_END_FIELD]
    with pytest.raises(ValueError, match="stage extrema cannot replace"):
        phase_end_release_vector(data)

    data = evaluation()
    data[PHASE_SAMPLE_COUNTS_FIELD][1]["postgrasp"] = 0
    with pytest.raises(ValueError, match="no valid control samples"):
        phase_end_release_vector(data)

    data = evaluation()
    data[PHASE_END_FIELD][0]["pregrasp"][1] = 30.1
    with pytest.raises(ValueError, match="within"):
        phase_end_release_vector(data)


def test_fps_is_origin_anchored_deterministic_and_filters_strictly_below_two():
    vectors = {
        4: [10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2: [-10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        7: [0.0, 10.0, 0.0, 0.0, 0.0, 0.0],
        9: [1.999, 0.0, 0.0, 0.0, 0.0, 0.0],
        11: [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    assert order_phase_end_fps(vectors) == [2, 4, 7, 11]
    assert order_phase_end_fps(dict(reversed(list(vectors.items())))) == [2, 4, 7, 11]


def test_empty_or_strict_candidate_pool_has_no_tolerance_seeds():
    assert order_phase_end_fps({}) == []
    assert order_phase_end_fps({3: [0.0] * 6, 8: [1.0] * 6}) == []


def test_fps_rejects_mixed_dimensions_and_invalid_vectors():
    with pytest.raises(ValueError, match="same dimension"):
        order_phase_end_fps({1: [2.0, 0.0], 2: [3.0]})
    with pytest.raises(ValueError, match="finite"):
        order_phase_end_fps({1: [float("nan")]})
    with pytest.raises(ValueError, match="within"):
        order_phase_end_fps({1: [30.1]})
