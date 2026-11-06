from copy import deepcopy

import pytest

from audit_franka_dsp_resume import prefix_state


def test_prefix_keeps_initial_normalization_and_never_includes_future_rows():
    state = dict(initial_queries=2, observations=list(range(7)),
        diagnostics=list(range(5)), normalization=dict(scale=3), configuration=dict(seed=5))
    original = deepcopy(state)
    saved = prefix_state(state, 3)
    assert saved['observations'] == list(range(5))
    assert saved['diagnostics'] == list(range(3))
    assert saved['normalization'] == state['normalization']
    saved['normalization']['scale'] = 8
    assert state == original
    assert prefix_state(state, 0)['observations'] == [0, 1]
    for extra in (-1, 5, 6):
        with pytest.raises(ValueError):
            prefix_state(state, extra)
