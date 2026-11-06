from copy import deepcopy

import pytest

pytest.importorskip('botorch')
from replay_dsp_timing_spikes import prefix_before_query
from tests.test_dsp_budget_extension import saved_state


def test_timing_replay_exposes_only_history_before_ask():
    saved = saved_state(48)
    before = deepcopy(saved)
    prefix, expected = prefix_before_query(saved, 32)
    assert len(prefix['observations']) == 32  # one initial + 31 adaptive
    assert len(prefix['diagnostics']) == 31
    assert expected == saved['state']['observations'][32]['actual_pre_caps_deg']+[0.]*6
    assert saved == before
    prefix['normalization']['velocity_scale'] = 100.
    assert saved == before


@pytest.mark.parametrize('index', [0, 49])
def test_invalid_timing_query_rejected(index):
    with pytest.raises(ValueError, match='Invalid'):
        prefix_before_query(saved_state(), index)
