from copy import deepcopy
from pathlib import Path

import pytest

from benchmark_dsp_full_initialization import initial_history
from benchmark_joint_pre_post_t1_60 import joint_initial_design


def test_full_history_imports_only_initialization_and_reindexes():
    maximum = [30.]*4+[0.]*6+[30.]*2
    design = joint_initial_design(maximum[:6], maximum[6:])
    rows = [dict(index=99-i, query_index=i, pre_caps_deg=p,
        actual_pre_caps_deg=p[:6], actual_post_caps_deg=p[6:])
        for i, p in enumerate(design['initial_caps_deg'])]
    saved = dict(state=dict(observations=rows+[dict(adaptive='must not import')]))
    before = deepcopy(saved)
    result, history = initial_history(saved, maximum)
    assert result == design and len(history) == 24
    assert [r['index'] for r in history] == list(range(24))
    assert saved == before


def test_wrong_initial_order_rejected():
    maximum = [30.]*12
    design = joint_initial_design(maximum[:6], maximum[6:])
    saved = dict(state=dict(observations=[dict(pre_caps_deg=p)
        for p in reversed(design['initial_caps_deg'])]))
    with pytest.raises(ValueError, match='initial prefix'):
        initial_history(saved, maximum)


def test_experiment_reuses_worker_without_new_backend_loop():
    source = Path('benchmark_dsp_full_initialization.py').read_text()
    assert 'report = literature.run_case((case, manifest, str(OUTPUT)))' in source
    assert 'run_counterfactual_trial(' not in source
    assert '_setup_trial(' not in source
