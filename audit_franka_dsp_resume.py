"""Replay GP-only selection from historical prefixes; zero oracle queries."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from tasktol.data.collector import _atomic_write_json


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT/'analysis_results/franka_50_nominal_dsp_joint32_20261026'
CASES = (
    ('geometry_plate_ball', 0),
    ('close_handle_pot_lid', 0),
    ('wipe_whiteboard', 0),
    ('round_handle_pot_pear_sequence', 1),
    ('stack_yellow_red_purple', 1),
)


def prefix_state(state, extra):
    initial = state['initial_queries']
    if not 0 <= extra < len(state['observations'])-initial:
        raise ValueError('Need an existing future query for a valid historical prefix')
    saved = deepcopy(state)
    saved['observations'] = saved['observations'][:initial+extra]
    saved['diagnostics'] = saved['diagnostics'][:extra]
    return saved


def replay(state, extra):
    from literature_botorch_search import LiteratureJointSearch
    saved = prefix_state(state, extra)
    configuration = saved['configuration']
    initial = saved['initial_queries']
    search = LiteratureJointSearch(configuration['maximum'], configuration['seed'],
        saved['observations'][:initial], state=saved, profile='dsp',
        fit_maxiter=configuration['fit_maxiter'], sobol_points=configuration['sobol_points'],
        restarts=configuration['restarts'], optimizer_maxiter=configuration['optimizer_maxiter'],
        clearance_m=configuration['clearance_m'],
        clearance_strict=configuration.get('clearance_comparison') == '>')
    candidate = search.ask()
    original = state['observations'][initial+extra]
    expected = original['actual_pre_caps_deg']+original['actual_post_caps_deg']
    result = dict(prefix_extra=extra, training_queries=initial+extra,
        next_query_extra=extra+1, candidate=candidate, expected=expected,
        coordinates_bitwise_equal=candidate == expected,
        timing=search.last_timing)
    if candidate != expected:
        raise AssertionError(result)
    return result


def main():
    import torch
    from threadpoolctl import threadpool_limits
    import botorch_joint_search as engine
    from recover_dsp_random_fit import retry_factory
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    trace, checks = [], []
    with threadpool_limits(limits=1), \
         patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('No extra oracle queries')), \
         patch.object(engine, 'fit_gpytorch_mll', retry_factory(engine.fit_gpytorch_mll, trace)):
        for task, subtask in CASES:
            directory = args.output/'cases'/task/'episode_0000_seed_0'/f'subtask_{subtask:02d}'
            state = json.loads((directory/'checkpoint.json').read_text())['state']
            for extra in (0, 16, 31):
                checks.append(dict(task=task, subtask=subtask, **replay(state, extra)))
    result = dict(complete=True, scope='GP-only deterministic prefix restoration; no extra rollout',
        oracle_queries_added=0, checked_cases=len(CASES), next_query_checks=len(checks),
        all_coordinates_bitwise_equal=all(c['coordinates_bitwise_equal'] for c in checks),
        checks=checks, fit_attempts=trace)
    _atomic_write_json(args.output/'resume_reproducibility_audit.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('checks', 'fit_attempts')}))


if __name__ == '__main__':
    main()
