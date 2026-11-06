"""Remeasure anomalous DSP asks without any new trajectory execution.

Keep original wall times intact. Reveal no future feedback: reconstruct each
exact historical prefix, recompute ask and require bit-identical coordinates.
Run from the frozen backend worktree, like the budget-extension experiment.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_botorch_joint import verify_context
from benchmark_paper_cbo import stable_seed
from benchmark_stage_joint_search import digest, read, sha
from literature_botorch_search import LiteratureJointSearch


def prefix_before_query(saved, extra_query):
    if not 1 <= extra_query <= len(saved['query_timings']):
        raise ValueError('Invalid adaptive query')
    state = deepcopy(saved['state'])
    count = state['initial_queries']+extra_query-1
    expected = LiteratureJointSearch.coordinates(state['observations'][count])
    state['observations'] = state['observations'][:count]
    state['diagnostics'] = state['diagnostics'][:extra_query-1]
    return state, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--threshold-seconds', type=float, default=30.)
    args = parser.parse_args()
    if args.threshold_seconds <= 0:
        parser.error('Positive spike threshold required')
    import torch
    from threadpoolctl import threadpool_limits
    limits = threadpool_limits(1)
    torch.set_num_threads(1)
    root = args.root.resolve()
    manifest, summary, completion = (read(root/p) for p in
        ('manifest.json', 'summary.json', 'completion.json'))
    verify_context(manifest)
    if (not summary['complete'] or summary['errors']
            or completion['manifest_sha256'] != sha(root/'manifest.json')
            or completion['summary_sha256'] != sha(root/'summary.json')):
        raise ValueError('Require complete intact extension')
    records = []
    for case in manifest['cases']:
        checkpoint = root/'cases'/case['case']/'search.json'
        saved = read(checkpoint)
        for i, timing in enumerate(saved['query_timings'], start=1):
            if timing['fit_seconds']+timing['acquisition_seconds'] <= args.threshold_seconds:
                continue
            prefix, expected = prefix_before_query(saved, i)
            prefix_hash = digest(prefix)
            search = LiteratureJointSearch(case['design']['maximum_caps_deg'],
                stable_seed(case['source_case']['search_seed'], 'botorch_joint_v1'),
                case['history'], state=prefix, profile='dsp', **manifest['policy'])
            actual = search.ask()
            if actual != expected:
                raise ValueError(f'Remeasurement query changed: {case["case"]} #{i}')
            records.append(dict(case=case['case'], extra_query=i, original_timing=timing,
                remeasured_timing=search.last_timing, exact_coordinates=True,
                prefix_sha256=prefix_hash, checkpoint_sha256=sha(checkpoint)))
            print(case['case'], i, 'exact; remeasured', search.last_timing, flush=True)
    verify_context(manifest)
    write_json(root/'timing_spike_replay.json', dict(complete=True,
        threshold_seconds=args.threshold_seconds, records=records,
        new_trajectory_evaluations=0, summary_sha256=sha(root/'summary.json'),
        manifest_sha256=sha(root/'manifest.json'), replay_script_sha256=sha(__file__),
        interpretation='separate no-stall ask remeasurements; original times retained; not a paired whole-experiment timing'))


if __name__ == '__main__':
    main()
