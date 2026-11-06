"""Paired timing and bit-identity validation; no new robot rollout.

Recompute every original ask before exposing that query's frozen real feedback.
Any coordinate/state disagreement fails closed. Both methods keep the full T1
model, MCMC, warping, initializer, candidate optimizer and random streams.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import os
from pathlib import Path
from statistics import mean
import time

from tasktol.data.annotation_io import write_json
from benchmark_botorch_joint import (BASELINE_COMMIT, PILOT, SOURCE,
    verify_historical_context)
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import digest, read, sha
from continuous_t1_search import ContinuousPrePostT1Search
from exact_t1_acceleration import MemoizedPrePostT1Search

OUTPUT = Path('analysis_results/exact_t1_memoization_20261022')


def make_search(method, case, settings, state=None):
    cls = ContinuousPrePostT1Search if method == 'original' else MemoizedPrePostT1Search
    return cls(case['design']['maximum_caps_deg'], case['source_case']['search_seed'],
        initial_caps=case['design']['initial_caps_deg'], state=state, cache=Path(settings['cache']),
        **{k: settings[k] for k in ('burnin', 'mcmc_iters', 'sobol_points',
            'restarts', 'optimizer_maxiter', 'duplicate_tolerance')})


def tell_frozen(search, caps, source):
    search.tell_outcome(caps, source)
    # Keep algorithm-created indices/acquisition values. Only physical feedback
    # and provenance are imported after exact-coordinate validation.
    search.state['observations'][-1].update({k: deepcopy(v) for k, v in source.items()
        if k not in ('index', 'pre_caps_deg', 'acquisition', 'probability_feasible', 'query_index')})
    search.state['observations'][-1]['query_index'] = len(search.state['observations'])-1


def prepare(source, output, names, methods):
    old = read(source/'manifest.json')
    verify_historical_context(old, source)
    lookup = {c['case']: c for c in old['cases']}
    if len(names) != len(set(names)) or any(n not in lookup for n in names):
        raise ValueError('Unknown/duplicate case selection')
    paths = (__file__, 'exact_t1_acceleration.py', 'benchmark_botorch_joint.py',
        'uv.lock', 'continuous_t1_search.py', 'benchmark_paper_cbo.py',
        'benchmark_three_model_cbo.py', 'benchmark_three_model_uncensored.py')
    manifest = dict(cases=[lookup[n] for n in names], methods=methods, source=str(source.resolve()),
        settings=old['settings'], baseline_commit=BASELINE_COMMIT,
        code_sha256={p: sha(p) for p in paths}, source_manifest_sha256=sha(source/'manifest.json'),
        oracle='frozen formal-backend feedback; exact next coordinate required before lookup',
        new_physical_evaluations=0, no_future_data=True,
        method='per-ask bounded exact CDF memoization; unchanged T1 posterior and RNG')
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify(manifest):
    if (sha(Path(manifest['source'])/'manifest.json') != manifest['source_manifest_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())):
        raise ValueError('Changed paired replay source/code')


def run_method(method, case, manifest, root):
    target = unpack(read(case['t1_search_path'])['state'])
    expected_rows = target['observations']
    checkpoint = root/method/'search.json'
    identity = digest(dict(case=case, method=method, source=case['t1_search_sha256'],
        settings=manifest['settings'], code=manifest['code_sha256']))
    saved = read(checkpoint) if checkpoint.exists() else None
    if saved and saved['identity_sha256'] != identity:
        raise ValueError('Changed replay checkpoint')
    search = make_search(method, case, manifest['settings'], unpack(saved['state']) if saved else None)
    timings = saved['timings'] if saved else []
    n0 = len(case['history'])
    for frozen in expected_rows[len(search.state['observations']):]:
        i = len(search.state['observations'])
        caps = search.ask()
        if caps != frozen['pre_caps_deg']:
            raise ValueError(f'{method} {case["case"]} query{i}: coordinate mismatch; no feedback exposed')
        if sha(frozen['raw_trial_path']) != frozen['raw_trial_sha256']:
            raise ValueError('Changed physical feedback')
        tell_frozen(search, caps, frozen)
        if search.state['observations'][-1] != frozen:
            raise ValueError(f'{method} query{i}: exact observation mismatch')
        timings.append(dict(query=i, initialization=i < n0, **search.last_timing,
            cache=getattr(search, 'last_cache_statistics', None)))
        write_json(checkpoint, dict(identity_sha256=identity, state=pack(search.state), timings=timings))
        if i >= n0 and (i-n0+1) % 4 == 0:
            print(json.dumps(dict(event='progress', case=case['case'], method=method, extra=i-n0+1)), flush=True)
    if pack(search.state) != pack(target):
        different = [k for k in target if pack(search.state.get(k)) != pack(target[k])]
        raise ValueError(f'Final inference/checkpoint mismatch: {different}')
    extra = timings[n0:]
    totals = {k: sum(t[k] for t in extra) for k in ('fit_seconds', 'acquisition_seconds')}
    totals['total_seconds'] = sum(totals.values())
    report = dict(case=case['case'], method=method, complete=True, queries=len(timings),
        extra_queries=len(extra), exact_coordinates=True, exact_final_state=True,
        best=best_row(search.state['observations']), initial_queries=n0,
        timing=totals, cache_totals={k: sum((t['cache'] or {}).get(k, 0) for t in extra)
            for k in ('hits', 'misses', 'skipped', 'evictions')},
        source_state_sha256=digest(pack(target)), current_state_sha256=digest(pack(search.state)),
        checkpoint_sha256=sha(checkpoint))
    write_json(root/method/'report.json', report)
    return report


def run_case(job):
    from threadpoolctl import threadpool_limits
    _limit = threadpool_limits(1)
    case, manifest, output = job
    verify(manifest)
    if sha(case['t1_search_path']) != case['t1_search_sha256']:
        raise ValueError('Changed frozen T1 state')
    methods = manifest['methods']
    order = methods if stable_seed(case['case'], 'paired_order') % 2 else methods[::-1]
    print(json.dumps(dict(event='start', case=case['case'], order=order)), flush=True)
    root = Path(output)/'cases'/case['case']
    results = {m: run_method(m, case, manifest, root) for m in order}
    verify(manifest)
    result = dict(case=case['case'], complete=True, methods=results)
    if len(results) == 2:
        a, b = results['original'], results['memoized']
        result['speedup'] = a['timing']['total_seconds']/b['timing']['total_seconds']
        result['time_reduction_pct'] = (1-1/result['speedup'])*100
    write_json(root/'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--cases', nargs='+', default=list(PILOT))
    parser.add_argument('--all-cases', action='store_true')
    parser.add_argument('--methods', nargs='+', choices=('original', 'memoized'), default=['original', 'memoized'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.methods)) != len(args.methods):
        parser.error('Positive workers and distinct methods required')
    os.environ.update(_THREAD_ENV)
    names = ([c['case'] for c in read(args.source/'manifest.json')['cases']] if args.all_cases else args.cases)
    manifest = prepare(args.source.resolve(), args.output.resolve(), names, args.methods)
    reports, errors, start = [], [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, (c, manifest, str(args.output.resolve()))): c['case'] for c in manifest['cases']}
        for future in as_completed(jobs):
            try:
                reports.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=jobs[future], error=str(error), traceback=traceback.format_exc()))
            summary = dict(complete=len(reports) == len(jobs) and not errors,
                cases=sorted(reports, key=lambda r: r['case']), errors=errors, wall_seconds=time.monotonic()-start,
                mean_timings={m: {k: mean(r['methods'][m]['timing'][k] for r in reports) if reports else None
                    for k in ('fit_seconds', 'acquisition_seconds', 'total_seconds')} for m in args.methods})
            write_json(args.output/'summary.json', summary)
    if errors:
        raise SystemExit('Exact replay failed; inspect summary; do not import mismatched feedback')
    write_json(args.output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json')))


if __name__ == '__main__':
    main()
