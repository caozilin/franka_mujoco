"""Continue the frozen DSP extra16 prefixes to extra48; compare 16/32/48.

Reuse the unchanged literature worker and formal evaluator. No old T1 adaptive
feedback enters the model. Original completed cohorts are never modified.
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
import benchmark_botorch_joint as shared
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row
import benchmark_literature_botorch as literature
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_reduced_joint_init_t1_60 import speed_gain, time_totals
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha

SOURCES = dict(
    diagnostic='analysis_results/botorch_dsp_pilot_20261023',
    taskwise='analysis_results/botorch_dsp_holdout10_20261023',
    difficult='analysis_results/botorch_dsp_hard10_20261023')
OUTPUT = Path('analysis_results/botorch_dsp_23_extra48_20261023')
PROTOCOL = Path('experiment_records/2026-10-23_dsp_budget_extension/protocol_zh.md')
BUDGETS = (16, 32, 48)


def verify(manifest):
    shared.verify_context(manifest)
    for path, expected in manifest['continuation_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Changed frozen DSP continuation source')


def prepare(output):
    cases, prefixes, frozen, base = [], {}, {}, None
    for group, path in SOURCES.items():
        root = Path(path).resolve()
        old, completion, summary = (read(root/p) for p in
            ('manifest.json', 'completion.json', 'summary.json'))
        shared.verify_context(old)
        if (not summary['complete'] or summary['errors']
                or old['settings']['model_profile'] != 'dsp'
                or old['settings']['additional_budget'] != 16
                or completion['manifest_sha256'] != sha(root/'manifest.json')
                or completion['summary_sha256'] != sha(root/'summary.json')):
            raise ValueError('Require intact completed DSP extra16 sources')
        if base is None:
            base = deepcopy(old)
        elif any(old[k] != base[k] for k in ('policy', 'settings', 'source', 'source_hashes')):
            raise ValueError('Different source model/search settings')
        for p in ('manifest.json', 'completion.json', 'summary.json'):
            frozen[str(root/p)] = sha(root/p)
        reports = {r['case']: r for r in summary['cases']}
        for case in old['cases']:
            name = case['case']
            if name in prefixes:
                raise ValueError('Duplicate extension case')
            report_path, search_path = (root/'cases'/name/p for p in ('report.json', 'search.json'))
            report, saved = read(report_path), read(search_path)
            if (report != reports[name] or report['search_sha256'] != sha(search_path)
                    or len(saved['query_timings']) != 16):
                raise ValueError('Changed DSP prefix checkpoint/report')
            cases.append(case)
            prefixes[name] = dict(group=group, search_path=str(search_path),
                report_path=str(report_path))
            for p in (report_path, search_path):
                frozen[str(p)] = sha(p)
    manifest = dict(base, cases=cases, settings=dict(base['settings'], additional_budget=48),
        continuation_prefixes=prefixes, continuation_sha256=frozen,
        evaluation_budgets=list(BUDGETS), prefix_policy='exact frozen DSP16 state and timings; continue ask/tell to48',
        reference_policy='old T1 extra16 is a quality/cost reference, never model feedback')
    manifest['code_sha256'].update({__file__: sha(__file__), str(PROTOCOL): sha(PROTOCOL)})
    immutable_json(output/'manifest.json', manifest)
    verify(manifest)
    return manifest


def seed_checkpoint(case, manifest, output):
    verify(manifest)
    old = read(manifest['continuation_prefixes'][case['case']]['search_path'])
    identity = digest(dict(case=case, settings=manifest['settings'],
        policy=manifest['policy'], code=manifest['code_sha256']))
    checkpoint = Path(output)/'cases'/case['case']/'search.json'
    if not checkpoint.exists():
        # Only the experiment-envelope identity changes for the larger budget;
        # the entire policy state and original query timings stay untouched.
        write_json(checkpoint, dict(configuration_sha256=identity,
            state=deepcopy(old['state']), query_timings=deepcopy(old['query_timings'])))
    saved = read(checkpoint)
    if saved['configuration_sha256'] != identity:
        raise ValueError('Changed extension resume identity')
    assert_prefix(saved, old)


def assert_prefix(saved, old):
    state, before = saved['state'], old['state']
    n = len(before['observations'])
    if (saved['query_timings'][:16] != old['query_timings']
            or state['observations'][:n] != before['observations']
            or state['diagnostics'][:16] != before['diagnostics']
            or any(state[k] != before[k] for k in ('configuration', 'initial_queries', 'normalization'))):
        raise ValueError('Extension changed original DSP16 prefix')


def budget_rows(case, saved):
    rows, timings = saved['state']['observations'], saved['query_timings']
    n0 = len(case['history'])
    baseline = best_row(rows[:n0+16])
    return [dict(extra_budget=b, best=best_row(rows[:n0+b]),
        tolerance_annotation=peak_annotation(best_row(rows[:n0+b])),
        velocity_change_vs_t1_16_pct=-speed_gain(case['t1']['best'], best_row(rows[:n0+b])),
        gain_vs_dsp16_pct=speed_gain(baseline, best_row(rows[:n0+b])),
        qualified_additional=sum(r['success'] for r in rows[n0:n0+b]),
        cumulative_timings=time_totals(timings[:b]),
        since16_timings=time_totals(timings[16:b]))
        for b in BUDGETS if len(timings) >= b]


def run_case(job):
    case, manifest, output = job
    seed_checkpoint(case, manifest, output)
    report = literature.run_case(job)
    saved = read(Path(output)/'cases'/case['case']/'search.json')
    assert_prefix(saved, read(manifest['continuation_prefixes'][case['case']]['search_path']))
    verify(manifest)
    comparison = dict(case=case['case'], group=manifest['continuation_prefixes'][case['case']]['group'],
        budgets=budget_rows(case, saved), search_sha256=report['search_sha256'])
    write_json(Path(output)/'cases'/case['case']/'budget_comparison.json', comparison)
    return dict(report=report, comparison=comparison)


def summarize(results):
    out = {}
    for b in BUDGETS:
        rows = [next(r for r in x['comparison']['budgets'] if r['extra_budget'] == b) for x in results]
        if not rows:
            continue
        changes = [r['velocity_change_vs_t1_16_pct'] for r in rows]
        out[str(b)] = dict(cases=len(rows), mean_velocity_change_vs_t1_16_pct=mean(changes),
            worst_velocity_change_vs_t1_16_pct=max(changes),
            better_by_more_than_0p1_pct=sum(v < -.1 for v in changes),
            worse_by_more_than_0p1_pct=sum(v > .1 for v in changes),
            mean_gain_vs_dsp16_pct=mean(r['gain_vs_dsp16_pct'] for r in rows),
            mean_model_seconds=mean(r['cumulative_timings']['fit_seconds']+
                r['cumulative_timings']['acquisition_seconds'] for r in rows),
            mean_feedback_seconds=mean(r['cumulative_timings']['feedback_seconds'] for r in rows),
            mean_total_seconds=mean(r['cumulative_timings']['total_seconds'] for r in rows))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Positive worker count required')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(output)
    if args.prepare_only:
        return
    if (output/'completion.json').exists():
        completion = read(output/'completion.json')
        if (completion['manifest_sha256'] != sha(output/'manifest.json')
                or completion['summary_sha256'] != sha(output/'summary.json')):
            raise ValueError('Changed completed extension')
        print(json.dumps(dict(event='already_complete')), flush=True)
        return
    results, errors, start = [], [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, (c, manifest, str(output))): c['case'] for c in manifest['cases']}
        for future in as_completed(jobs):
            try:
                results.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=jobs[future], error=str(error), traceback=traceback.format_exc()))
            summary = dict(complete=len(results) == len(jobs) and not errors, errors=errors,
                expected_cases=len(jobs), cases=sorted(results, key=lambda r: r['report']['case']),
                milestones=summarize(results), invocation_wall_seconds=time.monotonic()-start)
            write_json(output/'summary.json', summary)
    if errors:
        raise SystemExit('Extension failed; inspect summary; identical command resumes')
    verify(manifest)
    write_json(output/'completion.json', dict(cases=len(results),
        manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json')))


if __name__ == '__main__':
    main()
