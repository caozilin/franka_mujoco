"""Read-only analysis of the frozen same-initialization joint-search experiment."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_joint_pre_post_t1_60 import best_row
from benchmark_paper_cbo import unpack
from benchmark_reduced_joint_init_t1_60 import gain_summary, speed_gain, time_totals
from benchmark_reduced_joint_scbo_sobol_60 import OUTPUT, verify_context, audit_state
from benchmark_stage_joint_search import read, sha


def prefix_at_time(rows, timings, n0, initial_seconds, budget_seconds):
    """Compare recorded prefixes only; never extrapolate unexecuted queries."""
    if budget_seconds < initial_seconds - 1e-9:
        raise ValueError('Time allowance must include common initial evaluations')
    elapsed, count = initial_seconds, 0
    for timing in timings:
        cost = sum(timing[k] for k in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds'))
        if elapsed + cost > budget_seconds + 1e-8:
            break
        elapsed += cost
        count += 1
    return dict(best=best_row(rows[:n0+count]), extra_queries=count, seconds=elapsed)


def analyze(output):
    manifest, summary, completion = (read(output/name) for name in
        ('manifest.json', 'summary.json', 'completion.json'))
    verify_context(manifest)
    if (not summary['complete'] or completion['manifest_sha256'] != sha(output/'manifest.json')
            or completion['summary_sha256'] != sha(output/'summary.json')):
        raise ValueError('Require completed unmodified experiment')
    methods, cases, grouped = ('t1', 'scbo', 'sobol'), [], defaultdict(list)
    raw_count, physics_steps, alarms = 0, 0, []
    gp_fit_count, restart_queries = 0, 0
    by_case = {r['case']: r for r in summary['cases']}
    for case in manifest['cases']:
        r = by_case[case['case']]
        root, n0 = output/'cases'/case['case'], len(case['history'])
        if read(root/'report.json') != r:
            raise ValueError('Changed combined case report')
        audit_path = root/'oracle_audit.json'
        if sha(audit_path) != r['oracle_audit_sha256']:
            raise ValueError('Changed oracle audit')
        audit = read(audit_path)
        if not audit['matched'] or len(audit['records']) != n0+1:
            raise ValueError('Missing initial or T1 best validation')
        for a in audit['records']:
            if sha(a['source_path']) != a['source_sha256'] or sha(a['current_path']) != a['current_sha256']:
                raise ValueError('Changed audit trajectory')
        saved_t1 = read(case['t1_search_path'])
        rows = dict(t1=unpack(saved_t1['state'])['observations'])
        times = dict(t1=saved_t1['query_timings'][n0:])
        totals = dict(t1=case['t1']['timings'])
        scbo_state = None
        for method in methods[1:]:
            report = r['methods'][method]
            if (read(root/method/'report.json') != report
                    or sha(root/method/'search.json') != report['search_sha256']):
                raise ValueError('Changed method result')
            saved = read(root/method/'search.json')
            state = unpack(saved['state'])
            if method == 'scbo':
                scbo_state = state
            audit_state(state, case, method, 16)
            rows[method], times[method] = state['observations'], saved['query_timings']
            initial = time_totals(case['initial_timings'])
            additional = time_totals(times[method])
            totals[method] = {k: initial[k]+additional[k] for k in initial}
            if totals[method]['total_seconds'] != report['total_search_seconds']:
                raise ValueError('Changed total method time')
            for d in state['diagnostics']:
                gp_fit_count += len(d.get('gp_fits', {}))
                restart_queries += int(bool(d.get('restart_design')))
                for model, fit in d.get('gp_fits', {}).items():
                    if not fit['success']:
                        alarms.append(dict(case=case['case'], method=method,
                            after_queries=d['after_queries'], model=model, fit=fit))
        # Read all newly generated raw trials, including separate audit files.
        for path in root.rglob('trial.json'):
            trial = read(path)
            steps = trial['result']['evaluation']['physics_steps']
            physics_steps += steps
            raw_count += 1
            if steps:
                raise ValueError('Unexpected physics step in annotation')
        bests = {m: best_row(rows[m]) for m in methods}
        active = np.flatnonzero(case['design']['maximum_caps_deg'])
        target = np.array(bests['t1']['actual_pre_caps_deg'] + bests['t1']['actual_post_caps_deg'])[active]/30.
        regions = [d for d in scbo_state['diagnostics'] if not d.get('restart_design')]
        target_in_regions = [bool(np.all(target >= np.array(d['lower'])-1e-12)
            and np.all(target <= np.array(d['upper'])+1e-12)) for d in regions]
        pool = min(bests.values(), key=lambda b: b['velocity_rad_s'])
        initial_seconds = time_totals(case['initial_timings'])['total_seconds']
        allowance = min(totals['t1']['total_seconds'], totals['scbo']['total_seconds'])
        paired_time = {m: prefix_at_time(rows[m], times[m], n0, initial_seconds, allowance)
            for m in ('t1', 'scbo')}
        item = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
            dimensions=case['design']['effective_dimensions'], initial_queries=n0,
            bests=bests, pooled_observed_best=pool,
            loss_vs_pooled_observed_pct={m: -speed_gain(pool, bests[m]) for m in methods},
            gains_vs_t1_pct={m: speed_gain(bests['t1'], bests[m]) for m in methods[1:]},
            timings=totals, same_recorded_time_allowance_seconds=allowance,
            t1_selected_box_inside_first_scbo_region=target_in_regions[0],
            t1_selected_box_inside_any_scbo_region=any(target_in_regions),
            same_recorded_time_prefixes=paired_time,
            same_recorded_time_scbo_gain_pct=speed_gain(paired_time['t1']['best'], paired_time['scbo']['best']))
        cases.append(item)
        grouped[('task', case['task_id'])].append(item)
        grouped[('dimensions', str(item['dimensions']))].append(item)
    result = dict(cases=len(cases), raw_trial_count=raw_count, physics_steps=physics_steps,
        finite_gp_fit_warnings=alarms, gp_fit_count=gp_fit_count,
        counted_restart_queries=restart_queries,
        methods={m: dict(
            loss_vs_pooled_observed_pct=dict(mean=mean(r['loss_vs_pooled_observed_pct'][m] for r in cases),
                median=median(r['loss_vs_pooled_observed_pct'][m] for r in cases),
                maximum=max(r['loss_vs_pooled_observed_pct'][m] for r in cases),
                within_point1=sum(r['loss_vs_pooled_observed_pct'][m] <= .1 for r in cases)),
            mean_total_timings={k: mean(r['timings'][m][k] for r in cases) for k in cases[0]['timings'][m]})
            for m in methods},
        same_recorded_time_scbo_vs_t1=dict(
            gains=gain_summary([r['same_recorded_time_scbo_gain_pct'] for r in cases]),
            mean_allowance_seconds=mean(r['same_recorded_time_allowance_seconds'] for r in cases),
            mean_extra_queries={m: mean(r['same_recorded_time_prefixes'][m]['extra_queries'] for r in cases)
                for m in ('t1', 'scbo')},
            caveat='historical T1 timing, recorded prefixes only; not a concurrent paired wall-time benchmark'),
        groups=[dict(group_type=kind, group=value, cases=len(rs),
            gains_vs_t1={m: gain_summary([r['gains_vs_t1_pct'][m] for r in rs]) for m in methods[1:]})
            for (kind, value), rs in sorted(grouped.items())],
        largest_losses_vs_t1={m: sorted(cases, key=lambda r: r['gains_vs_t1_pct'][m])[:10]
            for m in methods[1:]},
        largest_gains_vs_t1={m: sorted(cases, key=lambda r: r['gains_vs_t1_pct'][m], reverse=True)[:10]
            for m in methods[1:]},
        per_case=cases, manifest_sha256=sha(output/'manifest.json'),
        summary_sha256=sha(output/'summary.json'), analysis_code_sha256=sha(__file__))
    write_json(output/'analysis.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    result = analyze(parser.parse_args().output)
    import json
    print(json.dumps(dict(cases=result['cases'], methods=result['methods'],
        raw_trials=result['raw_trial_count'], gp_fit_warnings=len(result['finite_gp_fit_warnings'])), ensure_ascii=False))
