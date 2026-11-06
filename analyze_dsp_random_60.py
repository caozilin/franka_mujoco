"""Independently audit the paired experiment and export tables and bootstrap CIs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_dsp_random_60 import (METRICS, OUTPUT, aggregate, audit, selected,
    summarize_pair, time_prefix)
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_stage_joint_search import read, sha


def bootstrap_mean(values, seed=20261023, repeats=10000):
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(len(values), size=(repeats, len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.quantile(samples, .025)),
        high=float(np.quantile(samples, .975)), repeats=repeats,
        scope='paired scene bootstrap; one fixed search RNG per case')


def analyze(root):
    manifest, summary, completion = (read(root/p) for p in
        ('manifest.json', 'summary.json', 'completion.json'))
    if (not summary['complete'] or len(summary['cases']) != 60
            or completion['manifest_sha256'] != sha(root/'manifest.json')
            or completion['summary_sha256'] != sha(root/'summary.json')):
        raise ValueError('Need intact completed 60-case experiment')
    lookup = {c['case']: c for c in manifest['cases']}
    reports = summary['cases']
    for p, expected in manifest.get('source_experiments', {}).items():
        if sha(p) != expected:
            raise ValueError('Changed source experiment')
    initial_count = dsp_count = random_count = 0
    for report in reports:
        case = lookup[report['case']]
        origin = manifest.get('report_origins', {}).get(report['case'])
        directory = Path(origin['directory']) if origin else root/'cases'/report['case']
        if origin and (sha(origin['manifest_path']) != origin['manifest_sha256']
                or sha(origin['report_path']) != origin['report_sha256']):
            raise ValueError('Changed per-case execution provenance')
        checkpoint = read(directory/'checkpoint.json')
        initial = read(directory/'common_initial.json')
        history = initial['observations']
        if (report != read(directory/'report.json')
                or report['checkpoint_sha256'] != sha(directory/'checkpoint.json')
                or report['common_initial_sha256'] != sha(directory/'common_initial.json')):
            raise ValueError('Changed per-case report/checkpoint')
        for old, new in zip(case['history'], history, strict=True):
            if old['pre_caps_deg'] != new['pre_caps_deg']:
                raise ValueError('Changed initial coordinates')
            equivalent_feedback(old, new)
        audit(checkpoint, case, history, final=True)
        n0 = len(history)
        dsp_rows = checkpoint['dsp_state']['observations']
        random_rows = checkpoint['random_rows']
        target = sum(t['query_seconds'] for t in checkpoint['dsp_timings'])
        count, elapsed = time_prefix(checkpoint['random_timings'], target)
        for condition, rows in (('same_budget', random_rows[:n0+32]),
                ('same_time', random_rows[:n0+count])):
            pair = report[condition]
            if any(pair['dsp'][k] != v for k, v in selected(dsp_rows).items()):
                raise ValueError('Changed DSP selection')
            if any(pair['random'][k] != v for k, v in selected(rows).items()):
                raise ValueError('Changed random selection or metrics')
            if pair['dsp_improvement_pct'] != summarize_pair(pair['dsp'], pair['random']):
                raise ValueError('Changed paired improvement')
        if (report['same_time']['random']['additional_queries'] != count
                or report['same_time']['random']['additional_seconds'] != elapsed
                or report['initial_seconds'] != sum(initial['feedback_seconds'])):
            raise ValueError('Incorrect time cutoff/initial cost')
        for method in ('dsp', 'random'):
            times = checkpoint[f'{method}_timings']
            for t in times:
                if t['query_seconds'] != t['selection_seconds']+t['feedback_seconds']+t['registration_seconds']:
                    raise ValueError('Incorrect query cost')
        initial_count += n0
        dsp_count += len(checkpoint['dsp_timings'])
        random_count += len(checkpoint['random_timings'])
    if aggregate(reports) != summary['comparison']:
        raise ValueError('Incorrect aggregate statistics')
    confidence = {condition: {metric: bootstrap_mean([
        r[condition]['dsp_improvement_pct'][metric] for r in reports
        if r[condition]['dsp_improvement_pct'] is not None
        and r[condition]['dsp_improvement_pct'][metric] is not None])
        for metric in METRICS} for condition in ('same_budget', 'same_time')}
    taskwise = {task: aggregate([r for r in reports if r['task_id'] == task])
        for task in sorted({r['task_id'] for r in reports})}
    initial_comparison = {condition: {method: dict(
        adaptive_best_cases=sum(r[condition][method]['best']['query_index'] >= r['initial_queries']
            for r in reports if r[condition][method]['best'] is not None),
        gain_over_initial_gt_0p1_cases=sum(
            100.*(1.-r[condition][method]['metrics']['velocity_rad_s'] /
                r['initial_best']['metrics']['velocity_rad_s']) > .1
            for r in reports if r[condition][method]['metrics'] is not None),
        mean_gain_over_initial_pct=mean(
            100.*(1.-r[condition][method]['metrics']['velocity_rad_s'] /
                r['initial_best']['metrics']['velocity_rad_s'])
            for r in reports if r[condition][method]['metrics'] is not None))
        for method in ('dsp', 'random')} for condition in ('same_budget', 'same_time')}
    result = dict(complete=True, cases=60, tasks=dict(Counter(r['task_id'] for r in reports)),
        physical_evaluations=dict(common_initial=initial_count, dsp=dsp_count, random=random_count,
            total=initial_count+dsp_count+random_count),
        summary_sha256=sha(root/'summary.json'), manifest_sha256=sha(root/'manifest.json'),
        confidence=confidence, taskwise=taskwise, initial_comparison=initial_comparison,
        random_time_queries=dict(min=min(r['same_time']['random']['additional_queries'] for r in reports),
            max=max(r['same_time']['random']['additional_queries'] for r in reports),
            mean=mean(r['same_time']['random']['additional_queries'] for r in reports)),
        warning_count=sum(r['warning_count'] for r in reports))
    write_json(root/'analysis.json', result)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=['case', 'task_id', 'seed', 'dimensions', 'condition',
        'method', 'initial_queries', 'additional_queries', 'total_queries', 'total_seconds',
        *METRICS, 'minimum_clearance_mm', 'pre_caps_deg', 'post_caps_deg'])
    writer.writeheader()
    for r in reports:
        for condition in ('same_budget', 'same_time'):
            for method in ('dsp', 'random'):
                p = r[condition][method]
                writer.writerow(dict(case=r['case'], task_id=r['task_id'], seed=r['seed'],
                    dimensions=r['dimensions'], condition=condition, method=method,
                    initial_queries=r['initial_queries'], additional_queries=p['additional_queries'],
                    total_queries=p['total_queries'], total_seconds=p['total_seconds'],
                    **(p['metrics'] or {m: None for m in METRICS}),
                    minimum_clearance_mm=p['best']['minimum_clearance_m']*1000 if p['best'] else None,
                    pre_caps_deg=json.dumps(p['best']['actual_pre_caps_deg']) if p['best'] else None,
                    post_caps_deg=json.dumps(p['best']['actual_post_caps_deg']) if p['best'] else None))
    (root/'comparison.csv').write_text(stream.getvalue(), encoding='utf-8')
    print(json.dumps(dict(complete=True, physical_evaluations=result['physical_evaluations'],
        comparison=summary['comparison'], confidence=confidence,
        random_time_queries=result['random_time_queries']), ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    analyze(parser.parse_args().root.resolve())
