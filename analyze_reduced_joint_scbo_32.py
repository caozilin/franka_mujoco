"""Audit and summarize the exact SCBO16 ->32 continuation, no new trials."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import unpack
from benchmark_reduced_joint_init_t1_60 import gain_summary, speed_gain
from benchmark_reduced_joint_scbo_32 import OUTPUT, validate_prefix, verify_context
from benchmark_stage_joint_search import read, sha


def analyze(output):
    output = output.resolve()
    manifest, summary, completion = (read(output/name) for name in
        ('manifest.json', 'summary.json', 'completion.json'))
    verify_context(manifest)
    if (not summary['complete'] or completion['manifest_sha256'] != sha(output/'manifest.json')
            or completion['summary_sha256'] != sha(output/'summary.json')):
        raise ValueError('Require completed frozen continuation')
    reports = {r['case']: r for r in summary['cases']}
    raw_count, physics_steps, cases, warnings = 0, 0, [], []
    for c in manifest['cases']:
        r = reports[c['case']]
        root = output/'cases'/c['case']
        if (read(root/'report.json') != r or sha(root/'search.json') != r['search_sha256']
                or sha(root/'oracle_audit.json') != r['oracle_audit_sha256']
                or sha(c['source_scbo_search_path']) != c['source_scbo_search_sha256']):
            raise ValueError('Changed case report, source, checkpoint or audit')
        saved = read(root/'search.json')
        validate_prefix(saved, read(c['source_scbo_search_path']))
        if r['gain_vs_scbo16_pct'] < -1e-10 or len(unpack(saved['state'])['diagnostics']) != 32:
            raise ValueError('Incumbent worsened or wrong adaptive budget')
        new_paths = []
        for row in unpack(saved['state'])['observations'][len(c['history'])+16:]:
            path = Path(row['raw_trial_path'])
            if sha(path) != row['raw_trial_sha256'] or not path.is_relative_to(root):
                raise ValueError('Changed new raw trajectory or wrong output ownership')
            new_paths.append(path)
        if len(set(new_paths)) != 16:
            raise ValueError('Expected16 distinct new physical trials')
        for path in root.rglob('trial.json'):
            trial = read(path)
            raw_count += 1
            physics_steps += trial['result']['evaluation']['physics_steps']
        audit = read(root/'oracle_audit.json')
        if not audit['matched'] or len(audit['records']) != 2:
            raise ValueError('Missing incumbent replay validation')
        for row in audit['records']:
            if sha(row['source_path']) != row['source_sha256'] or sha(row['current_path']) != row['current_sha256']:
                raise ValueError('Changed audit raw')
        first_gain = speed_gain(r['t1_best'], r['scbo16_best'])
        cases.append(dict(case=r['case'], task_id=r['task_id'], seed=r['seed'], dimensions=r['dimensions'],
            scbo16_velocity=r['scbo16_best']['velocity_rad_s'],
            scbo32_velocity=r['best']['velocity_rad_s'], t1_velocity=r['t1_best']['velocity_rad_s'],
            loss16_vs_t1_pct=-first_gain, loss32_vs_t1_pct=-r['gain_vs_t1_pct'],
            gain32_vs16_pct=r['gain_vs_scbo16_pct'], search_seconds=r['total_search_seconds']))
        warnings.extend(dict(case=r['case'], **w) for w in r['gp_fit_warnings'])
    if physics_steps:
        raise ValueError('Unexpected physics execution')
    old_bad = [r for r in cases if r['loss16_vs_t1_pct']>1]
    result = dict(cases=len(cases), new_search_trials=16*len(cases), raw_trial_count=raw_count,
        physics_steps=physics_steps, original_prefixes_unchanged=True,
        mean_time_reduction_vs_t1_pct=100*(1-summary['mean_search_seconds']/summary['mean_t1_seconds']),
        worst_remaining_loss=max(cases, key=lambda r:r['loss32_vs_t1_pct']),
        old_over1_loss_cases=old_bad,
        groups=[dict(task_id=t, cases=len(rs),
            mean_loss16_vs_t1_pct=mean(r['loss16_vs_t1_pct'] for r in rs),
            mean_loss32_vs_t1_pct=mean(r['loss32_vs_t1_pct'] for r in rs),
            gain_vs_t1=gain_summary([-r['loss32_vs_t1_pct'] for r in rs]))
            for t in sorted({r['task_id'] for r in cases})
            for rs in [[r for r in cases if r['task_id']==t]]],
        warnings=warnings, per_case=cases,
        manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json'),
        analysis_code_sha256=sha(__file__))
    write_json(output/'analysis.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    result = analyze(parser.parse_args().output)
    import json
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_case', 'warnings', 'groups')}, ensure_ascii=False))
