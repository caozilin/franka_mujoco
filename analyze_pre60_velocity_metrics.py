"""Rerank frozen PRE observations by speed; replay only to fill missing sigma.

Same scene, fixed POST, exact PRE coordinates and formal shared FK backend.
No BO queries and no J-based selection. Historical files remain untouched.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
from statistics import mean, median
import time

from tasktol.data.annotation_io import write_json
from benchmark_continuous_t1_60 import point_config
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import unpack
from benchmark_post_then_pre_clearance import immutable_json, trial_file
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import read, sha, digest
from tasktol.tolerance.labeling import SEARCH_SOLUTION_LABEL_POLICY, label_from_observation

SOURCE = Path('analysis_results/full30_pre_joint60_extra16_20261014')
OUTPUT = Path('analysis_results/pre60_velocity_four_metrics_20261014')
METRICS = ('velocity_rad_s', 'acceleration_rad_s2', 'mY', 'sigma_min')
BENEFITS = {'mY', 'sigma_min'}


def improvements(candidate, reference):
    """Positive means better. Zero reference has no relative percentage."""
    result = {}
    for key in METRICS:
        a, b = candidate['metrics'][key], reference['metrics'][key]
        result[key] = (None if abs(b) <= 1e-12 else
                      100 * ((a/b-1) if key in BENEFITS else (1-a/b)))
    return result


def successful_rows(observations):
    """Exact physical-coordinate dedup; never include unsafe/partial metrics."""
    unique = {}
    for row in observations:
        if not row['success']:
            continue
        if not row['trajectory_complete'] or row['minimum_clearance_m'] < .005:
            raise ValueError('Successful observation is incomplete or below5mm')
        caps = tuple(float(v).hex() for v in row['pre_caps_deg'])
        unique.setdefault(caps, row)
    return sorted(unique.values(), key=lambda r:r['index'])


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    old, done = read(source/'manifest.json'), read(source/'completion.json')
    if (not done['complete'] or done['cases'] != 60 or
        done['manifest_sha256'] != sha(source/'manifest.json') or
        done['summary_sha256'] != sha(source/'summary.json')):
        raise ValueError('Require unchanged completed60 source')
    reports = {r['case']:r for r in read(source/'summary.json')['cases']}
    cases = []
    for c in old['cases']:
        search = reports[c['case']]['search']
        if sha(search['search_path']) != search['search_sha256']:
            raise ValueError('Changed source search')
        rows = unpack(read(search['search_path'])['state'])['observations']
        for row in rows:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed source raw')
        selected = successful_rows(rows)
        if not any(r['pre_caps_deg'] == [0.]*6 for r in selected):
            raise ValueError('Missing successful PREzero baseline')
        config = dict(c['config'], root=str(output/'cases'/c['case']/'oracle'),
                      code_sha256=code_fingerprint())
        config.pop('config_sha256'); config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json', config)
        cases.append(dict(case=c['case'], task_id=c['task_id'], seed=c['seed'], config=config,
                          search_path=search['search_path'], search_sha256=search['search_sha256'],
                          source_queries=len(rows), observations=selected))
    manifest = dict(source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'),
        historical_backend_code_sha256=old['backend_code_sha256'],
        measurement_backend_code_sha256=code_fingerprint(),
        code_sha256={p:sha(p) for p in (__file__, 'tasktol/counterfactual/runner.py',
            'tasktol/counterfactual/kinematic.py','benchmark_custom_layout_pre_grid.py')},
        cases=cases, selection_objective='velocity_rad_s only; ascending; stable index tie break',
        scope='latest complete full30 PRE60 trace; observed optimum, not exhaustive truth',
        historical_acquisition='T1_J; no new BO, reranking historical observations only',
        reference='PRE0 and unchanged original fixed POST', success='complete and original constraints including5mm',
        sigma_definition='minimum full raw geometric Jacobian singular value over all optimized10Hz states',
        replay_policy='same old coordinates; all historical scalars and feasibility must match exactly',
        source_queries=sum(c['source_queries'] for c in cases),
        replay_queries=sum(len(c['observations']) for c in cases),
        metric_deterioration_thresholds_pct=[1,5,10], speed_gain_thresholds_pct=[.1,1,5],
        adaptive_queries=0, shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_replay(old, new):
    """Fail closed if the observation-only extension changes old trajectories."""
    for key in ('success', 'task_success', 'reason', 'trajectory_complete',
                'pre_caps_deg', 'post_caps_deg', 'velocity_rad_s', 'annotation_clearance_pass'):
        if old[key] != new[key]:
            raise ValueError(f'Replay differs: {key}')
    a, b = old['rollout'], new['rollout']
    for key in ('frames', 'solver_completed', 'optimizer_rejected_frames',
                'release_statistics', 'rotation_release', 'robot_table_clearance'):
        if a[key] != b[key]:
            raise ValueError(f'Replay differs: rollout.{key}')
    if a['counterfactual_result']['domain_randomization'] != b['counterfactual_result']['domain_randomization']:
        raise ValueError('Changed scene/nominal branch')
    am, bm = (r['trajectory_metric_domains']['optimized_10hz'] for r in (a,b))
    for key in am:
        if key != 'minimum_sigma_min_full' and am[key] != bm[key]:
            raise ValueError(f'Replay differs: optimized_10hz.{key}')
    for key in ('velocity_rad_s','acceleration_rad_s2','mY'):
        if a['standard_metrics'][key] != b['standard_metrics'][key]:
            raise ValueError(f'Replay differs: standard_metrics.{key}')
    m = b['standard_metrics']
    if any(not math.isfinite(m[k]) or m[k] < 0 for k in METRICS):
        raise ValueError('Missing/invalid four metrics')
    return m


def comparisons(points):
    ordered = sorted(points, key=lambda p:(p['metrics']['velocity_rad_s'],p['index']))
    best = ordered[0]
    zero = next(p for p in points if p['pre_caps_deg'] == [0.]*6)
    second = ordered[1] if len(ordered)>1 else None
    distinct = next((p for p in ordered[1:] if
                     p['metrics']['velocity_rad_s'] > best['metrics']['velocity_rad_s'] * 1.001), None)
    witnesses = []
    for gain in (.1,1,5):
        for loss in (1,5,10):
            found = []
            for i, faster in enumerate(ordered):
                for slower in ordered[i+1:]:
                    diff = improvements(faster,slower)
                    degraded = [k for k in METRICS[1:] if diff[k] is not None and diff[k] <= -loss]
                    if diff['velocity_rad_s'] is not None and diff['velocity_rad_s'] >= gain and degraded:
                        found.append(dict(faster_index=faster['index'],slower_index=slower['index'],
                            improvements_pct=diff,degraded_metrics=degraded))
            witnesses.append(dict(speed_gain_threshold_pct=gain, deterioration_threshold_pct=loss,
                pairs=len(found), metrics={k:sum(k in p['degraded_metrics'] for p in found) for k in METRICS[1:]},
                witnesses=found))
    return dict(best=best,zero=zero,second=second,second_distinct_speed=distinct,
        best_vs_zero=improvements(best,zero),
        best_vs_second=improvements(best,second) if second else None,
        best_vs_second_distinct_speed=improvements(best,distinct) if distinct else None,
        pair_tradeoffs=witnesses)


def run_case(job):
    case, manifest = job; root = Path(case['config']['root']).parent
    if code_fingerprint() != manifest['measurement_backend_code_sha256']:
        raise ValueError('Changed measurement backend')
    if sha(case['search_path']) != case['search_sha256']:
        raise ValueError('Changed historical trace')
    points = []
    for row in case['observations']:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed old raw')
        old = read(row['raw_trial_path'])
        config = point_config(case['config'], row['pre_caps_deg'])
        immutable_json(Path(config['root'])/'base_config.json',config)
        new = run_trial(config,row['pre_caps_deg'],retry_runtime_errors=True)
        if new['runtime_error']:
            raise RuntimeError(new['error'])
        metrics = verify_replay(old,new)
        path = trial_file(config,row['pre_caps_deg'])
        points.append(dict(index=row['index'],pre_caps_deg=row['pre_caps_deg'],post_caps_deg=row['post_caps_deg'],
            metrics=metrics,minimum_clearance_m=row['minimum_clearance_m'],
            historical_raw_path=row['raw_trial_path'],historical_raw_sha256=row['raw_trial_sha256'],
            measurement_raw_path=str(path.resolve()),measurement_raw_sha256=sha(path),
            exact_historical_reproduction=True))
    report = dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],
                  source_queries=case['source_queries'],success_points=len(points),points=points,
                  **comparisons(points))
    write_json(root/'report.json',report)
    print(dict(case=case['case'],verified_points=len(points),
               baseline_changes_pct=report['best_vs_zero']),flush=True)
    return report


def summarize(reports):
    result = dict(cases=sorted(reports,key=lambda r:r['case']),
                  success_points=sum(r['success_points'] for r in reports),
                  selection_objective='velocity_rad_s', comparisons={})
    for name in ('best_vs_zero','best_vs_second','best_vs_second_distinct_speed'):
        rows = [r[name] for r in reports if r[name] is not None]
        result['comparisons'][name] = {k:dict(
            mean_improvement_pct=mean(r[k] for r in rows if r[k] is not None),
            median_improvement_pct=median(r[k] for r in rows if r[k] is not None),
            max_deterioration_pct=max(0.,-min(r[k] for r in rows if r[k] is not None)),
            cases_defined=sum(r[k] is not None for r in rows),
            deterioration_cases={str(t):sum(r[k] is not None and r[k]<=-t for r in rows) for t in (1,5,10)}
            ) for k in METRICS}
        result['comparisons'][name]['any_other_deterioration_cases'] = {
            str(t):sum(any(r[k] is not None and r[k]<=-t for k in METRICS[1:]) for r in rows)
            for t in (1,5,10)}
    result['pair_tradeoffs'] = []
    for i in range(9):
        blocks = [r['pair_tradeoffs'][i] for r in reports]
        result['pair_tradeoffs'].append(dict(
            speed_gain_threshold_pct=blocks[0]['speed_gain_threshold_pct'],
            deterioration_threshold_pct=blocks[0]['deterioration_threshold_pct'],
            cases=sum(b['pairs']>0 for b in blocks), pairs=sum(b['pairs'] for b in blocks),
            metric_cases={k:sum(b['metrics'][k]>0 for b in blocks) for k in METRICS[1:]},
            case_ids=[r['case'] for r,b in zip(reports,blocks) if b['pairs']]))
    result['tasks'] = []
    for task in sorted({r['task_id'] for r in reports}):
        group = [r for r in reports if r['task_id']==task]
        result['tasks'].append(dict(task_id=task,cases=len(group),
            best_vs_zero_any5=sum(any(r['best_vs_zero'][k] is not None and r['best_vs_zero'][k]<=-5 for k in METRICS[1:]) for r in group),
            pair_any5_speed_gain01=sum(r['pair_tradeoffs'][1]['pairs']>0 for r in group)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--case-limit',type=int,default=60)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 1 <= args.case_limit <= 60:
        parser.error('Positive workers and case limit1..60 required')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source,args.output); started = time.monotonic()
    reports,errors = [],[]
    print(dict(total_cases=args.case_limit,replay_queries=manifest['replay_queries'],new_BO_queries=0),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest)):c for c in manifest['cases'][:args.case_limit]}
        for future in as_completed(futures):
            try:
                reports.append(future.result())
            except Exception as error:
                errors.append(dict(case=futures[future]['case'],error=f'{type(error).__name__}: {error}'))
                print(errors[-1],flush=True)
            write_json(args.output/'progress.json',dict(completed=len(reports),errors=errors,
                total=args.case_limit,elapsed_seconds=time.monotonic()-started))
    complete = len(reports)==args.case_limit and not errors
    result = dict(complete=complete,full_cohort=complete and args.case_limit==60,errors=errors,
                  elapsed_seconds=time.monotonic()-started,**(summarize(reports) if reports else {}))
    write_json(args.output/'summary.json',result)
    if not complete:
        raise RuntimeError('Replay/audit incomplete; no conclusions for full60')
    labels = []
    for report in reports:
        best = report['best']
        observation = dict(best, raw_trial_path=best['measurement_raw_path'],
            raw_trial_sha256=best['measurement_raw_sha256'],
            velocity_rad_s=best['metrics']['velocity_rad_s'])
        labels.append(dict(dict(case=report['case'],task_id=report['task_id'],seed=report['seed'],**best),
                           **label_from_observation(observation)))
    write_json(args.output/'velocity_pre_labels.json',dict(objective='velocity_rad_s',
        label_policy=SEARCH_SOLUTION_LABEL_POLICY,
        cases=labels))
    if result['full_cohort']:
        write_json(args.output/'completion.json',dict(complete=True,cases=60,selection_objective='velocity_rad_s',
            manifest_sha256=sha(args.output/'manifest.json'),summary_sha256=sha(args.output/'summary.json'),
            labels_sha256=sha(args.output/'velocity_pre_labels.json'),physics_steps=0,adaptive_queries=0))
    print(dict(complete=complete,success_points=result['success_points'],elapsed_seconds=result['elapsed_seconds']),flush=True)


if __name__ == '__main__':
    main()
