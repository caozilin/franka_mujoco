"""Independent single-PRE-direction 30deg probes of the best known feasible J.

No new controller or rollout: reuse the frozen joint experiment's formal oracle.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_t1_small import add_joint_score, observe
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from benchmark_t1_restore30_examples import restoration_requests

SOURCE = Path('analysis_results/joint_t1_fifth_all60_extra16_20261013')
OUTPUT = Path('analysis_results/joint_best_single30_60_20261013')
PROTOCOL = Path('experiment_records/2026-10-13_joint_single30/protocol_zh.md')
CODE_PATHS = (__file__, 'benchmark_joint_t1_small.py', 'benchmark_t1_restore30_examples.py',
              'benchmark_continuous_t1_60.py', 'tasktol/tolerance/metrics.py')


def best_known_joint(report):
    candidates = [(arm, report['arms'][arm]['best_joint']) for arm in ('t1', 't2')]
    if any(not row['success'] or not row['trajectory_complete'] or
           row['joint_score'] is None for _, row in candidates):
        raise ValueError('Source best J must be complete and qualified')
    return min(candidates, key=lambda pair: (pair[1]['joint_score'],
               pair[1]['rotation_release_deg'], pair[1]['velocity_rad_s'], pair[0]))


def summarize_extension(row, baseline, request, peaks, reference_complete, epsilon_deg):
    result = dict(row, **request)
    result['observed_J_improvement_pct'] = (100 * (1-row['observed_joint_score']/baseline['joint_score'])
        if row['trajectory_complete'] else None)
    result['qualified_J_improvement_pct'] = (100 * (1-row['joint_score']/baseline['joint_score'])
        if row['success'] else None)
    result['qualified_improves_J'] = bool(row['success'] and result['qualified_J_improvement_pct'] > 1e-9)
    result['exceeded_original_peaks'] = [dict(direction_index=i, original_peak_deg=p,
        actual_peak_deg=a, excess_deg=a-p) for i, (a,p) in
        enumerate(zip(row['actual_pre_peak_deg'], peaks)) if a > p+epsilon_deg]
    i = request['direction_index']
    result['expanded_direction_exceeds_original_peak'] = row['actual_pre_peak_deg'][i] > peaks[i]+epsilon_deg
    result['original_peak_scope'] = 'complete full30 trajectory' if reference_complete else 'incomplete full30 prefix'
    return result


def prepare(source, output, epsilon_deg):
    source, output = source.resolve(), output.resolve()
    old, done = read(source/'manifest.json'), read(source/'completion.json')
    if (not done['complete'] or done['cases'] != 60 or
            done['manifest_sha256'] != sha(source/'manifest.json') or
            done['summary_sha256'] != sha(source/'summary.json') or
            old['backend_code_sha256'] != code_fingerprint()):
        raise ValueError('Require frozen complete 60-case J experiment and identical backend')
    summary = read(source/'summary.json')
    reports = {c['case']: c for c in summary['cases']}
    historical = {c['case']: c for c in read(Path(old['source'])/'manifest.json')['cases']}
    cases = []
    for case in old['cases']:
        report = reports[case['case']]
        arm, baseline = best_known_joint(report)
        for result in report['arms'].values():
            if sha(result['search_path']) != result['search_sha256']:
                raise ValueError('Changed source search trace')
        if sha(baseline['raw_trial_path']) != baseline['raw_trial_sha256']:
            raise ValueError('Changed source best-J raw')
        scored = add_joint_score(baseline, report['reference_velocity_rad_s'], old['settings']['release_weight'])
        if scored['joint_score'] != baseline['joint_score']:
            raise ValueError('Source J differs from frozen formula')
        original = historical[case['case']]['design']
        peaks = case['design']['measured_peak_directional_deg']
        if original['measured_peak_directional_deg'] != peaks:
            raise ValueError('Changed original peak context')
        config = dict(case['config'], root=str(output/'cases'/case['case']/'oracle'))
        config.pop('config_sha256')
        config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json', config)
        cases.append(dict(case=case['case'], task_id=case['task_id'], seed=case['seed'],
            config=config, scene_witness_path=case['scene_witness_path'],
            scene_witness_sha256=case['scene_witness_sha256'],
            baseline_source_arm=arm, source_baseline=baseline,
            reference_velocity_rad_s=report['reference_velocity_rad_s'],
            original_peak_deg=peaks, original_peak_complete=original['baseline_complete'],
            requests=restoration_requests(baseline['pre_caps_deg'], config['stage_mask'])))
    manifest = dict(cases=cases, source=str(source), source_completion_sha256=sha(source/'completion.json'),
        source_manifest_sha256=sha(source/'manifest.json'), source_summary_sha256=sha(source/'summary.json'),
        backend_code_sha256=code_fingerprint(), code_sha256={p:sha(p) for p in CODE_PATHS},
        protocol_sha256=sha(PROTOCOL), release_weight=old['settings']['release_weight'],
        release_scale_deg=old['settings']['release_scale_deg'], exceedance_epsilon_deg=epsilon_deg,
        selection='minimum feasible J across both T1/T2 observed best-J points',
        scope='independent one signed PRE coordinate to30; all other PRE/POST coordinates frozen',
        planned_extensions=sum(len(c['requests']) for c in cases), planned_baseline_replays=len(cases),
        shutdown=False)
    if manifest['release_scale_deg'] != 30.:
        raise ValueError('Unsupported changed joint scale')
    immutable_json(output/'manifest.json', manifest)
    return manifest


def evaluate(case, caps, manifest):
    row, timing = observe(case, caps)
    raw = read(row['raw_trial_path'])
    payload = raw['rollout']
    if payload['execution_mode'] != 'kinematic' or payload['physics_steps'] != 0:
        raise ValueError('Require formal pure-kinematic execution')
    if row['success'] and (not row['trajectory_complete'] or row['minimum_clearance_m'] < .005):
        raise ValueError('Unsafe successful label')
    row.update(actual_pre_peak_deg=payload['release_statistics']['pregrasp']['peak_directional_deg'],
        feedback_timing=timing)
    return add_joint_score(row, case['reference_velocity_rad_s'], manifest['release_weight'])


def verify_report(report):
    for row in [report['baseline'], *report['extensions']]:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed completed diagnostic raw')


def run_case(job):
    case, manifest = job
    if (code_fingerprint() != manifest['backend_code_sha256'] or
            any(sha(p) != h for p,h in manifest['code_sha256'].items()) or
            sha(case['scene_witness_path']) != case['scene_witness_sha256']):
        raise ValueError('Frozen execution context changed')
    root = Path(case['config']['root']).parent
    identity = digest(dict(case=case, settings={k:manifest[k] for k in
        ('backend_code_sha256','code_sha256','release_weight','release_scale_deg','exceedance_epsilon_deg')}))
    if (root/'report.json').exists():
        saved = read(root/'report.json')
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed diagnostic checkpoint')
        verify_report(saved)
        return saved
    baseline = evaluate(case, case['source_baseline']['pre_caps_deg'], manifest)
    for key in ('success','trajectory_complete','velocity_rad_s','rotation_release_deg',
                'minimum_clearance_m','joint_score','post_caps_deg'):
        if baseline[key] != case['source_baseline'][key]:
            raise ValueError(f'Fresh best-J baseline differs: {key}')
    extensions = []
    for request in case['requests']:
        row = evaluate(case, request['caps'], manifest)
        result = summarize_extension(row, baseline, request, case['original_peak_deg'],
            case['original_peak_complete'], manifest['exceedance_epsilon_deg'])
        extensions.append(result)
        write_json(root/'progress.json', dict(case=case['case'], baseline=baseline,
            extensions=extensions, completed=len(extensions), total=len(case['requests'])))
    qualified = [r for r in extensions if r['success']]
    best = min([baseline, *qualified], key=lambda r:(r['joint_score'],r['rotation_release_deg']))
    report = dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],
        configuration_sha256=identity,baseline_source_arm=case['baseline_source_arm'],
        reference_velocity_rad_s=case['reference_velocity_rad_s'],original_peak_complete=case['original_peak_complete'],
        baseline=baseline,extensions=extensions,best_after=best,complete=True,
        best_J_improvement_pct=100*(1-best['joint_score']/baseline['joint_score']))
    write_json(root/'report.json', report)
    print(dict(case=case['case'],extensions=len(extensions),
        improved=report['best_J_improvement_pct']), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--exceedance-epsilon-deg',type=float,default=1e-3)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1 or not math.isfinite(args.exceedance_epsilon_deg) or args.exceedance_epsilon_deg <= 0:
        parser.error('Positive worker count and finite positive comparison epsilon required')
    os.environ.update(_THREAD_ENV)
    output = args.output.resolve()
    manifest = prepare(args.source, output, args.exceedance_epsilon_deg)
    print(dict(cases=len(manifest['cases']),extensions=manifest['planned_extensions'],
        baseline_replays=manifest['planned_baseline_replays']),flush=True)
    if args.prepare_only:return
    if (output/'completion.json').exists():
        done = read(output/'completion.json')
        if (done['manifest_sha256'] != sha(output/'manifest.json') or
                done['summary_sha256'] != sha(output/'summary.json')):
            raise ValueError('Changed completed diagnostic summary')
        for case in manifest['cases']:
            saved = run_case((case,manifest))
            if not saved['complete']:raise ValueError('Incomplete cached case')
        print(dict(complete=True,resumed_without_new_replays=True),flush=True)
        return
    start = time.monotonic(); reports=[]; errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        for future in as_completed(futures):
            case = futures[future]
            try:reports.append(future.result())
            except Exception as error:
                entry = dict(case=case['case'],error=f'{type(error).__name__}: {error}')
                errors.append(entry)
                write_json(Path(case['config']['root']).parent/'runtime_error.json',entry)
    reports.sort(key=lambda r:r['case'])
    complete = len(reports)==len(manifest['cases']) and not errors
    result = dict(complete=complete,cases=reports,errors=errors,elapsed_seconds=time.monotonic()-start)
    write_json(output/'summary.json', result)
    if not complete:raise RuntimeError('Incomplete diagnostic; raw/progress saved for recovery')
    write_json(output/'completion.json',dict(complete=True,cases=len(reports),
        extensions=manifest['planned_extensions'],manifest_sha256=sha(output/'manifest.json'),
        summary_sha256=sha(output/'summary.json'),physics_steps=0,shutdown=False))
    print(dict(complete=True,cases=len(reports),elapsed_seconds=result['elapsed_seconds']),flush=True)


if __name__=='__main__':main()
