"""Fresh three-model T1 PRE search on the full declared 30deg box, EI on J.

Reuse the existing joint search and formal oracle without changing their code.
The historical runner arm key is t2; this experiment calls it T1_J explicitly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
from statistics import mean
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_t1_small import audit, common_initials, run_arm
from benchmark_paper_cbo import environment_manifest, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha
from continuous_tolerance_design import continuous_initial_design

SOURCE = Path('analysis_results/joint_t1_fifth_all60_extra16_20261013')
OUTPUT = Path('analysis_results/full30_pre_joint60_extra16_20261014')
PROTOCOL = Path('experiment_records/2026-10-14_full30_pre_joint60/protocol_zh.md')
CODE_PATHS = (__file__, 'benchmark_joint_t1_small.py', 'benchmark_continuous_t1_60.py',
    'continuous_joint_t1_search.py', 'continuous_t1_search.py', 'continuous_tolerance_design.py',
    'benchmark_paper_cbo.py', 'benchmark_paper_cbo_ablation.py',
    'benchmark_paper_cbo_clearance_only.py', 'benchmark_three_model_cbo.py',
    'benchmark_three_model_uncensored.py', 'benchmark_custom_layout_pre_grid.py',
    'tasktol/tolerance/metrics.py', 'tasktol/tolerance/grid.py')
BUDGETS = (0,4,8,12,16)


def full30_design(mask, historical_peaks):
    design = continuous_initial_design([30.]*6, mask)
    # Recorded source measurements remain measurements, not synthetic 30 peaks.
    design['measured_peak_directional_deg'] = list(historical_peaks)
    design['bounds_policy'] = 'full_declared30; disabled_axes0; continuous_no_rounding'
    design['initial_order'] = 'zero, full_declared30, single30, single0; stable deduplication'
    return design


def comparison(new, old):
    return dict(J_improvement_pct=100*(1-new['joint_score']/old['joint_score']),
        velocity_improvement_pct=100*(1-new['velocity_rad_s']/old['velocity_rad_s']),
        release_change_deg=new['rotation_release_deg']-old['rotation_release_deg'])


def improvement_counts(values, epsilon=.01):
    return dict(wins=sum(v>epsilon for v in values),
        ties=sum(abs(v)<=epsilon for v in values), losses=sum(v < -epsilon for v in values),
        equivalence_threshold_pct=epsilon, mean_improvement_pct=mean(values))


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    old, done = read(source/'manifest.json'), read(source/'completion.json')
    if (not done['complete'] or done['cases'] != 60 or len(old['cases']) != 60 or
        done['manifest_sha256'] != sha(source/'manifest.json') or
        done['summary_sha256'] != sha(source/'summary.json') or
        old['backend_code_sha256'] != code_fingerprint() or
        any(sha(p)!=h for p,h in old['code_sha256'].items())):
        raise ValueError('Require unchanged completed 60-case source and backend')
    reports = {r['case']:r for r in read(source/'summary.json')['cases']}
    cases = []
    for original in sorted(old['cases'], key=lambda c:c['case']):
        report = reports[original['case']]
        result = report['arms']['t2']
        if sha(result['search_path']) != result['search_sha256']:
            raise ValueError('Changed historical joint search')
        source_initial_path = Path(original['config']['root']).parent/'common_initials.json'
        initial = read(source_initial_path); zero = initial['observations'][0]
        if (not zero['success'] or zero['pre_caps_deg'] != [0.]*6 or
            initial['reference_initial_index'] != 0 or
            initial['reference_velocity_rad_s'] != report['reference_velocity_rad_s'] or
            sha(zero['raw_trial_path']) != zero['raw_trial_sha256'] or
            sha(original['scene_witness_path']) != original['scene_witness_sha256']):
            raise ValueError('Changed complete PRE-zero reference/scene')
        config = dict(original['config'], root=str(output/'cases'/original['case']/'oracle'))
        config.pop('config_sha256'); config['config_sha256'] = digest(config)
        immutable_json(Path(config['root'])/'base_config.json', config)
        case = dict(original, config=config,
            design=full30_design(config['pre_mask'], original['design']['measured_peak_directional_deg']),
            source_search_path=result['search_path'], source_search_sha256=result['search_sha256'],
            source_joint_result=result, source_initial_path=str(source_initial_path.resolve()),
            source_initial_sha256=sha(source_initial_path), source_zero=zero,
            reference_velocity_rad_s=report['reference_velocity_rad_s'])
        cases.append(case)
    settings = dict(old['settings'], additional_budget=16)
    manifest = dict(cases=cases, settings=settings, backend_code_sha256=code_fingerprint(),
        code_sha256={p:sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        source_summary_sha256=sha(source/'summary.json'), source_completion_sha256=sha(source/'completion.json'),
        environment=environment_manifest(Path(settings['cache'])), method='T1_J',
        method_definition='three models: J GP + table-independent kinematic admissibility + clearance GP',
        implementation_arm_key='t2', scope='fresh PRE search; unchanged old POST; full declared30 domain',
        warmstart=False, reference='same source complete PRE0 reference; freshly replayed and exactly checked',
        initial_queries=sum(len(c['design']['initial_caps_deg']) for c in cases),
        adaptive_queries=60*16, shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_case(case, report, manifest):
    root = Path(case['config']['root']).parent
    path = root/'t2/search.json'
    if report['search']['search_sha256'] != sha(path):
        raise ValueError('Changed completed search')
    initial = read(root/'common_initials.json')
    audit(case, 't2', unpack(read(path)['state']), initial, manifest)
    for row in initial['observations']:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed raw initial')


def run_case(job):
    case, manifest = job; root = Path(case['config']['root']).parent
    identity = digest(dict(case=case, settings=manifest['settings'], code=manifest['code_sha256']))
    if (code_fingerprint()!=manifest['backend_code_sha256'] or
        any(sha(p)!=h for p,h in manifest['code_sha256'].items()) or
        sha(case['source_search_path']) != case['source_search_sha256'] or
        sha(case['source_initial_path']) != case['source_initial_sha256']):
        raise ValueError('Changed frozen execution/source context')
    if (root/'report.json').exists():
        saved = read(root/'report.json')
        if saved['configuration_sha256'] != identity:
            raise ValueError('Changed full30 case checkpoint')
        verify_case(case, saved, manifest)
        return saved
    initial = common_initials(case, manifest['settings'])
    if initial['reference_velocity_rad_s'] != case['reference_velocity_rad_s']:
        raise ValueError('Reference speed changed between domains')
    zero = initial['observations'][0]
    for key in ('success','trajectory_complete','velocity_rad_s','rotation_release_deg',
                'minimum_clearance_m','joint_score','post_caps_deg'):
        if zero[key] != case['source_zero'][key]:
            raise ValueError(f'Fresh zero baseline differs: {key}')
    result = run_arm(case, 't2', initial, manifest)
    state = unpack(read(result['search_path'])['state']); n0 = len(initial['observations'])
    previous = unpack(read(case['source_search_path'])['state'])['observations']
    old_n0 = case['source_joint_result']['initial_queries']; curves = []
    for budget in BUDGETS:
        new = min((r for r in state['observations'][:n0+budget] if r['success']),
            key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index']))
        old = min((r for r in previous[:old_n0+budget] if r['success']),
            key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index']))
        curves.append(dict(extra_budget=budget, new_best=new, old_best=old, **comparison(new, old)))
    best = result['best_joint']; raw = read(best['raw_trial_path'])
    peak = raw['rollout']['release_statistics']['pregrasp']['peak_directional_deg']
    report = dict(case=case['case'], task_id=case['task_id'], seed=case['seed'], group=case['group'],
        complete=True, configuration_sha256=identity, method='T1_J', search=result,
        reference_velocity_rad_s=case['reference_velocity_rad_s'], curves=curves,
        source_best=case['source_joint_result']['best_joint'], best_after=best,
        full30_initial=initial['observations'][1], actual_pre_peak_deg=peak,
        optimum_outside_old_box=any(v>u+1e-8 for v,u in zip(best['pre_caps_deg'],
            case['design']['measured_peak_directional_deg'])),
        actual_release_exceeds_old_peak=[dict(direction_index=i, old_peak_deg=u, new_peak_deg=v)
            for i,(v,u) in enumerate(zip(peak,case['design']['measured_peak_directional_deg'])) if v>u+1e-4],
        adaptive_J_improvement_vs_new_initial_pct=100*(1-best['joint_score']/curves[0]['new_best']['joint_score']),
        failure_reasons=dict(Counter(r['reason'] for r in state['observations'] if not r['success'])),
        **comparison(best,case['source_joint_result']['best_joint']))
    verify_case(case, report, manifest)
    write_json(root/'report.json', report)
    print(dict(case=case['case'], complete=True, J_gain_pct=report['J_improvement_pct']), flush=True)
    return report


def summarize(reports, manifest, elapsed, errors):
    complete = len(reports)==60 and not errors
    result = dict(complete=complete, completed_cases=len(reports), total_cases=60,
        cases=sorted(reports,key=lambda r:r['case']), errors=errors, elapsed_seconds=elapsed)
    if not complete: return result
    tasks = []
    for task in sorted({r['task_id'] for r in reports}):
        rows = [r for r in reports if r['task_id']==task]
        tasks.append(dict(task_id=task, cases=len(rows),
            **improvement_counts([r['J_improvement_pct'] for r in rows])))
    result.update(comparison=improvement_counts([r['J_improvement_pct'] for r in reports]),
        mean_velocity_improvement_pct=mean(r['velocity_improvement_pct'] for r in reports),
        mean_release_change_deg=mean(r['release_change_deg'] for r in reports), tasks=tasks,
        initial_queries=manifest['initial_queries'], adaptive_queries=manifest['adaptive_queries'],
        total_queries=sum(r['search']['queries'] for r in reports),
        failed_queries=sum(r['search']['failed_queries'] for r in reports),
        full30_initial_successes=sum(r['full30_initial']['success'] for r in reports),
        fit_acquisition_seconds=sum(r['search']['fit_seconds']+r['search']['acquisition_seconds'] for r in reports),
        curves=[dict(extra_budget=b, **improvement_counts([r['curves'][i]['J_improvement_pct'] for r in reports]))
            for i,b in enumerate(BUDGETS)])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args(argv)
    if args.workers<1: parser.error('Positive worker count required')
    os.environ.update(_THREAD_ENV); output = args.output.resolve()
    manifest = prepare(args.source, output)
    print(dict(cases=60, initials=manifest['initial_queries'], adaptive=manifest['adaptive_queries'],
        method=manifest['method']),flush=True)
    if args.prepare_only: return
    if (output/'completion.json').exists():
        done = read(output/'completion.json')
        if done['manifest_sha256']!=sha(output/'manifest.json') or done['summary_sha256']!=sha(output/'summary.json'):
            raise ValueError('Changed completed summary')
        for case in manifest['cases']: run_case((case,manifest))
        print(dict(complete=True,resumed_without_new_replays=True),flush=True); return
    started = time.monotonic(); reports = []; errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest)):c for c in manifest['cases']}
        for future in as_completed(futures):
            try: reports.append(future.result())
            except Exception as error:
                entry = dict(case=futures[future]['case'],error=f'{type(error).__name__}: {error}')
                errors.append(entry); write_json(output/'errors.json',errors)
                print(entry,flush=True)
            write_json(output/'progress.json',dict(completed=len(reports),total=60,errors=errors,
                elapsed_seconds=time.monotonic()-started))
    summary = summarize(reports,manifest,time.monotonic()-started,errors)
    write_json(output/'summary.json',summary)
    if not summary['complete']: raise RuntimeError('Incomplete full30 experiment; checkpoints retained')
    write_json(output/'completion.json',dict(complete=True,cases=60,runs=60,physics_steps=0,
        manifest_sha256=sha(output/'manifest.json'),summary_sha256=sha(output/'summary.json'),shutdown=False))
    print({k:v for k,v in summary.items() if k not in ('cases','tasks')},flush=True)


if __name__=='__main__': main()
