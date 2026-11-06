"""BoTorch three-model full-domain joint search; shared formal evaluator only.

Default is a three-case pilot, extra16, not an automatic replacement of T1.
Repeat the identical command to resume. No historical adaptive feedback is
imported into the models. Historical wall times are references, not a controlled
same-environment timing experiment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, evaluate
from benchmark_paper_cbo import stable_seed
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_reduced_joint_init_t1_60 import speed_gain, time_totals
from benchmark_scbo_warm_joint_60 import equivalent_feedback
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE = Path('analysis_results/reduced_joint_scbo_sobol_60_extra16_20261021')
OUTPUT = Path('analysis_results/botorch_joint_pilot_20261022')
PROTOCOL = Path('experiment_records/2026-10-21_botorch_joint/protocol_zh.md')
PILOT = ('adjust_cylindrical_bottle/seed_00004', 'geometry_plate_ball/seed_00047',
    'geometry_region_cylinder_lying/seed_00003')
BASELINE_COMMIT = '57f931607aca6acac7a52df4a6e9cc6df99e52c9'


def verify_historical_context(old, source):
    """Allow only the explicitly recorded dependency-lock migration.

    Frozen T1 experiments included uv.lock in their hashes. Never rewrite them
    or silently bypass their source checks to accommodate new dependencies.
    """
    if code_fingerprint() != old['backend_code_sha256']:
        raise ValueError('Changed physical backend')
    for path, expected in old['code_sha256'].items():
        if path == 'uv.lock':
            original = subprocess.run(['git', 'show', f'{BASELINE_COMMIT}:uv.lock'],
                check=True, capture_output=True).stdout
            if sha256(original).hexdigest() != expected:
                raise ValueError('Historical lock differs from committed baseline')
        elif sha(path) != expected:
            raise ValueError(f'Changed historical source: {path}')
    if sha('experiment_records/2026-10-21_reduced_joint_scbo_sobol_60/protocol_zh.md') != old['protocol_sha256']:
        raise ValueError('Changed historical protocol')
    for path, expected in old['source_hashes'].items():
        if sha(Path(old['source'])/path) != expected:
            raise ValueError('Changed historical upstream records')
    completion = read(source/'completion.json')
    if (completion['manifest_sha256'] != sha(source/'manifest.json')
            or completion['summary_sha256'] != sha(source/'summary.json')
            or not read(source/'summary.json')['complete']):
        raise ValueError('Incomplete or changed source cohort')


def prepare(source, output, names, budget):
    old = read(source/'manifest.json')
    verify_historical_context(old, source)
    registry = {c['case']: c for c in old['cases']}
    if len(names) != len(set(names)) or any(n not in registry for n in names):
        raise ValueError('Unknown/duplicate case selection')
    cases = [registry[n] for n in names]
    for c in cases:
        for kind in ('search', 'report'):
            if sha(c[f't1_{kind}_path']) != c[f't1_{kind}_sha256']:
                raise ValueError('Changed historical T1 control')
        for row in c['history']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed imported initial data')
        if best_row(c['history']) is None:
            raise ValueError('Pilot requires an initial qualified incumbent')
    paths = tuple(dict.fromkeys((__file__, 'botorch_joint_search.py', 'pyproject.toml',
        'uv.lock', str(PROTOCOL), *[p for p in old['code_sha256'] if p != 'uv.lock'])))
    manifest = dict(cases=cases, source=str(source.resolve()),
        source_hashes={n: sha(source/n) for n in ('manifest.json', 'summary.json', 'completion.json')},
        code_sha256={p: sha(p) for p in paths}, backend_code_sha256=code_fingerprint(),
        dependency_migration=dict(baseline_commit=BASELINE_COMMIT,
            historical_lock_sha256=old['code_sha256']['uv.lock'], current_lock_sha256=sha('uv.lock')),
        settings=dict(old['settings'], additional_budget=budget),
        policy=dict(fit_maxiter=100, sobol_points=1024, restarts=8, optimizer_maxiter=100),
        imported_feedback='common reduced initial prefix only; no T1/SCBO/Sobol adaptive data',
        backend='unchanged formal counterfactual evaluator; kinematic; physics forbidden', shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def verify_context(manifest):
    if (code_fingerprint() != manifest['backend_code_sha256']
            or any(sha(p) != h for p, h in manifest['code_sha256'].items())
            or any(sha(Path(manifest['source'])/p) != h for p, h in manifest['source_hashes'].items())):
        raise ValueError('Changed framework/backend/dependencies or source records')


def audit_state(search, case, extra):
    rows = search.state['observations']
    n0 = len(case['history'])
    if (rows[:n0] != case['history'] or len(rows) != n0+extra
            or len(search.state['diagnostics']) != extra):
        raise ValueError('Changed initial prefix or query budget')
    search._validate_rows(rows)
    for r in rows:
        if sha(r['raw_trial_path']) != r['raw_trial_sha256']:
            raise ValueError('Changed raw feedback')
        equivalent_feedback(r, read(r['raw_trial_path'])['row'])
    for i, diag in enumerate(search.state['diagnostics'], start=n0):
        complete = [j for j in range(i) if rows[j]['trajectory_complete']]
        if (diag['after_queries'] != i or diag['solver_indices'] != list(range(i))
                or diag['objective_indices'] != complete or diag['clearance_indices'] != complete):
            raise ValueError('Missing or future model training data')


def run_case(job):
    import torch
    from threadpoolctl import threadpool_limits
    from botorch_joint_search import BoTorchJointSearch
    # NumPy/SciPy may already be imported in the fork parent; setting only
    # environment variables after their import does not limit loaded BLAS.
    _thread_limit = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    case, manifest, output = job
    verify_context(manifest)
    root = Path(output)/'cases'/case['case']
    checkpoint = root/'search.json'
    identity = digest(dict(case=case, settings=manifest['settings'],
        policy=manifest['policy'], code=manifest['code_sha256']))
    saved = read(checkpoint) if checkpoint.exists() else None
    if saved and saved['configuration_sha256'] != identity:
        raise ValueError('Changed resume identity')
    search = BoTorchJointSearch(case['design']['maximum_caps_deg'],
        stable_seed(case['source_case']['search_seed'], 'botorch_joint_v1'), case['history'],
        state=saved['state'] if saved else None, **manifest['policy'])
    timings = saved['query_timings'] if saved else []
    audit_state(search, case, len(timings))
    original, settings = case['source_case'], manifest['settings']
    base = replace(CounterfactualTrialSpec(**original['source_spec']), execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., settings['ema_weight']),
        sqp_squared_acceleration_weight=0., sqp_max_time_s=0., ipopt_max_iterations=20,
        kinematic_check_table_collisions=True, kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True, kinematic_sampling_stride=1)
    print(json.dumps(dict(event='start', case=case['case'], done=len(timings), target=settings['additional_budget'])), flush=True)
    with patch('mujoco.mj_step', side_effect=AssertionError('Physics forbidden in annotation')):
        model, data, _, _, executor, metadata = _setup_trial(base, kinematic_only=True)
        if executor._pending_subtask_planners:
            raise ValueError('Require complete single-subtask nominal')
        nominal = dict(qpos=data.qpos.tolist(), qvel=data.qvel.tolist(), body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(), rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed, phase=f.phase) for f in executor.frames], metadata=metadata)
        if digest(nominal) != case['nominal_sha256']:
            raise ValueError('Changed nominal/randomized state')
        immutable_json(root/'nominal.json', dict(nominal, sha256=case['nominal_sha256']))
        prepared = PreparedNominalTrial(model, data, base.robot_uid, tuple(executor.frames), metadata)
        audits = []
        # T1 best is replay-audited but NEVER included in model observations.
        for old in case['history']+[case['t1']['best']]:
            if sha(old['raw_trial_path']) != old['raw_trial_sha256']:
                raise ValueError('Changed source raw feedback')
            current, _ = evaluate(root/'oracle_audit', base, prepared,
                old['actual_pre_caps_deg']+old['actual_post_caps_deg'], case['nominal_sha256'],
                original['source_domain_randomization'])
            equivalent_feedback(old, current)
            audits.append(dict(source=old['raw_trial_path'], current=current['raw_trial_path']))
        write_json(root/'oracle_audit.json', dict(matched=True, records=audits))
        while len(timings) < settings['additional_budget']:
            caps = search.ask()
            row, _ = evaluate(root, base, prepared, caps, case['nominal_sha256'], original['source_domain_randomization'])
            seconds = read(row['raw_trial_path'])['feedback_seconds']
            search.tell(caps, row)
            timings.append(dict(**search.last_timing, feedback_seconds=seconds))
            write_json(checkpoint, dict(configuration_sha256=identity, state=search.state, query_timings=timings))
            print(json.dumps(dict(event='query', case=case['case'], extra=len(timings), success=row['success'],
                gain_vs_initial_pct=speed_gain(best_row(case['history']), best_row(search.state['observations'])),
                **timings[-1])), flush=True)
    audit_state(search, case, settings['additional_budget'])
    verify_context(manifest)
    rows = search.state['observations']
    best = best_row(rows)
    n0 = len(case['history'])
    extra_time, initial_time = time_totals(timings), time_totals(case['initial_timings'])
    report = dict(case=case['case'], complete=True, configuration_sha256=identity,
        dimensions=case['design']['effective_dimensions'], initial_queries=n0, adaptive_queries=len(timings),
        best=best, initial_best=best_row(case['history']), tolerance_annotation=peak_annotation(best),
        additional_timings=extra_time, common_initial_timings=initial_time,
        total_search_seconds=extra_time['total_seconds']+initial_time['total_seconds'],
        gain_vs_initial_pct=speed_gain(best_row(case['history']), best),
        gain_vs_t1_16_pct=speed_gain(case['t1']['best'], best),
        historical_t1=case['t1'], timing_comparison='historical reference, different dependency environment',
        warning_count=sum(len(d['warnings']) for d in search.state['diagnostics']),
        curves=[dict(extra_budget=b, best=best_row(rows[:n0+b])) for b in range(len(timings)+1)],
        search_sha256=sha(checkpoint), oracle_audit_sha256=sha(root/'oracle_audit.json'))
    write_json(root/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--cases', nargs='+', default=list(PILOT))
    parser.add_argument('--extra', type=int, default=16)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.extra < 1 or args.workers < 1:
        parser.error('Positive extra budget/workers required')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.source.resolve(), args.output.resolve(), args.cases, args.extra)
    if args.prepare_only:
        return
    from importlib.metadata import PackageNotFoundError, version
    try:
        version('botorch')
        version('torch')
    except PackageNotFoundError:
        parser.error('Install locked extras: uv sync --locked --extra bayes --extra research --extra ipopt')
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
                completed_cases=len(reports), expected_cases=len(jobs), errors=errors,
                wall_seconds=time.monotonic()-start, cases=sorted(reports, key=lambda r: r['case']),
                mean_gain_vs_t1_16_pct=mean(r['gain_vs_t1_16_pct'] for r in reports) if reports else None,
                mean_additional_timings={k: mean(r['additional_timings'][k] for r in reports) if reports else None
                    for k in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds', 'total_seconds')})
            write_json(args.output/'summary.json', summary)
    if errors:
        raise SystemExit('Pilot failed; inspect summary.json; identical command resumes')
    write_json(args.output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json')))


if __name__ == '__main__':
    main()
