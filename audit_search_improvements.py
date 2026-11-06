"""Audit actual saved search artifacts and compare the tested model profiles.

No model fitting or trajectory execution. Refuse partial cohorts, changed
records, mismatched initial feedback, invalid labels or future model data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from tasktol.data.annotation_io import write_json
from benchmark_botorch_joint import audit_state
from benchmark_exact_t1_replay import verify as verify_exact_manifest
from benchmark_joint_pre_post_t1_60 import best_row
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_sequential_continuous_t1_60 import peak_annotation
from benchmark_stage_joint_search import digest, read, sha
from botorch_joint_search import BoTorchJointSearch
from literature_botorch_search import LiteratureJointSearch

ROOTS = dict(
    diagnostic_legacy='analysis_results/botorch_joint_pilot_20261022',
    diagnostic_dsp='analysis_results/botorch_dsp_pilot_20261023',
    diagnostic_dsp_warp='analysis_results/botorch_dsp_warp_pilot_20261023',
    taskwise_dsp='analysis_results/botorch_dsp_holdout10_20261023',
    taskwise_dsp_warp='analysis_results/botorch_dsp_warp_holdout10_20261023',
    difficult_dsp='analysis_results/botorch_dsp_hard10_20261023',
    difficult_dsp_warp='analysis_results/botorch_dsp_warp_hard10_20261023')
EXACT_ROOT = Path('analysis_results/exact_t1_special_all60_20261023')


def audit_exact(root):
    completion, manifest, summary = (read(root/name) for name in
        ('completion.json', 'manifest.json', 'summary.json'))
    if (not summary['complete'] or summary['errors']
            or completion['manifest_sha256'] != sha(root/'manifest.json')
            or completion['summary_sha256'] != sha(root/'summary.json')):
        raise ValueError('Incomplete/changed exact replay')
    verify_exact_manifest(manifest)
    cases = {c['case']: c for c in manifest['cases']}
    if ({r['case'] for r in summary['cases']} != set(cases)
            or len(summary['cases']) != len(cases)
            or completion['cases'] != len(cases)):
        raise ValueError('Missing/extra exact replay cases')
    queries = 0
    raw_hashes = {}
    for report in summary['cases']:
        case = cases[report['case']]
        directory = root/'cases'/case['case']
        if report != read(directory/'report.json'):
            raise ValueError('Changed exact replay report')
        if sha(case['t1_search_path']) != case['t1_search_sha256']:
            raise ValueError('Changed exact replay reference')
        expected = pack(unpack(read(case['t1_search_path'])['state']))
        for method in manifest['methods']:
            row = report['methods'][method]
            checkpoint = directory/method/'search.json'
            saved = read(checkpoint)
            state = pack(unpack(saved['state']))
            state_hash = digest(state)
            if (row != read(directory/method/'report.json')
                    or row['checkpoint_sha256'] != sha(checkpoint)
                    or state != expected
                    or state_hash != row['source_state_sha256']
                    or state_hash != row['current_state_sha256']):
                raise ValueError('Exact replay state/coordinate mismatch')
            if (not row['exact_coordinates'] or not row['exact_final_state']
                    or row['best'] != best_row(unpack(state)['observations'])
                    or row['initial_queries'] != len(case['history'])
                    or row['extra_queries'] != 16
                    or row['queries'] != len(saved['timings'])
                    or row['queries'] != len(state['observations'])):
                raise ValueError('Invalid exact replay evidence')
            queries += row['extra_queries']
            for timing in saved['timings']:
                cache = timing.get('cache')
                if cache and (cache['entries'] > cache['max_entries'] or cache['bytes'] > cache['max_bytes']):
                    raise ValueError('Exact replay exceeded cache limits')
            for observation in state['observations']:
                path = observation['raw_trial_path']
                if path not in raw_hashes:
                    raw_hashes[path] = sha(path)
                if raw_hashes[path] != observation['raw_trial_sha256']:
                    raise ValueError('Changed exact replay physical feedback')
    return dict(complete=True, cases=len(cases), additional_queries=queries,
        methods=manifest['methods'], exact_full_states=True,
        feedback_files_verified=len(raw_hashes), new_physical_evaluations=0,
        completion_sha256=sha(root/'completion.json'))


def audit_profile(root):
    completion, manifest, summary = (read(root/name) for name in
        ('completion.json', 'manifest.json', 'summary.json'))
    if (completion['manifest_sha256'] != sha(root/'manifest.json')
            or completion['summary_sha256'] != sha(root/'summary.json')
            or not summary['complete'] or summary['errors']):
        raise ValueError('Incomplete/changed cohort')
    cases = {c['case']: c for c in manifest['cases']}
    if {c['case'] for c in summary['cases']} != set(cases):
        raise ValueError('Missing/extra cases')
    profile = manifest['settings'].get('model_profile', 'legacy')
    rows = []
    for report in summary['cases']:
        case = cases[report['case']]
        directory = root/'cases'/report['case']
        if report != read(directory/'report.json') or report['search_sha256'] != sha(directory/'search.json'):
            raise ValueError('Changed report or search state')
        state = read(directory/'search.json')['state']
        seed = stable_seed(case['source_case']['search_seed'], 'botorch_joint_v1')
        cls = BoTorchJointSearch if profile == 'legacy' else LiteratureJointSearch
        options = {} if profile == 'legacy' else dict(profile=profile)
        search = cls(case['design']['maximum_caps_deg'], seed, case['history'],
            state=state, **manifest['policy'], **options)
        audit_state(search, case, 16)
        selected = best_row(state['observations'])
        if selected != report['best'] or peak_annotation(selected) != report['tolerance_annotation']:
            raise ValueError('Wrong selected point or actual-release label')
        if selected is None or not selected['success'] or selected['minimum_clearance_m'] < .005:
            raise ValueError('An unqualified best point was returned')
        extra = state['observations'][state['initial_queries']:]
        for r in extra:
            if read(r['raw_trial_path'])['result']['evaluation']['physics_steps'] != 0:
                raise ValueError('Unexpected physics instead of shared kinematic replay')
        reference = case['t1']['best']['velocity_rad_s']
        loss = 100*(selected['velocity_rad_s']/reference-1)
        if abs(loss+report['gain_vs_t1_16_pct']) > 1e-10:
            raise ValueError('Wrong comparison sign/value')
        initial = min(r['velocity_rad_s'] for r in case['history'] if r['success'])
        rows.append(dict(case=case['case'], velocity=selected['velocity_rad_s'],
            t1_velocity=reference, velocity_change_pct=loss,
            t1_gain_vs_initial_pct=100*(1-reference/initial),
            additional_qualified=sum(r['success'] for r in extra),
            initial_data_sha256=digest(case['history']), dimensions=case['design']['effective_dimensions']))
    losses = [r['velocity_change_pct'] for r in rows]
    return dict(root=str(root.resolve()), profile=profile, cases=rows,
        mean_velocity_change_pct=mean(losses), worst_velocity_change_pct=max(losses),
        better_by_more_than_0p1_pct=sum(v < -.1 for v in losses),
        worse_by_more_than_0p1_pct=sum(v > .1 for v in losses),
        within_0p1_pct=sum(abs(v) <= .1 for v in losses),
        complete=True, label_and_feedback_audit=True, completion_sha256=sha(root/'completion.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial', action='store_true', help='Explicitly skip incomplete cohorts, never count them as passed')
    parser.add_argument('--output', type=Path, default=Path('analysis_results/search_improvements_audit_20261023.json'))
    args = parser.parse_args()
    groups, incomplete = {}, []
    for name, path in ROOTS.items():
        root = Path(path)
        if not (root/'completion.json').exists():
            if not args.allow_partial:
                raise ValueError(f'Unfinished cohort: {name}')
            incomplete.append(name)
            continue
        groups[name] = audit_profile(root)
    for cohort in ('diagnostic', 'taskwise', 'difficult'):
        selected = [v for k, v in groups.items() if k.startswith(cohort+'_')]
        if len(selected) < 2:
            continue
        initial = [{r['case']: r['initial_data_sha256'] for r in v['cases']} for v in selected]
        if any(data != initial[0] for data in initial[1:]):
            raise ValueError('Different cases/common initial feedback between model variants')
    exact = None
    if (EXACT_ROOT/'completion.json').exists():
        exact = audit_exact(EXACT_ROOT)
    elif args.allow_partial:
        incomplete.append('exact_t1_all60')
    else:
        raise ValueError('Unfinished exact T1 all60 replay')
    output = dict(complete=not incomplete, incomplete_cohorts=incomplete, cohorts=groups,
        exact_replay=exact,
        reference='T1 extra16; reference is not an exhaustive optimum',
        scope='current saved experimental results; no population-level claim',
        auditor_sha256=sha(__file__))
    write_json(args.output, output)
    for name, group in groups.items():
        print(name, 'mean V change%', group['mean_velocity_change_pct'],
            'worst%', group['worst_velocity_change_pct'], 'cases', len(group['cases']), flush=True)


if __name__ == '__main__':
    main()
