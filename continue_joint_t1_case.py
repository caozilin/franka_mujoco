"""Exact-state continuation of a frozen continuous T1/T2 case, no new backend."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_t1_small import run_arm
from benchmark_paper_cbo import unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_stage_joint_search import digest, read, sha

SOURCE = Path('analysis_results/joint_t1_fifth_all60_extra16_20261013')
OUTPUT = Path('analysis_results/joint_t1_seed746_extra32_20261013')
CASE = 'geometry_region_cylinder_upright/seed_00746'
PROTOCOL = Path('experiment_records/2026-10-13_joint_seed746_extra32/protocol_zh.md')


def continuation_identity(case, arm, initial, manifest):
    # Match the existing run_arm's checkpoint contract, changing only outer
    # provenance/budget. Its packed model/RNG/normalization state is untouched.
    return dict(arm=arm,case=case['case'],settings=manifest['settings'],
        design_sha256=digest(case['design']),initial_sha256=digest(initial),
        source_search_sha256=case['source_search_sha256'],
        backend_code_sha256=manifest['backend_code_sha256'],code_sha256=manifest['code_sha256'])


def seed_checkpoint(saved, identity):
    return dict(configuration=identity,configuration_sha256=digest(identity),
        state=deepcopy(saved['state']),query_timings=deepcopy(saved['query_timings']))


def validate_prefix(current, original):
    a, b = unpack(current['state']), unpack(original['state'])
    if a['observations'][:len(b['observations'])] != b['observations']:
        raise ValueError('Changed original observation prefix')
    if current['query_timings'][:len(original['query_timings'])] != original['query_timings']:
        raise ValueError('Changed original timing prefix')
    for key in ('objective_normalization','clearance_normalization',
                'joint_objective_configuration','joint_objective_normalization','continuous_configuration'):
        if a.get(key) != b.get(key):
            raise ValueError(f'Changed frozen model configuration: {key}')


def best_joint_at_budget(points, initial_count, budget):
    rows = [r for r in points[:initial_count+budget] if r['success']]
    if not rows:raise ValueError('No feasible incumbent')
    return min(rows,key=lambda r:(r['joint_score'],r['rotation_release_deg'],r['index']))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--case',default=CASE)
    parser.add_argument('--additional-budget',type=int,default=32)
    args=parser.parse_args(argv)
    source,output=args.source.resolve(),args.output.resolve()
    old,done=read(source/'manifest.json'),read(source/'completion.json')
    if (not done['complete'] or done['manifest_sha256']!=sha(source/'manifest.json') or
            done['summary_sha256']!=sha(source/'summary.json') or
            old['backend_code_sha256']!=code_fingerprint() or
            any(sha(p)!=h for p,h in old['code_sha256'].items())):
        raise ValueError('Changed source experiment or frozen code')
    if args.additional_budget<=old['settings']['additional_budget']:
        parser.error('Continuation must increase the adaptive budget')
    original=next(c for c in old['cases'] if c['case']==args.case)
    original_root=Path(original['config']['root']).parent
    initial=read(original_root/'common_initials.json')
    for row in initial['observations']:
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
            raise ValueError('Changed common initial raw')
    case=deepcopy(original)
    case['config']['root']=str(output/'cases'/args.case/'oracle')
    case['config'].pop('config_sha256')
    case['config']['config_sha256']=digest(case['config'])
    root=Path(case['config']['root']).parent
    immutable_json(Path(case['config']['root'])/'base_config.json',case['config'])
    immutable_json(root/'common_initials.json',initial)
    settings=dict(old['settings'],additional_budget=args.additional_budget)
    sources={arm:dict(path=str(original_root/arm/'search.json'),
        sha256=sha(original_root/arm/'search.json')) for arm in ('t1','t2')}
    code=dict(old['code_sha256']);code[__file__]=sha(__file__)
    manifest=dict(cases=[case],settings=settings,backend_code_sha256=old['backend_code_sha256'],
        code_sha256=code,source_manifest_sha256=sha(source/'manifest.json'),
        source_completion_sha256=sha(source/'completion.json'),sources=sources,
        initial_sha256=digest(initial),protocol_sha256=sha(PROTOCOL),
        previous_adaptive_budget=old['settings']['additional_budget'],
        policy='same domain, POST, seed, normalization; exact packed state continuation; no single30 feedback',
        shutdown=False)
    immutable_json(output/'manifest.json',manifest)
    for arm,record in sources.items():
        path=root/arm/'search.json';saved=read(record['path'])
        expected=continuation_identity(case,arm,initial,manifest)
        if not path.exists():write_json(path,seed_checkpoint(saved,expected))
        current=read(path)
        if current['configuration_sha256']!=digest(expected):
            raise ValueError('Changed continuation checkpoint')
        validate_prefix(current,saved)
    os.environ.update(_THREAD_ENV)
    started=time.monotonic()
    arms={arm:run_arm(case,arm,initial,manifest) for arm in ('t1','t2')}
    curves=[];n0=len(initial['observations'])
    for arm,result in arms.items():
        saved=read(result['search_path']);original_saved=read(sources[arm]['path'])
        validate_prefix(saved,original_saved)
        if sha(sources[arm]['path'])!=sources[arm]['sha256']:
            raise ValueError('Original checkpoint was modified')
        points=unpack(saved['state'])['observations']
        before=n0+manifest['previous_adaptive_budget']
        result['newly_requested_queries']=len(points)-before
        result['new_failed_queries']=sum(not r['success'] for r in points[before:])
        result['new_model_seconds']=sum(t['fit_seconds']+t['acquisition_seconds']
            for t in saved['query_timings'][before:])
        previous=best_joint_at_budget(points,n0,manifest['previous_adaptive_budget'])
        for budget in range(manifest['previous_adaptive_budget'],args.additional_budget+1):
            row=best_joint_at_budget(points,n0,budget)
            curves.append(dict(arm=arm,extra_budget=budget,best_joint=row,
                improvement_vs_extra16_pct=100*(1-row['joint_score']/previous['joint_score'])))
    result=dict(complete=True,case=args.case,arms=arms,curves=curves,elapsed_seconds=time.monotonic()-started,
        original_prefix_unchanged=True,domain=case['design']['maximum_caps_deg'],initial_queries=n0,
        adaptive_queries=args.additional_budget,newly_requested_queries=sum(r['newly_requested_queries'] for r in arms.values()))
    write_json(output/'summary.json',result)
    write_json(output/'completion.json',dict(complete=True,manifest_sha256=sha(output/'manifest.json'),
        summary_sha256=sha(output/'summary.json'),runs=2,shutdown=False,physics_steps=0))
    print(dict(complete=True,case=args.case,elapsed_seconds=result['elapsed_seconds'],
        best_joint={arm:r['best_joint']['joint_score'] for arm,r in arms.items()}),flush=True)


if __name__=='__main__':main()
