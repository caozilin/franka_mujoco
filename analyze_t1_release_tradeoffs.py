"""Audit frozen T1 observations for near-best speed / lower actual release pairs.

Read-only on historical experiments. No BO fitting, backend execution or replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from tasktol.data.annotation_io import write_json

DEFAULT_SOURCES = {
    'continuous60': Path('analysis_results/continuous_t1_60_extra16_20261013'),
    'discrete300': Path('analysis_results/tolerance_cohort_pre_four_cbo_extra16_20261012'),
}
OUTPUT = Path('analysis_results/t1_actual_release_tradeoffs_20261013')
VELOCITY_GAPS_PCT = (.1,.5,1.)
REDUCTIONS_PCT = (10.,20.,50.)
RELEASE_SCOPES = ('pre','pre_plus_post')


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_pair(points,scope,max_gap_pct,min_reduction_pct,min_saved_deg=1.,noise_gap_pct=1e-4):
    """Baseline is best *observed* speed, never a claimed global optimum.

    Ignore sub-one-ppm speed differences. Require both a relative and absolute
    release reduction. Primary statistic is the sum of directional peaks.
    """
    if not points:return None
    key=f'{scope}_release_deg'
    best=min(points,key=lambda p:(p['velocity_rad_s'],p[key],p['index']))
    if best[key]<=0 or best['velocity_rad_s']<=0:return None
    candidates=[]
    for point in points:
        gap=100*(point['velocity_rad_s']/best['velocity_rad_s']-1)
        saved=best[key]-point[key]
        reduction=100*saved/best[key]
        if noise_gap_pct<gap<=max_gap_pct and saved>=min_saved_deg and reduction>=min_reduction_pct:
            vector_key='pre_peak_deg' if scope=='pre' else 'pre_plus_post_peak_deg'
            candidates.append(dict(best=best,alternative=point,speed_degradation_pct=gap,
                release_saved_deg=saved,release_reduction_pct=reduction,
                all_direction_peaks_nonincreasing=all(a<=b+.001 for a,b in
                    zip(point[vector_key],best[vector_key]))))
    return min(candidates,key=lambda c:(c['alternative'][key],c['speed_degradation_pct'],
        c['alternative']['index'])) if candidates else None


def extract_point(row,raw):
    rollout=raw['rollout'];evaluation=rollout['counterfactual_result']['evaluation']
    if rollout['execution_mode']!='kinematic' or rollout['physics_steps']!=0:
        raise ValueError('Different execution mode')
    if (raw['success']!=row['success'] or raw['pre_caps_deg']!=row['pre_caps_deg']
            or raw['post_caps_deg']!=row['post_caps_deg'] or raw['velocity_rad_s']!=row['velocity_rad_s']):
        raise ValueError('Observation does not match raw evidence')
    if not raw['success']:return None
    minimum=rollout['robot_table_clearance']['distribution']['minimum_m']
    if (not raw['trajectory_complete'] or not evaluation['trajectory_complete']
            or not evaluation['kinematic_feasible_without_table']
            or minimum is None or not math.isfinite(minimum) or minimum<.005):
        raise ValueError('Unqualified successful observation')
    pre=rollout['release_statistics']['pregrasp']['peak_directional_deg']
    post=rollout['release_statistics']['postgrasp']['peak_directional_deg']
    if len(pre)!=6 or len(post)!=6 or any(not math.isfinite(x) or x<0 for x in pre+post):
        raise ValueError('Invalid actual release evidence')
    velocity=rollout['standard_metrics']['velocity_rad_s']
    if not math.isfinite(velocity) or velocity<=0 or velocity!=row['velocity_rad_s']:
        raise ValueError('Invalid whole-trajectory velocity')
    return dict(index=row['index'],pre_caps_deg=row['pre_caps_deg'],post_caps_deg=row['post_caps_deg'],
        velocity_rad_s=velocity,metrics=rollout['standard_metrics'],minimum_clearance_mm=minimum*1000,
        pre_peak_deg=pre,post_peak_deg=post,pre_plus_post_peak_deg=pre+post,
        pre_release_deg=sum(pre),pre_plus_post_release_deg=sum(pre)+sum(post),
        raw_trial_path=row['raw_trial_path'],raw_trial_sha256=row['raw_trial_sha256'])


def audit_source(name,source):
    manifest=load(source/'manifest.json');done=load(source/'completion.json')
    if not done['complete']:raise ValueError('Incomplete source')
    if 'manifest_sha256' in done and sha(source/'manifest.json')!=done['manifest_sha256']:
        raise ValueError('Changed manifest')
    if 'audit_sha256' in done and sha(source/'audit.json')!=done['audit_sha256']:
        raise ValueError('Changed source audit')
    if 'comparison_sha256' in done and sha(source/'comparison.json')!=done['comparison_sha256']:
        raise ValueError('Changed comparison')
    if len(manifest['cases'])!=done['cases']:raise ValueError('Wrong case count')
    cases=[];total=0;qualified=0;unique_raw_paths=set()
    for case in manifest['cases']:
        raw_cache={}  # Keep memory bounded by one seed, not the whole cohort.
        root=Path(case['config']['root']).parent
        label=load(root/('selection.json' if name=='continuous60' else 'selection_t1.json'))
        if sha(label['search_path'])!=label['search_sha256']:raise ValueError('Changed checkpoint')
        checkpoint=load(label['search_path']);rows=checkpoint['state']['observations']
        points=[];randomization=None
        for row in rows:
            path=row['raw_trial_path'];expected=row['raw_trial_sha256']
            if (path,expected) not in raw_cache:
                if sha(path)!=expected:raise ValueError('Changed raw execution evidence')
                raw_cache[(path,expected)]=load(path)
                unique_raw_paths.add(path)
            raw=raw_cache[(path,expected)]
            scene=raw['rollout']['counterfactual_result']['domain_randomization']
            if randomization is None:randomization=scene
            if scene!=randomization or raw['post_caps_deg']!=case['config']['fixed_post_caps_deg']:
                raise ValueError('Changed scene / nominal branch / POST')
            point=extract_point(row,raw)
            if point is not None:points.append(point)
        if not points:raise ValueError('No successful points')
        best=min(points,key=lambda p:(p['velocity_rad_s'],p['index']))
        if best['velocity_rad_s']!=label['velocity_rad_s']:raise ValueError('Best differs from selected T1')
        total+=len(rows);qualified+=len(points)
        scopes={}
        for scope in RELEASE_SCOPES:
            comparisons={}
            for eps in VELOCITY_GAPS_PCT:
                for reduction in REDUCTIONS_PCT:
                    comparisons[f'gap_{eps:g}pct_reduction_{reduction:g}pct']=candidate_pair(points,scope,eps,reduction)
            scopes[scope]=comparisons
        cases.append(dict(case=case['case'],task_id=case['task_id'],seed=case['seed'],
            group=case['group'],queries=len(rows),qualified_queries=len(points),
            source_search_path=label['search_path'],source_search_sha256=label['search_sha256'],
            comparisons=scopes))
    tasks=Counter(c['task_id'] for c in cases);statistics={}
    for scope in RELEASE_SCOPES:
        statistics[scope]={}
        for eps in VELOCITY_GAPS_PCT:
            for reduction in REDUCTIONS_PCT:
                key=f'gap_{eps:g}pct_reduction_{reduction:g}pct'
                matched=[c for c in cases if c['comparisons'][scope][key] is not None]
                statistics[scope][key]=dict(cases=len(matched),total_cases=len(cases),
                    fraction=len(matched)/len(cases),
                    all_direction_peaks_nonincreasing_cases=sum(
                        c['comparisons'][scope][key]['all_direction_peaks_nonincreasing'] for c in matched),
                    per_task={t:dict(matched=sum(c['task_id']==t for c in matched),total=n) for t,n in sorted(tasks.items())})
    return dict(source=str(source.resolve()),source_manifest_sha256=sha(source/'manifest.json'),
        source_completion_sha256=sha(source/'completion.json'),total_cases=len(cases),total_queries=total,
        qualified_queries=qualified,cases_with_at_least_two_qualified=sum(c['qualified_queries']>=2 for c in cases),
        audited_unique_raw_files=len(unique_raw_paths),statistics=statistics,cases=cases)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT);args=parser.parse_args(argv)
    results={name:audit_source(name,source) for name,source in DEFAULT_SOURCES.items()}
    report=dict(sources=results,analysis_code_sha256=sha(__file__),new_simulations=0,
        definition='actual six PRE directional peak sum; PRE plus POST twelve-peak sum separately',
        minimum_absolute_release_reduction_deg=1.,minimum_speed_degradation_pct_exclusive=1e-4,
        selection='best observed qualified speed versus minimum-release qualifying near-best candidate',
        scope='selected difficult/improvable cohorts, overlapping datasets reported separately; not population prevalence')
    write_json(args.output/'analysis.json',report)
    for name,result in results.items():
        print(name,{k:result[k] for k in ('total_cases','total_queries','qualified_queries')},flush=True)
        for scope,stats in result['statistics'].items():
            print(scope,{key:value['cases'] for key,value in stats.items()},flush=True)


if __name__=='__main__':main()
