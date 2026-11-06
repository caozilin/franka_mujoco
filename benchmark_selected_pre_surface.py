"""Select a 4D PRE case with two consistently tiny release directions.

Measure one 2D conditional slice using the public backend, then reuse the
project's original canvas renderer and orbit controls. No private rollout loop.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import evaluate
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import verify_context as verify_source
from benchmark_stage_joint_search import digest, read, sha
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial

SOURCE=Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
OUTPUT=Path('analysis_results/selected_pre_2d_surface_20261020')
HEADER=Path('visualizations/selected_pre_surface_header.html')
TEMPLATE=Path('tasktol/teleop/templates/coupled_pre_grid.html')
LABELS=('Rx−','Rx＋','Ry−','Ry＋','Rz−','Rz＋')
METRICS=(('velocity','速度','rad/s','mean_joint_velocity_rad_s',False),
    ('acceleration','加速度','rad/s²','mean_joint_acceleration_rad_s2',False),
    ('manipulability','mY','','mean_manipulability',True),
    ('sigma_min','σmin（归一化）','','minimum_sigma_min_velocity_normalized',True))


def release_peaks(row):
    return [row['executed_release_extrema_deg']['pregrasp'][
        'negative' if i%2==0 else 'positive'][i//2] for i in range(6)]


def rank_cases(reports):
    candidates=[]
    for report in reports:
        active=[i for i,v in enumerate(report['pre']['design']['maximum_caps_deg']) if v>0]
        if len(active)!=4:
            continue
        rows=read(report['pre']['search_path'])['state']['observations']
        complete=[r for r in rows if r['trajectory_complete']]
        maxima=[max(release_peaks(r)[i] for r in complete) for i in range(6)]
        small=sorted(sorted(active,key=lambda i:(maxima[i],i))[:2])
        main=[i for i in active if i not in small]
        if max(maxima[i] for i in small)>1. or min(maxima[i] for i in main)<5.:
            continue
        candidates.append(dict(case=report['case'], small=small, main=main,
            historical_max_release_deg=maxima, historical_complete=len(complete),
            historical_qualified=sum(r['success'] for r in rows),
            score=max(maxima[i] for i in small)))
    return sorted(candidates,key=lambda c:(c['score'],c['case']))


def axis_values(step, anchor):
    if not np.isfinite(step) or not 0<step<=30:
        raise ValueError('Require a finite 0..30 degree step')
    return sorted(set([0.,30.,float(anchor)]+[float(v) for v in np.arange(0.,30.,step)]))


def prepare(source, output, step):
    source,output=source.resolve(),output.resolve()
    manifest_path=output/'manifest.json'
    code_paths=[__file__,str(HEADER),str(TEMPLATE),
        'tasktol/teleop/templates/coupled_metric_surfaces.js',
        'tasktol/teleop/templates/coupled_orbit_controls.js',
        'benchmark_joint_pre_post_t1_60.py','benchmark_sequential_continuous_t1_60.py']
    code={p:sha(p) for p in code_paths}
    old=read(source/'manifest.json');verify_source(old)
    if manifest_path.exists():
        saved=read(manifest_path)
        if (saved['source']!=str(source) or saved['step_deg']!=step or saved['code_sha256']!=code
                or saved['backend_sha256']!=code_fingerprint()
                or saved['source_sha256']!=sha(source/'summary.json')):
            raise ValueError('Changed slice resume configuration')
        return saved
    summary=read(source/'summary.json')
    if not summary['complete'] or len(summary['cases'])!=60:
        raise ValueError('Require completed sequential 60-case cohort')
    candidates=rank_cases(summary['cases'])
    if not candidates:
        raise ValueError('No observed four-dimensional case has two tiny directions')
    selected=candidates[0]
    report=next(r for r in summary['cases'] if r['case']==selected['case'])
    source_case=next(c for c in old['cases'] if c['case']==selected['case'])
    rows=read(report['pre']['search_path'])['state']['observations']
    for row in rows:
        if sha(row['raw_trial_path'])!=row['raw_trial_sha256']:
            raise ValueError('Changed historical trial')
    a,b=selected['main'];fixed=report['best']['pre_caps_deg']
    axes=[axis_values(step,fixed[i]) for i in (a,b)]
    borrowed={}
    for row in rows:
        point=row['actual_pre_caps_deg']+row['actual_post_caps_deg']
        borrowed[digest(point)]=dict(path=row['raw_trial_path'],sha256=row['raw_trial_sha256'])
    zero=next(r for r in rows if not any(r['actual_pre_caps_deg']))
    if not zero['success']:
        raise ValueError('Need a qualified zero-PRE reference')
    manifest=dict(source=str(source),source_sha256=sha(source/'summary.json'),step_deg=step,
        selected=selected,candidates=candidates,source_case=source_case,
        fixed_pre_caps_deg=fixed,fixed_post_caps_deg=report['best']['post_caps_deg'],
        axes=axes,grid_shape=[len(v) for v in axes],planned_points=len(axes[0])*len(axes[1]),
        source_best=report['best'],nominal=zero,borrowed=borrowed,
        nominal_sha256=read(source/'cases'/selected['case']/'nominal.json')['sha256'],
        backend_sha256=code_fingerprint(),code_sha256=code,ema_weight=old['settings']['ema_weight'],
        interpretation='measured conditional slice, not a proof of globally two-dimensional dependence',
        shutdown=False)
    immutable_json(manifest_path,manifest)
    return manifest


_CONTEXT=None


def initialize_worker(manifest, output):
    global _CONTEXT
    if code_fingerprint()!=manifest['backend_sha256']:
        raise ValueError('Changed backend')
    case=manifest['source_case']
    base=replace(CounterfactualTrialSpec(**case['source_spec']),execution_mode='kinematic',
        sqp_loss_profile='delta_q_squared_only',sqp_loss_weights=(1.,0.,manifest['ema_weight']),
        sqp_squared_acceleration_weight=0.,sqp_max_time_s=0.,ipopt_max_iterations=20,
        kinematic_check_table_collisions=True,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,kinematic_sampling_stride=1)
    model,data,_,_,executor,metadata=_setup_trial(base,kinematic_only=True)
    if executor._pending_subtask_planners:
        raise ValueError('Require frozen single-subtask nominal')
    nominal=dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),body_pos=model.body_pos.tolist(),
        frames=[dict(position=f.position.tolist(),rotation=f.rotation.tolist(),
            gripper_closed=f.gripper_closed,phase=f.phase) for f in executor.frames],metadata=metadata)
    if digest(nominal)!=manifest['nominal_sha256']:
        raise ValueError('Changed scene or nominal trajectory')
    prepared=PreparedNominalTrial(model,data,base.robot_uid,tuple(executor.frames),metadata)
    _CONTEXT=(manifest,Path(output),base,prepared)


def evaluate_point(indices):
    manifest,output,base,prepared=_CONTEXT
    pre=list(manifest['fixed_pre_caps_deg'])
    for dimension,index,axis in zip(manifest['selected']['main'],indices,manifest['axes']):
        pre[dimension]=axis[index]
    pair=pre+manifest['fixed_post_caps_deg']
    borrowed=manifest['borrowed'].get(digest(pair))
    if borrowed:
        if sha(borrowed['path'])!=borrowed['sha256']:
            raise ValueError('Changed borrowed grid point')
        raw=read(borrowed['path']);row=dict(raw['row'],raw_trial_path=borrowed['path'],raw_trial_sha256=borrowed['sha256'])
        seconds=0.
    else:
        row,seconds=evaluate(output,base,prepared,pair,manifest['nominal_sha256'],
            manifest['source_case']['source_domain_randomization'])
        raw=read(row['raw_trial_path'])
    return dict(grid_index=list(indices),pre_caps_deg=pre,post_caps_deg=manifest['fixed_post_caps_deg'],
        success=row['success'],reason=row['reason'],trajectory_complete=row['trajectory_complete'],
        velocity_rad_s=row['velocity_rad_s'],clearance_m=row['minimum_clearance_m'],
        metrics=raw['result']['trajectory_kinematics'],actual_pre_peak_deg=release_peaks(row),
        raw_trial_path=row['raw_trial_path'],raw_trial_sha256=row['raw_trial_sha256'],
        borrowed=bool(borrowed),feedback_seconds=seconds)


def panel_payload(manifest, points):
    a,b=manifest['selected']['main']
    nominal_raw=read(manifest['nominal']['raw_trial_path'])
    nominal=nominal_raw['result']['trajectory_kinematics']
    simple=[]
    for point in points:
        simple.append(dict(x=point['pre_caps_deg'][a],y=point['pre_caps_deg'][b],
            z=point['velocity_rad_s']-nominal['mean_joint_velocity_rad_s'] if point['success'] else None,
            v=point['velocity_rad_s'] if point['success'] else None,
            success=point['success'],reason=point['reason'],index=point['grid_index']))
    valid=[p for p in simple if p['success']]
    index_map={tuple(p['index']):i for i,p in enumerate(valid)}
    mesh=dict(i=[],j=[],k=[])
    for ix in range(manifest['grid_shape'][0]-1):
        for iy in range(manifest['grid_shape'][1]-1):
            corners=[(ix,iy),(ix+1,iy),(ix+1,iy+1),(ix,iy+1)]
            if not all(p in index_map for p in corners):continue
            ids=[index_map[p] for p in corners]
            for triangle in ((ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3])):
                for key,value in zip(('i','j','k'),triangle):mesh[key].append(value)
    metrics=[]
    for key,label,unit,field,higher in METRICS:
        values=[]
        for point,p in zip(points,simple):
            if not point['success']:continue
            value=point['metrics'][field]
            if value is None or not np.isfinite(value):raise ValueError('Missing successful full metric')
            delta=value-nominal[field]
            values.append(dict(p,v=value,z=delta,relative=100*delta/abs(nominal[field]) if nominal[field] else None))
        best=(max if higher else min)(values,key=lambda p:p['v']) if values else None
        metrics.append(dict(key=key,label=label,unit=unit,nominal=nominal[field],
            higher_is_better=higher,points=values,best=best))
    fixed='；'.join(f'{LABELS[i]}上限={manifest["fixed_pre_caps_deg"][i]:.4f}°'
        for i in manifest['selected']['small'])
    return dict(id='coupled-selected',axes=[LABELS[a],LABELS[b]],points=simple,metrics=metrics,
        mesh=mesh,best=min(valid,key=lambda p:p['v']) if valid else None,
        xs=manifest['axes'][0],ys=manifest['axes'][1],fixed='固定PRE：'+fixed+'；POST全0°；失败组合留空')


def render(manifest, points, output):
    item=panel_payload(manifest,points)
    template=TEMPLATE.read_text()
    markup=HEADER.read_text()+template[template.index('<style>'):]
    markup=markup.replace('@@ORBIT_CONTROLS@@',TEMPLATE.with_name('coupled_orbit_controls.js').read_text())
    markup=markup.replace('@@METRIC_SURFACES@@',TEMPLATE.with_name('coupled_metric_surfaces.js').read_text())
    markup=markup.replace('@@DATA@@',json.dumps([item],ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    markup=markup.replace('Opt 10 Hz · 2° 网格','纯运动学 · 2°实测切片（含原选优坐标）')
    markup=markup.replace('任务成功','完整运动学合格＋净空≥5mm')
    (output/'selected-pre-surface.html').write_text(markup)
    completed=[p for p in points if p['trajectory_complete']]
    maxima=[max(p['actual_pre_peak_deg'][i] for p in completed) for i in range(6)]
    summary=dict(complete=True,case=manifest['selected']['case'],grid_shape=manifest['grid_shape'],
        points=points,qualified=sum(p['success'] for p in points),
        borrowed=sum(p['borrowed'] for p in points),new_replays=sum(not p['borrowed'] for p in points),
        selected=manifest['selected'],fixed_pre_caps_deg=manifest['fixed_pre_caps_deg'],
        fixed_post_caps_deg=manifest['fixed_post_caps_deg'],maximum_slice_release_deg=maxima,
        best=min((p for p in points if p['success']),key=lambda p:p['velocity_rad_s'],default=None),
        nominal_metrics=read(manifest['nominal']['raw_trial_path'])['result']['trajectory_kinematics'],
        nominal_sha256=manifest['nominal_sha256'],backend_sha256=manifest['backend_sha256'])
    write_json(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--step',type=float,default=2.)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.workers<1:parser.error('Require positive workers')
    os.environ.update(_THREAD_ENV)
    manifest=prepare(args.source,args.output,args.step)
    print(json.dumps(dict(event='selected',case=manifest['selected']['case'],points=manifest['planned_points'],
        small=manifest['selected']['small'],main=manifest['selected']['main'])),flush=True)
    if args.prepare_only:return
    points=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker,
            initargs=(manifest,str(args.output.resolve()))) as pool:
        futures=[pool.submit(evaluate_point,(i,j)) for i in range(manifest['grid_shape'][0])
                 for j in range(manifest['grid_shape'][1])]
        for future in as_completed(futures):
            points.append(future.result())
            if len(points)%32==0 or len(points)==len(futures):
                print(json.dumps(dict(event='progress',points=len(points),total=len(futures),
                    qualified=sum(p['success'] for p in points))),flush=True)
    points.sort(key=lambda p:p['grid_index'])
    summary=render(manifest,points,args.output.resolve())
    print(json.dumps({k:summary[k] for k in ('complete','case','qualified','new_replays','maximum_slice_release_deg')}),flush=True)


if __name__=='__main__':main()
