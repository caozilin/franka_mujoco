"""Replay original T1 decisions, capture their models, render real BO points.

No robot simulations. No measured slice-grid points enter the replay or GP.
Original RNG/hyperparameters and the entire query sequence are audited before
claiming that a historical model has been reconstructed.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_sequential_continuous_t1_60 import PROTOCOL
from benchmark_stage_joint_search import digest, read, sha
from visualize_pre_search_4d import CapturedT1Search, make_predictor

SOURCE=Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
CASE='adjust_cylindrical_bottle/seed_00027'
OUTPUT=Path('analysis_results/pre_bo_replay_bottle27_20261020')
TEMPLATE=Path('visualizations/pre_bo_replay.html')
ORBIT=Path('tasktol/teleop/templates/coupled_orbit_controls.js')
STATE_JS=Path('visualizations/bo_replay_state.js')
MAPS_JS=Path('visualizations/bo_prediction_maps.js')
D3=Path('visualizations/vendor/d3.v7.9.0.min.js')
GP_KEYS=('objective_hypers','constraint_hypers','clearance_hypers','model_rng',
         'objective_normalization','clearance_normalization','continuous_points')
LABELS=['Rx−','Rx＋','Ry−','Ry＋','Rz−','Rz＋']


def vendor_d3_source():
    return '/*\n'+D3.with_name('D3-LICENSE').read_text()+'\n*/\n'+D3.read_text()


def prefix_counts(query, initial, total):
    if not 1<=query<=total:
        raise ValueError('Query outside original history')
    return dict(before=query-1 if query>initial else None,
                after=query if query>=initial else None)


def prediction_grid(pre, main, intervals=30):
    if len(pre)!=6 or len(set(main))!=2 or not all(0<=i<6 for i in main) or intervals<2:
        raise ValueError('Need a six-entry box and two distinct directions')
    axes=[sorted(set(np.linspace(0,30,intervals+1).tolist()+[float(pre[i])])) for i in main]
    points=np.tile(np.asarray(pre,float),(len(axes[0])*len(axes[1]),1))
    points[:,main]=np.array(list(product(*axes)))
    return axes,points


def state_digest(state):
    return digest(pack({k:state[k] for k in GP_KEYS}))


def render_cached(output):
    """Update presentation only, preserving the audited historical predictions."""
    payload=read(output/'data.json')
    markup=TEMPLATE.read_text().replace('@@ORBIT@@',ORBIT.read_text()).replace('@@STATE@@',STATE_JS.read_text())
    markup=markup.replace('@@MAPS@@',MAPS_JS.read_text())
    markup=markup.replace('@@D3@@',vendor_d3_source())
    markup=markup.replace('@@DATA@@',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</',r'<\/'))
    if len(markup.encode())>=1_000_000:raise ValueError('Visualization exceeds 1 MB')
    (output/'pre-bo-replay.html').write_text(markup)
    provenance=read(output/'provenance.json')
    provenance['render_code_sha256']={str(p):sha(p) for p in (Path(__file__),TEMPLATE,STATE_JS,MAPS_JS,ORBIT,D3)}
    provenance['rendered_html_sha256']=sha(output/'pre-bo-replay.html')
    write_json(output/'provenance.json',provenance)
    print(json.dumps(dict(rendered_bytes=len(markup.encode()),new_rollouts=0,gp_refits=0)))


def capture_frame(search, anchor, main, trained, origin):
    if len(search.state['observations'])!=trained:
        raise ValueError('Prediction includes a future observation')
    axes,points=prediction_grid(anchor,main,intervals=20)
    before=state_digest(search.state)
    predict=make_predictor(search,refit=False,include_constraints=True)
    values=predict(points[:,search.active])
    if state_digest(search.state)!=before:
        raise ValueError('Plotting predictions changed GP/RNG state')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite historical surface')
    return dict(trained=trained,anchor=list(anchor),axes=axes,
        mean=np.round(values[:,0],8).tolist(),solver_probability=np.round(values[:,3],5).tolist(),
        clearance_mean_mm=np.round(values[:,4],5).tolist(),
        clearance_sd_mm=np.round(values[:,5],4).tolist(),state_sha256=before,origin=origin)


def dominant_pre_axes(rows, active):
    peaks=np.zeros(6)
    for row in rows:
        stage=row.get('executed_release_extrema_deg',{}).get('pregrasp',{})
        if stage:
            values=[v for pair in zip(stage['negative'],stage['positive']) for v in pair]
            peaks=np.maximum(peaks,np.asarray(values,float))
    return tuple(sorted(sorted(active,key=lambda i:(-peaks[i],i))[:2]))


def verify_custom_plot_source(manifest):
    # This operation only refits archived search feedback, never executes the
    # backend. A whole-project fingerprint can change for unrelated UI/LIBERO
    # edits; still require every frozen search dependency and layout hash.
    if (any(sha(p)!=h for p,h in manifest['code_sha256'].items())
            or any(sha(c['layout_snapshot'])!=c['layout_sha256'] for c in manifest['cases'])):
        raise ValueError('Frozen search code or custom layout changed')
    from benchmark_seed_pre_grid_prior import code_fingerprint
    return dict(backend_matches_current=code_fingerprint()==manifest['backend_code_sha256'],
        backend_executed_during_plot=False,search_code_and_layout_hashes_matched=True)


def verify_archived_plot_source(manifest):
    """Audit archived model inputs without requiring today's rollout code."""
    if (any(sha(p)!=h for p,h in manifest['code_sha256'].items())
            or sha(PROTOCOL)!=manifest['protocol_sha256']
            or sha(Path(manifest['joint_source'])/'manifest.json')!=manifest['joint_manifest_sha256']):
        raise ValueError('Frozen search code, protocol or source manifest changed')
    from benchmark_seed_pre_grid_prior import code_fingerprint
    return dict(backend_matches_current=code_fingerprint()==manifest['backend_code_sha256'],
        backend_executed_during_plot=False,search_code_protocol_source_hashes_matched=True)


def build(source,case,output,main=None):
    source,output=source.resolve(),output.resolve()
    manifest=read(source/'manifest.json')
    custom=manifest.get('kind')=='custom_layout_sequential_t1'
    if custom:
        context_audit=verify_custom_plot_source(manifest)
    else:context_audit=verify_archived_plot_source(manifest)
    root=source/'cases'/case
    selection=read(root/'pregrasp/selection.json')
    path=root/'pregrasp/search.json'
    original_sha=sha(path)
    if original_sha!=selection['search_sha256']:
        raise ValueError('Changed original search')
    original=unpack(read(path)['state'])
    rows=original['observations']
    for row in rows:
        if (sha(row['raw_trial_path'])!=row['raw_trial_sha256']
                or row['actual_post_caps_deg']!=selection['fixed_post_caps_deg']):
            raise ValueError('Changed original observation or POST')
    settings=manifest['settings'];n0=selection['initial_queries'];total=len(rows)
    maximum=selection['design']['maximum_caps_deg']
    active=[i for i,v in enumerate(maximum) if v]
    if main is None:main=dominant_pre_axes(rows,active) if custom else (1,2)
    if len(active)<2 or len(set(main))!=2 or not set(main).issubset(active):
        raise ValueError('Require two distinct active displayed PRE directions')
    hidden=[i for i in active if i not in main]
    seed=stable_seed(settings['master_seed'],case,'pregrasp','sequential_continuous_t1')
    search=CapturedT1Search(maximum,seed,initial_caps=selection['design']['initial_caps_deg'],
        cache=Path(settings['cache']),burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'],restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'],duplicate_tolerance=settings['duplicate_tolerance'])
    search.captured_models={}
    frames=dict(before=[None]*total,after=[None]*total)
    for i,row in enumerate(rows):
        caps=search.ask()
        if caps!=row['pre_caps_deg']:
            raise ValueError(f'Cannot exactly reproduce original candidate #{i+1}')
        if i>=n0:
            # These models are exactly those used by the original ask(i+1).
            frames['before'][i]=capture_frame(search,row['actual_pre_caps_deg'],main,i,'original_next_candidate_model')
            frames['after'][i-1]=capture_frame(search,rows[i-1]['actual_pre_caps_deg'],main,i,'original_next_candidate_model')
        search.tell_outcome(caps,row)
        committed=search.state['observations'][-1]
        committed.update({k:v for k,v in row.items() if k not in (
            'index','pre_caps_deg','acquisition','probability_feasible')})
        if committed!=row:
            raise ValueError(f'Original feedback/acquisition differs at #{i+1}')
        print(json.dumps(dict(event='replayed_original_query',query=i+1,total=total,
            original_query_exact=True,new_rollouts=0)),flush=True)
    for key in GP_KEYS:
        if pack(search.state[key])!=pack(original[key]):
            raise ValueError(f'Historical replay failed exact final-state audit: {key}')
    if pack(search.state['diagnostics'])!=pack(original['diagnostics']):
        raise ValueError('Replayed acquisition diagnostics differ from original search')
    archived_state_sha=state_digest(search.state)
    # No next decision was made after the last original feedback. Label this
    # additional model fit explicitly, never as an archived selection model.
    search.captured_models={};search.fit_acquisition()
    frames['after'][-1]=capture_frame(search,rows[-1]['actual_pre_caps_deg'],main,total,'final_all_observations_refit')
    best=min((r for r in rows if r['success']),key=lambda r:r['velocity_rad_s'])
    final=capture_frame(search,best['actual_pre_caps_deg'],main,total,'final_all_observations_refit')
    observations=[]
    for i,row in enumerate(rows):
        if row['trajectory_complete']!=(row['observed_velocity_rad_s'] is not None):
            raise ValueError('Partial trajectory cannot have an objective point')
        observations.append(dict(query=i+1,initialization=i<n0,pre=row['actual_pre_caps_deg'],
            post=row['actual_post_caps_deg'],speed=row['observed_velocity_rad_s'],
            qualified=row['success'],complete=row['trajectory_complete'],reason=row['reason'],
            clearance_mm=None if row['minimum_clearance_m'] is None else row['minimum_clearance_m']*1000))
    zero=next(r for r in rows if not any(r['actual_pre_caps_deg']))
    payload=dict(case=case,labels=LABELS,main=list(main),hidden=hidden,observations=observations,
        initial=n0,total=total,nominal_speed=zero['observed_velocity_rad_s'],frames=frames,final=final,
        preview_ms=4000,exact_original_replay=True,archived_state_sha256=archived_state_sha,
        posterior_note='Before-point models and after #10..25 are original next-decision models; after #26 is an explicit final refit.',
        projection_note='All real 4D points are projected onto the two displayed axes. Off-slice points are hollow. The surface fixes hidden caps to the clicked point.',
        original_checkpoint=str(path),original_checkpoint_sha256=original_sha,new_rollouts=0,
        measured_slice_grid_used=False)
    if not custom:
        task,seed_part=case.split('/')
        task_name={'adjust_cylindrical_bottle':'扶圆柱瓶',
            'cylinder_to_narrow_box':'圆柱→窄盒',
            'geometry_region_cylinder_lying':'躺下圆柱→白区'}.get(task,task)
        payload.update(title=f'{task_name}｜seed {int(seed_part.removeprefix("seed_"))}｜PRE搜索',
            domain_note='历史连续0～30°搜索',
            reference_note='Δ速度基准：PRE=0，POST固定为原先行搜索结果',
            context_audit=context_audit)
    if custom:
        payload.update(title=f"竖直圆柱→白区｜自定义{case.rsplit('_',1)[-1]}｜PRE搜索",
            domain_note='本次重跑 · 连续0～30°',
            reference_note='Δ速度基准：PRE=0，POST固定为本次先行搜索结果',
            context_audit=context_audit)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'data.json',payload)
    markup=TEMPLATE.read_text().replace('@@ORBIT@@',ORBIT.read_text()).replace('@@STATE@@',STATE_JS.read_text())
    markup=markup.replace('@@MAPS@@',MAPS_JS.read_text())
    markup=markup.replace('@@D3@@',vendor_d3_source())
    markup=markup.replace('@@DATA@@',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    if len(markup.encode())>=1_000_000:raise ValueError('Visualization exceeds 1 MB')
    (output/'pre-bo-replay.html').write_text(markup)
    write_json(output/'provenance.json',dict(original_checkpoint=str(path),original_sha256=original_sha,
        code_sha256={p:sha(p) for p in (__file__,str(TEMPLATE),str(STATE_JS),str(MAPS_JS),str(ORBIT),str(D3),
            'visualize_pre_search_4d.py','continuous_t1_search.py')},
        exact_replay=True,final_gp_state_matched=True,diagnostics_matched=True,new_rollouts=0,
        measured_slice_grid_used=False))
    if sha(path)!=original_sha:raise ValueError('Historical source was modified')
    print(json.dumps(dict(complete=True,bytes=len(markup.encode()),output=str(output),
        exact_replay=True,new_rollouts=0)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--case',default=CASE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--main',nargs=2,type=int,help='Two displayed signed direction indices (0..5)')
    parser.add_argument('--render-only',action='store_true',help='Reuse audited GP predictions without refitting')
    args=parser.parse_args()
    if args.render_only:render_cached(args.output)
    else:build(args.source,args.case,args.output,main=args.main)
