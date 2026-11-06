"""Retrospective, no-replay diagnosis of the basic three-model experiment."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import unpack
from benchmark_stage_joint_search import read
from benchmark_three_model_cbo import OUTPUT, summarize


def candidate_prediction(state, index):
    result=[]
    for d in state['diagnostics']:
        if index not in d['candidate_indices']:
            continue
        j=d['candidate_indices'].index(index)
        result.append(dict(after_queries=d['after_queries'],
            **{k:d[k][j] for k in ('probability_feasible','probability_solver','probability_clearance',
                 'cei','ei_rad_s','predicted_clearance_mm','predicted_clearance_sd_mm',
                 'predicted_velocity_rad_s','predicted_velocity_sd_rad_s') if k in d}))
    return result


def paired_divergence(a,b,truth):
    n=next((i for i,(x,y) in enumerate(zip(a['observations'],b['observations']))
            if x['index']!=y['index']),None)
    if n is None:
        return None
    diagnostics=[next(d for d in s['diagnostics'] if d['after_queries']==n) for s in (a,b)]
    if diagnostics[0]['probability_solver']!=diagnostics[1]['probability_solver'] or \
       diagnostics[0]['probability_clearance']!=diagnostics[1]['probability_clearance']:
        raise ValueError('Extra objective observations contaminated constraint random streams')
    if diagnostics[0]['candidate_indices']!=diagnostics[1]['candidate_indices']:
        raise ValueError('Different candidate set at first divergence')
    candidates=diagnostics[0]['candidate_indices']
    valid=[j for j,i in enumerate(candidates) if truth[i]['trajectory_complete']]
    eligible=[j for j,i in enumerate(candidates) if truth[i]['success']]
    scores=[]
    for s,d in zip((a,b),diagnostics):
        chosen=s['observations'][n]['index']
        j=candidates.index(chosen)
        def rmse(indices):
            if not indices or 'predicted_velocity_rad_s' not in d:
                return None
            return float(np.sqrt(np.mean([(d['predicted_velocity_rad_s'][j]-
                truth[candidates[j]]['observed_velocity_rad_s'])**2 for j in indices])))
        scores.append(dict(chosen_index=chosen,chosen_caps_deg=truth[chosen]['pre_caps_deg'],
            actual_success=truth[chosen]['success'],actual_velocity=truth[chosen]['observed_velocity_rad_s'],
            actual_clearance_mm=truth[chosen]['minimum_clearance_m']*1000
                if truth[chosen]['minimum_clearance_m'] is not None else None,
            predicted_velocity=d['predicted_velocity_rad_s'][j] if 'predicted_velocity_rad_s' in d else None,
            predicted_clearance_mm=d['predicted_clearance_mm'][j] if 'predicted_clearance_mm' in d else None,
            probability_feasible=d['probability_feasible'][j],
            ei_rad_s=d['ei_rad_s'][j] if 'ei_rad_s' in d else None,
            complete_holdout_velocity_rmse=rmse(valid),feasible_holdout_velocity_rmse=rmse(eligible)))
    return dict(first_different_query=n+1,t0=scores[0],t1=scores[1],
                constraint_predictions_identical=True)


def diagnose(output=OUTPUT):
    manifest,analysis=read(output/'manifest.json'),read(output/'analysis.json')
    cases=[]
    for c in manifest['cases']:
        truth=read(c['reference'])['points']
        optimum=min(p['velocity_rad_s'] for p in truth if p['success'])
        optimum_indices=[i for i,p in enumerate(truth) if p['success'] and p['velocity_rad_s']<=optimum+1e-9]
        item=dict(case=c['case'],domain_size=len(truth),contact_points=c['contact_points'],
            clearance_only_points=c['clearance_only_points'],optimum=optimum,
            optimum_indices=optimum_indices,grid_reasons=dict(Counter(p['reason'] for p in truth)),runs=[])
        for repeat in range(3):
            states={}
            for arm in ('a','b','t0','t1'):
                p=Path(c['sources'][f'{arm}_{repeat}']['path']) if arm in ('a','b') else \
                  output/'search'/c['case']/f'{arm}_{repeat:03d}.json'
                saved=read(p)
                state=unpack(saved['state'])
                states[arm]=state
                obs=state['observations'][:min(16,len(truth))]
                score=next(r for r in analysis['runs'] if (r['case'],r['arm'],r['repeat'])==
                           (c['case'],arm,repeat))
                item['runs'].append(dict(arm=arm,repeat=repeat,
                    reason_counts=dict(Counter(truth[o['index']]['reason'] for o in obs)),
                    best_regret_pct=score['regret_pct'],first_exact=score['first_exact'],
                    selected_indices=[o['index'] for o in obs],
                    optimum_predictions={str(i):candidate_prediction(state,i) for i in optimum_indices}
                        if arm in ('t0','t1') else None))
            item.setdefault('paired_velocity',[]).append(dict(repeat=repeat,
                divergence=paired_divergence(states['t0'],states['t1'],truth)))
        cases.append(item)
    subgroups={}
    for group in ('nonexhaustive','clearance_no_contact'):
        rows=[r for r in analysis['runs'] if (group=='nonexhaustive' and r['domain_size']>16) or
            (group=='clearance_no_contact' and r['clearance_failure_grid'] and not r['contact_grid'])]
        subgroups[group]={a:summarize([r for r in rows if r['arm']==a]) for a in ('a','b','t0','t1')}
    comparison=[]
    for c in cases:
        for r in c['paired_velocity']:
            d=r['divergence']
            if d is None:
                continue
            before,after=d['t0']['feasible_holdout_velocity_rmse'],d['t1']['feasible_holdout_velocity_rmse']
            comparison.append(dict(case=c['case'],repeat=r['repeat'],before=before,after=after))
    result=dict(subgroups=subgroups,cases=cases,first_divergence_velocity_rmse=comparison,
                constraints_pairing_verified=True)
    write_json(output/'diagnosis.json',result)
    print(subgroups)
    for c in cases:
        if c['case']=='geometry_region_cylinder_lying/layout_01':
            print('CONTACT',[(r['arm'],r['repeat'],r['reason_counts'],r['first_exact']) for r in c['runs']])
            print('OPTIMA',c['optimum_indices'])
            for r in c['runs']:
                if r['arm']=='t1':
                    print('OPTIMUM_PREDICTIONS',r['repeat'],r['optimum_predictions'])
    return result


if __name__=='__main__':
    diagnose()
