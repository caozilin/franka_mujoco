"""Frozen common-state geometry comparison; no physics or robot rollout.

Offline multistart/dense reference is numerical, not a global certificate.
"""
import json
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings,preprocess_so3_box,rotation_distance
from tasktol.tolerance.boundary_governor import govern_coordinate_box
from dataclasses import replace
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('analysis_results/so3_least_squares_20261025'))
    args=parser.parse_args()
    root=args.output_dir;root.mkdir(parents=True,exist_ok=True)
    frozen=[]
    for trace in sorted(root.glob('**/so3_l2_monitor/seed_*/[rt]*.json')):
     if trace.name not in ('rollout.json','trace.json'):continue
     candidates=[]
     for frame_index,f in enumerate(json.loads(trace.read_text())['rollout']):
      t=f.get('tolerance',{});g=t.get('so3_preprocessor')
      if g and f['phase'] in ('pregrasp','postgrasp'):
       candidates.append((frame_index,t))
     if not candidates:continue
     expanded=[item for item in candidates if item[1]['so3_preprocessor']['expansion_rad']>1e-7]
     selected=expanded[:2]+[candidates[len(candidates)//2],candidates[-1]]
     seen=set()
     for frame_index,t in selected:
      if frame_index in seen:continue
      seen.add(frame_index);frozen.append((str(trace.relative_to(root)),frame_index,t))
    rng=np.random.default_rng(20261025);settings=SO3PreprocessorSettings();B=settings.maximum_step_rad;rows=[];oracles=[]
    for k in range(320+len(frozen)):
     mask=np.array(list(itertools.product((False,True),repeat=3))[k%8]);axes=np.flatnonzero(mask)
     old=np.radians(rng.uniform(-30,30,3))*mask
     previous=Rotation.from_euler('xyz',old).as_matrix();reference=Rotation.from_rotvec(rng.uniform(-.035,.035,3)).as_matrix() if k%4 else np.eye(3)
     frame=Rotation.from_euler('z',rng.uniform(-np.pi,np.pi)).as_matrix() if k%4 else np.eye(3)
     # Previous nominal reference is identity; preserve spatial carry exactly.
     Q=frame.T@previous@reference.T@frame
     carry=Rotation.from_matrix(frame.T@previous@frame).as_euler('xyz')
     lo=-np.radians(rng.uniform(0,30,3))*mask;hi=np.radians(rng.uniform(0,30,3))*mask
     if k%3==0:lo=hi=np.zeros(3)
     origin='random'
     if k>=320:
      path,frame_index,t=frozen[k-320];g=t['so3_preprocessor'];c=t['coordinate_governor']
      mask=np.array(g['semantic_eligible_axes'],dtype=bool);axes=np.flatnonzero(mask)
      previous=np.array(g['previous_accepted_rotation']);reference=np.array(c['reference_rotation_matrix'])
      frame=np.array(t['tolerance_frame_rotation_matrix']);carry=np.array(c['carried_coordinates_rad'])
      raw=np.array(t['rotation_tolerance_rad_raw']).reshape(3,2);lo=-raw[:,0];hi=raw[:,1]
      Q=frame.T@previous@reference.T@frame;origin=dict(trace=path,frame_index=frame_index)
     methods={};objects={}
     for name,config in [('l1',replace(settings,expansion_objective='l1',max_starts=1)),('l1_multi',replace(settings,expansion_objective='l1')),('squared_l2',settings)]:
      result=preprocess_so3_box(previous,reference,frame,carry,lo,hi,mask,config);objects[name]=result
      methods[name]=result.as_dict()
     # Fixed ray: an independent conservative comparator, preserves Specific zero.
     start=np.where(mask,Rotation.from_matrix(Q).as_euler('xyz'),0.);end=np.clip(start,lo,hi)
     theta=lambda e:rotation_distance(Rotation.from_euler('xyz',e).as_matrix(),Q)
     ray=None
     if np.all(abs(start)<=np.radians(30)+1e-12) and theta(start)<=B:
      ray=start.copy();left=0.;right=1.
      if theta(end)<=B:ray=end
      else:
       for _ in range(40):
        mid=(left+right)/2;trial=start+mid*(end-start)
        if theta(trial)<=B:ray=trial;left=mid
        else:right=mid
     if ray is not None:
      residual=ray-np.clip(ray,lo,hi)
      methods['fixed_ray']=dict(usable=True,expansion_squared_rad2=float(residual@residual),witness=ray.tolist(),angle=theta(ray))
     else:methods['fixed_ray']=dict(usable=False)
     coord=govern_coordinate_box(carry,lo,hi,mask,np.radians(4.5));extra=np.maximum(lo-coord.lower,0.)+np.maximum(coord.upper-hi,0.)
     methods['old_euler']=dict(expansion_squared_rad2=float(extra@extra),strict_step_conflict=coord.strict_step_conflict.tolist())
     # Compare constraint-compatible candidates before interpreting objective values.
     semantic_ok=bool(np.all(coord.lower>=-np.pi/6-1e-12) and np.all(coord.upper<=np.pi/6+1e-12))
     methods['old_euler']['semantic_compatible']=semantic_ok
     if semantic_ok:
      check=preprocess_so3_box(previous,reference,frame,carry,coord.lower,coord.upper,mask,settings)
      methods['old_euler']['geometry_compatible']=check.latest_compatible
     else:methods['old_euler']['geometry_compatible']=False
     rows.append(dict(index=k,origin=origin,mask=mask.tolist(),carry=carry.tolist(),lo=lo.tolist(),hi=hi.tolist(),previous=previous.tolist(),reference=reference.tolist(),frame=frame.tolist(),methods=methods))
     if len(axes)>=2 and objects['squared_l2'].usable and objects['squared_l2'].expansion_rad>1e-7 and len(oracles)<24:
      # Independent matrix-distance/finite-difference multistart oracle, plus dense grid.
      grid=np.array(list(itertools.product(np.linspace(-30,30,31),repeat=len(axes))))
      es=np.zeros((len(grid),3));es[:,axes]=np.radians(grid)
      distances=(Rotation.from_euler('xyz',es).inv()*Rotation.from_matrix(Q)).magnitude()
      residual=es-np.clip(es,lo,hi);costs=np.sum(residual**2,axis=1)
      eligible=np.flatnonzero(distances<=B)
      seeds=[objects['squared_l2'].witness[axes]]
      seeds.extend(es[i,axes] for i in eligible[np.argsort(costs[eligible])[:8]])
      best=float('inf')
      for seed in seeds:
       def full(v):
        e=np.zeros(3);e[axes]=v;return e
       def objective(v):
        e=full(v);r=e-np.clip(e,lo,hi);return float(r@r)
       solved=minimize(objective,seed,method='SLSQP',bounds=[(-np.pi/6,np.pi/6)]*len(axes),constraints=[dict(type='ineq',fun=lambda v:B-theta(full(v)))],options={'maxiter':250,'ftol':1e-13})
       if theta(full(solved.x))<=B+1e-8:best=min(best,objective(solved.x))
      oracles.append(dict(index=k,online=objects['squared_l2'].expansion_squared_rad2,reference=None if not np.isfinite(best) else best,dense_best=None if not len(eligible) else float(min(costs[eligible]))))
    (root/'common_state_comparison.json').write_text(json.dumps(dict(rows=rows,offline_reference=oracles),indent=2))
    summary={}
    for name in ('l1','l1_multi','squared_l2','fixed_ray','old_euler'):
     selected=[r['methods'][name] for r in rows];values=[x['expansion_squared_rad2'] for x in selected if x.get('expansion_squared_rad2') is not None]
     summary[name]=dict(count=len(values),mean_squared_deg2=float(np.mean(values)*(180/np.pi)**2),sum_squared_deg2=float(sum(values)*(180/np.pi)**2))
    paired=[(r['methods']['l1']['expansion_squared_rad2'],r['methods']['squared_l2']['expansion_squared_rad2']) for r in rows if r['methods']['l1']['witness'] is not None and r['methods']['squared_l2']['witness'] is not None]
    summary['paired_l1_l2']=dict(count=len(paired),old_sum=float(sum(a for a,b in paired)*(180/np.pi)**2),new_sum=float(sum(b for a,b in paired)*(180/np.pi)**2),worse_over_1e_minus5_deg2=sum((b-a)*(180/np.pi)**2>1e-5 for a,b in paired))
    summary['reference_max_gap_deg2']=max((r['online']-r['reference'])*(180/np.pi)**2 for r in oracles if r['reference'] is not None)
    (root/'common_state_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

    for comparator in ('l1','l1_multi','fixed_ray','old_euler'):
     pairs=[]
     for row in rows:
      a=row['methods'][comparator];b=row['methods']['squared_l2']
      eligible=(a.get('witness') is not None if comparator in ('l1','l1_multi') else a.get('usable',False) if comparator=='fixed_ray' else a.get('geometry_compatible') is True)
      if eligible and b['witness'] is not None:pairs.append((a['expansion_squared_rad2'],b['expansion_squared_rad2']))
     summary['paired_'+comparator]=dict(count=len(pairs),comparator_sum_deg2=float(sum(a for a,b in pairs)*(180/np.pi)**2),squared_sum_deg2=float(sum(b for a,b in pairs)*(180/np.pi)**2))
    (root/'common_state_summary.json').write_text(json.dumps(summary,indent=2))

    for source in ('random','closed_loop'):
     selected=[r for r in rows if (r['origin']=='random')==(source=='random')]
     groups={}
     for comparator in ('l1','l1_multi','fixed_ray','old_euler'):
      pairs=[]
      for row in selected:
       a=row['methods'][comparator];b=row['methods']['squared_l2']
       eligible=(a.get('witness') is not None if comparator in ('l1','l1_multi') else a.get('usable',False) if comparator=='fixed_ray' else a.get('geometry_compatible') is True)
       if eligible and b['witness'] is not None:pairs.append((a['expansion_squared_rad2'],b['expansion_squared_rad2']))
      groups[comparator]=dict(count=len(pairs),comparator_sum_deg2=float(sum(a for a,b in pairs)*(180/np.pi)**2),squared_sum_deg2=float(sum(b for a,b in pairs)*(180/np.pi)**2),new_materially_worse=sum((b-a)*(180/np.pi)**2>1e-5 for a,b in pairs))
     summary[source]=dict(states=len(selected),comparisons=groups)
    (root/'common_state_summary.json').write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
