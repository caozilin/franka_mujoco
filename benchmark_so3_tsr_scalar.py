"""Geometry/replay diagnostics for TSR scalar recovery; no robot execution loop.

Physical experiments use benchmark_so3_tolerance_preprocessor.py's maintained
backend. This file only validates frozen geometry and aggregates its FK audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_so3_tolerance_preprocessor import distribution, write_json
from tasktol.tolerance.so3_preprocessor import (
    SO3PreprocessorSettings, preprocess_so3_box, rotation_distance,
)

CONFIGS = {'joint': SO3PreprocessorSettings(),
           'tsr_scalar': SO3PreprocessorSettings(recovery_strategy='tsr_scalar')}
DEG2 = (180./np.pi)**2


def evaluate(previous, reference, frame, carry, lower, upper, mask):
    results = {}
    for name, config in CONFIGS.items():
        result = preprocess_so3_box(previous, reference, frame, carry, lower, upper, mask, config)
        if result.usable:
            candidate = frame@Rotation.from_euler('xyz', result.witness).as_matrix()@frame.T@reference
            assert rotation_distance(candidate, previous) <= config.maximum_step_rad+1.e-8
            np.testing.assert_array_equal(result.witness[~mask], 0.)
            assert np.all(result.lower >= np.where(mask, config.semantic_lower, 0.)-1.e-10)
            assert np.all(result.upper <= np.where(mask, config.semantic_upper, 0.)+1.e-10)
            np.testing.assert_allclose(result.lower, np.minimum(lower, result.witness), atol=1.e-10)
            np.testing.assert_allclose(result.upper, np.maximum(upper, result.witness), atol=1.e-10)
        if name == 'tsr_scalar':
            assert result.optimization_starts == 0
        results[name] = result.as_dict()
    return results


def aggregate(rows):
    report = {}
    for name in CONFIGS:
        selected = [r['methods'][name] for r in rows]
        report[name] = dict(states=len(selected), usable=sum(r['witness'] is not None for r in selected),
            statuses=dict(Counter(r['status'] for r in selected)),
            timing_by_dimension=[dict(dimension=d, **distribution([r['elapsed_ms'] for r in selected
                if r['dimension']==d])) for d in range(4) if any(r['dimension']==d for r in selected)])
    paired = [r for r in rows if all(r['methods'][n]['witness'] is not None for n in CONFIGS)]
    report['paired'] = dict(count=len(paired),
        joint_squared_deg2=sum(r['methods']['joint']['expansion_squared_rad2'] for r in paired)*DEG2,
        scalar_squared_deg2=sum(r['methods']['tsr_scalar']['expansion_squared_rad2'] for r in paired)*DEG2,
        scalar_materially_worse=sum((r['methods']['tsr_scalar']['expansion_squared_rad2']-
            r['methods']['joint']['expansion_squared_rad2'])*DEG2>1.e-5 for r in paired),
        scalar_materially_better=sum((r['methods']['joint']['expansion_squared_rad2']-
            r['methods']['tsr_scalar']['expansion_squared_rad2'])*DEG2>1.e-5 for r in paired),
        compatible_disagreements=sum(r['methods']['joint']['latest_compatible'] !=
            r['methods']['tsr_scalar']['latest_compatible'] for r in rows))
    return report


def geometry(root):
    rng = np.random.default_rng(20261025)
    rows = []
    for mask_values in itertools.product((False, True), repeat=3):
        mask = np.array(mask_values)
        for kind in ('compatible', 'collapse', 'moving_reference'):
            for index in range(150):
                b = np.radians(rng.uniform(-30.,30.,3))*mask
                frame = Rotation.from_euler('z', rng.uniform(-np.pi,np.pi)).as_matrix()
                ref = Rotation.random(random_state=rng).as_matrix()
                previous = frame@Rotation.from_euler('xyz',b).as_matrix()@frame.T@ref
                carry = b.copy()
                lo = -np.radians(np.full(3,30.))*mask
                hi = -lo
                if kind == 'collapse':lo=hi=np.zeros(3)
                if kind == 'moving_reference':
                    ref=Rotation.from_rotvec(rng.uniform(-np.radians(4.5),np.radians(4.5),3)).as_matrix()@ref
                    frame=Rotation.from_euler('z',rng.uniform(-.12,.12)).as_matrix()@frame
                    lo=-np.radians(rng.uniform(0.,20.,3))*mask
                    hi=np.radians(rng.uniform(0.,20.,3))*mask
                rows.append(dict(mask=mask.tolist(),kind=kind,index=index,
                    previous=previous.tolist(),reference=ref.tolist(),frame=frame.tolist(),
                    lower=lo.tolist(),upper=hi.tolist(),carry=carry.tolist(),
                    methods=evaluate(previous,ref,frame,carry,lo,hi,mask)))
    write_json(root/'tsr_geometry.json',dict(seed=20261025,settings={n:asdict(c) for n,c in CONFIGS.items()},rows=rows))
    write_json(root/'tsr_geometry_summary.json',aggregate(rows))
    limitations=[]
    for row in rows:
        scalar=row['methods']['tsr_scalar']
        if scalar['status'] != 'scalar_path_unresolved':continue
        f=np.array(row['frame']);ref=np.array(row['reference']);previous=np.array(row['previous'])
        target=f.T@previous@ref.T@f
        b=Rotation.from_matrix(target).as_euler('xyz')
        lo=np.array(row['lower']);hi=np.array(row['upper']);mask=np.array(row['mask'])
        p=np.clip(b,lo,hi);delta=np.where(mask,b-p,0.)
        e=p[None,:]+np.linspace(0.,scalar['scalar_semantic_cap'],10001)[:,None]*delta
        angles=(Rotation.from_euler('xyz',e).inv()*Rotation.from_matrix(target)).magnitude()
        limitations.append(dict(mask=mask.tolist(),b_deg=np.degrees(b).tolist(),
            lower_deg=np.degrees(lo).tolist(),upper_deg=np.degrees(hi).tolist(),
            path_dense_minimum_deg=float(np.degrees(min(angles))),dense_samples=10001,
            joint_witness_deg=np.degrees(row['methods']['joint']['witness']).tolist(),
            joint_witness_angle_deg=float(np.degrees(row['methods']['joint']['witness_angle_rad'])),
            note='Dense path scan is numerical evidence, not a continuous minimum certificate.'))
    write_json(root/'tsr_path_limitations.json',dict(cases=limitations))


def replay(root):
    rows=[]
    # Same synthetic inputs and historical states used by the preceding report.
    historical=Path('analysis_results/so3_least_squares_20261025/common_state_comparison.json')
    if historical.exists():
        for row in json.loads(historical.read_text())['rows']:
            mask=np.array(row['mask'],dtype=bool)
            values=[np.array(row[k]) for k in ('previous','reference','frame','carry','lo','hi')]
            rows.append(dict(origin=dict(source='preceding_comparison',index=row['index']),
                methods=evaluate(*values,mask)))
    # Freeze both current trajectories; no second physical rollout is created.
    for trace in sorted(root.glob('**/so3_*_monitor/seed_*/[rt]*.json')):
        if trace.name not in ('trace.json','rollout.json'):continue
        eligible=[]
        for i,f in enumerate(json.loads(trace.read_text())['rollout']):
            t=f.get('tolerance',{});g=t.get('so3_preprocessor')
            if g and f['phase'] in ('pregrasp','postgrasp'):eligible.append((i,t))
        if not eligible:continue
        expanded=[item for item in eligible if item[1]['so3_preprocessor']['expansion_rad'] not in (None,0.)]
        selected=expanded[:2]+[eligible[len(eligible)//2],eligible[-1]];seen=set()
        for i,t in selected:
            if i in seen:continue
            seen.add(i);g=t['so3_preprocessor'];c=t['coordinate_governor']
            mask=np.array(g['semantic_eligible_axes'],dtype=bool)
            raw=np.array(t['rotation_tolerance_rad_raw']).reshape(3,2)
            results=evaluate(np.array(g['previous_accepted_rotation']),np.array(c['reference_rotation_matrix']),
                np.array(t['tolerance_frame_rotation_matrix']),np.array(c['carried_coordinates_rad']),
                -raw[:,0],raw[:,1],mask)
            rows.append(dict(origin=dict(trace=str(trace.relative_to(root)),frame_index=i),methods=results))
    write_json(root/'tsr_replay.json',dict(rows=rows))
    write_json(root/'tsr_replay_summary.json',aggregate(rows))


def summarize(root):
    records=json.loads((root/'independent_audit.json').read_text())['episodes']
    groups=[]
    for kind in ('empty','tasks'):
        for mode in ('so3_l2_monitor','so3_l2_reject','so3_tsr_monitor','so3_tsr_reject'):
            selected=[r for r in records if r['kind']==kind and r['mode']==mode]
            if not selected:continue
            row=dict(kind=kind,mode=mode,episodes=len(selected),finished=sum(r['finished'] for r in selected),
                task_success=None if kind=='empty' else sum(r['task_success'] for r in selected))
            for key in ('stable_frames','independent_accepted_frames','rejected_frames',
                        'independent_published_over_budget','zero_boundary_expansion_frames',
                        'unresolved_or_empty_frames','mask_changes','effective_expansion_squared_deg2_sum'):
                row[key]=sum(r[key] for r in selected)
            row['maximum_accepted_fk_step_deg']=max(r['independent_fk_angle_deg']['maximum'] for r in selected)
            for key in ('wall_ms_samples','core_ms_samples','preprocessing_ms_samples'):
                samples=[v for r in selected for v in r[key]]
                row[key.replace('_samples','')]=distribution(samples)
                if key=='wall_ms_samples':row['wall_over_100ms_frames']=sum(v>100. for v in samples)
            events=[e for r in selected for e in r['recovery_events']]
            row['recovered_events']=sum(e['recovered'] for e in events)
            row['censored_events']=sum(not e['recovered'] for e in events)
            row['recovery_frames']=distribution([e['frames'] for e in events if e['recovered']])
            groups.append(row)
    result=dict(episodes=len(records),groups=groups,
        max_fk_error_rad=max(r['independent_fk_max_error_rad'] for r in records),
        max_boundary_replay_error_rad=max(r['preprocessing_replay_max_boundary_error_rad'] for r in records),
        failures=[{k:r[k] for k in ('kind','name','pattern','mode','seed','termination')}
            for r in records if not r['finished'] or r['task_success'] is False])
    write_json(root/'tsr_closed_summary.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('analysis_results/so3_tsr_scalar_20261025'))
    parser.add_argument('--group',choices=('geometry','replay','summary'),required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    {'geometry':geometry,'replay':replay,'summary':summarize}[args.group](args.output_dir)


if __name__=='__main__':main()
