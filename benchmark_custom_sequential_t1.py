"""Fresh saved-layout POST->PRE searches using the current 60-case T1 pipeline.

Only initialize/freeze the public backend nominal plan and schedule existing
run_stage/evaluate calls. No planner, controller or execution loop lives here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from tasktol.data.annotation_io import discover, write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_seed_pre_grid_prior import code_fingerprint
from benchmark_sequential_continuous_t1_60 import run_stage, peak_annotation, stage_design
from benchmark_stage_joint_search import digest, read, sha
from continuous_t1_search import CONTINUOUS_CACHE
from tasktol.counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial, _setup_trial
from tasktol.simulation.layouts import CUSTOM_LAYOUT_ROOT

OUTPUT=Path('analysis_results/custom_upright01_03_sequential_t1_extra16_20261020')
TASK='geometry_region_cylinder_upright'
CODE_PATHS=(__file__,'benchmark_sequential_continuous_t1_60.py',
    'benchmark_joint_pre_post_t1_60.py','continuous_t1_search.py','benchmark_paper_cbo.py',
    'benchmark_paper_cbo_ablation.py','benchmark_paper_cbo_clearance_only.py',
    'benchmark_three_model_cbo.py','benchmark_three_model_uncensored.py',
    'benchmark_peak_label_robustness.py','tasktol/tolerance/grid.py',
    'tasktol/tolerance/labeling.py','uv.lock')


def declared_maximum(mask):
    if len(mask)!=3 or any(v not in (0,1) for v in mask):
        raise ValueError('Require three declared axis bits')
    return [30. if mask[i//2] else 0. for i in range(6)]


def custom_spec(case,snapshot):
    return CounterfactualTrialSpec(scene=case['runtime_scene'],task=case['runtime_task'],
        robot_uid=case['robot'],seed=case['seed'],environment_seed=-1,
        environment_randomization_probability=0.,scene_variant_index=case['variant_index'],
        custom_layout_path=str(snapshot),angle_deg=0,execution_mode='kinematic',
        controller_mode='sqp_release',sqp_loss_profile='delta_q_squared_only',
        sqp_loss_weights=(1.,0.,1.),sqp_squared_acceleration_weight=0.,
        sqp_max_time_s=0.,ipopt_max_iterations=20,
        kinematic_check_table_collisions=True,kinematic_record_robot_table_clearance=True,
        kinematic_continue_after_table_contact=True,kinematic_sampling_stride=1)


def verify_context(manifest):
    if (manifest['backend_code_sha256']!=code_fingerprint()
            or any(sha(p)!=h for p,h in manifest['code_sha256'].items())
            or any(sha(c['layout_snapshot'])!=c['layout_sha256'] for c in manifest['cases'])):
        raise ValueError('Frozen code/backend/layout changed')


def prepare(output,budget):
    if budget<0:raise ValueError('Require nonnegative extra budget')
    output=output.resolve()
    settings=dict(additional_budget=budget,sobol_points=1024,restarts=8,optimizer_maxiter=100,
        duplicate_tolerance=1e-8,burnin=100,mcmc_iters=10,master_seed=20261019,
        ema_weight=1.,cache=str(CONTINUOUS_CACHE.resolve()))
    if (output/'manifest.json').exists():
        manifest=read(output/'manifest.json')
        if manifest['settings']!=settings:raise ValueError('Changed search budget/settings')
        verify_context(manifest);return manifest
    layouts=sorted((c for c in discover(CUSTOM_LAYOUT_ROOT) if c['task_id']==TASK and
        c['layout_name'] in ('layout_01','layout_03')),key=lambda c:c['layout_name'])
    if len(layouts)!=2:raise ValueError('Require exact custom layouts 01 and 03')
    cases=[]
    for c in layouts:
        case_id=f"{TASK}/{c['layout_name']}"
        historical=Path('analysis_results/custom_layout_pre_grid_5deg_20261007')/case_id/'grid_config.json'
        old=read(historical)
        if old['case']['layout_sha256']!=c['layout_sha256']:
            raise ValueError('Saved layout differs from declared mask provenance')
        snapshot=output/'cases'/case_id/'layout.json'
        immutable_json(snapshot,read(c['source_path']))
        spec=custom_spec(c,snapshot)
        maximum=declared_maximum(old['pre_mask'])+declared_maximum(old['post_mask'])
        cases.append(dict(case=case_id,task_id=TASK,seed=c['seed'],layout_name=c['layout_name'],
            layout_snapshot=str(snapshot),layout_sha256=sha(snapshot),source_spec=asdict(spec),
            design=dict(maximum_caps_deg=maximum),mask_source=str(historical.resolve()),
            mask_source_sha256=sha(historical),
            expected_queries=sum(stage_design(maximum[i:i+6])['unique_initial_count']+budget for i in (0,6))))
    manifest=dict(kind='custom_layout_sequential_t1',cases=cases,settings=settings,
        backend_code_sha256=code_fingerprint(),code_sha256={p:sha(p) for p in CODE_PATHS},
        environment=environment_manifest(CONTINUOUS_CACHE),
        method='unchanged continuous T1: speed GP + complete-kinematic classifier + clearance GP',
        objective='full-trajectory mean joint velocity only',
        controller='same current 60-case generator: delta-q squared with EMA weight1',
        stage_order=['postgrasp','pregrasp'],bounds='task declared signed 0..30; no peak clipping/rounding',
        domain_randomization='off; exact saved custom layouts preserved',
        historical_outcomes_enter_models=False,clearance_threshold_m=.005,
        label_policy='PRE and POST actual release peaks from one final PRE-best rollout',shutdown=False)
    immutable_json(output/'manifest.json',manifest);return manifest


def run_case(job):
    case,manifest,output=job
    verify_context(manifest)
    root=Path(output)/'cases'/case['case'];base=CounterfactualTrialSpec(**case['source_spec'])
    started=time.monotonic()
    with patch('mujoco.mj_step',side_effect=AssertionError('Physics forbidden in annotation')):
        model,data,_,_,executor,metadata=_setup_trial(base,kinematic_only=True)
        if executor._pending_subtask_planners:raise ValueError('Require one complete subtask')
        nominal=dict(qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),body_pos=model.body_pos.tolist(),
            frames=[dict(position=f.position.tolist(),rotation=f.rotation.tolist(),
                gripper_closed=f.gripper_closed,phase=f.phase) for f in executor.frames],metadata=metadata)
        nominal_hash=digest(nominal)
        immutable_json(root/'nominal.json',dict(nominal,sha256=nominal_hash))
        prepared=PreparedNominalTrial(model,data,base.robot_uid,tuple(executor.frames),metadata)
        # The unchanged shared evaluator checks this metadata for every query.
        local_case=dict(case,source_domain_randomization=metadata)
        post=run_stage(root,local_case,'postgrasp',None,base,prepared,nominal_hash,manifest)
        pre=None if post['best'] is None else run_stage(root,local_case,'pregrasp',
            post['best']['post_caps_deg'],base,prepared,nominal_hash,manifest)
    best=None if pre is None else pre['best']
    stages=[s for s in (post,pre) if s is not None]
    report=dict(case=case['case'],task_id=TASK,layout_name=case['layout_name'],complete=True,
        status='selected' if best else 'no_feasible_post' if pre is None else 'no_feasible_pre',
        post=post,pre=pre,best=best,tolerance_annotation=peak_annotation(best),
        queries=sum(s['queries'] for s in stages),unique_replays=len(list((root/'evaluations').glob('*/trial.json'))),
        seconds=time.monotonic()-started,nominal_sha256=nominal_hash)
    write_json(root/'report.json',report)
    print(json.dumps(dict(event='case_complete',case=case['case'],status=report['status'],
        queries=report['queries'],seconds=report['seconds'])),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--additional-budget',type=int,default=16)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();os.environ.update(_THREAD_ENV)
    if args.workers<1:parser.error('Require positive worker count')
    manifest=prepare(args.output,args.additional_budget);reports=[];errors=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(2,args.workers)) as pool:
        futures={pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c for c in manifest['cases']}
        for f in as_completed(futures):
            try:reports.append(f.result())
            except Exception as e:
                error=dict(case=futures[f]['case'],error=f'{type(e).__name__}: {e}')
                errors.append(error);print(json.dumps(error),flush=True)
    summary=dict(complete=len(reports)==2 and not errors,cases=sorted(reports,key=lambda r:r['case']),
        errors=errors,seconds=time.monotonic()-start,manifest_sha256=sha(args.output/'manifest.json'))
    write_json(args.output/'summary.json',summary)
    print(json.dumps(dict(event='complete',complete=summary['complete'],errors=errors,seconds=summary['seconds'])),flush=True)
    return 0 if summary['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
