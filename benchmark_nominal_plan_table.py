"""First100 lying-cylinder/white-region seeds: shared four-candidate nominal table.

Both the new selection and legacy-strategy control call the one formal backend.
No execution/physics/controller loop is implemented in this experiment script.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial, _setup_trial
from tasktol.geometry import rotation_vector
from tasktol.simulation.nominal_plan_table import (
    DEFAULT_ROOT, code_digest, digest, frame_records, SELECTION_METRIC,
    ROTATION_SCORE_POLICY, rank_nominal_observations,
)
from tasktol.tasks.subtasks import identify_pick_place_subtasks

OUTPUT = Path("analysis_results/nominal_plan_rotation_first100_dr_stride2_20261011")
PROTOCOL = Path("experiment_records/2026-10-11_nominal_plan_table/rotation_penalty_protocol_zh.md")
SCENE = "Geometry Region - Lying Cylinder"
TASK = "Place the object on the paper region"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_spec(seed, *, selection=True):
    return CounterfactualTrialSpec(scene=SCENE, task=TASK, robot_uid="panda",
        seed=seed, environment_seed=seed, environment_randomization_probability=1.,
        execution_mode="kinematic", angle_deg=0, maximum_frames=600,
        kinematic_record_robot_table_clearance=True,
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1.,0.,0.),
        ipopt_max_iterations=20, sqp_max_time_s=0., nominal_plan_selection_enabled=selection)


def qualified(result):
    e = result["evaluation"]
    velocity = result["trajectory_kinematics"].get("mean_joint_velocity_rad_s")
    travel = result["trajectory_kinematics"].get("total_joint_travel_rad")
    complete = bool(e.get("trajectory_complete"))
    feasible = bool(result["task_success"] and complete and e.get("optimizer_feasible")
                    and velocity is not None and math.isfinite(velocity))
    minimum = e["robot_table_clearance"]["distribution"]["minimum_m"]
    return dict(feasible=feasible, trajectory_complete=complete,
                velocity_rad_s=velocity if feasible else None,
                total_joint_travel_rad=travel if feasible else None,
                minimum_clearance_m=minimum,
                annotation_5mm_pass=bool(feasible and minimum is not None and minimum>=.005),
                reason=result["termination_reason"])


def initialize(output, count, workers):
    config = dict(scene=SCENE, task=TASK, robot="panda", seeds=list(range(count)),
        workers=workers, backend_code_sha256=code_digest(), runner_sha256=sha(__file__),
        protocol_sha256=sha(PROTOCOL), spec=asdict(make_spec(0)), table_root=str(DEFAULT_ROOT.resolve()),
        domain_randomization="all enabled, p1; environment/episode/semantic seeds equal",
        comparison="same current backend; legacy mY selector vs four sparse nominal candidates, followed by full-rate replay",
        candidate_sampling_stride=2,
        nominal_cache_payload="v5; cumulative joint-space L2 travel plus relative rotation; state-free discrete selection, DR switch separated",
        selection_metric=SELECTION_METRIC, rotation_score_policy=dict(ROTATION_SCORE_POLICY),
        pre_post_tolerance="all0; 5mm annotation qualification recorded separately",
        candidate_parallelism="one seed/worker, four candidates sequential; total worker cap10")
    config = json.loads(json.dumps(config))
    path=output/"manifest.json"
    if path.exists() and read(path) != config:
        raise ValueError("Experiment conditions changed; use another output directory")
    write_json(path,config)
    return config


def evaluate(path, spec, manifest):
    identity = digest(dict(spec=asdict(spec), backend=manifest["backend_code_sha256"]))
    if path.exists():
        record=read(path)
        if record["identity"]!=identity:
            raise ValueError("Changed cached nominal evaluation")
        return record["result"], record["seconds"]
    started=time.monotonic()
    result=run_counterfactual_trial(spec).as_dict()
    seconds=time.monotonic()-started
    if result["termination_reason"].startswith("runner_error:"):
        raise RuntimeError(result["evaluation"])
    write_json(path,dict(identity=identity,seconds=seconds,result=result))
    return result,seconds


def seed_job(job):
    output, seed, manifest=job
    output=Path(output)
    if code_digest()!=manifest["backend_code_sha256"]:
        raise ValueError("Backend changed during experiment")
    root=output/f"seed_{seed:05d}"
    new,new_seconds=evaluate(root/"selected.json",make_spec(seed),manifest)
    old,old_seconds=evaluate(root/"legacy.json",make_spec(seed,selection=False),manifest)
    table=new["domain_randomization"].get("nominal_plan_table")
    if table is None:
        raise ValueError("New planner did not write a candidate table")
    entry=read(table["path"])
    if entry["content_sha256"]!=digest({k:v for k,v in entry.items() if k!='content_sha256'}):
        raise ValueError("Changed candidate table")
    if not entry["complete"] or len(entry["observations"])!=4:
        raise ValueError("Incomplete 2x2 nominal table")
    if any(new["domain_randomization"][k]!=old["domain_randomization"][k]
           for k in ('seed_routing','table_offset_m','white_region_footprints_xy_m','active_scene_bodies')):
        raise ValueError("New and legacy strategies initialized different scenes")
    rows=entry["observations"]
    for row in rows:
        assert row['physics_steps']==0
        assert row['feasible']==bool(row['trajectory_complete'] and row['optimizer_feasible']
            and row['termination_reason']=='kinematic_success' and row['velocity_rad_s'] is not None)
        assert row['annotation_5mm_pass']==bool(row['feasible']
            and row['minimum_clearance_m'] is not None and row['minimum_clearance_m']>=.005)
        assert 'result' not in row and 'frames' not in row
    assert all('frames' not in c for c in entry['candidates'])
    best=rank_nominal_observations(rows, entry['identity']['rotation_score_policy'])
    assert best==entry['selected_index']
    a,b=qualified(new),qualified(old)
    selected_rotation=None
    cached_initialization_seconds=None
    winner_regenerated_without_candidate_replay=False
    if best is not None:
        # Sparse screening is an estimate, not a proof of full-rate success
        # or metric identity. Keep the actual replay outcome in the summary.
        if entry['validation_settings'].get('kinematic_sampling_stride',1)==1:
            assert a['feasible']
        # A real shared-executor warm initialization must rebuild targets
        # without invoking even one candidate rollout or any physics step.
        started=time.monotonic()
        with patch('tasktol.counterfactual.runner.run_counterfactual_trial',
                   side_effect=AssertionError('Warm initialization revalidated candidates')), \
             patch('tasktol.counterfactual.runner.mujoco.mj_step',
                   side_effect=AssertionError('Warm initialization stepped physics')):
            _,data,handles,plan,executor,_=_setup_trial(make_spec(seed),kinematic_only=True)
        cached_initialization_seconds=time.monotonic()-started
        assert executor.last_planning_stats['nominal_plan_table']['cache_hit']
        frames=plan.frames
        assert digest(frame_records(frames))==rows[best]['reference_sha256']
        winner_regenerated_without_candidate_replay=True
        grasp=frames[identify_pick_place_subtasks(frames)[0].pregrasp_index].rotation
        from tasktol.simulation.robot import ee_pose
        home_rotation=ee_pose(data,handles)[1]
        selected_rotation=float(np.degrees(np.linalg.norm(rotation_vector(home_rotation.T@grasp))))
    row=dict(seed=seed, selected_candidate_id=entry['selected_candidate_id'],
        new=a, legacy=b, feasible_candidate_count=sum(r['feasible'] for r in rows),
        candidate_sampling_stride=entry['validation_settings'].get('kinematic_sampling_stride',1),
        screening_velocity_rad_s=rows[best]['velocity_rad_s'] if best is not None else None,
        screening_total_joint_travel_rad=rows[best]['total_joint_travel_rad'] if best is not None else None,
        selected_placement_rotation_deg=rows[best]['placement_rotation_deg'] if best is not None else None,
        selected_total_rotation_deg=rows[best]['total_rotation_deg'] if best is not None else None,
        selection_score=rows[best]['selection_score'] if best is not None else None,
        annotation_candidate_count=sum(r['annotation_5mm_pass'] for r in rows),
        table_path=table['path'],table_sha256=sha(table['path']),
        selected_grasp_rotation_from_home_deg=selected_rotation,
        cached_initialization_seconds=cached_initialization_seconds,
        winner_regenerated_without_candidate_replay=winner_regenerated_without_candidate_replay,
        new_seconds=new_seconds, legacy_seconds=old_seconds,
        velocity_improvement_pct=100*(b['velocity_rad_s']-a['velocity_rad_s'])/b['velocity_rad_s']
            if a['feasible'] and b['feasible'] else None,
        total_travel_improvement_pct=100*(b['total_joint_travel_rad']-a['total_joint_travel_rad'])/b['total_joint_travel_rad']
            if a['feasible'] and b['feasible'] and b['total_joint_travel_rad']>0 else None,
        raw_paths=dict(new=str((root/'selected.json').resolve()),legacy=str((root/'legacy.json').resolve())))
    write_json(root/'summary.json',row)
    return row


def summarize(output, manifest, errors=(), elapsed=None):
    rows=[read(output/f'seed_{seed:05d}/summary.json') for seed in manifest['seeds']
          if (output/f'seed_{seed:05d}/summary.json').exists()]
    gains=[r['velocity_improvement_pct'] for r in rows if r['velocity_improvement_pct'] is not None]
    payload=dict(complete=len(rows)==len(manifest['seeds']) and not errors,
        completed=len(rows),total=len(manifest['seeds']),errors=list(errors),results=rows,
        new_feasible=sum(r['new']['feasible'] for r in rows),
        legacy_feasible=sum(r['legacy']['feasible'] for r in rows),
        new_annotation_5mm=sum(r['new']['annotation_5mm_pass'] for r in rows),
        legacy_annotation_5mm=sum(r['legacy']['annotation_5mm_pass'] for r in rows),
        rescued_seeds=[r['seed'] for r in rows if r['new']['feasible'] and not r['legacy']['feasible']],
        regressed_seeds=[r['seed'] for r in rows if not r['new']['feasible'] and r['legacy']['feasible']],
        all_candidates_failed_seeds=[r['seed'] for r in rows if r['feasible_candidate_count']==0],
        velocity_better_seeds=[r['seed'] for r in rows if r['velocity_improvement_pct'] is not None and r['velocity_improvement_pct']>1e-6],
        velocity_worse_seeds=[r['seed'] for r in rows if r['velocity_improvement_pct'] is not None and r['velocity_improvement_pct']< -1e-6],
        mean_velocity_improvement_pct=statistics.mean(gains) if gains else None,
        median_velocity_improvement_pct=statistics.median(gains) if gains else None,
        elapsed_seconds=elapsed, candidate_evaluations=4*len(rows),
        new_mean_seconds=statistics.mean(r['new_seconds'] for r in rows) if rows else None,
        legacy_mean_seconds=statistics.mean(r['legacy_seconds'] for r in rows) if rows else None)
    warm_times=[r['cached_initialization_seconds'] for r in rows if r['cached_initialization_seconds'] is not None]
    payload.update(
        cache_reuse_verified=sum(r['winner_regenerated_without_candidate_replay'] for r in rows),
        mean_cached_initialization_seconds=statistics.mean(warm_times) if warm_times else None,
        nominal_table_mean_bytes=statistics.mean(Path(r['table_path']).stat().st_size for r in rows) if rows else None)
    travel_gains=[r['total_travel_improvement_pct'] for r in rows if r['total_travel_improvement_pct'] is not None]
    payload.update(selection_metric=SELECTION_METRIC, rotation_score_policy=dict(ROTATION_SCORE_POLICY),
        total_travel_better_seeds=[r['seed'] for r in rows if r['total_travel_improvement_pct'] is not None and r['total_travel_improvement_pct']>1e-6],
        total_travel_worse_seeds=[r['seed'] for r in rows if r['total_travel_improvement_pct'] is not None and r['total_travel_improvement_pct']< -1e-6],
        mean_total_travel_improvement_pct=statistics.mean(travel_gains) if travel_gains else None,
        grasp_over90_seeds=[r['seed'] for r in rows if r['selected_grasp_rotation_from_home_deg'] is not None and r['selected_grasp_rotation_from_home_deg']>90])
    payload['either_rotation_over90_seeds']=[r['seed'] for r in rows if (
        r['selected_grasp_rotation_from_home_deg'] is not None and r['selected_grasp_rotation_from_home_deg']>90
        or r['selected_placement_rotation_deg'] is not None and r['selected_placement_rotation_deg']>90)]
    write_json(output/'summary.json',payload)
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if not 1<=args.count<=100 or not 1<=args.workers<=10:
        p.error('Count1..100, workers1..10 required')
    os.environ.update(_THREAD_ENV)
    manifest=initialize(args.output,args.count,args.workers)
    if args.prepare_only:return
    errors=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(seed_job,(str(args.output),seed,manifest)):seed for seed in manifest['seeds']}
        for future in as_completed(futures):
            try:future.result()
            except Exception as error:
                record=dict(seed=futures[future],error=f'{type(error).__name__}: {error}')
                errors.append(record)
                write_json(args.output/f"seed_{record['seed']:05d}/error.json",record)
            summary=summarize(args.output,manifest,errors,time.monotonic()-start)
            print({k:summary[k] for k in ('completed','total','new_feasible','legacy_feasible','errors','elapsed_seconds')},flush=True)
    if not summary['complete']:raise RuntimeError('Incomplete experiment; checkpoints saved')
    write_json(args.output/'completion.json',{k:v for k,v in summary.items() if k!='results'})


if __name__=='__main__':main()
