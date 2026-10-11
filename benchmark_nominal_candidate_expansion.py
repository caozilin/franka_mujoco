"""Populate training-task strategy tables through the sole formal backend."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from tasktol.simulation.nominal_plan_table import code_digest, digest, write_record
from tasktol.tasks.planning.nominal_candidates import ELIGIBLE_TASK_IDS


def initialize_worker():
    os.environ.update({name: '1' for name in
        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})


def make_spec(task_id, seed, robot, dr):
    from tasktol.data.task_sets import training_tasks
    from tasktol.counterfactual.runner import CounterfactualTrialSpec
    tasks = {t.task_id: (s.runtime_scene, t.runtime_task) for s, t in training_tasks()}
    scene, task = tasks[task_id]
    return CounterfactualTrialSpec(scene=scene, task=task, seed=seed, robot_uid=robot,
        environment_seed=seed if dr else -1, environment_randomization_probability=1. if dr else 0.,
        execution_mode='kinematic', angle_deg=0, maximum_frames=2000,
        kinematic_record_robot_table_clearance=True,
        sqp_loss_profile='delta_q_squared_only', sqp_loss_weights=(1., 0., 0.),
        sqp_max_time_s=0., nominal_plan_selection_enabled=True)


def job(args):
    task_id, seed, robot, dr, output, backend = args
    from tasktol.counterfactual.runner import run_counterfactual_trial
    if code_digest() != backend:
        raise ValueError('Backend changed during screening; use a fresh output directory')
    spec = make_spec(task_id, seed, robot, dr)
    identity = digest(dict(spec=asdict(spec), backend=backend))
    path = Path(output) / task_id / f'seed_{seed:05d}.json'
    if path.exists():
        record = json.loads(path.read_text())
        if record.get('identity') != identity or record.get('content_sha256') != digest(
                {k: v for k, v in record.items() if k != 'content_sha256'}):
            raise ValueError(f'Changed/corrupt experiment record: {path}')
        return record
    started = time.monotonic()
    result = run_counterfactual_trial(spec)
    if result.termination_reason.startswith('runner_error:'):
        raise RuntimeError(f'{task_id}/{seed}: {result.evaluation}')
    record = dict(identity=identity, task_id=task_id, seed=seed,
                  seconds=time.monotonic() - started, result=result.as_dict())
    write_record(path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=sorted(ELIGIBLE_TASK_IDS), default=sorted(ELIGIBLE_TASK_IDS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--seed-count', type=int, help='Use seeds 0..count-1 instead of --seeds')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--robot', choices=['panda', 'xarm7', 'ur5e'], default='panda')
    parser.add_argument('--no-domain-randomization', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('analysis_results/nominal_candidate_expansion_20261011'))
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 10 or args.seed_count is not None and args.seed_count < 1:
        parser.error('Require workers 1..10 and positive seed-count')
    seeds = list(range(args.seed_count)) if args.seed_count is not None else sorted(set(args.seeds))
    tasks = sorted(set(args.tasks))
    backend = code_digest()
    manifest = dict(tasks=tasks, seeds=seeds, robot=args.robot,
        domain_randomization_enabled=not args.no_domain_randomization,
        backend=backend, experiment_sha256=digest(Path(__file__).read_text()),
        spec_example=asdict(make_spec(tasks[0], seeds[0], args.robot, not args.no_domain_randomization)))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if {k: v for k, v in saved.items() if k != 'content_sha256'} != json.loads(json.dumps(manifest)):
            parser.error('Experiment conditions changed; select a fresh --output')
    write_record(manifest_path, manifest)
    jobs = [(task, seed, args.robot, not args.no_domain_randomization,
             str(args.output), backend) for task in tasks for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker) as pool:
        futures = [pool.submit(job, j) for j in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            e = row['result']['evaluation']
            print(f"{len(rows)}/{len(jobs)} {row['task_id']} seed={row['seed']} "
                  f"{row['result']['termination_reason']} complete={e.get('trajectory_complete')} "
                  f"seconds={row['seconds']:.2f}", flush=True)
    summary = dict(manifest=manifest, completed=len(rows),
        feasible=sum(r['result']['task_success'] and r['result']['evaluation'].get('trajectory_complete', False) for r in rows),
        rows=[dict(task_id=r['task_id'], seed=r['seed'], seconds=r['seconds'],
              task_success=r['result']['task_success'], termination_reason=r['result']['termination_reason'],
              complete=r['result']['evaluation'].get('trajectory_complete', False),
              tables=r['result']['domain_randomization'].get('nominal_plan_tables',
                  [r['result']['domain_randomization']['nominal_plan_table']]
                  if r['result']['domain_randomization'].get('nominal_plan_table') else []))
              for r in sorted(rows, key=lambda r: (r['task_id'], r['seed']))])
    write_record(args.output / 'summary.json', summary)
    print(json.dumps(dict(completed=summary['completed'], feasible=summary['feasible']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
