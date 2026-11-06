"""Append the next 50 successes per task, then label only them with DSP +16.

Orchestration only: collection and annotation use the existing public entry
points. The first 50 episodes, videos and tolerance labels are immutable.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import collect_franka_nominal as collection
import label_franka_nominal_dsp as annotation
from tasktol.data import collector
from tasktol.data.instructions import validate_instructions

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT/'analysis_results/franka_next50_nominal_dsp_joint16_20261026'
BATCH_NAME = '20261026_next50_nominal_dsp16'
BASE_COUNT, TARGET_COUNT, EXTRA = 50, 100, 16
FILES = ('trajectory.json', 'main_rgb.mp4', 'wrist_rgb.mp4', 'tolerance_labels.json')


def lock(stack, path):
    handle = stack.enter_context(path.open('a+'))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f'Another collection/annotation process owns {path}') from error


def entries(job):
    return annotation.read(job.output_dir/'manifest.json')['episodes']


def validate_entries(rows, expected):
    if len(rows) != expected or [r['episode_index'] for r in rows] != list(range(expected)):
        raise ValueError(f'Expected {expected} successes with consecutive episode indices')
    seeds = [r['seed'] for r in rows]
    if any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate or invalid episode seeds')


def next_seed(job, rows):
    path = job.output_dir/'failed_episodes/manifest.json'
    failures = annotation.read(path)['failures'] if path.exists() else []
    attempted = {r['seed'] for r in rows + failures}
    if attempted != set(range(max(attempted)+1)):
        raise ValueError(f'Nonconsecutive attempted seeds in {job.task.task_id}; review before appending')
    return max(attempted)+1


def config_for(job, workers, maximum_attempts):
    return collector.CollectionConfig(robot_uid='panda', scene=job.scene.runtime_scene,
        task=job.task.runtime_task, output_dir=job.output_dir,
        batch_size=TARGET_COUNT, mode='append', workers=workers,
        maximum_attempts=maximum_attempts, maximum_frames=10000, width=640, height=480,
        environment_randomization_probability=1., variant_indices=job.variant_indices,
        sequential_seed_start=0)


def check_metadata(jobs, workers, maximum_attempts):
    for job in jobs:
        validate_instructions(job.task.task_id, job.task.instructions)
        expected = collector._task_metadata(config_for(job, workers, maximum_attempts), 'instructions.json')
        if annotation.read(job.output_dir/'task_metadata.json') != expected:
            raise ValueError(f'Current collector metadata differs for {job.task.task_id}; refusing mixed settings')


def freeze_plan(dataset, output, jobs, reference):
    """Freeze the original cohort once; retries never add another 50."""
    path = dataset/'collection_batches'/BATCH_NAME/'plan.json'
    if path.exists():
        plan = annotation.read(path)
        if (plan['dataset'] != str(dataset) or plan['output'] != str(output)
                or plan['target_per_task'] != TARGET_COUNT or plan['extra'] != EXTRA):
            raise ValueError('Changed extension configuration')
        annotation.verify_code(plan)
        verify_originals(plan)
        return path, plan
    prior = annotation.read(reference/'manifest.json')
    audit = annotation.read(reference/'completion_audit.json')
    if (prior['dataset'] != str(dataset) or not audit['complete']
            or audit['verified_labels'] != len(prior['jobs'])
            or audit['manifest_sha256'] != annotation.sha(reference/'manifest.json')):
        raise ValueError('Need the audited first-50 cohort from this dataset')
    old = {(j['task'], j['episode_index']): j for j in prior['jobs']}
    tasks = []
    for job in jobs:
        print(json.dumps(dict(event='protect_original_task', task=job.task.task_id,
            episodes=BASE_COUNT)), flush=True)
        rows = entries(job)
        validate_entries(rows, BASE_COUNT)
        retained = []
        for row in rows:
            original = old[(job.task.task_id, row['episode_index'])]
            episode = job.output_dir/row['path']
            if original['episode'] != str(episode.resolve()) or original['seed'] != row['seed']:
                raise ValueError('Original cohort identity changed')
            annotation.verify_base(original)
            annotation.load_rotation_tolerance(episode)
            retained.append(dict(episode=str(episode.resolve()), files_sha256={
                **original['files_sha256'], 'tolerance_labels.json': annotation.sha(episode/'tolerance_labels.json')}))
        tasks.append(dict(task=job.task.task_id,
            relative_path=str(job.output_dir.relative_to(dataset)),
            original_entries=rows, first_new_seed=next_seed(job, rows), retained=retained))
    plan = dict(dataset=str(dataset), output=str(output), base_per_task=BASE_COUNT,
        target_per_task=TARGET_COUNT, extra=EXTRA, tasks=tasks,
        created_utc=datetime.now(timezone.utc).isoformat(),
        reference_manifest=str(reference/'manifest.json'),
        reference_manifest_sha256=annotation.sha(reference/'manifest.json'),
        annotation_settings={**prior['settings'], 'extra': EXTRA},
        constraint_policy=annotation.read(reference/'constraint_policy.json'),
        original_collection_plan_sha256=annotation.sha(dataset/'collection_plan.json'),
        code_sha256={str(p.relative_to(ROOT)): annotation.sha(p) for p in annotation.source_files()})
    path.parent.mkdir(parents=True, exist_ok=True)
    annotation.write(path, plan)
    return path, plan


def verify_originals(plan):
    dataset = Path(plan['dataset'])
    for task in plan['tasks']:
        rows = annotation.read(dataset/task['relative_path']/'manifest.json')['episodes']
        if rows[:BASE_COUNT] != task['original_entries'] or not BASE_COUNT <= len(rows) <= TARGET_COUNT:
            raise ValueError(f'Original entries changed or quota exceeded: {task["task"]}')
        for original in task['retained']:
            annotation.verify_base(original)
    if annotation.sha(dataset/'collection_plan.json') != plan['original_collection_plan_sha256']:
        raise ValueError('Original collection plan changed')


def collect_next(jobs, plan, output, workers, maximum_attempts):
    started = time.monotonic()
    counts = {j.task.task_id: collection.read_counts(j) for j in jobs}
    errors = []

    def update(task_id, event=None):
        if event:
            counts[task_id] = event['episode_count'], event['failed_attempts']
        new = sum(max(0, min(n, TARGET_COUNT)-BASE_COUNT) for n, _ in counts.values())
        total = len(jobs)*(TARGET_COUNT-BASE_COUNT)
        status = dict(stage='collection', complete=new == total, new_successful_episodes=new,
            new_target=total, successful_episodes=sum(n for n, _ in counts.values()),
            target_episodes=len(jobs)*TARGET_COUNT, total_tasks=len(jobs),
            completed_tasks=sum(n == TARGET_COUNT for n, _ in counts.values()),
            failed_attempts=sum(f for _, f in counts.values()), current_task=task_id,
            workers=workers, errors=list(errors),
            tasks={t:dict(successful=n, failed=f, target=TARGET_COUNT) for t, (n, f) in counts.items()})
        annotation.write(output/'collection_progress.json', status)
        annotation.write(Path(plan['dataset'])/'progress.json', status)
        print(f'\rNew {collector._progress_bar(new, total)} | {task_id}: '
              f'{counts[task_id][0]}/{TARGET_COUNT} | tasks {status["completed_tasks"]}/{len(jobs)} '
              f'| failures={status["failed_attempts"]} | elapsed={(time.monotonic()-started)/60:.1f}m   ',
              end='', file=sys.stderr, flush=True)

    for job in jobs:
        collection._prepare_curated_instructions(job)
        update(job.task.task_id)
        try:
            collector.collect_batch(config_for(job, workers, maximum_attempts), target_total=TARGET_COUNT,
                progress_callback=lambda event, t=job.task.task_id: update(t, event))
        except (ValueError, RuntimeError) as error:
            errors.append(dict(task=job.task.task_id, error=str(error)))
            counts[job.task.task_id] = collection.read_counts(job)
            print(f'\nIncomplete {job.task.task_id}: {error}', file=sys.stderr, flush=True)
            update(job.task.task_id)
    print(file=sys.stderr, flush=True)
    if errors or any(n != TARGET_COUNT for n, _ in counts.values()):
        raise RuntimeError('Collection incomplete; progress saved. Rerun the same command to resume.')


def freeze_annotation_manifest(dataset, output, plan_path, plan):
    jobs = []
    for task in plan['tasks']:
        directory = dataset/task['relative_path']
        rows = annotation.read(directory/'manifest.json')['episodes']
        validate_entries(rows, TARGET_COUNT)
        _, registration = annotation.registry()[task['task']]
        descriptors = annotation.long_task_subtask_stage_rotation_masks(registration.runtime_task)
        for row in rows[BASE_COUNT:]:
            if row['seed'] < task['first_new_seed']:
                raise ValueError('Appended seed precedes the frozen continuation point')
            episode = directory/row['path']
            annotation.trajectory_sha256(episode)
            jobs.append(dict(task=task['task'], seed=row['seed'], episode_index=row['episode_index'],
                episode=str(episode.resolve()), semantic_count=max(1, len(descriptors)),
                relative_case=f'{task["task"]}/{row["path"]}',
                files_sha256={name: annotation.sha(episode/name) for name in FILES[:3]}))
    jobs.sort(key=lambda j: (j['episode_index'], j['task']))
    fixed = dict(dataset=str(dataset), settings=plan['annotation_settings'], jobs=jobs,
        collection_plan_sha256=plan['original_collection_plan_sha256'],
        extension_plan=str(plan_path), extension_plan_sha256=annotation.sha(plan_path),
        constraint_policy_sha256=annotation.digest(plan['constraint_policy']),
        code_sha256=plan['code_sha256'])
    policy_path = output/'constraint_policy.json'
    if policy_path.exists() and annotation.read(policy_path) != plan['constraint_policy']:
        raise ValueError('Clearance policy changed')
    if not policy_path.exists():
        annotation.write(policy_path, plan['constraint_policy'])
    path = output/'manifest.json'
    if path.exists():
        saved = annotation.read(path)
        if any(saved[k] != value for k, value in fixed.items()):
            raise ValueError('Changed appended annotation cohort or settings')
        return saved
    manifest = dict(fixed, created_utc=datetime.now(timezone.utc).isoformat())
    annotation.write(path, manifest)
    return manifest


def run(args):
    dataset, output, reference = args.dataset.resolve(), args.output.resolve(), args.reference.resolve()
    if output == reference or not dataset.is_dir():
        raise ValueError('Require the existing dataset and a separate new analysis directory')
    jobs = collection.collection_jobs(dataset, TARGET_COUNT)
    if len(jobs) != 25:
        raise ValueError('Expected all 25 registered training tasks')
    check_metadata(jobs, args.collect_workers, args.max_attempts_per_task)
    if args.dry_run:
        print(f'Dataset: {dataset}\nAppend 50 per task to 100; full DR; no-tolerance nominal collection')
        print(f'Collection workers={args.collect_workers}; DSP workers={args.workers}; extra={EXTRA}; EMA=10')
        for job in jobs:
            rows = entries(job)
            if not BASE_COUNT <= len(rows) <= TARGET_COUNT:
                raise ValueError('Unexpected current quota')
            print(f'  {job.task.task_id}: {len(rows)}/100, next seed={next_seed(job, rows)}')
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as pipeline:
        lock(pipeline, output/'.pipeline.lock')
        with ExitStack() as collection_locks:
            lock(collection_locks, dataset/'.collection.lock')
            lock(collection_locks, output/'.annotation.lock')
            print(json.dumps(dict(event='prepare_extension', dataset=str(dataset),
                target_per_task=TARGET_COUNT, extra=EXTRA, output=str(output))), flush=True)
            plan_path, plan = freeze_plan(dataset, output, jobs, reference)
            collect_next(jobs, plan, output, args.collect_workers, args.max_attempts_per_task)
            verify_originals(plan)
            manifest = freeze_annotation_manifest(dataset, output, plan_path, plan)
        # The existing formal labeler owns both dataset/annotation locks while
        # running. No duplicated search implementation or rollout is added.
        command = [sys.executable, '-u', str(ROOT/'label_franka_nominal_dsp.py'),
            '--dataset', str(dataset), '--output', str(output),
            '--workers', str(args.workers), '--extra', str(EXTRA)]
        print(json.dumps(dict(event='annotation_start', episodes=len(manifest['jobs']),
            extra=EXTRA, workers=args.workers, output=str(output))), flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
        with ExitStack() as audit_locks:
            lock(audit_locks, dataset/'.collection.lock')
            lock(audit_locks, output/'.annotation.lock')
            verify_originals(plan)
            status = annotation.read(output/'progress.json')
            if not status['complete']:
                raise RuntimeError('Annotation incomplete; inspect progress.json and rerun the same command')
            audit = annotation.read(output/'completion_audit.json')
            if (not audit['complete'] or audit['verified_labels'] != len(manifest['jobs'])
                    or audit['manifest_sha256'] != annotation.sha(output/'manifest.json')):
                raise ValueError('Appended annotation audit is incomplete')
            receipt = dict(complete=True, original_episodes_preserved=BASE_COUNT*len(jobs),
                appended_episodes=len(manifest['jobs']), dataset_episodes=TARGET_COUNT*len(jobs),
                extra=EXTRA, audit=audit, finished_utc=datetime.now(timezone.utc).isoformat())
            annotation.write(output/'completion_receipt.json', receipt)
            print(json.dumps(dict(event='complete', **receipt)), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=collection.DEFAULT_OUTPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--reference', type=Path, default=annotation.DEFAULT_OUTPUT)
    parser.add_argument('--collect-workers', type=int, default=6)
    parser.add_argument('--workers', type=int, default=8, help='DSP annotation workers')
    parser.add_argument('--max-attempts-per-task', type=int, default=10000)
    parser.add_argument('--dry-run', action='store_true', help='Validate metadata and print continuation; no writes or trials')
    args = parser.parse_args()
    if args.collect_workers < 1 or args.workers < 1 or args.max_attempts_per_task < TARGET_COUNT:
        parser.error('Require positive worker counts and attempt limit >=100')
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        code = run(args)
    except KeyboardInterrupt:
        print('\nInterrupted. Rerun the same command to resume; original episodes are preserved.', file=sys.stderr)
        code = 130
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        code = 2
    raise SystemExit(code)


if __name__ == '__main__':
    main()
