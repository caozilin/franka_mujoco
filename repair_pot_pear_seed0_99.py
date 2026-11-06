"""Conditionally replace pear-pot data for seeds 0..99, deleting old versions.

Only orchestrates the shared collector and existing audited DSP labeler.
New physical episodes and labels are staged and checked before any deletion.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time

import audit_pot_pear_dataset_contacts as audit
import collect_franka_nominal as collection
import extend_franka_nominal_dsp16 as extension
import label_franka_nominal_dsp as annotation

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'analysis_results/pot_pear_seed0_99_path_repair_20261026'
FILES = extension.FILES


def freeze_plan(dataset, output, job, *, accept_orchestration_update=False):
    path = output/'plan.json'
    if path.exists():
        plan = annotation.read(path)
        changed = {name: annotation.sha(ROOT/name) for name, digest in plan['code_sha256'].items()
                   if annotation.sha(ROOT/name) != digest}
        if changed and accept_orchestration_update:
            if set(changed) != {Path(__file__).name}:
                raise ValueError('Only this orchestration script may be amended; backend/search changes forbidden')
            amendment = dict(previous_plan_sha256=annotation.sha(path),
                previous_code_sha256={name: plan['code_sha256'][name] for name in changed},
                new_code_sha256=changed,
                reason='User confirmed seed71 robot-pot contact is acceptable: restore original '
                       'physical task-success criterion and retain pot contacts only as diagnostics; '
                       'backend, self/table collision rejection, 5mm label clearance, seeds, '
                       'DSP algorithm, and additional budget 16 unchanged',
                user_authorized_extra=16,
                robot_pot_contacts='diagnostic only; original task evaluator remains authoritative',
                utc=datetime.now(timezone.utc).isoformat())
            history_path = output/'orchestration_amendment_history.json'
            history = annotation.read(history_path) if history_path.exists() else []
            previous_path = output/'orchestration_amendment.json'
            if previous_path.exists():
                previous = annotation.read(previous_path)
                if previous not in history:
                    history.append(previous)
            history.append(amendment)
            annotation.write(history_path, history)
            annotation.write(output/'orchestration_amendment.json', amendment)
            plan['code_sha256'].update(changed)
            plan['extra'] = 16
            plan['physical_acceptance_policy'] = 'original task evaluator; robot-pot contacts are diagnostic only'
            annotation.write(path, plan)
        annotation.verify_code(plan)
        return plan
    manifest = annotation.read(job.output_dir/'manifest.json')
    failures = annotation.read(job.output_dir/'failed_episodes/manifest.json')
    successful = {r['seed']: r for r in manifest['episodes']}
    failed = {r['seed']: r for r in failures['failures']}
    if len(successful) != 100 or set(successful) & set(failed):
        raise ValueError('Expected original 100 successes and disjoint failures')
    if set(range(100)) - (set(successful) | set(failed)):
        raise ValueError('Missing original seed in 0..99')
    removed = [r for r in manifest['episodes'] if r['seed'] >= 100]
    free_indices = sorted(r['episode_index'] for r in removed)
    missing = sorted(set(range(100)) - set(successful))
    if len(missing) != len(free_indices):
        raise ValueError('Cannot retain 100 consecutive episode indices')
    replacements = dict(zip(missing, free_indices))
    rows = []
    for seed in range(100):
        old = successful.get(seed, failed.get(seed))
        rows.append(dict(old, originally_successful=seed in successful,
            replacement_index=old['episode_index'] if seed in successful else replacements[seed]))
    protected = {}
    # Protect all 25 tasks, including the labels and both camera streams.
    for other in collection.collection_jobs(dataset, 100):
        for row in annotation.read(other.output_dir/'manifest.json')['episodes']:
            folder = other.output_dir/row['path']
            protected[str(folder)] = {name: annotation.sha(folder/name) for name in FILES}
    plan = dict(dataset=str(dataset), task=str(job.output_dir), rows=rows,
        removed_seed_over_99=removed, old_manifest=manifest, old_failures=failures,
        protected=protected, code_sha256={str(p.relative_to(ROOT)): annotation.sha(p)
                                       for p in annotation.source_files()},
        created_utc=datetime.now(timezone.utc).isoformat(), extra=16,
        instruction='seeds 0..99; replace every triggered path regardless of prior outcome; '
                    'remove seed>=100; delete superseded versions after validation; no backups')
    annotation.write(path, plan)
    return plan


def collect(plan, output, workers):
    reports = {}
    ledger_path = output/'replacement_ledger.json'
    ledger = annotation.read(ledger_path) if ledger_path.exists() else {}
    installed = {r['seed'] for r in ledger.get('replaced', [])}
    pending_seed = ledger.get('pending', {}).get('seed')
    jobs = []
    for row in plan['rows']:
        if row['seed'] in installed or row['seed'] == pending_seed:
            reports[row['seed']] = annotation.read(output/'physical'/f"seed_{row['seed']}"/'report.json')
        else:
            jobs.append(row)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(audit.audit_episode, (row, str(output/'physical'), 'fixed')):
                   row for row in jobs}
        while pending:
            done, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                row = pending.pop(future)
                report = future.result()
                reports[row['seed']] = report
                print(json.dumps(dict(event='physical_complete', seed=row['seed'],
                    triggered=report['departure_rule_triggered'], verdict=report['verdict'],
                    unchanged_trajectory=report['reproduction']['exact'],
                    completed=len(reports), total=len(plan['rows']))), flush=True)
            annotation.write(output/'progress.json', dict(stage='physical_review',
                complete=False, completed=len(reports), total=len(plan['rows']), workers=workers,
                triggered=sorted(s for s, r in reports.items() if r['departure_rule_triggered']),
                seconds=time.monotonic()-started))
    return reports


def selected_rows(plan, reports):
    selected = []
    for row in plan['rows']:
        report = reports[row['seed']]
        # Ordinary robot-object contact is not a task failure in the shared
        # evaluator. Keep the full contact evidence, but do not invent an
        # additional physical acceptance condition for this dataset repair.
        if report['replayed_result']['success'] is not True:
            raise ValueError(f'New physical episode failed: seed {row["seed"]}')
        if report['departure_rule_triggered']:
            selected.append(row)
        elif not row['originally_successful'] or not report['reproduction']['exact']:
            raise ValueError(f'Non-triggered episode differs; needs review: seed {row["seed"]}')
    return selected


def label_manifests(plan, output, rows, reports):
    manifests = []
    for extra in (16,):
        original_run = annotation.DEFAULT_OUTPUT if extra == 32 else extension.DEFAULT_OUTPUT
        previous = annotation.read(original_run/'manifest.json')
        # User authorized a uniform additional budget of 16 for replacements.
        jobs = []
        for row in rows:
            episode = Path(reports[row['seed']]['recorded_episode'])
            annotation.trajectory_sha256(episode)
            jobs.append(dict(task=audit.TASK, seed=row['seed'], episode=str(episode.absolute()),
                episode_index=row['replacement_index'], semantic_count=3,
                relative_case=f'{audit.TASK}/seed_{row["seed"]:05d}',
                files_sha256={name: annotation.sha(episode/name) for name in FILES[:3]}))
        if not jobs:
            continue
        folder = output/f'labels_extra{extra}'
        folder.mkdir(parents=True, exist_ok=True)
        settings = dict(previous['settings'], extra=extra)
        manifest = dict(dataset=plan['dataset'], settings=settings, jobs=jobs,
            collection_plan_sha256=annotation.sha(Path(plan['dataset'])/'collection_plan.json'),
            code_sha256=plan['code_sha256'], repair_plan_sha256=annotation.sha(output/'plan.json'))
        path = folder/'manifest.json'
        if path.exists() and annotation.read(path) != manifest:
            old = annotation.read(path)
            different = {key for key in set(old) | set(manifest) if old.get(key) != manifest.get(key)}
            if (different - {'code_sha256', 'repair_plan_sha256', 'jobs'}
                    or not (output/'orchestration_amendment.json').exists()
                    or any((folder/'cases').rglob('checkpoint.json'))):
                raise ValueError('Repair annotation inputs changed')
            annotation.write(folder/'pre_search_source_amendment.json', dict(
                previous_manifest_sha256=annotation.sha(path), changed_fields=sorted(different),
                reason='Reviewed orchestration-only correction before any search observations'))
        annotation.write(path, manifest)
        annotation.write(folder/'constraint_policy.json',
                         annotation.read(original_run/'constraint_policy.json'))
        manifests.append((folder, manifest))
    return manifests


def safe_delete_episode(path, allowed_parent):
    """Only a validated single episode directory, never a workspace root."""
    path, allowed_parent = Path(path), Path(allowed_parent)
    valid_name = path.name.startswith('episode_') or (
        allowed_parent.name == 'failed_episodes' and path.name.startswith('attempt_'))
    if (path.parent.resolve() != allowed_parent.resolve() or path.is_symlink()
            or not valid_name or not path.is_dir()):
        raise ValueError(f'Unsafe episode deletion: {path}')
    shutil.rmtree(path)


def commit(plan, output, job, rows, reports):
    selected = {r['seed']: r for r in rows}
    ledger_path = output/'replacement_ledger.json'
    ledger = annotation.read(ledger_path) if ledger_path.exists() else dict(replaced=[], deleted=[])
    finished = {r['seed'] for r in ledger['replaced']}
    final_rows = [r for r in plan['old_manifest']['episodes'] if r['seed'] < 100]
    for row in rows:
        report = reports[row['seed']]
        staged = Path(report['recorded_episode'])
        target = job.output_dir/f"episode_{row['replacement_index']:04d}_seed_{row['seed']}"
        if row['seed'] not in finished:
            if not staged.exists() and target.exists() and ledger.get('pending', {}).get('seed') == row['seed']:
                expected = ledger['pending']['new_sha256']
                if any(annotation.sha(target/name) != digest for name, digest in expected.items()):
                    raise ValueError('Interrupted installation differs from pending transaction')
                staged.symlink_to(target, target_is_directory=True)
            annotation.load_rotation_tolerance(staged)
            new_hashes = {name: annotation.sha(staged/name) for name in FILES}
            old_path = job.output_dir/row['path']
            ledger['pending'] = dict(seed=row['seed'], target=str(target), staged=str(staged),
                                     new_sha256=new_hashes)
            annotation.write(ledger_path, ledger)
            # Staged files are complete before removing the old episode.
            # A crash here is recoverable from staging and the frozen plan.
            if target.exists():
                if {name: annotation.sha(target/name) for name in FILES} != new_hashes:
                    for name, digest in plan['protected'].get(str(target), {}).items():
                        if annotation.sha(target/name) != digest:
                            raise ValueError('Old target changed before replacement')
                    safe_delete_episode(target, job.output_dir)
            if not target.exists():
                staged.rename(target)
            annotation.load_rotation_tolerance(target)
            if any(annotation.sha(target/name) != digest for name, digest in new_hashes.items()):
                raise ValueError('Installed episode failed hash verification')
            # Keep audit paths valid without duplicating the new RGB streams.
            if not staged.is_symlink():
                if staged.exists():
                    safe_delete_episode(staged, staged.parent)
                staged.symlink_to(target, target_is_directory=True)
            if not row['originally_successful'] and old_path.exists():
                safe_delete_episode(old_path, job.output_dir/'failed_episodes')
            ledger['replaced'].append(dict(seed=row['seed'], episode=str(target),
                previous_path=str(old_path), previous_sha256=report['source_sha256'],
                files_sha256=new_hashes, old_version_deleted=True))
            ledger.pop('pending', None)
            annotation.write(ledger_path, ledger)
        record = dict(report['collected_record'], path=target.name)
        final_rows = [r for r in final_rows if r['seed'] != row['seed']]
        final_rows.append(record)
    # Do not delete the compensating 100..107 episodes until all missing
    # 0..99 episodes are successfully installed and independently labeled.
    final_rows.sort(key=lambda r: r['episode_index'])
    extension.validate_entries(final_rows, 100)
    if {r['seed'] for r in final_rows} != set(range(100)):
        raise ValueError('Final cohort must be exactly seeds 0..99')
    for row in plan['removed_seed_over_99']:
        path = job.output_dir/row['path']
        if path.exists():
            expected = plan['protected'][str(path)]
            if any(annotation.sha(path/name) != digest for name, digest in expected.items()):
                raise ValueError('Surplus episode changed before deletion')
            safe_delete_episode(path, job.output_dir)
        if row['seed'] not in ledger['deleted']:
            ledger['deleted'].append(row['seed'])
            annotation.write(ledger_path, ledger)
    manifest = dict(plan['old_manifest'], episodes=final_rows, episode_count=100,
        last_operation='conditional pear-pot path repair, exact seed cohort 0..99')
    annotation.write(job.output_dir/'manifest.json', manifest)
    failure_manifest = dict(plan['old_failures'])
    failure_manifest['failures'] = [r for r in failure_manifest['failures'] if r['seed'] not in selected]
    failure_manifest['failure_count'] = len(failure_manifest['failures'])
    annotation.write(job.output_dir/'failed_episodes/manifest.json', failure_manifest)
    protected = 0
    for folder, hashes in plan['protected'].items():
        path = Path(folder)
        if path.parent == job.output_dir and any(r['seed'] in selected or r['seed'] >= 100
                for r in plan['old_manifest']['episodes'] if job.output_dir/r['path'] == path):
            continue
        if any(annotation.sha(path/name) != digest for name, digest in hashes.items()):
            raise ValueError(f'Unrelated dataset episode changed: {path}')
        protected += 1
    for row in final_rows:
        annotation.load_rotation_tolerance(job.output_dir/row['path'])
    progress = annotation.read(Path(plan['dataset'])/'progress.json')
    progress['tasks'][audit.TASK].update(successful=100, failed=len(failure_manifest['failures']))
    progress['failed_attempts'] = sum(r['failed'] for r in progress['tasks'].values())
    progress['last_repair'] = str(ledger_path)
    annotation.write(Path(plan['dataset'])/'progress.json', progress)
    receipt = dict(complete=True, task=audit.TASK, successful_episodes=100, seeds=list(range(100)),
        replaced_seeds=sorted(selected), deleted_surplus_seeds=ledger['deleted'],
        unchanged_episodes_verified=protected, old_versions_retained=False,
        extra_queries_per_semantic_subtask=16,
        robot_pot_contact_diagnostic_seeds=sorted(s for s, report in reports.items()
                                                if report['pot_contacts']),
        physical_acceptance_policy='original task evaluator; robot-pot contacts are diagnostic only',
        finished_utc=datetime.now(timezone.utc).isoformat())
    annotation.write(output/'completion_receipt.json', receipt)
    annotation.write(Path(plan['dataset'])/'collection_batches/20261026_pot_pear_path_repair/receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--collect-workers', type=int, default=6)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--accept-orchestration-update', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    dataset = collection.DEFAULT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    if (output/'completion_receipt.json').exists():
        print(json.dumps(annotation.read(output/'completion_receipt.json')), flush=True)
        return
    job = next(j for j in collection.collection_jobs(dataset, 100) if j.task.task_id == audit.TASK)
    with ExitStack() as pipeline:
        extension.lock(pipeline, output/'.pipeline.lock')
        with ExitStack() as locks:
            extension.lock(locks, dataset/'.collection.lock')
            plan = freeze_plan(dataset, output, job,
                accept_orchestration_update=args.accept_orchestration_update)
            reports = collect(plan, output, args.collect_workers)
            rows = selected_rows(plan, reports)
            annotation.write(output/'selection.json', dict(seeds=[r['seed'] for r in rows],
                preserved=[r['seed'] for r in plan['rows'] if r not in rows]))
            manifests = label_manifests(plan, output, rows, reports)
        for folder, manifest in manifests:
            annotation.write(output/'progress.json', dict(stage='annotation', complete=False,
                episodes=len(manifest['jobs']), extra=manifest['settings']['extra'], output=str(folder)))
            subprocess.run([sys.executable, '-u', str(ROOT/'label_franka_nominal_dsp.py'),
                '--dataset', str(dataset), '--output', str(folder), '--workers', str(args.workers),
                '--extra', str(manifest['settings']['extra'])], check=True, cwd=ROOT)
            if not annotation.read(folder/'completion_audit.json')['complete']:
                raise ValueError('New labels did not pass independent audit')
        with ExitStack() as locks:
            extension.lock(locks, dataset/'.collection.lock')
            receipt = commit(plan, output, job, rows, reports)
            for folder, manifest in manifests:
                annotation.audit_all(folder, manifest)
            annotation.write(output/'progress.json', dict(stage='complete', **receipt))
            print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
