"""Refresh only the pear-pot task through existing DSP and physical collector.

Staged labels and rollouts must pass before replacing either dataset. Reuses
the public backends, per-point checkpoints, and the existing 80/20 ranking.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import multiprocessing
from pathlib import Path
import time

import build_franka_mixed20 as mixed
import collect_franka_nominal as nominal
import extend_franka_nominal_dsp16 as extension
import label_franka_nominal_dsp as annotation
from install_verified_long_task_replays import atomic_copy

ROOT = Path(__file__).resolve().parent
TASK = 'round_handle_pot_pear_sequence'
OUTPUT = ROOT/'analysis_results/pot_pear_post001_dsp16_20261027'
DATASET = ROOT/'datasets/franka_nominal80_tolerance20'


def verify_hashes(hashes):
    for path, digest in hashes.items():
        if annotation.sha(Path(path)) != digest:
            raise ValueError(f'Protected input changed: {path}')


def replace_checked(source, target, old_digest):
    """Accept only the frozen old file or this exact new file on resume."""
    source, target = Path(source), Path(target)
    digest = annotation.sha(source)
    if annotation.sha(target) not in (old_digest, digest):
        raise ValueError(f'Concurrent target edit: {target}')
    if annotation.sha(target) != digest:
        atomic_copy(source, target)
    if annotation.sha(target) != digest:
        raise ValueError(f'Installed hash mismatch: {target}')


def prepare(source, dataset, output):
    path = output/'plan.json'
    if path.exists():
        plan = annotation.read(path)
        if plan['source'] != str(source) or plan['dataset'] != str(dataset):
            raise ValueError('Dataset roots changed')
        annotation.verify_code(annotation.read(output/'search/manifest.json'))
        verify_hashes(plan['protected'])
        return plan
    job = nominal.collection_jobs(source, 100, [TASK])[0]
    relative = job.output_dir.relative_to(source)
    records = annotation.read(job.output_dir/'manifest.json')['episodes']
    extension.validate_entries(records, 100)
    target_manifest = annotation.read(dataset/relative/'manifest.json')
    if {(r['seed'], r['episode_index'], r['path']) for r in records} != {
            (r['seed'], r['episode_index'], r['path']) for r in target_manifest['episodes']}:
        raise ValueError('Source and mixed cohorts differ')
    staged = output/'nominal_inputs'/relative
    staged.mkdir(parents=True, exist_ok=True)
    jobs, originals, protected = [], {}, {}
    for row in records:
        folder = job.output_dir/row['path']
        target = staged/row['path']
        target.mkdir(exist_ok=True)
        hashes = {name: annotation.sha(folder/name) for name in extension.FILES[:3]}
        annotation.trajectory_sha256(folder)
        for name in extension.FILES[:3]:
            link = target/name
            if link.is_symlink():
                if link.resolve() != (folder/name).resolve():
                    raise ValueError(f'Wrong staging symlink: {link}')
            else:
                link.symlink_to(folder/name)
            protected[str(folder/name)] = hashes[name]
        jobs.append(dict(task=TASK, seed=row['seed'], episode_index=row['episode_index'],
            episode=str(target), semantic_count=3, relative_case=f'{TASK}/{row["path"]}',
            files_sha256=hashes))
        for root in (source, dataset):
            for name in extension.FILES:
                file = root/relative/row['path']/name
                originals[str(file)] = annotation.sha(file)
    # Protect every other task, including manifests, labels and both cameras.
    for root in (source, dataset):
        for other in nominal.collection_jobs(root, 100):
            if other.task.task_id == TASK:
                continue
            manifest = other.output_dir/'manifest.json'
            protected[str(manifest)] = annotation.sha(manifest)
            for row in annotation.read(manifest)['episodes']:
                for name in extension.FILES:
                    file = other.output_dir/row['path']/name
                    protected[str(file)] = annotation.sha(file)
    settings = dict(annotation.read(annotation.DEFAULT_OUTPUT/'manifest.json')['settings'], extra=16)
    search_manifest = dict(dataset=str(source), settings=settings, jobs=jobs,
        code_sha256={str(p.relative_to(ROOT)): annotation.sha(p) for p in annotation.source_files()})
    annotation.write(output/'search/manifest.json', search_manifest)
    plan = dict(source=str(source), dataset=str(dataset), relative=str(relative), records=records,
        old_mixed_manifest=target_manifest, protected=protected, originals=originals,
        workers=8, extra=16, semantic_subtasks=3, post_mask=[0, 0, 1],
        policy='fresh DSP on immutable nominal; rerank by stage release peaks; collect 20 physical successes')
    annotation.write(path, plan)
    return plan


def search(output, workers):
    root = output/'search'
    manifest = annotation.read(root/'manifest.json')
    started = time.monotonic()
    pending_jobs = []
    for job in manifest['jobs']:
        report = root/'cases'/job['relative_case']/'report.json'
        if not report.exists():
            pending_jobs.append(job)
    with ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(annotation.run_case, job, manifest, root): job for job in pending_jobs}
        while pending:
            done, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                report = future.result()
                print(f"Search seed {job['seed']}: labeled={report['labeled']}", flush=True)
            state = annotation.progress(root, manifest, workers, time.monotonic()-started)
            annotation.write(output/'progress.json', dict(stage='search', **state))
    annotation.audit_all(root, manifest)


def install(plan, output, task, successes):
    """Restore newly unselected seeds to nominal; do not relabel old rollouts."""
    source, dataset = Path(plan['source']), Path(plan['dataset'])
    relative = Path(plan['relative'])
    chosen = {r['seed']: r for r in successes}
    if len(chosen) != 20 or not all(r['success'] for r in successes):
        raise ValueError('Need exactly 20 successful physical tolerance episodes')
    cases = {c['record']['seed']: c for c in task['ranked_cases']}
    final_rows = []
    for row in plan['records']:
        seed, case = row['seed'], cases[row['seed']]
        staged = Path(case['episode'])
        nominal_target = source/relative/row['path']
        replace_checked(staged/'tolerance_labels.json', nominal_target/'tolerance_labels.json',
            plan['originals'][str(nominal_target/'tolerance_labels.json')])
        report = chosen.get(seed)
        recording = Path(report['folder']) if report else staged
        mixed_target = dataset/relative/row['path']
        for name in extension.FILES:
            replace_checked(recording/name, mixed_target/name,
                plan['originals'][str(mixed_target/name)])
        if report:
            final_rows.append(dict(report['episode'], path=row['path'], execution_variant='tolerance',
                ranking_actual_release_deg=case['release_score_deg']))
        else:
            final_rows.append(dict(row, execution_variant='nominal'))
    manifest = dict(plan['old_mixed_manifest'], episodes=final_rows,
        composition=dict(nominal=80, tolerance=20),
        last_operation='pear-pot POST001 fresh DSP16 and physical 80/20 regeneration',
        relabeling_plan=str(output/'plan.json'))
    annotation.write(dataset/relative/'manifest.json', manifest)
    # Existing audit checks labels, executed caps, unchanged nominal files,
    # successful outcomes and both live successor replans on each rollout.
    mixed.audit_dataset(dict(dataset=str(dataset), tasks=[task]), output/'mixed_audit',
                        publish_dataset_progress=False)
    verify_hashes(plan['protected'])
    totals = dict(episodes=0, nominal=0, tolerance=0)
    for job in nominal.collection_jobs(dataset, 100):
        rows = annotation.read(job.output_dir/'manifest.json')['episodes']
        extension.validate_entries(rows, 100)
        totals['episodes'] += len(rows)
        for variant in ('nominal', 'tolerance'):
            totals[variant] += sum(r.get('execution_variant') == variant for r in rows)
    if totals != dict(episodes=2500, nominal=2000, tolerance=500):
        raise ValueError(f'Invalid global composition: {totals}')
    receipt = dict(complete=True, task=TASK, nominal_labels=100, semantic_searches=300,
        extra_queries_per_subtask=16, post_mask=[0, 0, 1],
        selected_tolerance_seeds=sorted(chosen), other_24_tasks_unchanged=True,
        nominal_trajectories_and_videos_unchanged=True, global_composition=totals,
        lerobot_updated=False, output=str(output))
    for root in (source, dataset):
        annotation.write(root/'collection_batches/20261027_pot_post001/receipt.json', receipt)
    dataset_progress = annotation.read(dataset/'progress.json')
    dataset_progress['pot_post001_update'] = receipt
    annotation.write(dataset/'progress.json', dataset_progress)
    mixed_plan = annotation.read(dataset/'mixed_dataset_plan.json')
    mixed_plan.setdefault('task_overrides', {})[TASK] = str(output/'completion_audit.json')
    annotation.write(dataset/'mixed_dataset_plan.json', mixed_plan)
    annotation.write(output/'completion_audit.json', receipt)
    annotation.write(output/'progress.json', dict(stage='complete', **receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=nominal.DEFAULT_OUTPUT)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.source.resolve() == args.dataset.resolve():
        parser.error('Require positive workers and separate datasets')
    source, dataset, output = args.source.resolve(), args.dataset.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for file in (output/'.pipeline.lock', source/'.collection.lock', dataset/'.collection.lock'):
            extension.lock(locks, file)
        plan = prepare(source, dataset, output)
        if (output/'completion_audit.json').exists():
            print(annotation.read(output/'completion_audit.json'), flush=True)
            return
        search(output, args.workers)
        task = dict(task=TASK, relative_path=plan['relative'], ranked_cases=[
            mixed.case_from_history(TASK, row, output/'nominal_inputs'/plan['relative'])
            for row in plan['records']])
        task['ranked_cases'].sort(key=lambda c: (-c['release_score_deg'], c['record']['seed'],
                                               c['record']['episode_index']))
        annotation.write(output/'ranking.json', task)
        # Publish only the completed labels on nominal data. Physical mixed
        # replacements are installed only after all 20 successes are staged.
        for case in task['ranked_cases']:
            target = source/plan['relative']/case['record']['path']/'tolerance_labels.json'
            replace_checked(Path(case['episode'])/'tolerance_labels.json', target,
                            plan['originals'][str(target)])
        annotation.write(output/'progress.json', dict(stage='tolerance_collection', workers=args.workers))
        successes = mixed.collect_selected(dict(tasks=[task]), output/'physical', args.workers)[TASK]
        print(install(plan, output, task, successes), flush=True)


if __name__ == '__main__':
    main()
