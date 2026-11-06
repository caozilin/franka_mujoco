import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import extend_franka_nominal_dsp16 as extension


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    dataset, output, reference = [tmp_path/name for name in ('dataset', 'output', 'reference')]
    directory = dataset/'panda/cylinder_to_narrow_box/cylinder_to_narrow_box'
    directory.mkdir(parents=True)
    output.mkdir()
    reference.mkdir()
    task = SimpleNamespace(task_id='cylinder_to_narrow_box',
        runtime_task='Place the lying cylinder in the narrow box', instructions=('Place it',))
    job = SimpleNamespace(task=task, scene=SimpleNamespace(runtime_scene='Cylinder to Narrow Box'),
                          output_dir=directory, variant_indices=None)
    rows, old_jobs = [], []
    for index in range(50):
        episode = directory/f'episode_{index:04d}_seed_{index}'
        episode.mkdir()
        for name in extension.FILES:
            (episode/name).write_text(f'original {index} {name}')
        row = dict(episode_index=index, seed=index, path=episode.name)
        rows.append(row)
        old_jobs.append(dict(task=task.task_id, episode_index=index, seed=index,
            episode=str(episode), files_sha256={n:extension.annotation.sha(episode/n) for n in extension.FILES[:3]}))
    def write(path, value):
        path.write_text(json.dumps(value))
    write(directory/'manifest.json', dict(episodes=rows))
    write(dataset/'collection_plan.json', dict(episodes_per_task=50))
    settings = dict(extra=32, label_policy=extension.annotation.SEARCH_SOLUTION_LABEL_POLICY,
        profile='dsp', fit_maxiter=100, sobol_points=1024, restarts=8, optimizer_maxiter=100,
        model_fit_max_attempts=5, clearance_m=.005, seed=20261026,
        objective='full-subtask mean joint velocity', domain='authored signed directions, continuous [0,30] degrees',
        nominal='exact stored actions/finger observations; no replanning',
        terminal_return='clamp observed trailing index to last semantic subtask, matching backend')
    write(reference/'manifest.json', dict(dataset=str(dataset), jobs=old_jobs, settings=settings))
    write(reference/'completion_audit.json', dict(complete=True, verified_labels=50,
        manifest_sha256=extension.annotation.sha(reference/'manifest.json')))
    policy = dict(default=dict(minimum_clearance_m=.005, comparison='>='), task_overrides={
        'wipe_whiteboard':dict(minimum_clearance_m=0., comparison='>')})
    write(reference/'constraint_policy.json', policy)
    monkeypatch.setattr(extension.annotation, 'source_files', lambda:[Path(extension.__file__)])
    monkeypatch.setattr(extension.annotation, 'load_rotation_tolerance', lambda p:None)
    monkeypatch.setattr(extension.annotation, 'trajectory_sha256', lambda p:extension.annotation.sha(p/'trajectory.json'))
    monkeypatch.setattr(extension.annotation, 'registry', lambda:{task.task_id:(job.scene, task)})
    monkeypatch.setattr(extension.annotation, 'long_task_subtask_stage_rotation_masks', lambda task:())
    return dataset, output, reference, job


def append_rows(job):
    rows = extension.entries(job)
    for index in range(50, 100):
        episode = job.output_dir/f'episode_{index:04d}_seed_{index}'
        episode.mkdir()
        for name in extension.FILES[:3]:
            (episode/name).write_text(f'new {index} {name}')
        rows.append(dict(episode_index=index, seed=index, path=episode.name))
    (job.output_dir/'manifest.json').write_text(json.dumps(dict(episodes=rows)))


def test_frozen_extension_is_resumable_and_never_increases_target_again(cohort):
    dataset, output, reference, job = cohort
    path, plan = extension.freeze_plan(dataset, output, [job], reference)
    assert plan['tasks'][0]['first_new_seed'] == 50
    assert plan['target_per_task'] == 100
    append_rows(job)
    again_path, again = extension.freeze_plan(dataset, output, [job], reference)
    assert again_path == path and again == plan
    assert len(extension.entries(job)) == 100


def test_annotation_manifest_contains_only_new_50_and_preserves_policy(cohort):
    dataset, output, reference, job = cohort
    path, plan = extension.freeze_plan(dataset, output, [job], reference)
    append_rows(job)
    manifest = extension.freeze_annotation_manifest(dataset, output, path, plan)
    assert manifest['settings']['extra'] == 16
    assert len(manifest['jobs']) == 50
    assert [j['seed'] for j in manifest['jobs']] == list(range(50,100))
    assert all(j['episode_index'] >= 50 for j in manifest['jobs'])
    assert extension.annotation.read(output/'constraint_policy.json') == plan['constraint_policy']
    assert extension.freeze_annotation_manifest(dataset, output, path, plan) == manifest
    extension.verify_originals(plan)
    assert extension.annotation.read(dataset/'collection_plan.json')['episodes_per_task'] == 50


def test_existing_labels_and_videos_are_protected(cohort):
    dataset, output, reference, job = cohort
    _, plan = extension.freeze_plan(dataset, output, [job], reference)
    original = job.output_dir/extension.entries(job)[0]['path']
    (original/'tolerance_labels.json').write_text('changed')
    with pytest.raises(ValueError, match='Immutable'):
        extension.verify_originals(plan)


def test_new_cohort_is_accepted_by_unchanged_formal_labeler(cohort):
    dataset, output, reference, job = cohort
    path, plan = extension.freeze_plan(dataset, output, [job], reference)
    append_rows(job)
    manifest = extension.freeze_annotation_manifest(dataset, output, path, plan)
    assert extension.annotation.prepare_manifest(dataset, output, 16) == manifest
    with pytest.raises(ValueError, match='Changed dataset or search settings'):
        extension.annotation.prepare_manifest(dataset, output, 32)


def test_failure_seeds_are_not_reused_and_holes_are_rejected(cohort):
    _, _, _, job = cohort
    failures = job.output_dir/'failed_episodes'
    failures.mkdir()
    (failures/'manifest.json').write_text(json.dumps(dict(failures=[dict(seed=50)])))
    assert extension.next_seed(job, extension.entries(job)) == 51
    rows = extension.entries(job)
    rows[3]['seed'] = 53
    with pytest.raises(ValueError, match='Nonconsecutive'):
        extension.next_seed(job, rows)


def test_continued_collection_uses_shared_collector_and_absolute_quota(cohort, monkeypatch):
    dataset, output, reference, job = cohort
    _, plan = extension.freeze_plan(dataset, output, [job], reference)
    monkeypatch.setattr(extension.collection, '_prepare_curated_instructions', lambda job:None)
    calls = []
    def collect(config, *, target_total, progress_callback):
        calls.append((config, target_total))
        if len(extension.entries(job)) == 50:
            append_rows(job)
        progress_callback(dict(episode_count=100, failed_attempts=0))
    monkeypatch.setattr(extension.collector, 'collect_batch', collect)
    for _ in range(2):
        extension.collect_next([job], plan, output, 6, 10000)
    assert all(target == 100 for _, target in calls)
    config = calls[0][0]
    assert config.mode == 'append'
    assert config.environment_randomization_probability == 1.
    assert config.sequential_seed_start == 0
    assert config.workers == 6
    assert len(extension.entries(job)) == 100
    assert extension.annotation.read(output/'collection_progress.json')['new_successful_episodes'] == 50
    extension.verify_originals(plan)


def test_duplicate_indices_and_seeds_are_rejected():
    extension.validate_entries([dict(episode_index=i, seed=i+10) for i in range(3)], 3)
    rows = [dict(episode_index=i, seed=i) for i in range(3)]
    rows[2]['seed'] = 0
    with pytest.raises(ValueError, match='Duplicate'):
        extension.validate_entries(rows, 3)
