import copy
from pathlib import Path

import pytest

import audit_pot_pear_dataset_contacts as audit
import repair_pot_pear_seed0_99 as repair


def document():
    return dict(episode=dict(domain_randomization={'seed': 1}, result={'success': True}),
        trajectory=[dict(joint_state={'position_rad': [0.]}, phase='pregrasp',
                         nominal_target_pose={'position_m': [0., 0., 1.]})])


def test_reproduction_requires_full_states_not_just_success():
    original = document()
    replay = copy.deepcopy(original)
    assert audit.compare_trajectory(original, replay)['exact']
    replay['trajectory'][0]['joint_state']['position_rad'][0] = .001
    assert not audit.compare_trajectory(original, replay)['exact']


def test_reproduction_requires_matching_randomization_and_frame_count():
    original = document()
    replay = copy.deepcopy(original)
    replay['episode']['domain_randomization']['seed'] = 2
    assert not audit.compare_trajectory(original, replay)['exact']
    replay = copy.deepcopy(original)
    replay['trajectory'].append(copy.deepcopy(replay['trajectory'][0]))
    assert not audit.compare_trajectory(original, replay)['exact']


def test_selection_uses_trigger_even_if_original_succeeded():
    rows = [dict(seed=0, originally_successful=True), dict(seed=1, originally_successful=False)]
    reports = {s: dict(verdict='fixed_qualified', departure_rule_triggered=True,
                       replayed_result={'success': True},
                       reproduction={'exact': False}) for s in range(2)}
    assert repair.selected_rows({'rows': rows}, reports) == rows


def test_non_triggered_unchanged_episode_is_preserved():
    row = dict(seed=0, originally_successful=True)
    report = dict(verdict='fixed_qualified', departure_rule_triggered=False,
                  replayed_result={'success': True},
                  reproduction={'exact': True})
    assert repair.selected_rows({'rows': [row]}, {0: report}) == []
    report['reproduction']['exact'] = False
    with pytest.raises(ValueError, match='Non-triggered'):
        repair.selected_rows({'rows': [row]}, {0: report})


def test_failed_new_episode_never_replaces_old():
    with pytest.raises(ValueError, match='episode failed'):
        repair.selected_rows({'rows': [dict(seed=0)]}, {0: dict(replayed_result={'success': False})})


def test_pot_contact_is_diagnostic_when_original_evaluator_succeeds():
    row = dict(seed=71, originally_successful=True)
    report = dict(verdict='fixed_failed_or_pot_contact', departure_rule_triggered=True,
                  replayed_result={'success': True}, pot_contacts={'1/Descend to pear': {'physics_steps': 703}})
    assert repair.selected_rows({'rows': [row]}, {71: report}) == [row]
    assert report['pot_contacts']  # Evidence is retained, not rewritten as no contact.


def test_deletion_rejects_broad_directories_and_symlinks(tmp_path):
    child = tmp_path/'episode_0000_seed_0'
    child.mkdir()
    (child/'data.txt').write_text('data')
    with pytest.raises(ValueError):
        repair.safe_delete_episode(tmp_path, tmp_path)
    link = tmp_path/'episode_link'
    link.symlink_to(child, target_is_directory=True)
    with pytest.raises(ValueError):
        repair.safe_delete_episode(link, tmp_path)
    assert child.exists()
    repair.safe_delete_episode(child, tmp_path)
    assert not child.exists()


def test_scripts_reuse_standard_backend_and_labeler():
    text = Path(audit.__file__).read_text()
    pipeline = Path(repair.__file__).read_text()
    assert 'collector._collect_episode(' in text
    assert 'interval(backend,' in text
    assert 'mujoco.mj_step(' not in text
    assert 'label_franka_nominal_dsp.py' in pipeline
    assert 'annotation.audit_all(' in pipeline
    assert 'IpoptIK' not in pipeline


def test_commit_deletes_only_superseded_versions_and_keeps_exact_seed_cohort(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json

    dataset = tmp_path/'dataset'
    task = dataset/'panda'/audit.TASK/audit.TASK
    task.mkdir(parents=True)
    output = tmp_path/'analysis'
    output.mkdir()
    originals, protected = [], {}
    for index, seed in enumerate([0, *range(2, 101)]):
        folder = task/f'episode_{index:04d}_seed_{seed}'
        folder.mkdir()
        for name in repair.FILES:
            (folder/name).write_text(f'old-{seed}-{name}')
        protected[str(folder)] = {name: repair.annotation.sha(folder/name) for name in repair.FILES}
        originals.append(dict(seed=seed, episode_index=index, path=folder.name))
    failure = task/'failed_episodes/attempt_00000_episode_0001_seed_1'
    failure.mkdir(parents=True)
    (failure/'trajectory.json').write_text('failed old trajectory')
    row = dict(seed=1, episode_index=1, replacement_index=99,
               path=str(failure.relative_to(task)), originally_successful=False)
    staged = output/'physical/seed_1/recording/episode_0099_seed_1'
    staged.mkdir(parents=True)
    for name in repair.FILES:
        (staged/name).write_text(f'new-1-{name}')
    report = dict(recorded_episode=str(staged), pot_contacts={}, source_sha256={'trajectory.json': repair.annotation.sha(failure/'trajectory.json')},
                  collected_record=dict(seed=1, episode_index=99, path=staged.name, success=True))
    plan = dict(dataset=str(dataset), protected=protected,
                old_manifest=dict(episode_count=100, episodes=originals),
                old_failures=dict(failure_count=1, failures=[dict(seed=1, path=row['path'])]),
                removed_seed_over_99=[originals[-1]])
    repair.annotation.write(dataset/'progress.json',
                            dict(tasks={audit.TASK: dict(successful=100, failed=1)}))
    monkeypatch.setattr(repair.annotation, 'load_rotation_tolerance', lambda path: None)
    result = repair.commit(plan, output, SimpleNamespace(output_dir=task), [row], {1: report})
    final = json.loads((task/'manifest.json').read_text())
    assert {r['seed'] for r in final['episodes']} == set(range(100))
    assert result['extra_queries_per_semantic_subtask'] == 16
    assert not failure.exists()
    assert not (task/originals[-1]['path']).exists()
    assert staged.is_symlink()
    assert (task/'episode_0099_seed_1/trajectory.json').read_text() == 'new-1-trajectory.json'
    assert json.loads((task/'failed_episodes/manifest.json').read_text())['failure_count'] == 0
    assert result['unchanged_episodes_verified'] == 99
