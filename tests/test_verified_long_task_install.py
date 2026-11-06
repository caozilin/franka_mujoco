from copy import deepcopy

import pytest

import install_verified_long_task_replays as repair


def fixture(tmp_path):
    target = tmp_path / 'episode_0017_seed_23'
    staged = tmp_path / 'new' / 'episode_0000_seed_23'
    target.mkdir()
    staged.mkdir(parents=True)
    caps = [[[0.] * 6, [0.] * 6] for _ in range(2)]
    frames = [dict(index=i, video_frame_index=i, time_s=i / 10,
                   action=[0.] * 7, subtask_index=i // 2,
                   phase='pregrasp' if i % 2 == 0 else 'postgrasp')
              for i in range(4)]
    meta = dict(seed=23, task_id='stack', robot_uid='panda', episode_index=17,
        subtask_count=2, frame_count=4, result=dict(success=True),
        video_frame_counts={'main_rgb.mp4': 4, 'wrist_rgb.mp4': 4},
        tolerance_execution=dict(subtask_rotation_tolerance_rad=caps))
    for folder in (target, staged):
        current = deepcopy(meta)
        if folder == staged:
            current['episode_index'] = 0
        repair._atomic_write_json(folder / 'trajectory.json',
            dict(schema_version='8.0', episode=current, trajectory=frames))
        from tasktol.data.tolerance_labels import write_tolerance_labels
        write_tolerance_labels(folder,
            [dict(subtask_index=i, pregrasp=c[0], postgrasp=c[1]) for i, c in enumerate(caps)],
            expected_trajectory_sha256=repair.sha(folder / 'trajectory.json'),
            source=dict(method='test', reoptimized=False))
        for name in ('main_rgb.mp4', 'wrist_rgb.mp4'):
            (folder / name).write_bytes(b'old' if folder == target else b'new')
    case = dict(task='stack', seed=23, source=str(target), semantic_subtasks=2,
        input_sha256={n: repair.sha(target / n) for n in repair.FILES})
    report = dict(passed=True, issues=[], staged_episode=str(staged),
        summary=dict(result=dict(episode_index=0, seed=23, path=staged.name, frames=4,
                                 success=True, termination_reason='success')))
    return case, report


def test_preserve_identity_rebind_labels_and_do_not_backup_old_data(tmp_path):
    case, report = fixture(tmp_path)
    entry = repair.prepare_episode(case, report, tmp_path / 'prepared')
    document = repair.read(entry['sources']['trajectory.json'])
    assert document['episode']['episode_index'] == 17
    assert entry['episode']['episode_index'] == 17
    assert entry['episode']['path'] == 'episode_0017_seed_23'
    assert repair.read(entry['sources']['tolerance_labels.json'])['trajectory_sha256'] == (
        entry['after_sha256']['trajectory.json'])
    assert repair.sha(tmp_path / 'episode_0017_seed_23' / 'trajectory.json') == (
        case['input_sha256']['trajectory.json'])
    for name, source in entry['sources'].items():
        repair.atomic_copy(repair.Path(source), repair.Path(entry['target']) / name)
    assert repair.load_rotation_tolerance(repair.Path(entry['target'])).shape == (4, 6)
    assert sorted(p.name for p in repair.Path(entry['target']).iterdir()) == sorted(repair.FILES)


@pytest.mark.parametrize('mutation', ['failed', 'identity', 'caps', 'count'])
def test_failed_or_mismatched_replay_cannot_replace_data(tmp_path, mutation):
    case, report = fixture(tmp_path)
    staged = repair.Path(report['staged_episode']) / 'trajectory.json'
    document = repair.read(staged)
    if mutation == 'failed':
        report['passed'] = False
    elif mutation == 'identity':
        document['episode']['seed'] = 24
    elif mutation == 'caps':
        document['episode']['tolerance_execution']['subtask_rotation_tolerance_rad'][0][0][0] = .1
    else:
        document['episode']['subtask_count'] = 3
    repair._atomic_write_json(staged, document)
    with pytest.raises(ValueError):
        repair.prepare_episode(case, report, tmp_path / 'prepared')
    assert all(repair.sha(repair.Path(case['source']) / n) == digest
               for n, digest in case['input_sha256'].items())


def test_interrupted_installation_can_resume_but_unrelated_edit_is_rejected(tmp_path):
    case, report = fixture(tmp_path)
    entry = repair.prepare_episode(case, report, tmp_path / 'prepared')
    plan = dict(entries=[entry], manifests=[], untouched_sha256={})
    repair.check_replaceable(plan)
    repair.atomic_copy(repair.Path(entry['sources']['main_rgb.mp4']),
                       repair.Path(entry['target']) / 'main_rgb.mp4')
    repair.check_replaceable(plan)
    (repair.Path(entry['target']) / 'wrist_rgb.mp4').write_bytes(b'unrelated change')
    with pytest.raises(ValueError, match='Unexpected target edit'):
        repair.check_replaceable(plan)


def test_installed_audit_checks_frame_labels_and_unchanged_nominals(tmp_path):
    case, report = fixture(tmp_path)
    entry = repair.prepare_episode(case, report, tmp_path / 'prepared')
    nominal = tmp_path / 'unmodified_nominal.json'
    nominal.write_text('untouched')
    plan = dict(entries=[entry], manifests=[], untouched_sha256={str(nominal): repair.sha(nominal)})
    for name, source in entry['sources'].items():
        repair.atomic_copy(repair.Path(source), repair.Path(entry['target']) / name)
    result = repair.audit_installed(plan, check_videos=False)
    assert result['complete'] and result['replaced_episodes'] == 1
    assert result['backups_created'] is False and result['reoptimized'] is False
    nominal.write_text('unrelated mutation')
    with pytest.raises(ValueError, match='Unrelated nominal file changed'):
        repair.audit_installed(plan, check_videos=False)


@pytest.mark.parametrize('changes', [dict(complete=False), dict(done=59),
    dict(passed=59), dict(failures=[{'seed': 1}]), dict(original_inputs_unchanged=False)])
def test_installation_waits_for_all_60_verified_successes(tmp_path, changes):
    audit = dict(complete=True, done=60, passed=60, total=60,
                 failures=[], original_inputs_unchanged=True)
    audit.update(changes)
    repair._atomic_write_json(tmp_path / 'completion_audit.json', audit)
    with pytest.raises(ValueError, match='All 60 replays'):
        repair.make_install_plan(tmp_path)
    assert not (tmp_path / 'installation_plan.json').exists()
