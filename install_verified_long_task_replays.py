"""Replace the verified 60 tolerance episodes in place, without old-data backups.

This is file installation only. Physics and recording remain exclusively in
the existing collector used by verify_long_task_tolerance60.py.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from extend_franka_nominal_dsp16 import FILES, lock, validate_entries
from tasktol.data.collector import _atomic_write_json
from tasktol.data.tolerance_labels import load_rotation_tolerance
from verify_long_task_tolerance60 import DATASET, ROOT, TASKS, read, sha


DEFAULT_OUTPUT = ROOT / 'analysis_results/long_task_tolerance60_fixed_replay_20261027'


def prepare_episode(case, report, prepared):
    """Keep the original episode identity; bind labels to the new JSON hash."""
    staged = Path(report['staged_episode'])
    target = Path(case['source'])
    old = read(target / 'trajectory.json')['episode']
    document = read(staged / 'trajectory.json')
    meta = document['episode']
    if not report['passed'] or report['issues'] or not meta['result']['success']:
        raise ValueError('Only verified successful executions may replace training data')
    if (meta['seed'], meta['task_id'], meta['robot_uid']) != (
            old['seed'], old['task_id'], old['robot_uid']):
        raise ValueError('Replay identity does not match destination')
    if meta.get('domain_randomization') != old.get('domain_randomization'):
        raise ValueError('Replay changed the original randomized scene')
    if meta['subtask_count'] != case['semantic_subtasks']:
        raise ValueError('Replay has incorrect semantic subtask count')
    if (meta['tolerance_execution']['subtask_rotation_tolerance_rad'] !=
            old['tolerance_execution']['subtask_rotation_tolerance_rad']):
        raise ValueError('Replay changed the selected tolerance boxes')
    load_rotation_tolerance(staged)
    meta['episode_index'] = old['episode_index']
    _atomic_write_json(prepared / 'trajectory.json', document)
    labels = read(staged / 'tolerance_labels.json')
    labels['trajectory_sha256'] = sha(prepared / 'trajectory.json')
    labels['source']['installation_policy'] = 'replace original episode in place; no old-data backup'
    _atomic_write_json(prepared / 'tolerance_labels.json', labels)
    sources = {name: str((prepared if name.endswith('.json') else staged) / name)
               for name in FILES}
    row = dict(report['summary']['result'], path=target.name,
               episode_index=old['episode_index'], execution_variant='tolerance')
    return dict(task=case['task'], seed=case['seed'], target=str(target), sources=sources,
                before_sha256=case['input_sha256'],
                after_sha256={name: sha(Path(path)) for name, path in sources.items()},
                episode=row)


def make_install_plan(output):
    path = output / 'installation_plan.json'
    if path.exists():
        return read(path)
    audit = read(output / 'completion_audit.json')
    if not (audit['complete'] and audit['done'] == audit['passed'] == audit['total'] == 60
            and not audit['failures'] and audit['original_inputs_unchanged']):
        raise ValueError('All 60 replays must pass the completed independent audit first')
    plan = read(output / 'plan.json')
    if plan['dataset'] != str(DATASET):
        raise ValueError('Unexpected target dataset')
    entries = []
    for case in plan['cases']:
        target = Path(case['source']).resolve()
        expected_root = DATASET / 'panda' / TASKS[case['task']][0]
        if target.parent != expected_root or not target.name.startswith('episode_'):
            raise ValueError('Replacement target is outside the frozen task cohort')
        for name, digest in case['input_sha256'].items():
            if sha(target / name) != digest:
                raise ValueError(f'Original target changed before installation: {target / name}')
        report = read(output / 'reports' / f'{case["task"]}_seed_{case["seed"]}.json')
        if report['identity'] != dict(case=case, plan_sha256=sha(output / 'plan.json')):
            raise ValueError('Unmatched replay receipt')
        entries.append(prepare_episode(case, report,
            output / 'prepared' / f'{case["task"]}_seed_{case["seed"]}'))
    if len(entries) != 60 or len({r['target'] for r in entries}) != 60:
        raise ValueError('Expected 60 distinct replacement targets')
    selected = {r['target'] for r in entries}
    untouched, manifests = {}, []
    for task, (relative, _) in TASKS.items():
        root = DATASET / 'panda' / relative
        manifest_path = root / 'manifest.json'
        manifest = read(manifest_path)
        validate_entries(manifest['episodes'], 100)
        chosen = {r['seed']: r for r in entries if r['task'] == task}
        for row in manifest['episodes']:
            episode = root / row['path']
            if str(episode) not in selected:
                untouched.update({str(episode / name): sha(episode / name) for name in FILES})
            else:
                replacement = chosen[row['seed']]
                if row['execution_variant'] != 'tolerance':
                    raise ValueError('Refusing to replace a nominal episode')
                row.update(replacement['episode'])
        manifest['last_operation'] = '60 long-task tolerance replays: realtime frame and atomic semantic handoff fix'
        manifest['long_task_replay_audit'] = str(output / 'installation_audit.json')
        new_manifest = output / 'prepared' / f'{task}_manifest.json'
        _atomic_write_json(new_manifest, manifest)
        manifests.append(dict(target=str(manifest_path), source=str(new_manifest),
            before_sha256=sha(manifest_path), after_sha256=sha(new_manifest)))
    result = dict(dataset=str(DATASET), verification_plan_sha256=sha(output / 'plan.json'),
        entries=entries, manifests=manifests, untouched_sha256=untouched,
        backups_created=False, reoptimized=False)
    _atomic_write_json(path, result)
    return result


def atomic_copy(source, target):
    """Stage only the NEW file beside its target, then overwrite atomically."""
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.new-replay-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def check_replaceable(plan):
    """Permit interrupted new/old mixtures; reject unrelated concurrent edits."""
    for entry in plan['entries']:
        for name, source in entry['sources'].items():
            expected = entry['after_sha256'][name]
            if sha(Path(source)) != expected:
                raise ValueError(f'Prepared replacement changed: {source}')
            target = Path(entry['target']) / name
            if sha(target) not in (expected, entry['before_sha256'][name]):
                raise ValueError(f'Unexpected target edit: {target}')
    for row in plan['manifests']:
        if sha(Path(row['source'])) != row['after_sha256']:
            raise ValueError('Prepared manifest changed')
        if sha(Path(row['target'])) not in (row['before_sha256'], row['after_sha256']):
            raise ValueError('Unexpected manifest edit')
    for path, digest in plan['untouched_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Unrelated nominal data changed: {path}')


def audit_installed(plan, *, check_videos=True):
    for entry in plan['entries']:
        target = Path(entry['target'])
        for name, digest in entry['after_sha256'].items():
            if sha(target / name) != digest:
                raise ValueError(f'Incomplete installation: {target / name}')
        labels = load_rotation_tolerance(target)
        meta = read(target / 'trajectory.json')['episode']
        if meta['episode_index'] != entry['episode']['episode_index']:
            raise ValueError('Episode identity changed')
        if not meta['result']['success'] or labels.shape != (meta['frame_count'], 6):
            raise ValueError('Invalid installed trajectory or label alignment')
        for name in ('main_rgb.mp4', 'wrist_rgb.mp4'):
            if meta['video_frame_counts'][name] != len(labels):
                raise ValueError('Incorrect recorded video count')
            if check_videos:
                probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames',
                    '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames',
                    '-of', 'csv=p=0', str(target / name)],
                    check=True, capture_output=True, text=True, timeout=60)
                if int(probe.stdout.strip()) != len(labels):
                    raise ValueError(f'Video/state frame mismatch: {target / name}')
    for row in plan['manifests']:
        if sha(Path(row['target'])) != row['after_sha256']:
            raise ValueError('Manifest installation incomplete')
        manifest = read(row['target'])
        validate_entries(manifest['episodes'], 100)
        if sum(r['execution_variant'] == 'tolerance' for r in manifest['episodes']) != 20:
            raise ValueError('Changed 80/20 composition')
    for path, digest in plan['untouched_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Unrelated nominal file changed: {path}')
    return dict(complete=True, replaced_episodes=len(plan['entries']),
        tasks={task: sum(e['task'] == task for e in plan['entries']) for task in TASKS},
        untouched_nominal_episodes=len(plan['untouched_sha256']) // len(FILES),
        unchanged_nominal_files=True, video_frames_verified=check_videos,
        backups_created=False, reoptimized=False,
        nominal_phase_metadata_repaired=False)


def install(output, *, audit_only=False):
    with ExitStack() as locks:
        lock(locks, output / '.pipeline.lock')
        lock(locks, DATASET / '.collection.lock')
        plan = make_install_plan(output)
        if not audit_only:
            check_replaceable(plan)
            for entry in plan['entries']:
                for name, source in entry['sources'].items():
                    target = Path(entry['target']) / name
                    if sha(target) != entry['after_sha256'][name]:
                        atomic_copy(Path(source), target)
            for row in plan['manifests']:
                if sha(Path(row['target'])) != row['after_sha256']:
                    atomic_copy(Path(row['source']), Path(row['target']))
        result = audit_installed(plan)
        result.update(dataset=str(DATASET),
            installation_plan_sha256=sha(output / 'installation_plan.json'))
        _atomic_write_json(output / 'installation_audit.json', result)
        if not audit_only:
            history_path = DATASET / 'source_update_history.json'
            history = read(history_path)
            updates = history.setdefault('updates', [])
            if not any(r.get('installation_plan_sha256') == result['installation_plan_sha256'] for r in updates):
                updates.append(dict(utc=datetime.now(timezone.utc).isoformat(),
                    operation='replace 60 long-task tolerance recordings after shared backend correction',
                    **result))
                _atomic_write_json(history_path, history)
            progress_path = DATASET / 'progress.json'
            progress = read(progress_path)
            progress['long_task_tolerance_replay_repair'] = result
            _atomic_write_json(progress_path, progress)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    print(install(args.output.resolve(), audit_only=args.audit_only), flush=True)


if __name__ == '__main__':
    main()
