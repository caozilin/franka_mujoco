"""Server-side orchestration of the existing OpenPI converter (no new format)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def entries(path):
    return [json.loads(row) for row in Path(path).read_text().splitlines() if row.strip()]


def checksum_map(path):
    result = {}
    for row in Path(path).read_text().splitlines():
        digest, name = row.split('  ', 1)
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or name in result:
            raise ValueError('Unsafe or duplicate checksum path')
        result[name] = digest
    return result


def audit_output(converter, raw, dataset, stage, reused):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.common.datasets.utils import get_episode_data_index
    meta = LeRobotDatasetMetadata('caozilin/franka_nominal80_tolerance20', root=dataset)
    converter.dataset_format.validate_export_info(meta.info, joint_task_tolerance=True)
    if meta.total_episodes != 2500 or meta.total_frames != 421048:
        raise ValueError('Unexpected converted totals')
    specs = []
    for task in converter._task_directories(raw):
        _, manifest, uid, width, height = converter._validate_task(task)
        specs.extend((task / row['path'], row, uid, width, height)
                     for row in converter._episode_entries(task, manifest))
    journal = entries(dataset / 'meta/conversion_state.jsonl')
    if len(specs) != 2500 or len(journal) != 2500:
        raise ValueError('Missing raw sources or conversion identities')
    tolerance_count, start = 0, 0
    hashes, binary_matches = {}, 0
    expected_binary = checksum_map(stage / 'control/lerobot.sha256')
    for i, spec in enumerate(specs):
        path = dataset / meta.get_data_file_path(i)
        digest = sha(path)
        relative = path.relative_to(dataset).as_posix()
        hashes[relative] = digest
        binary_matches += digest == expected_binary.get(relative)
        table = pq.read_table(path, columns=['state', 'actions', 'phase', 'subtask_index',
            'rotation_tolerance', 'trajectory_is_tolerance', 'index', 'frame_index', 'episode_index'])
        source, row, _, _, _ = spec
        document, source_digest = converter.dataset_format.read_trajectory(source)
        frames = document['trajectory']
        n = len(frames)
        expected = dict(
            state=np.stack([converter.state_from_frame(f, source=source) for f in frames]),
            actions=np.asarray([f['action'] for f in frames], dtype=np.float32),
            phase=np.asarray([converter.PHASE_TO_ID[f['phase']] for f in frames]),
            subtask_index=np.asarray([f['subtask_index'] for f in frames]),
            rotation_tolerance=np.asarray(converter.dataset_format.load_rotation_tolerance(
                source, document, source_digest), dtype=np.float32),
            trajectory_is_tolerance=np.full(n, int(row['execution_variant'] == 'tolerance')),
            index=np.arange(start, start + n), frame_index=np.arange(n), episode_index=np.full(n, i))
        for key, values in expected.items():
            column = table[key].combine_chunks()
            actual = (column.values.to_numpy().reshape(n, column.type.list_size)
                      if pa.types.is_fixed_size_list(column.type) else column.to_numpy())
            if not np.array_equal(actual, values):
                raise ValueError(f'Converted/raw mismatch {i}: {key}')
        if len(table) != n or meta.episodes[i]['length'] != n:
            raise ValueError('Episode length mismatch')
        if journal[i] != dict(episode_index=i, source_id=converter._source_id(raw, spec),
                source_sha256=converter._source_fingerprint(spec, joint_task_tolerance=True)):
            raise ValueError(f'Invalid conversion fingerprint: {i}')
        tolerance_count += int(row['execution_variant'] == 'tolerance')
        start += n
        if (i + 1) % 250 == 0:
            print(f'Server audit {i + 1}/2500', flush=True)
    if tolerance_count != 500 or int(get_episode_data_index(meta.episodes)['to'][-1]) != 421048:
        raise ValueError('Wrong composition or global frame offsets')
    for name in ('info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'tasks.jsonl', 'conversion_state.jsonl'):
        path = dataset / 'meta' / name
        hashes[path.relative_to(dataset).as_posix()] = sha(path)
    (stage / 'converted_dataset.sha256').write_text(''.join(f'{d}  {p}\n' for p, d in hashes.items()))
    return dict(complete=True, episodes=2500, frames=421048, nominal=2000, tolerance=500,
        reused_verified_episodes=reused, converted_episodes=2500 - reused,
        all_numeric_targets_exactly_match_raw=True, conversion_journal_verified=True,
        official_metadata_reader_passed=True, local_parquet_binary_matches=binary_matches,
        local_parquet_binary_total=2500, output_sha256_files=len(hashes),
        raw=str(raw), dataset=str(dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    stage = args.stage.resolve()
    status_path = stage / 'status.json'
    status = dict(state='validating_raw', pid=os.getpid(), started_unix=time.time())
    with (stage / '.conversion.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(status_path, status)
        try:
            manifest = read(stage / 'control/manifest.json')
            project = Path('/home/czl/openpi')
            for relative, digest in manifest['converter_code_sha256'].items():
                if sha(project / relative) != digest:
                    raise ValueError('Server converter differs from the verified local code')
            raw = Path('/home/czl/datasets/raw/franka_nominal80_tolerance20')
            existing = raw.exists()
            source = raw if existing else stage / 'raw'
            raw_hashes = checksum_map(stage / 'control/raw.sha256')
            for relative, digest in raw_hashes.items():
                if sha(source / relative) != digest:
                    raise ValueError(f'Raw SHA256 mismatch: {relative}')
            if not existing:
                raw.parent.mkdir(parents=True, exist_ok=True)
                source.rename(raw)
            write(stage / 'raw_audit.json', dict(complete=True, files=len(raw_hashes),
                bytes=manifest['raw_bytes'], episodes=2500, raw=str(raw)))
            dataset = Path('/home/czl/datasets/lerobot/caozilin/franka_nominal80_tolerance20')
            os.environ['HF_LEROBOT_HOME'] = '/home/czl/datasets/lerobot'
            sys.path.insert(0, str(project / 'examples/franka_mujoco'))
            import convert_franka_mujoco_data_to_lerobot as converter
            info = read(stage / 'control/lerobot_meta/info.json')
            prefix = 0
            while (dataset / info['data_path'].format(episode_chunk=prefix // info['chunks_size'],
                    episode_index=prefix)).exists():
                prefix += 1
            if prefix > 2500:
                raise ValueError('Unexpected additional episodes in destination')
            marker = stage / 'metadata_initialized.json'
            if not marker.exists():
                expected = checksum_map(stage / 'control/lerobot.sha256')
                files = list((dataset / 'data').glob('chunk-*/episode_*.parquet'))
                if len(files) != prefix:
                    raise ValueError('Noncontiguous remote Parquets; refusing to discard files')
                for path in files:
                    if sha(path) != expected[path.relative_to(dataset).as_posix()]:
                        raise ValueError(f'Existing remote Parquet is not verified; refusing blind reuse: {path}')
                meta_dir = dataset / 'meta'
                meta_dir.mkdir(parents=True, exist_ok=True)
                for name in ('info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'tasks.jsonl', 'conversion_state.jsonl'):
                    target = meta_dir / name
                    if target.exists() and sha(target) != sha(stage / 'control/lerobot_meta' / name):
                        raise ValueError('Unexpected existing metadata; refusing to overwrite it')
                for path in (stage / 'control/lerobot_meta').iterdir():
                    temporary = meta_dir / ('.' + path.name + '.raw-transfer')
                    shutil.copyfile(path, temporary)
                    temporary.replace(meta_dir / path.name)
                write(marker, dict(reused_verified_episodes=prefix))
            reused = read(marker)['reused_verified_episodes']
            status.update(state='converting', reused_verified_episodes=reused,
                existing_complete_episodes=prefix, remaining=2500 - prefix, workers=args.workers)
            write(status_path, status)
            converter.main(raw_dir=raw, repo_id='caozilin/franka_nominal80_tolerance20',
                joint_task_tolerance=True, resume=True, workers=args.workers,
                image_writer_threads=2, image_writer_processes=0, progress_interval_seconds=10.)
            status.update(state='auditing')
            write(status_path, status)
            result = audit_output(converter, raw, dataset, stage, reused)
            write(stage / 'completion_audit.json', result)
            status.update(state='complete', finished_unix=time.time(), **result)
            write(status_path, status)
            print(json.dumps(status), flush=True)
        except Exception:
            status.update(state='failed', error=traceback.format_exc(), updated_unix=time.time())
            write(status_path, status)
            raise


if __name__ == '__main__':
    main()
