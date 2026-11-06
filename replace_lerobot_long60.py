"""In-place LeRobot replacement of the verified 60 long-task recordings.

Uses OpenPI's existing converter and LeRobot writer for the selected episodes.
Other episodes only receive the required global-index shift; their remaining
Arrow columns must be exactly equal, including embedded image bytes. Old bad
recordings are not backed up. Receipts make interrupted installation resumable.
Run with the existing OpenPI uv environment, not the simulator environment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parent
OPENPI = ROOT.parent / 'openpi'
sys.path.insert(0, str(OPENPI / 'examples/franka_mujoco'))
import convert_franka_mujoco_data_to_lerobot as converter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RAW = ROOT / 'datasets/franka_nominal80_tolerance20'
DATASET = ROOT / 'datasets/lerobot/caozilin/franka_nominal80_tolerance20'
VERIFICATION = ROOT / 'analysis_results/long_task_tolerance60_fixed_replay_20261027'
OUTPUT = ROOT / 'analysis_results/lerobot_long60_replacement_20261027'
META = ('info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'conversion_state.jsonl', 'tasks.jsonl')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def lines(path):
    return [json.loads(row) for row in Path(path).read_text().splitlines() if row.strip()]


def write_lines(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    converter._write_jsonlines_atomic(path, rows)


def lock(stack, path):
    handle = stack.enter_context(Path(path).open('a+'))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f'Another process holds {path}') from error


def scalar_stats(values):
    from lerobot.common.datasets.compute_stats import get_feature_stats
    return {k: v.tolist() for k, v in get_feature_stats(
        np.asarray(values, dtype=np.int64), axis=0, keepdims=True).items()}


def replace_integer_column(table, name, values):
    field = table.schema.field(name)
    return table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))


def nonindex_digest(table):
    """Logical Arrow checksum, insensitive to Parquet compression/chunking."""
    table = table.drop(['index']).combine_chunks()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as stream:
        stream.write_table(table)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def prepare_plan(output):
    path = output / 'plan.json'
    if path.exists():
        plan = read(path)
        if plan['script_sha256'] != sha(Path(__file__)):
            raise ValueError('Installer code changed after plan creation')
        return plan
    audit = read(VERIFICATION / 'installation_audit.json')
    if not audit['complete'] or audit['replaced_episodes'] != 60:
        raise ValueError('Raw 60-episode installation has not passed audit')
    raw_install = read(VERIFICATION / 'installation_plan.json')
    selected = {str(Path(row['target']).resolve()): row for row in raw_install['entries']}
    info = read(DATASET / 'meta/info.json')
    converter._validate_dataset_features(info, joint_task_tolerance=True)
    episode_rows = lines(DATASET / 'meta/episodes.jsonl')
    journal = lines(DATASET / 'meta/conversion_state.jsonl')
    stats_rows = lines(DATASET / 'meta/episodes_stats.jsonl')
    if not (len(episode_rows) == len(journal) == len(stats_rows) == info['total_episodes'] == 2500):
        raise ValueError('Expected 2500 complete existing episodes')
    tasks = {r['task']: r['task_index'] for r in lines(DATASET / 'meta/tasks.jsonl')}
    entries, old_start, new_start, found = [], 0, 0, set()
    task_cache = {}
    for i, (episode, journal_row, stat) in enumerate(zip(episode_rows, journal, stats_rows, strict=True)):
        if any(row['episode_index'] != i for row in (episode, journal_row, stat)):
            raise ValueError('Metadata episode indices are not contiguous')
        source_id = journal_row['source_id']
        robot, relative, source_index, seed = source_id.split(':')
        source = (RAW / relative).resolve()
        source.relative_to(RAW)
        chosen = selected.get(str(source))
        new_length = chosen['episode']['frames'] if chosen else episode['length']
        record = dict(episode_index=i, path=info['data_path'].format(
            episode_chunk=i // info['chunks_size'], episode_index=i),
            old_length=episode['length'], new_length=new_length,
            old_start=old_start, new_start=new_start, selected=bool(chosen),
            source_id=source_id)
        if chosen:
            found.add(str(source))
            for name, digest in chosen['after_sha256'].items():
                if sha(source / name) != digest:
                    raise ValueError(f'Corrected source changed: {source / name}')
            if source.parent not in task_cache:
                task_cache[source.parent] = converter._validate_task(source.parent)
            _, manifest, uid, width, height = task_cache[source.parent]
            raw_row = next(r for r in manifest['episodes'] if r['path'] == source.name)
            if (uid, raw_row['episode_index'], raw_row['seed']) != (robot, int(source_index), int(seed)):
                raise ValueError('Conversion journal does not identify the corrected raw episode')
            if raw_row['execution_variant'] != 'tolerance':
                raise ValueError('Selected source is not a tolerance trajectory')
            spec = (source, raw_row, uid, width, height)
            if converter._source_id(RAW, spec) != source_id:
                raise ValueError('Incorrect source mapping')
            record.update(source=str(source), manifest_entry=raw_row, robot_uid=uid,
                width=width, height=height, task_index=tasks[raw_row['instruction']],
                source_sha256=converter._source_fingerprint(spec, joint_task_tolerance=True),
                raw_sha256=chosen['after_sha256'])
        entries.append(record)
        old_start += episode['length']
        new_start += new_length
    if found != set(selected) or old_start != info['total_frames']:
        raise ValueError('The 60 corrected source episodes are not mapped exactly once')
    print('Freezing SHA256 baseline for 2500 Parquets...', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = list(pool.map(lambda r: sha(DATASET / r['path']), entries))
    for record, digest in zip(entries, hashes, strict=True):
        record['before_sha256'] = digest
    plan = dict(dataset=str(DATASET), raw=str(RAW), entries=entries,
        old_total_frames=old_start, new_total_frames=new_start,
        selected_count=60, total_episodes=2500,
        index_only_count=sum(not r['selected'] and r['old_start'] != r['new_start'] for r in entries),
        metadata_sha256={n: sha(DATASET / 'meta' / n) for n in META},
        raw_installation_plan_sha256=sha(VERIFICATION / 'installation_plan.json'),
        converter_sha256=sha(Path(converter.__file__)), script_sha256=sha(Path(__file__)),
        backups_created=False)
    write(path, plan)
    return plan


def stage_episode(payload):
    record, output, plan_sha256 = payload
    directory = output / 'staged' / f'episode_{record["episode_index"]:06d}'
    receipt = directory / 'receipt.json'
    if receipt.exists():
        saved = read(receipt)
        if saved['plan_sha256'] != plan_sha256 or sha(directory / 'replacement.parquet') != saved['after_sha256']:
            raise ValueError('Staged replacement changed')
        return saved
    source = Path(record['source'])
    for name, digest in record['raw_sha256'].items():
        if sha(source / name) != digest:
            raise ValueError('Corrected raw episode changed')
    directory.mkdir(parents=True, exist_ok=True)
    # Each attempt is a fresh NEW one-episode conversion, never an old-data backup.
    converted = Path(tempfile.mkdtemp(prefix='new-conversion-', dir=directory)) / 'dataset'
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset.create(repo_id=f'repair/episode_{record["episode_index"]}',
        root=converted, fps=converter.FPS, robot_type='tasktol_mujoco',
        features=converter._dataset_features(joint_task_tolerance=True),
        image_writer_threads=0, image_writer_processes=0)
    try:
        frames = converter._prepare_episode(source, record['manifest_entry'],
            joint_task_tolerance=True, robot_uid=record['robot_uid'],
            width=record['width'], height=record['height'])
        converter._write_episode(dataset, frames)
    finally:
        dataset.stop_image_writer()
    staged_path = next((converted / 'data').rglob('episode_*.parquet'))
    table = pq.read_table(staged_path)
    schema = pq.read_schema(DATASET / record['path'])
    n = record['new_length']
    if len(table) != n:
        raise ValueError('Converted frame count differs from verified raw episode')
    for name, values in (('episode_index', np.full(n, record['episode_index'])),
                         ('index', np.arange(record['new_start'], record['new_start'] + n)),
                         ('task_index', np.full(n, record['task_index']))):
        table = replace_integer_column(table, name, values)
    table = table.cast(schema)
    pq.write_table(table, directory / 'replacement.parquet', compression='snappy')
    stats = lines(converted / 'meta/episodes_stats.jsonl')[0]
    stats['episode_index'] = record['episode_index']
    for key in ('index', 'episode_index', 'task_index'):
        stats['stats'][key] = scalar_stats(table[key].to_numpy())
    write(directory / 'stats.json', stats)
    saved = dict(episode_index=record['episode_index'], plan_sha256=plan_sha256,
        after_sha256=sha(directory / 'replacement.parquet'), stats_sha256=sha(directory / 'stats.json'))
    write(receipt, saved)
    # Only scratch NEW conversion artifacts are deleted. The staged final replacement remains.
    shutil.rmtree(converted.parent)
    return saved


def prepare_metadata(plan, output):
    receipt = output / 'metadata_plan.json'
    if receipt.exists():
        return read(receipt)
    for name, digest in plan['metadata_sha256'].items():
        if sha(DATASET / 'meta' / name) != digest:
            raise ValueError('Metadata changed before installation')
    episodes = lines(DATASET / 'meta/episodes.jsonl')
    stats = lines(DATASET / 'meta/episodes_stats.jsonl')
    journal = lines(DATASET / 'meta/conversion_state.jsonl')
    info = read(DATASET / 'meta/info.json')
    info['total_frames'] = plan['new_total_frames']
    for row in plan['entries']:
        i, n, start = row['episode_index'], row['new_length'], row['new_start']
        episodes[i]['length'] = n
        if row['selected']:
            stats[i] = read(output / 'staged' / f'episode_{i:06d}' / 'stats.json')
            journal[i]['source_sha256'] = row['source_sha256']
        elif start != row['old_start']:
            stats[i]['stats']['index'] = scalar_stats(np.arange(start, start + n))
    prepared = output / 'metadata'
    write(prepared / 'info.json', info)
    for name, rows in (('episodes.jsonl', episodes), ('episodes_stats.jsonl', stats),
                       ('conversion_state.jsonl', journal)):
        write_lines(prepared / name, rows)
    result = dict(files={n: dict(before_sha256=plan['metadata_sha256'][n],
        after_sha256=sha(prepared / n), source=str(prepared / n)) for n in META if n != 'tasks.jsonl'})
    write(receipt, result)
    return result


def atomic_copy(source, target):
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.new-lerobot-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def install_parquet(record, output):
    target = DATASET / record['path']
    receipt = output / 'installed' / f'episode_{record["episode_index"]:06d}.json'
    saved = read(receipt) if receipt.exists() else None
    actual = sha(target)
    if saved and actual == saved['after_sha256']:
        if not saved['complete']:
            saved['complete'] = True
            write(receipt, saved)
        return saved
    if actual != record['before_sha256']:
        raise ValueError(f'Unknown concurrent edit: {target}')
    if not record['selected'] and record['old_start'] == record['new_start']:
        return dict(episode_index=record['episode_index'], complete=True,
                    after_sha256=actual, operation='untouched')
    if record['selected']:
        staged = output / 'staged' / f'episode_{record["episode_index"]:06d}'
        saved = dict(episode_index=record['episode_index'], complete=False,
            operation='replace_recording', after_sha256=read(staged / 'receipt.json')['after_sha256'])
        if sha(staged / 'replacement.parquet') != saved['after_sha256']:
            raise ValueError('Staged Parquet changed')
        write(receipt, saved)
        atomic_copy(staged / 'replacement.parquet', target)
    else:
        before = pq.read_table(target)
        n, start = record['new_length'], record['new_start']
        if len(before) != n or not np.array_equal(before['index'].to_numpy(),
                np.arange(record['old_start'], record['old_start'] + n)):
            raise ValueError('Original global indices are inconsistent')
        after = replace_integer_column(before, 'index', np.arange(start, start + n))
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.new-lerobot-index-', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            pq.write_table(after, temporary, compression='snappy')
            roundtrip = pq.read_table(temporary)
            if not before.drop(['index']).equals(roundtrip.drop(['index']), check_metadata=True):
                raise ValueError('Index-only rewrite changed training data')
            saved = dict(episode_index=record['episode_index'], complete=False,
                operation='global_index_only', nonindex_sha256=nonindex_digest(before),
                nonindex_columns_exactly_equal=True, after_sha256=sha(temporary))
            # Persist expected new hash BEFORE replacing: resume survives a crash here.
            write(receipt, saved)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    saved['complete'] = True
    write(receipt, saved)
    return saved


def install_metadata(plan, output, prepared):
    for name, record in prepared['files'].items():
        target = DATASET / 'meta' / name
        current = sha(target)
        if sha(Path(record['source'])) != record['after_sha256']:
            raise ValueError('Prepared metadata changed')
        if current == record['after_sha256']:
            continue
        if current != record['before_sha256']:
            raise ValueError(f'Unknown metadata edit: {target}')
        atomic_copy(Path(record['source']), target)
    if sha(DATASET / 'meta/tasks.jsonl') != plan['metadata_sha256']['tasks.jsonl']:
        raise ValueError('Task mapping changed')


def audit_selected(record, table):
    from PIL import Image
    import cv2
    import io
    source = Path(record['source'])
    document, digest = converter.dataset_format.read_trajectory(source)
    tolerance = converter.dataset_format.load_rotation_tolerance(source, document, digest)
    frames = document['trajectory']
    expected = dict(
        state=np.stack([converter.state_from_frame(f, source=source) for f in frames]),
        actions=np.asarray([f['action'] for f in frames], dtype=np.float32),
        phase=np.asarray([converter.PHASE_TO_ID[f['phase']] for f in frames]),
        subtask_index=np.asarray([f['subtask_index'] for f in frames]),
        rotation_tolerance=np.asarray(tolerance, dtype=np.float32),
        trajectory_is_tolerance=np.ones(len(frames), dtype=np.int64),
    )
    for key, values in expected.items():
        column = table[key].combine_chunks()
        if pa.types.is_fixed_size_list(column.type):
            actual = column.values.to_numpy().reshape(len(column), column.type.list_size)
        else:
            actual = column.to_numpy()
        if not np.array_equal(actual, values):
            raise ValueError(f'Raw/LeRobot mismatch in {key}: {record["episode_index"]}')
    samples = sorted({0, len(frames) // 2, len(frames) - 1})
    for column, filename in (('image', 'main_rgb.mp4'), ('wrist_image', 'wrist_rgb.mp4')):
        capture = cv2.VideoCapture(str(source / filename))
        try:
            for index in samples:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError('Source video sample cannot be decoded')
                embedded = table[column][index].as_py()['bytes']
                rgb = np.asarray(Image.open(io.BytesIO(embedded)).convert('RGB'))
                if not np.array_equal(rgb, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)):
                    raise ValueError(f'Embedded camera pixels differ: {record["episode_index"]}/{column}/{index}')
        finally:
            capture.release()
    return 2 * len(samples)


def audit_dataset(plan, output):
    metadata = read(output / 'metadata_plan.json')
    for name, record in metadata['files'].items():
        if sha(DATASET / 'meta' / name) != record['after_sha256']:
            raise ValueError('Incomplete metadata installation')
    if sha(DATASET / 'meta/tasks.jsonl') != plan['metadata_sha256']['tasks.jsonl']:
        raise ValueError('Task IDs changed')
    info = read(DATASET / 'meta/info.json')
    episodes = lines(DATASET / 'meta/episodes.jsonl')
    stats = lines(DATASET / 'meta/episodes_stats.jsonl')
    journal = lines(DATASET / 'meta/conversion_state.jsonl')
    samples, index_only, untouched, tolerance_episodes = 0, 0, 0, 0
    hashes = []
    for count, record in enumerate(plan['entries'], 1):
        target = DATASET / record['path']
        receipt = output / 'installed' / f'episode_{record["episode_index"]:06d}.json'
        if receipt.exists():
            installed = read(receipt)
            expected_sha256 = installed['after_sha256']
            if installed['operation'] == 'global_index_only':
                if not installed['nonindex_columns_exactly_equal']:
                    raise ValueError('Missing exact-column preservation proof')
                index_only += 1
        else:
            if record['selected'] or record['old_start'] != record['new_start']:
                raise ValueError('Missing replacement receipt')
            expected_sha256 = record['before_sha256']
            untouched += 1
        if sha(target) != expected_sha256:
            raise ValueError(f'Installed file checksum mismatch: {target}')
        hashes.append(f'{expected_sha256}  {record["path"]}')
        columns = None if record['selected'] else ['index', 'episode_index', 'frame_index',
            'timestamp', 'trajectory_is_tolerance']
        table = pq.read_table(target, columns=columns)
        n, i, start = record['new_length'], record['episode_index'], record['new_start']
        if len(table) != n or episodes[i]['length'] != n:
            raise ValueError('Episode length mismatch')
        for key, expected in (('index', np.arange(start, start + n)), ('frame_index', np.arange(n)),
                              ('episode_index', np.full(n, i))):
            if not np.array_equal(table[key].to_numpy(), expected):
                raise ValueError(f'Incorrect {key} at episode {i}')
        if not np.allclose(table['timestamp'].to_numpy(), np.arange(n) / info['fps'], atol=1e-5):
            raise ValueError('Incorrect timestamps')
        variant = table['trajectory_is_tolerance'].to_numpy()
        if not np.all(variant == variant[0]):
            raise ValueError('Trajectory type changes within an episode')
        tolerance_episodes += int(variant[0])
        if stats[i]['stats']['index']['min'] != [start] or stats[i]['stats']['index']['max'] != [start + n - 1]:
            raise ValueError('Incorrect shifted index statistics')
        if journal[i]['source_id'] != record['source_id']:
            raise ValueError('Conversion identity changed')
        if record['selected']:
            if journal[i]['source_sha256'] != record['source_sha256']:
                raise ValueError('Updated conversion fingerprint missing')
            samples += audit_selected(record, table)
        if count % 250 == 0:
            print(f'Audit {count}/2500', flush=True)
    if info['total_frames'] != plan['new_total_frames'] or sum(r['length'] for r in episodes) != info['total_frames']:
        raise ValueError('Total frame count mismatch')
    if tolerance_episodes != 500 or info['total_episodes'] != 2500:
        raise ValueError('80/20 dataset composition changed')
    for name in META:
        hashes.append(f'{sha(DATASET / "meta" / name)}  meta/{name}')
    # A fresh upload checksum list; no transfer is started or resumed here.
    (output / 'dataset.sha256').write_text('\n'.join(hashes) + '\n')
    result = dict(complete=True, dataset=str(DATASET), episodes=2500,
        replaced_recordings=60, index_only_rewrites=index_only, byte_unchanged_parquets=untouched,
        unchanged_other_training_columns=2440, image_samples_exact=samples,
        nominal_episodes=2000, tolerance_episodes=500,
        old_total_frames=plan['old_total_frames'], total_frames=info['total_frames'],
        metadata_and_conversion_journal_synchronized=True, backups_created=False,
        plan_sha256=sha(output / 'plan.json'))
    write(output / 'completion_audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--execute', action='store_true', help='Default is preflight only')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    import cv2
    import datasets
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    datasets.disable_progress_bars()
    with ExitStack() as locks:
        lock(locks, output / '.pipeline.lock')
        lock(locks, DATASET / '.conversion.lock')
        lock(locks, RAW / '.collection.lock')
        plan = prepare_plan(output)
        print(json.dumps({k: plan[k] for k in ('total_episodes', 'selected_count',
            'index_only_count', 'old_total_frames', 'new_total_frames')}), flush=True)
        if args.audit_only:
            print(json.dumps(audit_dataset(plan, output)), flush=True)
            return
        if not args.execute:
            print('Preflight complete; add --execute to replace the 60 recordings.', flush=True)
            return
        if sha(Path(converter.__file__)) != plan['converter_sha256']:
            raise ValueError('OpenPI converter changed')
        selected = [r for r in plan['entries'] if r['selected']]
        identity = sha(output / 'plan.json')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(stage_episode, (r, output, identity)) for r in selected]
            for n, future in enumerate(as_completed(futures), 1):
                row = future.result()
                print(f'Converted {n}/60: episode {row["episode_index"]}', flush=True)
                write(output / 'progress.json', dict(stage='convert_selected', done=n, total=60))
        metadata = prepare_metadata(plan, output)
        for n, row in enumerate(plan['entries'], 1):
            install_parquet(row, output)
            if n % 100 == 0 or n == 2500:
                print(f'Installed/reindexed {n}/2500', flush=True)
                write(output / 'progress.json', dict(stage='install_and_reindex', done=n, total=2500))
        install_metadata(plan, output, metadata)
        result = audit_dataset(plan, output)
        write(output / 'progress.json', dict(stage='complete', **result))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
