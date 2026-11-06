"""Run the authorized OpenPI conversion, checks and seven-GPU training.

This is orchestration only. Dataset conversion, normalization, transforms,
training and checkpointing are delegated to the installed OpenPI code.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import dataclasses
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

PROJECT = Path('/home/czl/openpi')
SHARED = Path('/mnt/SharedData/czl')
RAW = SHARED/'raw/franka_nominal80_tolerance20'
REPO_ID = 'caozilin/franka_nominal80_tolerance20_potpost001_dsp16_20261027'
EXPERIMENT = 'TaskTol_mix20_4xloss_7gpu_bs84_9k_potpost001_dsp16_20261027'
CONFIG = 'pi05_tasktol_mix20_4xloss_7gpu_9k'
DATASET = SHARED/'lerobot'/REPO_ID
ASSETS = SHARED/'assets/pi05_franka_mujoco_joint13'
ACTION_ASSETS = SHARED/'assets/pi05_franka_mujoco'
ARROW = SHARED/'hf_datasets'/REPO_ID
CHECKPOINT = SHARED/'checkpoints'/CONFIG/EXPERIMENT
CODE_FILES = (
    'examples/franka_mujoco/convert_franka_mujoco_data_to_lerobot.py',
    'src/openpi/shared/franka_mujoco_dataset.py',
    'scripts/compute_franka_mujoco_norm_stats.py', 'scripts/train.py',
    'src/openpi/training/config.py', 'src/openpi/training/data_loader.py',
    'src/openpi/training/checkpoints.py', 'src/openpi/training/experiment_tracking.py',
    'examples/franka_mujoco/train_tasktol_mix20_4xloss_7gpu_9k.sh',
    'pyproject.toml', 'uv.lock',
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_map(root, checksums):
    for name, expected in checksums.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unsafe checksum path: {name}')
        if sha(Path(root)/relative) != expected:
            raise ValueError(f'Checksum mismatch: {root}/{name}')


def environment():
    return dict(os.environ, PATH='/home/czl/.local/bin:'+os.environ.get('PATH', ''),
        HF_ENDPOINT='https://hf-mirror.com', HF_LEROBOT_HOME=str(SHARED/'lerobot'),
        HF_DATASETS_CACHE=str(ARROW), CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6',
        XLA_PYTHON_CLIENT_MEM_FRACTION='0.95', PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        SWANLAB_LOG_DIR=str(SHARED/'swanlog'))


def converter_module():
    sys.path.insert(0, str(PROJECT/'examples/franka_mujoco'))
    import convert_franka_mujoco_data_to_lerobot as converter
    return converter


def audit_data(run):
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
    converter = converter_module()
    manifest = read(run/'raw_manifest.json')
    verify_map(RAW, manifest['files_sha256'])
    meta = LeRobotDatasetMetadata(REPO_ID, root=DATASET)
    converter.dataset_format.validate_export_info(meta.info, joint_task_tolerance=True)
    if meta.total_episodes != 2500 or meta.total_frames != manifest['frames']:
        raise ValueError('Converted totals do not match final raw input')
    specs = []
    tasks = list(converter._task_directories(RAW))
    for task in tasks:
        _, source_manifest, uid, width, height = converter._validate_task(task)
        rows = list(converter._episode_entries(task, source_manifest))
        if len(rows) != 100 or sum(r.get('execution_variant') == 'tolerance' for r in rows) != 20:
            raise ValueError(f'Wrong per-task 80/20 composition: {task}')
        specs.extend((task/r['path'], r, uid, width, height) for r in rows)
    if len(tasks) != 25 or len(specs) != 2500:
        raise ValueError('Missing tasks or episodes')
    journal = [json.loads(r) for r in (DATASET/'meta/conversion_state.jsonl').read_text().splitlines()]
    if len(journal) != 2500:
        raise ValueError('Conversion journal is incomplete')
    counts, hashes, start = Counter(), {}, 0
    for i, spec in enumerate(specs):
        source, row, _, _, _ = spec
        document, digest = converter.dataset_format.read_trajectory(source)
        frames = document['trajectory']
        n = len(frames)
        flag = int(row['execution_variant'] == 'tolerance')
        expected = dict(state=np.stack([converter.state_from_frame(f, source=source) for f in frames]),
            actions=np.asarray([f['action'] for f in frames], dtype=np.float32),
            rotation_tolerance=np.asarray(converter.dataset_format.load_rotation_tolerance(
                source, document, digest), dtype=np.float32),
            phase=np.asarray([converter.PHASE_TO_ID[f['phase']] for f in frames]),
            subtask_index=np.asarray([f['subtask_index'] for f in frames]),
            trajectory_is_tolerance=np.full(n, flag), index=np.arange(start, start+n),
            frame_index=np.arange(n), episode_index=np.full(n, i))
        path = DATASET/meta.get_data_file_path(i)
        table = pq.read_table(path, columns=list(expected))
        if len(table) != n or meta.episodes[i]['length'] != n:
            raise ValueError(f'Frame count mismatch: {i}')
        for key, values in expected.items():
            actual = np.asarray(table[key].to_pylist())
            if values.ndim == 1:
                actual = actual.reshape(-1)
            if not np.array_equal(actual, values):
                raise ValueError(f'Raw/LeRobot mismatch: episode {i}, {key}')
        if journal[i] != dict(episode_index=i, source_id=converter._source_id(RAW, spec),
                source_sha256=converter._source_fingerprint(spec, joint_task_tolerance=True)):
            raise ValueError(f'Wrong conversion identity: {i}')
        counts[flag] += 1
        hashes[path.relative_to(DATASET).as_posix()] = sha(path)
        start += n
        if (i+1) % 250 == 0:
            print(f'Independent data audit {i+1}/2500', flush=True)
    if counts != {0: 2000, 1: 500} or start != manifest['frames']:
        raise ValueError('Invalid global mix or frame total')
    for name in ('info.json', 'tasks.jsonl', 'episodes.jsonl', 'episodes_stats.jsonl', 'conversion_state.jsonl'):
        hashes['meta/'+name] = sha(DATASET/'meta'/name)
    write(run/'dataset_hashes.json', hashes)
    result = dict(complete=True, tasks=25, episodes=2500, frames=start, nominal=2000, tolerance=500,
        all_raw_files_verified=True, all_numeric_columns_exact=True, all_source_journal_entries_verified=True,
        dataset=str(DATASET), repo_id=REPO_ID, raw_manifest_sha256=sha(run/'raw_manifest.json'))
    write(run/'data_audit.json', result)


def preflight(run):
    import numpy as np
    from openpi.shared import normalize
    from openpi.training import config, data_loader
    cfg = config.get_config(CONFIG)
    expected = dict(batch_size=84, num_train_steps=9000, num_workers=8, seed=42, ema_decay=None,
        fsdp_devices=1, log_interval=10, save_interval=1500, keep_period=1500,
        project_name='openpi-tasktol', swanlab_enabled=True, swanlab_mode='online')
    for key, value in expected.items():
        if getattr(cfg, key) != value:
            raise ValueError(f'Handoff setting changed: {key}')
    for key, value in dict(warmup_steps=300, peak_lr=5e-5, decay_steps=9000, decay_lr=5e-6).items():
        if getattr(cfg.lr_schedule, key) != value:
            raise ValueError(f'Handoff LR changed: {key}')
    if (cfg.data.tolerance_trajectory_action_loss_weight != 4. or cfg.model.action_horizon != 16
            or cfg.model.action_dim != 13 or cfg.model.max_token_len != 48
            or tuple(cfg.model.action_loss_groups) != (('action', 0, 7, 1.), ('rotation_tolerance', 7, 13, .5))):
        raise ValueError('Wrong model horizon, dimensions, text length or loss weights')
    stats = normalize.load(ASSETS/REPO_ID)
    for key, size in (('state', 7), ('actions', 13)):
        for field in ('mean', 'std', 'q01', 'q99'):
            values = np.asarray(getattr(stats[key], field))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f'Invalid normalization: {key}/{field}')
        if np.any(stats[key].std < 0):
            raise ValueError('Negative normalization std')
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, repo_id=REPO_ID,
        lerobot_dataset_root=str(DATASET), hf_datasets_cache_dir=str(ARROW),
        assets=config.AssetsConfig(assets_dir=str(ASSETS))))
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data_cfg.norm_stats is None or data_cfg.asset_id != REPO_ID:
        raise ValueError('Training transforms did not load this version of normalization')
    dataset = data_loader.create_torch_dataset(data_cfg, cfg.model.action_horizon, cfg.model)
    transformed = data_loader.transform_dataset(dataset, data_cfg)
    # Include one nominal and one physical tolerance episode in each task,
    # rather than checking only three possibly nominal global frame indices.
    episodes = [json.loads(line) for line in (DATASET/'meta/episodes.jsonl').read_text().splitlines()]
    converter = converter_module()
    samples, offset, seen = [], 0, set()
    index = 0
    for task in converter._task_directories(RAW):
        _, manifest, _, _, _ = converter._validate_task(task)
        for row in converter._episode_entries(task, manifest):
            flag = int(row['execution_variant'] == 'tolerance')
            key = (str(task), flag)
            if key not in seen:
                sample = transformed[offset]
                actions, state = np.asarray(sample['actions']), np.asarray(sample['state'])
                weight = float(np.asarray(sample['action_loss_weight']))
                if (actions.shape != (16, 13) or state.shape != (13,) or
                        not np.isfinite(actions).all() or not np.isfinite(state).all() or
                        weight != (4. if flag else 1.)):
                    raise ValueError(f'Invalid transformed sample or loss weight: {offset}')
                for image in sample['image'].values():
                    if not np.isfinite(np.asarray(image)).all():
                        raise ValueError('Nonfinite image input')
                samples.append(dict(frame=offset, tolerance=flag, action_loss_weight=weight,
                    actions_shape=list(actions.shape), state_shape=list(state.shape)))
                seen.add(key)
            offset += episodes[index]['length']
            index += 1
    if len(samples) != 50 or offset != len(dataset):
        raise ValueError('Incomplete per-task nominal/tolerance preflight coverage')
    stats_hashes = {str(base/REPO_ID/'norm_stats.json'): sha(base/REPO_ID/'norm_stats.json')
                    for base in (ASSETS, ACTION_ASSETS)}
    write(run/'preflight_audit.json', dict(complete=True, samples=samples, stats_sha256=stats_hashes,
        frames=len(dataset), repo_id=REPO_ID, config=expected,
        action_loss_weights=dict(nominal=1., tolerance=4.), tolerance_loss_weight=.5,
        action_horizon=16, arrow_cache=str(ARROW)))
    print('PREFLIGHT_OK', flush=True)


def audit_training(run):
    from orbax.checkpoint._src.path import step as checkpoint_step
    import orbax.checkpoint as ocp
    verify_map(PROJECT, read(run/'server_code_sha256.json'))
    expected = list(range(1500, 9001, 1500))
    finalized = sorted(checkpoint_step.checkpoint_steps(CHECKPOINT))
    if finalized != expected:
        raise ValueError(f'Wrong finalized checkpoints: {finalized}')
    stats = read(run/'preflight_audit.json')['stats_sha256']
    verify_map('/', {str(Path(p).relative_to('/')): d for p, d in stats.items()})
    records = []
    for value in expected:
        root = CHECKPOINT/str(value)
        for part in ('params', 'train_state', 'assets'):
            if not (root/part).is_dir():
                raise ValueError(f'Missing checkpoint part: {root/part}')
        checkpointer = ocp.PyTreeCheckpointer()
        for part in ('params', 'train_state'):
            metadata = checkpointer.metadata(root/part)
            if metadata is None:
                raise ValueError(f'Unreadable checkpoint metadata: {root/part}')
        if sha(root/'assets'/REPO_ID/'norm_stats.json') != stats[str(ASSETS/REPO_ID/'norm_stats.json')]:
            raise ValueError(f'Checkpoint stats are not this data version: {value}')
        files = [p for p in root.rglob('*') if p.is_file()]
        records.append(dict(step=value, path=str(root), files=len(files),
                            bytes=sum(p.stat().st_size for p in files), metadata_readable=True))
    text = (run/'train.log').read_text(errors='replace')
    steps = []
    for match in re.finditer(r'Step (\d+): ([^\r\n]+)', text):
        step = int(match.group(1))
        for value in re.findall(r'=[ ]*([-+]?\d+(?:\.\d*)?(?:e[-+]?\d+)?|nan|inf)', match.group(2), re.I):
            if not math.isfinite(float(value)):
                raise ValueError(f'Nonfinite training metric at step {step}')
        steps.append(step)
    if not set(range(10, 9001, 10)).issubset(steps) or 'TRAIN_EXIT=0' not in text:
        raise ValueError('Missing complete finite training log or successful exit')
    if not (CHECKPOINT/'swanlab_id.txt').read_text().strip():
        raise ValueError('Missing SwanLab online experiment identity')
    verify_map(DATASET, read(run/'dataset_hashes.json'))
    verify_map(RAW, read(run/'raw_manifest.json')['files_sha256'])
    result = dict(complete=True, config=CONFIG, experiment=EXPERIMENT, repo_id=REPO_ID,
        total_steps=9000, global_batch=84, gpu_indices=list(range(7)), training_exit_code=0,
        finalized_checkpoints=records, all_900_log_steps_present=True, finite_logged_metrics=True,
        raw_and_lerobot_files_unchanged_since_audit=True, normalization_matches_all_checkpoints=True,
        swanlab_id=(CHECKPOINT/'swanlab_id.txt').read_text().strip(),
        data_audit_sha256=sha(run/'data_audit.json'), preflight_audit_sha256=sha(run/'preflight_audit.json'))
    write(run/'completion_audit.json', result)


def pipeline(run):
    status = dict(state='starting', pid=os.getpid(), started_unix=time.time(), run_dir=str(run))
    def publish(**values):
        status.update(values, updated_unix=time.time())
        write(run/'status.json', status)
    def command(name, argv, *, cpu=False):
        env = environment()
        if cpu:
            env['JAX_PLATFORMS'] = 'cpu'
        else:
            env.pop('JAX_PLATFORMS', None)
        with (run/(name+'.log')).open('ab', buffering=0) as log:
            process = subprocess.Popen(argv, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            publish(state=name, child_pid=process.pid, child_command=argv)
            code = process.wait()
            log.write(f'\n{name.upper()}_EXIT={code}\n'.encode())
        if code:
            raise RuntimeError(f'{name} failed with exit {code}; inspect {run/(name+".log")}')
        publish(child_exit_code=code)
    uv = ['/home/czl/.local/bin/uv', 'run', '--no-sync', 'python', '-u']
    self_command = uv+[str(Path(__file__).resolve()), '--run-dir', str(run)]
    run.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for path in (run/'.pipeline.lock', RAW/'.collection.lock'):
            handle = locks.enter_context(path.open('a+'))
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()
        try:
            frozen = run/'server_code_sha256.json'
            if frozen.exists():
                verify_map(PROJECT, read(frozen))
            else:
                write(frozen, {p: sha(PROJECT/p) for p in CODE_FILES})
            verify_map(RAW, read(run/'raw_manifest.json')['files_sha256'])
            if not (run/'data_audit.json').exists():
                argv = uv+['examples/franka_mujoco/convert_franka_mujoco_data_to_lerobot.py',
                    '--raw-dir', str(RAW), '--repo-id', REPO_ID, '--joint-task-tolerance',
                    '--workers', '16', '--image-writer-processes', '0', '--image-writer-threads', '2',
                    '--progress-interval-seconds', '30']
                if (DATASET/'meta/info.json').exists():
                    argv.append('--resume')
                command('convert', argv, cpu=True)
                command('data_audit', self_command+['--mode', 'audit-data'], cpu=True)
            if not (run/'preflight_audit.json').exists():
                for path in (ARROW, ASSETS, ACTION_ASSETS, SHARED/'checkpoints', SHARED/'swanlog'):
                    path.mkdir(parents=True, exist_ok=True)
                command('norm_stats', uv+['scripts/compute_franka_mujoco_norm_stats.py',
                    '--dataset-root', str(DATASET), '--source', 'lerobot', '--joint-task-tolerance',
                    '--action-horizon', '16', '--batch-size', '24',
                    '--joint-output-dir', str(ASSETS/REPO_ID), '--pi05-output-dir', str(ACTION_ASSETS/REPO_ID)], cpu=True)
                command('preflight', self_command+['--mode', 'preflight'], cpu=True)
            verify_map(PROJECT, read(frozen))
            # Never evict another user's GPU workload to make room.
            query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'], text=True)
            rows = [[int(v.strip()) for v in line.split(',')] for line in query.strip().splitlines()]
            if len(rows) < 7 or any(index != i or used > 1024 or util > 5
                    for i, (index, used, util) in enumerate(rows[:7])):
                raise RuntimeError('Required GPUs are occupied; do not terminate unrelated jobs')
            if os.statvfs(SHARED).f_bavail*os.statvfs(SHARED).f_frsize < 90*1024**3:
                raise RuntimeError('Less than 90GiB available before six-checkpoint training')
            if not (run/'training_success.json').exists():
                command('swanlab_verify', uv+['-m', 'swanlab', 'verify'], cpu=True)
                argv = ['bash', 'examples/franka_mujoco/train_tasktol_mix20_4xloss_7gpu_9k.sh',
                    '--data.repo-id', REPO_ID, '--data.lerobot-dataset-root', str(DATASET),
                    '--data.hf-datasets-cache-dir', str(ARROW), '--data.assets.assets-dir', str(ASSETS),
                    '--checkpoint-base-dir', str(SHARED/'checkpoints'), '--exp-name', EXPERIMENT,
                    '--swanlab-log-dir', str(SHARED/'swanlog')]
                if CHECKPOINT.exists():
                    argv.append('--resume')
                write(run/'training_command.json', dict(argv=argv, config=CONFIG, experiment=EXPERIMENT,
                    data_audit_sha256=sha(run/'data_audit.json'), preflight_sha256=sha(run/'preflight_audit.json')))
                command('train', argv)
                write(run/'training_success.json', dict(exit_code=0, finished_unix=time.time()))
            command('training_audit', self_command+['--mode', 'audit-training'], cpu=True)
            publish(state='complete', complete=True, finished_unix=time.time())
        except BaseException:
            publish(state='failed', complete=False, error=traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('pipeline', 'audit-data', 'preflight', 'audit-training'), default='pipeline')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(SHARED/'runs'):
        raise ValueError('Run directory must be on the authorized shared disk')
    os.environ.update(environment())
    if args.mode == 'pipeline':
        pipeline(run)
    elif args.mode == 'audit-data':
        audit_data(run)
    elif args.mode == 'preflight':
        preflight(run)
    else:
        audit_training(run)


if __name__ == '__main__':
    main()
