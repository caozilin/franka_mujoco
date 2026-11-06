"""Seed the NEW conversion with a byte/source-verified, unchanged old prefix.

Never writes the old dataset and never reuses a changed raw source. This is
a one-time optimization of the current authorized conversion, not a backend.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verified_file(source, target, digest):
    """Link a verified immutable Parquet; reject any different existing file."""
    if sha(source) != digest:
        raise ValueError('Old file differs from independently audited bytes')
    if target.exists():
        if sha(target) != digest:
            raise ValueError('Fresh committed file differs; refusing replacement')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.'+target.name+'.verified-prefix')
    if temporary.exists():
        if sha(temporary) != digest:
            raise ValueError('Unrecognized interrupted prefix link')
    else:
        os.link(source, temporary)
    temporary.replace(target)


def write(path, value):
    temporary = path.with_name('.'+path.name+'.prefix-tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def main():
    root = Path('/mnt/SharedData/czl')
    run = root/'runs/TaskTol_mix20_4xloss_7gpu_bs84_9k_potpost001_dsp16_20261027'
    raw = root/'raw/franka_nominal80_tolerance20'
    old = root/'lerobot/caozilin/franka_nominal80_tolerance20'
    new = root/'lerobot/caozilin/franka_nominal80_tolerance20_potpost001_dsp16_20261027'
    expected_path = root/'.franka_raw_convert_20261027/control/lerobot.sha256'
    expected = {name: digest for digest, name in
                (line.split('  ', 1) for line in expected_path.read_text().splitlines())}
    status_path = run/'status.json'
    prior = json.loads(status_path.read_text())
    if prior['state'] != 'convert':
        raise ValueError('Can seed only the active conversion phase')
    pid = prior['pid']
    command = Path('/proc/%d/cmdline' % pid).read_bytes()
    group = os.getpgid(pid)
    leader = Path('/proc/%d/cmdline' % group).read_bytes()
    if b'remote_tasktol_post001_train.py' not in command or b'remote_tasktol_post001_train.py' not in leader:
        raise ValueError('Expected conversion process group identity mismatch')
    write(status_path, dict(prior, state='reusing_verified_prefix', stopped_group=group))
    os.killpg(group, signal.SIGTERM)
    with ExitStack() as locks:
        for path in (run/'.pipeline.lock', raw/'.collection.lock',
                     root/'.franka_raw_convert_20261027/.conversion.lock'):
            handle = locks.enter_context(path.open('a+'))
            for attempt in range(150):
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(.2)
            else:
                raise RuntimeError('Cannot acquire exclusive lock; no replacement launched')
        p = Path('/proc/%d/cmdline' % pid)
        if p.exists() and p.read_bytes():
            raise RuntimeError('Original helper is still active')
        sys.path.insert(0, '/home/czl/openpi/examples/franka_mujoco')
        import convert_franka_mujoco_data_to_lerobot as converter
        specs = []
        for task in converter._task_directories(raw):
            _, manifest, uid, width, height = converter._validate_task(task)
            specs.extend((task/r['path'], r, uid, width, height)
                         for r in converter._episode_entries(task, manifest))
        info = json.loads((old/'meta/info.json').read_text())
        journal = [json.loads(s) for s in (old/'meta/conversion_state.jsonl').read_text().splitlines()]
        # The first 935 files were transferred byte-for-byte from the audited
        # local LeRobot. Later old files lack that binary proof and are not used.
        prefix, hashes = 935, {}
        committed = converter._repair_partial_dataset(new)
        if committed > prefix:
            raise RuntimeError('Fresh conversion already exceeds reuse prefix')
        for i in range(prefix):
            relative = info['data_path'].format(episode_chunk=i//info['chunks_size'], episode_index=i)
            if journal[i] != dict(episode_index=i, source_id=converter._source_id(raw, specs[i]),
                    source_sha256=converter._source_fingerprint(specs[i], joint_task_tolerance=True)):
                raise ValueError('New raw source differs inside reuse prefix')
            verified_file(old/relative, new/relative, expected[relative])
            hashes[relative] = expected[relative]
        for name in ('info.json', 'tasks.jsonl', 'episodes.jsonl', 'episodes_stats.jsonl', 'conversion_state.jsonl'):
            target = new/'meta'/name
            temporary = target.with_name('.'+name+'.verified-prefix')
            shutil.copyfile(old/'meta'/name, temporary)
            temporary.replace(target)
        if converter._repair_partial_dataset(new) != prefix:
            raise ValueError('Seeded prefix metadata failed standard repair')
        rows = converter._load_conversion_state(new, raw, specs, prefix, joint_task_tolerance=True)
        if len(rows) != prefix:
            raise ValueError('Standard converter rejected seeded source identities')
        for relative, digest in hashes.items():
            if sha(new/relative) != digest:
                raise ValueError('New prefix failed final binary audit')
        write(run/'reuse_prefix_audit.json', dict(complete=True, reused_episodes=prefix,
            fresh_committed_before_reuse=committed, source_fingerprints_exact=True,
            all_parquets_match_independently_audited_bytes=True, old_dataset_unmodified=True,
            hardlinked=True, dataset=str(new), parquet_sha256=hashes,
            rejected_later_old_files='No exact binary checksum match; not reused',
            old_pid=pid, old_process_group=group))
    env = dict(os.environ, PATH='/home/czl/.local/bin:'+os.environ.get('PATH', ''),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS', None)
    with (run/'pipeline.log').open('ab', buffering=0) as log:
        log.write(b'\nResuming NEW version after byte/source-verified unchanged prefix reuse: 935 episodes.\n')
        child = subprocess.Popen(['/home/czl/.local/bin/uv', 'run', '--no-sync', 'python', '-u',
            str(run/'control/remote_tasktol_post001_train.py'), '--run-dir', str(run)],
            cwd='/home/czl/openpi', env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(reused=prefix, new_launcher_pid=child.pid, run=str(run))), flush=True)


if __name__ == '__main__':
    main()
