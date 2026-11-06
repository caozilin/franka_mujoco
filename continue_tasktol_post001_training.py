"""Wait for the local data audit, delta-upload raw files, then launch training.

No credentials are stored. Reuses the authenticated SSH master. The remote
job is detached and preserves one immutable version for all training inputs.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import traceback

import label_franka_nominal_dsp as labels
import remote_tasktol_post001_train as server

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT/'datasets/franka_nominal80_tolerance20'
UPDATE = ROOT/'analysis_results/pot_pear_post001_dsp16_20261027'
OUTPUT = ROOT/'analysis_results/tasktol_post001_training_20261027'
HOST = 'czl@100.73.28.99'
SOCKET = '/tmp/franka_lerobot_verified_upload.sock'
RUN = server.SHARED/'runs'/server.EXPERIMENT
SCRIPT = ROOT/'remote_tasktol_post001_train.py'
ESSENTIAL = ('trajectory.json', 'main_rgb.mp4', 'wrist_rgb.mp4', 'tolerance_labels.json')


def ssh_options():
    return ['-S', SOCKET, '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6']


def ssh(command, *, data=None):
    result = subprocess.run(['ssh', *ssh_options(), HOST, command], input=data,
                            text=True, capture_output=True, check=True)
    return result.stdout


def remote_python(code, data=None):
    return ssh('python3 -c '+shlex.quote(code), data=json.dumps(data) if data is not None else None)


def freeze_raw_manifest(output):
    from tasktol.data.tolerance_labels import load_rotation_tolerance, trajectory_sha256
    import numpy as np
    audit = labels.read(UPDATE/'completion_audit.json')
    if not (audit['complete'] and audit['nominal_labels'] == 100 and audit['semantic_searches'] == 300
            and audit['extra_queries_per_subtask'] == 16 and audit['other_24_tasks_unchanged']
            and audit['nominal_trajectories_and_videos_unchanged']):
        raise ValueError('Local update has not passed all required gates')
    files, tasks, frames, variants = {}, [], 0, {'nominal': 0, 'tolerance': 0}
    for path in sorted((LOCAL/'panda').glob('*/*/manifest.json')):
        manifest = labels.read(path)
        rows = manifest['episodes']
        if len(rows) != 100 or [r['episode_index'] for r in rows] != list(range(100)):
            raise ValueError(f'Invalid episode cohort: {path}')
        if len({r['seed'] for r in rows}) != 100:
            raise ValueError(f'Duplicate seeds: {path}')
        counts = {'nominal': 0, 'tolerance': 0}
        for row in rows:
            folder = path.parent/row['path']
            document = labels.read(folder/'trajectory.json')
            trajectory_sha256(folder)
            load_rotation_tolerance(folder)
            n = len(document['trajectory'])
            flag = row['execution_variant']
            if flag not in counts or document['episode']['result']['success'] is not True:
                raise ValueError('Invalid execution variant or failed episode')
            if bool(document['episode'].get('tolerance_execution', {}).get('enabled')) != (flag == 'tolerance'):
                raise ValueError('Physical execution flag conflicts with manifest')
            if n != row['frames'] or any(v != n for v in document['episode']['video_frame_counts'].values()):
                raise ValueError('Frame metadata is inconsistent')
            if path.parent.name == 'round_handle_pot_pear_sequence':
                label = labels.read(folder/'tolerance_labels.json')
                first = next(s for s in label['subtasks'] if s['subtask_index'] == 0)
                if np.any(np.asarray(first['postgrasp'][:4]) != 0):
                    raise ValueError('First lid placement still releases Rx/Ry')
            for name in ESSENTIAL:
                file = folder/name
                file.resolve().relative_to(LOCAL.resolve())
                files[file.relative_to(LOCAL).as_posix()] = labels.sha(file)
            counts[flag] += 1
            variants[flag] += 1
            frames += n
        if counts != {'nominal': 80, 'tolerance': 20}:
            raise ValueError(f'Wrong task mix: {path}')
        tasks.append(dict(path=path.parent.relative_to(LOCAL).as_posix(), **counts))
        for name in ('manifest.json', 'task_metadata.json', 'instructions.json'):
            file = path.parent/name
            files[file.relative_to(LOCAL).as_posix()] = labels.sha(file)
        print(f'Raw input verified: {len(tasks)}/25 tasks', flush=True)
    if len(tasks) != 25 or variants != {'nominal': 2000, 'tolerance': 500} or len(files) != 10075:
        raise ValueError('Incomplete full raw dataset')
    for file in sorted(LOCAL.glob('*.json')):
        files[file.relative_to(LOCAL).as_posix()] = labels.sha(file)
    receipt = LOCAL/'collection_batches/20261027_pot_post001/receipt.json'
    files[receipt.relative_to(LOCAL).as_posix()] = labels.sha(receipt)
    manifest = dict(episodes=2500, frames=frames, tasks=tasks, **variants,
        files_sha256=files, local_update_audit_sha256=labels.sha(UPDATE/'completion_audit.json'),
        server_helper_sha256=labels.sha(SCRIPT), repo_id=server.REPO_ID)
    target = output/'raw_manifest.json'
    if target.exists() and labels.read(target) != manifest:
        raise ValueError('Final raw data or server helper changed after version was frozen')
    labels.write(target, manifest)
    return manifest


REMOTE_SCAN = """import hashlib,json,sys
from pathlib import Path
root=Path('/mnt/SharedData/czl/raw/franka_nominal80_tolerance20')
files=json.load(sys.stdin)
result={}
for name in files:
 p=Path(name)
 if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe file path')
 path=root/p
 if not path.exists(): result[name]=None;continue
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''): h.update(chunk)
 result[name]=h.hexdigest()
print(json.dumps(result))
"""

GUARD = """import fcntl,sys
from pathlib import Path
p=Path('/mnt/SharedData/czl/raw/franka_nominal80_tolerance20/.collection.lock')
with p.open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 print('LOCKED',flush=True)
 sys.stdin.read()
"""


def launch_code():
    return f'''import json,os,subprocess
from pathlib import Path
run=Path({str(RUN)!r})
status=run/'status.json'
if status.exists():
 prior=json.loads(status.read_text())
 if prior.get('state')=='complete':
  print(json.dumps(dict(already_complete=True,status=str(status))));raise SystemExit(0)
 for key in ('pid','child_pid'):
  pid=prior.get(key)
  if not pid: continue
  p=Path('/proc/%d/cmdline'%pid)
  if p.exists() and p.read_bytes():
   cmd=p.read_bytes()
   if b'remote_tasktol_post001_train.py' in cmd or b'{server.CONFIG}' in cmd:
    print(json.dumps(dict(reused_running=True,pid=pid,status=str(status))));raise SystemExit(0)
 if prior.get('state')=='failed': raise RuntimeError('Prior server job failed; inspect before restarting')
env=dict(os.environ,PATH='/home/czl/.local/bin:'+os.environ.get('PATH',''),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
env.pop('JAX_PLATFORMS',None)
log=(run/'pipeline.log').open('ab',buffering=0)
p=subprocess.Popen(['/home/czl/.local/bin/uv','run','--no-sync','python','-u',str(run/'control/remote_tasktol_post001_train.py'),'--run-dir',str(run)],cwd='/home/czl/openpi',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,run_dir=str(run),status=str(status),log=str(run/'pipeline.log'))))
'''


def run_pipeline(output, *, no_wait=False):
    status = dict(state='waiting_for_local_update', pid=os.getpid(), started_unix=time.time())
    def publish(**values):
        status.update(values, updated_unix=time.time())
        labels.write(output/'status.json', status)
    publish()
    while not (UPDATE/'completion_audit.json').exists():
        if no_wait:
            raise RuntimeError('Local data pipeline has not completed')
        time.sleep(15)
    with ExitStack() as locks:
        for file in (LOCAL/'.collection.lock', ROOT/'datasets/franka_100_nominal/.collection.lock'):
            handle = locks.enter_context(file.open('a+'))
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish(state='freezing_final_raw')
        manifest = freeze_raw_manifest(output)
        publish(state='comparing_remote_raw', frames=manifest['frames'])
        ssh('mkdir -p '+shlex.quote(str(RUN/'control')))
        guard = subprocess.Popen(['ssh', *ssh_options(), HOST, 'python3 -c '+shlex.quote(GUARD)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            if guard.stdout.readline().strip() != 'LOCKED':
                raise RuntimeError('Remote raw writer lock unavailable: '+guard.stderr.read())
            old = json.loads(remote_python(REMOTE_SCAN, list(manifest['files_sha256'])))
            changed = sorted(p for p, d in manifest['files_sha256'].items() if old.get(p) != d)
            labels.write(output/'raw_delta.json', dict(changed_files=changed,
                bytes=sum((LOCAL/p).stat().st_size for p in changed), old_sha256={p: old[p] for p in changed}))
            filelist = output/'changed_files.txt'
            filelist.write_text(''.join(p+'\n' for p in changed))
            publish(state='uploading_raw_delta', changed_files=len(changed),
                    changed_bytes=sum((LOCAL/p).stat().st_size for p in changed))
            if changed:
                argv = ['rsync', '-a', '--no-owner', '--no-group', '--checksum', '--partial',
                    '--info=progress2', '--files-from', str(filelist),
                    '-e', shlex.join(['ssh', *ssh_options()]), str(LOCAL)+'/', f'{HOST}:{server.RAW}/']
                for attempt in range(1, 4):
                    publish(upload_attempt=attempt)
                    if subprocess.run(argv).returncode == 0:
                        break
                    if attempt == 3:
                        raise RuntimeError('Delta rsync failed after three attempts')
                    time.sleep(10)
            publish(state='verifying_remote_raw')
            actual = json.loads(remote_python(REMOTE_SCAN, list(manifest['files_sha256'])))
            if actual != manifest['files_sha256']:
                raise ValueError('Server raw SHA256 audit failed after upload')
            labels.write(output/'raw_upload_audit.json', dict(complete=True, episodes=2500,
                nominal=2000, tolerance=500, frames=manifest['frames'], files=len(actual),
                changed_files=len(changed), all_sha256_match=True, server_raw=str(server.RAW)))
            for local, name in ((SCRIPT, 'control/remote_tasktol_post001_train.py'),
                                (output/'raw_manifest.json', 'raw_manifest.json'),
                                (output/'raw_upload_audit.json', 'raw_upload_audit.json')):
                subprocess.run(['rsync', '-a', '--checksum', '-e', shlex.join(['ssh', *ssh_options()]),
                    str(local), f'{HOST}:{RUN}/{name}'], check=True)
            remote_python(f"import hashlib;from pathlib import Path;p=Path({str(RUN/'control/remote_tasktol_post001_train.py')!r});assert hashlib.sha256(p.read_bytes()).hexdigest()=={manifest['server_helper_sha256']!r};compile(p.read_text(),str(p),'exec')")
        finally:
            guard.stdin.close()
            guard.wait(timeout=30)
        result = json.loads(remote_python(launch_code()))
        labels.write(output/'server_execution.json', result)
        publish(state='server_pipeline_running', server=result)
    failures = 0
    while True:
        try:
            remote = json.loads(ssh('cat '+shlex.quote(str(RUN/'status.json'))))
            failures = 0
        except (subprocess.CalledProcessError, ValueError):
            failures += 1
            if failures > 10:
                raise RuntimeError('Server status unavailable; job may still be running; do not duplicate')
            time.sleep(30)
            continue
        publish(remote_status=remote)
        if remote['state'] == 'failed':
            raise RuntimeError(remote.get('error', 'Server pipeline failed'))
        if remote['state'] == 'complete':
            audit = json.loads(ssh('cat '+shlex.quote(str(RUN/'completion_audit.json'))))
            if not audit['complete'] or audit['total_steps'] != 9000:
                raise ValueError('Missing full training completion audit')
            labels.write(output/'completion_audit.json', audit)
            publish(state='complete', complete=True, finished_unix=time.time())
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.pipeline.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run_pipeline(output, no_wait=args.no_wait)
        except BaseException:
            path = output/'status.json'
            status = labels.read(path) if path.exists() else {}
            status.update(state='failed', complete=False, error=traceback.format_exc(), updated_unix=time.time())
            labels.write(path, status)
            raise


if __name__ == '__main__':
    main()
