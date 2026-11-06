"""Upload a compact raw bundle, then use the server's existing OpenPI converter.

No passwords or server project changes. Reuses only checksum-verified complete
LeRobot episodes and delegates conversion/resume to the original converter.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import traceback

from remote_convert_franka_raw import read, write, sha

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'datasets/franka_nominal80_tolerance20'
LEROBOT = ROOT / 'datasets/lerobot/caozilin/franka_nominal80_tolerance20'
PRIOR = ROOT / 'analysis_results/lerobot_long60_replacement_20261027'
OUTPUT = ROOT / 'analysis_results/raw_upload_server_conversion_20261027'
PROJECT = ROOT.parent / 'openpi'
HOST = 'czl@100.73.28.99'
STAGE = '/mnt/SharedData/czl/.franka_raw_convert_20261027'
SOCKET = '/tmp/franka_lerobot_verified_upload.sock'
META = ('info.json', 'episodes.jsonl', 'episodes_stats.jsonl', 'tasks.jsonl', 'conversion_state.jsonl')


def lock(stack, path):
    handle = stack.enter_context(Path(path).open('a+'))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def ssh_options():
    return ['-o', f'ControlPath={SOCKET}', '-o', 'BatchMode=yes',
            '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20',
            '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6']


def tar_command(archive, filelist, control_parent):
    return ['tar', '-I', 'gzip -1', '-cf', str(archive),
        '--transform=s,^panda/,raw/panda/,', '-C', str(RAW),
        '--verbatim-files-from', '-T', str(filelist), '-C', str(control_parent), 'control']


def prepare_bundle(output):
    control = output / 'control'
    control.mkdir(exist_ok=True)
    plan_path = output / 'package_plan.json'
    if not plan_path.exists():
        audit = read(PRIOR / 'completion_audit.json')
        if not (audit['complete'] and audit['episodes'] == 2500 and audit['total_frames'] == 421048):
            raise ValueError('Local mixed dataset has not passed audit')
        files, episodes, frames = [], 0, 0
        for manifest in sorted((RAW / 'panda').glob('*/*/manifest.json')):
            task = read(manifest)
            for row in task['episodes']:
                directory = manifest.parent / row['path']
                files.extend(directory / n for n in ('trajectory.json', 'main_rgb.mp4',
                    'wrist_rgb.mp4', 'tolerance_labels.json'))
                episodes += 1
                frames += row['frames']
            files.extend(manifest.parent / n for n in ('manifest.json', 'task_metadata.json', 'instructions.json'))
        if episodes != 2500 or frames != 421048 or len(files) != 10075:
            raise ValueError('Unexpected raw dataset coverage')
        file_hashes = {}
        for i, path in enumerate(sorted(files), 1):
            path.resolve().relative_to(RAW.resolve())
            file_hashes[path.relative_to(RAW).as_posix()] = sha(path)
            if i % 1000 == 0:
                print(f'Raw checksums {i}/10075', flush=True)
        (control / 'raw.sha256').write_text(''.join(f'{d}  {p}\n' for p, d in file_hashes.items()))
        (output / 'raw_files.txt').write_text('\n'.join(file_hashes) + '\n')
        for name in META:
            destination = control / 'lerobot_meta' / name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(LEROBOT / 'meta' / name, destination)
        shutil.copyfile(PRIOR / 'dataset.sha256', control / 'lerobot.sha256')
        shutil.copyfile(ROOT / 'remote_convert_franka_raw.py', control / 'remote_convert_franka_raw.py')
        manifest = dict(episodes=episodes, frames=frames, raw_files=len(files),
            raw_bytes=sum(p.stat().st_size for p in files),
            converter_code_sha256={p: sha(PROJECT / p) for p in (
                'examples/franka_mujoco/convert_franka_mujoco_data_to_lerobot.py',
                'src/openpi/shared/franka_mujoco_dataset.py')},
            remote_helper_sha256=sha(ROOT / 'remote_convert_franka_raw.py'),
            preserve_trajectory_is_tolerance=True)
        write(control / 'manifest.json', manifest)
        write(plan_path, dict(raw_sha256=file_hashes, manifest=manifest,
            control_sha256={p.relative_to(control).as_posix(): sha(p) for p in control.rglob('*') if p.is_file()}))
    plan = read(plan_path)
    if sha(ROOT / 'remote_convert_franka_raw.py') != plan['manifest']['remote_helper_sha256']:
        raise ValueError('Remote helper changed after bundle plan creation')
    for relative, digest in plan['control_sha256'].items():
        if sha(control / relative) != digest:
            raise ValueError('Bundle control data changed')
    archive = output / 'franka_nominal80_tolerance20_raw.tar.gz'
    receipt = output / 'archive.json'
    if receipt.exists():
        saved = read(receipt)
        if sha(archive) != saved['sha256']:
            raise ValueError('Raw archive changed')
        return archive, saved
    partial = archive.with_suffix(archive.suffix + '.partial')
    print('Packing compressed raw archive...', flush=True)
    subprocess.run(tar_command(partial, output / 'raw_files.txt', output), check=True)
    # Detect even accidental input edits while packaging; the raw lock is held too.
    for relative, digest in plan['raw_sha256'].items():
        if sha(RAW / relative) != digest:
            raise ValueError('Raw source changed during packaging')
    partial.replace(archive)
    saved = dict(path=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
        raw_bytes=plan['manifest']['raw_bytes'], episodes=2500, frames=421048)
    write(receipt, saved)
    return archive, saved


def remote_launch_code(digest):
    return f'''import hashlib,json,os,subprocess
from pathlib import Path
stage=Path({STAGE!r})
archive=stage/'dataset.tar.gz'
h=hashlib.sha256()
with archive.open('rb') as stream:
 while True:
  chunk=stream.read(8*1024*1024)
  if not chunk: break
  h.update(chunk)
if h.hexdigest()!={digest!r}: raise ValueError('Archive SHA256 mismatch')
marker=stage/'extracted_sha256.txt'
if not marker.exists() or marker.read_text().strip()!={digest!r}:
 subprocess.run(['tar','-xzf',str(archive),'-C',str(stage),'--no-same-owner'],check=True)
 marker.write_text({digest!r})
# LeRobot counts every *.parquet recursively, including rsync fragments.
# Preserve those fragments outside the dataset, never discard complete episodes.
dataset=Path('/mnt/SharedData/czl/lerobot/caozilin/franka_nominal80_tolerance20')
moved=[]
for fragment in dataset.glob('data/chunk-*/.rsync-partial/episode_*.parquet'):
 if not fragment.is_file(): continue
 destination=stage/'transfer_fragments'/fragment.relative_to(dataset)
 if destination.exists(): raise ValueError('Refusing to overwrite a preserved transfer fragment')
 destination.parent.mkdir(parents=True,exist_ok=True)
 fragment.rename(destination)
 moved.append(str(destination))
status=stage/'status.json'
if status.exists():
 prior=json.loads(status.read_text())
 if prior.get('state')=='complete':
  print(json.dumps(dict(already_complete=True,status=str(status))));raise SystemExit(0)
 if prior.get('state')=='failed': raise RuntimeError('Prior conversion failed; inspect status before retry')
 try:
  pid=prior['pid'];cmd=Path('/proc/%d/cmdline'%pid).read_bytes()
  if b'remote_convert_franka_raw.py' in cmd:
   print(json.dumps(dict(pid=pid,reused_running_job=True,status=str(status))));raise SystemExit(0)
 except (KeyError,FileNotFoundError): pass
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_LEROBOT_HOME='/mnt/SharedData/czl/lerobot')
log=(stage/'conversion.log').open('ab',buffering=0)
p=subprocess.Popen(['/home/czl/.local/bin/uv','run','--no-sync','python','-u',str(stage/'control/remote_convert_franka_raw.py'),'--stage',str(stage),'--workers','8'],cwd='/home/czl/openpi',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,status=str(status),log=str(stage/'conversion.log'),preserved_transfer_fragments=moved)))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT / 'status.json'
    status = dict(state='preparing_raw_archive', pid=os.getpid(), started_unix=time.time(),
                  old_lerobot_upload_paused=True, remote_stage=STAGE)
    with ExitStack() as locks:
        lock(locks, OUTPUT / '.pipeline.lock')
        lock(locks, RAW / '.collection.lock')
        lock(locks, LEROBOT / '.conversion.lock')
        write(status_path, status)
        try:
            archive, receipt = prepare_bundle(OUTPUT)
            status.update(archive=receipt)
            if args.prepare_only:
                status.update(state='archive_ready')
                write(status_path, status)
                print(json.dumps(status), flush=True)
                return
            subprocess.run(['ssh', *ssh_options(), HOST, 'mkdir -p ' + shlex.quote(STAGE)], check=True)
            status.update(state='uploading_raw_archive')
            write(status_path, status)
            command = ['rsync', '-a', '--checksum', '--partial', '--info=progress2', '--stats',
                       '-e', shlex.join(['ssh', *ssh_options()]), str(archive), f'{HOST}:{STAGE}/dataset.tar.gz']
            for attempt in range(1, 4):
                status.update(attempt=attempt)
                write(status_path, status)
                result = subprocess.run(command)
                if result.returncode == 0:
                    break
                if attempt == 3:
                    raise RuntimeError(f'Raw transfer failed: {result.returncode}')
                time.sleep(10)
            status.update(state='verifying_archive_and_launching_server')
            write(status_path, status)
            result = subprocess.run(['ssh', *ssh_options(), HOST, 'python3 -'],
                input=remote_launch_code(receipt['sha256']), text=True, capture_output=True, check=True)
            print(result.stdout, flush=True)
            status.update(state='server_conversion_running', server_job=json.loads(result.stdout),
                          raw_archive_uploaded=True)
            write(status_path, status)
            failures = 0
            while True:
                result = subprocess.run(['ssh', *ssh_options(), HOST,
                    'cat ' + shlex.quote(STAGE + '/status.json')], capture_output=True, text=True)
                if result.returncode != 0:
                    failures += 1
                    if failures > 5:
                        raise RuntimeError('Cannot read remote status; conversion may still be running on server')
                else:
                    failures = 0
                    remote = json.loads(result.stdout)
                    status.update(remote_status=remote)
                    write(status_path, status)
                    if remote['state'] == 'complete':
                        status.update(state='complete', complete=True, finished_unix=time.time())
                        write(status_path, status)
                        print(json.dumps(status), flush=True)
                        return
                    if remote['state'] == 'failed':
                        raise RuntimeError(remote['error'])
                time.sleep(30)
        except Exception:
            status.update(state='failed', error=traceback.format_exc(), updated_unix=time.time())
            write(status_path, status)
            raise


if __name__ == '__main__':
    main()
