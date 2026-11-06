"""Resume the audited local LeRobot upload and verify the remote SHA256 list.

Authentication is an already-open dedicated SSH ControlMaster. No password is
stored here, in arguments, or in status files. Intended for a detached local
process so the hours-long transfer also performs its final check unattended.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from replace_lerobot_long60 import DATASET, OUTPUT, lock, read, sha, write

HOST = 'czl@100.73.28.99'
REMOTE = '/home/czl/datasets/lerobot/caozilin/franka_nominal80_tolerance20'
REMOTE_MANIFEST = '/home/czl/datasets/lerobot/franka_nominal80_tolerance20.sha256'
SOCKET = '/tmp/franka_lerobot_verified_upload.sock'


def ssh_options():
    return ['-o', f'ControlPath={SOCKET}', '-o', 'BatchMode=yes',
            '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20',
            '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6']


def rsync_command():
    shell = shlex.join(['ssh', *ssh_options()])
    return ['rsync', '-a', '--checksum', '--partial', '--partial-dir=.rsync-partial',
        '--no-whole-file', '--info=progress2', '--stats',
        '--include=/data/***', '--include=/meta/***', '--exclude=*',
        '-e', shell, str(DATASET) + '/', f'{HOST}:{REMOTE}/']


def main():
    status_path = OUTPUT / 'transfer_status.json'
    status = read(status_path)
    with ExitStack() as locks:
        lock(locks, OUTPUT / '.transfer.lock')
        lock(locks, DATASET / '.conversion.lock')
        audit = read(OUTPUT / 'completion_audit.json')
        if not (audit['complete'] and audit['episodes'] == 2500
                and audit['replaced_recordings'] == 60 and audit['total_frames'] == 421048):
            raise ValueError('Local replacement has not passed the required complete audit')
        manifest = OUTPUT / 'dataset.sha256'
        if len(manifest.read_text().splitlines()) != 2505:
            raise ValueError('Expected 2505 checksum entries')
        status.update(pid=os.getpid(), session_id=None, ssh_control_socket=SOCKET,
            state='uploading', remote_verified=False, local_audit_passed=True,
            checksum_manifest_sha256=sha(manifest), started_unix=time.time())
        write(status_path, status)
        try:
            subprocess.run(['ssh', *ssh_options(), '-O', 'check', HOST], check=True)
            for attempt in range(1, 4):
                status.update(attempt=attempt, updated_unix=time.time())
                write(status_path, status)
                result = subprocess.run(rsync_command())
                if result.returncode == 0:
                    break
                if attempt == 3:
                    raise RuntimeError(f'rsync failed with exit code {result.returncode}')
                print(f'Network transfer retry {attempt}/3; keeping partial data', flush=True)
                time.sleep(10)
            status.update(state='verifying', updated_unix=time.time())
            write(status_path, status)
            subprocess.run(['scp', *ssh_options(), str(manifest), f'{HOST}:{REMOTE_MANIFEST}'], check=True)
            command = (f'cd {shlex.quote(REMOTE)} && sha256sum --quiet -c '
                       f'{shlex.quote(REMOTE_MANIFEST)} && printf "VERIFIED_2505_FILES\\n"')
            subprocess.run(['ssh', *ssh_options(), HOST, command], check=True)
            status.update(state='complete', remote_verified=True, verified_files=2505,
                episodes=2500, frames=421048, finished_unix=time.time(),
                updated_unix=time.time())
            write(status_path, status)
            print(json.dumps(status), flush=True)
            subprocess.run(['ssh', *ssh_options(), '-O', 'exit', HOST], check=False)
        except Exception as error:
            status.update(state='failed', error=str(error), updated_unix=time.time())
            write(status_path, status)
            raise


if __name__ == '__main__':
    main()
