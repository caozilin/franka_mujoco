"""Move the user's server dataset tree after checksum verification.

Run via SSH with the server's Python. The old root becomes a compatibility
symlink, so existing training configs and the already-built raw bundle work.
No recursive deletion: only frozen, verified source files are unlinked.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback

SOURCE = Path('/home/czl/datasets')
TARGET = Path('/mnt/SharedData/czl')
RECORD = '.dataset_migration_20261027'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write(path, document):
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def copy_verified(row):
    source, target = SOURCE / row['path'], TARGET / row['path']
    if target.exists():
        if not target.is_file() or sha(target) != row['sha256']:
            raise ValueError('Unexpected destination content: ' + str(target))
        return row['path']
    if not source.is_file() or source.is_symlink() or sha(source) != row['sha256']:
        raise ValueError('Source changed: ' + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(target.parent), prefix='.new-migration-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copy2(str(source), str(temporary))
        if sha(temporary) != row['sha256']:
            raise ValueError('Copied file checksum mismatch: ' + row['path'])
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return row['path']


def migrate():
    if SOURCE.is_symlink():
        if SOURCE.resolve() != TARGET.resolve():
            raise ValueError('Old dataset root points somewhere unexpected')
        audit = read(TARGET / RECORD / 'completion_audit.json')
        if not audit['complete']:
            raise ValueError('Missing completed migration audit')
        return audit
    if TARGET.exists() and not (TARGET / RECORD / 'plan.json').exists():
        raise ValueError('Destination already exists without this migration plan; refusing overwrite')
    if not SOURCE.is_dir():
        raise ValueError('Original dataset root does not exist')
    TARGET.mkdir(mode=0o775, parents=False, exist_ok=True)
    record = TARGET / RECORD
    record.mkdir(exist_ok=True)
    with (record / '.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state='freezing_source', started_unix=time.time(), source=str(SOURCE), target=str(TARGET))
        write(record / 'status.json', status)
        try:
            if (record / 'plan.json').exists():
                plan = read(record / 'plan.json')
            else:
                paths = sorted(SOURCE.rglob('*'))
                if any(p.is_symlink() for p in paths):
                    raise ValueError('Source contains symlinks; review before moving')
                files = [p for p in paths if p.is_file()]
                if any(not p.is_dir() and not p.is_file() for p in paths):
                    raise ValueError('Unexpected non-file content inside dataset tree')
                rows = []
                for i, path in enumerate(files, 1):
                    rows.append(dict(path=path.relative_to(SOURCE).as_posix(),
                        bytes=path.stat().st_size, sha256=sha(path)))
                    if i % 100 == 0:
                        print('Freeze %d/%d' % (i, len(files)), flush=True)
                plan = dict(source=str(SOURCE), target=str(TARGET), files=rows,
                    total_bytes=sum(r['bytes'] for r in rows),
                    directories=[p.relative_to(SOURCE).as_posix() for p in paths if p.is_dir()])
                if shutil.disk_usage(str(TARGET)).free < plan['total_bytes'] * 1.1:
                    raise ValueError('Insufficient destination free space')
                write(record / 'plan.json', plan)
            status.update(state='copying_and_verifying', total_files=len(plan['files']), bytes=plan['total_bytes'])
            write(record / 'status.json', status)
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(copy_verified, row) for row in plan['files']]
                for i, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if i % 100 == 0 or i == len(futures):
                        status.update(copied=i)
                        write(record / 'status.json', status)
                        print('Copied and SHA256 verified %d/%d' % (i, len(futures)), flush=True)
            # Verify the full destination AND unchanged source before removing any source file.
            for row in plan['files']:
                source, target = SOURCE / row['path'], TARGET / row['path']
                if sha(target) != row['sha256']:
                    raise ValueError('Destination changed after copy')
                if source.exists() and sha(source) != row['sha256']:
                    raise ValueError('Original changed during migration')
            status.update(state='removing_only_verified_original_files')
            write(record / 'status.json', status)
            for row in plan['files']:
                source = SOURCE / row['path']
                if source.exists():
                    source.unlink()
            for relative in sorted(plan['directories'], key=lambda p: len(Path(p).parts), reverse=True):
                directory = SOURCE / relative
                if directory.exists():
                    directory.rmdir()  # Fails rather than deleting unexpected new contents.
            SOURCE.rmdir()
            SOURCE.symlink_to(TARGET, target_is_directory=True)
            audit = dict(complete=True, source_compatibility_symlink=str(SOURCE),
                actual_storage=str(TARGET), files=len(plan['files']), bytes=plan['total_bytes'],
                all_file_sha256_verified=True, duplicate_original_data_retained=False,
                finished_unix=time.time())
            write(record / 'completion_audit.json', audit)
            write(record / 'status.json', dict(state='complete', **audit))
            return audit
        except Exception:
            status.update(state='failed', error=traceback.format_exc())
            write(record / 'status.json', status)
            raise


if __name__ == '__main__':
    print(json.dumps(migrate()), flush=True)
