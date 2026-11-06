import hashlib
import subprocess
import tarfile

import pytest

import remote_convert_franka_raw as remote
import transfer_raw_and_convert as transfer


def test_checksum_map_validates_names_and_duplicates(tmp_path):
    path = tmp_path / 'files.sha256'
    digest = hashlib.sha256(b'payload').hexdigest()
    path.write_text(f'{digest}  panda/task/trajectory.json\n')
    assert remote.checksum_map(path) == {'panda/task/trajectory.json': digest}
    for name in ('../outside', '/absolute'):
        path.write_text(f'{digest}  {name}\n')
        with pytest.raises(ValueError, match='Unsafe'):
            remote.checksum_map(path)
    path.write_text(f'{digest}  a\n{digest}  a\n')
    with pytest.raises(ValueError, match='duplicate'):
        remote.checksum_map(path)


def test_archive_keeps_raw_and_control_separate(tmp_path, monkeypatch):
    raw = tmp_path / 'raw_source'
    trajectory = raw / 'panda/task/trajectory.json'
    trajectory.parent.mkdir(parents=True)
    trajectory.write_text('real raw trajectory')
    package = tmp_path / 'package'
    (package / 'control').mkdir(parents=True)
    (package / 'control/manifest.json').write_text('control metadata')
    filelist = tmp_path / 'list.txt'
    filelist.write_text('panda/task/trajectory.json\n')
    archive = tmp_path / 'dataset.tar.gz'
    monkeypatch.setattr(transfer, 'RAW', raw)
    subprocess.run(transfer.tar_command(archive, filelist, package), check=True)
    with tarfile.open(archive) as packed:
        assert packed.extractfile('raw/panda/task/trajectory.json').read() == b'real raw trajectory'
        assert packed.extractfile('control/manifest.json').read() == b'control metadata'
        assert not any(p.name.startswith('/') or '..' in p.name.split('/') for p in packed.getmembers())


def test_remote_launch_is_valid_and_keeps_server_job_independent_of_ssh():
    code = transfer.remote_launch_code('a' * 64)
    compile(code, '<remote launcher>', 'exec')
    assert 'Archive SHA256 mismatch' in code
    assert 'start_new_session=True' in code
    assert "'--no-sync'" in code
    assert 'reused_running_job=True' in code
    assert "'--overwrite'" not in code


def test_ssh_uses_existing_authentication_without_storing_password():
    options = transfer.ssh_options()
    assert 'BatchMode=yes' in options
    assert 'StrictHostKeyChecking=yes' in options
    assert not any('password' in item.lower() for item in options)
