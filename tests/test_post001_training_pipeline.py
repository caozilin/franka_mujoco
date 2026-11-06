import hashlib
from pathlib import Path
import subprocess

import pytest

import continue_tasktol_post001_training as local
import remote_tasktol_post001_train as remote


def test_checksum_verification_rejects_escape_and_modified_files(tmp_path):
    (tmp_path/'file').write_bytes(b'original')
    good = hashlib.sha256(b'original').hexdigest()
    remote.verify_map(tmp_path, {'file': good})
    with pytest.raises(ValueError, match='Unsafe'):
        remote.verify_map(tmp_path, {'../file': good})
    with pytest.raises(ValueError, match='Unsafe'):
        remote.verify_map(tmp_path, {'/file': good})
    (tmp_path/'file').write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        remote.verify_map(tmp_path, {'file': good})


def test_generated_launcher_compiles_and_is_detached_and_duplicate_safe():
    text = local.launch_code()
    compile(text, '<launcher>', 'exec')
    assert 'start_new_session=True' in text
    assert "('pid','child_pid')" in text
    assert 'reused_running=True' in text
    assert 'Prior server job failed' in text
    assert 'password' not in text.lower()


def test_remote_scan_hashes_only_requested_relative_files(tmp_path):
    code = local.REMOTE_SCAN.replace(
        "'/mnt/SharedData/czl/raw/franka_nominal80_tolerance20'", repr(str(tmp_path)))
    (tmp_path/'sample').write_bytes(b'example')
    import json
    import sys
    result = subprocess.run([sys.executable, '-c', code], input='["sample", "missing"]',
                            text=True, capture_output=True, check=True)
    values = json.loads(result.stdout)
    assert values == {'sample': hashlib.sha256(b'example').hexdigest(), 'missing': None}
    bad = subprocess.run([sys.executable, '-c', code], input='["../escape"]',
                         text=True, capture_output=True)
    assert bad.returncode != 0 and 'Unsafe' in bad.stderr


def test_pipeline_uses_shared_disk_and_handoff_without_deleting_old_datasets():
    text = Path(remote.__file__).read_text()
    assert "'--workers', '16'" in text
    assert "'--batch-size', '24'" in text  # norm aggregation, not training batch
    assert "batch_size=84, num_train_steps=9000" in text
    assert 'train_tasktol_mix20_4xloss_7gpu_9k.sh' in text
    assert "'--overwrite'" not in text
    assert 'rmtree(' not in text
    assert "command('data_audit'" in text
    assert "command('preflight'" in text
    assert "command('training_audit'" in text
    assert 'checkpoint_step.checkpoint_steps(CHECKPOINT)' in text
    assert 'mujoco.mj_step(' not in text
    assert remote.DATASET.is_relative_to(remote.SHARED)
    assert remote.CHECKPOINT.is_relative_to(remote.SHARED)


def test_ssh_reuses_authentication_without_embedded_credentials():
    options = local.ssh_options()
    assert 'BatchMode=yes' in options and 'StrictHostKeyChecking=yes' in options
    assert local.SOCKET in options
    compile(local.GUARD, '<raw writer guard>', 'exec')
