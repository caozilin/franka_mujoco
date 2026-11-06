import hashlib

import pytest

from reuse_verified_tasktol_prefix import verified_file


def test_only_identical_verified_files_can_be_reused(tmp_path):
    source, target = tmp_path/'source', tmp_path/'new'/'parquet'
    source.write_bytes(b'certified')
    digest = hashlib.sha256(b'certified').hexdigest()
    verified_file(source, target, digest)
    assert target.read_bytes() == b'certified'
    assert source.stat().st_ino == target.stat().st_ino
    verified_file(source, target, digest)
    other = tmp_path/'other'
    other.write_bytes(b'other')
    with pytest.raises(ValueError, match='Old file differs'):
        verified_file(other, target, digest)


def test_unknown_existing_destination_is_never_overwritten(tmp_path):
    source, target = tmp_path/'source', tmp_path/'target'
    source.write_bytes(b'certified')
    target.write_bytes(b'unrelated')
    with pytest.raises(ValueError, match='Fresh committed'):
        verified_file(source, target, hashlib.sha256(b'certified').hexdigest())
    assert target.read_bytes() == b'unrelated'
