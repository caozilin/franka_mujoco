from pathlib import Path

import pytest

import migrate_server_datasets as migration


def setup(tmp_path, monkeypatch):
    source, target = tmp_path / 'home_datasets', tmp_path / 'shared_czl'
    (source / 'lerobot/data').mkdir(parents=True)
    (source / 'raw').mkdir()
    (source / 'lerobot/data/episode.parquet').write_bytes(b'verified training content')
    (source / 'raw/archive.partial').write_bytes(b'keep partial upload')
    monkeypatch.setattr(migration, 'SOURCE', source)
    monkeypatch.setattr(migration, 'TARGET', target)
    return source, target


def test_move_keeps_contents_once_and_old_path_works(tmp_path, monkeypatch):
    source, target = setup(tmp_path, monkeypatch)
    result = migration.migrate()
    assert result['complete'] and result['files'] == 2
    assert source.is_symlink() and source.resolve() == target
    assert (source / 'lerobot/data/episode.parquet').read_bytes() == b'verified training content'
    assert (target / 'raw/archive.partial').read_bytes() == b'keep partial upload'
    assert migration.migrate() == result


def test_unknown_existing_destination_is_preserved(tmp_path, monkeypatch):
    source, target = setup(tmp_path, monkeypatch)
    target.mkdir()
    (target / 'other_user_data').write_text('preserve')
    with pytest.raises(ValueError, match='Destination already exists'):
        migration.migrate()
    assert not source.is_symlink()
    assert (target / 'other_user_data').read_text() == 'preserve'


def test_copy_checksum_failure_never_deletes_source(tmp_path, monkeypatch):
    source, target = setup(tmp_path, monkeypatch)
    original = migration.copy_verified
    def fail(row):
        if row['path'].endswith('.partial'):
            raise ValueError('simulated copy failure')
        return original(row)
    monkeypatch.setattr(migration, 'copy_verified', fail)
    with pytest.raises(ValueError, match='simulated'):
        migration.migrate()
    assert not source.is_symlink()
    assert (source / 'lerobot/data/episode.parquet').is_file()
    assert (source / 'raw/archive.partial').is_file()


def test_source_symlinks_are_not_followed(tmp_path, monkeypatch):
    source, target = setup(tmp_path, monkeypatch)
    outside = tmp_path / 'outside.txt'
    outside.write_text('not in scope')
    (source / 'linked_data').symlink_to(outside)
    with pytest.raises(ValueError, match='Source contains symlinks'):
        migration.migrate()
    assert outside.read_text() == 'not in scope'
    assert (source / 'raw/archive.partial').is_file()
