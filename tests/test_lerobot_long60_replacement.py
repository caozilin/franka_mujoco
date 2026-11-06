import numpy as np
import pytest

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')
pytest.importorskip('openpi.shared.franka_mujoco_dataset')
pytest.importorskip('lerobot.common.datasets.compute_stats')

import replace_lerobot_long60 as repair


def setup_case(tmp_path, monkeypatch, *, selected=False):
    dataset = tmp_path / 'dataset'
    output = tmp_path / 'audit'
    target = dataset / 'data/episode_0.parquet'
    target.parent.mkdir(parents=True)
    table = pa.table(dict(index=[100, 101], state=[[1., 2.], [3., 4.]],
                          image=[b'original image 1', b'original image 2']))
    pq.write_table(table, target)
    monkeypatch.setattr(repair, 'DATASET', dataset)
    row = dict(episode_index=0, path='data/episode_0.parquet', old_start=100,
        new_start=105, new_length=2, selected=selected, before_sha256=repair.sha(target))
    return row, output, target


def test_global_reindex_keeps_all_other_columns_and_schema_exact(tmp_path, monkeypatch):
    row, output, target = setup_case(tmp_path, monkeypatch)
    before = pq.read_table(target)
    receipt = repair.install_parquet(row, output)
    after = pq.read_table(target)
    assert after['index'].to_pylist() == [105, 106]
    assert before.drop(['index']).equals(after.drop(['index']), check_metadata=True)
    assert receipt['nonindex_columns_exactly_equal']
    assert repair.nonindex_digest(before) == repair.nonindex_digest(after)
    assert sorted(p.name for p in target.parent.iterdir()) == ['episode_0.parquet']


def test_completed_reindex_and_crash_after_atomic_replace_are_resumable(tmp_path, monkeypatch):
    row, output, target = setup_case(tmp_path, monkeypatch)
    first = repair.install_parquet(row, output)
    assert repair.install_parquet(row, output) == first
    path = output / 'installed/episode_000000.json'
    incomplete = dict(first, complete=False)
    repair.write(path, incomplete)
    assert repair.install_parquet(row, output) == first
    assert repair.read(path)['complete']
    assert repair.sha(target) == first['after_sha256']


def test_unrelated_edits_block_replacement(tmp_path, monkeypatch):
    row, output, target = setup_case(tmp_path, monkeypatch)
    target.write_bytes(b'user changed this file')
    with pytest.raises(ValueError, match='Unknown concurrent edit'):
        repair.install_parquet(row, output)
    assert target.read_bytes() == b'user changed this file'


def test_episode_without_index_shift_is_byte_unchanged(tmp_path, monkeypatch):
    row, output, target = setup_case(tmp_path, monkeypatch)
    row['new_start'] = row['old_start']
    result = repair.install_parquet(row, output)
    assert result['operation'] == 'untouched'
    assert repair.sha(target) == row['before_sha256']


def test_selected_episode_replaces_only_target_and_keeps_no_backup(tmp_path, monkeypatch):
    row, output, target = setup_case(tmp_path, monkeypatch, selected=True)
    stage = output / 'staged/episode_000000'
    stage.mkdir(parents=True)
    pq.write_table(pa.table(dict(index=[105, 106, 107], state=[[5.], [6.], [7.]])),
                   stage / 'replacement.parquet')
    digest = repair.sha(stage / 'replacement.parquet')
    repair.write(stage / 'receipt.json', dict(after_sha256=digest))
    result = repair.install_parquet(row, output)
    assert result['operation'] == 'replace_recording'
    assert repair.sha(target) == digest
    assert list(target.parent.iterdir()) == [target]


def test_index_statistics_use_official_lerobot_definition():
    stats = repair.scalar_stats(np.arange(105, 109))
    assert stats['min'] == [105] and stats['max'] == [108]
    assert stats['mean'] == [106.5] and stats['count'] == [4]
    assert stats['std'] == pytest.approx([np.std([105, 106, 107, 108])])


def test_upload_reuses_existing_data_without_ignoring_old_or_deleting_unrelated_files():
    import upload_verified_lerobot as upload
    command = upload.rsync_command()
    assert '--checksum' in command and '--partial' in command
    assert '--no-whole-file' in command
    assert '--delete' not in command and '--ignore-existing' not in command
    assert command[-1] == f'{upload.HOST}:{upload.REMOTE}/'
    assert 'BatchMode=yes' in command[command.index('-e') + 1]
    assert not any('password' in part.lower() for part in command)
