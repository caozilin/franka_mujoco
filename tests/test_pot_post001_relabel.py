from pathlib import Path

import pytest

import relabel_pot_pear_post001 as repair


def test_checked_replacement_preserves_unrelated_edits_and_resumes(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'
    old.write_bytes(b'old')
    new.write_bytes(b'new')
    digest = repair.annotation.sha(old)
    repair.replace_checked(new, old, digest)
    assert old.read_bytes() == b'new'
    repair.replace_checked(new, old, digest)
    old.write_bytes(b'unrelated')
    with pytest.raises(ValueError, match='Concurrent'):
        repair.replace_checked(new, old, digest)
    assert old.read_bytes() == b'unrelated'


def test_repair_reuses_search_and_physical_backend_without_private_rollout():
    text = Path(repair.__file__).read_text()
    assert 'pool.submit(annotation.run_case' in text
    assert 'mixed.collect_selected(' in text
    assert 'annotation.audit_all(' in text
    assert 'publish_dataset_progress=False' in text
    assert "settings'], extra=16" in text
    assert 'mujoco.mj_step(' not in text
    assert 'inverse_kinematics(' not in text


def test_install_rejects_incomplete_physical_cohort(tmp_path):
    plan = dict(source=str(tmp_path/'nominal'), dataset=str(tmp_path/'mixed'), relative='pot')
    with pytest.raises(ValueError, match='exactly 20'):
        repair.install(plan, tmp_path, {}, [])
