from pathlib import Path

import pytest

import finalize_franka_mixed20_name as finalizer


def setup(tmp_path,monkeypatch,*,complete=True):
    output=tmp_path/'analysis';output.mkdir()
    parent=tmp_path/'datasets';parent.mkdir()
    old=parent/'franka_working';old.mkdir()
    target=parent/'franka_nominal80_tolerance20'
    (old/'evidence.txt').write_text('unchanged data')
    finalizer.annotation.write(output/'plan.json',dict(dataset=str(old)))
    finalizer.annotation.write(output/'completion_audit.json',dict(complete=complete,
        episodes=2500,nominal_episodes=2000,tolerance_episodes=500))
    monkeypatch.setattr(finalizer,'FINAL_DATASET',target)
    def audit(plan,path):
        assert plan['dataset']==str(target)
        assert (target/'evidence.txt').read_text()=='unchanged data'
        return dict(complete=True,dataset=str(target),episodes=2500,
                    nominal_episodes=2000,tolerance_episodes=500)
    monkeypatch.setattr(finalizer.builder,'audit_dataset',audit)
    return output,old,target


def test_rename_waits_for_complete_audit(tmp_path,monkeypatch):
    output,old,target=setup(tmp_path,monkeypatch,complete=False)
    with pytest.raises(ValueError,match='complete audited'):
        finalizer.finalize(output)
    assert old.exists() and not target.exists()


def test_rename_is_idempotent_and_keeps_execution_plan_hash(tmp_path,monkeypatch):
    output,old,target=setup(tmp_path,monkeypatch)
    before=finalizer.annotation.sha(output/'plan.json')
    receipt=finalizer.finalize(output)
    assert receipt['complete']
    assert not old.exists() and target.is_dir()
    assert not old.is_symlink()
    assert finalizer.annotation.sha(output/'plan.json')==before
    assert finalizer.finalize(output)==receipt


def test_existing_target_is_never_overwritten(tmp_path,monkeypatch):
    output,old,target=setup(tmp_path,monkeypatch)
    target.mkdir();(target/'user.txt').write_text('preserve')
    with pytest.raises(FileExistsError):
        finalizer.finalize(output)
    assert old.exists() and (target/'user.txt').read_text()=='preserve'
