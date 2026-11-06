from pathlib import Path

import pytest

from benchmark_botorch_joint import verify_context


def test_runner_uses_existing_evaluator_not_private_rollout():
    source = Path('benchmark_botorch_joint.py').read_text()
    assert 'from benchmark_joint_pre_post_t1_60 import best_row, evaluate' in source
    assert 'run_counterfactual_trial(' not in source
    assert 'Physics forbidden in annotation' in source
    assert 'kinematic_continue_after_table_contact=True' in source
    assert 'actual_pre_caps_deg' in source


def test_changed_new_source_fails_context_audit(tmp_path, monkeypatch):
    import benchmark_botorch_joint as runner
    path = tmp_path/'script.py'
    path.write_text('unchanged')
    manifest = dict(backend_code_sha256='backend', code_sha256={str(path): runner.sha(path)},
        source=str(tmp_path), source_hashes={})
    monkeypatch.setattr(runner, 'code_fingerprint', lambda: 'backend')
    verify_context(manifest)
    path.write_text('changed')
    with pytest.raises(ValueError, match='Changed framework'):
        verify_context(manifest)
