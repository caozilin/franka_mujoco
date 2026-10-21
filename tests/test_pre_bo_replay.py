from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from visualize_pre_bo_replay import dominant_pre_axes, prediction_grid, prefix_counts, verify_custom_plot_source


def test_archived_plot_audits_model_dependencies_even_if_backend_changed(tmp_path, monkeypatch):
    import visualize_pre_bo_replay as replay
    from benchmark_stage_joint_search import sha
    source=tmp_path/'search.py'; source.write_text('original')
    protocol=tmp_path/'protocol.md'; protocol.write_text('frozen protocol')
    joint=tmp_path/'joint'; joint.mkdir()
    (joint/'manifest.json').write_text('{}')
    monkeypatch.setattr(replay,'PROTOCOL',protocol)
    manifest=dict(code_sha256={str(source):sha(source)},protocol_sha256=sha(protocol),
        joint_source=str(joint),joint_manifest_sha256=sha(joint/'manifest.json'),
        backend_code_sha256='historical')
    audit=replay.verify_archived_plot_source(manifest)
    assert not audit['backend_matches_current']
    assert not audit['backend_executed_during_plot']
    source.write_text('changed')
    with pytest.raises(ValueError,match='Frozen search'):
        replay.verify_archived_plot_source(manifest)


def test_historical_prefixes_never_include_future_feedback():
    assert prefix_counts(1, 10, 26) == dict(before=None, after=None)
    assert prefix_counts(10, 10, 26) == dict(before=None, after=10)
    assert prefix_counts(11, 10, 26) == dict(before=10, after=11)
    assert prefix_counts(26, 10, 26) == dict(before=25, after=26)
    with pytest.raises(ValueError):
        prefix_counts(27, 10, 26)


def test_prediction_mesh_is_conditional_not_projected_training_data():
    anchor = [30., 23.88091483119724, 17.185592354264063, 6.9290217129487255, 0., 0.]
    axes, points = prediction_grid(anchor, (1, 2))
    assert all(a[0] == 0. and a[-1] == 30. for a in axes)
    assert anchor[1] in axes[0] and anchor[2] in axes[1]
    assert np.any(np.all(points == np.asarray(anchor), axis=1))
    assert np.all(points[:, [0, 3, 4, 5]] == np.asarray(anchor)[[0, 3, 4, 5]])
    with pytest.raises(ValueError):
        prediction_grid(anchor, (1, 1))


def test_custom_display_axes_come_from_observed_directional_release_not_layout_number():
    rows=[dict(executed_release_extrema_deg=dict(pregrasp=dict(
        negative=[0.,20.,0.],positive=[0.,.01,15.])))]
    assert dominant_pre_axes(rows,[2,3,4,5])==(2,5)


def test_plotting_never_silently_accepts_changed_search_implementation(tmp_path):
    from benchmark_stage_joint_search import sha
    source=tmp_path/'search.py'
    source.write_text('original')
    manifest=dict(code_sha256={str(source):sha(source)},cases=[],backend_code_sha256='historical')
    audit=verify_custom_plot_source(manifest)
    assert not audit['backend_executed_during_plot']
    assert not audit['backend_matches_current']
    source.write_text('changed')
    with pytest.raises(ValueError,match='search code'):
        verify_custom_plot_source(manifest)


def test_replay_does_not_call_robot_backend():
    source = Path('visualize_pre_bo_replay.py').read_text()
    assert 'run_counterfactual_trial(' not in source
    assert 'run_trial(' not in source
    assert 'diagnostics_matched=True' in source


def test_temporary_preview_state():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js required for interaction tests')
    result = subprocess.run([node, '--test', str(Path(__file__).with_name('bo_replay_state.test.cjs'))],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
