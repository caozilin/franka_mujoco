from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
import botorch_joint_search
import benchmark_literature_botorch as experiment
from tests.test_botorch_joint_search import history


def test_model_injection_is_explicit_and_restored_even_on_worker_error(monkeypatch):
    original = botorch_joint_search.BoTorchJointSearch
    def worker(job):
        model = botorch_joint_search.BoTorchJointSearch([30.]+[0.]*11, 1, history())
        assert model.profile == 'dsp_warp'
        assert 'Kumaraswamy' in model.configuration['kernel']
        raise RuntimeError('sentinel')
    monkeypatch.setattr(experiment.shared, 'run_case', worker)
    with pytest.raises(RuntimeError, match='sentinel'):
        experiment.run_case(({}, dict(settings=dict(model_profile='dsp_warp')), '.'))
    assert botorch_joint_search.BoTorchJointSearch is original


def test_new_harness_does_not_copy_backend_or_feedback_loop():
    text = Path('benchmark_literature_botorch.py').read_text()
    assert 'return shared.run_case(job)' in text
    assert 'run_counterfactual_trial(' not in text
    assert '_setup_trial(' not in text
    assert 'while len(timings)' not in text
