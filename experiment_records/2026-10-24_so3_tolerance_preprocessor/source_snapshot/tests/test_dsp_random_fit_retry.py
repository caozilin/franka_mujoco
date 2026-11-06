from types import SimpleNamespace

from recover_dsp_random_fit import retry_factory


def test_retry_uses_official_first_success_policy_and_records_optimizer(monkeypatch):
    calls, trace = [], []
    def optimizer(*args, **kwargs):
        return SimpleNamespace(status=SimpleNamespace(name='SUCCESS'), step=3, message='done')
    def official(mll, **kwargs):
        calls.append(kwargs)
        return kwargs['optimizer'](mll)
    result = retry_factory(official, trace)(object(), max_attempts=1, optimizer=optimizer)
    assert result.step == 3
    assert calls[0]['max_attempts'] == 5
    assert 'pick_best_of_all_attempts' not in calls[0]
    assert trace[0]['status'] == 'SUCCESS'
