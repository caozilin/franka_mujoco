from concurrent.futures import Future
from types import SimpleNamespace

import mujoco
import pytest

from tasktol.teleop import nominal_preparation as module


def test_nonblocking_snapshot_latest_request_and_close(monkeypatch):
    pools=[]

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs['max_workers']==1
            assert kwargs['mp_context'].get_start_method()=='spawn'
            self.jobs=[]
            self.closed=None
            self.terminated=0
            self._processes={1:SimpleNamespace(is_alive=lambda:True,
                terminate=lambda:setattr(self,'terminated',self.terminated+1))}
            pools.append(self)

        def submit(self, fn, *args):
            future=Future()
            future.set_running_or_notify_cancel()
            self.jobs.append((future,args))
            return future

        def shutdown(self, **kwargs):
            self.closed=kwargs

    monkeypatch.setattr(module,'ProcessPoolExecutor',Pool)
    monkeypatch.setattr(module, '_prepare', lambda *args, **kwargs:
        (_ for _ in ()).throw(module.NominalChoiceNotCached('cold')))
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".02"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    worker=module.BackgroundNominalPreparation()
    options=dict(robot_uid='panda',scene='test',task='test',seed=0,iterations=20,
                 domain_randomization_enabled=True)
    worker.request(('first',),model,data,**options)
    with pytest.raises(module.PreparationPending):worker.poll()
    first,args=pools[0].jobs[0]
    assert args[-1] is True
    data.qpos[0]=.2
    model.geom_size[0,0]=.04
    assert args[0].geom_size[0,0]==.02 and args[1].qpos[0]==0
    worker.request(('second',),model,data,**options)
    first.set_result('stale result')
    with pytest.raises(module.PreparationPending):worker.poll()
    assert len(pools) == 2
    assert pools[0].terminated == 1
    second,_=pools[1].jobs[0]
    second.set_result('latest result')
    assert worker.poll()=='latest result'
    worker.close()
    assert pools[1].closed==dict(wait=False,cancel_futures=True)
    assert pools[1].terminated==1
    assert worker.key is None


def test_background_error_is_not_a_success(monkeypatch):
    worker=module.BackgroundNominalPreparation()
    worker.future=Future()
    worker.future.set_exception(RuntimeError('solver failed'))
    with pytest.raises(RuntimeError,match='solver failed'):worker.poll()
    worker.close()


def test_warm_request_never_clones_or_sends_model_to_worker(monkeypatch):
    result = (object(), object())
    calls = []

    def prepare(*args, **kwargs):
        assert kwargs == {'cache_only': True}
        calls.append(args)
        return result

    monkeypatch.setattr(module, '_prepare', prepare)
    monkeypatch.setattr(module, 'ProcessPoolExecutor', lambda **kwargs:
        pytest.fail('warm cache spawned a process'))
    monkeypatch.setattr(module.copy, 'copy', lambda value:
        pytest.fail('warm cache cloned the model'))
    worker = module.BackgroundNominalPreparation()
    model, data = object(), object()
    for i in range(3):
        worker.request((i,), model, data, robot_uid='panda', scene='scene',
            task='task', seed=25, iterations=20, domain_randomization_enabled=True)
        assert worker.poll() == result and worker.key == (i,)
    assert len(calls) == 3
    assert all(args[0] is model and args[1] is data for args in calls)
    assert worker.pool is None
    worker.close()


def test_warm_request_bypasses_previous_pending_job(monkeypatch):
    result = (object(), object())
    monkeypatch.setattr(module, '_prepare', lambda *args, **kwargs: result)
    worker = module.BackgroundNominalPreparation()
    stale = Future()
    stale.set_running_or_notify_cancel()
    worker.future = stale
    worker.request(('warm',), object(), object(), robot_uid='panda', scene='scene',
        task='task', seed=25, iterations=20)
    assert worker.poll() == result and not stale.done()
    stale.set_result('obsolete')
    assert worker.poll() == result
    worker.close()


def test_warm_request_reports_error_through_poll_without_worker(monkeypatch):
    def prepare(*args, **kwargs):
        raise ValueError('cached table corrupt')

    monkeypatch.setattr(module, '_prepare', prepare)
    monkeypatch.setattr(module, 'ProcessPoolExecutor', lambda **kwargs:
        pytest.fail('invalid cached result triggered screening'))
    worker = module.BackgroundNominalPreparation()
    worker.request(('warm',), object(), object(), robot_uid='panda', scene='scene',
        task='task', seed=25, iterations=20)
    with pytest.raises(ValueError, match='cached table corrupt'):
        worker.poll()
    worker.close()


@pytest.mark.parametrize("owned_group", (True, False))
def test_close_signals_only_owned_process_group(monkeypatch, owned_group):
    calls = []
    process = SimpleNamespace(pid=12345, is_alive=lambda: True,
        terminate=lambda: calls.append("terminate"))
    monkeypatch.setattr(module.os, "getpgid", lambda pid: pid if owned_group else 54321)
    monkeypatch.setattr(module.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    worker = module.BackgroundNominalPreparation()
    worker.pool = SimpleNamespace(_processes={1: process}, shutdown=lambda **kwargs: None)
    worker.close()
    assert calls == ([(12345, module.signal.SIGTERM)] if owned_group else ["terminate"])
