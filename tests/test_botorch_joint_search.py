from copy import deepcopy
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from gpytorch.likelihoods import BernoulliLikelihood

from botorch_joint_search import BoTorchJointSearch, ThreeModelLogCEI, kernel
from tests.test_scbo_joint_search import row


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def history():
    return [row(0., .3), row(30., .6), row(22., complete=False), row(15., .1, .003)]


def make(state=None):
    return BoTorchJointSearch([30.]+[0.]*11, 123, history(), state=state,
        fit_maxiter=12, sobol_points=32, restarts=2, optimizer_maxiter=12)


def test_retains_clearance_failed_objective_and_excludes_incomplete():
    search = make()
    old_anchor = deepcopy(search.state['normalization'])
    x = search.ask()
    d = search.pending_diagnostic
    assert d['objective_indices'] == d['clearance_indices'] == [0, 1, 3]
    assert d['solver_indices'] == [0, 1, 2, 3]
    assert d['log_cei'] >= d['screen_best_log_cei']-1e-10
    assert 0 <= x[0] <= 30 and x[1:] == [0.]*11
    assert isinstance(search.models['solver'].likelihood, BernoulliLikelihood)
    assert len(search.models['objective'].train_inputs[0]) == 3
    # The unsafe V=.1 does not become the incumbent or normalization anchor.
    assert old_anchor['velocity_offset'] == pytest.approx(.45)
    assert old_anchor['velocity_scale'] == pytest.approx(.15)
    search.tell(x, row(x[0], .001, .003))
    assert search.state['normalization'] == old_anchor


def test_log_cei_matches_standard_product_and_autograd():
    x = torch.tensor([[0.], [.4], [1.]], dtype=torch.double)
    y = torch.tensor([[.1], [.3], [.8]], dtype=torch.double)
    objective = SingleTaskGP(x, y).double().eval()
    clearance = SingleTaskGP(x, y+.3).double().eval()
    solver = SingleTaskVariationalGP(x, torch.ones_like(y), likelihood=BernoulliLikelihood(),
        covar_module=kernel(1), inducing_points=x, learn_inducing_points=False).double().eval()
    acq = ThreeModelLogCEI(objective, solver, clearance, .1, .5)
    point = torch.tensor([[[.25]], [[.7]]], dtype=torch.double, requires_grad=True)
    latent = solver.posterior(point)
    r = torch.special.ndtr(latent.mean/(1.+latent.variance).sqrt()).flatten()
    cp = clearance.posterior(point)
    c = torch.special.ndtr((cp.mean-.5)/cp.variance.sqrt()).flatten()
    ei = LogExpectedImprovement(objective, .1, maximize=False)(point).exp()
    torch.testing.assert_close(acq(point).exp(), ei*r*c)
    assert torch.isfinite(torch.autograd.grad(acq(point).sum(), point)[0]).all()
    center = torch.tensor([[[.45]]], dtype=torch.double, requires_grad=True)
    analytic = torch.autograd.grad(acq(center).sum(), center)[0].item()
    h = 1e-5
    numeric = ((acq(center.detach()+h)-acq(center.detach()-h))/(2*h)).item()
    assert analytic == pytest.approx(numeric, rel=1e-4, abs=1e-5)


def test_repeated_and_json_resumed_sampling_is_identical_without_rng_side_effects():
    outside = torch.random.get_rng_state().clone()
    numpy_before = np.random.get_state()
    a = make()
    first = a.ask()
    assert make().ask() == first
    a.tell(first, row(first[0], .25))
    saved = json.loads(json.dumps(a.state, allow_nan=False))
    next_a = a.ask()
    resumed = make(saved)
    assert resumed.ask() == next_a
    assert resumed.pending_diagnostic == a.pending_diagnostic
    assert torch.equal(torch.random.get_rng_state(), outside)
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]


def test_invalid_or_tampered_feedback_and_resume_rejected():
    s = make()
    caps = s.ask()
    with pytest.raises(RuntimeError, match='Tell required'):
        s.ask()
    with pytest.raises(ValueError, match='coordinates'):
        s.tell(caps, row(caps[0]+.1))
    with pytest.raises(ValueError, match='fabricate'):
        s._validate_rows([dict(row(1, complete=False), observed_velocity_rad_s=.1)])
    changed = deepcopy(s.state)
    changed['normalization']['velocity_scale'] = 100.
    with pytest.raises(ValueError, match='history'):
        make(changed)
    with pytest.raises(ValueError, match='Duplicate'):
        BoTorchJointSearch([30.]+[0.]*11, 1, [row(0), row(0)])


def test_no_feasible_or_no_complete_data_uses_feasibility_not_fake_speed():
    s = BoTorchJointSearch([30.]+[0.]*11, 4,
        [row(0, complete=False), row(30, complete=False)],
        fit_maxiter=5, sobol_points=16, restarts=1, optimizer_maxiter=5)
    assert np.isfinite(s.ask()).all()
    assert s.models['objective'] is None and s.models['clearance'] is None
    assert s.pending_diagnostic['objective_indices'] == []


def test_twelve_dimensional_joint_caps_and_chronological_initial_import():
    a, b = row(0, .3), row(30, .4)
    b.update(actual_pre_caps_deg=[30.]*6, actual_post_caps_deg=[30.]*6,
        pre_caps_deg=[30.]*12, index=51, query_index=7)
    search = BoTorchJointSearch([30.]*12, 19, [a, b], fit_maxiter=5,
        sobol_points=16, restarts=1, optimizer_maxiter=5)
    assert search.state['observations'][1]['index'] == 1
    caps = search.ask()
    assert len(caps) == 12 and np.all((np.array(caps) >= 0) & (np.array(caps) <= 30))
    feedback = row(caps[0], .28)
    feedback.update(actual_pre_caps_deg=caps[:6], actual_post_caps_deg=caps[6:])
    search.tell(caps, feedback)
    assert search.state['observations'][-1]['search_caps_deg'] == caps


def test_smooth_constrained_objective_improves_with_global_acquisition():
    initial = [row(0, .3), row(30, .6), row(25, complete=False)]
    s = BoTorchJointSearch([30.]+[0.]*11, 99, initial,
        fit_maxiter=30, sobol_points=64, restarts=3, optimizer_maxiter=30)
    for _ in range(6):
        caps = s.ask()
        x = caps[0]
        s.tell(caps, row(x, .2+(x-10.)**2/1000., .01 if x < 20 else .003))
    assert min(r['velocity_rad_s'] for r in s.state['observations'] if r['success']) < .21


def test_factory_hooks_leave_the_archived_legacy_model_and_sampling_unchanged():
    import importlib.util
    from pathlib import Path
    path = Path('experiment_records/2026-10-21_botorch_joint/source_snapshot/botorch_joint_search.py')
    spec = importlib.util.spec_from_file_location('_archived_botorch_joint', path)
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    options = dict(fit_maxiter=12, sobol_points=32, restarts=2, optimizer_maxiter=12)
    old = archive.BoTorchJointSearch([30.]+[0.]*11, 123, history(), **options)
    new = BoTorchJointSearch([30.]+[0.]*11, 123, history(), **options)
    assert old.configuration == new.configuration
    point = old.ask()
    assert new.ask() == point
    assert old.pending_diagnostic == new.pending_diagnostic
    feedback = row(point[0], .25)
    old.tell(point, feedback)
    new.tell(point, feedback)
    assert old.state == new.state
