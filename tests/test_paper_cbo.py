import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing

import numpy as np
import pytest

from benchmark_paper_cbo import SpearmintGridSearch, load_author, pack, unpack, stable_seed
from prepare_spearmint_reference import DEFAULT_CACHE


CAPS = [list(x) for x in product((0, 5, 10), repeat=2)]


def advance(search, n):
    for _ in range(n):
        i = search.ask()
        a, b = CAPS[i]
        success = a + b <= 15
        search.tell(i, success, 1 + ((a - 5) ** 2 + b ** 2) / 100 if success else None)


def test_uniform_resume_and_seed_stability():
    full = SpearmintGridSearch(CAPS, stable_seed("t", 3), method="uniform")
    advance(full, 9)
    half = SpearmintGridSearch(CAPS, stable_seed("t", 3), method="uniform")
    advance(half, 4)
    restored = SpearmintGridSearch(CAPS, stable_seed("t", 3), method="uniform",
        state=unpack(json.loads(json.dumps(pack(half.state)))))
    advance(restored, 5)
    assert pack(full.state) == pack(restored.state)
    assert len({o["index"] for o in full.state["observations"]}) == 9
    with pytest.raises(StopIteration):
        full.ask()


def test_failed_metric_never_used_and_ask_tell_contract():
    search = SpearmintGridSearch(CAPS, 3)
    i = search.ask()
    with pytest.raises(RuntimeError):
        search.ask()
    with pytest.raises(ValueError):
        search.tell(i + 1, True, 1)
    search.tell(i, False, 999)
    assert search.state["observations"][0]["velocity_rad_s"] is None


def test_common_initial_design_and_stable_ties(monkeypatch):
    cbo = SpearmintGridSearch(CAPS, 123)
    uniform = SpearmintGridSearch(CAPS, 123, method="uniform")
    advance(cbo, 4)
    advance(uniform, 4)
    assert cbo.state["observations"] == uniform.state["observations"]
    monkeypatch.setattr(cbo, "_acquisition", lambda c: (np.ones(len(c)), np.ones(len(c))))
    seen = {o["index"] for o in cbo.state["observations"]}
    assert cbo.ask() == min(set(range(len(CAPS))) - seen)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_author_mcmc_sequence_fresh_vs_checkpoint_and_rng_isolation():
    kwargs = {"burnin": 2, "mcmc_iters": 2}
    np.random.seed(91)
    before = pack(np.random.get_state())
    full = SpearmintGridSearch(CAPS, 21, **kwargs)
    advance(full, 8)
    assert pack(np.random.get_state()) == before
    fresh = SpearmintGridSearch(CAPS, 21, **kwargs)
    advance(fresh, 8)
    assert pack(full.state) == pack(fresh.state)
    partial = SpearmintGridSearch(CAPS, 21, **kwargs)
    advance(partial, 6)
    resumed = SpearmintGridSearch(CAPS, 21, **kwargs,
        state=unpack(json.loads(json.dumps(pack(partial.state)))))
    advance(resumed, 2)
    assert pack(full.state) == pack(resumed.state)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_no_success_uses_only_feasibility():
    search = SpearmintGridSearch(CAPS, 11, burnin=2, mcmc_iters=2)
    for _ in range(4):
        i = search.ask()
        search.tell(i, False, None)
    search.ask()
    assert search.state["objective_hypers"] is None
    assert search.pending[1]["acquisition"] == search.pending[1]["probability_feasible"]


def independent_trace(seed):
    search = SpearmintGridSearch(CAPS, seed, burnin=2, mcmc_iters=2)
    advance(search, 8)
    return search.state["observations"]


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_spawned_process_schedule_does_not_change_sampling_order():
    seeds = [31, 47, 31]
    serial = [independent_trace(seed) for seed in seeds]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        parallel = list(pool.map(independent_trace, seeds))
    assert parallel == serial
    assert parallel[0] == parallel[2]


def test_scoring_does_not_assign_metrics_to_failures():
    from analyze_paper_cbo import score_run
    fail = {"success": False, "velocity_rad_s": None}
    good = {"success": True, "velocity_rad_s": 1.01}
    assert score_run([fail], 1.0, 1, 2)["relative_gap"] is None
    score = score_run([fail, good], 1.0, 2, 2)
    assert score["within_1pct"] and score["within_5pct"]
    assert not score["exact"]
    assert score_run([fail], None, 1, 1)["relative_gap"] is None
    with pytest.raises(ValueError):
        score_run([fail], 1.0, 2, 2)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source not prepared")
def test_author_ei_matches_analytic_minimization_formula():
    from scipy.stats import norm
    _, _, _, compute_ei = load_author(DEFAULT_CACHE)
    class KnownPosterior:
        values = np.array([1.0, 2.0])
        def predict(self, pred):
            return np.array([0.5, 1.0, 1.5]), np.array([0.25, 0.25, 0.25])
    z = np.array([1.0, 0.0, -1.0])
    expected = 0.5 * (z * norm.cdf(z) + norm.pdf(z))
    np.testing.assert_allclose(compute_ei(KnownPosterior(), np.zeros((3, 1)), compute_grad=False), expected)


def test_nonfinite_acquisition_is_an_error_not_a_hidden_fallback(monkeypatch):
    search = SpearmintGridSearch(CAPS, 1)
    advance(search, 4)
    monkeypatch.setattr(search, "_acquisition", lambda c: (np.full(len(c), np.nan), np.ones(len(c))))
    with pytest.raises(FloatingPointError):
        search.ask()


def test_candidate_order_must_be_canonical():
    with pytest.raises(ValueError):
        SpearmintGridSearch(list(reversed(CAPS)), 2)
    with pytest.raises(ValueError):
        SpearmintGridSearch(CAPS + [CAPS[0]], 2)


def test_singleton_domain_requires_no_gp():
    search = SpearmintGridSearch([[0] * 6], 1)
    assert search.ask() == 0
    search.tell(0, True, 0.1)
    assert search.state["objective_hypers"] is None
    with pytest.raises(StopIteration):
        search.ask()


def test_single_case_has_no_spurious_zero_width_bootstrap_interval():
    from analyze_paper_cbo import paired_bootstrap
    assert paired_bootstrap([], 1) is None
    assert paired_bootstrap([0.3], 1)["ci95"] is None
    assert paired_bootstrap([0.1, 0.2, 0.3], 1) == paired_bootstrap([0.1, 0.2, 0.3], 1)
